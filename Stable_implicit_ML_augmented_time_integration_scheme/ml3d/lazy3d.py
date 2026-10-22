"""ml3d/lazy3d.py -- the training samples of the conv nets on FULL periodic fields, read from the run records on demand
(a 64^3 sample is 17 x 64^3 float32 = 18 MB for the pass net, 32 x 64^3 = 34 MB for the predictor: thousands of them do not
fit in host memory, so a sample is built from its record when its batch is drawn).

  PassSamples   N_2: one sample = one pass row (features3d.pass_channels on the full fields, target n2_target)
  StepSamples   P_1: one sample = one saved step (features3d.pred_channels3 on the full fields, target p1_target)
Both: __len__, get(idx) -> (X, C, Y, W) float32 batch, digest() (the resume key: record identities + build options),
shape (the spatial shape, the grouping key of fit3d).  NO CROPS (Sanaa 2026-10-22): every sample must have the run's full
spatial shape (N, N, N); assert_full() refuses anything else (a wrap-padded crop is not periodic).  The finiteness /
float32-range filter of the 1-D trainers is applied in one scan at construction (each record read once, then dropped)."""
import hashlib
import os

import numpy as np

from . import features3d as F
from . import io3d

_F32 = float(np.finfo(np.float32).max)


class CropError(ValueError):
    pass


def assert_full(a, N, what):
    """a's last three axes must be the run's full grid (N, N, N): the trainers never see a crop"""
    sh = tuple(np.shape(a)[-3:])
    if sh != (int(N),) * 3:
        raise CropError('%s has spatial shape %s, not the full periodic grid %s: crops are not allowed in training'
                        % (what, sh, (int(N),) * 3))


def _ok32(*arrs):
    for a in arrs:
        a = np.asarray(a, dtype=np.float64)
        if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > _F32):
            return False
    return True


class _Readers:
    def __init__(self):
        self.r = {}

    def get(self, d):
        if d not in self.r:
            self.r[d] = io3d.RunReader(d)
        return self.r[d]

    def close(self):
        for R in self.r.values():
            R.close()
        self.r = {}


class PassSamples:
    """refs: pass-row scalar dicts with '_dir', '_i', 'N' (ml3d/v3/train.load_pass_refs); q of each ref from row_q"""

    def __init__(self, refs, consts, q_of, weights=None):
        self.consts = consts
        self.refs, self.q = [], []
        self._rd = _Readers()
        nbad = 0
        for r in refs:
            q = q_of(r)
            x, c, y = self._build(r, q)
            if _ok32(x, c, y):
                self.refs.append(r)
                self.q.append(q)
            else:
                nbad += 1
        self.n_dropped = nbad
        self.q = np.asarray(self.q, dtype=float)
        self.w = np.ones(len(self.refs), np.float32) if weights is None else np.asarray(weights(self.q), np.float32)
        self.N = np.asarray([int(r['N']) for r in self.refs])
        self.shape = (int(self.N[0]),) * 3 if len(self.refs) else None

    def _build(self, r, q):
        R = self._rd.get(r['_dir'])
        row = R.pass_row(int(r['_i']))
        N = r['N']
        for k in ('u', 'du', 'dstar', 'dup', 'kappa', 'vel'):
            assert_full(row[k], N, 'pass record %s' % k)
        sc = dict(sd=row['sd'], su=row['su'], kmax=row['kmax'], vmax=row['vmax'], q=max(q, 1e-3),
                  craw=np.concatenate([np.asarray(row['craw'], dtype=float)[:3], [np.log10(max(q, 1e-3))]]))
        du = row['du'].astype(np.float64)
        dp = None if row['dup_prev'] is None else row['dup_prev'].astype(np.float64)
        x, c, s = F.pass_channels(row['dup'].astype(np.float64), dp, du, np.zeros_like(du), row['kappa'].astype(np.float64),
                                  row['vel'].astype(np.float64), float(row['h']), tuple(row['dx']), self.consts, rate=q,
                                  xp=np, scales=sc)
        y = F.n2_target(row['dstar'].astype(np.float64), np.zeros_like(du), row['dup'].astype(np.float64), s, xp=np)
        return x, c, y

    def __len__(self):
        return len(self.refs)

    def sample(self, j):
        x, c, y = self._build(self.refs[j], self.q[j])
        return x.astype(np.float32), c.astype(np.float32), y.astype(np.float32)

    def get(self, idx):
        S = [self.sample(int(j)) for j in idx]
        return (np.stack([s[0] for s in S]), np.stack([s[1] for s in S]), np.stack([s[2] for s in S]),
                self.w[np.asarray(idx, dtype=int)])

    def digest(self):
        h = hashlib.sha256()
        for r, q, w in zip(self.refs, self.q, self.w):
            h.update(('%s|%d|%.17g|%.9g;' % (os.path.normpath(r['_dir']), int(r['_i']), q, w)).encode())
        h.update(repr(None if self.consts is None else [list(map(float, c)) for c in self.consts]).encode())
        return h.hexdigest()


class StepSamples:
    """refs: saved-step dicts with '_dir', 'field_row', 'h', 'dx', 'N' (ml3d/v2/train_pred.load_step_refs)"""

    def __init__(self, refs, consts=None):
        self.consts = consts
        self._rd = _Readers()
        self.refs = []
        nbad = 0
        for r in refs:
            x, c, y = self._build(r)
            if _ok32(x, c, y):
                self.refs.append(r)
            else:
                nbad += 1
        self.n_dropped = nbad
        self.w = np.ones(len(self.refs), np.float32)
        self.shape = (int(self.refs[0]['N']),) * 3 if self.refs else None

    def _build(self, r):
        g = {k: np.asarray(v, dtype=np.float64) for k, v in self._rd.get(r['_dir']).step_fields(int(r['field_row'])).items()}
        for k in ('d_uq', 'd_um', 'd_u1', 'fq', 'fm', 'fn', 'kappa', 'vel'):
            assert_full(g[k], r['N'], 'step record %s' % k)
        z = np.zeros_like(g['d_uq'])                       # every state relative to u_n (float64-formed differences)
        x, c, sQ = F.pred_channels3(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], float(r['h']), g['kappa'],
                                    g['vel'], tuple(r['dx']), consts=self.consts, xp=np)
        uQ = F.quintic_u(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], float(r['h']))
        y = F.p1_target(g['d_u1'], uQ, sQ, xp=np)
        return x, c, y

    def __len__(self):
        return len(self.refs)

    def sample(self, j):
        x, c, y = self._build(self.refs[j])
        return x.astype(np.float32), c.astype(np.float32), y.astype(np.float32)

    def get(self, idx):
        S = [self.sample(int(j)) for j in idx]
        return (np.stack([s[0] for s in S]), np.stack([s[1] for s in S]), np.stack([s[2] for s in S]),
                self.w[np.asarray(idx, dtype=int)])

    def digest(self):
        h = hashlib.sha256()
        for r in self.refs:
            h.update(('%s|%d;' % (os.path.normpath(r['_dir']), int(r['field_row']))).encode())
        return h.hexdigest()


def by_shape(samples_cls, refs, *a, **k):
    """split refs by grid size (one lazy group per N, the fit3d grouping) -> [group, ...] (empty groups dropped)"""
    out = []
    for N in sorted({int(r['N']) for r in refs}):
        g = samples_cls([r for r in refs if int(r['N']) == N], *a, **k)
        if len(g):
            out.append(g)
    return out

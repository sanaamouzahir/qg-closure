"""ml3d/io3d.py -- on-disk records of the 3-D generating runs: writer and reader (FULL periodic fields).
(1-D: HOI io/records.py write_records / read_records + the npz files of data.py; the 3-D sizes need append-as-you-go
memmaps instead of one npz at the end.)

Run folder  <root>/<split>/<case>/<label>/   (V:/PLAN_3D_SAVE_TREE.md: root = <pool>/data/training_data_20261022, split =
train | val | test | train_loop | val_loop -- splits3d.folder())
  passes/<key>.npy      pass rows, full fields float32 (rows, 5, N, N, N) / (rows, N, N, N): u, du, dstar, dup, delta, (corr);
                        kappa, vel -- standard .npy (np.load(mmap_mode='r')), written as the run goes (header patched at the end)
  passes/scalars.npz    per pass: the scalars (PASS_SCALAR_KEYS) and the per-field vectors (PASS_VECTOR_KEYS), float64
  steps/<key>.npy       the SAVED steps' fields float32 (un, d_um, d_uq, d_uP, d_u1, fn, fm, fq, alpha, upp, Jf1; kappa, vel)
  steps/scalars.npz     per accepted step (EVERY step): STEP_SCALAR_KEYS + STEP_VECTOR_KEYS; field_row maps a step to its row of
                        steps/<key>.npy (-1: no fields kept)
  steps_log.jsonl       one line per accepted step (ml3d/stepslog.py, plan section 2.1)
  trace.npz             the pass trace of the stop rule (TRACE_KEYS of 1-D)
  meta.json             the run's meta (data.py) + 'arrays' = {name: {dtype, row_shape, rows}} + finished flag (written last);
                        array names: p_<key> (passes), s_<key> (step scalars), f_<key> (step fields)
Pass rows (Sanaa's ruling 2026-10-22: FULL periodic fields, no crops -- a crop with wrap padding is not periodic, so a
convolution over it differs from the run-time convolution at the crop's border cells): every state array of a pass is
stored over the whole box, float32: u, du = u - u_n, dstar = u* - u (both formed in float64 first), dup, delta (5 fields)
and corr (5 fields, only when a net was in the loop: store_corr), kappa and vel = the speed field (N^3).  dup_prev of pass
k is the dup of pass k - 1 of the same step and is NOT stored (rebuilt by the reader; None on pass 0).  The full-field
scales (features3d.pass_scales) are stored per pass as well.  Scalars are float64.
Resumable: a folder whose meta.json says finished = true is skipped by the generator; an unfinished folder is cleared
(its own files only) and the run is redone."""
import json
import os

import numpy as np

PASS_FIELD_KEYS = ('u', 'du', 'dstar', 'dup', 'delta', 'corr')         # (5, N, N, N) float32 (corr: store_corr only)
# du = u^(k) - u_n and dstar = u* - u^(k) are formed in float64 BEFORE the float32 cast: the target u* - u^(k) - dup and the
# channel u^(k) - u_n are differences of O(1) states that agree to 1e-8..1e-12; from float32-stored states they would be
# float32 round-off (found by the 16^3 consistency check, 2026-10-22: per-pass target ratios 10-500 instead of ~q)
PASS_CELL_KEYS = ('kappa', 'vel')                                      # (N, N, N) float32 (vel = speed field)
PASS_SCALAR_KEYS = ('t', 'k', 'rate', 'bound', 'thr', 'refreshed', 't_pass', 'h', 't_step', 'npass', 'e_prev',
                    'crate_start', 'q_in', 'Lfresh', 'ustar_res', 'floor_bad', 'step_index', 'kmax', 'vmax', 'q',
                    'dup_norm', 'floor_abs', 'floor_pass_bad')
# floor flags (the trainer's --floor-rule picks which exclude a pass from the targets):
#   floor_bad       the plan's rule (decision D10): |u* floor| = ustar_res (1 + |u^(0)|_w) > 1e-3 theta e_prev
#   floor_pass_bad  the per-pass rule: |u* floor| > 1e-3 max(q, 1e-3) |dup_k|_w -- the target (u* - u - dup)/s has size
#                   ~ q |dup| / s, so a floor above 1e-3 of q |dup| makes the target round-off dominated
PASS_VECTOR_KEYS = {'dx': 3, 'scale': 5, 'sd': 5, 'su': 5, 'craw': 4}  # float64
STEP_SCALAR_KEYS = ('h', 't', 'e_sharp', 'e_bound', 'e_spec', 'ncorr', 'rate0', 'npass', 'nd1', 'e_prev_used', 'theta',
                    'stop_bound', 'rate_stop', 'stop_fac', 'step_index', 'field_row', 'kmax', 'vmax', 'xmax')
STEP_VECTOR_KEYS = {'dx': 3, 'feats': 9, 's': 5, 'sQ': 5}
STEP_FIELD_KEYS = ('un', 'd_um', 'd_uq', 'd_uP', 'd_u1', 'fn', 'fm', 'fq', 'alpha', 'upp', 'Jf1')   # (5, N, N, N) float32
# d_x = x - u_n formed in float64 before the cast (same reason); u_n itself is kept for kappa / speed / plots
STEP_CELL_KEYS = ('kappa', 'vel')                                                         # (N, N, N) float32
TRACE_KEYS = ('t', 'it', 'mode', 'rate', 'nd', 'thr', 'refreshed')


# ------------------------------------------------------------------------------------------------ crops (NOT for training)
# Diagnostics / plots only: the trainers never see a crop (tests/test_full3d.py asserts it; a wrap-padded crop is not
# periodic, so the net's output on it differs from the run-time output at the crop's border cells).
def crop_index(origin, size, N):
    """periodic index vectors of a crop: [(o + arange(size)) mod N per axis]"""
    return [np.mod(int(o) + np.arange(size), int(n)) for o, n in zip(origin, N)]


def crop(a, origin, size):
    """periodic crop of the last three axes of a (numpy, memmap or jax array) at origin (3 ints), size^3"""
    N = a.shape[-3:]
    i, j, k = crop_index(origin, size, N)
    if type(a).__module__.startswith('jax'):
        import jax.numpy as jnp
        return jnp.take(jnp.take(jnp.take(a, jnp.asarray(i), axis=-3), jnp.asarray(j), axis=-2), jnp.asarray(k), axis=-1)
    return np.take(np.take(np.take(a, i, axis=-3), j, axis=-2), k, axis=-1)


def random_origins(rng, N, ncrop):
    """(ncrop, 3) int origins, uniform on the periodic box"""
    return np.stack([rng.integers(0, int(n), size=int(ncrop)) for n in N], axis=1).astype(np.int64)


# ------------------------------------------------------------------------------------------------ writer
NPY_HEADER = 256          # bytes reserved for the .npy header (patched with the final row count at close)


class _Npy:
    """an append-as-you-go standard .npy file (version 1.0): fixed-size header rewritten with the row count at close"""

    def __init__(self, path, dtype, row_shape):
        self.path, self.dtype, self.row_shape, self.rows = path, np.dtype(dtype), tuple(int(x) for x in row_shape), 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, 'wb')
        self.fh.write(self._header(0))

    def _header(self, rows):
        d = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (
            self.dtype.newbyteorder('<').str, repr((rows,) + self.row_shape))
        n = NPY_HEADER - 10 - 1
        if len(d) > n:
            raise ValueError('npy header too long')
        return b'\x93NUMPY\x01\x00' + np.uint16(NPY_HEADER - 10).tobytes() + (d + ' ' * (n - len(d)) + '\n').encode('latin1')

    def append(self, a):
        a = np.asarray(a, dtype=self.dtype)
        if a.shape != self.row_shape:
            raise ValueError('%s: row shape %s != %s' % (os.path.basename(self.path), a.shape, self.row_shape))
        np.ascontiguousarray(a.reshape(-1)).astype(self.dtype.newbyteorder('<'), copy=False).tofile(self.fh)
        self.rows += 1

    def close(self):
        self.fh.seek(0)
        self.fh.write(self._header(self.rows))
        self.fh.close()

    def desc(self):
        return dict(dtype=str(self.dtype), row_shape=list(self.row_shape), rows=int(self.rows))


class _Rows:
    """scalar / vector rows kept in memory, written into <dir>/scalars.npz at close"""

    def __init__(self, npz, key, dtype, row_shape):
        self.npz, self.key, self.dtype, self.row_shape, self.rows = npz, key, np.dtype(dtype), tuple(row_shape), 0
        self.data = []

    def append(self, a):
        self.data.append(np.broadcast_to(np.asarray(a, dtype=self.dtype), self.row_shape).copy())
        self.rows += 1

    def array(self):
        return np.stack(self.data) if self.data else np.zeros((0,) + self.row_shape, self.dtype)

    def close(self):
        pass

    def desc(self):
        return dict(dtype=str(self.dtype), row_shape=list(self.row_shape), rows=int(self.rows))


def _where(name):
    """(subfolder, key, kind) of a stored array name: p_/f_ fields -> <sub>/<key>.npy, p_/s_ scalars -> <sub>/scalars.npz"""
    pre, key = name[:2], name[2:]
    if pre == 'f_':
        return 'steps', key, 'npy'
    if pre == 'p_':
        return 'passes', key, ('npy' if key in PASS_FIELD_KEYS + PASS_CELL_KEYS else 'npz')
    return 'steps', key, 'npz'


def _np(a):
    """host numpy copy of a numpy / jax array (jax: device_get, which waits for the value)"""
    return np.asarray(a)


class RunWriter:
    """one run folder.  append_pass / append_step take the scheme's record dicts (contract) plus the writer-side extras."""

    def __init__(self, d, store_corr=False):
        self.d, self.store_corr = d, bool(store_corr)
        os.makedirs(d, exist_ok=True)
        clear_run(d)
        self.bins = {}
        self.n_pass = self.n_step = self.n_field = 0
        self.patch = {}                                  # step row -> field row, applied to s_field_row.bin at finalize

    def _bin(self, name, dtype, shape):
        if name not in self.bins:
            sub, key, kind = _where(name)
            if kind == 'npy':
                self.bins[name] = _Npy(os.path.join(self.d, sub, key + '.npy'), dtype, shape)
            else:
                self.bins[name] = _Rows(os.path.join(self.d, sub, 'scalars.npz'), key, dtype, shape)
        return self.bins[name]

    def append_pass(self, rec, scales, step_index, floor_bad, extra=None):
        """rec: one pass record (PASS_KEYS of the contract, full fields); scales: features3d.pass_scales of that pass"""
        N = tuple(np.shape(rec['u'])[-3:])
        rec = dict(rec)
        if 'du' not in rec:
            rec['du'] = rec['u'] - rec['un']
        if 'dstar' not in rec:
            rec['dstar'] = rec['ustar'] - rec['u']
        for k in PASS_FIELD_KEYS + PASS_CELL_KEYS:
            if k == 'corr' and not self.store_corr:
                continue
            v = rec.get(k)
            if v is None:
                v = np.zeros_like(_np(rec['u'])) if k in PASS_FIELD_KEYS else np.zeros(N)
            a = np.asarray(_np(v), dtype=np.float32)
            self._bin('p_' + k, np.float32, a.shape).append(a)
        ext = dict(step_index=step_index, floor_bad=float(floor_bad), kmax=_np(scales['kmax']), vmax=_np(scales['vmax']),
                   q=_np(scales['q']))
        ext.update(extra or {})
        for k in PASS_SCALAR_KEYS:
            v = ext[k] if k in ext else rec.get(k, np.nan)
            self._bin('p_' + k, np.float64, ()).append(np.nan if v is None else float(_np(v)))
        vec = dict(dx=rec.get('dx'), scale=rec.get('scale'), sd=scales['sd'], su=scales['su'], craw=scales['craw'])
        for k, n in PASS_VECTOR_KEYS.items():
            v = vec.get(k)
            v = np.full(n, np.nan) if v is None else np.broadcast_to(np.asarray(_np(v), dtype=np.float64), (n,))
            self._bin('p_' + k, np.float64, (n,)).append(v)
        self.n_pass += 1

    def append_step_fields(self, f):
        """the field row of a saved step from host_step_fields(); returns its field row index"""
        for k in STEP_FIELD_KEYS + STEP_CELL_KEYS:
            if f.get(k) is not None:
                self._bin('f_' + k, np.float32, np.shape(f[k])).append(f[k])
        fr = self.n_field
        self.n_field += 1
        return fr

    def set_field_row(self, step_row, field_row):
        """a step row written before its fields (strat:K saves): its field_row is patched at finalize"""
        self.patch[int(step_row)] = int(field_row)

    def append_step(self, rec, extra, keep_fields):
        """rec: one step record (RECORD_KEYS of the contract); extra: writer-side scalars / vectors (feats, e_spec, s, sQ,
        kmax, vmax, xmax, step_index); keep_fields: write the full float32 fields of this step"""
        fr = -1
        rec = dict(rec)
        for k in ('um', 'uq', 'uP', 'u1'):
            if 'd_' + k not in rec and rec.get(k) is not None:
                rec['d_' + k] = rec[k] - rec['un']
        if keep_fields:
            fr = self.append_step_fields(host_step_fields(rec, extra))
        sc = dict(rec)
        sc.update(extra)
        sc['field_row'] = fr
        for k in STEP_SCALAR_KEYS:
            v = sc.get(k, np.nan)
            self._bin('s_' + k, np.float64, ()).append(np.nan if v is None else float(_np(v)))
        for k, n in STEP_VECTOR_KEYS.items():
            v = sc.get(k)
            v = np.full(n, np.nan) if v is None else np.broadcast_to(np.asarray(_np(v), dtype=np.float64), (n,))
            self._bin('s_' + k, np.float64, (n,)).append(v)
        self.n_step += 1

    def write_trace(self, trace):
        if not trace:
            return
        rows = []
        for r in trace:
            r = list(r)
            r[2] = 0.0 if r[2] == 'picard' else 1.0
            rows.append([float(x) for x in r[:len(TRACE_KEYS)]])
        tr = np.array(rows, dtype=float)
        np.savez_compressed(os.path.join(self.d, 'trace.npz'), **{k: tr[:, i] for i, k in enumerate(TRACE_KEYS)})

    def finalize(self, meta, finished):
        for r, fr in self.patch.items():                 # strat:K saves: the step rows written before their fields
            self.bins['s_field_row'].data[r] = np.asarray(fr, dtype=np.float64)
        npz = {}
        for b in self.bins.values():
            b.close()
            if isinstance(b, _Rows):
                npz.setdefault(b.npz, {})[b.key] = b.array()
        for path, arrs in npz.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path[:-4] + '.tmp.npz'
            np.savez(tmp, **arrs)
            os.replace(tmp, path)
        m = dict(meta)
        m.update(arrays={k: b.desc() for k, b in self.bins.items()}, n_pass_records=self.n_pass,
                 n_step_records=self.n_step, n_field_records=self.n_field, full_fields=True, store_corr=self.store_corr,
                 finished=bool(finished))
        tmp = os.path.join(self.d, 'meta.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(m, fh, indent=1, default=_jdef)
        os.replace(tmp, os.path.join(self.d, 'meta.json'))
        return m


def host_pass_row(rec):
    """a pass record reduced to what append_pass stores, on the host: du, dstar formed in float64, the fields float32"""
    out = {}
    for k, v in rec.items():
        if k in PASS_FIELD_KEYS + PASS_CELL_KEYS + ('un', 'ustar'):
            continue
        out[k] = v if (v is None or np.isscalar(v) or isinstance(v, (str, list, tuple, dict))) else np.asarray(_np(v))
    u = np.asarray(_np(rec['u']), dtype=np.float64)
    if rec.get('du') is None:
        out['du'] = (u - np.asarray(_np(rec['un']), dtype=np.float64)).astype(np.float32)
    if rec.get('dstar') is None:
        out['dstar'] = (np.asarray(_np(rec['ustar']), dtype=np.float64) - u).astype(np.float32)
    for k in PASS_FIELD_KEYS + PASS_CELL_KEYS:
        if rec.get(k) is not None and k not in out:
            out[k] = np.asarray(_np(rec[k]), dtype=np.float32)
    out['un'] = None
    return out


def host_step_fields(rec, extra):
    """the float32 field row of a step (d_x = x - u_n formed in float64 first); vel from the writer-side extra"""
    out = {}
    un = np.asarray(_np(rec['un']), dtype=np.float64) if rec.get('un') is not None else None
    for k in STEP_FIELD_KEYS + STEP_CELL_KEYS:
        if k == 'vel':
            v = extra.get('vel')
        elif k.startswith('d_') and rec.get(k) is None and rec.get(k[2:]) is not None and un is not None:
            v = np.asarray(_np(rec[k[2:]]), dtype=np.float64) - un
        else:
            v = rec.get(k)
        if v is not None:
            out[k] = np.asarray(_np(v), dtype=np.float32)
    return out


def _jdef(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def clear_run(d):
    """remove this module's files of an unfinished run (never anything else)"""
    if not os.path.isdir(d):
        return
    for f in os.listdir(d):
        if f in ('trace.npz', 'meta.json', 'meta.json.tmp', 'steps_log.jsonl'):
            os.remove(os.path.join(d, f))
    for sub in ('passes', 'steps'):
        sd = os.path.join(d, sub)
        if not os.path.isdir(sd):
            continue
        for f in os.listdir(sd):
            if f.endswith('.npy') or f in ('scalars.npz', 'scalars.tmp.npz'):
                os.remove(os.path.join(sd, f))
        try:
            os.rmdir(sd)
        except OSError:
            pass
    sp = os.path.join(d, '_spool')                       # the strat:K candidate spool of an interrupted run
    if os.path.isdir(sp):
        for f in os.listdir(sp):
            if f.startswith('cand_') and f.endswith('.pkl'):
                os.remove(os.path.join(sp, f))
        try:
            os.rmdir(sp)
        except OSError:
            pass


def is_finished(d):
    p = os.path.join(d, 'meta.json')
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        return bool(json.load(fh).get('finished'))


# ------------------------------------------------------------------------------------------------ reader
class RunReader:
    def __init__(self, d):
        self.d = d
        with open(os.path.join(d, 'meta.json')) as fh:
            self.meta = json.load(fh)
        self._mm = {}

    def arr(self, name):
        """np.memmap of a stored array (rows, *row_shape); None when the run has no such array"""
        if name not in self._mm:
            a = self.meta['arrays'].get(name)
            if a is None or not a['rows']:
                self._mm[name] = None
            else:
                sub, key, kind = _where(name)
                if kind == 'npy':
                    self._mm[name] = np.load(os.path.join(self.d, sub, key + '.npy'), mmap_mode='r')
                else:
                    self._mm[name] = self._npz(sub)[key]
        return self._mm[name]

    def _npz(self, sub):
        k = '__npz_' + sub
        if k not in self._mm:
            with np.load(os.path.join(self.d, sub, 'scalars.npz')) as z:
                self._mm[k] = {x: z[x] for x in z.keys()}
        return self._mm[k]

    @property
    def n_pass(self):
        return int(self.meta.get('n_pass_records', 0))

    @property
    def n_step(self):
        return int(self.meta.get('n_step_records', 0))

    def pass_row(self, i):
        """one pass row as a dict (copies): full fields (5, N, N, N) / (N, N, N), dup_prev rebuilt (None on pass 0)"""
        r = {k: np.array(self.arr('p_' + k)[i]) for k in PASS_FIELD_KEYS + PASS_CELL_KEYS if self.arr('p_' + k) is not None}
        if 'corr' not in r:
            r['corr'] = np.zeros_like(r['dup'])
        for k in PASS_SCALAR_KEYS:
            r[k] = float(self.arr('p_' + k)[i])
        for k in PASS_VECTOR_KEYS:
            r[k] = np.array(self.arr('p_' + k)[i])
        r['dup_prev'] = None
        if int(r['k']) > 0 and i > 0 and float(self.arr('p_step_index')[i - 1]) == r['step_index'] \
                and int(self.arr('p_k')[i - 1]) == int(r['k']) - 1:
            r['dup_prev'] = np.array(self.arr('p_dup')[i - 1])
        return r

    def step_scalars(self):
        """{key: (n_step,) or (n_step, m)} of every step"""
        out = {k: np.array(self.arr('s_' + k)) for k in STEP_SCALAR_KEYS if self.arr('s_' + k) is not None}
        out.update({k: np.array(self.arr('s_' + k)) for k in STEP_VECTOR_KEYS if self.arr('s_' + k) is not None})
        return out

    def step_fields(self, field_row):
        """the full float32 fields of one kept step (dict)"""
        out = {}
        for k in STEP_FIELD_KEYS + STEP_CELL_KEYS:
            a = self.arr('f_' + k)
            if a is not None:
                out[k] = np.array(a[int(field_row)])
        return out

    def close(self):
        """release every memmap (Windows keeps a mapped file locked)"""
        for k in list(self._mm):
            m = self._mm.pop(k)
            if isinstance(m, np.memmap) and getattr(m, '_mmap', None) is not None:
                m._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def trace(self):
        p = os.path.join(self.d, 'trace.npz')
        if not os.path.exists(p):
            return None
        with np.load(p) as z:
            return {k: z[k] for k in z.keys()}


def runs(root, split, cases=None, Ns=None):
    """(case, label, dir, meta) of every run folder with a meta.json of a split: <root>/<splits3d.folder(split)>/; a test group
    (T_case, T_res: all under 'test') yields only its own run labels"""
    from ml3d import splits3d
    base = os.path.join(root, splits3d.folder(split))
    sb = split[:-5] if split.endswith('_loop') else split
    only = splits3d.labels(sb) if (sb in splits3d.TEST_GROUPS and sb in splits3d.GROUPS) else None
    if not os.path.isdir(base):
        return
    for case in sorted(os.listdir(base)):
        if cases and case not in cases:
            continue
        cd = os.path.join(base, case)
        if not os.path.isdir(cd):
            continue
        for lab in sorted(os.listdir(cd)):
            if only is not None and lab not in only:
                continue
            d = os.path.join(cd, lab)
            mp = os.path.join(d, 'meta.json')
            if not os.path.exists(mp):
                continue
            with open(mp) as fh:
                m = json.load(fh)
            if Ns and m.get('setting', {}).get('N') not in Ns:
                continue
            yield case, lab, d, m

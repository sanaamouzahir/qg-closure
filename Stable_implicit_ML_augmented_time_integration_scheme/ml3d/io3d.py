"""ml3d/io3d.py -- on-disk records of the 3-D generating runs: writer, reader, periodic crop sampler.
(1-D: HOI io/records.py write_records / read_records + the npz files of data.py; the 3-D sizes need append-as-you-go
memmaps instead of one npz at the end.)

Run folder  <root>/<split>/<case>/<label>/
  meta.json             the run's meta (data.py) + 'arrays' = {name: {dtype, row_shape, rows}} + finished flag (written last)
  p_<key>.bin           pass rows, raw little-endian, fixed row shape: read with np.memmap (PassArrays below)
  s_<key>.bin           step rows (scalars and the per-field scales, EVERY accepted step)
  f_<key>.bin           step FIELDS (float32, full 5 x N^3 or N^3) on the 1-in-`field_every` subsample; s_field_row maps a
                        step row to its field row (-1: no fields kept)
  trace.npz             the pass trace of the stop rule (TRACE_KEYS of 1-D)
Pass rows (float32 crops, decision D6 of the plan): the state arrays of a pass (u, dup, delta, corr, ustar, un: 5 fields;
kappa, vel = the speed field) are stored as `ncrop` periodic crops of size `crop`^3 whose origins are drawn ONCE PER STEP
(all passes of a step share them), so dup_prev of pass k is the dup of pass k - 1 of the same step and is NOT stored
(rebuilt by the reader; None on pass 0).  The full-field scales the features need (sd, su, kappa max, speed max, the raw
constants: features3d.pass_scales) are stored per pass, so channels built on a crop equal the run-time channels on the
same cells.  Scalars are float64.
Resumable: a folder whose meta.json says finished = true is skipped by the generator; an unfinished folder is cleared
(its own files only) and the run is redone."""
import json
import os

import numpy as np

PASS_FIELD_KEYS = ('u', 'du', 'dstar', 'dup', 'delta', 'corr')         # (ncrop, 5, c, c, c) float32
# du = u^(k) - u_n and dstar = u* - u^(k) are formed in float64 BEFORE the float32 cast: the target u* - u^(k) - dup and the
# channel u^(k) - u_n are differences of O(1) states that agree to 1e-8..1e-12; from float32-stored states they would be
# float32 round-off (found by the 16^3 consistency check, 2026-10-22: per-pass target ratios 10-500 instead of ~q)
PASS_CELL_KEYS = ('kappa', 'vel')                                      # (ncrop, c, c, c) float32 (vel = speed field)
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


# ------------------------------------------------------------------------------------------------ crops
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
class _Bin:
    def __init__(self, path, dtype, row_shape):
        self.path, self.dtype, self.row_shape, self.rows = path, np.dtype(dtype), tuple(int(x) for x in row_shape), 0
        self.fh = open(path, 'wb')

    def append(self, a):
        a = np.asarray(a, dtype=self.dtype)
        if a.shape != self.row_shape:
            raise ValueError('%s: row shape %s != %s' % (os.path.basename(self.path), a.shape, self.row_shape))
        np.ascontiguousarray(a.reshape(-1)).astype(self.dtype.newbyteorder('<'), copy=False).tofile(self.fh)
        self.rows += 1

    def close(self):
        self.fh.close()

    def desc(self):
        return dict(dtype=str(self.dtype), row_shape=list(self.row_shape), rows=int(self.rows))


def _np(a):
    """host numpy copy of a numpy / jax array (jax: device_get, which waits for the value)"""
    return np.asarray(a)


class RunWriter:
    """one run folder.  append_pass / append_step take the scheme's record dicts (contract) plus the writer-side extras."""

    def __init__(self, d, crop=32, ncrop=8, seed=0):
        self.d, self.crop, self.ncrop = d, int(crop), int(ncrop)
        self.rng = np.random.default_rng(seed)
        os.makedirs(d, exist_ok=True)
        clear_run(d)
        self.bins = {}
        self.n_pass = self.n_step = self.n_field = 0
        self._origins = {}

    def _bin(self, name, dtype, shape):
        if name not in self.bins:
            self.bins[name] = _Bin(os.path.join(self.d, name + '.bin'), dtype, shape)
        return self.bins[name]

    def step_origins(self, step_index, N):
        """the crop origins of a step (drawn once, shared by every pass of that step)"""
        if step_index not in self._origins:
            self._origins = {step_index: random_origins(self.rng, N, self.ncrop)}
        return self._origins[step_index]

    def append_pass(self, rec, scales, step_index, floor_bad, extra=None):
        """rec: one pass record (PASS_KEYS of the contract, full fields); scales: features3d.pass_scales of that pass"""
        N = tuple(np.shape(rec['u'])[-3:])
        c = min(self.crop, *N)
        org = self.step_origins(step_index, N)
        rec = dict(rec)
        if 'du' not in rec:
            rec['du'] = rec['u'] - rec['un']
        if 'dstar' not in rec:
            rec['dstar'] = rec['ustar'] - rec['u']
        self._bin('p_origin', np.int64, (self.ncrop, 3)).append(org)
        for k in PASS_FIELD_KEYS + PASS_CELL_KEYS:
            v = rec.get(k)
            if v is None:
                v = np.zeros_like(_np(rec['u'])) if k in PASS_FIELD_KEYS else np.zeros(N)
            cr = np.stack([_np(crop(v, o, c)) for o in org])
            self._bin('p_' + k, np.float32, cr.shape).append(cr)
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

    def append_step(self, rec, extra, keep_fields):
        """rec: one step record (RECORD_KEYS of the contract); extra: writer-side scalars / vectors (feats, e_spec, s, sQ,
        kmax, vmax, xmax, step_index); keep_fields: write the full float32 fields of this step"""
        fr = -1
        rec = dict(rec)
        for k in ('um', 'uq', 'uP', 'u1'):
            if 'd_' + k not in rec and rec.get(k) is not None:
                rec['d_' + k] = rec[k] - rec['un']
        if keep_fields:
            for k in STEP_FIELD_KEYS + STEP_CELL_KEYS:
                v = rec.get(k) if k != 'vel' else extra.get('vel')
                if v is None:
                    continue
                a = np.asarray(_np(v), dtype=np.float32)
                self._bin('f_' + k, np.float32, a.shape).append(a)
            fr = self.n_field
            self.n_field += 1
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
        for b in self.bins.values():
            b.close()
        m = dict(meta)
        m.update(arrays={k: b.desc() for k, b in self.bins.items()}, n_pass_records=self.n_pass,
                 n_step_records=self.n_step, n_field_records=self.n_field, crop=self.crop, ncrop=self.ncrop,
                 finished=bool(finished))
        tmp = os.path.join(self.d, 'meta.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(m, fh, indent=1, default=_jdef)
        os.replace(tmp, os.path.join(self.d, 'meta.json'))
        return m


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
        if (f.endswith('.bin') and f[:2] in ('p_', 's_', 'f_')) or f in ('trace.npz', 'meta.json', 'meta.json.tmp'):
            os.remove(os.path.join(d, f))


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
                self._mm[name] = np.memmap(os.path.join(self.d, name + '.bin'), dtype=np.dtype(a['dtype']).newbyteorder('<'),
                                           mode='r', shape=(a['rows'],) + tuple(a['row_shape']))
        return self._mm[name]

    @property
    def n_pass(self):
        return int(self.meta.get('n_pass_records', 0))

    @property
    def n_step(self):
        return int(self.meta.get('n_step_records', 0))

    def pass_row(self, i):
        """one pass row as a dict (copies): crops (ncrop, ...) for the field keys, dup_prev rebuilt (None on pass 0)"""
        r = {k: np.array(self.arr('p_' + k)[i]) for k in PASS_FIELD_KEYS + PASS_CELL_KEYS}
        for k in PASS_SCALAR_KEYS:
            r[k] = float(self.arr('p_' + k)[i])
        for k in PASS_VECTOR_KEYS:
            r[k] = np.array(self.arr('p_' + k)[i])
        r['origin'] = np.array(self.arr('p_origin')[i])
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
            if m is not None and getattr(m, '_mmap', None) is not None:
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
    """(case, label, dir, meta) of every run folder with a meta.json under <root>/<split>/"""
    base = os.path.join(root, split)
    if not os.path.isdir(base):
        return
    for case in sorted(os.listdir(base)):
        if cases and case not in cases:
            continue
        cd = os.path.join(base, case)
        if not os.path.isdir(cd):
            continue
        for lab in sorted(os.listdir(cd)):
            d = os.path.join(cd, lab)
            mp = os.path.join(d, 'meta.json')
            if not os.path.exists(mp):
                continue
            with open(mp) as fh:
                m = json.load(fh)
            if Ns and m.get('setting', {}).get('N') not in Ns:
                continue
            yield case, lab, d, m

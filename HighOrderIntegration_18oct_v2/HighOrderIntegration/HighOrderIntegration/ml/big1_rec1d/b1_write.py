"""b1_write.py -- the BIG1 raw record format (BIG1_RECORD_FORMAT.md, lead lane 3 Dec), d = 1, and a tiny reader.

<data>/steps/<case>_N<rung:04d>_s<n:05d>.npz        float64: S_u (u_n, shape (1, M)), ustar (1, M), w (ones (1,)), h, dt, nu, e_ref
                                                    + history S_um, S_uq, S_f, S_fm, S_fq, S_Jf (1, M), S_t, S_tm, S_tq (the map's inputs)
<data>/steps/<case>_N<rung>_s<n>_p<j>.npz           a fallback piece: S_u = the piece's u_0, ustar on the piece's map, h = the piece's
                                                    step, nu = 1 + |u_0|, e_ref NaN, uL (the state of the map's L), t0, depth
<data>/recs/<case>_N<rung>_s<n>[_p<j>]_k<k:02d>.npz  float64 (1, M): u (u_k), d_tight (d_k on the label's map), d_dep (d_k as production
                                                    saw it; = d_tight on full steps up to round-off), d_prev (d_(k-1); zeros at k = 0),
                                                    D_prev (= d_prev: no net)
record_index.csv   v2_stageb.INDEX_COLS (3-D-only columns empty) + EXTRA_COLS (brief) + MORE_COLS (1-D provenance), never renamed
MANIFEST.csv       path, bytes, sha256 of every file of <data>
Target (the lead's reader): s = max_i |d_k|; x = (d_k / s, d_(k-1) / s); y = (u* - u_k - d_k) / s; ne = |u* - u_k - d_k|_2 (w = 1)."""
import csv
import hashlib
import os

import numpy as np

EXTRA_COLS = ('d', 'attempt', 'pick', 'part', 'n_f', 'label_res_over_e', 'ne')    # 'level' is already an INDEX_COLS column
MORE_COLS = ('family', 'M', 'role', 'piece_id', 'piece_depth', 'piece_h', 'piece_outcome', 'label_res', 'label_newton_res', 'label_jvp',
             'label_wall_s', 'd_norm', 'nu', 'floor', 'step_outcome', 'att_reason', 'fitv')


def index_cols(VS):
    return tuple(VS.INDEX_COLS) + EXTRA_COLS + MORE_COLS


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _row(v):
    return np.asarray(v, dtype=np.float64).reshape(1, -1)


def _save(path, **arr):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arr)
    os.replace(tmp, path)


def step_name(case, rung, n, j=None):
    return '%s_N%04d_s%05d%s' % (case, int(rung), int(n), '' if j is None else '_p%d' % int(j))


def write_step(data, case, rung, n, cap, ustar, dt):
    p = os.path.join(data, 'steps', step_name(case, rung, n) + '.npz')
    _save(p, S_u=_row(cap['un']), S_um=_row(cap['um']), S_uq=_row(cap['uq']), S_f=_row(cap['fn']), S_fm=_row(cap['fm']),
          S_fq=_row(cap['fq']), S_Jf=_row(cap['Jfn']), S_t=np.float64(cap['t']), S_tm=np.float64(cap['tm']), S_tq=np.float64(cap['tq']),
          ustar=_row(ustar), w=np.ones(1), h=np.float64(cap['h']), dt=np.float64(dt), nu=np.float64(cap['nu']),
          e_ref=np.float64(cap['e_ref']))
    return p


def write_piece_step(data, case, rung, n, j, piece, uL, ustar, dt, nu):
    p = os.path.join(data, 'steps', step_name(case, rung, n, j) + '.npz')
    _save(p, S_u=_row(piece['u0']), ustar=_row(ustar), w=np.ones(1), h=np.float64(piece['h']), dt=np.float64(dt), nu=np.float64(nu),
          e_ref=np.float64(np.nan), uL=_row(uL), t0=np.float64(piece['t0']), depth=np.float64(piece['depth']))
    return p


def write_rec(data, case, rung, n, k, u, d_tight, d_dep, d_prev, j=None):
    p = os.path.join(data, 'recs', step_name(case, rung, n, j) + '_k%02d.npz' % int(k))
    dp = np.zeros_like(np.asarray(u, float)) if d_prev is None else d_prev
    _save(p, u=_row(u), d_tight=_row(d_tight), d_dep=_row(d_dep), d_prev=_row(dp), D_prev=_row(dp))
    return p


def write_csv(p, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def read_csv(p):
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


def manifest(data, out_name='MANIFEST.csv', skip=('MANIFEST.csv',)):
    rows = []
    for root, _d, files in os.walk(data):
        for f in sorted(files):
            fp = os.path.join(root, f)
            rel = os.path.relpath(fp, data).replace(os.sep, '/')
            if rel in skip or f.endswith('.tmp') or f.endswith('.tmp.npz'):
                continue
            rows.append(dict(path=rel, bytes=os.path.getsize(fp), sha256=sha_file(fp)))
    rows.sort(key=lambda r: r['path'])
    write_csv(os.path.join(data, out_name), rows, ('path', 'bytes', 'sha256'))
    return rows


# ------------------------------------------------------------------------------------------------ the tiny reader
def read_record(data, row):
    """-> dict(x (2, M), y (M,), s, e_norm, ustar, u, d) of one index row, the target of section 4 (one field: n_f = 1)"""
    st = np.load(os.path.join(data, row['step_file']))
    rc = np.load(os.path.join(data, row['rec_file']))
    if sha_file(os.path.join(data, row['rec_file'])) != row['sha256']:
        raise ValueError('rec file sha256 differs from the index: %s' % row['rec_file'])
    u, d, dp = rc['u'][0], rc['d_tight'][0], rc['d_prev'][0]
    ustar = st['ustar'][0]
    s = float(np.max(np.abs(d)))
    e = ustar - u - d
    return dict(x=np.stack([d / s, dp / s]), y=e / s, s=s, e_norm=float(np.linalg.norm(e)), ustar=ustar, u=u, d=d)

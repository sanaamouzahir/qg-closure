"""ml/training/ndot_als.py — ML-3 (round 2): block least-squares refinement of the bilinear ndot net (models.NdotNet), numpy only.
The net y = Wd * ((Wa * x_a + ba) . (Wb * x_b + bb)) is linear in (Wa, ba) for fixed (Wb, bb, Wd), and for fixed (Wa, ba)
it is linear in the LIFTED coefficients T_c[d, (i, o) | bias] = Wd[c, d] (Wb[c, i, o] | bb[c]), a rank-1 matrix per product
channel. A sweep: (1) 'db' = the lifted least squares for every T_c at once, then the best rank-1 factor of each T_c (SVD)
gives Wd and (Wb, bb) (exact whenever the data hold a net of the class: no bilinear alternation); (2) 'a' = the least
squares of (Wa, ba); then the plain blocks 'd' and 'b' (bilinear alternation inside the rank-1 set). A block's result is
kept only if it lowers the TRAIN objective (monotone; e.g. a rank-deficient lifted problem, whose min-norm solution is not
rank-1, is rejected: the F6 velocity A sin(x) e^{-nu t} obeys a_{p+1} + a_{p-1} = 2 cos(dx) a_p, so on ONE grid the lifted
columns are dependent; several grids (dx) remove it). The objective is the D.5 loop's
(models_jax.fit): the unweighted mean over resolution groups of the per-group per-cell MSE (row weight 1/sqrt(N_g n_g)).
Each block is solved by a chunked QR (TSQR) of the weighted design matrix: no normal equations, so the attainable
accuracy is the round-off floor and not its square. Why it exists: the Adam loop's step is ~lr whatever the gradient,
so it plateaus at eps_N ~ 5e-3 (and kicks an exact init off its 1e-14 floor in one epoch), while the scheme needs
eps_N <~ 1e-8 on the fine rungs (ml/validation/ndot_eval.py: q / eps_N ~ h^-4). Opt-in: train_ndot_jax --refine als.
The sweep with the lowest val objective is returned (the Adam result if no sweep improves on it)."""
import numpy as np
from ..models import _pconv

def _sh(x, o, r): return x if o == r else np.roll(x, r - o, axis=-1)          # _sh(x, o, r)[..., p] = x[..., p + o - r]

def _factors(ps, X, spec):
    Wa, ba, Wb, bb, Wd = ps; Xa, Xb = X[:, list(spec['a_ch'])], X[:, list(spec['b_ch'])]
    return Xa, Xb, _pconv(Xa, Wa) + ba[None, :, None], _pconv(Xb, Wb) + bb[None, :, None]

def forward(ps, X, spec):
    _, _, A, B = _factors(ps, X, spec); return _pconv(A * B, ps[4])

def _wsum(Wd_c, Z, kd):
    """sum_o Wd[c, o] _sh(Z, o): the output convolution of one product channel"""
    r = (kd - 1) // 2; return sum(Wd_c[o] * _sh(Z, o, r) for o in range(kd))

def _columns(block, ps, X, spec):
    """design columns (N, n, K) of one block and the column -> parameter map"""
    Wa, ba, Wb, bb, Wd = ps; C, ka, kb, kd = spec['C'], spec['ka'], spec['kb'], spec['kd']; Xa, Xb, A, B = _factors(ps, X, spec); cols, where = [], []
    if block == 'd':
        rd = (kd - 1) // 2
        for c in range(C):
            for o in range(kd): cols.append(_sh(A[:, c] * B[:, c], o, rd)); where.append((4, (0, c, o)))
    elif block == 'b':
        rb = (kb - 1) // 2
        for c in range(C):
            for i in range(Xb.shape[1]):
                for o in range(kb): cols.append(_wsum(Wd[0, c], A[:, c] * _sh(Xb[:, i], o, rb), kd)); where.append((2, (c, i, o)))
            cols.append(_wsum(Wd[0, c], A[:, c], kd)); where.append((3, (c,)))
    elif block == 'a':
        ra = (ka - 1) // 2
        for c in range(C):
            for i in range(Xa.shape[1]):
                for o in range(ka): cols.append(_wsum(Wd[0, c], _sh(Xa[:, i], o, ra) * B[:, c], kd)); where.append((0, (c, i, o)))
            cols.append(_wsum(Wd[0, c], B[:, c], kd)); where.append((1, (c,)))
    elif block == 'db':
        rd, rb = (kd - 1) // 2, (kb - 1) // 2
        for c in range(C):
            for d in range(kd):
                for i in range(Xb.shape[1]):
                    for o in range(kb): cols.append(_sh(A[:, c] * _sh(Xb[:, i], o, rb), d, rd)); where.append(('T', (c, d, i, o)))
                cols.append(_sh(A[:, c], d, rd)); where.append(('T', (c, d, 'bias')))
    else: raise ValueError(block)
    return np.stack(cols, axis=-1), where

def _solve(block, ps, groups, spec, chunk=256):
    R = None
    for X, Y in groups:
        w = 1.0 / np.sqrt(Y.size)
        for i in range(0, len(X), chunk):
            M, where = _columns(block, ps, X[i:i + chunk], spec); K = M.shape[-1]
            rows = np.concatenate([M.reshape(-1, K), Y[i:i + chunk].reshape(-1, 1)], axis=1) * w
            R = np.linalg.qr(rows if R is None else np.vstack([R, rows]), mode='r')
    K = R.shape[1] - 1; theta = np.linalg.lstsq(R[:K, :K], R[:K, K], rcond=None)[0]
    new = [p.copy() for p in ps]
    if block == 'db':
        C, kd, kb = spec['C'], spec['kd'], spec['kb']; nb = len(spec['b_ch']); T = np.zeros((C, kd, nb * kb + 1))
        for t, (_, (c, d, i, *o)) in zip(theta, where): T[c, d, -1 if i == 'bias' else i * kb + o[0]] = t
        for c in range(C):
            U, S, Vt = np.linalg.svd(T[c]); g = np.sqrt(S[0])                         # best rank-1 factor, split evenly
            new[4][0, c, :] = g * U[:, 0]; v = g * Vt[0]; new[2][c] = v[:-1].reshape(nb, kb); new[3][c] = v[-1]
        return new
    for t, (j, idx) in zip(theta, where): new[j][idx] = t
    return new

def objective(ps, groups, spec, chunk=256):
    """unweighted mean over groups of the per-group per-cell MSE (models_jax.fit's val metric)"""
    out = []
    for X, Y in groups:
        s = sum(float(np.sum((forward(ps, X[i:i + chunk], spec) - Y[i:i + chunk]) ** 2)) for i in range(0, len(X), chunk)); out.append(s / Y.size)
    return float(np.mean(out))

def canonical_a(ps, spec):
    """Wa = the selection of a-channel c for product c (centre tap), ba = 0: possible when C = |a_ch|. With it the 'db' block
    is the FULLY lifted least squares (T*_c[d, (i, o)] on the raw a-channels), linear in every coefficient of the class, so one
    'db' step reaches the class optimum whenever the optimum has rank-1 T*_c (exactly the case for the exact remainder)."""
    if spec['C'] != len(spec['a_ch']): return ps
    new = [p.copy() for p in ps]; new[0][...] = 0.0; new[1][...] = 0.0; ra = (spec['ka'] - 1) // 2
    for c in range(spec['C']): new[0][c, c, ra] = 1.0
    return new

def refine(params, spec, groups, val_groups, sweeps=20, log=None, canonical=True):
    """block least squares from params (canonical: start from canonical_a, i.e. a direct least-squares fit of the class;
    the incoming params stay the fallback); returns (best params, info with the per-sweep (train, val) objectives)"""
    ps = [np.array(p, dtype=np.float64) for p in params]; best = (objective(ps, val_groups, spec), ps, -1); hist = [(objective(ps, groups, spec), best[0])]
    if canonical: ps = canonical_a(ps, spec)
    cur = objective(ps, groups, spec); kept = []
    for s in range(sweeps):
        for blk in ('db', 'a', 'd', 'b'):
            cand = _solve(blk, ps, groups, spec); ct = objective(cand, groups, spec)
            if ct < cur: ps, cur = cand, ct; kept.append((s, blk))
        tr, va = cur, objective(ps, val_groups, spec); hist.append((tr, va))
        if log is not None: print(f'  als sweep {s:3d}  train {tr:.3e}  val {va:.3e}', file=log, flush=True)
        if va < best[0]: best = (va, [p.copy() for p in ps], s)
    return best[1], dict(best_val=best[0], best_sweep=best[2], history=hist, sweeps=sweeps, kept_blocks=kept)

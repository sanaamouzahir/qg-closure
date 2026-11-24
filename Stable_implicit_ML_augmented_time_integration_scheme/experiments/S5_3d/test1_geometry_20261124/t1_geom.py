"""t1_geom.py -- Test 1 (Sanaa's spec SPEC_test1_target_geometry_20261124): geometry of the correction target on the
stored arm-A records.  Pure numpy, CPU only.  Nothing is trained; no solver is run.

Definitions are the v2 trainer's (tree 434c4204, experiments/S5_3d/v2_trainer_20261122), never re-derived:
  d_k      = record d_tight (the trainer's d_k: v2_train.fit_norm and the unroll's tight phi_forward)
  d_(k-1)  = record d_prev (channels 5..9 of v2_unroll.pass_inputs = d_prev / max|d_k|)
  s_k      = sigma_f * max|d_k|_f   (v2_unroll.pass_inputs: s = target_norm.sigma * sd; sigma from the run's plan.json)
  e_k      = u* - u_k - d_k = s_k * y_k  (the trainer's L_E compares e_k with c_k = s_k * net output)
  S norm   = sqrt(sum_f w_f^2 sum_i a_f(i)^2), w the step file's stop-norm weights (v2_unroll.wnorm)
"""
import math

import numpy as np

OFFS = (1, -1, 4, -4, 8, -8)
AXES = (0, 1, 2)                       # spatial axes of one field (nx, ny, nz)
N_OFF = 1 + len(AXES) * len(OFFS)      # 19
N_FEAT = 10 * N_OFF                    # 190
BANDS = (("0.2-0.4", 0.2, 0.4), ("0.4-0.6", 0.4, 0.6), ("0.6-0.8", 0.6, 0.8), ("0.8-0.95", 0.8, 0.95),
         ("0.95-1", 0.95, 1.0), (">=1", 1.0, math.inf))
R_COLS = ("r_1", "r_5", "r_2", "r_10", "r_AA", "r_AA5", "r_lin", "r_lin_band")


def band_of(q):
    if q is None or not math.isfinite(q):
        return None
    for name, lo, hi in BANDS:
        if lo <= q < hi:
            return name
    return None                        # below 0.2


def ipf(a, b, w):
    """per-field S inner products (5,): w_f^2 sum_i a_f b_f"""
    w2 = np.asarray(w, np.float64).reshape(-1) ** 2
    return w2 * np.einsum("fi,fi->f", a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1))


def ip(a, b, w):
    return float(np.sum(ipf(a, b, w)))


def nrm(a, w):
    return math.sqrt(max(ip(a, a, w), 0.0))


def _lsq2(G, r):
    return np.linalg.lstsq(G, r, rcond=1e-13)[0]


def quantities(e, d, dp, w):
    """Q1..Q7 for one record (all S norms).  e, d, dp: (5, nx, ny, nz) float64; w (5,1,1,1)"""
    ne, nd, ndp = nrm(e, w), nrm(d, w), nrm(dp, w)
    ed, dd, pp, ep, dpd = ip(e, d, w), ip(d, d, w), ip(dp, dp, w), ip(e, dp, w), ip(d, dp, w)
    o = {}
    o["norm_e"], o["norm_d"], o["norm_dprev"] = ne, nd, ndp
    o["a"] = ne / nd
    o["cos_e_d"] = ed / (ne * nd)
    o["cos_d_dprev"] = dpd / (nd * ndp)
    o["qhat"] = ne / nrm(e + d, w)
    # Q4 one gain
    h = ed / dd
    o["h"] = h
    o["r_1"] = nrm(e - h * d, w) / ne
    # Q5 one gain per field
    hf = ipf(e, d, w) / ipf(d, d, w)
    o["r_5"] = nrm(e - hf[:, None, None, None] * d, w) / ne
    # Q6 pair of gains (2 x 2 normal equations), global and per field
    c2 = _lsq2(np.array([[dd, dpd], [dpd, pp]]), np.array([ed, ep]))
    o["g2_d"], o["g2_dprev"] = float(c2[0]), float(c2[1])
    o["r_2"] = nrm(e - c2[0] * d - c2[1] * dp, w) / ne
    Fdd, Fpp, Fdp, Fed, Fep = ipf(d, d, w), ipf(dp, dp, w), ipf(d, dp, w), ipf(e, d, w), ipf(e, dp, w)
    res = np.empty_like(e)
    for f in range(e.shape[0]):
        cf = _lsq2(np.array([[Fdd[f], Fdp[f]], [Fdp[f], Fpp[f]]]), np.array([Fed[f], Fep[f]]))
        res[f] = e[f] - cf[0] * d[f] - cf[1] * dp[f]
    o["r_10"] = nrm(res, w) / ne
    # Q7 Anderson depth 1: c_AA = -gamma d_k
    D = d - dp
    g = ip(d, D, w) / ip(D, D, w)
    o["gamma"] = g
    o["r_AA"] = nrm(e + g * d, w) / ne
    gf = ipf(d, D, w) / ipf(D, D, w)
    o["r_AA5"] = nrm(e + gf[:, None, None, None] * d, w) / ne
    o["a_mono"] = o["qhat"] / (1.0 - o["qhat"]) if o["qhat"] != 1.0 else math.inf
    return o


def derived(o, rcols=R_COLS):
    """rho = r qhat; sav = ln(1/r) / ln(1/qhat) (spec section 4) for every r column present"""
    q = o["qhat"]
    for c in rcols:
        r = o.get(c)
        if r is None or not math.isfinite(r):
            o["rho_" + c[2:]], o["sav_" + c[2:]] = math.nan, math.nan
            continue
        o["rho_" + c[2:]] = r * q
        lq = math.log(1.0 / q) if q > 0 else math.nan
        o["sav_" + c[2:]] = (math.log(1.0 / r) / lq) if (r > 0 and lq != 0.0) else math.nan
    return o


# ------------------------------------------------------------------------------------------------ Q8 shared stencil
def feat_fields(d, dp, sd):
    """the 10 feature fields: d_k / max|d_k|_f and d_(k-1) / max|d_k|_f (= channels 0..9 of v2_unroll.pass_inputs)"""
    b = sd[:, None, None, None]
    return np.concatenate([d / b, dp / b], axis=0)


def offsets():
    out = [(None, 0)]
    for ax in AXES:
        for o in OFFS:
            out.append((ax, o))
    return out


def feats_at(x10, P):
    """(len(P), 190) features at flat points P: x_g(i + o e_ax) (periodic), feature index g * 19 + offset index"""
    n = x10.shape[1:]
    ii = np.unravel_index(P, n)
    cols = []
    for g in range(x10.shape[0]):
        for ax, o in offsets():
            if ax is None:
                cols.append(x10[g][ii])
            else:
                jj = list(ii)
                jj[ax] = (jj[ax] + o) % n[ax]
                cols.append(x10[g][tuple(jj)])
    return np.stack(cols, axis=1)


def apply_full(x10, W, s):
    """c_f = s_f (W_f x) on the full field, x_g(i + o e_ax) = roll(x_g, -o, ax)[i]; W (5, 190)"""
    c = np.zeros((W.shape[0],) + x10.shape[1:])
    j = 0
    for g in range(x10.shape[0]):
        for ax, o in offsets():
            xs = x10[g] if ax is None else np.roll(x10[g], -o, axis=ax)
            for f in range(W.shape[0]):
                c[f] += W[f, j] * xs
            j += 1
    return s[:, None, None, None] * c


def normal_eq_terms(x10, e, s, w, P):
    """this record's contributions to A_f (5, 190, 190) and b_f (5, 190) of
    min sum_r sum_f w_f^2 sum_{i in P_r} (e_f(i) - s_f W_f x(i))^2 / |e_r|_S^2"""
    X = feats_at(x10, P)
    G = X.T @ X
    E2 = ip(e, e, w)
    w2 = np.asarray(w, np.float64).reshape(-1) ** 2
    ef = e.reshape(e.shape[0], -1)[:, P]
    A = (w2 * s * s / E2)[:, None, None] * G[None]
    b = (w2 * s / E2)[:, None] * (ef @ X)
    return A, b


def solve_W(A, b):
    W = np.zeros(b.shape)
    for f in range(b.shape[0]):
        try:
            W[f] = np.linalg.solve(A[f], b[f])
        except np.linalg.LinAlgError:
            W[f] = np.linalg.lstsq(A[f], b[f], rcond=None)[0]
    return W

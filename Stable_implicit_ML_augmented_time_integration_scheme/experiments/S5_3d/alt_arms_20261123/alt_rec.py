"""alt_rec.py -- records and inputs of the starting-guess net (arm F of spec HERMES_autonomous_equal_error_spec_20261122.md
section 5; approved by Sanaa 23 Nov), ONE code path for the recorder, the trainer and the run time (single source).

The net corrects the locked quintic predictor u_Q:   u0 = u_Q + sQ * sigma_t * net(X)
  field inputs   ml3d/features3d.pred_channels3 (the Step-1 predictor's own builder, unchanged): 32 channels
                 (u_(n-2) - u_n)/s, (u_(n-1) - u_n)/s, h f/s at the three levels, (u_Q - u_H)/sQ, kappa/max, speed/max
  constants      its 7 scalars (log10 h, log10 x_max, log10 sQ/s per field), standardised by the FIT mean / sd and
                 broadcast as constant channels (the v2 net's extra-input convention)
  memory (kind 'Fm' only)  5 channels m = (u_acc(previous step) - u_Q(previous step)) / sQ / sigma_m: the predictor error
                 the scheme itself MEASURED on the step before (free at run time), + 1 flag channel (0 when there is no
                 valid previous step: first quintic step, after a reject / fallback, a different dt)
  target         t = (u* - u_Q) / sQ, formed in float64 and divided by its scale BEFORE the float32 cast (arm C's lesson);
                 u* = eq_passes.shadow_solve (uncharged, traceless tight Picard, 1e-12)
  loss / f       rho = |u* - u0|_S / |u* - u_Q|_S = sqrt(sum (ws (t - y))^2 / sum (ws t)^2), ws = w * sQ (w = the run's
                 field weights of the scheme norm); loss = mean log rho (eq_arms.loss_nn1); f = 1 / rho (spec T1c)
Record file rec_<i>.npz (uncompressed): x (32, N, N, N) float32, m (5, ...) float32 (raw mem / sQ, zeros without memory),
t (5, ...) float32, ws (5,) or (5, N, N, N) float64, c (7,) float64, sQ (5,) float64, scalars (has_mem, h, t1, e0, e_mem,
nu, shadow passes / residual).  ~45 MB at 64^3.
"""
import json
import math
import os

import numpy as np

KINDS = {"F": dict(mem=False), "Fm": dict(mem=True)}
NX, NC, NM, COUT = 32, 7, 5, 5
ARCH, FORM = "dil2t_w8", "sep"
FLOOR = 1e-300


def cin(kind):
    return NX + NC + ((NM + 1) if KINDS[kind]["mem"] else 0)


def _b(v, like):
    """(5,) -> (5, 1, 1, ...) against a (5, *spatial) field; anything else unchanged"""
    v = np.asarray(v) if isinstance(v, (list, tuple)) else v
    if getattr(v, "ndim", 0) == 1:
        return v.reshape((v.shape[0],) + (1,) * (like.ndim - 1))
    return v


def assemble(x, c, m, has_mem, meta, xp=np):
    """the net input X (cin, *spatial) of one sample.  x: the 32 field channels; c: the 7 RAW constants; m: raw memory
    channels mem / sQ (or None); meta: the manifest block 'alt_norm' {kind, c_mu, c_sd, sigma_m}"""
    sp = x.shape[1:]
    cz = (xp.asarray(c) - xp.asarray(meta["c_mu"])) / xp.asarray(meta["c_sd"])
    parts = [x, xp.broadcast_to(cz.reshape((NC,) + (1,) * len(sp)), (NC,) + tuple(sp))]
    if KINDS[meta["kind"]]["mem"]:
        on = bool(has_mem) and m is not None
        mz = (m / _bx(xp, meta["sigma_m"], x)) if on else xp.zeros((NM,) + tuple(sp), dtype=x.dtype)
        parts += [mz, xp.full((1,) + tuple(sp), 1.0 if on else 0.0, dtype=x.dtype)]
    return xp.concatenate([xp.asarray(p, dtype=x.dtype) for p in parts], axis=0)


def _bx(xp, v, like):
    v = xp.asarray(v)
    return v.reshape((v.shape[0],) + (1,) * (like.ndim - 1)) if v.ndim == 1 else v


def start(uQ, sQ, y, meta, xp=np):
    """u0 = u_Q + sQ * sigma_t * y  (y = the net output, float32 or float64)"""
    return uQ + _bx(xp, xp.asarray(sQ) * xp.asarray(meta["sigma_t"]), uQ) * y


def rho2(t, y, ws, xp=np):
    """(sum (ws (t - y))^2, sum (ws t)^2) of one sample; t, y in target units (t = (u* - u_Q)/sQ)"""
    w = _bx(xp, ws, t)
    return xp.sum((w * (t - y)) ** 2), xp.sum((w * t) ** 2)


def log_rho(num, den, xp=np):
    return 0.5 * (xp.log(xp.maximum(num, FLOOR)) - xp.log(xp.maximum(den, FLOOR)))


# ---------------------------------------------------------------------------------------------------------- files
def ws_of(w, sQ, shape):
    """w * sQ as (5,) when the run's weights are per field, else the full field"""
    sQ = np.asarray(sQ, np.float64)
    if w is None:
        return sQ.copy()
    w = np.asarray(w, np.float64)
    if w.size == sQ.size:
        return w.reshape(-1) * sQ
    return np.broadcast_to(w, shape) * sQ.reshape((sQ.size,) + (1,) * (len(shape) - 1))


def write(path, x, m, t, ws, c, sQ, **scal):
    """one record, atomically; returns its bytes"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, x=np.asarray(x, np.float32), m=np.asarray(m, np.float32), t=np.asarray(t, np.float32),
             ws=np.asarray(ws, np.float64), c=np.asarray(c, np.float64), sQ=np.asarray(sQ, np.float64),
             **{k: np.asarray(v) for k, v in scal.items()})
    os.replace(tmp, path)
    return os.path.getsize(path)


def need_bytes(shape):
    """bytes of one record of spatial `shape` (before it is written: the budget check)"""
    n = int(np.prod(shape))
    return (NX + NM + COUT) * n * 4 + 5 * n * 8 + 4096


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def index(root):
    """every record under root: [{path, split, case, N, i}] from the folder layout <root>/<split>/<case>/N<rung>/"""
    out = []
    for split in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        ps = os.path.join(root, split)
        if not os.path.isdir(ps):
            continue
        for case in sorted(os.listdir(ps)):
            for nd in sorted(os.listdir(os.path.join(ps, case))):
                d = os.path.join(ps, case, nd)
                if not (nd.startswith("N") and os.path.isdir(d)):
                    continue
                for f in sorted(os.listdir(d)):
                    if f.startswith("rec_") and f.endswith(".npz") and ".tmp" not in f:
                        out.append(dict(path=os.path.join(d, f), split=split, case=case, N=int(nd[1:]),
                                        i=int(f[4:-4])))
    return out


def norm_meta(kind, recs):
    """the normalisation fitted on FIT records (list of read() dicts or paths): c mean / sd, per-field rms of t and of m"""
    cs, st, sm, nt, nm = [], np.zeros(COUT), np.zeros(NM), 0, 0
    for r in recs:
        r = read(r) if isinstance(r, str) else r
        cs.append(np.asarray(r["c"], np.float64))
        ax = tuple(range(1, r["t"].ndim))
        st += np.mean(np.asarray(r["t"], np.float64) ** 2, axis=ax)
        nt += 1
        if int(r["has_mem"]):
            sm += np.mean(np.asarray(r["m"], np.float64) ** 2, axis=ax)
            nm += 1
    if not cs:
        raise ValueError("norm_meta: no FIT records")
    cs = np.stack(cs)
    return dict(kind=kind, c_mu=cs.mean(axis=0).tolist(), c_sd=(cs.std(axis=0) + 1e-12).tolist(),
                sigma_t=np.maximum(np.sqrt(st / max(nt, 1)), 1e-30).tolist(),
                sigma_m=np.maximum(np.sqrt(sm / max(nm, 1)), 1e-30).tolist(), n_fit=nt, n_fit_mem=nm)


def sample(r, meta):
    """(X float32 (cin, ...), T float32 = t / sigma_t, ws) of one record for the trainer"""
    X = assemble(np.asarray(r["x"], np.float32), r["c"], np.asarray(r["m"], np.float32), int(r["has_mem"]), meta, np)
    T = np.asarray(r["t"], np.float64) / _b(np.asarray(meta["sigma_t"]), r["t"])
    wsT = np.asarray(r["ws"], np.float64)
    wsT = wsT * (np.asarray(meta["sigma_t"]) if wsT.ndim == 1 else _b(np.asarray(meta["sigma_t"]), r["t"]))
    return X.astype(np.float32), T.astype(np.float32), wsT


def f_stats(fs):
    """median / quartiles of the factor f = |u* - u_Q| / |u* - u0| over records"""
    v = np.asarray([x for x in fs if x is not None and math.isfinite(x)], np.float64)
    if not v.size:
        return dict(n=0, median=None, p25=None, p75=None, share_above_1=None)
    return dict(n=int(v.size), median=float(np.median(v)), p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)), share_above_1=float(np.mean(v > 1.0)))


def wjson(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (
            o.item() if isinstance(o, np.generic) else str(o)))
    os.replace(tmp, path)

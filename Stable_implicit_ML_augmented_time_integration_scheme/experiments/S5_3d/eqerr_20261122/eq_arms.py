"""eq_arms.py -- the per-arm switches of track T3 (spec HERMES_autonomous_equal_error_spec_20261122.md section 5) as PURE
functions (numpy; the trainer passes jax.numpy as xp where it differentiates).  Every arm changes ONE thing against arm A
(the v2 pipeline: L_E + band + L_noharm, saving head, gate 0.4-2.5).  Arm F (NN1) is kept apart (DECISIONS D1, ruling 16).

  ARMS[name]          the switch set of one arm (all False / defaults = arm A)
  gate_open(...)      the deployed gate of an arm: A-D v2 gate (full steps, k >= 2, 0.4 < q <= 2.5); E opens from k = 1
                      on medium steps (0.4 <= q <= 0.8), else as A
  loss_rho(...)       arm B: L_rho = mean over records of log(|e - c|_S / |e|_S)
  calibrate(...)      arm B: the weight w with w * L_rho = L_E at initialisation (|.| of both; reported)
  pass_weights(...)   arm C: record weights so that passes k >= k_late carry `share` of every batch's weight
  scaled_f32(...)     arm C: input and target formed in float64, divided by |d_k|_S, then cast to float32
  single_fire(...)    arm D: the saving-head label: 1 on the pass with the largest predicted saving of each attempt,
                      0 elsewhere (and nowhere when no pass predicts a saving >= c_n / c_p)
  loss_nn1(...)       arm F: log(|u* - u0_NN1|_S / |u* - u_pred|_S); use_nn1(f_pred, q): f_pred >= 1 / q
  kill(...)           the kill rules after round 1 (section 5 table)
  rank(...)           arms by S_eq (geometric mean, SELECT), tie-break S_acc (Sanaa 22 Nov: rank by S_eq / S_acc,
                      never by passes saved); killed arms excluded; returns the best two
  precision_audit(...) target formed in float32 vs float64: relative difference per pass index
"""
import math

import numpy as np

V2_GATE = dict(k_min=2, q_lower=0.4, q_upper=2.5, strict_lower=True, level="full")
ARMS = {
    "A": dict(loss_rho=False, k_reweight=False, f64_scaled=False, noharm_mu_factor=1.0, single_fire=False,
              gate_medium_from_k1=False, nn1=False, why="v2 pipeline unchanged (reference)"),
    "B": dict(loss_rho=True, why="L_rho = mean log rho added to L_E; passes saved = ln rho / ln q - 1 (T1b)"),
    "C": dict(k_reweight=True, f64_scaled=True, why="late passes decide the stop; e near the stop ~1e-9 of the state"),
    "D": dict(noharm_mu_factor=10.0, single_fire=True, why="one well-placed call per step"),
    "E": dict(gate_medium_from_k1=True, why="under the lock most steps end in 3-6 passes; k >= 2 is late"),
    "F": dict(nn1=True, apart=True, why="initial guess: the only lever on fast steps (T1c); ruling 16 conflict, D1"),
}
for _k, _v in ARMS.items():
    if _k != "A":
        ARMS[_k] = dict(ARMS["A"], **_v)


def changes(arm):
    """the switches arm `arm` changes against A (must be exactly one lever; C's two switches are one lever: precision)"""
    a, b = ARMS["A"], ARMS[arm]
    return sorted(k for k in a if k not in ("why", "apart") and a[k] != b.get(k))


def gate_open(arm, k, q, level="full"):
    """bool: the gate of `arm` at pass k with gate secant q on a step of `level`"""
    if level != V2_GATE["level"] or q is None or not math.isfinite(q):
        return False
    lower_ok = q > V2_GATE["q_lower"] if V2_GATE["strict_lower"] else q >= V2_GATE["q_lower"]
    if ARMS[arm]["gate_medium_from_k1"] and k >= 1 and 0.4 <= q <= 0.8:
        return True
    return k >= V2_GATE["k_min"] and lower_ok and q <= V2_GATE["q_upper"]


def loss_rho(e_norm, resid_norm, xp=np, floor=1e-300):
    """mean log(|e - c| / |e|); e_norm = |e|_S per record, resid_norm = |e - c|_S per record"""
    return xp.mean(xp.log(xp.maximum(resid_norm, floor) / xp.maximum(e_norm, floor)))


def calibrate(L_E0, L_rho0):
    """w such that w |L_rho| = |L_E| at initialisation (spec: 'weight set so L_rho ~ L_E at initialization')"""
    if not (math.isfinite(L_E0) and math.isfinite(L_rho0)) or L_rho0 == 0:
        raise ValueError("calibration needs finite, non-zero initial losses (L_E %r, L_rho %r)" % (L_E0, L_rho0))
    return abs(L_E0) / abs(L_rho0)


def pass_weights(k, base=None, k_late=3, share=0.5):
    """weights w_i (mean 1) with sum over k >= k_late = share x total; base = the arm-A weights (default 1)"""
    k = np.asarray(k)
    w = np.ones(k.shape, dtype=np.float64) if base is None else np.asarray(base, dtype=np.float64).copy()
    late = k >= k_late
    if not late.any() or late.all():
        return w / w.mean()
    sl, se = w[late].sum(), w[~late].sum()
    w[late] *= share / sl
    w[~late] *= (1.0 - share) / se
    return w / w.mean()


def scaled_f32(x64, target64, d_norm64):
    """arm C: (input, target) / |d_k|_S in float64, then float32.  Returns (x32, t32, scale64)"""
    s = np.asarray(d_norm64, dtype=np.float64)
    if np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("|d_k| must be finite and > 0 to scale")
    shp = (-1,) + (1,) * (np.ndim(x64) - 1)
    x = (np.asarray(x64, dtype=np.float64) / s.reshape(shp)).astype(np.float32)
    t = (np.asarray(target64, dtype=np.float64) / s.reshape(shp)).astype(np.float32)
    return x, t, s


def single_fire(attempt_ids, saved_pred, cn_over_cp):
    """arm D label per record: 1 at the argmax of predicted saving within each attempt if that max >= c_n / c_p"""
    a = np.asarray(attempt_ids)
    s = np.asarray(saved_pred, dtype=np.float64)
    lab = np.zeros(a.shape, dtype=np.int8)
    for aid in np.unique(a):
        idx = np.flatnonzero(a == aid)
        j = idx[np.argmax(s[idx])]
        if s[j] >= cn_over_cp:
            lab[j] = 1
    return lab


def loss_nn1(err_nn1, err_pred, xp=np, floor=1e-300):
    return xp.mean(xp.log(xp.maximum(err_nn1, floor) / xp.maximum(err_pred, floor)))


def use_nn1(f_pred, q):
    """arm F: use the NN1 guess only if its predicted factor f >= 1 / q (one pass saved at rate q)"""
    return q is not None and 0 < q < 1 and f_pred >= 1.0 / q


# ------------------------------------------------------------------------------------------------ round 1: kill + rank
def kill(arm, r, a):
    """(killed, why) from round-1 summaries r (this arm) and a (arm A).  Keys: rho_by_qbin {bin: median rho},
    rho_k3 (median rho at k >= 3), P_acc, f_median (F), S_acc, S_acc_parents (G: list)"""
    if arm == "A":
        return False, "reference"
    if arm == "B":
        bins = [b for b in r["rho_by_qbin"] if b in a["rho_by_qbin"]]
        better = [b for b in bins if r["rho_by_qbin"][b] < a["rho_by_qbin"][b]]
        return (not better), "rho below A in q bins %s" % better
    if arm == "C":
        return not (r["rho_k3"] < a["rho_k3"]), "rho at k >= 3: %.4g vs A %.4g" % (r["rho_k3"], a["rho_k3"])
    if arm in ("D", "E"):
        return not (r["P_acc"] > a["P_acc"]), "P_acc %.4g vs A %.4g" % (r["P_acc"], a["P_acc"])
    if arm == "F":
        return r["f_median"] < 1.5, "median f %.3g (kill < 1.5)" % r["f_median"]
    if arm == "G":
        return not all(r["S_acc"] < p for p in r["S_acc_parents"]), "S_acc %.4g vs parents %s" % (
            r["S_acc"], r["S_acc_parents"])
    raise KeyError(arm)


def rank(scores, killed, n=2):
    """scores {arm: (S_eq, S_acc)} on SELECT -> the best n arms not killed, by S_eq then S_acc; A always ranked"""
    live = [(s[0], s[1], k) for k, s in scores.items() if not killed.get(k, False) and s[0] is not None]
    live.sort(key=lambda x: (x[0], x[1] if x[1] is not None else math.inf))
    return [k for _, _, k in live[:n]]


def precision_audit(records, cast=np.float32):
    """records: iterable of (k, u*, u_k, d_k) float64 arrays.  The target e = u* - u_k - d_k formed in float64 and from
    operands cast to float32 (the arm-A storage); per pass index k: n, median and max of |e32 - e64| / |e64|"""
    by = {}
    for k, us, uk, dk in records:
        us, uk, dk = (np.asarray(x, dtype=np.float64) for x in (us, uk, dk))
        e64 = us - uk - dk
        e32 = (us.astype(cast) - uk.astype(cast) - dk.astype(cast)).astype(np.float64)
        n = np.linalg.norm(e64)
        if n > 0:
            by.setdefault(int(k), []).append(np.linalg.norm(e32 - e64) / n)
    return {k: dict(n=len(v), median=float(np.median(v)), max=float(np.max(v))) for k, v in sorted(by.items())}

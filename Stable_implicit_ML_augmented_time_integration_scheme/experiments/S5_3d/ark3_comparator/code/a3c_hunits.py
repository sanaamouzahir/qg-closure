"""a3c_hunits.py -- ONE definition of dt / h_RK3 across the 3-D jobs (Sanaa 1 Nov; L009).  No jax.

Two h_RK3 definitions exist:
  'fullT'   the E30 / E31 rule of the stored states (s5_run.Case: cx.S.h_rk3; c3d, full-T job 27564772, high-q job
            27483236).  THE shared unit of every dt / h_RK3 column of the ARK3 comparator report.
  'cond3d'  the conduction sweep's power-iteration rule h = 0.9 x 2.51 / |lambda_max(J(u(t0)))| (cond3d.py H_SAFETY,
            RK3_STAB, NPOWER, POWER_SEED), stored in its prep.json.
The conversion is MEASURED, not assumed: at kappa0 x 1 the conduction sweep's states at t0 = 0.3 are the states of the
same runs the P3 / E31 contexts store at t = 0.3 (cond3d.P3_T03: their 'fullT' h).  ratio = h_cond3d / h_fullT there:
1.964 (KH) and 1.962 (TGV) -- the same for two flows, so a definitional factor (conduction sweep results note, section
2).  For kappa0 x 4 / 16 no 'fullT' h exists; the same measured factor is applied (stated in every table).
    dt / h_fullT = (dt / h_cond3d) x ratio."""
import json
import os

DEFS = ("fullT", "cond3d")
RATIO_TOL = 0.01               # the two flows' measured ratios must agree to 1 % (else the factor is not definitional)


def ratio_cond3d_over_fullT(cond_root):
    """(ratio, detail) from the conduction sweep's stored prep.json at kappa0 x 1 (KH, TGV) and cond3d.P3_T03; refuses
    (ValueError) when a file is missing or the two flows disagree beyond RATIO_TOL (L026: no default)"""
    import cond3d as CD
    det = {}
    for case in ("KH", "TGV"):
        p = os.path.join(cond_root, "json", CD.CAMPAIGN, "%s_F1" % case, "prep.json")
        with open(p, encoding="utf-8") as fh:
            prep = json.load(fh)
        if abs(float(prep["t0"]) - float(CD.P3_T03[case]["t0"])) > 1e-3:
            raise ValueError("%s: t0 %s is not the P3 state's %s" % (case, prep["t0"], CD.P3_T03[case]["t0"]))
        det[case] = dict(h_cond3d=float(prep["h_rk3"]), h_fullT=float(CD.P3_T03[case]["h"]), file=p)
        det[case]["ratio"] = det[case]["h_cond3d"] / det[case]["h_fullT"]
    r = [d["ratio"] for d in det.values()]
    if abs(r[0] / r[1] - 1.0) > RATIO_TOL:
        raise ValueError("h_RK3 ratios differ between flows (%s): not a definitional factor" % r)
    return sum(r) / len(r), det


def dt_over_h_fullT(dt, h, definition, ratio=None):
    """dt / h_RK3 in the shared ('fullT') definition, from a dt and the h of `definition`"""
    if definition not in DEFS:
        raise ValueError("definition %r not in %s" % (definition, DEFS))
    q = float(dt) / float(h)
    if definition == "fullT":
        return q
    if ratio is None:
        raise ValueError("a cond3d h needs the measured ratio")
    return q * float(ratio)

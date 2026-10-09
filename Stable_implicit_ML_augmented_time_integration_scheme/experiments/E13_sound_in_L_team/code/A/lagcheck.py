"""E13 PART_A independent diagnostic of the weight-lag mechanism (no solves; a few f per cell).
On the exact/reference state u1 = u(t_n + dt) (fine RK3 from u_n), compute
  a = f(u1) - f_{w(u_n)}(u1)                   flux lag of 'frozen at u_n' (enters G as dt W_{n+1} a)
  b = (J f)(u1) - (J_{w(u1)} f)(u1)            slope lag of every frozen form (weight derivative missing in the slope;
                                               enters G as dt^2 W_d b)
  bX = (J f)(u1) - [J_{w} f + f_w' wdot](u1)   slope lag left after the weight-rate correction (w = w(u1),
                                               wdot = (w(u_n) - w(u_{n-1}))/dt, first order)
Theory: a = dt * wdot.dq + O(dt^2) and b = wdot.dq, so |a| / (dt |b|) -> 1 and the angle between a and b -> 0 as dt -> 0.
Root shift in G-units at x -> 0:  R1: dt^2 (29/48 a/dt - (1/8)... ) see report; here we print
  gN  = |dt (29/48) a|, gS = |dt^2 (1/8) b|, and the predicted R1 / (R2,R3) lag ratio  (29/48 a/dt - 1/8 b)/( -1/8 b).
Usage: python lagcheck.py -> results/A/lagcheck.json"""
import json
import os

import numpy as np

import cells as C
import probs as P
import remedies as R

EU, SF = R.EU, R.SF
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
OUT = os.path.join(E13, "results", "A")


def jf_full(u, f, dx):
    e = 1e-7 * (1 + np.linalg.norm(u)) / np.linalg.norm(f)
    return (EU.f_euler(u + e * f, dx) - f) / e


def jf_fz(u, f, dx, w, wdot=None):
    e = 1e-7 * (1 + np.linalg.norm(u)) / np.linalg.norm(f)
    w2 = w if wdot is None else R.wcomb((w, wdot), (1.0, e))
    return (SF.f_frozen(u + e * f, dx, w2) - SF.f_frozen(u, dx, w)) / e


res = {"doc": __doc__, "rows": []}
for base in ("spot_c", "spot03_c", "spot02_c"):
    for cc in (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0):
        c = C.cell(base + "%g" % cc)
        dt, dx = c["dt"], c["dx"]
        un1, un = c["state"](-dt), c["state"](0.0)
        u1 = c["state"](dt)           # exact translation (spot): the true solution, not the semi-discrete one
        f1 = EU.f_euler(u1, dx)
        wn, wm1, w1 = SF.weights_at(un), SF.weights_at(un1), SF.weights_at(u1)
        a = f1 - SF.f_frozen(u1, dx, wn)
        b = jf_full(u1, f1, dx) - jf_fz(u1, f1, dx, w1)
        wdot = R.wcomb((wn, wm1), (1 / dt, -1 / dt))
        bX = jf_full(u1, f1, dx) - jf_fz(u1, f1, dx, w1, wdot)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cosab = float(np.vdot(a, b) / (na * nb)) if na * nb > 0 else None
        vR1 = (29 / 48) * a / dt - (1 / 8) * b
        vR3 = -(1 / 8) * b
        row = {"cell": base + "%g" % cc, "dt": dt, "|a|": na, "|b|": nb, "|a|/(dt|b|)": na / (dt * nb),
               "cos(a,b)": cosab, "|bX|/|b|": float(np.linalg.norm(bX) / nb),
               "pred_|lag R3|/|lag R1|": float(np.linalg.norm(vR3) / np.linalg.norm(vR1)),
               "pred_cos(lag R3, lag R1)": float(np.vdot(vR3, vR1) / np.linalg.norm(vR3) / np.linalg.norm(vR1)),
               "|f1|": float(np.linalg.norm(f1)), "|b|/|Jf|": float(nb / np.linalg.norm(jf_full(u1, f1, dx)))}
        res["rows"].append(row)
        print({k: (round(v, 4) if isinstance(v, float) and abs(v) > 1e-3 else v) for k, v in row.items()}, flush=True)
json.dump(res, open(os.path.join(OUT, "lagcheck.json"), "w"), indent=1)

"""E27 A2 cross-check: the scalar (Prothero-Robinson) model of the step, rational vs exact weights, and any candidate set.

Model: u' = lamL u + N(u, t),  N = lamN u + g(t),  g = phi' - (lamL + lamN) phi,  exact solution u = phi(t) = cos(omega t), omega in {1, 10}
(smooth, non-stiff; the stiff part lamL only enters through the coupling - the classic order-reduction test).
lamL = -1e4 (fixed), dt = |x| / 1e4, x = dt lamL;  lamN in {0, 0.3 i}.
Step (chord converged = the scalar implicit equation solved exactly; Ndot along the solution = lamN f + g'):
   E u - dt (E W1) N(u, t1) - dt^2 (E Wd) Ndot(u, t1) = P u_n + dt (E Wn) N_n + dt (E Wm) N_{n-1}
   with (P, E W) = the running polynomials, or E e^x and E W^exact (exact phi weights), or a candidate set.
Readings (start from the exact u_0 = phi(0), u_1 = phi(dt)):
   ladder: 20 steps at dt, error at 21 dt; slope over the ladder = p + 1
   pair  : the same end time with 41 steps at dt/2 (from u_1 = u(dt/2)): order = log2(e(dt)/e(dt/2))
   fixedT: global error at T = 1 (n = round(1/dt) steps; dt adjusted) and the order between consecutive dt
Usage: python a2_scalar.py [weights-json ...]  -> ../results/A2/scalar.json  (extra sets: json files with keys
       E, P, Wnp1, Wn, Wnm1, Wd = coefficient lists in x, constant first; "name")
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e27_step1d as S27  # noqa: E402

W8 = S27.W8
E27 = S27.E27
RES = os.path.join(E27, "results", "A2")
os.makedirs(RES, exist_ok=True)
LAML = -1e4
XS = (2.0, 8.0, 34.0, 150.0, 600.0)


def pv(cs, z):
    acc = 0.0 * z + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def running_set():
    return {"name": "running", "E": list(W8.ECO), "P": list(W8.PCO), "Wnp1": list(W8.WNP1), "Wn": list(W8.WN),
            "Wnm1": list(W8.WNM1), "Wd": list(W8.WD)}


def weights_of(ws, x):
    """(R, W1, Wn, Wm, Wd) divided by E, at real x."""
    if ws == "exact":
        e, W = S27.exact_weights_scalar(x)
        return e, W["Wnp1"], W["Wn"], W["Wnm1"], W["Wd"]
    E = pv(ws["E"], x)
    return tuple(pv(ws[k], x) / E for k in ("P", "Wnp1", "Wn", "Wnm1", "Wd"))


OMEGA = [1.0]


def march(ws, dt, n, lamN, lamL=LAML):
    w = OMEGA[0]
    phi = lambda t: np.cos(w * t)
    dphi = lambda t: -w * np.sin(w * t)
    ddphi = lambda t: -w * w * np.cos(w * t)
    lam = lamL + lamN
    g = lambda t: dphi(t) - lam * phi(t)
    dg = lambda t: ddphi(t) - lam * dphi(t)
    R, W1, Wn, Wm, Wd = weights_of(ws, dt * lamL)
    um, u = complex(phi(0.0)), complex(phi(dt))
    t = dt
    N = lambda v, s: lamN * v + g(s)
    for _ in range(n):
        t1 = t + dt
        # u - dt W1 (lamN u + g1) - dt^2 Wd (lamN (lam u + g1) + g1') = rhs
        rhs = R * u + dt * Wn * N(u, t) + dt * Wm * N(um, t - dt)
        rhs += dt * W1 * g(t1) + dt ** 2 * Wd * (lamN * g(t1) + dg(t1))
        coef = 1.0 - dt * W1 * lamN - dt ** 2 * Wd * lamN * lam
        um, u, t = u, rhs / coef, t1
    return abs(u - phi(t)), t


def study(ws, lamN):
    out = {"ladder": [], "fixedT": []}
    for X in XS:
        dt = X / abs(LAML)
        e1, T = march(ws, dt, 20, lamN)
        e2, T2 = march(ws, dt / 2, 41, lamN)          # same end time 21 dt
        assert abs(T2 - T) < 1e-12 * T, (T, T2)
        out["ladder"].append({"x": X, "dt": dt, "err20": e1, "err40_half": e2,
                              "order_pair": float(np.log2(e1 / e2)) if e1 > 0 and e2 > 0 else None})
    for i in range(1, len(XS)):
        a, b = out["ladder"][i - 1], out["ladder"][i]
        if a["err20"] > 0 and b["err20"] > 0:
            b["ladder_slope_from_prev"] = float(np.log(b["err20"] / a["err20"]) / np.log(b["dt"] / a["dt"]))
            b["ladder_order_slope_minus_1"] = b["ladder_slope_from_prev"] - 1.0
    for X in XS:
        n = max(1, int(round(1.0 / (X / abs(LAML)))))
        dt = 1.0 / n
        e, _ = march(ws, dt, n - 1, lamN)
        out["fixedT"].append({"x_nominal": X, "x": dt * abs(LAML), "dt": dt, "n": n, "err_T1": e})
    for i in range(1, len(XS)):
        a, b = out["fixedT"][i - 1], out["fixedT"][i]
        b["order_from_prev"] = (float(np.log(b["err_T1"] / a["err_T1"]) / np.log(b["dt"] / a["dt"]))
                                if a["err_T1"] > 0 and b["err_T1"] > 0 else None)
    return out


def main(extra):
    sets = [running_set(), "exact"] + [json.load(open(p)) for p in extra]
    res = {"doc": __doc__, "lamL": LAML, "sets": {}}
    for om, ws in [(om, ws) for om in (1.0, 10.0) for ws in sets]:
        OMEGA[0] = om
        name = (ws if ws == "exact" else ws["name"]) + "_omega%g" % om
        res["sets"][name] = {}
        for lamN in (0.0, 0.3j):
            st = study(ws, lamN)
            res["sets"][name]["lamN=%s" % lamN] = st
            print("%-14s lamN=%-5s " % (name, lamN) + " | ".join(
                "x%g e20 %.2e pair %.2f" % (r["x"], r["err20"], r["order_pair"] or -9) for r in st["ladder"]))
            print("%-14s           fixedT " % "" + " | ".join("x%.3g e %.2e p %s" % (r["x"], r["err_T1"],
                  ("%.2f" % r["order_from_prev"]) if r.get("order_from_prev") is not None else "-") for r in st["fixedT"]))
    tag = "scalar" if not extra else "scalar_" + "_".join(os.path.splitext(os.path.basename(p))[0] for p in extra)
    json.dump(res, open(os.path.join(RES, tag + ".json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1:])

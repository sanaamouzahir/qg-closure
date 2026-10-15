"""X4 numerics item (e): restricted denominator E = (1 - g x)^5, g in [0.25, 0.40] (Opus lead, 2026-10-15).

Main table (order-preserving, the pe_run family): for each g the strict-accuracy + order-4 numerators are UNIQUE (C3), and
P = trunc4(E e^x) is forced (checked exactly per g). So within the scheme's own construction P is not a free parameter;
the only free parameter is g. 'Remez' in this family = the g minimising sup_{(-inf,0]} |P/E - e^x| (golden search).
Reported per g: sup|P/E - e^x| on (-inf,0], max|P/E| on (-inf,0) and its negative lobe, max|P/E(iy)|, A-stability,
principal-error ratio W_om_rat/W_om (= r4_rat/r4_exact) at x = -1..-1e4 and at the limits, max root modulus on the
imaginary z_N axis at a few real z_L (Theorem-3 spot check).
Diagnostic table (NOT order-preserving, never a runner set): P freed except k Taylor conditions (k = 1, 3, 4 of 5),
minimax by LP on a mapped grid, dense re-check; shows what a genuinely Remez-fitted P would buy and what it costs.
Run: python -I x4_e_gamma.py      (RAM < 300 MB)
"""
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_c_estimator as XC  # noqa: E402
import mpmath as mp  # noqa: E402

OUT = os.path.join(X.NUM, "out")
PFLOOR_SUP = 1.4694e-4
GPERUN = 0.2780538411


def E_of(g):
    E = [Fr(1)]
    for _ in range(5):
        E = X.pmul(E, [Fr(1), -Fr(g)])
    return E


def xgrid():
    s = np.linspace(0, 1, 200001)[1:-1]
    x = -s / (1 - s)
    return np.unique(np.concatenate([[0.0], x, -np.logspace(0, 8, 4001)]))


XS = xgrid()
YS = np.unique(np.concatenate([np.linspace(0, 20, 200001), np.logspace(0, 7, 20001)]))


def pvf(c, z):
    r = np.zeros_like(z, dtype=complex if np.iscomplexobj(z) else float)
    for v in reversed(c):
        r = r * z + float(v)
    return r


def sup_err(P, E):
    R = pvf(P, XS) / pvf(E, XS)
    err = np.abs(R - np.exp(XS))
    i = int(np.argmax(err))
    return float(err[i]), float(XS[i]), R


def one(g, full=True):
    E = E_of(g)
    A, b, sizes, _ = X.build(E, (4, 4, 3, 2, 3), "two", order4=True)
    rA, rAb, sol, _ = X.rref_solve(A, b)
    assert sol is not None
    S = X.split(sol, sizes, X.TWO_STEP_BLOCKS)
    trunc4 = [sum(E[i] * Fr(1, math.factorial(k - i)) for i in range(k + 1)) for k in range(5)]
    d = {"g": float(g), "P_is_trunc4_exactly": S["P"] == trunc4}
    sup, xat, R = sup_err(S["P"], E)
    d["sup_err"] = sup
    d["x_at_sup"] = xat
    d["vs_pfloor"] = sup / PFLOOR_SUP
    neg = XS < 0
    d["max_|PE|_neg_axis"] = float(np.max(np.abs(R[neg])))
    d["min_PE_neg_axis"] = float(np.min(R[neg]))
    d["PE_at_-inf_coef_1/x"] = float(S["P"][4] / E[5])
    Ri = np.abs(pvf(S["P"], 1j * YS) / pvf(E, 1j * YS))
    j = int(np.argmax(Ri[1:])) + 1
    d["max_|PE(iy)|_y>0"] = float(Ri[j])
    d["y_at_max"] = float(YS[j])
    d["A_stable_in_L"] = bool(Ri[j] <= 1 + 1e-13)
    # |P/E(iy)|^2 - 1 near 0 (sign of the y^6 term) in mpmath
    with mp.workdps(40):
        Pm = [mp.mpf(v.numerator) / v.denominator for v in S["P"]]
        Em = [mp.mpf(v.numerator) / v.denominator for v in E]
        d["|PE(0.1i)|-1_mp"] = float(abs(X.pval(Pm, mp.mpc(0, 0.1)) / X.pval(Em, mp.mpc(0, 0.1))) - 1)
    if full:
        r4 = XC.r4_poly(E, S)
        EWom = [-v for v in X.trim(r4[1:])]
        rat = {}
        for x in (-1.0, -10.0, -100.0, -1e3, -1e4):
            we = XC.W_exact(XC.OMEGA3, x)
            wr = X.pval([XC.mpf(v) for v in EWom], mp.mpf(x)) / X.pval([XC.mpf(v) for v in E], mp.mpf(x))
            rat["%g" % x] = float(wr / we)
        rat["x->0"] = float(EWom[0] / Fr(7, 60))
        c, pw = XC.laurent_lead(EWom, E)
        rat["x->-inf"] = float(c / -4) if pw == -3 else "power %d" % pw
        d["r4_ratio_rat_over_exact"] = rat
        # Theorem-3 spot check: max root modulus on the imaginary z_N axis
        Sf = {k: [float(v) for v in S[k]] for k in S}
        Sf["E"] = [float(v) for v in E]
        yy = np.concatenate([-np.logspace(-6, 7, 3001)[::-1], [0.0], np.logspace(-6, 7, 3001)])
        sp = {}
        for zL in (0.0, -0.1, -1.0, -10.0, -100.0, -1e3, -1e4):
            C = {k: pvf(Sf[k], np.array([zL]))[0] for k in ("E", "P", "W1", "W0", "Wm", "Wd")}
            zN = 1j * yy
            a = C["E"] - zN * C["W1"] - zN * (zL + zN) * C["Wd"]
            bb = -(C["P"] + zN * C["W0"])
            cc = -zN * C["Wm"]
            disc = np.sqrt(bb * bb - 4 * a * cc + 0j)
            rho = np.maximum(np.abs((-bb + disc) / (2 * a)), np.abs((-bb - disc) / (2 * a)))
            za = np.roots([-C["Wd"], -(C["W1"] + zL * C["Wd"]), C["E"]])
            sp["%g" % zL] = [float(np.max(rho)), float(np.min(np.real(za)))]
        d["thm3_spot_[max_rho_imag_axis, min_Re_a_zero]"] = sp
    return d


def lp_free_P(g, ktaylor, npts=3000):
    """minimax over P (deg 4) of |P/E - e^x| on a mapped grid, with the first ktaylor Taylor coefficients of
    P - E e^x set to zero (k = 5 reproduces trunc4). Returns sup on the dense grid and stability numbers."""
    E = [float(v) for v in E_of(g)]
    s = np.linspace(0, 1, npts + 1)[:-1]
    xs = np.unique(np.concatenate([-s / (1 - s), -np.logspace(0, 7, 400)]))
    Ev = pvf(E, xs)
    V = np.vander(xs, 5, increasing=True) / Ev[:, None]
    ex = np.exp(xs)
    # variables: P0..P4, t ; |V p - ex| <= t
    A_ub = np.vstack([np.hstack([V, -np.ones((len(xs), 1))]), np.hstack([-V, -np.ones((len(xs), 1))])])
    b_ub = np.concatenate([ex, -ex])
    T = [sum(E[i] / math.factorial(k - i) for i in range(k + 1)) for k in range(5)]
    A_eq = np.zeros((ktaylor, 6))
    for k in range(ktaylor):
        A_eq[k, k] = 1.0
    b_eq = np.array(T[:ktaylor])
    res = linprog(np.r_[np.zeros(5), 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq if ktaylor else None,
                  b_eq=b_eq if ktaylor else None, bounds=[(None, None)] * 5 + [(0, None)], method="highs")
    if res.status != 0:
        return {"g": g, "k": ktaylor, "status": res.status}
    P = list(res.x[:5])
    R = pvf(P, XS) / pvf(E, XS)
    Ri = np.abs(pvf(P, 1j * YS) / pvf(E, 1j * YS))
    return {"g": g, "k_taylor_conditions": ktaylor, "P": P, "sup_err_dense": float(np.max(np.abs(R - np.exp(XS)))),
            "max_|PE|_neg": float(np.max(np.abs(R[XS < 0]))), "max_|PE(iy)|": float(np.max(Ri)),
            "order_of_PE_at_0": ktaylor - 1}


def main():
    rep = {"version": "x4n-v1", "pfloor_sup": PFLOOR_SUP}
    gs = list(np.round(np.arange(0.25, 0.40001, 0.0025), 6))
    rows = [one(g, full=(abs(g * 100 - round(g * 100)) < 1e-9 and round(g * 100) % 5 == 0) or g in (0.25, 0.4))
            for g in gs]
    rep["sweep"] = rows
    rep["reference_rows"] = [one(0.2), one(GPERUN)]
    # golden search for g minimising the sup error (the one-parameter 'Remez')
    def f(g):
        E = E_of(g)
        P = [sum(E[i] * Fr(1, math.factorial(k - i)) for i in range(k + 1)) for k in range(5)]
        return sup_err(P, E)[0]
    r = minimize_scalar(f, bounds=(0.15, 0.5), method="bounded", options={"xatol": 1e-7})
    rep["g_opt"] = {"g": float(r.x), "sup": float(r.fun), "row": one(float(r.x))}
    rep["summary"] = {"sup_range_on_[0.25,0.40]": [min(d["sup_err"] for d in rows), max(d["sup_err"] for d in rows)],
                      "all_A_stable_in_L": all(d["A_stable_in_L"] for d in rows),
                      "max_|PE(iy)|_over_sweep": max(d["max_|PE(iy)|_y>0"] for d in rows),
                      "all_P_trunc4": all(d["P_is_trunc4_exactly"] for d in rows)}
    diag = []
    for g in (0.25, GPERUN, 0.30, 0.35, 0.40):
        for k in (1, 3, 4, 5):
            diag.append(lp_free_P(g, k))
    rep["diagnostic_free_P_LP"] = diag
    with open(os.path.join(OUT, "x4_e_gamma.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "sweep"}, indent=1, default=str))
    for d in rows:
        print("g=%.4f sup=%.3e (x %.2f) x%.1f pfloor  max|PE|neg=%.3e minPE=%.2e  max|PE(iy)|=%.6f  A=%s" % (
            d["g"], d["sup_err"], d["x_at_sup"], d["vs_pfloor"], d["max_|PE|_neg_axis"], d["min_PE_neg_axis"],
            d["max_|PE(iy)|_y>0"], d["A_stable_in_L"]))


if __name__ == "__main__":
    main()

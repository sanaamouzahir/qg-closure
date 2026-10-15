"""X4 numerics: generic analysis of an rHEM2 set for an arbitrary denominator E (Opus lead, 2026-10-15).

analyse(Efr, label) with Efr exact (Fractions) on a feasible E:
  numerators by exact solve (stiff-decay pattern (d-1, d-1, d-2, d-3, d-2)), poles, max|P/E(iy)|, max|P/E| on x <= 0,
  sup|P/E - e^x| on [-2000, 0] and (-inf, 0], A(alpha) of P/E, A-stability in z_N for real z_L (imaginary-axis scan +
  zeros of a(z_N)), sum-stability (boundary-locus deficit, real x down to -1e4 and complex x; critical angle by
  bisection), principal-error ratio W_om_rat/W_om on [-1e4, 0] (EW_om = -r4/x), HEM-S numerators for the same E.
"""
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import mpmath as mp
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_c_estimator as XC  # noqa: E402

KEYS = ("E", "P", "W1", "W0", "Wm", "Wd")


def numerators(Efr, kind="two"):
    d = len(Efr) - 1
    if kind == "two":
        degs = (d - 1, d - 1, d - 2, d - 3, d - 2)
        names = X.TWO_STEP_BLOCKS
    else:                                              # HEM-S one-step: (P, W1, W0, Wd0, Wd1) analog of (4,4,3,2,3)
        degs = (d - 1, d - 1, d - 2, d - 3, d - 2)
        names = X.ONE_STEP_BLOCKS
    A, b, sizes, _ = X.build(Efr, tuple(max(v, -1) for v in degs), kind, order4=True, rows_deg=d + 3)
    rA, rAb, sol, null = X.rref_solve(A, b)
    info = {"degs": degs, "rank_A": rA, "rank_Ab": rAb, "family_dim": null if rA == rAb else None}
    if sol is None:
        return None, info
    return X.split(sol, sizes, names), info


def pv(c, z):
    r = 0j * np.asarray(z)
    for v in reversed(c):
        r = r * z + v
    return r


def _C(Sf, x):
    return {k: complex(pv(Sf[k], x)) if len(Sf[k]) else 0j for k in KEYS}


def rho(C, x, z):
    a = C["E"] - z * C["W1"] - z * (x + z) * C["Wd"]
    b = -(C["P"] + z * C["W0"])
    c = -z * C["Wm"]
    d = np.sqrt(b * b - 4 * a * c + 0j)
    sg = np.where(np.real(np.conj(b) * d) >= 0, 1.0, -1.0)
    q = -0.5 * (b + sg * d)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(q != 0, c / q, 0)
    return np.maximum(np.abs(q / a), np.abs(r2))


def locus_deficit(Sf, x, n=2880):
    C = _C(Sf, x)

    def zs(th):
        zeta = np.exp(1j * th)
        A2 = -C["Wd"] * zeta ** 2
        A1 = -(C["W1"] + x * C["Wd"]) * zeta ** 2 - C["W0"] * zeta - C["Wm"]
        A0 = C["E"] * zeta ** 2 - C["P"] * zeta
        dd = np.sqrt(A1 * A1 - 4 * A2 * A0 + 0j)
        return (-A1 + dd) / (2 * A2), (-A1 - dd) / (2 * A2)
    th = np.linspace(-np.pi, np.pi, n, endpoint=False)
    z1, z2 = zs(th)
    re = np.minimum(z1.real, z2.real)
    i = int(np.argmin(re))
    best = float(re[i])
    for br in (0, 1):
        r = minimize_scalar(lambda t: zs(np.array([t]))[br][0].real, bounds=(th[i] - 2 * np.pi / n,
                            th[i] + 2 * np.pi / n), method="bounded", options={"xatol": 1e-14})
        best = min(best, float(r.fun))
    return (best + np.real(x)) / max(1.0, abs(x))


def analyse(Efr, label, crit=True):
    out = {"label": label, "E": [float(v) for v in Efr]}
    S, info = numerators(Efr)
    out["numerators_info"] = info
    if S is None:
        return out, None
    Sf = {k: [float(v) for v in S[k]] for k in S}
    Sf["E"] = [float(v) for v in Efr]
    out["W_at_0"] = {k: str(S[k][0]) for k in ("W1", "W0", "Wm", "Wd") if S[k]}
    m = len(Efr) - 1
    trunc = [sum(Efr[i] * Fr(1, math.factorial(k - i)) for i in range(min(k, m) + 1)) for k in range(m)]
    out["P_is_trunc"] = S["P"] == trunc
    poles = np.roots(Sf["E"][::-1])
    out["poles"] = [[float(p.real), float(p.imag)] for p in poles]
    out["min_Re_pole"] = float(np.min(poles.real))
    yy = np.unique(np.concatenate([np.linspace(0, 40, 400001), np.logspace(1.6, 7, 20001)]))
    Ri = np.abs(pv(Sf["P"], 1j * yy) / pv(Sf["E"], 1j * yy))
    out["max_|PE(iy)|_y>0"] = float(Ri[1:].max())
    xg = -np.unique(np.concatenate([np.linspace(0, 40, 400001), np.logspace(1.6, 8, 20001)]))
    Rn = np.real(pv(Sf["P"], xg) / pv(Sf["E"], xg))
    err = np.abs(Rn - np.exp(xg))
    out["max_|PE|_neg"] = float(np.max(np.abs(Rn)))
    out["min_PE_neg"] = float(np.min(Rn))
    out["sup_err_[-2000,0]"] = float(np.max(err[xg >= -2000]))
    out["sup_err_(-inf,0]"] = float(np.max(err))
    # exactness |P/E(iy)|^2 <= 1 as a polynomial certificate: |E(iy)|^2 - |P(iy)|^2 >= 0 for all y (exact coefficients)
    import sympy as sp
    y = sp.symbols("y", real=True)
    Ey = sum(sp.Rational(v.numerator, v.denominator) * (sp.I * y) ** k for k, v in enumerate(Efr))
    Py = sum(sp.Rational(v.numerator, v.denominator) * (sp.I * y) ** k for k, v in enumerate(S["P"]))
    D = sp.expand(sp.expand(Ey * sp.conjugate(Ey)) - sp.expand(Py * sp.conjugate(Py)))
    Yv = sp.symbols("Y", positive=True)
    DY = sp.Poly(sp.expand(D).subs(y, sp.sqrt(Yv)), Yv)          # even polynomial in y -> polynomial in Y = y^2
    cY = DY.all_coeffs()[::-1]
    m0 = next(i for i, c in enumerate(cY) if c != 0)
    DYr = sp.Poly(sum(c * Yv ** (i - m0) for i, c in enumerate(cY) if i >= m0), Yv)
    npos = len([r for r in sp.real_roots(DYr) if r > 0])
    out["imag_axis_certificate"] = {"|E(iy)|^2-|P(iy)|^2 = Y^m * Q(Y), m": m0,
                                    "Q_coeffs_float": [float(c) for c in DYr.all_coeffs()[::-1]],
                                    "Q_positive_real_roots_exact_count": npos,
                                    "Q(0)_sign": int(sp.sign(DYr.eval(0))),
                                    "certified_|PE(iy)|<=1": bool(npos == 0 and DYr.eval(0) > 0)}
    # A(alpha) of P/E
    alpha = 90.0
    rr = np.logspace(-4, 6, 4001)
    for ang in np.arange(90.0, 0, -0.01):
        z = rr * np.exp(1j * np.deg2rad(180 - ang))
        if np.max(np.abs(pv(Sf["P"], z) / pv(Sf["E"], z))) <= 1 + 1e-12:
            alpha = float(ang)
            break
    out["A_alpha_PE_deg"] = alpha
    # A-stability in z_N for real z_L
    Y = np.concatenate([-np.logspace(-6, 7, 4001)[::-1], [0.0], np.logspace(-6, 7, 4001)])
    worst = 0.0
    zLs = np.concatenate([[0.0], -np.logspace(-4, 4, 161)])
    rhos = []
    amin = 1e9
    for zL in zLs:
        C = _C(Sf, zL)
        r = rho(C, zL, 1j * Y)
        rhos.append(float(np.max(r)))
        za = np.roots([-C["Wd"], -(C["W1"] + zL * C["Wd"]), C["E"]]) if abs(C["Wd"]) > 0 else np.array([np.inf])
        amin = min(amin, float(np.min(np.real(za))))
    out["zN_Astab_real_zL"] = {"max_rho_excl_zL0": float(max(rhos[1:])), "rho_zL0": rhos[0],
                               "monotone": bool(np.all(np.diff(rhos) <= 1e-13)), "min_Re_a_zero": amin}
    # sum stability: real x
    out["sum_real_min_rel_deficit"] = float(min(locus_deficit(Sf, x) for x in
                                                [0.0, -1e-2, -0.1, -0.5, -1, -2, -5, -10, -30, -100, -1e3, -1e4]))
    if crit:
        def worst_def(phi):
            return min(locus_deficit(Sf, r * (-math.cos(math.radians(phi)) + 1j * math.sin(math.radians(phi))), 1440)
                       for r in np.logspace(-2, 3, 401))
        scan = {str(a): worst_def(a) for a in (30, 60, 70, 75, 80, 85, 88)}
        out["sum_complex_min_rel_deficit_by_angle"] = scan
        lo, hi = 0.0, 90.0
        for a in sorted(float(k) for k in scan):
            if scan[str(int(a))] < -1e-10:
                hi = a
                break
            lo = a
        if hi < 90:
            while hi - lo > 1e-3:
                mid = 0.5 * (lo + hi)
                if worst_def(mid) < -1e-10:
                    hi = mid
                else:
                    lo = mid
        out["sum_stability_critical_angle_deg"] = [lo, hi]
    # principal-error ratio
    r4 = XC.r4_poly(Efr, S)
    assert r4[0] == 0
    EWom = [-v for v in X.trim(r4[1:])]
    rat = []
    for e in range(-120, 81):
        x = -mp.mpf(10) ** (e / 20)
        we = XC.W_exact(XC.OMEGA3, x)
        wr = X.pval([XC.mpf(v) for v in EWom], x) / X.pval([XC.mpf(v) for v in Efr], x)
        rat.append(float(wr / we))
    out["r4_ratio_range_[-1e4,0)"] = [min(rat), max(rat)]
    out["r4_ratio_at_0"] = float(EWom[0] / Fr(7, 60))
    out["EW_om"] = [float(v) for v in EWom]
    S1, info1 = numerators(Efr, "one")
    out["HEM_S_info"] = info1
    return out, {"S": S, "Sf": Sf, "EWom": EWom, "HEMS": S1}

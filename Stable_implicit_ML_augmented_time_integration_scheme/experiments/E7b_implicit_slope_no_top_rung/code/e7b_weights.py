"""E7b check 1: re-fit of the slope-weight numerator (EW_d)(x), x = dt L.  Laptop CPU, sympy + mpmath (50 digits).

Conventions (verified here, not assumed):
  psi_m(x) = int_0^1 e^{theta x} theta^m / m! dtheta,  psi_m(0) = 1/(m+1)!
  exact weights (Hermite cubic through N_{n+1}, Ndot_{n+1}, N_n, N_{n-1}; E6 spec 2.7, e6_weights.py docstring):
    W_{n+1} = psi0 - 7/2 psi2 + 9/2 psi3,  W_n = 4 psi2 - 6 psi3,  W_{n-1} = -1/2 psi2 + 3/2 psi3,
    W_d = -psi1 + 3 psi2 - 3 psi3,          W_4 = psi4 + 1/6 psi2 - 3/4 psi3
  x = 0 values must be 29/48, 5/12, -1/48, -1/8, 7/1440 (asserted below in exact rationals).
  E(x) = (1 - gamma x)^5, gamma = root of [x^5](E e^x) = 0 near 0.278053841136.
  Running numerator (EW_d)(x) = -T3(E psi1) + 3 T2(E psi2) - 3 T1(E psi3)   (T_k = Taylor polynomial of degree k),
  re-derived here independently and compared with E6b's e6_weights.json (cross-boundary check, lesson L008).

Order condition for the slope weight alone: changing the numerator by delta(x) adds dt^2 delta(dt L) Ndot to the step,
so the local error stays O(dt^6) only if delta = O(x^4): the coefficients c0..c3 of the running numerator are fixed.
(With the top rung removed the step already has a local error 7/1440 dt^5 N^(4), i.e. order 4 globally; see report.)

Refit A (primary, spec 'same order conditions'): degree 4, c0..c3 = running, c4 chosen as the rounded minimiser of
max |W_d^refit - W_d^exact| over x in [-100, 0], subject to strict negativity on x < 0 (c4 < c4_crit).
Option B (reported, relaxes the x^3 condition): degree 3, c3 := gamma^5, which makes W_d ~ -1/x^2 like the exact
weight; this changes the local error at O(dt^5), the same order as the error already introduced by dropping the top
rung.
"""
import json
import os
import sys
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 50
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
E6B_CODE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E6b_stabilised_step", "code")
E6B_JSON = os.path.join(E6B_CODE, "e6_weights.json")

x, g = sp.symbols("x g")
DIG = 40


def _gamma():
    c5 = sp.expand(sp.series((1 - g * x) ** 5 * sp.exp(x), x, 0, 6).removeO()).coeff(x, 5)
    r = [q for q in sp.Poly(c5, g).nroots(n=DIG) if abs(sp.im(q)) < 1e-30 and abs(sp.re(q) - 0.278053841136) < 1e-9]
    assert len(r) == 1
    return sp.re(r[0])


def _psi_series(m, n):
    return sum(x ** j / (sp.factorial(j) * (m + j + 1) * sp.factorial(m)) for j in range(n + 1))


def _taylor(expr, deg):
    return sp.Poly(sp.expand(sp.series(expr, x, 0, deg + 1).removeO()), x)


def derive():
    gam = _gamma()
    E = sp.expand((1 - gam * x) ** 5)
    T = lambda m, d: _taylor(E * _psi_series(m, 8), d)
    running = -T(1, 3) + 3 * T(2, 2) - 3 * T(3, 1)
    c_run = [sp.N(c, DIG) for c in running.all_coeffs()[::-1]]
    # exact x=0 values in rationals (psi_m(0) = 1/(m+1)!)
    p0 = [Fr(1, 1), Fr(1, 2), Fr(1, 6), Fr(1, 24), Fr(1, 120)]
    w0 = {"Wnp1": p0[0] - Fr(7, 2) * p0[2] + Fr(9, 2) * p0[3], "Wn": 4 * p0[2] - 6 * p0[3],
          "Wnm1": -Fr(1, 2) * p0[2] + Fr(3, 2) * p0[3], "Wd": -p0[1] + 3 * p0[2] - 3 * p0[3],
          "W4": p0[4] + Fr(1, 6) * p0[2] - Fr(3, 4) * p0[3]}
    want = {"Wnp1": Fr(29, 48), "Wn": Fr(5, 12), "Wnm1": Fr(-1, 48), "Wd": Fr(-1, 8), "W4": Fr(7, 1440)}
    assert w0 == want, w0
    # cross-boundary check against E6b's stored json (independent derivation, e6_weights_derive.py)
    stored = [mp.mpf(s) for s in json.load(open(E6B_JSON))["coeffs"]["Wd"]]
    worst = max(abs(mp.mpf(str(a)) - b) for a, b in zip(c_run, stored))
    assert worst < mp.mpf("1e-28"), worst
    # Taylor of E * W_d(exact) for reference
    t_ex = [sp.N(c, DIG) for c in _taylor(E * (-_psi_series(1, 10) + 3 * _psi_series(2, 10) - 3 * _psi_series(3, 10)),
                                          5).all_coeffs()[::-1]]
    return gam, c_run, t_ex, w0, float(worst)


def psi_mp(z):
    z = mp.mpf(z)
    if z == 0:
        return [mp.mpf(1) / mp.factorial(m + 1) for m in range(5)]
    if abs(z) < 1:
        return [mp.nsum(lambda j: z ** j / (mp.factorial(j) * (m + j + 1)), [0, mp.inf]) / mp.factorial(m) for m in
                range(5)]
    ps = [(mp.e ** z - 1) / z]
    for m in range(1, 5):
        ps.append(mp.e ** z / (z * mp.factorial(m)) - ps[-1] / z)
    return ps


def exact_W(z):
    p = psi_mp(z)
    return {"Wnp1": p[0] - mp.mpf(7) / 2 * p[2] + mp.mpf(9) / 2 * p[3], "Wn": 4 * p[2] - 6 * p[3],
            "Wnm1": -p[2] / 2 + mp.mpf(3) / 2 * p[3], "Wd": -p[1] + 3 * p[2] - 3 * p[3],
            "W4": p[4] + p[2] / 6 - mp.mpf(3) / 4 * p[3], "eL": mp.e ** mp.mpf(z)}


def _neg_on_negative_axis(coeffs):
    """True iff sum c_k x^k < 0 for every x < 0: no real root in (-inf, 0) and value at -1 negative (sympy real roots
    of the polynomial with 40-digit coefficients rationalised)."""
    P = sp.Poly([sp.Rational(str(c)) for c in coeffs[::-1]], x)
    roots = [r for r in sp.real_roots(P) if r < 0]
    return (len(roots) == 0 and P.eval(-1) < 0), [float(r) for r in roots]


def main():
    gam, c_run, t_ex, w0, worst = derive()
    c_run_f = [float(c) for c in c_run]
    E = lambda z: (1 - float(gam) * z) ** 5
    # where the running numerator turns positive
    ok_run, roots_run = _neg_on_negative_axis(c_run)
    # c4 critical: c4 < min_{y>0} q(y)/y^4, q(y) = -(c0 - c1 y + c2 y^2 - c3 y^3)
    f = lambda y: -(c_run[0] - c_run[1] * y + c_run[2] * y ** 2 - c_run[3] * y ** 3) / y ** 4
    ys = np.linspace(0.5, 200, 200000)
    i = int(np.argmin([float(f(mp.mpf(v))) for v in ys[::100]]) * 100)
    ycrit = mp.findroot(lambda y: mp.diff(lambda t: f(t), y), mp.mpf(ys[i]))
    c4crit = f(ycrit)
    # minimax-abs fit of c4 on [-100, 0]
    zs = -np.concatenate([np.linspace(0.01, 10, 1000), np.linspace(10, 100, 901)[1:]])
    exv = np.array([float(exact_W(z)["Wd"]) for z in zs])
    base = sum(c * zs ** k for k, c in enumerate(c_run_f))
    Ez = E(zs)
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda c4: np.abs((base + c4 * zs ** 4) / Ez - exv).max(), bounds=(-0.01, float(c4crit)),
                          method="bounded", options={"xatol": 1e-14})
    c4 = sp.Rational(-59, 50000)   # rounded minimiser (objective flat: see c4_fit_sensitivity)
    assert abs(float(c4) - res.x) < 2e-6, res.x
    cA = list(c_run) + [sp.N(c4, DIG)]
    okA, rA = _neg_on_negative_axis(cA)
    assert okA, rA
    cB = list(c_run[:3]) + [sp.N(gam ** 5, DIG)]
    okB, rB = _neg_on_negative_axis(cB)
    assert okB, rB
    sens = {str(v): float(np.abs((base + v * zs ** 4) / Ez - exv).max()) for v in
            (float(c4crit) * 1.01, -1.0e-3, float(c4), res.x, -1.4e-3, -2e-3)}
    table = []
    for z in (0, -2, -5, -10, -22, -50, -100, -1000):
        ev = exact_W(z)
        Ev = (1 - gam * z) ** 5
        row = {"x": z, "exact": float(ev["Wd"]),
               "refit_A": float(sum(c * z ** k for k, c in enumerate(cA)) / Ev),
               "option_B": float(sum(c * z ** k for k, c in enumerate(cB)) / Ev),
               "running": float(sum(c * z ** k for k, c in enumerate(c_run)) / Ev)}
        table.append(row)
    # exact W_d < 0 for all x < 0 (dense check + asymptote -1/x^2)
    zz = -np.logspace(-4, 4, 4001)
    wd_ex = np.array([float(exact_W(z)["Wd"]) for z in zz])
    out = {
        "gamma": str(sp.N(gam, DIG)), "gamma5": str(sp.N(gam ** 5, DIG)),
        "x0_values_exact_rational": {k: str(v) for k, v in w0.items()},
        "running_Wd_numerator": [str(c) for c in c_run],
        "running_vs_E6b_json_max_abs_diff": worst,
        "running_numerator_negative_roots": roots_run,
        "taylor5_of_E_times_exact_Wd": [str(c) for c in t_ex],
        "c4_critical": str(c4crit), "c4_critical_at_x": -float(ycrit),
        "c4_minimax_abs_fit": res.x, "c4_minimax_abs_err": float(res.fun), "c4_fit_sensitivity": sens,
        "refit_A_numerator": [str(c) for c in cA], "refit_A_c4_rational": "-59/50000",
        "refit_A_negative_roots": rA,
        "option_B_numerator": [str(c) for c in cB], "option_B_negative_roots": rB,
        "Wd_table": table,
        "exact_Wd_negative_all_x<0": bool((wd_ex < 0).all()), "exact_Wd_max_on_grid": float(wd_ex.max()),
        "exact_Wd_times_x2_at_-1e4": float(wd_ex[-1] * zz[-1] ** 2),
        "grid_exact_negativity": "4001 log-spaced x in [-1e4, -1e-4]",
    }
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "e7b_weights.json"), "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(RES, "check1_Wd_table.csv"), "w", newline="\n") as fh:
        fh.write("x,exact,refit_A,option_B,running\n")
        for r in table:
            fh.write("%g,%.6e,%.6e,%.6e,%.6e\n" % (r["x"], r["exact"], r["refit_A"], r["option_B"], r["running"]))
    print(json.dumps({k: v for k, v in out.items() if k != "Wd_table"}, indent=1))
    for r in table:
        print(r)


if __name__ == "__main__":
    main()

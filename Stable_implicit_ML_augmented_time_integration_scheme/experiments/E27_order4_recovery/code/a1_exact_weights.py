"""E27 A1: exact (phi-function) weights of the implicit-slope step, derived symbolically from the cubic Hermite
interpolant of N, and checked.

Exact step for u' = L u + N(t) (variation of constants), x = dt L, s = (t - t_n)/dt:
    u_{n+1} = e^x u_n + dt int_0^1 e^{(1-s) x} p(s) ds,
p = cubic Hermite interpolant through N_{n-1} (s = -1), N_n (s = 0), N_{n+1} (s = 1) and dt Ndot_{n+1} (slope at s = 1).
Writing p = N_{n+1} b1 + N_n bn + N_{n-1} bm + dt Ndot_{n+1} bd (Lagrange-Hermite basis), the exact weights are
    W_X(x) = int_0^1 e^{(1-s) x} b_X(s) ds,   W_d multiplies dt^2 Ndot_{n+1}.
With the standard phi_k(x) = int_0^1 e^{(1-s) x} s^{k-1}/(k-1)! ds (phi_1 = (e^x-1)/x = the spec's "phi_0"),
int_0^1 e^{(1-s)x} s^k ds = k! phi_{k+1}(x).

Checks (written to ../results/A1/a1_exact_weights.json):
 (a) x -> 0 values = 29/48, 5/12, -1/48, -1/8 (exact rationals);
 (b) the four joint moment conditions on record (E7b / E8 e8_gate.py) with E = (1 - gamma x)^5 and numerators
     n_X = E W_X:  R0 = n1+nn+nm - E psi0, R1 = -nn-2nm+nd + E psi1, R2 = (nn+4nm)/2 - E psi2, R3 = (-nn-8nm)/6 + E psi3,
     psi_m(x) = sum_j x^j/(j!(m+j+1)m!).  For the exact weights every R_m must vanish IDENTICALLY (all Taylor
     coefficients to x^12; also checked symbolically without the series: R_m / E simplifies to 0);
 (c) the exact weights agree with the psi-combination formulas recorded in E6 (e6_weights.exact_weights) at
     x in {-1, -22, -1000} (independent artefact, lesson L008);
 (d) the E-multiplied Taylor expansions of the exact weights agree with the RUNNING numerators to the orders the
     joint conditions require (n1: x^0..x^1, nn, nm: x^0..x^1 + the joint combos, nd: x^0..x^1), and the first
     mismatching coefficient is reported per numerator (where rational != exact in the Taylor sense);
 (e) P - E e^x: running P matches E e^x through x^5 (the record says order 6);
 (f) local error constant: the Hermite quadrature error term for N^(4) is (7/1440) dt^5 N^(4) at x = 0
     (W4 = int_0^1 (s+1) s (s-1)^2 / 24 ds ... computed here from the interpolation remainder).
"""
import json
import os
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
OUT = os.path.join(E27, "results", "A1")
os.makedirs(OUT, exist_ok=True)
sys.path.append(os.path.join(EXP, "E8_implicit_slope_first_march", "code"))

s, x = sp.symbols("s x")
NT = 13


def hermite_basis():
    """Basis of cubics p(s) with p(-1)=a_m, p(0)=a_n, p(1)=a_1, p'(1)=a_d."""
    c = sp.symbols("c0:4")
    p = sum(c[k] * s ** k for k in range(4))
    out = {}
    for name, vals in (("Wnp1", (0, 0, 1, 0)), ("Wn", (0, 1, 0, 0)), ("Wnm1", (1, 0, 0, 0)), ("Wd", (0, 0, 0, 1))):
        eqs = [p.subs(s, -1) - vals[0], p.subs(s, 0) - vals[1], p.subs(s, 1) - vals[2],
               sp.diff(p, s).subs(s, 1) - vals[3]]
        sol = sp.solve(eqs, c)
        out[name] = sp.expand(p.subs(sol))
    return out


def phi(k):
    """standard phi_k(x), k >= 1, closed form."""
    if k == 0:
        return sp.exp(x)
    return sp.simplify((phi(k - 1) - sp.Rational(1, sp.factorial(k - 1))) / x)


def exact_weight(b):
    """int_0^1 e^{(1-s)x} b(s) ds for a polynomial b, through phi_{k+1}."""
    poly = sp.Poly(b, s)
    tot = 0
    for (k,), ck in poly.terms():
        tot += ck * sp.factorial(k) * phi(k + 1)
    return sp.simplify(tot)


def taylor(expr, n=NT):
    ser = sp.series(expr, x, 0, n).removeO()
    return [sp.nsimplify(sp.expand(ser).coeff(x, k)) for k in range(n)]


def main():
    basis = hermite_basis()
    W = {k: exact_weight(b) for k, b in basis.items()}
    res = {"hermite_basis": {k: str(v) for k, v in basis.items()},
           "exact_weights_closed_form": {k: str(v) for k, v in W.items()}}
    # (a) x -> 0
    lim = {k: sp.nsimplify(sp.limit(v, x, 0)) for k, v in W.items()}
    want = {"Wnp1": sp.Rational(29, 48), "Wn": sp.Rational(5, 12), "Wnm1": sp.Rational(-1, 48), "Wd": sp.Rational(-1, 8)}
    res["a_x0_values"] = {k: str(v) for k, v in lim.items()}
    res["a_ok"] = all(lim[k] == want[k] for k in want)
    # (b) joint conditions with E = (1 - g x)^5, g symbolic (identity must hold for every gamma)
    g = sp.symbols("gamma", positive=True)
    E = (1 - g * x) ** 5
    psi = [sum(x ** j / (sp.factorial(j) * (m + j + 1) * sp.factorial(m)) for j in range(NT + 2)) for m in range(4)]
    # closed-form psi_m(x) = int_0^1 e^{s x} s^m/m! ds by the recursion psi_0 = (e^x-1)/x, psi_m = e^x/(x m!) - psi_{m-1}/x
    # (sympy's integrate returns a Piecewise with a spurious x >= 0 branch; the recursion is exact for x != 0)
    psi_closed = [(sp.exp(x) - 1) / x]
    for m in range(1, 4):
        psi_closed.append(sp.exp(x) / (x * sp.factorial(m)) - psi_closed[-1] / x)
    n1, nn, nm, nd = (E * W[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
    Rsym = [sp.simplify((n1 + nn + nm) / E - psi_closed[0]),
            sp.simplify((-nn - 2 * nm + nd) / E + psi_closed[1]),
            sp.simplify((nn + 4 * nm) / (2 * E) - psi_closed[2]),
            sp.simplify((-nn - 8 * nm) / (6 * E) + psi_closed[3])]
    res["b_joint_residuals_closed_form_over_E"] = [str(r) for r in Rsym]
    Rser = []
    for r in Rsym:
        Rser.append([str(c) for c in taylor(r, 10)] if r != 0 else ["0"])
    res["b_joint_residual_taylor_to_x9"] = Rser
    res["b_ok_identically_zero"] = all(r == 0 for r in Rsym)
    # (c) cross-check against the E6 psi-combination formulas
    import e6_weights as W6
    cc = {}
    worst = 0.0
    for z in (-1.0, -22.0, -1000.0, -0.01):
        ex6 = W6.exact_weights(z)
        mine = {k: float(sp.N(v.subs(x, sp.Float(z, 40)), 30)) for k, v in W.items()}
        cc[str(z)] = {k: [mine[k], ex6[k]] for k in mine}
        for k in mine:
            worst = max(worst, abs(mine[k] - ex6[k]) / max(abs(ex6[k]), 1e-300))
    res["c_vs_E6_exact_psi_formulas"] = cc
    res["c_worst_rel"] = worst
    res["c_ok"] = worst < 1e-10
    # (d) E-multiplied Taylor expansions of the exact weights vs the running numerators
    import e8_weights as W8
    gnum = sp.Float(W6.JSON["gamma"], 40)
    Eg = (1 - gnum * x) ** 5
    run = {"Wnp1": W8.DEC["Wnp1"], "Wn": W8.DEC["Wn"], "Wnm1": W8.DEC["Wnm1"], "Wd": W8.DEC["Wd"]}
    dd = {}
    for k in run:
        ex_t = [sp.N(c, 30) for c in sp.series(Eg * W[k], x, 0, 7).removeO().as_poly(x).all_coeffs()[::-1]]
        ex_t = ex_t + [0] * (7 - len(ex_t))
        rn = [sp.Float(str(c), 40) for c in run[k]] + [sp.Float(0)] * (7 - len(run[k]))
        diff = [float(ex_t[i] - rn[i]) for i in range(7)]
        first = next((i for i, d_ in enumerate(diff) if abs(d_) > 1e-20), None)
        dd[k] = {"exact_E_times_W_taylor_x0..x6": [float(c) for c in ex_t], "running_numerator": [float(c) for c in rn],
                 "difference": diff, "first_mismatch_power": first}
    res["d_E_times_exact_vs_running"] = dd
    # joint residual orders of the running set (independent recompute: e8_gate already gates [5,3,3,2])
    # (e) P - E e^x
    Pex = [sp.N(c, 30) for c in sp.series(Eg * sp.exp(x), x, 0, 8).removeO().as_poly(x).all_coeffs()[::-1]]
    Prun = [sp.Float(str(c), 40) for c in W6.CODEC["P"]] + [sp.Float(0)] * 3
    pdiff = [float(Pex[i] - Prun[i]) for i in range(8)]
    res["e_E_exp_minus_P_taylor"] = pdiff
    res["e_first_mismatch_power"] = next((i for i, d_ in enumerate(pdiff) if abs(d_) > 1e-20), None)
    # (f) local error constant: Hermite remainder N^(4)(xi)/4! (s+1) s (s-1)^2, integrated at x = 0
    w4 = sp.integrate((s + 1) * s * (s - 1) ** 2 / 24, (s, 0, 1))
    w4x = sp.simplify(sp.integrate(sp.exp((1 - s) * x) * (s + 1) * s * (s - 1) ** 2 / 24, (s, 0, 1)))
    res["f_hermite_remainder_weight_x0"] = str(w4)
    res["f_hermite_remainder_weight_of_x"] = str(w4x)
    res["f_vs_E6_W4"] = {str(z): [float(sp.N(w4x.subs(x, z), 20)), W6.exact_weights(z)["W4"]] for z in (-1.0, -22.0)}
    # numerical table of exact vs rational on the stiff axis (for the A3 read-out)
    import numpy as np
    tab = []
    for z in (-0.1, -1.0, -2.0, -8.0, -34.0, -150.0, -600.0, -2000.0):
        r = W6.rational_weights(z)
        # option-B W_d (the running set; e6 rational_weights carries the pre-option-B W_d)
        r["Wd"] = (np.polyval(list(W8.WD)[::-1], z) / np.polyval(list(W8.ECO)[::-1], z))
        e = {k: float(sp.N(v.subs(x, sp.Float(z, 40)), 30)) for k, v in W.items()}
        e["PE"] = float(sp.N(sp.exp(sp.Float(z, 40)), 30))
        tab.append({"x": z, "rational": {k: float(np.real(r[k])) for k in ("PE", "Wnp1", "Wn", "Wnm1", "Wd")},
                    "exact": e})
    res["table_rational_vs_exact"] = tab
    res["status"] = "pass" if (res["a_ok"] and res["b_ok_identically_zero"] and res["c_ok"]) else "fail"
    json.dump(res, open(os.path.join(OUT, "a1_exact_weights.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("status", "a_x0_values", "a_ok", "b_joint_residuals_closed_form_over_E",
                                          "b_ok_identically_zero", "c_worst_rel", "e_first_mismatch_power",
                                          "f_hermite_remainder_weight_x0")}, indent=1))
    for k, v in dd.items():
        print(k, "first E*W Taylor mismatch at x^%s" % v["first_mismatch_power"])
    for row in tab:
        print("x=%8g " % row["x"] + " ".join("%s r=%.3e e=%.3e" % (k, row["rational"][k], row["exact"][k])
                                            for k in ("PE", "Wnp1", "Wn", "Wnm1", "Wd")))
    return 0 if res["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())

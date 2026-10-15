"""X4 numerics item (c) + C1 and C4 re-checks (Opus lead, 2026-10-15).

(c) Embedded estimator. Data N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1} (cubic Hermite p3) plus the free h Ndot_n.
    alpha = h Ndot_n - p3'(0); for N quartic in t, N - p3 = alpha * omega3(s), omega3 = (s+1) s (s-1)^2 (omega3'(0) = 1).
    Exact HEM2 local error = h W_om(x) alpha,  W_om(x) = int_0^1 e^{x(1-s)} omega3(s) ds.
    Rational rHEM2: EXACTNESS ON THE QUARTIC REMAINDER defines EW_om by
        local error of rHEM2 on u = t^4 (h = 1, N = 4t^3 - x t^4, alpha = -x)  =  (EW_om/E) * alpha,
    i.e. with r4 := E u(1) - EW1 N(1) - EWd Nd(1) - P u(0) - EW0 N(0) - EWm N(-1)  (= E * residual),
        EW_om(x) = - r4(x) / x      (a polynomial: r4(0) = 0 is the order-4-at-0 row).
    Since every cubic part is reproduced exactly (strict accuracy), this makes h (EW_om/E) alpha the rHEM2 local error
    for EVERY quartic N on slow-manifold data, for every x.  Checks: EW_om(0)/E(0) = 7/60, asymptote vs -4/x^3.
C4: ratio r4_rat/r4_exact = W_om_rat/W_om on x in [-1e4, 0] and its limits x -> 0, x -> -inf.
C1: exact-arithmetic structure of the Hermite stiff limit, p''(1) expansion, AM4 values-only defect.
Run: python -I x4_c_estimator.py
"""
import json
import math
import os
import sys
from fractions import Fraction as Fr

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402

VERSION = "x4n-v1"
OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
mp.mp.dps = 80
OMEGA3 = [Fr(0), Fr(1), Fr(-1), Fr(-1), Fr(1)]          # s - s^2 - s^3 + s^4 = (s+1) s (s-1)^2


def phi_int(k, x):
    """int_0^1 e^{x(1-s)} s^k ds = k! phi_{k+1}(x), mpmath, series for small |x|."""
    x = mp.mpf(x)
    if abs(x) < mp.mpf("0.5"):
        return mp.factorial(k) * mp.nsum(lambda j: x ** j / mp.factorial(j + k + 1), [0, mp.inf])
    v = mp.e ** x                                       # phi_0
    for m in range(1, k + 2):
        v = (v - 1 / mp.factorial(m - 1)) / x
    return mp.factorial(k) * v


def W_exact(poly, x):
    return sum(mp.mpf(c.numerator) / c.denominator * phi_int(k, x) for k, c in enumerate(poly) if c != 0)


def solve_locked():
    L = X.locked_set()
    Efr = X.to_fr(L["E"])
    A, b, sizes, _ = X.build(Efr, (4, 4, 3, 2, 3), "two", order4=True)
    rA, rAb, sol, _ = X.rref_solve(A, b)
    assert sol is not None
    return Efr, X.split(sol, sizes, X.TWO_STEP_BLOCKS)


def r4_poly(E, S):
    """E * residual of the rHEM2 step on u = t^4, as an exact polynomial in x."""
    N1 = [Fr(4), Fr(-1)]          # N(1) = 4 - x
    Nd1 = [Fr(12), Fr(-4)]        # Nd(1) = 12 - 4x
    Nm1 = [Fr(-4), Fr(-1)]        # N(-1) = -4 - x
    return X.trim(X.padd(E, X.pscale(X.pmul(S["W1"], N1), -1), X.pscale(X.pmul(S["Wd"], Nd1), -1),
                         X.pscale(X.pmul(S["Wm"], Nm1), -1)))


def laurent_lead(num, den):
    """leading behaviour of num/den at infinity: (coefficient, power)."""
    num, den = X.trim(num), X.trim(den)
    return num[-1] / den[-1], (len(num) - 1) - (len(den) - 1)


def mpf(v):
    return mp.mpf(v.numerator) / v.denominator


def main():
    rep = {"version": VERSION}
    E, S = solve_locked()

    # ------------------------------------------------------------ (c) EW_omega
    r4 = r4_poly(E, S)
    assert r4[0] == 0, r4[0]
    EWom = X.trim(r4[1:])                       # r4 / x
    EWom = [-v for v in EWom]
    rep["c_EWom_exact_degree"] = len(EWom) - 1
    rep["c_EWom_float64"] = [float(v) for v in EWom]
    rep["c_EWom_30_digits"] = [X.fr_str(v) for v in EWom]
    rep["c_r4_poly_coeffs_float"] = [float(v) for v in r4]
    w0 = EWom[0] / E[0]
    rep["c_Wom_rat_at_0"] = {"exact": str(w0), "float": float(w0), "equals_7_over_60": w0 == Fr(7, 60),
                             "diff_vs_7_60": float(w0 - Fr(7, 60))}
    # L003 identity: with u_n fixed and x -> 0, the total rHEM2 error on a quartic N = slow-manifold part
    # EW_om(0) alpha + homogeneous part (e^x - P/E) * (u_n - u_p(0)), u_p(0) = -24 a/x^5, P/E - e^x = c5 x^5 + ...
    # => Enright's 7/60 = EW_om(0) - 24 c5   (c5 = -(E e^x)_5 since deg P = 4)
    c5 = -sum(E[i] / math.factorial(5 - i) for i in range(6))
    rep["c_identity_EWom0_minus_24c5_equals_7_60"] = {"c5": float(c5), "EWom0 - 24 c5": str(EWom[0] - 24 * c5),
                                                       "holds_exactly": EWom[0] - 24 * c5 == Fr(7, 60)}
    c, pw = laurent_lead(EWom, E)
    rep["c_Wom_rat_asymptote"] = {"coef": float(c), "power": pw, "exact_target": "-4/x^3"}
    # exact W_om asymptote check
    rep["c_Wom_exact_at_-1e4_times_x3"] = float(W_exact(OMEGA3, -10000) * mp.mpf(-10000) ** 3)
    # derivative of the ratio at 0 and the next Laurent terms
    # dense comparison W_om_rat vs W_om
    xs = [mp.mpf(0)] + [-mp.mpf(10) ** (e / 20) for e in range(-120, 81)] + [-mp.mpf(10) ** k for k in (5, 6, 7)]
    rows = []
    for x in xs:
        we = W_exact(OMEGA3, x)
        wr = X.pval([mpf(v) for v in EWom], x) / X.pval([mpf(v) for v in E], x)
        rows.append((float(x), float(we), float(wr), float(wr / we)))
    rep["c_ratio_rat_over_exact_min_max_on_[-1e4,0]"] = [min(r[3] for r in rows if r[0] >= -1e4),
                                                         max(r[3] for r in rows if r[0] >= -1e4)]
    rep["c_ratio_at_x"] = {"%g" % r[0]: r[3] for r in rows if r[0] in (0.0, -1.0, -10.0, -100.0, -1000.0, -10000.0,
                                                                         -1e5, -1e6, -1e7)}
    rep["c_ratio_limit_minus_inf"] = float(c / -4)
    rep["c_table"] = [{"x": r[0], "W_om_exact": r[1], "W_om_rat": r[2], "ratio": r[3]} for r in rows]
    # 7/1440 consistency: h W_om(0) alpha with alpha = h^4 N''''/24 -> (7/60)/24 = 7/1440
    rep["c_7_1440_identity"] = str(Fr(7, 60) / 24)
    # p3'(0) coefficients (alpha = h Ndot_n - p3'(0))
    B = X.hermite_two_step()
    rep["c_p3prime0_coeffs_(N_{n-1},N_n,N_{n+1},hNdot_{n+1})"] = [str(X.pder(l)[0]) for l in B]
    rep["c_omega3_prime0"] = str(X.pder(OMEGA3)[0])
    # C4: principal error ratio == W_om ratio (r4_rat / r4_exact = (-x W_rat)/(-x W_exact)) -> same table
    rep["C4_ratio_note"] = "r4_rat/r4_exact = W_om_rat/W_om identically (both r4 = -x W alpha-form)"

    X.write_coef_json(os.path.join(COEF, "rHEM2_estimator_EWomega_v1.json"), {
        "version": VERSION, "name": "EW_omega for the embedded estimator of rHEM2 (locked E)",
        "definition": "local error of rHEM2 on any quartic N (slow-manifold data) = h * (EW_om(x)/E(x)) * alpha, "
                      "alpha = h Ndot_n - p3'(0), p3'(0) = sum l_j'(0) N_j + l_d'(0) h Ndot_{n+1}",
        "p3prime0_coeffs": dict(zip(["N_{n-1}", "N_n", "N_{n+1}", "h Ndot_{n+1}"],
                                    rep["c_p3prime0_coeffs_(N_{n-1},N_n,N_{n+1},hNdot_{n+1})"])),
        "E": [float(v) for v in E], "EW_om": rep["c_EWom_float64"], "EW_om_30_digits": rep["c_EWom_30_digits"],
        "checks": {"W_om_rat(0)": rep["c_Wom_rat_at_0"], "asymptote": rep["c_Wom_rat_asymptote"]}},
        os.path.abspath(__file__), {"pe_pfloor.json": X.sha256_file(X.PFLOOR)})

    # ------------------------------------------------------------ C1 exact structure
    c1 = {}
    c1["x0_weights_(l_m1,l_0,l_1,l_d)"] = [str(X.integral01(l)) for l in B]
    # derivatives at s = 1 of p (rows: m = 0..3; columns: N_{n-1}, N_n, N_{n+1}, hNdot)
    c1["p_m_at_1"] = {m: [str(X.pval(X.pder(l, m), 1)) for l in B] for m in range(4)}

    # Taylor of node data about t_{n+1} (h = 1): N(1 + d) = sum N^(j) d^j / j!, nodes d = -2, -1, 0; hNdot = N'(1)
    def taylor_combo(coefs_nodes, coef_d, nodes=(-2, -1, 0), jmax=6):
        out = []
        for j in range(jmax + 1):
            v = sum(cn * Fr(d) ** j / math.factorial(j) for cn, d in zip(coefs_nodes, nodes))
            if j == 1:
                v += coef_d
            out.append(v)
        return out                                   # coefficient of h^j N^(j)(t_{n+1})
    for m in range(3):
        cs = [X.pval(X.pder(l, m), 1) for l in B]
        c1["p^(%d)(1)_in_h^j_N^(j)" % m] = [str(v) for v in taylor_combo(cs[:3], cs[3])]
    # AM4 values-only interpolant through s = -2, -1, 0, 1: derivative at 1 minus h Ndot
    Bam = X.solve4([[1, -2, 4, -8], [1, -1, 1, -1], [1, 0, 0, 0], [1, 1, 1, 1]])
    cs = [X.pval(X.pder(l, 1), 1) for l in Bam]
    tc = []
    for j in range(7):
        tc.append(sum(cn * Fr(d) ** j / math.factorial(j) for cn, d in zip(cs, (-3, -2, -1, 0))))
    tc[1] -= 1
    c1["AM4_p'(1)-hNdot_in_h^j_N^(j)"] = [str(v) for v in tc]
    # Laplace expansion of exact weights at x = -1e4: W_j vs -sum_m l_j^(m)(1)/x^(m+1)
    x = mp.mpf(-10000)
    lap = []
    for l in B:
        we = W_exact(l, x)
        ap = -sum(mpf(X.pval(X.pder(l, m), 1)) / x ** (m + 1) for m in range(4))
        lap.append(float((we - ap) / we))
    c1["laplace_rel_err_at_-1e4_(4_terms)"] = lap
    # rational stiff limit: SOSA for rHEM2 on slow-manifold data: local error on u = t^4 ~ c/x^2 (exact: 4/x^2)
    lead_r4, p_r4 = laurent_lead(r4, E)
    c1["rational_r4_lead"] = {"coef": float(lead_r4), "power": p_r4, "exact_HEM2": "4/x^2"}
    # u = t^5 too (quartic remainder is not the whole story)
    N1 = [Fr(5), Fr(-1)]; Nd1 = [Fr(20), Fr(-5)]; Nm1 = [Fr(5), Fr(1)]   # N(-1) = 5 - x(-1)^5 = 5 + x
    r5 = X.trim(X.padd(E, X.pscale(X.pmul(S["W1"], N1), -1), X.pscale(X.pmul(S["Wd"], Nd1), -1),
                       X.pscale(X.pmul(S["Wm"], Nm1), -1)))
    l5, p5 = laurent_lead(r5, E)
    c1["rational_r5_lead"] = {"coef": float(l5), "power": p5}
    rep["C1"] = c1

    with open(os.path.join(OUT, "x4_c_estimator.json"), "w") as f:
        json.dump(rep, f, indent=1)
    show = {k: v for k, v in rep.items() if k != "c_table"}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()

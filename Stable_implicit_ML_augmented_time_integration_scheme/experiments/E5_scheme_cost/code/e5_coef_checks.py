"""E5 decision D1: pre-launch coefficient checks.  Pure python (numpy, sympy, mpmath), no jax: runs anywhere.

    python e5_coef_checks.py            # prints the checks, writes ../results/checks/D1_coef_checks.json

Checks (each records value, threshold, pass):
  D1.1  roots x_i of T5 and gamma_i = -1/x_i against the spec's printed gammas (5 printed decimals: |diff| <= 6e-6)
  D1.2  the M2 quadratic factors built from the conjugate pairs, (1 - g x)(1 - conj(g) x) = 1 - 2Re(g) x + |g|^2 x^2,
        against the spec's printed M2 coefficients (|diff| <= 6e-6)
  D1.3  M3 bound: min/max over z in [0, 22] of T5(z)/(1 + gamma z)^5 for gamma in {0.30, 0.357, 0.40, 0.46};
        spec claim for 0.357: within [0.48, 1.01]
  D1.4  Horner right side w0..w4 (spec 2.4) == the term-by-term right side of spec 2.3 with N = f - L u substituted,
        symbolically (sympy, exact rationals), including: the L^5 coefficient vanishes
  D1.5  Horner matrix a0..a5 == the term-by-term matrix of spec 2.3; the 4-application grouping == the same matrix
  D1.6  energy-row reduction: for L = [[0, 0], [c^T, L_EE]] (zero mass/momentum rows), p(dt L) z = b with
        z_rho,m = b_rho,m and p(dt L_EE) z_E = b_E - dt q(dt L_EE) c0, q(x) = (p(x) - p(0))/x, c0 = (L [b_rho,m, 0])_E;
        checked symbolically for a generic degree-2 p and numerically on random 5x5-block matrices; for degree 1
        (p = 1 - c x) it is the spec's formula b_E + c dt (L[b_rho, b_rhov, 0])_E
  D1.7  (extra, consistency of the scheme coefficients) the defect A(u_exact(t_{n+1}) - u^P) - r on the scalar linear
        test u' = a u + b u (L = a, N(u) = b u, so N' = b and the step equation is exact-linear), history exact,
        R = 0: it must vanish as dt -> 0 with an order >= 5 (mpmath, 50 digits)
"""
import json
import os
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "checks", "D1_coef_checks.json")

SPEC_GAMMA = {"g1": 0.45859, "g23": (0.29507, 0.30301), "g45": (-0.02436, 0.31779)}
SPEC_M2 = {"quad23": (-0.59013, 0.17888), "quad45_printed": (0.04872, -0.10158)}   # (coef of dtL, coef of dt^2L^2)
GAMMAS_M3 = (0.30, 0.357, 0.40, 0.46)


def t5(z):
    return 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24 + z ** 5 / 120


def check_roots():
    c = [1 / 120, 1 / 24, 1 / 6, 1 / 2, 1, 1]          # highest power first
    xs = np.roots(c)
    g = -1.0 / xs
    real = sorted([v for v in g if abs(v.imag) < 1e-12], key=lambda v: v.real)
    cplx = sorted([v for v in g if v.imag > 1e-12], key=lambda v: -v.real)
    assert len(real) == 1 and len(cplx) == 2, g
    g1, g2, g4 = real[0].real, cplx[0], cplx[1]
    d = max(abs(g1 - SPEC_GAMMA["g1"]), abs(g2.real - SPEC_GAMMA["g23"][0]), abs(g2.imag - SPEC_GAMMA["g23"][1]),
            abs(g4.real - SPEC_GAMMA["g45"][0]), abs(g4.imag - SPEC_GAMMA["g45"][1]))
    # product check: prod (1 - g_i x) == T5(-x) at several x
    worst = 0.0
    for x in (0.3, 1.1, 5.49, 21.97):
        p = np.prod([1 - gi * x for gi in g])
        worst = max(worst, abs(p - t5(-x)) / abs(t5(-x)))
    return {"x_roots": [[v.real, v.imag] for v in xs], "gamma": [[v.real, v.imag] for v in g],
            "gamma1": g1, "gamma23": [g2.real, g2.imag], "gamma45": [g4.real, g4.imag],
            "max_abs_diff_vs_spec": float(d), "threshold": 6e-6, "pass_spec_values": bool(d <= 6e-6),
            "product_vs_T5_minus_x_max_rel": float(worst), "pass_product": bool(worst <= 1e-12)}, (g1, g2, g4)


def check_m2(g2, g4):
    q23 = (-2 * g2.real, abs(g2) ** 2)
    q45 = (-2 * g4.real, abs(g4) ** 2)
    d23 = max(abs(q23[0] - SPEC_M2["quad23"][0]), abs(q23[1] - SPEC_M2["quad23"][1]))
    d45 = max(abs(q45[0] - SPEC_M2["quad45_printed"][0]), abs(q45[1] - SPEC_M2["quad45_printed"][1]))
    d45_signfix = max(abs(q45[0] - SPEC_M2["quad45_printed"][0]), abs(q45[1] + SPEC_M2["quad45_printed"][1]))
    return {"quad23_from_pair": q23, "quad45_from_pair": q45, "quad23_spec": SPEC_M2["quad23"],
            "quad45_spec_printed": SPEC_M2["quad45_printed"], "diff23": d23, "diff45_as_printed": d45,
            "diff45_with_dt2L2_sign_flipped": d45_signfix, "threshold": 6e-6,
            "pass23": bool(d23 <= 6e-6), "pass45_as_printed": bool(d45 <= 6e-6),
            "note": "(I - g dtL)(I - conj(g) dtL) = I - 2Re(g) dtL + |g|^2 dt^2 L^2: the dt^2 L^2 coefficient of every "
                    "pair is |g|^2 > 0"}


def check_m3():
    z = np.linspace(0.0, 22.0, 220001)
    out = {}
    for g in GAMMAS_M3:
        r = t5(z) / (1 + g * z) ** 5
        out["%.3f" % g] = {"min": float(r.min()), "argmin_z": float(z[r.argmin()]), "max": float(r.max()),
                           "argmax_z": float(z[r.argmax()])}
    r357 = out["0.357"]
    return {"ratio_range": out, "spec_claim_0.357": [0.48, 1.01],
            "pass_0.357": bool(r357["min"] >= 0.48 - 1e-12 and r357["max"] <= 1.01 + 1e-12)}


# ---------------------------------------------------------------------------------------------- symbolic scheme
x, dt = sp.symbols("x dt")                    # x = dt*L acting on vectors (polynomials in L commute)
un, un1, un2, fP, fn, fn1, fn2, N4 = sp.symbols("u_n u_n1 u_n2 f_P f_n f_n1 f_n2 N4")
R = sp.Rational
T5neg = 1 - x + x ** 2 / 2 - x ** 3 / 6 + x ** 4 / 24 - x ** 5 / 120
Q = R(3, 8) - R(97, 360) * x + R(77, 720) * x ** 2 - R(19, 720) * x ** 3 + R(1, 120) * x ** 4
P_n = R(19, 24) - R(19, 60) * x + R(1, 12) * x ** 2 - R(1, 40) * x ** 3
P_n1 = -R(5, 24) + R(13, 120) * x - R(7, 240) * x ** 2 + R(1, 80) * x ** 3
P_n2 = R(1, 24) - R(1, 45) * x + R(1, 180) * x ** 2 - R(1, 360) * x ** 3
P_4 = -R(19, 720) + R(1, 288) * x - R(1, 96) * x ** 2


def lin(poly, vec):
    """poly(x) applied to a vector symbol: returns sum_k c_k x^k * vec (x^k stands for (dt L)^k)."""
    return sp.expand(poly * vec)


def check_rhs():
    uP = 3 * un - 3 * un1 + un2
    # L u = (x/dt) u
    NP = fP - x * uP / dt
    Nn, Nn1, Nn2 = fn - x * un / dt, fn1 - x * un1 / dt, fn2 - x * un2 / dt
    r_term = sp.expand(un - lin(T5neg, uP) + dt * lin(Q, NP) + dt * lin(P_n, Nn) + dt * lin(P_n1, Nn1)
                       + dt * lin(P_n2, Nn2) + dt ** 5 * lin(P_4, N4))
    w0 = -2 * un + 3 * un1 - un2 + dt * (R(3, 8) * fP + R(19, 24) * fn - R(5, 24) * fn1 + R(1, 24) * fn2) \
        - R(19, 720) * dt ** 5 * N4
    w1 = R(13, 12) * un - R(5, 3) * un1 + R(7, 12) * un2 \
        - dt * (R(97, 360) * fP + R(19, 60) * fn - R(13, 120) * fn1 + R(1, 45) * fn2) + R(1, 288) * dt ** 5 * N4
    w2 = -R(3, 8) * un + R(7, 12) * un1 - R(5, 24) * un2 \
        + dt * (R(77, 720) * fP + R(1, 12) * fn - R(7, 240) * fn1 + R(1, 180) * fn2) - R(1, 96) * dt ** 5 * N4
    w3 = R(23, 240) * un - R(3, 20) * un1 + R(13, 240) * un2 \
        - dt * (R(19, 720) * fP + R(1, 40) * fn - R(1, 80) * fn1 + R(1, 360) * fn2)
    w4 = -R(1, 48) * un + R(1, 30) * un1 - R(1, 80) * un2 + R(1, 120) * dt * fP
    r_horner = sp.expand(w0 + x * (w1 + x * (w2 + x * (w3 + x * w4))))
    diff = sp.simplify(r_term - r_horner)
    coeffs = sp.Poly(r_term, x).all_coeffs()[::-1]
    x5 = sp.simplify(coeffs[5]) if len(coeffs) > 5 else 0
    per_k = {}
    for k in range(6):
        ck = sp.simplify(sp.Poly(diff, x).coeff_monomial(x ** k)) if diff != 0 else 0
        per_k["x^%d" % k] = str(ck)
    return {"term_minus_horner": str(diff), "per_power_diff": per_k, "x5_coefficient_term_by_term": str(x5),
            "pass": bool(diff == 0 and x5 == 0)}


def check_matrix():
    v, g = sp.symbols("v g")           # g = N'(u^P)[v] = f'(u^P)[v] - L v ; fp = f'(u^P)[v]
    A_term = sp.expand(lin(T5neg, v) - dt * lin(Q, g))
    a = [v - R(3, 8) * dt * g, -v + R(97, 360) * dt * g, v / 2 - R(77, 720) * dt * g, -v / 6 + R(19, 720) * dt * g,
         v / 24 - R(1, 120) * dt * g, -v / 120]
    A_h = sp.expand(a[0] + x * (a[1] + x * (a[2] + x * (a[3] + x * (a[4] + x * a[5])))))
    d1 = sp.simplify(A_term - A_h)
    fp = sp.symbols("fp")
    A_term_fp = sp.expand(A_term.subs(g, fp - x * v / dt))
    alt = sp.expand(lin(1 - R(5, 8) * x + R(83, 360) * x ** 2 - R(43, 720) * x ** 3 + R(11, 720) * x ** 4, v)
                    - dt * lin(Q, fp))
    d2 = sp.simplify(A_term_fp - alt)
    return {"horner_minus_term": str(d1), "alt4_minus_term": str(d2), "pass": bool(d1 == 0 and d2 == 0)}


def check_energy_row():
    # symbolic, degree-2 generic p(x) = 1 + p1 x + p2 x^2 on a 2-block model: z = (zm, zE), L = [[0, 0], [c, l]]
    p1, p2, c, l, bm, bE, zm, zE, d = sp.symbols("p1 p2 c l bm bE zm zE d")
    Lm = sp.Matrix([[0, 0], [c, l]])
    I2 = sp.eye(2)
    M = I2 + p1 * d * Lm + p2 * d ** 2 * Lm * Lm
    sol = M.LUsolve(sp.Matrix([bm, bE]))
    pE = 1 + p1 * d * l + p2 * d ** 2 * l ** 2
    qE = (p1 + p2 * d * l)                         # q(x)/... with x = d*l : (p(x)-1)/x = p1 + p2 x
    c0 = c * bm
    zE_formula = (bE - d * qE * c0) / pE
    sym_ok = sp.simplify(sol[0] - bm) == 0 and sp.simplify(sol[1] - zE_formula) == 0
    # numerical: 5-field block structure with random matrices, degree 1 and 2, complex coefficients
    rng = np.random.default_rng(5101)
    worst = 0.0
    for trial in range(20):
        n = 6
        Cb = rng.standard_normal((n, 4 * n))
        LEE = -np.diag(rng.uniform(0.1, 3.0, n)) + 0.05 * rng.standard_normal((n, n))
        Lf = np.zeros((5 * n, 5 * n))
        Lf[4 * n:, :4 * n] = Cb
        Lf[4 * n:, 4 * n:] = LEE
        dtv = rng.uniform(0.1, 2.0)
        coefs = [(-(0.29507 + 0.30301j),), (-0.59013, 0.17888), (0.04872, 0.10158)][trial % 3]
        P = np.eye(5 * n, dtype=complex)
        Lk = np.eye(5 * n)
        for k, ck in enumerate(coefs, start=1):
            Lk = Lk @ (dtv * Lf)
            P = P + ck * Lk
        b = rng.standard_normal(5 * n) + 1j * rng.standard_normal(5 * n)
        z5 = np.linalg.solve(P, b)
        pE = np.eye(n, dtype=complex)
        qE = np.zeros((n, n), dtype=complex)
        Lk = np.eye(n)
        for k, ck in enumerate(coefs, start=1):
            qE = qE + ck * Lk                       # q(x) = sum_k c_k x^(k-1)
            Lk = Lk @ (dtv * LEE)
            pE = pE + ck * Lk
        c0 = Cb @ b[:4 * n]
        zE = np.linalg.solve(pE, b[4 * n:] - dtv * (qE @ c0))
        err = max(np.abs(z5[:4 * n] - b[:4 * n]).max(), np.abs(z5[4 * n:] - zE).max()) / np.abs(z5).max()
        worst = max(worst, err)
    return {"symbolic_degree2": bool(sym_ok), "numeric_max_rel_err": float(worst), "threshold": 1e-12,
            "degree1_form": "p = 1 - c x  ->  q = -c  ->  z_E solves (1 - c dt L_EE) z_E = b_E + c dt c0  (= spec 2.5)",
            "pass": bool(sym_ok and worst <= 1e-12)}


def check_consistency():
    mp.mp.dps = 50
    a, b = mp.mpf("-3.0"), mp.mpf("0.7")           # L = a (stiff-ish), N(u) = b u
    lam = a + b
    out = []
    for dtv in (mp.mpf("0.1"), mp.mpf("0.05"), mp.mpf("0.025"), mp.mpf("0.0125"), mp.mpf("0.00625")):
        u = lambda t: mp.e ** (lam * t)
        t_n = mp.mpf(1)
        u_n, u_n1, u_n2, u_np1 = u(t_n), u(t_n - dtv), u(t_n - 2 * dtv), u(t_n + dtv)
        f = lambda w: lam * w
        uP = 3 * u_n - 3 * u_n1 + u_n2
        fP = f(uP)
        u4hat = (fP - 3 * f(u_n) + 3 * f(u_n1) - f(u_n2)) / dtv ** 3
        N4h = b * u4hat
        X = dtv * a
        def pol(cs):
            return sum(c * X ** k for k, c in enumerate(cs))
        T5n = pol([1, -1, mp.mpf(1) / 2, -mp.mpf(1) / 6, mp.mpf(1) / 24, -mp.mpf(1) / 120])
        Qv = pol([mp.mpf(3) / 8, -mp.mpf(97) / 360, mp.mpf(77) / 720, -mp.mpf(19) / 720, mp.mpf(1) / 120])
        Pn = pol([mp.mpf(19) / 24, -mp.mpf(19) / 60, mp.mpf(1) / 12, -mp.mpf(1) / 40])
        Pn1 = pol([-mp.mpf(5) / 24, mp.mpf(13) / 120, -mp.mpf(7) / 240, mp.mpf(1) / 80])
        Pn2 = pol([mp.mpf(1) / 24, -mp.mpf(1) / 45, mp.mpf(1) / 180, -mp.mpf(1) / 360])
        P4 = pol([-mp.mpf(19) / 720, mp.mpf(1) / 288, -mp.mpf(1) / 96])
        N = lambda w: b * w
        r = (u_n - T5n * uP + dtv * Qv * N(uP) + dtv * Pn * N(u_n) + dtv * Pn1 * N(u_n1) + dtv * Pn2 * N(u_n2)
             + dtv ** 5 * P4 * N4h)
        A = lambda v: T5n * v - dtv * Qv * (b * v)
        defect = A(u_np1 - uP) - r
        out.append([float(dtv), float(abs(defect))])
    orders = [float(mp.log(out[i][1] / out[i + 1][1]) / mp.log(2)) for i in range(len(out) - 1)]
    return {"test": "u' = a u + b u, a = -3 (L), b = 0.7 (N = b u), exact history at t_n = 1, R = 0",
            "dt_defect": out, "observed_orders": orders, "pass": bool(min(orders) >= 4.8)}


def main():
    res = {}
    r1, (g1, g2, g4) = check_roots()
    res["D1.1_roots_gammas"] = r1
    res["D1.2_M2_quadratics"] = check_m2(g2, g4)
    res["D1.3_M3_bound"] = check_m3()
    res["D1.4_rhs_horner_vs_term"] = check_rhs()
    res["D1.5_matrix_forms"] = check_matrix()
    res["D1.6_energy_row_reduction"] = check_energy_row()
    res["D1.7_scheme_consistency"] = check_consistency()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

"""X3 item 4, second piece (spec 3.1): calibration of the E1 error estimate e_est against the true local error, vs x.

Scalar test  u' = lam u + N(t),  N a quartic in t (independent of u),  x = dt lam,  dt = 1 (everything scales out).
Locked step (e8_formulas.Lhs8 / F8, pe_pfloor coefficients, E-multiplied numerators applied as polynomials in x):
    E(x) u_{n+1} - dt EW_{n+1}(x) N_{n+1} - dt^2 EW_d(x) Ndot_{n+1} = P(x) u_n + dt EW_n(x) N_n + dt EW_{n-1}(x) N_{n-1}
with EXACT history (N, Ndot evaluated from the given quartic).  True local error  err(x) = u_{n+1} - u(t_{n+1}) from the
exact u_n; split into the homogeneous part (P/E - e^x) u_n (invisible to e_est) and the forced part F(x) (u_n = 0).
e_est (e8_formulas.eest2_vec, C1440 = 7/1440):  e = (7/1440) dt D4,  D4 = dt^4 N^(4) from the stored data:
    steps >= 2:  D4 = 4 dt Ndot_{n+1} - (22/3) N_{n+1} + 12 N_n - 6 N_{n-1} + (4/3) N_{n-2}
    step 1:      D4 = 12 dt Ndot_{n+1} - 30 N_{n+1} + 24 N_n + 24 dt Ndot_n + 6 N_{n-1}
r(x) = F(x) / e_est.  Exact flow by mpmath (50 digits): int_0^1 e^{x(1-s)} s^k ds = k! phi_{k+1}(x).
Checks: |r(0)| = 1 to 1e-12 (r(0) = -1: err = u_scheme - u_exact = -e_est); both D4 forms reproduce dt^4 N^(4) = 24 a4 for random quartics
(1e-12); F(x) independent of the quartic's lower-degree part (the family's cubic exactness, E D_J = 0, J = 0..3) to 1e-10
relative -- a consistency check (L003), not a new claim.
    python x3_eest_calib.py            -> out/eest_calib.json + a printed table
"""
import json
import math
import os

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SETP = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")
mp.mp.dps = 50
C1440 = mp.mpf(7) / 1440
XS = [0.0, -1e-3, -0.01, -0.1, -0.3, -1.0, -2.0, -3.0, -5.0, -7.5, -10.0, -15.0, -20.0, -30.0, -50.0, -75.0, -100.0,
      -150.0, -200.0, -300.0, -500.0, -750.0, -1000.0, -1500.0, -2000.0]


def pv(cs, x):
    acc = mp.mpf(0)
    for c in reversed(cs):
        acc = acc * x + mp.mpf(c)
    return acc


def phi(k, x):
    """phi_k(x) = int_0^1 e^{x(1-s)} s^{k-1}/(k-1)! ds (exact, mpmath)."""
    if x == 0:
        return mp.mpf(1) / mp.factorial(k)
    return mp.quad(lambda s: mp.e ** (x * (1 - s)) * s ** (k - 1), [0, 1]) / mp.factorial(k - 1)


def quartic(a, t):
    return sum(mp.mpf(a[k]) * t ** k for k in range(5))


def dquartic(a, t):
    return sum(k * mp.mpf(a[k]) * t ** (k - 1) for k in range(1, 5))


def one(S, x, a):
    """(F(x), e_est steps>=2, e_est step1, homogeneous R_P(x), D4a, D4b) for N(t) = quartic a, t_n = 0, dt = 1.
    Forced part F: the history is the exact solution WITHOUT homogeneous component -- for x != 0 the polynomial
    particular solution p (p' = x p + N, deg p = 4: b_4 = -a_4/x, b_k = ((k+1) b_{k+1} - a_k)/x), u_n = p(0), error
    u_{n+1} - p(1); for x = 0 (no polynomial solution) u_n = 0 and the exact flow (R_P(0) = 0, so no homogeneous error
    enters).  The homogeneous part R_P(x) = P/E - e^x multiplies the homogeneous component, reported separately."""
    x = mp.mpf(x)
    N = lambda t: quartic(a, mp.mpf(t))          # noqa: E731
    Nd = lambda t: dquartic(a, mp.mpf(t))        # noqa: E731
    E = pv(S["E"], x)
    if x == 0:
        un = mp.mpf(0)
        ex = sum(mp.mpf(a[k]) * mp.factorial(k) * phi(k + 1, x) for k in range(5))
    else:
        b = [mp.mpf(0)] * 6
        for k in range(4, -1, -1):
            b[k] = ((k + 1) * b[k + 1] - mp.mpf(a[k])) / x
        un = b[0]
        ex = sum(b[:5])                           # p(1)
    rhs = pv(S["P"], x) * un + pv(S["Wn"], x) * N(0) + pv(S["Wnm1"], x) * N(-1) + pv(S["Wnp1"], x) * N(1)         + pv(S["Wd"], x) * Nd(1)
    u1 = rhs / E
    F = u1 - ex
    d4a = 4 * Nd(1) - mp.mpf(22) / 3 * N(1) + 12 * N(0) - 6 * N(-1) + mp.mpf(4) / 3 * N(-2)
    d4b = 12 * Nd(1) - 30 * N(1) + 24 * N(0) + 24 * Nd(0) + 6 * N(-1)
    RP = pv(S["P"], x) / E - mp.e ** x
    return F, C1440 * d4a, C1440 * d4b, RP, d4a, d4b


def main():
    S = json.load(open(SETP))
    assert S["name"] == "pe_pfloor", S["name"]
    rng = np.random.default_rng(4)
    qs = [[0, 0, 0, 0, 1.0]] + [list(rng.standard_normal(5)) for _ in range(2)]
    out = {"set": SETP, "set_name": S["name"], "dps": mp.mp.dps, "rows": []}
    # D4 forms reproduce dt^4 N^(4) = 24 a4 (x-independent)
    d4chk = []
    for a in qs:
        _, _, _, _, d4a, d4b = one(S, 0.0, a)
        d4chk.append({"a4": a[4], "D4_steps>=2_rel": float(abs(d4a - 24 * a[4]) / abs(24 * a[4])),
                      "D4_step1_rel": float(abs(d4b - 24 * a[4]) / abs(24 * a[4]))})
    out["D4_check"] = d4chk
    for x in XS:
        F0, e0, e0b, RP, _, _ = one(S, x, qs[0])
        r = F0 / e0
        lower = []
        for a in qs[1:]:
            Fa, ea, _, _, _, _ = one(S, x, a)
            lower.append(float(abs(Fa / ea - r) / max(abs(r), mp.mpf("1e-300"))))
        row = {"x": x, "r": float(r), "F_over_a4": float(F0), "e_est_over_a4": float(e0), "e_est_step1_over_a4":
               float(e0b), "RP_homog": float(RP), "r_indep_of_lower_terms_rel": max(lower)}
        out["rows"].append(row)
        print("x=%9.3g  r=%+.6e  F=%+.4e  e_est=%+.4e  R_P=P/E-e^x=%+.4e  lowerterm-dep=%.1e"
              % (x, row["r"], row["F_over_a4"], row["e_est_over_a4"], row["RP_homog"], row["r_indep_of_lower_terms_rel"]),
              flush=True)
    r0 = out["rows"][0]["r"]
    out["checks"] = {
        "r0": r0, "abs_r0_eq_1": bool(np.isfinite(r0) and abs(abs(r0) - 1.0) <= 1e-12),
        "sign_note": "err = u_scheme - u_exact = -e_est at x = 0 (e_est is the dropped quadrature term; E1 uses |e|)",
        "D4_forms_exact": bool(all(np.isfinite(c["D4_steps>=2_rel"]) and c["D4_steps>=2_rel"] <= 1e-12
                                   and np.isfinite(c["D4_step1_rel"]) and c["D4_step1_rel"] <= 1e-12 for c in d4chk)),
        "cubic_exactness_consistency_|x|>=0.1": bool(all(np.isfinite(rw["r_indep_of_lower_terms_rel"])
                                                         and rw["r_indep_of_lower_terms_rel"] <= 1e-10
                                                         for rw in out["rows"] if abs(rw["x"]) >= 0.1)),
        "small_x_note": "for |x| < 0.1 the lower-term dependence grows like ~5e-14/x^2: the float64 coefficients "
                        "satisfy E D_J = 0 only to ~1.6e-16 (set file 'residual'), amplified by the particular "
                        "solution's 1/x^k coefficients; a coefficient-rounding effect, not a scheme property"}
    fin = [rw for rw in out["rows"] if np.isfinite(rw["r"])]
    if not fin:
        raise RuntimeError("no finite r")
    lo = min(fin, key=lambda rw: rw["r"])
    hi = max(fin, key=lambda rw: rw["r"])
    out["summary"] = {"r_min": [lo["x"], lo["r"]], "r_max": [hi["x"], hi["r"]],
                      "r_at_-2000": out["rows"][-1]["r"], "RP_at_-2000": out["rows"][-1]["RP_homog"]}
    print(json.dumps(out["checks"]), json.dumps(out["summary"]))
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "out", "eest_calib.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

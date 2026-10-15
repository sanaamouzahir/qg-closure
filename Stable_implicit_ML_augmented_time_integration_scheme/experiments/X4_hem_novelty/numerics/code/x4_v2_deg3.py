"""X4 numerics, bundle_v4 items (Opus lead, 2026-10-15 evening).

1. Rational E_deg3 = [1, -11/16, 5/24, -1/32] (e = -1/32): exact numerators (two-step, EW_omega, HEM-S) -> float64,
   coef/rHEM2_Edeg3_numerators_v2.json; diff vs v1 (lane point e = -0.0327613); check against the closed form.
2. Theorem D'' independently:
   (a) closed-form numerators affine in e: verified exactly at three rational e (affine + unique => all e);
   (b) |E(iy)|^2 - |P(iy)|^2 = e^2 y^6 (sympy, symbolic e); P/E tail coefficient P2/E3 = 2 + 1/(12e);
   (c) sum-stability on the real z_L axis vs e: boundary-locus deficit scan, x down to -1e6, e in [-0.2, -0.001];
       the predicted failure for e > -1/48 is at t = -x > 1/(1/8 + 6e);
   (d) the certificate polynomials of SUM_STABILITY_PROOF.md (M, EW1+xM, A, -EWm, A-D, B1(-1), EW_om, K(-1), k0-k2)
       recomputed symbolically: for e = -1/48 - u (u >= 0) and for the PRODUCTION degree-5 E (the proof's table used the
       6-digit E): exact divisibility G = (1-c)^2 K and coefficient signs in t = -x.
3. Their HEM3 with E = Q_{2,3}, pattern (2,2,1,0,0,1): exact feasibility, z_N stability at z_L = 0.
Run: python -I -B x4_v2_deg3.py
"""
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_sets as XS  # noqa: E402
import x4_fg_part2 as G  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
VERSION = "x4n-v2"


def E_of_e(e):
    e = Fr(e)
    return [Fr(1), 6 * e - Fr(1, 2), Fr(1, 12) - 4 * e, e]


def closed_form(e):
    e = Fr(e)
    return {"P": [Fr(1), Fr(1, 2) + 6 * e, Fr(1, 12) + 2 * e], "W1": [Fr(29, 48), -(Fr(1, 12) - 4 * e), -e],
            "W0": [Fr(5, 12), Fr(1, 12) + 2 * e], "Wm": [Fr(-1, 48)], "Wd": [Fr(-1, 8), -e]}


def certificate(Efr, S):
    """Polynomials of the real-axis sum-stability proof, in t = -x, exact (sympy Rationals)."""
    x, c, t = sp.symbols("x c t")
    R = lambda v: sp.Rational(v.numerator, v.denominator)  # noqa: E731
    P_ = lambda L: sum(R(v) * x ** i for i, v in enumerate(L))  # noqa: E731
    E, EW1, EW0, EWm, EWd = P_(Efr), P_(S["W1"]), P_(S["W0"]), P_(S["Wm"]), P_(S["Wd"])
    M = -EWd
    A = sp.expand(E + x * EW1)
    D = sp.expand(x * EWm)
    B1 = x * M + EW1 + EW0 * c + EWm * (2 * c ** 2 - 1)
    b2 = -(EW0 + 2 * c * EWm)                    # B2 = sigma * b2
    C1 = (1 - c) * (A - D * (1 + 2 * c))
    c2 = A + D - 2 * D * c                       # C2 = sigma * c2
    Gp = sp.expand(B1 ** 2 * C1 + (1 - c ** 2) * (B1 * b2 * c2 - M * c2 ** 2))
    K, rem = sp.div(sp.Poly(Gp, c), sp.Poly((1 - c) ** 2, c))
    Kc = K.all_coeffs()[::-1] + [0, 0, 0]
    k0, k1, k2 = [sp.expand(Kc[i].as_expr()) if hasattr(Kc[i], "as_expr") else sp.expand(Kc[i]) for i in range(3)]
    polys = {"M": M, "EW1+xM": EW1 + x * M, "A": A, "-EWm": -EWm, "A-D": A - D,
             "B1(-1)": B1.subs(c, -1), "EW_om": sp.expand(-(E - EW1 * (4 - x) - EWd * (12 - 4 * x) - EWm * (-4 - x)) / x),
             "K(-1)": sp.expand(K.as_expr().subs(c, -1)), "k0-k2": sp.expand(k0 - k2)}
    out = {"G_divisible_by_(1-c)^2": rem.is_zero, "K_degree_in_c": K.degree()}
    for name, p in polys.items():
        q = sp.Poly(sp.expand(p.subs(x, -t)), t)
        co = q.all_coeffs()[::-1]
        out[name] = {"coeffs_t": [float(v) for v in co], "all_nonneg": all(v >= 0 for v in co),
                     "min_coeff": float(min(co))}
    out["K(1,x) == rho4 (A-D)^2/6"] = bool(sp.simplify(K.as_expr().subs(c, 1) - (-x * polys["EW_om"]) * (A - D) ** 2 / 6) == 0)
    return out


def main():
    rep = {"version": VERSION}
    e = Fr(-1, 32)
    Er = E_of_e(e)
    assert Er == [Fr(1), Fr(-11, 16), Fr(5, 24), Fr(-1, 32)]
    a, d = XS.analyse(Er, "E_deg3 rational e = -1/32")
    rep["analysis"] = a
    S = d["S"]
    cf = closed_form(e)
    rep["closed_form_equal_exact"] = all(S[k] == cf[k] for k in cf)
    rep["EW_om_exact"] = [str(v) for v in d["EWom"]]
    rep["HEM_S_exact"] = {k: [str(v) for v in d["HEMS"][k]] for k in d["HEMS"]}
    # complex angles near 90 for this E
    Sf = d["Sf"]
    rep["sum_complex_extra"] = {str(ang): min(XS.locus_deficit(Sf, r * (-math.cos(math.radians(ang)) + 1j * math.sin(math.radians(ang))), 1440)
                                              for r in np.logspace(-2, 3, 401)) for ang in (89.0, 89.5, 89.9, 90.0)}
    # v2 file
    payload = {"version": VERSION, "name": "rHEM2 with the rational degree-3 denominator E = [1, -11/16, 5/24, -1/32] (e = -1/32), + EW_omega + HEM-S",
               "E": [float(v) for v in Er], "E_exact": [str(v) for v in Er],
               "two_step": {k: [float(v) for v in S[k]] for k in X.TWO_STEP_BLOCKS},
               "two_step_exact": {k: [str(v) for v in S[k]] for k in X.TWO_STEP_BLOCKS},
               "two_step_degree_pattern": [2, 2, 1, 0, 1],
               "EW_om": [float(v) for v in d["EWom"]], "EW_om_exact": rep["EW_om_exact"],
               "HEM_S": {k: [float(v) for v in d["HEMS"][k]] for k in X.ONE_STEP_BLOCKS},
               "HEM_S_exact": rep["HEM_S_exact"], "HEM_S_degree_pattern": [2, 2, 1, 0, 1],
               "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h EW0 N_n + h EWm N_{n-1}; "
                             "HEM-S: E u_1 - h EW1 N_1 - h^2 EWd1 Ndot_1 = P u_0 + h EW0 N_0 + h^2 EWd0 Ndot_0; "
                             "names W1=EW_{n+1}, W0=EW_n, Wm=EW_{n-1}, Wd=EW_d",
               "supersedes": "rHEM2_Edeg3_numerators_v1.json (lane point e = -0.0327613)",
               "checks": {k: a[k] for k in ("min_Re_pole", "max_|PE(iy)|_y>0", "max_|PE|_neg", "sup_err_[-2000,0]",
                                            "A_alpha_PE_deg", "sum_real_min_rel_deficit", "r4_ratio_range_[-1e4,0)",
                                            "imag_axis_certificate")}}
    X.write_coef_json(os.path.join(COEF, "rHEM2_Edeg3_numerators_v2.json"), payload, os.path.abspath(__file__),
                      {"hem_coefficients_bundle_v4": X.sha256_file(os.path.join(X.X4, "inputs", "bundle_v4",
                                                                                 "zip_novelty_calculations_3", "hem_coefficients.py"))})
    v1 = json.load(open(os.path.join(COEF, "rHEM2_Edeg3_numerators_v1.json")))
    diff = {"E": max(abs(a_ - b_) for a_, b_ in zip(v1["E"], payload["E"]))}
    for k in X.TWO_STEP_BLOCKS:
        diff[k] = max(abs(a_ - b_) for a_, b_ in zip(v1["two_step"][k], payload["two_step"][k]))
    diff["EW_om"] = abs(v1["EW_om"][0] - payload["EW_om"][0])
    for k in X.ONE_STEP_BLOCKS:
        diff["HEM_S_" + k] = max(abs(a_ - b_) for a_, b_ in zip(v1["HEM_S"][k], payload["HEM_S"][k]))
    rep["v2_minus_v1_maxabs"] = diff

    # ---------------------------------------------------------------- D'' (a) closed form at three e
    rep["Dpp_closed_form_exact_at"] = {}
    for ev in (Fr(-1, 48), Fr(-1, 10), Fr(-7, 3)):
        Ee = E_of_e(ev)
        Se, info = XS.numerators(Ee)
        rep["Dpp_closed_form_exact_at"][str(ev)] = Se is not None and all(Se[k] == closed_form(ev)[k] for k in closed_form(ev))
    # (b) symbolic
    es, y = sp.symbols("e y", real=True)
    Ee = [1, 6 * es - sp.Rational(1, 2), sp.Rational(1, 12) - 4 * es, es]
    Pe = [1, sp.Rational(1, 2) + 6 * es, sp.Rational(1, 12) + 2 * es]
    Ey = sum(cf_ * (sp.I * y) ** i for i, cf_ in enumerate(Ee))
    Py = sum(cf_ * (sp.I * y) ** i for i, cf_ in enumerate(Pe))
    rep["Dpp_|E|^2-|P|^2"] = str(sp.factor(sp.expand(Ey * sp.conjugate(Ey) - Py * sp.conjugate(Py))))
    rep["Dpp_P/E_tail_coef"] = str(sp.simplify(Pe[2] / Ee[3]))
    rep["Dpp_P/E_tail_at_e=-1/32"] = str(sp.Rational(1, 48) / sp.Rational(-1, 32))
    # (c) real-axis sum-stability scan over e
    scan = []
    xs = [0.0] + [-10 ** (k / 4) for k in range(-8, 25)]
    for ev in [-0.2, -0.1, -0.05, -1 / 32, -0.025, -0.022, -1 / 48 - 1e-4, -1 / 48, -1 / 48 + 1e-4, -0.02, -0.019,
               -1 / 60, -0.01, -0.005, -0.001]:
        Ee_f = [1.0, 6 * ev - 0.5, 1 / 12 - 4 * ev, ev]
        Sf_e = {"E": Ee_f, "P": [1.0, 0.5 + 6 * ev, 1 / 12 + 2 * ev], "W1": [29 / 48, -(1 / 12 - 4 * ev), -ev],
                "W0": [5 / 12, 1 / 12 + 2 * ev], "Wm": [-1 / 48], "Wd": [-1 / 8, -ev]}
        dmin, xat = min((XS.locus_deficit(Sf_e, x, 1440), x) for x in xs)
        tpred = 1 / (1 / 8 + 6 * ev) if (1 / 8 + 6 * ev) > 0 else None
        scan.append({"e": ev, "min_rel_deficit": dmin, "at_x": xat, "predicted_failure_t>": tpred})
    rep["Dpp_real_axis_scan"] = scan
    # (d) certificates
    u = sp.symbols("u", nonnegative=True)
    rep["certificate_e=-1/32"] = certificate(Er, S)
    L = X.locked_set()
    E5 = X.to_fr(L["E"])
    A5, b5, s5, _ = X.build(E5, (4, 4, 3, 2, 3), "two", order4=True)
    _, _, sol5, _ = X.rref_solve(A5, b5)
    S5 = X.split(sol5, s5, X.TWO_STEP_BLOCKS)
    rep["certificate_production_deg5_E"] = certificate(E5, S5)
    Edoc = X.to_fr([1, -0.70061, 0.232401, -0.047439, 0.0063571, -0.00047864])
    Ad, bd, sd, _ = X.build(Edoc, (4, 4, 3, 2, 3), "two", order4=True)
    _, _, sold, _ = X.rref_solve(Ad, bd)
    rep["certificate_6digit_deg5_E_(as_in_proof)"] = certificate(Edoc, X.split(sold, sd, X.TWO_STEP_BLOCKS))
    # ---------------------------------------------------------------- 3. HEM3 with Q_{2,3}, pattern (2,2,1,0,0,1)
    Q23 = [Fr(1), Fr(-3, 5), Fr(3, 20), Fr(-1, 60)]
    A3, b3, s3, _ = G.build_generic(Q23, G.THREE, [2, 2, 1, 0, 0, 1], 4, k_order_row=5, rows_deg=6)
    rA, rAb, sol3, null = X.rref_solve(A3, b3)
    h3 = {"rank_A": rA, "rank_Ab": rAb, "family_dim": null if rA == rAb else None}
    if sol3 is not None:
        nm6 = ["P", "W1", "W0", "Wm1", "Wm2", "Wd"]
        S3 = X.split(sol3, s3, nm6)
        h3["numerators"] = {k: [str(v) for v in S3[k]] for k in nm6}
        Sf3 = {k: [float(v) for v in S3[k]] for k in nm6}
        Ef3 = [float(v) for v in Q23]

        def mr(zL, zN):
            C = {k: np.polyval(np.array(Sf3[k][::-1]), zL) for k in nm6}
            Ev = np.polyval(np.array(Ef3[::-1]), zL)
            return np.abs(np.roots([Ev - zN * C["W1"] - zN * (zL + zN) * C["Wd"], -(C["P"] + zN * C["W0"]),
                                    -zN * C["Wm1"], -zN * C["Wm2"]])).max()
        h3["max_root_imag_zN_axis_at_zL"] = {str(zL): float(max(max(mr(zL, 1j * v), mr(zL, -1j * v))
                                                               for v in np.logspace(-4, 5, 600)))
                                             for zL in (0.0, -1.0, -10.0, -100.0)}
    rep["HEM3_Q23_pattern_221001"] = h3
    with open(os.path.join(OUT, "x4_v2_deg3.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()

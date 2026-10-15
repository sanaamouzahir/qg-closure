"""X4 numerics, Part II items (Opus lead, 2026-10-15). Independent reproduction: the originals c7_degree_family_acoustic.py,
c8_L_choice.py and estimator_numerator.npy are NOT on the laptop.

(f)  F5 closed form EW_om = 0.11586 - 0.015523 x + 0.0019315 x^2 vs our exact EW_om (x4_c_estimator), W_om vs the exact
     integral on [-1e4, 0], the -4.03/x^3 tail, the alpha formula, and the 'free bound' |W_om_rat| <= 0.1159 (sup over the
     negative axis and over the 88.8-deg wedge), and the overestimate factor |x|^3/35 of the constant-in-x estimator.
(g)  HEM3 (nodes -2,-1,0,1 values + derivative at 1) numerators with the LOCKED E: strict accuracy on t^0..t^4 for every x
     plus order 5 at x = 0; degree pattern searched as in c5 (start at the stiff-decay pattern, enlarge); exact rank tests.
F1   minimal denominator degree: the system is JOINTLY LINEAR in (E, numerators), so feasibility for deg E = d (any real E,
     real or complex poles) is ONE exact rank test with E_0 = 1; family dimension given E = nullity - d.
F2   k-step Hermite x = 0 weights (k = 1..4) by exact integration of the Hermite basis, cross-checked against an
     independent solve of the classical order conditions of y_{n+1} = y_n + h sum beta_j f_{n+1-j} + h^2 gamma_0 f'_{n+1}.
F3   acoustic table: max|zeta| on z_N = iy, z_L = 0 (rHEM2), BDF2, L-stable SDIRK2 (gamma = 1 - 1/sqrt2), y = 1,2,5,10,50;
     and z_L = -1 along the acoustic axis.
Run: python -I x4_fg_part2.py
"""
import itertools
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_c_estimator as XC  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
VERSION = "x4n-v1"


# ------------------------------------------------------------------------------------------------ generic builder
def data_of(kind, s, k):
    return {"u": X.u_k, "N": X.N_k, "Nd": X.Nd_k}[kind](k, s)


def build_generic(E, blocks, degs, kmax_all, k_order_row=None, E_unknown_deg=None, rows_deg=10):
    """blocks: list of (kind, node). Identity for each k <= kmax_all (all x-coefficients) and, if k_order_row, the x^0
    coefficient of the k = k_order_row identity:  E u_k(1) - sum_b B_b(x) data_b(k; x) = 0.
    If E_unknown_deg = d, E's coefficients E_1..E_d are unknowns too (E_0 = 1 fixed), placed first."""
    sizes = [max(d + 1, 0) for d in degs]
    nE = E_unknown_deg or 0
    off = [nE]
    for s in sizes:
        off.append(off[-1] + s)
    nz = off[-1]
    A, b = [], []
    ks = [(k, rows_deg) for k in range(kmax_all + 1)] + ([(k_order_row, 1)] if k_order_row is not None else [])
    for k, nrows in ks:
        uk1 = X.u_k(k, 1)
        for r in range(nrows):
            row = [Fr(0)] * nz
            rhs = Fr(0)
            for bi, (kind, s) in enumerate(blocks):
                mult = data_of(kind, s, k)
                for i in range(sizes[bi]):
                    j = r - i
                    if 0 <= j < len(mult):
                        row[off[bi] + i] -= mult[j]
            if nE:
                # E(x) u_k(1) with E = 1 + sum_{i>=1} E_i x^i ; u_k(1) = 1 (constant)
                if r == 0:
                    rhs -= uk1[0]
                elif r <= nE:
                    row[r - 1] += uk1[0]
            else:
                Eu = X.pmul(X.to_fr(E), uk1)
                rhs -= Eu[r] if r < len(Eu) else Fr(0)
            A.append(row)
            b.append(rhs)
    return A, b, sizes, off


def lsq_res(A, b):
    Af = np.array([[float(v) for v in r] for r in A])
    bf = np.array([float(v) for v in b])
    z = np.linalg.lstsq(Af, bf, rcond=None)[0]
    for _ in range(3):
        z = z + np.linalg.lstsq(Af, bf - Af @ z, rcond=None)[0]
    return float(np.linalg.norm(Af @ z - bf))


TWO = [("u", 0), ("N", 1), ("N", 0), ("N", -1), ("Nd", 1)]
THREE = [("u", 0), ("N", 1), ("N", 0), ("N", -1), ("N", -2), ("Nd", 1)]


def main():
    rep = {"version": VERSION, "originals_missing": ["c7_degree_family_acoustic.py", "c8_L_choice.py",
                                                     "estimator_numerator.npy"]}
    L = X.locked_set()
    E = X.to_fr(L["E"])

    # ---------------------------------------------------------------- (f) F5 closed form
    E2, S2 = XC.solve_locked()
    r4 = XC.r4_poly(E2, S2)
    EWom = [-v for v in X.trim(r4[1:])]
    F5 = [0.11586, -0.015523, 0.0019315]
    f = {"ours_float64": [float(v) for v in EWom], "F5_quoted": F5,
         "abs_diff": [abs(float(a) - b) for a, b in zip(EWom, F5)],
         "rel_diff": [abs(float(a) - b) / abs(float(a)) for a, b in zip(EWom, F5)]}
    # what the quoted rounding implies: our coefficients rounded to 5 significant digits
    f["ours_rounded_5sig"] = [float("%.5g" % float(v)) for v in EWom]
    # same construction with the 6-digit E of common.py (the likely source of 0.0019315)
    Edoc = X.to_fr([1, -0.70061, 0.232401, -0.047439, 0.0063571, -0.00047864])
    A, b, sizes, _ = X.build(Edoc, (4, 4, 3, 2, 3), "two", order4=True)
    _, _, sol, _ = X.rref_solve(A, b)
    Sd = X.split(sol, sizes, X.TWO_STEP_BLOCKS)
    f["with_6digit_E_of_common_py"] = [float(-v) for v in X.trim(XC.r4_poly(Edoc, Sd)[1:])]
    # tail and 1% claim, both for our EW_om and for the quoted F5 polynomial over our E
    xs = [-mp.mpf(10) ** (e / 40) for e in range(-200, 161)]
    worst_ours, worst_F5 = 0.0, 0.0
    for x in xs:
        we = XC.W_exact(XC.OMEGA3, x)
        Ev = X.pval([XC.mpf(v) for v in E2], x)
        wo = X.pval([XC.mpf(v) for v in EWom], x) / Ev
        wf = X.pval([mp.mpf(v) for v in F5], x) / Ev
        worst_ours = max(worst_ours, float(abs(wo / we - 1)))
        worst_F5 = max(worst_F5, float(abs(wf / we - 1)))
    f["max_rel_dev_from_exact_on_[-1e4,0)_ours"] = worst_ours
    f["max_rel_dev_from_exact_on_[-1e4,0)_F5_quoted_poly"] = worst_F5
    f["tail_coef_ours"] = float(EWom[-1] / E2[-1])
    f["tail_coef_F5"] = float(F5[-1] / float(E2[-1]))
    # alpha formula: alpha = h Ndot_n - p3'(0)
    B = X.hermite_two_step()
    f["alpha_coeffs_(N_{n-1},N_n,N_{n+1},hNdot_{n+1})_plus_hNdot_n"] = [str(-X.pder(l)[0]) for l in B]
    # free bound: sup |EW_om/E| over x <= 0 and over the wedge |arg(-z)| <= 88.8 deg (z = x), vs W_om_rat(0)
    rr = np.concatenate([[0.0], np.logspace(-4, 7, 20001)])
    Ef = [float(v) for v in E2]
    Wf = [float(v) for v in EWom]
    pv = lambda c, z: sum(cc * z ** i for i, cc in enumerate(c))  # noqa: E731
    wneg = np.abs(pv(Wf, -rr) / pv(Ef, -rr))
    f["bound_sup_neg_axis"] = float(np.max(wneg))
    f["bound_at_0"] = float(Wf[0])
    sups = {}
    for ang in (30, 60, 80, 85, 88, 88.8):
        z = rr * np.exp(1j * np.deg2rad(180 - ang))
        sups[str(ang)] = float(np.max(np.abs(pv(Wf, z) / pv(Ef, z))))
    f["bound_sup_on_rays_deg_from_neg_axis"] = sups
    f["bound_at_x0_vs_current_7_1440"] = {"0.1159/24": float(EWom[0]) / 24, "7/1440": 7 / 1440,
                                          "ratio": float(EWom[0] / 24 / Fr(7, 1440))}
    # constant estimator overestimate: (7/60) / |W_om_exact(x)| vs |x|^3/35
    ov = {}
    for x in (-10, -100, -1000):
        we = XC.W_exact(XC.OMEGA3, x)
        ov[str(x)] = {"(7/60)/|W_om|": float(mp.mpf(7) / 60 / abs(we)), "|x|^3/35": abs(x) ** 3 / 35,
                      "|x|^3*7/240": abs(x) ** 3 * 7 / 240}
    f["overestimate_constant_estimator"] = ov
    rep["f_estimator"] = f

    # ---------------------------------------------------------------- (g) HEM3
    g = {}
    # stiff-decay degrees: quartic Hermite basis on nodes -2,-1,0,1 (+ derivative at 1)
    Bq = []
    conds = [[Fr(s) ** j for j in range(5)] for s in (-2, -1, 0, 1)] + [[Fr(j) for j in range(5)]]
    conds[4][0] = Fr(0)
    for jj in range(5):
        rk, _, sol, _ = X.rref_solve(conds, [Fr(int(i == jj)) for i in range(5)])
        Bq.append(sol)
    names3 = ["l_m2", "l_m1", "l_0", "l_1", "l_d"]
    dec = {}
    for nm, l in zip(names3, Bq):
        m = 0
        while X.pval(X.pder(l, m), 1) == 0:
            m += 1
        dec[nm] = m + 1                               # W ~ 1/x^(m+1)
    g["decay_powers"] = dec
    g["x0_weights_(N_{n-2},N_{n-1},N_n,N_{n+1},hNdot_{n+1})"] = [str(X.integral01(l)) for l in Bq]
    # blocks THREE = P | N(1) | N(0) | N(-1) | N(-2) | Nd(1); decay-pattern degrees deg = 5 - power
    base = [4, 5 - dec["l_1"], 5 - dec["l_0"], 5 - dec["l_m1"], 5 - dec["l_m2"], 5 - dec["l_d"]]
    g["decay_pattern_(P,W1,W0,Wm1,Wm2,Wd)"] = base
    found = []
    for extra in itertools.product(range(3), repeat=6):
        degs = [bb + e for bb, e in zip(base, extra)]
        if degs[0] > 5:
            continue
        A, b, sizes, _ = build_generic(E, THREE, degs, 4, k_order_row=5)
        rA, rAb, sol, null = X.rref_solve(A, b)
        if rA == rAb:
            found.append({"degs": degs, "unknowns": len(A[0]), "rank": rA, "family_dim": null,
                          "sum_extra": sum(extra), "P_deg": degs[0]})
    found.sort(key=lambda d: (d["unknowns"], d["family_dim"]))
    g["feasible_patterns_first10"] = found[:10]
    g["n_feasible"] = len(found)
    g["any_feasible_with_degP_le_4"] = any(d["P_deg"] <= 4 for d in found)
    # explanation check: order 5 at x = 0 with strict quartics forces P/E - e^x = O(x^6) -> needs c5 = 0
    c5 = -sum(E[i] / math.factorial(5 - i) for i in range(6))
    g["c5_of_locked_E_(x^5 coeff of trunc4(Ee^x)/E - e^x)"] = float(c5)
    # without the order-5 row (strict quartics only = classical order 4 at x = 0?)
    A, b, sizes, _ = build_generic(E, THREE, base, 4)
    rA, rAb, _, null = X.rref_solve(A, b)
    g["decay_pattern_strict_quartics_only"] = {"rank_A": rA, "rank_Ab": rAb, "family_dim": null if rA == rAb else None}
    unique = [d for d in found if d["family_dim"] == 0]
    if unique:
        best = unique[0]
        A, b, sizes, _ = build_generic(E, THREE, best["degs"], 4, k_order_row=5)
        _, _, sol, _ = X.rref_solve(A, b)
        nm6 = ["P", "W1", "W0", "Wm1", "Wm2", "Wd"]
        S3 = X.split(sol, sizes, nm6)
        g["chosen"] = best["degs"]
        g["chosen_W_at_0"] = {k: str(S3[k][0]) for k in nm6[1:]}
        g["chosen_R_at_minus_inf"] = float(S3["P"][5] / E[5]) if len(S3["P"]) == 6 else 0.0
        # A-stability of P/E on the imaginary axis
        yy = np.concatenate([np.linspace(0, 30, 300001), np.logspace(1.5, 7, 20001)])
        Pf = [float(v) for v in S3["P"]]
        Ri = np.abs(pv(Pf, 1j * yy) / pv([float(v) for v in E], 1j * yy))
        g["chosen_max_|PE(iy)|"] = float(np.max(Ri))
        xg = -np.concatenate([np.linspace(0, 30, 30001), np.logspace(1.5, 8, 20001)])
        Rn = pv(Pf, xg) / pv([float(v) for v in E], xg)
        g["chosen_sup_|PE-e^x|_neg"] = float(np.max(np.abs(Rn - np.exp(xg))))
        X.write_coef_json(os.path.join(COEF, "rHEM3_locked_E_numerators_v1.json"), {
            "version": VERSION, "name": "rHEM3 numerators, locked E, strict accuracy on t^0..t^4 + order 5 at x = 0",
            "degree_pattern": dict(zip(nm6, best["degs"])),
            "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h(EW0 N_n + EWm1 N_{n-1} + EWm2 N_{n-2})",
            "E": [float(v) for v in E], **{k: [float(v) for v in S3[k]] for k in nm6},
            "exact_30_digits": {k: [X.fr_str(v) for v in S3[k]] for k in nm6},
            "warning": "requires deg P = 5 with the locked E (see report): P/E -> const at -inf",
            "checks": {"max|P/E(iy)|": g["chosen_max_|PE(iy)|"], "R(-inf)": g["chosen_R_at_minus_inf"]}},
            os.path.abspath(__file__), {"pe_pfloor.json": X.sha256_file(X.PFLOOR)})
    rep["g_HEM3"] = g

    # ---------------------------------------------------------------- F1 minimal denominator degree (joint linear)
    f1 = {}
    for d in (2, 3, 4, 5, 6):
        degs = [d - 1, d - 1, d - 2, d - 3, d - 2]       # stiff-decay pattern (P, W1, W0, Wm, Wd)
        A, b, sizes, _ = build_generic(None, TWO, degs, 3, k_order_row=4, E_unknown_deg=d)
        rA, rAb, sol, null = X.rref_solve(A, b)
        dd = {"degs_(P,W1,W0,Wm,Wd)": degs, "unknowns_incl_E": len(A[0]), "rank_A": rA, "rank_Ab": rAb,
              "feasible_for_some_real_E": rA == rAb}
        if rA == rAb:
            dd["solution_dim_incl_E"] = null
            dd["family_dim_given_generic_E"] = null - d
        else:
            dd["joint_lsq_residual"] = lsq_res(A, b)
        f1["deg%d" % d] = dd
    # given-E checks: deg 6 with E = locked E * (1 - x/10) (a generic degree-6 E), numerators pattern (5,5,4,3,4)
    E6 = X.pmul(E, [Fr(1), Fr(-1, 10)])
    A, b, sizes, _ = build_generic(E6, TWO, [5, 5, 4, 3, 4], 3, k_order_row=4)
    rA, rAb, _, null = X.rref_solve(A, b)
    f1["deg6_given_E=lockedE*(1-x/10)"] = {"rank_A": rA, "rank_Ab": rAb, "family_dim": null if rA == rAb else None}
    rep["F1"] = f1

    # ---------------------------------------------------------------- F2 Enright family at x = 0
    f2 = {}
    for k in (1, 2, 3, 4):
        nodes = list(range(-k + 1, 2))                 # -k+1 .. 1
        deg = k + 1                                    # k+1 values + 1 derivative -> degree k+1
        conds = [[Fr(s) ** j for j in range(deg + 1)] for s in nodes] + [[Fr(j) for j in range(deg + 1)]]
        conds[-1][0] = Fr(0)
        w = []
        for jj in range(deg + 1):
            _, _, sol, _ = X.rref_solve(conds, [Fr(int(i == jj)) for i in range(deg + 1)])
            w.append(X.integral01(sol))
        # independent: order conditions for y(1) - y(0) = sum beta_j f(1-j) + gamma f'(1), exact on t^m, m = 1..k+2
        nb = k + 1
        Aoc, boc = [], []
        for m in range(1, k + 3):
            row = [Fr(m) * Fr(1 - j) ** (m - 1) if not (m == 1) else Fr(1) for j in range(nb)]
            row.append(Fr(m * (m - 1)) * Fr(1) ** (m - 2) if m >= 2 else Fr(0))
            Aoc.append(row)
            boc.append(Fr(1) - Fr(0) ** m)
        _, _, soc, _ = X.rref_solve(Aoc, boc)
        # hermite order: nodes ascending (-k+1..1) then derivative; order-conditions: beta_0 = node 1, beta_j = node 1-j
        herm_beta = {1 - jdx: w[i] for i, jdx in enumerate([1 - s for s in nodes])}
        hb = [w[nodes.index(1 - j)] for j in range(nb)]
        f2["k%d" % k] = {"beta_(f_{n+1},f_n,...)_hermite": [str(v) for v in hb], "gamma0_hermite": str(w[-1]),
                         "beta_order_conditions": [str(v) for v in soc[:nb]], "gamma0_order_conditions": str(soc[nb]),
                         "identical": hb == soc[:nb] and w[-1] == soc[nb]}
        del herm_beta
    f2["F2_quoted_gamma0"] = ["-1/6", "-1/8", "-19/180", "-3/32"]
    rep["F2"] = f2

    # ---------------------------------------------------------------- F3 acoustic table
    Sf = json.load(open(os.path.join(COEF, "rHEM2_locked_E_numerators_v1.json")))
    def rho_rhem(zL, zN):
        C = {k: complex(pv(Sf[k], zL)) for k in ("E", "P", "W1", "W0", "Wm", "Wd")}
        a = C["E"] - zN * C["W1"] - zN * (zL + zN) * C["Wd"]
        bq = -(C["P"] + zN * C["W0"])
        cq = -zN * C["Wm"]
        dsc = np.sqrt(bq * bq - 4 * a * cq + 0j)
        return max(abs((-bq + dsc) / (2 * a)), abs((-bq - dsc) / (2 * a)))

    def rho_bdf2(z):
        a, bq, cq = 1 - 2 * z / 3, -4 / 3, 1 / 3
        dsc = np.sqrt(bq * bq - 4 * a * cq + 0j)
        return max(abs((-bq + dsc) / (2 * a)), abs((-bq - dsc) / (2 * a)))

    gm = 1 - 1 / math.sqrt(2)

    def r_sdirk2(z):
        return abs((1 + (1 - 2 * gm) * z) / (1 - gm * z) ** 2)
    f3 = {}
    for y in (0.5, 1, 2, 5, 10, 50):
        f3[str(y)] = {"rHEM2_zL0": rho_rhem(0.0, 1j * y), "BDF2": rho_bdf2(1j * y), "SDIRK2_L": r_sdirk2(1j * y),
                      "rHEM2_zL-1": rho_rhem(-1.0, 1j * y), "exp(zL=-1)": math.exp(-1)}
    f3["F3_quoted"] = {"rHEM2": {"<=1": 1.0, "2": 0.979, "5": 0.667, "10": 0.368, "50": 0.091},
                       "BDF2": {"1": 0.933, "5": 0.464}, "SDIRK2": [0.997, 0.731, 0.445]}
    ys = np.logspace(-3, 3, 3001)
    rz = np.array([rho_rhem(-1.0, 1j * y) for y in ys])
    f3["zL-1_max_over_y"] = [float(rz.max()), float(ys[int(rz.argmax())])]
    rep["F3"] = f3

    with open(os.path.join(OUT, "x4_fg_part2.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()

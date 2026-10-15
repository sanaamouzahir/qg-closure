"""X4 numerics items (a), (b) and the C3 re-check (Opus lead, 2026-10-15).

(a) rHEM2 numerators from the LOCKED E (E27/results/O1/sets/pe_pfloor.json), degree pattern (4,4,3,2,3):
    exact rational solve (x4_exact) -> rounded to float64; cross-check with the downloaded c3_strict.solve_numerators_full
    (float lstsq) on the same locked E; compare with (i) the production json, (ii) the documented 6-digit set (common.py),
    and the exactness defect (exact polynomial-identity residual) of each.
(b) rHEM1 (one-step) numerators, patterns (4,4,2,2,3) [c5 default] and (4,4,3,2,3) [plan v2 text]: feasibility, uniqueness.
C3: rank/uniqueness, family dimension without the order-4 row, 'one degree lower infeasible', all-degree-5 family.
Run:  python -I x4_ab_numerators.py   (cwd anywhere outside inputs/; the inputs dir is appended to sys.path only for
the c3_strict cross-check, which defines functions only at import).
"""
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
VERSION = "x4n-v1"

# the documented 6-digit set, transcribed from inputs/novelty/common.py (E_C, P_C, W1_C, W0_C, WM_C, WD_C)
DOC = {"E": [1, -0.70061, 0.232401, -0.047439, 0.0063571, -0.00047864],
       "P": [1, 0.29939, 0.031793, 0.0013247, 1.7327e-5],
       "W1": [0.604167, -0.210632, 0.045786, -0.0063571, 0.00047864],
       "W0": [0.416667, 0.0078768, 0.0032220, 1.73e-5],
       "Wm": [-0.0208333, 0.0021468, -0.00024365],
       "Wd": [-0.125, 0.029141, -0.0049299, 0.00047864]}
JSON_MAP = {"P": "P", "W1": "Wnp1", "W0": "Wn", "Wm": "Wnm1", "Wd": "Wd"}


def fl(c):
    return [float(v) for v in c]


def maxabs(v):
    v = [abs(float(t)) for t in v]
    return max(v) if v else 0.0


def ls_distance(A, b):
    """float distance of b from range(A) (for inconsistent systems): ||A z* - b||, z* = lstsq."""
    Af = np.array([[float(v) for v in r] for r in A])
    bf = np.array([float(v) for v in b])
    z = np.linalg.lstsq(Af, bf, rcond=None)[0]
    for _ in range(3):
        z = z + np.linalg.lstsq(Af, bf - Af @ z, rcond=None)[0]
    return float(np.linalg.norm(Af @ z - bf)), float(np.linalg.svd(Af, compute_uv=False)[-1])


def exactness_defect(E, S, degs=(4, 4, 3, 2, 3), kind="two", names=X.TWO_STEP_BLOCKS):
    """max |coefficient| of the exact residual of the 4 polynomial identities + the order-4 row, for set S with
    denominator E (both converted exactly from float). Also the relative version (divided by max|b|)."""
    A, b, sizes, _ = X.build(E, degs, kind)
    z = X.pack(S, sizes, names)
    r = X.residual(A, b, z)
    return maxabs(r), maxabs(r) / maxabs(b)


def main():
    rep = {"version": VERSION}
    L = X.locked_set()
    E = L["E"]
    Efr = X.to_fr(E)
    names = X.TWO_STEP_BLOCKS

    # ---------------------------------------------------------------- C3 structure (exact, locked E)
    c3 = {}
    for tag, degs, o4 in [("pattern_44323_strict_only", (4, 4, 3, 2, 3), False),
                          ("pattern_44323_strict_plus_order4", (4, 4, 3, 2, 3), True),
                          ("one_lower_33212_strict_plus_order4", (3, 3, 2, 1, 2), True),
                          ("one_lower_33212_strict_only", (3, 3, 2, 1, 2), False),
                          ("all_deg5_strict_only", (5, 5, 5, 5, 5), False),
                          ("P5_54323_strict_only", (5, 4, 3, 2, 3), False),
                          ("production_44443_strict_plus_order4", (4, 4, 4, 4, 3), True)]:
        A, b, sizes, _ = X.build(Efr, degs, "two", order4=o4)
        rA, rAb, sol, null = X.rref_solve(A, b)
        d = {"unknowns": len(A[0]), "rows": len(A), "rank_A": rA, "rank_Ab": rAb,
             "consistent": rA == rAb, "family_dim": (null if rA == rAb else None)}
        if rA != rAb:
            d["lstsq_residual_float"], d["smallest_sv"] = ls_distance(A, b)
        c3[tag] = d
    # same structure with the ROUNDED 6-digit E (to show what changes)
    for tag, degs in [("ROUNDED_E_one_lower_33212_strict_plus_order4", (3, 3, 2, 1, 2)),
                      ("ROUNDED_E_pattern_44323_strict_plus_order4", (4, 4, 3, 2, 3))]:
        A, b, sizes, _ = X.build(X.to_fr(DOC["E"]), degs, "two", order4=True)
        rA, rAb, sol, null = X.rref_solve(A, b)
        c3[tag] = {"unknowns": len(A[0]), "rank_A": rA, "rank_Ab": rAb, "consistent": rA == rAb}
    rep["C3"] = c3

    # ---------------------------------------------------------------- (a) exact solve, locked E, pattern (4,4,3,2,3)
    A, b, sizes, _ = X.build(Efr, (4, 4, 3, 2, 3), "two", order4=True)
    rA, rAb, sol, null = X.rref_solve(A, b)
    assert sol is not None and rA == 21, (rA, rAb)
    exact = X.split(sol, sizes, names)
    regen = {k: fl(v) for k, v in exact.items()}
    # P vs trunc4(E e^x) exactly
    import math
    trunc4 = [sum(Efr[i] * Fr(1, math.factorial(k - i)) for i in range(min(k, 5) + 1)) for k in range(5)]
    rep["a_P_equals_trunc4_E_exp_exactly"] = all(trunc4[k] == exact["P"][k] for k in range(5))
    # x -> 0 weight values exactly
    rep["a_W_at_0_exact"] = {k: str(exact[k][0]) for k in ("W1", "W0", "Wm", "Wd")}
    # exact solution of the production pattern (4,4,4,4,3): do the extra top coefficients vanish exactly?
    A4, b4, s4, _ = X.build(Efr, (4, 4, 4, 4, 3), "two", order4=True)
    r4a, r4b, sol4, _ = X.rref_solve(A4, b4)
    ex4 = X.split(sol4, s4, names) if sol4 is not None else None
    if ex4 is not None:
        rep["a_production_pattern_extra_coeffs_exact"] = {"W0[4]": str(ex4["W0"][4]), "Wm[3]": str(ex4["Wm"][3]),
                                                         "Wm[4]": str(ex4["Wm"][4])}
        rep["a_production_pattern_equals_44323_exactly"] = all(
            ex4[k][:len(exact[k])] == exact[k] for k in names)

    # c3_strict cross-check (downloaded code, float lstsq) on the locked E
    sys.path.append(X.INPUTS)
    import c3_strict  # noqa: E402
    c3out, c3rank, c3nunk, c3res = c3_strict.solve_numerators_full(list(map(float, E)))
    rep["a_c3_strict_on_locked_E"] = {"rank": int(c3rank), "unknowns": int(c3nunk), "residual": float(c3res),
                                      "max_abs_diff_vs_exact": max(maxabs([a - b_ for a, b_ in zip(c3out[k], regen[k])])
                                                                   for k in names)}
    c3doc = c3_strict.solve_numerators_full(list(map(float, DOC["E"])))[0]

    # comparisons
    prod = {k: L[JSON_MAP[k]] for k in names}
    cmp = {}
    for k in names:
        n = len(regen[k])
        cmp[k] = {"regen_vs_production_maxabs": maxabs([a - b_ for a, b_ in zip(regen[k], prod[k][:n])]),
                  "production_extra_coeffs": [float(v) for v in prod[k][n:]],
                  "regen_vs_doc6_maxabs": maxabs([a - b_ for a, b_ in zip(regen[k], DOC[k])]),
                  "c3_on_rounded_E_vs_doc6_maxabs": maxabs([a - b_ for a, b_ in zip(c3doc[k], DOC[k])]),
                  "regen_vs_doc6_max_rel": max(abs(a - b_) / abs(a) for a, b_ in zip(regen[k], DOC[k]))}
    cmp["E_doc6_vs_locked_maxabs"] = maxabs([a - b_ for a, b_ in zip(DOC["E"], E)])
    rep["a_compare"] = cmp

    # exactness defects (exact residual of the identities)
    dfx = {}
    dfx["doc6_set_with_doc6_E"] = exactness_defect(DOC["E"], DOC)
    dfx["doc6_set_with_locked_E"] = exactness_defect(E, DOC)
    dfx["regen_float64_with_locked_E"] = exactness_defect(E, regen)
    dfx["production_json_with_locked_E_pattern44443"] = exactness_defect(E, prod, (4, 4, 4, 4, 3))
    dfx["c3_strict_float_with_locked_E"] = exactness_defect(E, c3out)
    rep["a_exactness_defect_[abs,rel]"] = dfx

    # function-level check on a grid (mpmath): D_J(x) = residual of the step on u = t^J (J = 0..4), divided by E
    import mpmath as mp
    mp.mp.dps = 40
    xs = [mp.mpf(0)] + [-mp.mpf(10) ** (e / 4) for e in range(-16, 17)]

    def Dfun(S, Eco, J, x):
        Ev = X.pval([mp.mpf(float(v)) for v in Eco], x)
        P, W1, W0, Wm, Wd = ([mp.mpf(float(v)) for v in S[k]] for k in names)
        u1, u0 = 1, (1 if J == 0 else 0)
        N = lambda s: (J * s ** (J - 1) if J >= 1 else 0) - x * (s ** J if J >= 1 else 1)  # noqa: E731
        Nd = lambda s: (J * (J - 1) * s ** (J - 2) if J >= 2 else 0) - x * (J * s ** (J - 1) if J >= 1 else 0)  # noqa
        num = (Ev * u1 - X.pval(W1, x) * N(1) - X.pval(Wd, x) * Nd(1) - X.pval(P, x) * u0 - X.pval(W0, x) * N(0)
               - X.pval(Wm, x) * N(-1))
        return num / Ev

    fdef = {}
    for tag, S, Eco in [("doc6", DOC, DOC["E"]), ("regen", regen, E), ("production", prod, E)]:
        fdef[tag] = [float(max(abs(Dfun(S, Eco, J, x)) for x in xs)) for J in range(4)]
    rep["a_function_defect_sup_D0..D3_on_grid"] = fdef

    # write the coefficient file
    X.write_coef_json(os.path.join(COEF, "rHEM2_locked_E_numerators_v1.json"), {
        "version": VERSION, "name": "rHEM2 numerators from the locked E (pe_pfloor), strict accuracy + order 4 at 0",
        "degree_pattern": {"P": 4, "W1": 4, "W0": 3, "Wm": 2, "Wd": 3},
        "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h EW0 N_n + h EWm N_{n-1}; ascending powers "
                      "of x = h L; W = EW/E. Names map to pe_pfloor.json: W1=Wnp1, W0=Wn, Wm=Wnm1.",
        "E": list(map(float, E)), **{k: regen[k] for k in names},
        "exact_30_digits": {k: [X.fr_str(v) for v in exact[k]] for k in names},
        "method": "exact rational Gauss-Jordan over Q with E converted exactly from float64; rank 21 of 21 unknowns; "
                  "rounded once to float64", "checks": {"exactness_defect_abs_rel": dfx["regen_float64_with_locked_E"]}},
        os.path.abspath(__file__), {"pe_pfloor.json": X.sha256_file(X.PFLOOR),
                                    "x4_exact.py": X.sha256_file(X.__file__)})

    # ---------------------------------------------------------------- (b) one-step rHEM1
    b1 = {}
    sols1 = {}
    for tag, degs in [("c5_default_44223", (4, 4, 2, 2, 3)), ("plan_44323", (4, 4, 3, 2, 3)),
                      ("full_44333", (4, 4, 3, 3, 3)), ("all4_44443", (4, 4, 4, 4, 3))]:
        for o4 in (False, True):
            A, b, sizes, _ = X.build(Efr, degs, "one", order4=o4)
            rA, rAb, sol, null = X.rref_solve(A, b)
            d = {"unknowns": len(A[0]), "rank_A": rA, "rank_Ab": rAb, "consistent": rA == rAb,
                 "family_dim": (null if rA == rAb else None)}
            if rA != rAb:
                d["lstsq_residual_float"], d["smallest_sv"] = ls_distance(A, b)
            if sol is not None:
                sols1[(tag, o4)] = X.split(sol, sizes, X.ONE_STEP_BLOCKS)
            b1[tag + ("_strict_plus_order4" if o4 else "_strict_only")] = d
    # rounded-E version of c5's default (to explain c5's 8.9e-6)
    A, b, sizes, _ = X.build(X.to_fr(DOC["E"]), (4, 4, 2, 2, 3), "one", order4=True)
    rA, rAb, _, _ = X.rref_solve(A, b)
    b1["ROUNDED_E_c5_default_44223_strict_plus_order4"] = {"rank_A": rA, "rank_Ab": rAb, "consistent": rA == rAb,
                                                           "lstsq_residual_float": ls_distance(A, b)[0]}
    rep["b_one_step"] = b1
    chosen = None
    for key in [("c5_default_44223", True), ("plan_44323", True)]:
        if key in sols1:
            chosen = key
            break
    if chosen is not None:
        S1 = sols1[chosen]
        r1 = {k: fl(v) for k, v in S1.items()}
        rep["b_chosen_pattern"] = chosen[0]
        rep["b_W_at_0_exact"] = {k: str(S1[k][0]) for k in ("W1", "W0", "Wd0", "Wd1")}
        rep["b_P_equals_rHEM2_P_exactly"] = S1["P"] == exact["P"]
        degs1 = {"c5_default_44223": (4, 4, 2, 2, 3), "plan_44323": (4, 4, 3, 2, 3)}[chosen[0]]
        rep["b_exactness_defect_float64"] = exactness_defect(E, r1, degs1, "one", X.ONE_STEP_BLOCKS)
        X.write_coef_json(os.path.join(COEF, "rHEM1_locked_E_numerators_v1.json"), {
            "version": VERSION, "name": "rHEM1 (one-step Hermite) numerators from the locked E, strict accuracy + order 4 at 0",
            "degree_pattern": dict(zip(X.ONE_STEP_BLOCKS, degs1)),
            "convention": "E u_1 - h EW1 N_1 - h^2 EWd1 Ndot_1 = P u_0 + h EW0 N_0 + h^2 EWd0 Ndot_0; ascending in x = h L",
            "E": list(map(float, E)), **r1,
            "exact_30_digits": {k: [X.fr_str(v) for v in S1[k]] for k in X.ONE_STEP_BLOCKS},
            "method": "exact rational Gauss-Jordan over Q (locked E exact from float64), rounded once to float64",
            "checks": {"exactness_defect_abs_rel": rep["b_exactness_defect_float64"]}},
            os.path.abspath(__file__), {"pe_pfloor.json": X.sha256_file(X.PFLOOR)})

    with open(os.path.join(OUT, "x4_ab_numerators.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()

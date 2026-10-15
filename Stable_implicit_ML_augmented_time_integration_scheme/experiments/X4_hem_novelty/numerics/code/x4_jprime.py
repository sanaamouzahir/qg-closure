"""X4 numerics (j'), E_DEG3 verification, degree-4 candidates (Opus lead, 2026-10-15; after Sanaa's 15:30 response).

(j') Unrestricted minimal degree, k = 2 and k = 3.
  Step 1 (algebra, exact): the strict-accuracy + order-(k+2)-at-0 system is JOINTLY LINEAR in (E, numerators), so for each
  deg E = d and numerator pattern the set of ALL admissible E (any poles) is an affine set computed exactly (sympy).
  Infeasible <=> rank A < rank [A|b] (exact). Patterns: A = stiff-decay (P deg d-1), B = every numerator deg d (P deg d).
  Necessary condition (proved in the report): P/E - e^x = O(x^{k+3}); with deg P = d-1 this needs 2d-1 >= k+2.
  Step 2 (stability): inside each feasible affine family, search for E with all poles Re > 0, |P/E| <= 1 on the
  imaginary axis and on the negative axis (penalty minimisation, many starts). For 1-parameter families a dense scan
  gives the admissible interval.
E_DEG3: Sanaa's E = [1, -0.6965676083457748, 0.2143784055638511, -0.032761268057629855] lies on the k = 2, d = 3 family
  E(tau) = 1 - (6 tau + 1/2) x + (4 tau + 1/12) x^2 - tau x^3 with tau = -E_3; analysed with tau exact (= the float).
Degree-4 candidates (3-digit poles from her table): projected onto the d = 4 family ((E e^x)_4 = 0) by adjusting E_4.
Run: python -I -B x4_jprime.py      (RAM < 400 MB)
"""
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_fg_part2 as G  # noqa: E402
import x4_sets as XS  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
VERSION = "x4n-v1"
E_DEG3 = [1.0, -0.6965676083457748, 0.2143784055638511, -0.032761268057629855]


def patterns(k, d, which):
    if k == 2:
        blocks = G.TWO
        if which == "A":
            degs = [d - 1, d - 1, d - 2, d - 3, d - 2]
        else:
            degs = [d] * 5
        return blocks, degs, 3, 4
    blocks = G.THREE
    if which == "A":
        degs = [d - 1, d - 1, d - 3, d - 3, d - 3, d - 2]
    else:
        degs = [d] * 6
    return blocks, degs, 4, 5


def family(k, d, which):
    blocks, degs, kmax, kord = patterns(k, d, which)
    A, b, sizes, off = G.build_generic(None, blocks, degs, kmax, k_order_row=kord, E_unknown_deg=d, rows_deg=d + 3)
    rA, rAb, _, null = X.rref_solve(A, b)
    rec = {"degs": degs, "unknowns_incl_E": len(A[0]), "rank_A": rA, "rank_Ab": rAb, "feasible": rA == rAb}
    if rA != rAb:
        return rec, None
    M = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in r] for r in A])
    bb = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b])
    sol, params = M.gauss_jordan_solve(bb)
    taus = list(params)
    Eexpr = [sp.Integer(1)] + [sol[i] for i in range(d)]
    Pexpr = [sol[off[0] + i] for i in range(max(sizes[0], 0))]
    # dimension of the E-part
    J = sp.Matrix([[sp.diff(e, t) for t in taus] for e in Eexpr[1:]]) if taus else sp.zeros(d, 0)
    rec["solution_dim_incl_E"] = len(taus)
    rec["E_set_dim"] = int(J.rank()) if taus else 0
    rec["E_affine"] = [str(sp.simplify(e)) for e in Eexpr]
    fE = sp.lambdify(taus, Eexpr, "numpy") if taus else (lambda *a: [float(e) for e in Eexpr])
    fP = sp.lambdify(taus, Pexpr, "numpy") if taus else (lambda *a: [float(p) for p in Pexpr])
    return rec, (taus, fE, fP)


YG = np.unique(np.concatenate([np.linspace(0, 40, 4001), np.logspace(1.6, 6, 800)]))
XG = -np.unique(np.concatenate([np.linspace(0, 40, 4001), np.logspace(1.6, 7, 800)]))


def stab_metrics(Ec, Pc):
    Ec = np.array(Ec, dtype=float)
    Pc = np.array(Pc, dtype=float)
    roots = np.roots(Ec[::-1]) if abs(Ec[-1]) > 0 else np.array([np.inf])
    Ri = np.abs(np.polyval(Pc[::-1], 1j * YG) / np.polyval(Ec[::-1], 1j * YG))
    Rn = np.polyval(Pc[::-1], XG) / np.polyval(Ec[::-1], XG)
    with np.errstate(all="ignore"):
        sup = float(np.nanmax(np.abs(Rn - np.exp(XG))))
    return {"min_Re_pole": float(np.min(roots.real)), "max_imag": float(np.nanmax(Ri)),
            "max_neg": float(np.nanmax(np.abs(Rn))), "sup": sup}


def penalty(m):
    if not np.isfinite(m["max_imag"]) or not np.isfinite(m["max_neg"]):
        return 1e6
    return (max(0.0, 1e-3 - m["min_Re_pole"]) + max(0.0, m["max_imag"] - 1 - 1e-12)
            + max(0.0, m["max_neg"] - 1 - 1e-12))


def stable_search(fam, nstart=40, seed=0):
    taus, fE, fP = fam
    n = len(taus)
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    bestfit = (np.inf, None, None)
    if n == 0:
        m = stab_metrics(fE(), fP())
        return {"n_params": 0, "min_penalty": penalty(m), "metrics": m}
    for s in range(nstart):
        p0 = rng.normal(0, [0.01, 0.05, 0.2][s % 3], n)
        f = lambda p: penalty(stab_metrics(fE(*p), fP(*p)))  # noqa: E731
        r = minimize(f, p0, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 1500})
        if r.fun < best[0]:
            best = (float(r.fun), r.x, stab_metrics(fE(*r.x), fP(*r.x)))
        if r.fun <= 0:
            g = lambda p: (stab_metrics(fE(*p), fP(*p))["sup"] + 1e3 * penalty(stab_metrics(fE(*p), fP(*p))))  # noqa
            r2 = minimize(g, r.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 2500})
            m2 = stab_metrics(fE(*r2.x), fP(*r2.x))
            if penalty(m2) <= 0 and m2["sup"] < bestfit[0]:
                bestfit = (m2["sup"], r2.x, m2)
    out = {"n_params": n, "min_penalty": best[0], "best_penalty_metrics": best[2],
           "best_penalty_params": list(map(float, best[1])) if best[1] is not None else None}
    if bestfit[1] is not None:
        out["best_stable_fit"] = {"sup": bestfit[0], "params": list(map(float, bestfit[1])), "metrics": bestfit[2],
                                  "E": [float(v) for v in fE(*bestfit[1])], "P": [float(v) for v in fP(*bestfit[1])]}
    return out


def E3_of_tau(t):
    t = Fr(t)
    return [Fr(1), -(6 * t + Fr(1, 2)), 4 * t + Fr(1, 12), -t]


def main():
    rep = {"version": VERSION, "E3_candidate.npy": "not loaded (object array; allow_pickle=False refused it)"}
    # ---------------------------------------------------------------- (j') step 1 + 2
    fams = {}
    famfile = os.path.join(OUT, "x4_jprime_families.json")
    if os.path.exists(famfile):
        fams = json.load(open(famfile))
    for k, ds in ((2, (2, 3, 4, 5)), (3, (2, 3, 4, 5, 6, 7))):
        for which in ("A", "B"):
            for d in ds:
                rec, fam = family(k, d, which)
                key = "k%d_%s_deg%d" % (k, which, d)
                if key in fams:
                    continue
                if fam is not None and d <= 6:
                    rec["stability_search"] = stable_search(fam, nstart=24 if len(fam[0]) > 1 else 6)
                fams[key] = rec
                print(key, {kk: v for kk, v in rec.items() if kk not in ("E_affine",)}, flush=True)
    rep["jprime_families"] = fams
    json.dump(fams, open(famfile, "w"), indent=1, default=str)
    # Taylor necessary condition, k = 2, d = 2: (E e^x)_2 = (E e^x)_3 = (E e^x)_4 = 0 in (E1, E2)
    E1, E2 = sp.symbols("E1 E2")
    eqs = [E2 + E1 + sp.Rational(1, 2), E2 + E1 / 2 + sp.Rational(1, 6), E2 / 2 + E1 / 6 + sp.Rational(1, 24)]
    s12 = sp.solve(eqs[:2], [E1, E2])
    rep["k2_deg2_algebra"] = {"from_first_two": {str(k_): str(v) for k_, v in s12.items()},
                              "third_equation_value": str(eqs[2].subs(s12))}
    # 1-parameter scan of the k = 2, d = 3 family: admissible tau interval
    taus = np.linspace(-0.2, 0.2, 40001)
    ok = []
    for t in taus:
        Ec = [1, -(6 * t + 0.5), 4 * t + 1 / 12, -t]
        Pc = [sum(Ec[i] / math.factorial(kk - i) for i in range(kk + 1)) for kk in range(3)]
        m = stab_metrics(Ec, Pc)
        ok.append((t, penalty(m) <= 0, m["sup"]))
    adm = [t for t, o, s in ok if o]
    rep["k2_deg3_tau_scan"] = {"admissible_tau_range": [min(adm), max(adm)] if adm else None,
                               "n_admissible": len(adm), "connected": bool(adm) and
                               (len(adm) == int(round((max(adm) - min(adm)) / (taus[1] - taus[0]))) + 1),
                               "best_sup_tau": min(((s, t) for t, o, s in ok if o), default=None)}
    # ---------------------------------------------------------------- E_DEG3
    tau = Fr(-E_DEG3[3])
    E3 = E3_of_tau(tau)
    rep["E_DEG3_on_family_maxabs_float_diff"] = max(abs(float(a) - b) for a, b in zip(E3, E_DEG3))
    a3, d3 = XS.analyse(E3, "E_DEG3 (tau = -E_3 exact)")
    rep["E_DEG3"] = a3
    # exactness defect of the float E_DEG3 with our numerators, and comparison with hem_coefficients v3
    import x4_ab_numerators as AB
    S3 = {k: [float(v) for v in d3["S"][k]] for k in X.TWO_STEP_BLOCKS}
    rep["E_DEG3_exactness_defect_with_float_E"] = AB.exactness_defect(E_DEG3, S3, (2, 2, 1, 0, 1))
    sys.path.append(os.path.join(X.X4, "inputs", "novelty_v3"))
    import hem_coefficients as H3  # noqa: E402  (v3, defines functions only)
    n3 = H3.two_step(H3.E_DEG3)
    m2 = {"P": "P", "EW1": "W1", "EW0": "W0", "EWm": "Wm", "EWd": "Wd"}
    rep["E_DEG3_vs_hem_coefficients_v3_maxdiff"] = max(max(abs(a - b) for a, b in zip(n3[k], S3[v])) for k, v in m2.items())
    rep["hem_coefficients_v3_sha256"] = X.sha256_file(os.path.join(X.X4, "inputs", "novelty_v3", "hem_coefficients.py"))
    # write E_deg3 coefficient file (two-step, estimator, HEM-S)
    payload = {"version": VERSION, "name": "rHEM2 with the degree-3 denominator E_DEG3 (Sanaa 15:30), + EW_omega + HEM-S",
               "E_family": "E(tau) = 1 - (6 tau + 1/2) x + (4 tau + 1/12) x^2 - tau x^3, tau = %r" % float(tau),
               "E": [float(v) for v in E3], "E_float_as_given": E_DEG3,
               "two_step": {k: S3[k] for k in X.TWO_STEP_BLOCKS}, "two_step_degree_pattern": [2, 2, 1, 0, 1],
               "EW_om": a3["EW_om"],
               "exact_30_digits": {k: [X.fr_str(v) for v in d3["S"][k]] for k in X.TWO_STEP_BLOCKS},
               "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h EW0 N_n + h EWm N_{n-1}",
               "checks": {k: a3[k] for k in ("min_Re_pole", "max_|PE(iy)|_y>0", "max_|PE|_neg", "sup_err_[-2000,0]",
                                             "A_alpha_PE_deg", "sum_real_min_rel_deficit", "r4_ratio_range_[-1e4,0)")}}
    if d3["HEMS"] is not None:
        payload["HEM_S"] = {k: [float(v) for v in d3["HEMS"][k]] for k in X.ONE_STEP_BLOCKS}
        payload["HEM_S_convention"] = "E u_1 - h EW1 N_1 - h^2 EWd1 Ndot_1 = P u_0 + h EW0 N_0 + h^2 EWd0 Ndot_0"
        payload["HEM_S_degree_pattern"] = list(a3["HEM_S_info"]["degs"])
    X.write_coef_json(os.path.join(COEF, "rHEM2_Edeg3_numerators_v1.json"), payload, os.path.abspath(__file__),
                      {"pe_pfloor.json": X.sha256_file(X.PFLOOR), "hem_coefficients_v3": rep["hem_coefficients_v3_sha256"]})
    # ---------------------------------------------------------------- degree-4 candidates
    cands = {"deg4_two_complex": [complex(3.17, 1.17), complex(3.17, -1.17), complex(1.61, 3.56), complex(1.61, -3.56)],
             "deg4_two_real_one_complex": [5.06, 3.23, complex(1.90, 2.96), complex(1.90, -2.96)]}
    rep["deg4_candidates"] = {}
    for name, poles in cands.items():
        cdesc = np.poly([complex(p) for p in poles])          # monic, roots = poles, descending
        Ef = np.real(cdesc[::-1] / cdesc[-1])                 # ascending, E(0) = 1 -> E = prod(1 - x/p)
        Efr = [Fr(float(v)) for v in Ef]
        viol = Efr[4] + Efr[3] + Efr[2] / 2 + Efr[1] / 6 + Fr(1, 24)
        Efr_p = Efr[:4] + [-(Efr[3] + Efr[2] / 2 + Efr[1] / 6 + Fr(1, 24))]
        a4, _ = XS.analyse(Efr_p, name + " (projected: E_4 := -(E_3 + E_2/2 + E_1/6 + 1/24))")
        a4["taylor4_violation_before_projection"] = float(viol)
        a4["E_before_projection"] = [float(v) for v in Efr]
        rep["deg4_candidates"][name] = a4
    with open(os.path.join(OUT, "x4_jprime.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "jprime_families"}, indent=1, default=str))


if __name__ == "__main__":
    main()

"""X4 E-form vs W-form audit (Sanaa 2026-10-15 ~18:30), task 2(a): scalar cancellation of the partial fractions.

For each denominator (locked pe_pfloor, degree 5; pe_deg3, degree 3) and each rational weight
F in {1/E, P/E, W1 = EW_{n+1}/E, W0 = EW_n/E, Wm1 = EW_{n-1}/E, Wd = EW_d/E}:
    F(x) = sum_j c_j / (1 - x/p_j),   c_j = num(p_j) / prod_{i != j} (1 - p_j/p_i)    (all numerators proper)
digits lost at x = max_j |c_j / (1 - x/p_j)| / |F(x)|  (log10), and the float64 PF evaluation error vs mpmath (50 digits).
Also: |E(x)| (= cond E(X) on the negative axis, since |E| >= 1 there), the production per-pair form
[(1-x/p)(1-x/p*)]^-1 = 2 Re[A/(1-x/p)], A = 1/(1 - p/p*) (o1_gpu.make_mheat_r2): its digits lost per pair, and
the Horner E-form term spread max_k |e_k x^k| / |E(x)|.  Poles and coefficients read from the set JSONs (not retyped).
    python x4_eform_scalar.py   -> ../eform/scalar_cancellation.json + printed table
"""
import json
import math
import os

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SETS = {"pe_pfloor": os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json"),
        "pe_deg3": os.path.join(EXP, "X4_hem_novelty", "scheme", "sets", "pe_deg3.json")}
XS = [-10.0, -100.0, -1000.0, -2400.0, -1e4]
mp.mp.dps = 50


def poly(c, x):
    return sum(ci * x ** k for k, ci in enumerate(c))


def main():
    out = {}
    for nm, path in SETS.items():
        d = json.load(open(path))
        E = [float(v) for v in d["E"]]
        poles = [complex(a, b) for a, b in d["poles"]]
        # exact roots check: E(p) == 0 (independent: coefficients vs listed poles)
        root_chk = max(abs(poly(E, p)) for p in poles)
        lead_chk = abs(E[-1] - (-1) ** len(poles) / np.prod(poles).real * 1.0)
        nums = {"1/E": [1.0], "P/E": d["P"], "W1": d["Wnp1"], "W0": d["Wn"], "Wm1": d["Wnm1"], "Wd": d["Wd"]}
        res = {"root_check_max_abs_E(p)": root_chk, "leading_coef_check": lead_chk, "poles": d["poles"], "rows": []}
        mpp = [mp.mpc(p.real, p.imag) for p in poles]
        for fn, num in nums.items():
            num = [float(v) for v in num]
            cj = []
            cj_mp = []
            for j, pj in enumerate(poles):
                den = np.prod([1.0 - pj / pi for i, pi in enumerate(poles) if i != j])
                cj.append(poly(num, pj) / den)
                denm = mp.fprod([1 - mpp[j] / mpp[i] for i in range(len(poles)) if i != j])
                cj_mp.append(mp.fsum([mp.mpf(v) * mpp[j] ** k for k, v in enumerate(num)]) / denm)
            for x in XS:
                Fx_mp = mp.fsum([mp.mpf(v) * mp.mpf(x) ** k for k, v in enumerate(num)]) / \
                    mp.fsum([mp.mpf(v) * mp.mpf(x) ** k for k, v in enumerate(E)])
                terms = [c / (1.0 - x / p) for c, p in zip(cj, poles)]
                pf64 = sum(terms).real
                mx = max(abs(t) for t in terms)
                lost = mx / abs(float(Fx_mp))
                err = abs(pf64 - float(Fx_mp)) / abs(float(Fx_mp))
                res["rows"].append({"F": fn, "x": x, "F_x": float(Fx_mp), "max_term": mx,
                                    "digits_lost": math.log10(lost), "max_term_over_sum": lost,
                                    "pf_float64_rel_err": err, "max_abs_residue": max(abs(c) for c in cj)})
        # production per-pair form + Horner spread
        pair = []
        for x in XS:
            Ex = abs(poly(E, x))
            spread = max(abs(e * x ** k) for k, e in enumerate(E)) / Ex
            per = []
            for p in poles:
                if p.imag > 0:
                    A = 1.0 / (1.0 - p / p.conjugate())
                    t = A / (1.0 - x / p)
                    s = 2.0 * t.real
                    exact = 1.0 / ((1.0 - x / p) * (1.0 - x / p.conjugate())).real
                    per.append({"pole": [p.real, p.imag], "abs_A": abs(A), "digits_lost": math.log10(abs(2 * t) / abs(s)),
                                "rel_err": abs(s - exact) / abs(exact)})
            pair.append({"x": x, "abs_E": Ex, "horner_term_spread": spread, "pairs": per})
        res["production_pairs_and_E"] = pair
        out[nm] = res
    os.makedirs(os.path.join(HERE, "..", "eform"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "..", "eform", "scalar_cancellation.json"), "w"), indent=1)
    for nm, res in out.items():
        print("== %s  root check %.1e" % (nm, res["root_check_max_abs_E(p)"]))
        for r in res["production_pairs_and_E"]:
            print("  x=%8.0f |E|=%.2e horner spread=%.2f  pair digits lost %s" % (
                r["x"], r["abs_E"], r["horner_term_spread"], ["%.2f" % q["digits_lost"] for q in r["pairs"]]))
        for r in res["rows"]:
            print("  %-4s x=%8.0f  F=% .3e  max|c/(1-x/p)|=%.3e  digits lost %.2f  pf64 rel err %.1e  max|c|=%.2e" % (
                r["F"], r["x"], r["F_x"], r["max_term"], r["digits_lost"], r["pf_float64_rel_err"],
                r["max_abs_residue"]))


if __name__ == "__main__":
    main()

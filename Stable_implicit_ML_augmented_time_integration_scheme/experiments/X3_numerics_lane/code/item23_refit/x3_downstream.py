"""X3 items 3 + 2(b): what changes downstream when E changes (pe_pfloor -> pe_x3r).  Pure numpy, read-only imports.

(1) E and P: new coefficients; P = trunc_4(E e^x) (automatic); numerators by poly_exact_set (residual reported).
(2) The heat-factor shifts p_j: one 6c factor (I - dt L / p_j) per real pole, one complex solve per pair
    (o1_gpu.make_mheat_r2 reads the poles from the set json: nothing else to change).  Reported per pole: |p|, Re p, and
    the worst factor conditioning on the stiff axis min_{z <= 0} |1 - z / p| = 1 (all z <= 0 real, Re p > 0) and on the
    left half plane min_{Re z <= 0} |1 - z/p| = Re p / |p| (advective / complex modes of dt L, item 2a).  The CG
    iteration count of a factor grows like sqrt(cond) ~ sqrt(dt |lambda|max / |p|): ratio new/old reported.
(3) e_est: the coded estimate is |(7/1440) dt D_4| with D_4 the confluent 4th difference of N (e8_formulas.py:51-67).
    Neither the 7/1440 nor the difference formula depends on E: 7/1440 is the x = 0 Hermite-cubic remainder, and every
    polynomial-exact set has the same x -> 0 weights (29/48, 5/12, -1/48, -1/8), so D_4(0) is common.  What changes is
    the TRUE defect on u = s^5 (N quartic: exactly the data D_4 measures), D_5(x) (o1_design.D_of, J = 5;
    at x = 0 it must equal the e_est value (7/1440) N^(4) = (7/1440) 120 = 7/12 in magnitude: checked): reported for both sets, and the ratio
    D_4(x) / D_4(0) = the factor by which e_est mis-scales the stiff modes (the calibration Builder A measures for
    pe_pfloor in item 4).  Also R_P(x) = P/E - e^x (invisible to e_est).
Usage: python x3_downstream.py -> results/downstream.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.append(os.path.join(EXP, "E27_order4_recovery", "code"))
import o1_design as OD  # noqa: E402

SETS = {"pe_pfloor": os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json"),
        "pe_x3r": os.path.join(HERE, "sets", "pe_x3r.json")}
XS = (0.0, -0.5, -1.0, -2.0, -5.0, -10.0, -20.0, -50.0, -150.0, -600.0, -2000.0)


def main():
    out = {}
    for nm, p in SETS.items():
        S = json.load(open(p))
        S2, res, rank = OD.poly_exact_set(np.array(S["E"]))
        num_dev = max(float(np.max(np.abs(np.array(S2[k]) - np.array(S[k])))) for k in ("P", "Wnp1", "Wn", "Wnm1",
                                                                                          "Wd"))
        xs = np.array([x if x != 0 else -1e-6 for x in XS])
        w = OD.weights(S, xs)
        D4 = OD.D_of(w, xs, 5)                         # u = s^5 <-> N = u' quartic (D_4 data)
        RP = w["R"] - np.exp(xs)
        poles = [complex(a, b) for a, b in S["poles"]]
        out[nm] = {
            "E": S["E"], "poly_exact_resid": res, "numerators_vs_poly_exact_set_max": num_dev,
            "poles": [{"p": [z.real, z.imag], "abs": abs(z), "re": z.real, "lhp_cond": z.real / abs(z)}
                      for z in poles],
            "min_abs_pole": float(min(abs(z) for z in poles)), "min_lhp_cond": float(min(z.real / abs(z) for z in poles)),
            "D4": {str(x): float(v) for x, v in zip(XS, D4)},
            "D4_over_D4_0": {str(x): float(v / D4[0]) for x, v in zip(XS, D4)},
            "RP": {str(x): float(v) for x, v in zip(XS, RP)},
            "sup_summary": OD.sup_summary(S),
        }
    for nm in SETS:
        d0 = out[nm]["D4"]["0.0"]
        out[nm]["D5_at_0_vs_7_over_12"] = abs(abs(d0) - 7.0 / 12.0)
        assert abs(abs(d0) - 7.0 / 12.0) < 1e-4, (nm, d0)        # x = -1e-6 stands for 0
    a, b = out["pe_pfloor"], out["pe_x3r"]
    out["factor_its_ratio_sqrt"] = float(np.sqrt(a["min_abs_pole"] / b["min_abs_pole"]))
    with open(os.path.join(HERE, "results", "downstream.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for nm in SETS:
        r = out[nm]
        print("%s: |p|min %.4f, min Re p/|p| %.4f, poly-exact resid %.1e, numerators vs rebuild %.1e" % (
            nm, r["min_abs_pole"], r["min_lhp_cond"], r["poly_exact_resid"], r["numerators_vs_poly_exact_set_max"]))
        print("   D5(0) = %.6f (7/12 = %.6f); D5(x)/D5(0)" % (r["D4"]["0.0"], 7 / 12) + ": %s" % ", ".join("%s:%.3g" % (k, v) for k, v in r["D4_over_D4_0"].items()))
        print("   R_P(x):      %s" % ", ".join("%s:%.2e" % (k, v) for k, v in r["RP"].items()))
        print("   sup_summary: %s" % {k: "%.3e" % v for k, v in r["sup_summary"].items()})
    print("hardest-factor CG iteration ratio new/old ~ sqrt(|p|min old / new) = %.4f" % out["factor_its_ratio_sqrt"])
    return out


if __name__ == "__main__":
    main()

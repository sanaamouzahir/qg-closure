"""E13 PART_A: markdown tables from results/A/{order,pred,prod}.  Usage: python tables.py [order|pred|prod|all]"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "A")
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def g(x, f="%.2e"):
    return "–" if x is None else (f % x)


if what in ("order", "all"):
    print("\n### order\n")
    for fn in sorted(glob.glob(os.path.join(RES, "order", "*.json"))):
        d = json.load(open(fn))
        rows = d["rows"]
        Ms = [r["M"] for r in rows]
        ge = [r["global_err"] for r in rows]
        oe = [r["one_step_err"] for r in rows]
        sl = lambda e: [("%.2f" % np.log2(e[i + 1] / e[i])) if e[i] and e[i + 1] else "–" for i in range(len(e) - 1)]
        print("| %s | %s | M = %s | global %s | slopes %s | one-step %s | slopes %s | passes %s | f %s | stops %s |" % (
            d["prob"], d["arm"], "/".join("%g" % m for m in Ms), " / ".join(g(e) for e in ge), " / ".join(sl(ge)),
            " / ".join(g(e) for e in oe), " / ".join(sl(oe)),
            "/".join(g(r["passes_mean"], "%.1f") for r in rows), "/".join(g(r["f_equiv_mean"], "%.0f") for r in rows),
            "; ".join("%g:%s" % (r["M"], ",".join("%s=%d" % kv for kv in r["stops"].items())) for r in rows)))
        print("   ref self-error rel %.1e; worst final G/G0 %s; post %s; r5 applied %s" % (
            d["ref_self_error_rel_T"], "/".join(g(r["worst_final_G_over_G0"], "%.0e") for r in rows),
            [r["post_stops"] for r in rows], [r["r5_applied"] for r in rows]))

if what in ("pred", "all"):
    print("\n### pred\n")
    for fn in sorted(glob.glob(os.path.join(RES, "pred", "*.json"))):
        d = json.load(open(fn))
        print("\n%s  dt %.4g  true root from %s (|G_true|/|G0| %s), ref self-err/step %.1e" % (
            d["cell"], d["dt"], d.get("true_root_from"), d.get("true_root_Gtrue_over_G0"), d.get("ref_self_err_rel_step", -1)))
        print("| arm | e1 | spread/e1 | d_true/e1 | G_true/G0 (tauP1e-3) | passes | inner | f_equiv | stop |")
        print("|---|---|---|---|---|---|---|---|---|")
        for a, r in d["arms"].items():
            q = r["runs"]["tauP1e-3"]
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (a, g(r["e1"]), g(r["spread_over_e1"]),
                  g(r.get("d_true_over_e1")), g(q["Gtrue_over_G0"]), q["passes_total"], q["inner_total"],
                  q["f_equiv"], q["stop"]))

if what in ("prod", "all"):
    print("\n### prod\n")
    for fn in sorted(glob.glob(os.path.join(RES, "prod", "*.json"))):
        d = json.load(open(fn))
        npass = sum(bool(c.get("PASS")) for c in d["cells"].values())
        print("\n%s: %d / %d pass" % (d["arm"], npass, len(d["cells"])))
        print("| cell | status | PASS | ratio (pred) | passes | inner/step | f/step | capped | stops |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c, r in d["cells"].items():
            rp = "%s (%s)" % (g(r.get("ratio_mean_6_20"), "%.6f"), g(r.get("pred_ratio_mean_6_20"), "%.6f")) \
                if "ratio_mean_6_20" in r else "rho err %s" % g(r.get("rho_err_rel"))
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (c, r.get("status"), r.get("PASS"), rp,
                  g(r.get("passes_mean"), "%.2f"), g(r.get("inner_per_step_mean"), "%.1f"),
                  g(r.get("f_equiv_per_step"), "%.0f"), r.get("capped_steps"), r.get("stops")))

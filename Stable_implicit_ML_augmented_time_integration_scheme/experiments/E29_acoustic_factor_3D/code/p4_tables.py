"""E29 tables from results/P4/<tag>/*.jsonl: one row per cell with measured raw f per step, wall s per step, passes,
inner iterations, stop clauses, error vs RK3 h/4, false-convergence events.  Usage: python p4_tables.py TAG -> results/P4/<TAG>/tables.md"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)


def main():
    tag = sys.argv[1]
    d = os.path.join(E29, "results", "P4", tag)
    md = ["# E29 P4 ladder tables (%s)" % tag, "",
          "Per cell: 1 RK3 start interval + n scheme steps. f/step and wall/step are medians over the steps run (measured).",
          "inner = inner iterations summed over the step's passes (median). Error = production norm vs RK3 at h_RK3/4 at the end time.", ""]
    for fn in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        rows = [json.loads(l) for l in open(fn)]
        if not rows:
            continue
        r0 = rows[0]
        md += ["## %s %d^3, kappa x %g, t0 = %.3f, h_RK3 = %.4e, acoustic CFL of h_RK3 = %.4f" % (
            r0["case"], r0["N"], r0["kappa_scale"], r0["t0"], r0["h_rk3"], r0["cfl_of_h"]), "",
               "| CFL | M | dt | form | steps ok | stop clauses | passes | inner/step | f/step | wall s/step | false conv. | err vs RK3 h/4 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda x: (x["formspec"], x["cfl"])):
            st = r["steps"]
            med = lambda k: float(np.median([s[k] for s in st])) if st else float("nan")  # noqa: E731
            fc = sum((s.get("true_res") or {}).get("false_outer", 0) for s in st) if st else 0
            md.append("| %g | %.1f | %.3e | %s | %d/%d | %s | %s | %.0f | %.0f | %.1f | %s | %s |" % (
                r["cfl"], r["M"], r["dt"], r["formspec"], r["steps_ok"], r["nsteps"],
                ",".join(sorted(set(str(s["stop"]) for s in st))), "/".join(str(s["passes"]) for s in st),
                med("inner_total"), med("n_f"), med("wall_s"), fc,
                "%.2e" % r["err_vs_rk3_h4"] if r["err_vs_rk3_h4"] is not None else "-"))
        md.append("")
    open(os.path.join(d, "tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

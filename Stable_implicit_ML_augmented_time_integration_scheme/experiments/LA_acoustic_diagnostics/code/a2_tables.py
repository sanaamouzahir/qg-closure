"""L-A2 tables: marches (results/A2/march/*.json) as arms x CFL, unit costs, controls.  -> results/A2/tables_A2.md
Counted cost of one M^-1 application in f-equivalents (E31 f-count law: a chord product = 2 f; FFT applies measured
against one f, results/A2/units_N*.json): H and P = their measured wall in f (heat CG work is not an f but is the
cost), X = measured FFT-apply wall in f, X3 = 2 X + 2 f (one chord product)."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "A2")
ARMS = ["H", "P", "X", "X3", "XR", "HR"]   # XR / HR: v1.2 section 2b (chord rebuilt every pass)
CFLS = [1, 2, 3, 4, 6, 8]


def load():
    cells = {}
    for fn in glob.glob(os.path.join(RES, "march", "*.json")):
        d = json.load(open(fn))
        cells[(d["N"], d["cfl"], d["arm"])] = d
    return cells


def per_apply(N):
    fn = os.path.join(RES, "units_N%d.json" % N)
    if not os.path.exists(fn):
        return None
    u = json.load(open(fn))["f_equiv_median"]
    return {"H": u["H"], "P": u["P"], "X": u["X"], "X3": 2 * u["X"] + 2.0, "XR": u["X"], "HR": u["H"]}


def cell_str(d):
    steps = d["steps"]
    ramp = d["ramp"]
    allsteps = ramp + steps
    inner = [i for s in steps for i in s["inner_its"]] or [i for s in ramp for i in s["inner_its"]]
    caps = sum(1 for s in allsteps for i, st in zip(s["inner_its"], [None] * len(s["inner_its"])) if i >= 100)
    last = allsteps[-1]["stop"] if allsteps else "-"
    st = "ok" if d["status"] == "ok" else ("F@ramp%d" % len(ramp) if d["status"] == "failed_ramp" else "F@j%d" % (len(steps) + 1))
    err = ("%.2e" % d["err_end"]) if d.get("err_end") is not None else "-"
    return "%s; inner med %s; caps %d; %s; err %s; f %d" % (st, ("%.0f" % np.median(inner)) if inner else "-", caps,
                                                          last if d["status"] != "ok" else "E1", err, d["f_total"])


def main():
    cells = load()
    md = ["# L-A2 tables (code/a2_tables.py)", ""]
    for N in (16, 32):
        u = per_apply(N)
        md += ["## Marches, Taylor–Green %d^3 (kappa x%d); window = 24 CFL-1 intervals; cell = status; median inner its per pass (scheme steps; ramp if none); inner-cap hits; clause; end error vs RK3 h/4; raw f" % (N, 8 if N == 16 else 4), "",
               "| arm | M^-1 cost (f) | " + " | ".join("CFL %g" % c for c in CFLS) + " |",
               "|---|---|" + "---|" * len(CFLS)]
        for a in ARMS:
            row = ["%s" % a, ("%.2f" % u[a]) if u else "-"]
            for c in CFLS:
                d = cells.get((N, float(c), a))
                row.append(cell_str(d) if d else "")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
        # inner-iteration flatness rule
        md += ["Reading rule (spec L-A2 section 2): inner its <= 2 x the CFL-1 count to CFL 4, cost <= 1.5 x heat-only per application, no rung lost.", ""]
        for a in ARMS:
            d1 = cells.get((N, 1.0, a))
            if not d1 or not d1["steps"]:
                continue
            base = np.median([i for s in d1["steps"] for i in s["inner_its"]])
            ratios = []
            for c in (2, 3, 4):
                d = cells.get((N, float(c), a))
                if d and d["steps"] and d["status"] == "ok":
                    ratios.append("%g: %.1fx" % (c, np.median([i for s in d["steps"] for i in s["inner_its"]]) / base))
                elif d:
                    ratios.append("%g: %s" % (c, d["status"]))
            md.append("- %s: CFL-1 median inner %.0f; %s" % (a, base, ", ".join(ratios)))
        md.append("")
    for N in (16, 32):
        fn = os.path.join(RES, "units_N%d.json" % N)
        if os.path.exists(fn):
            u = json.load(open(fn))
            md += ["Unit walls %d^3 (f-equivalents, median of 11 interleaved, [min, max]): " % N +
                   ", ".join("%s %.2f [%.2f, %.2f]" % (k, u["f_equiv_median"][k], *u["f_equiv_range"][k]) for k in u["f_equiv_median"]), ""]
    fn = os.path.join(RES, "controls", "cap400_N32_cfl3.json")
    if os.path.exists(fn):
        c = json.load(open(fn))
        md += ["Control (section 4): heat-only, cap 400, 32^3 CFL 3: its %d, status %s, final rel %.2e, true rel %.2e" % (
            c["its"], c["status"], c["final_rel"], c["true_rel"]), ""]
    open(os.path.join(RES, "tables_A2.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()

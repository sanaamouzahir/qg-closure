"""Table of the U1 run (out/u1_<grid>.json): CG iterations and operator-equivalent applications per (M, shift, rhs,
method), the growth ratios M_max / M_min, and the spec 2.3 pass criterion (+mgpc: its grow <= 2x over the M range for
every shift; Jacobi: >= 10x).  NaN-safe.   python u1_table.py [--grid 128]  -> prints markdown, writes out/u1_<g>.md"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=128)
    a = ap.parse_args()
    d = json.load(open(os.path.join(HERE, "out", "u1_%d.json" % a.grid)))
    rows = [r for r in d["rows"] if "its" in r]
    Ms = sorted({r["M"] for r in rows})
    meths = []
    for r in rows:
        if r["method"] not in meths:
            meths.append(r["method"])
    shifts = []
    for r in rows:
        if r["shift"] not in shifts:
            shifts.append(r["shift"])
    L = ["# U1 %d^3 (state %s)" % (a.grid, json.dumps(d["state"])), "",
         "unit walls: %s" % json.dumps(d.get("unit_wall")), ""]
    verdict = []
    for rhs in ("random", "heat"):
        L.append("## rhs = %s: CG iterations (operator-equivalent applications)" % rhs)
        L.append("| shift | method | " + " | ".join("M=%d" % m for m in Ms) + " | its growth | max rel diff vs Jacobi |")
        L.append("|---|---|" + "---|" * (len(Ms) + 2))
        for sh in shifts:
            for me in meths:
                cells, its = [], {}
                diffs = []
                for m in Ms:
                    q = [r for r in rows if r["M"] == m and r["shift"] == sh and r["rhs"] == rhs and r["method"] == me]
                    if not q:
                        cells.append("-")
                        continue
                    r = q[0]
                    its[m] = r["its"]
                    cells.append("%d (%.0f)%s" % (r["its"], r["op_equiv"], "" if r["converged"] else " NC"))
                    if r.get("rel_diff_vs_jacobi") is not None and math.isfinite(r["rel_diff_vs_jacobi"]):
                        diffs.append(r["rel_diff_vs_jacobi"])
                g = (its[Ms[-1]] / its[Ms[0]]) if (Ms[0] in its and Ms[-1] in its and its[Ms[0]] > 0) else float("nan")
                L.append("| %s | %s | %s | %s | %s |" % (sh, me, " | ".join(cells),
                                                        ("%.2f" % g) if math.isfinite(g) else "-",
                                                        ("%.1e" % max(diffs)) if diffs else "-"))
                if me in ("jacobi", "mg") and math.isfinite(g):
                    verdict.append((rhs, sh, me, g))
        L.append("")
    mg_ok = all(g <= 2.0 for (_, _, me, g) in verdict if me == "mg")
    jac = [g for (_, _, me, g) in verdict if me == "jacobi"]
    L.append("## pass criterion (spec 2.3)")
    L.append("+mgpc its growth <= 2 for every shift and rhs: %s (max %.2f)"
             % (mg_ok, max([g for (_, _, me, g) in verdict if me == "mg"] or [float("nan")])))
    L.append("Jacobi growth >= 10 for every shift and rhs: %s (min %.2f, max %.2f)"
             % (all(g >= 10 for g in jac), min(jac or [float("nan")]), max(jac or [float("nan")])))
    txt = "\n".join(L)
    open(os.path.join(HERE, "out", "u1_%d.md" % a.grid), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

"""Combined table per n: new scheme (N) and earlier scheme (O) under the production norm (Part A / partA_O entries) and
the floored-momentum norm (partA_floor entries), next to the user's predictions.  Pure python (no jax).
    python e9aF_tables.py [partA_entries] [partA_O_entries] [partA_floor_entries] [out.md]
Amplitude ratio a_{n+1}/a_n: mean over steps 3-20 [min, max]; c = capped steps (of 20; ratios of capped steps included);
inner = max / mean inner iterations per pass over the march; d = steps done if < 20.  Slope = FD (c = 1e-7) everywhere.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e9a_gpu import NS, ytag  # noqa: E402

R = os.path.join(E9, "results")
ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "partA", "entries")
ENT_O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "partA_O", "entries")
ENT_F = sys.argv[3] if len(sys.argv) > 3 else os.path.join(R, "partA_floor", "entries")
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(R, "partA_floor", "tables_floor.md")
YS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
PRED4 = {"O": {0.5: 0.955, 1.0: 0.918, 1.5: 1.054, 2.0: 1.47, 2.5: 2.10},
         "N": {0.5: 0.956, 1.0: 0.914, 1.5: 0.879, 2.0: 0.847, 2.5: 0.812}}


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def cell(row):
    if row is None:
        return "-"
    per = row.get("per_step")
    if per is None:
        return str(row.get("status"))
    use = [p["amp_ratio"] for p in per if p["step"] >= 3 and p["amp_ratio"] is not None]
    its = [i for p in per for i in p["inner_its_per_pass"]]
    nc = sum(1 for p in per if p["capped"])
    s = ("%.4f [%.4f, %.4f]" % (sum(use) / len(use), min(use), max(use))) if use else "no ratio"
    s += "; c %d" % nc
    s += "; inner %s/%s" % ((max(its), "%.0f" % (sum(its) / len(its))) if its else ("-", "-"))
    if len(per) < 20:
        s += "; d %d (%s)" % (len(per), row.get("status"))
    return s


L = ["# New (N) and earlier (O) scheme, production vs floored-momentum norm, seeded plane waves "
     "(measured; slope = FD (c = 1e-7))", "", __doc__.split("\n", 2)[2].strip(), ""]
for n in NS:
    L.append("## n = %d cells per wavelength\n" % n)
    hdr = ["y", "N, production norm", "N, floored norm", "O, production norm", "O, floored norm"]
    if n == 4:
        hdr += ["N predicted", "O predicted"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for y in YS:
        t = ytag(y)
        cells = ["%g" % y, cell(ld(ENT_A, "A1|n%d|y%s" % (n, t))), cell(ld(ENT_F, "F|N|n%d|y%s" % (n, t))),
                 cell(ld(ENT_O, "O|n%d|y%s" % (n, t))), cell(ld(ENT_F, "F|O|n%d|y%s" % (n, t)))]
        if n == 4:
            cells += ["%.3f" % PRED4["N"][y] if y in PRED4["N"] else "-",
                      "%.3f" % PRED4["O"][y] if y in PRED4["O"] else "-"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for sch in ("N", "O"):
        for y in YS:
            r = ld(ENT_F, "F|%s|n%d|y%s" % (sch, n, ytag(y)))
            if r and r.get("per_step"):
                L.append("- floored %s, y = %g, inner its per pass per step: %s" % (sch, y, " ; ".join(
                    "/".join(str(i) for i in p["inner_its_per_pass"]) + ("C" if p["capped"] else "")
                    for p in r["per_step"])))
    L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)

"""E13 PART_A: pass matrix (P f/passes per step, or F(step)/F(cap)/F(wall n)) over results/A/prod/<arm>.json.
Usage: python passmat.py arm1,arm2,...   Entries as section 2 of the part file."""
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "A", "prod")
CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2", "spot02_c0.5", "spot02_c1", "wave6_y1", "wave6_y2"]
arms = sys.argv[1].split(",")
D = {a: json.load(open(os.path.join(RES, a + ".json")))["cells"] for a in arms}
print("| cell | " + " | ".join(arms) + " |")
print("|---|" + "---|" * len(arms))
for c in CELLS:
    row = []
    for a in arms:
        r = D[a].get(c)
        if r is None:
            row.append("–")
        elif r.get("PASS"):
            row.append("P %d/%.1f" % (round(r["f_equiv_per_step"]), r["passes_mean"]))
        else:
            st = r.get("status", "")
            if "failed_stop_rule" in st:
                row.append("F(%s)" % st.split()[-1])
            elif "wall" in st:
                row.append("F(wall %d, %d capped)" % (r["steps_done"], r["capped_steps"]))
            elif st == "ok":
                row.append("F(cap %d)" % r["capped_steps"] if r["capped_steps"] else "F(ratio %.1f%%)" % (100 * r["ratio_vs_pred_rel"]))
            else:
                row.append("F(%s)" % st[:20])
    print("| %s | " % c + " | ".join(row) + " |")
print("| **passed** | " + " | ".join("**%d/%d**" % (sum(bool(D[a].get(c, {}).get("PASS")) for c in CELLS),
                                                   sum(c in D[a] for c in CELLS)) for a in arms) + " |")

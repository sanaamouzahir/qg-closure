"""PART_B: read-only look at the ruled stop rule in other parts' result files (no runs).
 (a) PART_A production marches (results/A/prod/<arm>.json): R1 (= weights frozen at u_n, floored norm, ruled rule) must
     reproduce PART_B's frozen-at-u_n floored-norm baseline cell by cell (independent code path) -> asserted agreement
     of status / steps / stop counts / ratio; plus, for every arm, stop-clause counts and the cells failed by the rule.
 (b) PART_E marches (results/E/march_<problem>_<arm>.json): every step's stop kind; for every failed step, the floor
     ||G||/||G0|| that failed it (margin to the 1e-3 threshold), whether earlier steps were clean, and the largest
     accepted floor value; pass-cap acceptances (stop 'cap_hit' or similar) with their ||G||/||G0||.
Usage: python xcheck_other_parts.py -> results/B/xcheck_other_parts.json + printout"""
import glob
import json
import os

E13 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(E13, "results")
out = {"doc": __doc__, "A_vs_B": {}, "A_arms": {}, "E": []}

# ---------------- (a) PART_A
B = json.load(open(os.path.join(RES, "B", "cells_frozen_un_floor_base.json")))["cells"]
A1 = json.load(open(os.path.join(RES, "A", "prod", "R1.json")))["cells"]
for c, b in B.items():
    if c not in A1:
        continue
    a, br = A1[c], b["summary"]["R"]
    bfail = br["status"].startswith("FAILED")
    afail = a["status"].startswith("failed_stop_rule")
    bsteps = br["steps_completed"] + (1 if bfail else 0)
    rel_b, fl_b, fail_b = br["kinds"].get("S0_rel1e-6", 0), br["kinds"].get("S0fix_10x_floor", 0), int(bfail)
    rel_a, fl_a = a["stops"].get("S0_rel1e-6", 0), a["stops"].get("S0fix_10x_floor", 0)
    fail_a = a["stops"].get("S0fix_FAIL_floor", 0)
    rb, ra = br.get("ratio_mean_6_end"), a.get("ratio_mean_6_20")
    row = {"B_status": br["status"], "A_status": a["status"], "B_steps": bsteps, "A_steps": a["steps_done"],
           "B_rel/floor/fail": [rel_b, fl_b, fail_b], "A_rel/floor/fail": [rel_a, fl_a, fail_a],
           "B_cap_accept": br["kinds"].get("cap_accept", 0), "A_stops": a["stops"],
           "B_ratio": rb, "A_ratio": ra, "B_fequiv": br["nf_per_step"], "A_fequiv": a["f_equiv_per_step"],
           "B_PASS": br["PASS_E9"], "A_PASS": a["PASS"]}
    row["agree_status"] = (bfail == afail) and (bsteps == a["steps_done"]) and (br["PASS_E9"] == a["PASS"])
    row["ratio_rel_diff"] = (abs(rb / ra - 1) if (rb and ra) else None)
    out["A_vs_B"][c] = row
    print("A-vs-B %-11s B %-34s A %-28s steps %2d/%2d stops B %s A %s ratio %s f %.0f/%.0f PASS %s/%s" % (
        c, br["status"], a["status"], bsteps, a["steps_done"], [rel_b, fl_b, fail_b], a["stops"],
        "%.2e" % row["ratio_rel_diff"] if row["ratio_rel_diff"] is not None else "-",
        br["nf_per_step"] or 0, a["f_equiv_per_step"] or 0, br["PASS_E9"], a["PASS"]))
for f in sorted(glob.glob(os.path.join(RES, "A", "prod", "*.json"))):
    d = json.load(open(f))
    arm = d.get("arm", os.path.basename(f))
    tot, fails, failcells, capped = {}, 0, [], 0
    for c, v in d["cells"].items():
        for k, n in v.get("stops", {}).items():
            tot[k] = tot.get(k, 0) + n
        if v["status"].startswith("failed_stop_rule"):
            fails += 1
            failcells.append(c)
        capped += v.get("capped_steps", 0)
    out["A_arms"][arm] = {"stops_total": tot, "cells_failed_by_rule": fails, "cells": len(d["cells"]),
                          "capped_steps_total": capped, "failed_cells": failcells}
    print("A arm %-6s cells %2d failed-by-rule %2d stops %s capped steps %d" % (arm, len(d["cells"]), fails, tot, capped))

# ---------------- (b) PART_E
for f in sorted(glob.glob(os.path.join(RES, "E", "march_*.json"))):
    d = json.load(open(f))
    for M, c in d.get("cells", {}).items():
        st = c.get("steps")
        if not st:
            continue
        kinds = {}
        for x in st:
            kinds[x["stop"]] = kinds.get(x["stop"], 0) + 1
        acc = [x for x in st if x["status"] in ("ok", "not_converged")]   # cap_hit steps are accepted with status not_converged
        flo = [x["final_G"] for x in acc if x["stop"] and "floor" in x["stop"]]
        caps = [x["final_G"] for x in acc if x["stop"] not in ("S0_rel1e-6", "S0fix_10x_floor")]
        fl = [x for x in st if x["stop"] == "S0fix_FAIL_floor"]
        row = {"file": os.path.basename(f), "problem": d.get("problem"), "arm": d.get("arm"), "M": M,
               "acoustic_CFL": c.get("acoustic_CFL"), "status": c["status"], "steps_done": c["n_steps_done"],
               "steps_planned": c["n_steps_planned"], "kinds": kinds, "capped_steps": c.get("capped_steps"),
               "max_accepted_floor_G": max(flo) if flo else None,
               "cap_accept_G": caps,
               "fail": None if not fl else {"step": fl[0]["k"], "pass": fl[0]["passes"], "floor_over_G0": fl[0]["floor"],
                                            "margin_over_1e-3": fl[0]["floor"] / 1e-3 if fl[0]["floor"] else None,
                                            "capped_before": sum(1 for x in st[:-1] if x["capped"])},
               "err": c.get("err"), "stable": c.get("stable")}
        out["E"].append(row)
        print("E %-24s M %-5s %-32s kinds %s maxfloorG %s cap-acc G %s fail %s" % (
            row["file"], M, c["status"], kinds, "%.1e" % row["max_accepted_floor_G"] if flo else "-",
            ["%.1e" % g for g in caps if g is not None], row["fail"]))
json.dump(out, open(os.path.join(RES, "B", "xcheck_other_parts.json"), "w"), indent=1, default=float)

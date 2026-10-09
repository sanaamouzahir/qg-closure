"""PART_B: evidence on the pass-cap acceptance that the ruled rule leaves silent (no runs; reads results/B).
(1) Every ruled-rule pass-cap acceptance in the 72 cell marches and the 24 order marches: ||G||/||G0|| at acceptance.
(2) What those capped steps did to the answer: for each cell march with ruled-rule pass-cap acceptances, per step the
    scheme error (vs accumulated RK3 CFL 0.1) and the seeded-mode amplitude of the capped (full-residual) march against
    the UNCAPPED marches of the same cell with the other two residual forms (all steps met 1e-6) and against the linear
    prediction (companion matrix).  The forms differ as schemes only by the weight treatment, which at amplitude 1e-4 is
    a tiny nonlinear effect, so this bounds the effect of the capped steps from above.
(3) Synthetic sequences through code/tools/stop_rule.RulingRule (the shared implementation, unchanged) showing the two
    paths by which a pass-cap acceptance can carry a large ||G||: (a) slow monotone decrease (never a stall);
    (b) a stall registers a small floor, then the iterates diverge (each > 10 floor) until the cap; the driver keeps
    the LAST iterate (c4_step.Step1D.run returns u of the last pass with status not_converged).
Usage: python cap_evidence.py -> results/B/cap_evidence.json + printout"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(E13, "results", "B")
sys.path.insert(0, os.path.join(E13, "code", "tools"))
import stop_rule as SR  # noqa: E402

out = {"doc": __doc__, "cap_accepts": [], "per_step": {}, "synthetic": {}}
# (1)
for f in sorted(glob.glob(os.path.join(RES, "cells_*_base.json"))):
    d = json.load(open(f))
    for c, v in d["cells"].items():
        for x in v["records"]["R"]["steps"]:
            if x["kind"] == "cap_accept":
                out["cap_accepts"].append({"set": "cells", "form": d["form"], "norm": d["norm"], "case": c,
                                           "step": x["step"], "G_over_G0": x["G_over_G0"]})
n_order_cap = 0
for f in sorted(glob.glob(os.path.join(RES, "order_*_base.json"))):
    d = json.load(open(f))
    for M, row in d["rows"].items():
        k = row["rules"]["R"]["kinds"].get("cap_accept", 0)
        if k:
            n_order_cap += k
            out["cap_accepts"].append({"set": "order", "form": d["form"], "norm": d["norm"], "case": d["problem"] + " M" + M,
                                       "count": k, "max_G_over_G0_accepted_any_clause": row["rules"]["R"]["max_G_over_G0"]})
gc = [a["G_over_G0"] for a in out["cap_accepts"] if a["set"] == "cells"]
out["cells_cap_accept_count"] = len(gc)
out["cells_cap_accept_G_range"] = [min(gc), max(gc)] if gc else None
out["order_cap_accept_count"] = n_order_cap
print("ruled-rule pass-cap acceptances: cells %d (G/G0 %.1e .. %.1e), order %d" % (
    len(gc), min(gc), max(gc), n_order_cap))
# (2)
for norm in ("floor", "prod"):
    F = {fm: json.load(open(os.path.join(RES, "cells_%s_%s_base.json" % (fm, norm))))["cells"]
         for fm in ("full", "frozen_un", "lin_uP")}
    for c in F["full"]:
        st = F["full"][c]["records"]["R"]["steps"]
        if not any(x["kind"] == "cap_accept" for x in st):
            continue
        rows = []
        for i, x in enumerate(st):
            if x["fail"]:
                break
            row = {"step": x["step"], "kind": x["kind"], "G_over_G0": x["G_over_G0"], "nf": x["nf"],
                   "scheme_err_full": x.get("scheme_err"), "onestep_err": x.get("onestep_err_rel")}
            for fm in ("frozen_un", "lin_uP"):
                so = F[fm][c]["records"]["R"]["steps"]
                if i < len(so) and not so[i]["fail"]:
                    row["scheme_err_" + fm] = so[i].get("scheme_err")
                    row["kind_" + fm] = so[i]["kind"]
                    if "amp" in x and "amp" in so[i]:
                        row["amp_rel_diff_vs_" + fm] = abs(x["amp"] / so[i]["amp"] - 1)
            rows.append(row)
        sm = F["full"][c]["summary"]["R"]
        capd = [r for r in rows if r["kind"] == "cap_accept"]
        rel_se = [abs(r["scheme_err_full"] / r["scheme_err_lin_uP"] - 1) for r in rows
                  if r.get("scheme_err_lin_uP") and r.get("kind_lin_uP") == "S0_rel1e-6"]
        rel_fr = [abs(r["scheme_err_full"] / r["scheme_err_frozen_un"] - 1) for r in rows
                  if r.get("scheme_err_frozen_un") and r.get("kind_frozen_un") == "S0_rel1e-6"]
        summ = {"n_steps": len(rows), "n_cap_accept": len(capd),
                "max_rel_diff_scheme_err_vs_frozen_un_1e-6_steps": max(rel_fr) if rel_fr else None,
                "cap_G_over_G0": [r["G_over_G0"] for r in capd],
                "max_rel_diff_scheme_err_vs_lin_uP_1e-6_steps": max(rel_se) if rel_se else None,
                "max_amp_rel_diff_vs_lin_uP": max([r.get("amp_rel_diff_vs_lin_uP", 0) for r in rows]) if rows else None,
                "ratio_vs_pred_rel": sm.get("ratio_vs_pred_rel"), "status": sm["status"],
                "nf_capaccept_mean": float(np.mean([r["nf"] for r in capd])) if capd else None,
                "nf_lin_uP_mean": F["lin_uP"][c]["summary"]["R"]["nf_per_step"]}
        out["per_step"]["full_%s_%s" % (norm, c)] = {"summary": summ, "rows": rows}
        print("full %-5s %-10s %s: %d cap accepts G/G0 %s | max |sch_full/sch_lin - 1| %s | vs frozen %s | max amp diff vs lin %s | "
              "ratio vs pred %s | f-equiv cap step %.0f vs lin %.0f" % (
                  norm, c, sm["status"], len(capd), ["%.1e" % g for g in summ["cap_G_over_G0"]],
                  "%.2e" % summ["max_rel_diff_scheme_err_vs_lin_uP_1e-6_steps"] if rel_se else "-",
                  "%.2e" % summ["max_rel_diff_scheme_err_vs_frozen_un_1e-6_steps"] if rel_fr else "-",
                  "%.1e" % summ["max_amp_rel_diff_vs_lin_uP"] if summ["max_amp_rel_diff_vs_lin_uP"] else "-",
                  "%.1e" % summ["ratio_vs_pred_rel"] if summ["ratio_vs_pred_rel"] is not None else "-",
                  summ["nf_capaccept_mean"] or 0, summ["nf_lin_uP_mean"] or 0))
# (3)


def feed(seq, cap=10):
    r = SR.RulingRule(1.0)
    for k, g in enumerate(seq[:cap], 1):
        st, kind = r.update(g)
        if st:
            return {"stopped_at_pass": k, "kind": kind, "accepted_G_over_G0": g if not r.failed else None,
                    "floor": r.floor}
    return {"stopped_at_pass": None, "kind": "cap_hit (accepted by the driver, last iterate)",
            "accepted_G_over_G0": seq[cap - 1], "floor": r.floor}


slow = [0.89 ** k for k in range(1, 11)]                                   # 11% decrease per pass: never a stall
div = [1e-2, 1e-4, 1.14e-4]                                              # stall at pass 3, floor 1e-4 -> normal floor accept
div_b = [1e-2, 1e-4, 2e-3, 5e-3, 2e-2, 8e-2, 0.3, 1.0, 3.0, 10.0]         # stall at pass 3 (floor 1e-4 <= 1e-3), but every
#                                                                          later pass > 10 floor: no stop until the cap
out["synthetic"] = {"slow_monotone_0.89_per_pass": {"seq": slow, "result": feed(slow)},
                    "stall_then_accept": {"seq": div, "result": feed(div)},
                    "stall_floor_1e-3_then_diverge": {"seq": div_b, "result": feed(div_b)}}
for k, v in out["synthetic"].items():
    print("synthetic %-32s -> %s" % (k, v["result"]))
json.dump(out, open(os.path.join(RES, "cap_evidence.json"), "w"), indent=1, default=float)

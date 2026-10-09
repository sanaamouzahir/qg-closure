"""Part F diagnostic (NOT a production setting): is the inner Krylov budget the remaining blocker?  The winner
(G-wn+floor) on flow_y3.5 and rest_y7 with inner_cap 300 and 1000 (production 100).  Writes capdiag.json."""
import json, os, sys
import partF_run as R
SF = R.SF
out = {}
for cap in (300, 1000):
    SF.CS.CFG["inner_cap"] = cap
    for cell in ("flow_y3.5", "rest_y7"):
        R.WALL = 900
        o, _ = R.march(SF.make_step_g("un"), 1.0, cell)
        out["%s_cap%d" % (cell, cap)] = o
        print(cell, cap, o["status"], o.get("ratio_mean_6_20"), o.get("pred_ratio_mean_6_20"), o["inner_its_per_pass_mean"],
              o["inner_its_per_pass_max"], o["passes_mean"], o["capped_steps"], flush=True)
        json.dump(out, open(os.path.join(R.RES, "capdiag.json"), "w"), indent=1, default=str)

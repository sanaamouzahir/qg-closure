"""E13 PART_D: markdown tables from results/D/{d_toy,d_toy_g,d3b_jxf}.json (no jax).
Usage: python d_tables.py <json> [<json> ...]"""
import json
import sys

import numpy as np

NAMES = {"V0": "production (no sound in L)", "V1": "Step9 full residual", "V2": "Step9 linearised about u^P",
         "V4": "Step9 frozen at u_n"}


def fmt(x, d=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e4):
        return "%.1e" % x
    return ("%." + str(d) + "g") % x


def row_of(r):
    rows = r.get("rows", [])
    rat = r.get("amp_ratios", [])
    w = rat[2:] if len(rat) > 3 else rat
    pr = r.get("pred_ratios", [])[2:len(rat)] if len(rat) > 3 else r.get("pred_ratios", [])[:len(rat)]
    st = {}
    for x in rows:
        st[x["stop"]] = st.get(x["stop"], 0) + 1
    inner = [i for x in rows for i in x["inner"] if i is not None]
    nfe = [x["n_f"] + 2 * x.get("n_jvp_frozen", 0) for x in rows]
    errs = [x["one_step_err"] for x in rows if "one_step_err" in x]
    return {"status": r["status"], "steps": len(rows), "ratio": float(np.mean(w)) if w else None,
            "ratio_minmax": (min(w), max(w)) if w else None, "pred": float(np.mean(pr)) if pr else None,
            "R": r.get("R_iy"), "passes": float(np.mean([x["passes"] for x in rows])) if rows else None,
            "inner": float(np.mean(inner)) if inner else None, "capped": sum(x["capped"] for x in rows),
            "rel": st.get("S0_rel1e-6", 0), "floor": st.get("S0fix_10x_floor", 0) + st.get("S0_10x_floor", 0),
            "fail": st.get("S0fix_FAIL_floor", 0), "cap": st.get("cap_hit", 0),
            "err1": errs[0] if errs else None, "errmed": float(np.median(errs)) if errs else None,
            "dist": rows[0].get("dist_to_tight_fullG_over_err") if rows else None,
            "tight_err": rows[0].get("tight_fullG_err") if rows else None,
            "cb": max([x.get("checkerboard_p", 0) for x in rows]) if rows else None,
            "cost": float(np.mean(nfe)) if nfe else None}


def table(path):
    d = json.load(open(path))
    out = ["\n### %s (stop rule: %s)\n" % (path.split("/")[-1].split("\\")[-1], d.get("stop_rule", "old (pre-ruling)"))]
    cells = []
    for k in d["marches"]:
        c = k.split("|")[0]
        if c not in cells:
            cells.append(c)
    for c in cells:
        t = d.get("tight", {}).get(c)
        r0 = next((v for k, v in d["marches"].items() if k.startswith(c + "|") and "y" in v), None)
        hdr = "**%s**" % c
        if r0:
            hdr += ": y = %.3g, acoustic CFL %.3g, Δt/h_RK3 = %.3g, |R(iy)| = %.5f" % (r0["y"], r0["CFL_ac"], r0["M_over_hRK3"], r0["R_iy"])
        if t:
            hdr += "; tight full-G step-1 solve: %s after %d passes (‖G‖/‖G0‖ %s)" % (
                "reached 1e-6" if t["reached_1e-6"] else "NOT reached", t["passes"], fmt(t["G_final_over_G0"]))
        out.append(hdr + "\n")
        out.append("| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ("V0", "V0f", "V1", "V1f", "V2", "V2f", "V4", "V4f"):
            r = d["marches"].get("%s|%s" % (c, arm))
            if r is None:
                continue
            if "rows" not in r:
                out.append("| %s | %s | | | | | | | | | | |" % (arm, r.get("status")))
                continue
            x = row_of(r)
            if not (t and t.get("reached_1e-6")):
                x["dist"] = "n/a (true-G ref not converged)" if x["dist"] is not None else None
            mm = "[%s, %s]" % (fmt(x["ratio_minmax"][0], 5), fmt(x["ratio_minmax"][1], 5)) if x["ratio_minmax"] else ""
            out.append("| %s%s | %s, %d steps | %s %s | %s | %s | %s | %d | %d/%d/%d/%d | %s; %s | %s | %s | %s |" % (
                NAMES[arm[:2]], " + floor" if arm.endswith("f") else "", x["status"], x["steps"], fmt(x["ratio"], 6), mm,
                fmt(x["pred"], 6), fmt(x["passes"], 2), fmt(x["inner"], 3), x["capped"], x["rel"], x["floor"], x["fail"],
                x["cap"], fmt(x["err1"]), fmt(x["errmed"]), fmt(x["dist"]), fmt(x["cb"]), fmt(x["cost"], 3)))
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(table(p))

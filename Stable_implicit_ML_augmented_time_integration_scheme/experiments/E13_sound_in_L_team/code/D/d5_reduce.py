"""E13 PART_D task D5: reduce the fetched GPU diagnostic H2 (E9 results/partH_fetched, READ-ONLY) into numbers for the
report, recomputed from the per-step entries (not copied from any report), with coherence checks:
  (1) summary fields recomputed from the steps == the job's own summary;
  (2) triangle inequality per step: | e_Gwn - e_prod | <= d <= e_Gwn + e_prod  (d = |u_Gwn - u_prod|, all in the
      production norm of u_n, e = one-step error vs RK3);
  (3) the distance of the frozen answer from the production answer in units of (a) the frozen arm's own error (the
      job's ratio) and (b) the production arm's error, with the production arm's convergence state attached (only a
      step where production met the 1e-6 clause has a production answer that is the true-G root to solve tolerance).
Usage: python d5_reduce.py  -> results/D/d5_h2_reduced.json + stdout table"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(os.path.dirname(E13), "E9_sound_in_L", "results", "partH_fetched")
OUT = os.path.join(E13, "results", "D")


def red(path):
    rec = json.load(open(path))
    row = rec["row"]
    steps = row["steps"]
    out = {"entry": rec["entry_id"], "job": rec["job_id"], "M": row["M"], "steps": []}
    viol = 0
    for s in steps:
        a, b = s["arms"]["prod"], s["arms"]["Gwn"]
        d = s["diff_Gwn_vs_prod"]
        ep, eg = a["one_step_err"], b["one_step_err"]
        ok = abs(eg - ep) <= d * (1 + 1e-9) and d <= (eg + ep) * (1 + 1e-9)
        viol += 0 if ok else 1
        out["steps"].append({"step": s["step"], "prod_stop": a["stop"], "prod_G": a["G_final_over_G0"],
                             "Gwn_stop": b["stop"], "Gwn_G": b["G_final_over_G0"], "err_prod": ep, "err_Gwn": eg,
                             "d": d, "d_over_errGwn": d / eg, "d_over_errProd": d / ep,
                             "errGwn_over_errProd": eg / ep, "triangle_ok": ok,
                             "cost_prod_tf": a["t_step_tf"], "cost_Gwn_tf": b["t_step_tf"],
                             "nf_prod": a["n_f"], "nf_Gwn": b["n_f"], "njvp_Gwn": b["n_jvp"]})
    st = out["steps"]
    rs = {}
    for arm, key in (("prod", "prod"), ("Gwn", "Gwn")):
        A = [s["arms"][key] for s in steps]
        rs[arm] = {"stops": {c: sum(1 for x in A if x["stop"] == c) for c in sorted(set(x["stop"] for x in A))},
                   "passes_mean": float(np.mean([x["passes"] for x in A])),
                   "inner_mean": float(np.mean([i for x in A for i in x["inner_its_per_pass"]])),
                   "inner_caps": int(sum(x["inner_cap_hits"] for x in A)),
                   "G_med": float(np.median([x["G_final_over_G0"] for x in A])),
                   "cost_mean_tf": float(np.mean([x["t_step_tf"] for x in A])),
                   "err_med": float(np.median([x["one_step_err"] for x in A]))}
    js = row["summary"]
    same = all(abs(rs[k]["passes_mean"] - js[k]["passes_mean"]) < 1e-12 and rs[k]["stops"] == js[k]["stops"]
               and abs(rs[k]["err_med"] - js[k]["one_step_err_median"]) < 1e-18 for k in ("prod", "Gwn"))
    out["recomputed_summary"] = rs
    out["summary_matches_job"] = bool(same)
    out["triangle_violations"] = viol
    out["wall_change_Gwn_vs_prod"] = rs["Gwn"]["cost_mean_tf"] / rs["prod"]["cost_mean_tf"] - 1.0
    conv = [x for x in st if x["prod_stop"] == "S0_rel1e-6"]
    out["steps_where_prod_met_1e-6"] = [x["step"] for x in conv]
    out["at_those_steps"] = [{"step": x["step"], "d_over_errProd(true root units)": x["d_over_errProd"],
                              "errGwn_over_errProd": x["errGwn_over_errProd"]} for x in conv]
    out["tight"] = steps[0].get("tight_full")
    out["H1"] = row.get("H1", {}).get("self_check")
    out["timings"] = row.get("timings")
    return out


if __name__ == "__main__":
    res = {}
    for i in ("H2__TGVr_128__x20", "H2__B2_64__x5"):
        r = red(os.path.join(SRC, i + ".json"))
        res[i] = r
        print("\n==", r["entry"], "M", r["M"], "summary recomputed == job:", r["summary_matches_job"],
              "triangle violations:", r["triangle_violations"], "wall change %.1f%%" % (100 * r["wall_change_Gwn_vs_prod"]))
        print(json.dumps(r["recomputed_summary"]))
        print("step | prod stop, G | Gwn stop, G | err prod | err Gwn | d/errGwn | d/errProd | errGwn/errProd")
        for s in r["steps"]:
            print("%d | %s %.1e | %s %.1e | %.2e | %.2e | %.2f | %.2f | %.2f" % (
                s["step"], s["prod_stop"], s["prod_G"], s["Gwn_stop"], s["Gwn_G"], s["err_prod"], s["err_Gwn"],
                s["d_over_errGwn"], s["d_over_errProd"], s["errGwn_over_errProd"]))
        print("prod met 1e-6 at steps", r["steps_where_prod_met_1e-6"], r["at_those_steps"])
    json.dump(res, open(os.path.join(OUT, "d5_h2_reduced.json"), "w"), indent=1)

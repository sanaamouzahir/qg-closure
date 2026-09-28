"""E3 plan: the fixed-step ladder of one case, from its archived adaptive 64^3 run (pure python, login-node safe).

    python e3_plan.py Q1 K1 G125            # writes setup/<case>/{plan.json, case.json, numerical_setup.json}

dt_min = min over the horizon of the adaptive run's dt_used (tables/steps.csv or step_history.csv).
dt0    = out_dt / n0 with n0 = ceil(out_dt / dt_min)  (<= dt_min, so every fixed step is stable throughout;
         output times k*out_dt fall exactly on step multiples).  Rung m: dt = dt0/m, m in (1, 2, 4, 8=reference).
h_RK3(t_k), h_heat_cp(t_k), h_heat_cv(t_k), h_ac(t_k), h_visc(t_k): the adaptive log row nearest to t_k
(JAX-Fluids formula limits at CFL 0.5, the heat limits with its 0.1 factor; recorded by the P2 recorder).
"""
import json
import math
import os
import shutil
import sys

import numpy as np

import e3_common as C


def make_plan(cid, N, t_end, out_dt, dt_min, source, tag="", extra=None):
    n_out = int(round(t_end / out_dt))
    assert abs(n_out * out_dt - t_end) < 1e-12, (t_end, out_dt)
    n0 = int(math.ceil(out_dt / dt_min - 1e-12))
    dt0 = out_dt / n0
    assert dt0 <= dt_min * (1 + 1e-12)
    rungs = {}
    for m in C.LADDER_M:
        spo = n0 * m
        rungs[str(m)] = {"m": m, "dt": out_dt / spo, "steps_per_output": spo, "n_steps_to_t_end": n_out * spo,
                         "n_steps_total": n_out * spo + (max(C.REF_OFFSETS) if m == C.M_REF else 0)}
    plan = {"case_id": cid, "N": N, "t_end": t_end, "out_dt": out_dt, "n_out": n_out, "dt_min_adaptive": dt_min,
            "dt_min_source": source, "n0": n0, "dt0": dt0, "rungs": rungs,
            "ref_offsets_steps": list(C.REF_OFFSETS), "fd_spacings_ref_steps": [C.S1, C.S2],
            "local_test_m": list(C.LOCAL_M), "total_steps_all_rungs": sum(r["n_steps_total"] for r in rungs.values())}
    if extra:
        plan.update(extra)
    return plan


def plan_case(cid, N=64):
    c = C.CASES[cid]
    run = C.case_run_dir(cid)
    case = json.load(open(C.case_json_path(cid, N)))
    if "case_json_src" in c:                         # E1-style case file: set the grid (E1 make_case_setup)
        for ax_ in "xyz":
            case["domain"][ax_]["cells"] = N
    t_end = float(c.get("t_end", case["general"]["end_time"]))
    out_dt = float(c.get("out_dt", case["general"]["save_dt"]))
    log = C.read_adaptive_log(run)
    t, dt = log["t"], log["dt_used"]
    sel = t - dt < t_end                   # steps that start before t_end (the one crossing t_end included)
    i = int(np.argmin(np.where(sel, dt, np.inf)))
    dt_min = float(dt[i])
    hist = []
    for k in range(int(round(t_end / out_dt)) + 1):
        tk = k * out_dt
        j = int(np.argmin(np.abs(t - tk)))
        row = {"k": k, "t": tk, "t_row": float(t[j]), "h_RK3": float(dt[j])}
        for key, name in (("dtlim_heat_cp", "h_heat_cp"), ("dtlim_heat_cv", "h_heat_cv"),
                          ("dtlim_acoustic", "h_ac"), ("dtlim_viscous", "h_visc")):
            row[name] = float(log[key][j]) if key in log else None
        if k > 0:
            w = (t > tk - out_dt) & (t <= tk)
            row["h_RK3_min_interval"] = float(dt[w].min()) if w.any() else None
        hist.append(row)
    extra = {"case": c["case"], "lane": c["lane"], "family": c["family"], "heater": c["heater"], "pops": c["pops"],
             "adaptive_run": os.path.relpath(run, C.ROOT), "adaptive_log": os.path.relpath(log["_file"], C.ROOT),
             "adaptive_log_header": log["_header"], "t_at_dt_min": float(t[i]), "step_at_dt_min": i,
             "adaptive_n_steps": int(t.size), "adaptive_t_final": float(t[-1]),
             "case_json_src": os.path.relpath(C.case_json_path(cid, N), C.ROOT),
             "case_json_sha256": C.sha256(C.case_json_path(cid, N)),
             "num_json_src": os.path.relpath(C.num_json_path(cid), C.ROOT),
             "num_json_sha256": C.sha256(C.num_json_path(cid)),
             "limits_at_outputs": hist}
    plan = make_plan(cid, N, t_end, out_dt, dt_min, "min dt_used of %s" % os.path.basename(log["_file"]), extra=extra)
    if c.get("same_base"):      # restart ladders use the from-IC base step dt0 (restart_n0 -> n0)
        for r in plan["limits_at_outputs"]:
            if r.get("h_RK3_min_interval") is not None:
                r["h_RK3_min_interval"] = dt_min
        plan["same_base_note"] = "h_RK3_min_interval overridden with dt_min: restart base step = dt0"
    d = os.path.dirname(C.plan_path(cid))
    os.makedirs(d, exist_ok=True)
    if "case_json_src" in c:
        C.json_atomic(os.path.join(d, "case.json"), case)          # the N-cell version of the E1 case file
        extra["case_json_sha256"] = C.sha256(os.path.join(d, "case.json"))
        plan["case_json_sha256"] = extra["case_json_sha256"]
        plan["case_json_note"] = "E1 case_hit.json with cells = %d (source sha %s)" % (N, C.sha256(C.case_json_path(cid, N)))
    else:
        shutil.copyfile(C.case_json_path(cid, N), os.path.join(d, "case.json"))
        assert C.sha256(os.path.join(d, "case.json")) == extra["case_json_sha256"]
    shutil.copyfile(C.num_json_path(cid), os.path.join(d, "numerical_setup.json"))
    C.json_atomic(C.plan_path(cid), plan)
    return plan


if __name__ == "__main__":
    for cid in sys.argv[1:]:
        p = plan_case(cid)
        print("%-5s dt_min=%.6e (t=%.4f)  n0=%d dt0=%.6e  n_out=%d  steps(all rungs)=%d" % (
            cid, p["dt_min_adaptive"], p["t_at_dt_min"], p["n0"], p["dt0"], p["n_out"], p["total_steps_all_rungs"]))

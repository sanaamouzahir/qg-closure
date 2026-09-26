"""Section-3 table + check summary of every states/<S>_<N>/output/state.json.  Pure python (no jax): login-safe.

    python e2_states_summary.py            # text table
    python e2_states_summary.py --json     # the same as json
"""
import json
import os
import sys

from e2_paths import STATE_ORDER, GRIDS, state_files


def row(S, N):
    p = state_files(S, N)["meta"]
    if not os.path.exists(p):
        return {"state": S, "grid": N, "status": "missing"}
    m = json.load(open(p))
    q, c, hs = m.get("quantities", {}), m.get("checks", {}), m.get("h_RK3_sources", {})
    st = c.get("wrapper_vs_euler_stepper", {})
    r = {"state": S, "grid": N, "verified": m.get("verified"), "t": m.get("t"), "h_RK3": m.get("h_RK3"),
         "dx": q.get("dx"), "max_alpha_cv": q.get("max_alpha_cv"), "max_vmag_plus_c": q.get("max_vmag_plus_c"),
         "max_sum_abs_ui_plus_c": q.get("max_sum_abs_ui_plus_c"), "lambda_diff": q.get("lambda_diff"),
         "lambda_ac": q.get("lambda_ac"), "ratio": q.get("ratio"), "max_mach": q.get("max_mach"),
         "min_rho": q.get("min_rho"), "max_T": q.get("max_T"), "binding": q.get("binding_limit"),
         "dt_limit_rel": q.get("dt_min_limit_rel_vs_time_control"),
         "h_src": {k: hs.get(k) for k in ("step", "dt_used", "dt_next", "dt_time_control_on_restart",
                                          "rel_diff_dt_next_vs_restart", "dt_used_step10") if k in hs},
         "stepper": {k: v.get("rel_l2_dt_before") for k, v in st.items()},
         "stepper_fit": {k: v.get("rel_l2_dt_fit") for k, v in st.items()},
         "e1_vs_e2": c.get("E2_noheater_vs_E1_f", {}).get("max_abs"),
         "worker": c.get("worker_path_f_ref", {}).get("rel_l2"),
         "snapshot": c.get("snapshot_diff", {}).get("max_abs"),
         "e1_state": c.get("E1_state_diff", {}).get("max_abs"),
         "heater": {k: c.get("heater", {}).get(k) for k in ("P_discrete", "S_E_max", "max_abs_rho_u_v_w_slots",
                                                             "S_E_vs_numpy_Q_max_abs")} if "heater" in c else None,
         "heater_f_minus_S": c.get("f_heater_minus_f_noheater_vs_S", {}).get("rel_l2"),
         "failures": [f["check"] for f in m.get("failures", [])], "job": m.get("job"),
         "source": m.get("source", {}).get("h5") or m.get("source", {}).get("path")}
    return r


def main():
    rows = [row(S, N) for S in STATE_ORDER for N in GRIDS]
    if "--json" in sys.argv:
        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()

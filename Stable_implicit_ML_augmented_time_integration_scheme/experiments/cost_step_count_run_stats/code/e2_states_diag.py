"""Diagnosis of a failed wrapper-vs-EULER-stepper check (e2_states.py).  GPU job only (imports jax).

    python e2_states_diag.py --state H1 --grid 128 [--sets G V] [--scale 1000]

Reads the builder's files (setup/case.json, setup/case_restart.json, setup/numerical_setup.json); never changes
state.json.  Per (term set, limiter):
  (1) the E2 check as in e2_states.py: rel_l2((u_new - u)/dt_before, g), g = f_set(u) (+ S for H, sets != C);
  (2) the output-rounding reference: u_ref = fl(u + dt_before * g) in numpy float64; per cell
      |u_new - u_ref| in units of ulp(u_ref) (max, count > 1 ulp), and the rel_l2 that pure state rounding
      (|err| = 0.5 ulp(u_new) per cell, rms) produces: floor_rms = ||ulp(u_new)/sqrt(12)|| / (dt ||g||);
  (3) the same check with the stepper dt replaced by scale * dt_before (tcv.physical_timestep_size, the only dt
      the EULER step uses; f's dt argument set to the same value): if (1) is state rounding, rel drops ~1/scale.
Writes states/<S>_<N>/logs/stepper_diag.json.
"""
import argparse
import json
import os
import time

import numpy as np

import e2_common  # noqa: F401  (x64 first)
import jax

from e2_paths import STATES, state_files, state_dir
from e2_wrapper import E2Residual, numerical_setup_for, build_residual, TERM_SETS
from e1_wrapper import Residual
from e1_checks import rel_l2, cellwise


def npf(x):
    return np.asarray(x, dtype=np.float64)


def lim_settings(state, ts):
    if STATES[state]["limiters"] == "none":
        return ["none"]
    return ["on", "off"] if ts in ("C", "E", "A") else ["on"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--grid", type=int, required=True)
    ap.add_argument("--sets", nargs="*", default=list(TERM_SETS))
    ap.add_argument("--scale", type=float, default=1000.0)
    a = ap.parse_args()
    S_, N = a.state, a.grid
    info = STATES[S_]
    fs = state_files(S_, N)
    sd = state_dir(S_, N)
    meta = json.load(open(fs["meta"]))
    case_ws = json.load(open(fs["case"]))
    num = json.load(open(fs["num"]))
    heater = bool(info["heater"])
    t, h = float(meta["t"]), float(meta["h_RK3"])
    rebuild = {}
    if info["source"] in ("archive", "rerun"):
        case_rs = json.load(open(os.path.join(sd, "setup", "case_restart.json")))
        R = E2Residual(case_rs, numerical_setup_for(num, "C", info["limiters"]), heater=heater)
        assert R.t == t and R.dt == h, (R.t, t, R.dt, h)
        u = R.state()
        u_np = npf(u)
        assert np.array_equal(u_np, np.load(fs["u"])), "restored u != state.npy"
    else:  # e1 (T1): rebuild with E1's path (10 RK3 steps); the stepper needs the jxf buffers
        case_rs = case_ws
        R = Residual(case_ws, num)
        u = R.advance(int(info["nsteps"]))
        u_np = npf(u)
        t, h = R.t, R.dt
        u0 = np.load(fs["u"])
        rebuild = {"t": t, "h": h, "t_meta": meta["t"], "h_meta": meta["h_RK3"],
                   "max_abs_vs_state_npy": float(np.max(np.abs(u_np - u0))),
                   "bitwise_vs_state_npy": bool(np.array_equal(u_np, u0))}
        print("== T1 rebuild", json.dumps(rebuild), flush=True)
    S = npf(R.source_array()) if heater else None
    out = {"state": S_, "grid": N, "t": t, "h_RK3": h, "scale": a.scale, "job": os.environ.get("SLURM_JOB_ID"),
           "norm_u": float(np.linalg.norm(u_np)), "rebuild": rebuild, "results": {}}
    for ts in a.sets:
        for lim in lim_settings(S_, ts):
            key = "%s_%s" % (ts, lim)
            e = {}
            h_ts = heater and ts == "C"
            for tag, dt in (("dt_before", h), ("dt_scaled", a.scale * h)):
                Rf = build_residual(case_ws, num, ts, lim, h_ts, t, dt)
                g = npf(jax.jit(Rf.f)(u)) + (S if (heater and ts != "C") else 0.0)
                RE = Residual(case_rs, numerical_setup_for(num, ts, lim, integrator="EULER"))
                RE.set_state_from(R)
                tcv = RE.jxf.time_control_variables
                RE.jxf = RE.jxf._replace(time_control_variables=tcv._replace(physical_timestep_size=dt))
                dt_step = float(RE.jxf.time_control_variables.physical_timestep_size)
                u_new = npf(RE.advance(1))
                d = u_new - u_np
                r = {"dt": dt_step, "rel_l2": rel_l2(d / dt_step, g), "norm_g": float(np.linalg.norm(g)),
                     "norm_dt_g_over_norm_u": float(dt_step * np.linalg.norm(g) / np.linalg.norm(u_np))}
                u_ref = u_np + dt_step * g
                ulp = np.spacing(np.abs(u_ref))
                nu = np.abs(u_new - u_ref) / ulp
                r["ulp_max"] = float(nu.max())
                r["n_cells_gt_1ulp"] = int((nu > 1.0).sum())
                r["n_cells_gt_0ulp"] = int((nu > 0.0).sum())
                r["n_cells"] = int(nu.size)
                r["floor_rms_state_rounding"] = float(np.linalg.norm(np.spacing(np.abs(u_new)) / np.sqrt(12.0))
                                                      / (dt_step * np.linalg.norm(g)))
                r["rel_l2_ref_vs_f"] = rel_l2((u_ref - u_np) / dt_step, g)
                r.update({"cell_" + k: v for k, v in cellwise(d / dt_step, g, 1e-8).items()})
                e[tag] = r
                del Rf, RE, g, u_new, d
            out["results"][key] = e
            print("==", key, json.dumps({k: {kk: e[k][kk] for kk in ("rel_l2", "floor_rms_state_rounding", "ulp_max",
                                                                      "n_cells_gt_1ulp")} for k in e}), flush=True)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(os.path.join(sd, "logs"), exist_ok=True)
    p = os.path.join(sd, "logs", "stepper_diag.json")
    with open(p, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print("== wrote", p, flush=True)


if __name__ == "__main__":
    main()

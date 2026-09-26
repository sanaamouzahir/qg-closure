"""E2 state builder (spec section 3 + 4.1; COORDINATOR_DECISIONS 1-3, 5-7).  GPU job only (imports jax).

    python e2_states.py --state H1 --grid 64        (one state per process; e2_states.slurm loops)

Writes states/<S>_<N>/ (e2_paths.state_files):
  setup/case.json            NON-restart case (IC path) the workers build the Residual from; save_path redirected
                             to states/<S>_<N>/output/jxf (absolute)
  setup/numerical_setup.json lane numerical setup (term set C, lane limiters)
  setup/case_restart.json    the restart case used to restore the archived output (archive / rerun states)
  setup/orig_*               byte copies of the source files
  output/state.npy           conservatives (5,N,N,N) float64 interior
  output/f_C_lane.npy        f on set C with lane limiters (+ heater for H) at (t, h_RK3)
  output/state.json          t, h_RK3 (+ sources), Section-3 quantities, provenance, checks, verified

Sources
  archive (H1,H2,B2) and rerun (B1): the output h5 nearest t_target, restored through JAX-Fluids' own restart path
     (case "restart": {"is_restart": true, "file_path": <h5>}; the case differs from the run's case only in restart
     and general.save_path -- asserted).  The archive is only read.  B1: the rerun root states/B1_<N>/ written by
     the run's own run_pilot.py copy (e2_b1_rerun.slurm).
  e1 (T1): E1's path verbatim: case = make_case_setup(case_hit.json, N, save_path), num =
     make_numerical_setup(num_weno.json, 'C'); R = Residual(case, num); u = R.advance(10); h_RK3 = R.dt.

Checks (verified = true only if every one passes; thresholds are never loosened):
  snapshot / E1-state max|diff|; restored t == h5 time; steps.csv row at t (exact) -> dt_next == dt JAX-Fluids
  computes on restart (rel < 1e-10); formula dt limits reproduce that dt (rel < 1e-10); wrapper-vs-EULER-stepper
  rel-l2 <= 1e-11 for every (term set, limiter) of the plan; E2Residual(heater=False).f == e1_wrapper.Residual.f
  (independent object, L008) bitwise; heater buffer (H): rho/u/v/w slots == 0, S_E == numpy Q(x) from the case
  lambda (L011) to 1e-12, P_discrete == 1.6458342e-2 (rel 1e-7), f_C(heater) - f_C(no heater) == S; every f finite;
  worker path: e2_common.State(...).residual('C') on state.npy reproduces f_C_lane.npy (rel <= 1e-13) -- run after
  the files are written; on failure verified is rewritten to false.
"""
import argparse
import copy
import csv
import gc
import glob
import inspect
import json
import os
import re
import shutil
import sys
import time
import traceback

import numpy as np
import h5py

import e2_common  # noqa: F401  (enables jax_enable_x64 first)
from e2_common import sha256_file, finite, env_info
import jax
import jax.numpy as jnp

from e2_paths import STATES, RUNS, E1_SETUP, E1_CODE, EXPERIMENTS, state_dir, state_files, state_id
from e2_wrapper import E2Residual, numerical_setup_for, build_residual, TERM_SETS
from e1_wrapper import Residual, make_case_setup, make_numerical_setup  # e2_wrapper put E1_CODE on sys.path
from e1_checks import rel_l2, cellwise

assert jax.config.read("jax_enable_x64")

P_EXPECTED = 1.6458342e-2          # decision 1 / Q10 run_meta (P = sum Q dV)
TOL_STEPPER = 1e-11
DT_SCALE = 1000.0            # scaled-dt stepper check (diagnostic; gating only with --accept-scaled-dt)
ACCEPT_SCALED = False        # set by --accept-scaled-dt (supervisor decision), default off
TOL_WORKER = 1e-13
TOL_DT = 1e-10
TOL_HEATER = 1e-12
TOL_P = 1e-7
CASE_STEM = {"Q10": "Q10", "C3": "C3_mu1em6"}
E1_STATE_128 = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "results", "rerun_l40s", "configs", "weno_C_128",
                            "state.npy")


def log(*a):
    print("==", *a, flush=True)


def jdump(obj, p):
    tmp = p + ".tmp"
    with open(tmp, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, p)


def h5_time(p):
    with h5py.File(p, "r") as f:
        return float(f["time"][()])


def read_steps(p):
    with open(p) as fh:
        rd = csv.DictReader(fh)
        rows = []
        for r in rd:
            try:
                rows.append({k: (v if k == "binding_next" else float(v)) for k, v in r.items()})
            except (TypeError, ValueError):
                continue
    return rows


def lim_settings(state, ts):
    if STATES[state]["limiters"] == "none":
        return ["none"]
    return ["on", "off"] if ts in ("C", "E", "A") else ["on"]


def pin_signatures(mm):
    """L012: the material-manager calls we use, pinned at 819edcd."""
    sig = {n: list(inspect.signature(getattr(mm, n)).parameters) for n in
           ("get_thermal_conductivity", "get_speed_of_sound", "get_specific_heat_capacity",
            "get_dynamic_viscosity", "get_temperature")}
    assert sig["get_thermal_conductivity"][:2] == ["temperature", "primitives"], sig
    assert sig["get_speed_of_sound"][0] == "primitives", sig
    assert sig["get_specific_heat_capacity"][:2] == ["temperature", "primitives"], sig
    assert sig["get_dynamic_viscosity"][:2] == ["temperature", "primitives"], sig
    return sig


def quantities(R, case, num, dt_tc):
    """Section-3 quantities from the restored buffers through JAX-Fluids' own material manager."""
    mm, ei = R.mm, R.sm.equation_information
    sig = pin_signatures(mm)
    nhx, nhy, nhz = R.slices
    mf = R.jxf.simulation_buffers.material_fields
    P = mf.primitives[..., nhx, nhy, nhz]
    T = mf.temperature[..., nhx, nhy, nhz] if mf.temperature is not None else mm.get_temperature(P)
    rho, p = P[ei.ids_mass], P[ei.ids_energy]
    vel = [P[i] for i in ei.ids_velocity]
    eos = case["material_properties"]["equation_of_state"]
    gamma, Rg = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    cv = Rg / (gamma - 1.0)
    cp_case = gamma * Rg / (gamma - 1.0)
    kappa = mm.get_thermal_conductivity(T, P)
    c = mm.get_speed_of_sound(P)
    cp_mm = mm.get_specific_heat_capacity(T, P)
    mu = mm.get_dynamic_viscosity(T, P)
    vmag = jnp.sqrt(sum(v**2 for v in vel))
    sum_abs = sum(jnp.abs(v) + c for v in vel)
    dom = case["domain"]
    dxs = [(float(dom[a]["range"][1]) - float(dom[a]["range"][0])) / int(dom[a]["cells"]) for a in "xyz"]
    assert max(dxs) - min(dxs) <= 1e-15 * max(dxs), dxs
    dx = dxs[0]
    q = {"dx": dx, "gamma": gamma, "R": Rg, "c_v": cv, "c_p_case": cp_case,
         "c_p_mm_max_rel_vs_case": float(jnp.max(jnp.abs(cp_mm / cp_case - 1.0))),
         "max_alpha_cv": float(jnp.max(kappa / (rho * cv))),
         "max_alpha_cp": float(jnp.max(kappa / (rho * cp_mm))),
         "max_kappa": float(jnp.max(kappa)),
         "max_vmag_plus_c": float(jnp.max(vmag + c)),
         "max_sum_abs_ui_plus_c": float(jnp.max(sum_abs)),
         "max_nu": float(jnp.max(mu / rho)),
         "max_mach": float(jnp.max(vmag / c)),
         "min_rho": float(jnp.min(rho)), "max_T": float(jnp.max(T)), "min_T": float(jnp.min(T)),
         "min_p": float(jnp.min(p)), "max_c": float(jnp.max(c)),
         "material_manager_signatures": sig}
    q["lambda_diff"] = 12.0 * q["max_alpha_cv"] / dx**2
    q["lambda_ac"] = 3.0 * q["max_vmag_plus_c"] / dx
    q["ratio"] = q["lambda_diff"] / q["lambda_ac"]
    # the dt limits of JAX-Fluids' compute_time_step_size (819edcd time_step_size.py) with the lane's C numerics
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    ap = num["active_physics"]
    EPS = float(np.finfo(np.float64).eps)                  # precision.get_eps() in double (819edcd)
    lim = {"acoustic": CFL * dx / (q["max_sum_abs_ui_plus_c"] + EPS)}
    if ap["is_viscous_flux"]:
        lim["viscous"] = CFL * (3.0 / 14.0) * dx**2 / (q["max_nu"] + EPS)
    if ap["is_heat_flux"]:
        lim["heat_cp"] = CFL * 0.1 * dx**2 / (q["max_alpha_cp"] + EPS)
    q["dt_limits"] = lim
    q["binding_limit"] = min(lim, key=lim.get)
    q["dt_min_limit"] = lim[q["binding_limit"]]
    q["dt_min_limit_rel_vs_time_control"] = abs(q["dt_min_limit"] / dt_tc - 1.0)
    return q


def heater_checks(R, case, t):
    """Heater forcing buffer vs numpy Q(x) evaluated from the case-file lambda (L011)."""
    S = np.asarray(R.source_array(), dtype=np.float64)
    N = int(case["domain"]["x"]["cells"])
    dx = 1.0 / N * (float(case["domain"]["x"]["range"][1]) - float(case["domain"]["x"]["range"][0]))
    cf = case["forcings"]["custom_forcing"]
    lam = eval(cf["p"], {"jnp": np, "np": np})          # the case's own lambda string, numpy for jnp
    xc = [np.asarray(a, dtype=np.float64).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
    X, Y, Z = np.meshgrid(*xc, indexing="ij")
    Q = np.asarray(lam(X, Y, Z, t), dtype=np.float64) * np.ones_like(X)
    S_step = np.asarray(R.sm.forcings_computer.compute_custom_forcing(
        R.jxf.simulation_buffers.material_fields.primitives, t), dtype=np.float64)
    h = {"shape": list(S.shape), "source_lambda": cf["p"],
         "slot_values_case": {k: cf[k] for k in ("rho", "u", "v", "w")},
         "max_abs_rho_u_v_w_slots": float(np.max(np.abs(S[:4]))),
         "S_E_max": float(S[4].max()), "S_E_min": float(S[4].min()),
         "S_E_vs_numpy_Q_max_abs": float(np.max(np.abs(S[4] - Q))),
         "S_E_vs_numpy_Q_max_abs_over_max": float(np.max(np.abs(S[4] - Q)) / np.max(np.abs(Q))),
         "P_discrete": float(S[4].sum() * dx**3), "P_numpy": float(Q.sum() * dx**3),
         "P_expected": P_EXPECTED,
         "buffer_vs_compute_custom_forcing_at_t_max_abs": float(np.max(np.abs(S - S_step))),
         "time_argument": t}
    h["P_rel_vs_expected"] = abs(h["P_discrete"] / P_EXPECTED - 1.0)
    h["pass"] = bool(S.shape[0] == 5 and h["max_abs_rho_u_v_w_slots"] == 0.0
                     and h["S_E_vs_numpy_Q_max_abs"] <= TOL_HEATER and h["P_rel_vs_expected"] < TOL_P
                     and h["buffer_vs_compute_custom_forcing_at_t_max_abs"] <= TOL_HEATER)
    return h, S


def jf(R):
    return jax.jit(R.f)


def npf(x):
    return np.asarray(x, dtype=np.float64)


# ---------------------------------------------------------------------------------------------------------
def source_archive(state, N, sd):
    """Resolve the run folder, case/num files and the h5 of the output nearest t_target."""
    info = STATES[state]
    lane = info["lane"]
    if info["source"] == "archive":
        run = RUNS[(lane, N)]
    else:  # rerun (B1): the rerun root written by the copied run_pilot.py
        run = sd
    case_file = os.path.join(run, "setup", "case_%s_%d.json" % (CASE_STEM[lane], N))
    num_file = os.path.join(run, "setup", "numerical_setup.json")
    if info["source"] == "rerun":
        # the E2 layout also writes numerical_setup.json into this setup/ folder; the rerun's own copy is
        # preserved as orig_numerical_setup.json before that happens (see write_setup)
        o = os.path.join(sd, "setup", "orig_numerical_setup.json")
        if os.path.exists(o):
            num_file = o
    h5s = []
    for d in sorted(glob.glob(os.path.join(run, "output", "*", "domain"))):
        for f in glob.glob(os.path.join(d, "data_*.h5")):
            h5s.append((h5_time(f), f))
    assert h5s, "no h5 under %s/output/*/domain" % run
    tt = info["t_target"]
    best = min(abs(t - tt) for t, _ in h5s)
    cand = [(t, f) for t, f in h5s if abs(t - tt) == best]
    assert len({t for t, _ in cand}) == 1, cand
    t_h5, h5 = cand[0]
    return {"run": run, "case_file": case_file, "num_file": num_file, "h5": os.path.abspath(h5), "t_h5": t_h5,
            "n_h5": len(h5s), "h5_candidates_at_t": [f for _, f in cand], "t_target": tt,
            "steps_csv": os.path.join(run, "tables", "steps.csv"),
            "snapshot": os.path.join(run, "snapshots", "cons_t%.6f.npy" % t_h5)}


def write_setup(sd, files):
    """Byte copies of the source files into setup/orig_*."""
    os.makedirs(os.path.join(sd, "setup"), exist_ok=True)
    out = {}
    for tag, p in files.items():
        dst = os.path.join(sd, "setup", "orig_" + tag)
        if os.path.abspath(p) != os.path.abspath(dst):
            if os.path.exists(dst):
                assert sha256_file(dst) == sha256_file(p), ("orig copy differs", dst, p)
            else:
                shutil.copyfile(p, dst)
        out[tag] = {"source": os.path.abspath(p), "copy": dst, "sha256": sha256_file(dst)}
    return out


def build(state, N):
    info = STATES[state]
    sd = state_dir(state, N)
    fs = state_files(state, N)
    for s_ in ("setup", "output", "tables", "logs"):
        os.makedirs(os.path.join(sd, s_), exist_ok=True)
    save_path = os.path.join(sd, "output", "jxf")
    heater = bool(info["heater"])
    meta = {"state": state, "grid": N, "state_id": state_id(state, N), "verified": False,
            "lane": info["lane"], "source_kind": info["source"], "lane_limiters": info["limiters"],
            "heater": heater, "job": os.environ.get("SLURM_JOB_ID"), "env": env_info(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}, "failures": []}
    C = meta["checks"]

    def fail(name, detail):
        meta["failures"].append({"check": name, "detail": detail})
        log("CHECK FAIL", name, json.dumps(detail, default=str)[:600])

    # ---------------------------------------------------------------- setups + restored state
    if info["source"] in ("archive", "rerun"):
        src = source_archive(state, N, sd)
        case_run = json.load(open(src["case_file"]))
        lane_num = json.load(open(src["num_file"]))
        assert numerical_setup_for(lane_num, "C", info["limiters"]) == lane_num, "run num is not set C / lane lim"
        meta["setup_copies"] = write_setup(sd, {"case_%s_%d.json" % (CASE_STEM[info["lane"]], N): src["case_file"],
                                                "numerical_setup.json": src["num_file"]})
        case_ws = copy.deepcopy(case_run)
        case_ws["general"]["save_path"] = save_path
        case_rs = copy.deepcopy(case_ws)
        case_rs["restart"] = {"is_restart": True, "file_path": src["h5"]}
        dk = sorted(k for k in set(case_rs) | set(case_run) if case_rs.get(k) != case_run.get(k))
        dg = sorted(k for k in set(case_rs["general"]) | set(case_run["general"])
                    if case_rs["general"].get(k) != case_run["general"].get(k))
        assert set(dk) <= {"restart", "general"} and dg == ["save_path"], (dk, dg)
        meta["case_restart_diff_vs_run_case"] = {"top_keys": dk, "general_keys": dg}
        jdump(case_ws, fs["case"])
        jdump(case_rs, os.path.join(sd, "setup", "case_restart.json"))
        if os.path.abspath(src["num_file"]) != os.path.abspath(fs["num"]):
            shutil.copyfile(src["num_file"], fs["num"])          # byte copy: the lane num IS set C, lane limiters
        num = lane_num
        meta["source"] = {"run": src["run"], "h5": src["h5"], "h5_sha256": sha256_file(src["h5"]),
                          "t_h5": src["t_h5"], "t_target": src["t_target"], "n_h5_in_run": src["n_h5"],
                          "case_file": src["case_file"], "num_file": src["num_file"],
                          "steps_csv": src["steps_csv"], "snapshot": src["snapshot"]}
        t0 = time.perf_counter()
        R = E2Residual(case_rs, numerical_setup_for(num, "C", info["limiters"]), heater=heater)
        meta["restore_s"] = time.perf_counter() - t0
        t, dt_tc = R.t, R.dt
        u = R.state()
        C["t_restored_equals_h5"] = {"t_restored": t, "t_h5": src["t_h5"], "equal": t == src["t_h5"]}
        if t != src["t_h5"]:
            fail("t_restored_equals_h5", C["t_restored_equals_h5"])
        # restored primitives vs the h5 primitives (bitwise expected, Q10 seam checks)
        with h5py.File(src["h5"], "r") as f:
            rho_h5 = f["primitives/density"][()].T
            vel_h5 = f["primitives/velocity"][()].T
            p_h5 = f["primitives/pressure"][()].T
        prim_h5 = np.stack([rho_h5, vel_h5[0], vel_h5[1], vel_h5[2], p_h5], axis=0)
        nhx, nhy, nhz = R.slices
        prim_rs = npf(R.jxf.simulation_buffers.material_fields.primitives[..., nhx, nhy, nhz])
        C["restored_prim_vs_h5"] = {"max_abs": float(np.max(np.abs(prim_rs - prim_h5))),
                                    "bitwise": bool(np.array_equal(prim_rs, prim_h5))}
        if not C["restored_prim_vs_h5"]["bitwise"]:
            fail("restored_prim_vs_h5", C["restored_prim_vs_h5"])
        # snapshot compare
        if os.path.exists(src["snapshot"]):
            snap = np.load(src["snapshot"])
            d = float(np.max(np.abs(npf(u) - snap)))
            C["snapshot_diff"] = {"snapshot": src["snapshot"], "max_abs": d,
                                  "max_abs_over_max": d / float(np.max(np.abs(snap))),
                                  "bitwise": bool(np.array_equal(npf(u), snap))}
        else:
            C["snapshot_diff"] = {"snapshot": src["snapshot"], "status": "missing"}
            fail("snapshot_diff", C["snapshot_diff"])
        # h_RK3 from the run's steps.csv (dt_next of the row at the output time)
        rows = read_steps(src["steps_csv"])
        hit = [r for r in rows if r["t"] == src["t_h5"]]
        hs = {"steps_csv": src["steps_csv"], "n_rows": len(rows), "n_rows_at_t": len(hit),
              "dt_time_control_on_restart": dt_tc}
        if len(hit) == 1:
            r = hit[0]
            hs.update(step=int(r["step"]), dt_used=r["dt_used"], dt_next=r["dt_next"],
                      binding_next_csv=r["binding_next"], max_alpha_cv_csv=r["max_alpha_cv"],
                      max_sum_uc_csv=r["max_sum_uc"], max_T_csv=r["max_T"], min_rho_csv=r["min_rho"])
            hs["rel_diff_dt_next_vs_restart"] = abs(r["dt_next"] / dt_tc - 1.0)
            h_rk3 = r["dt_next"]
            if not hs["rel_diff_dt_next_vs_restart"] < TOL_DT:
                fail("h_RK3_dt_next_vs_restart", hs)
        else:
            h_rk3 = dt_tc
            fail("h_RK3_steps_row", hs)
        meta["h_RK3_sources"] = hs
        R.set_point(t, h_rk3)
    else:  # e1 (T1)
        base_case = json.load(open(os.path.join(E1_SETUP, "case_hit.json")))
        base_num = json.load(open(os.path.join(E1_SETUP, "num_weno.json")))
        meta["setup_copies"] = write_setup(sd, {"case_hit.json": os.path.join(E1_SETUP, "case_hit.json"),
                                                "num_weno.json": os.path.join(E1_SETUP, "num_weno.json")})
        case_ws = make_case_setup(base_case, N, save_path)
        num = make_numerical_setup(base_num, "C")
        assert num["precision"]["is_double_precision_compute"] is True
        jdump(case_ws, fs["case"])
        jdump(num, fs["num"])
        case_rs = case_ws
        nsteps = int(info["nsteps"])
        t0 = time.perf_counter()
        Rt = Residual(case_ws, num)                              # E1 run_E1.py (b): verbatim
        u = Rt.advance(nsteps)
        meta["build_advance_s"] = time.perf_counter() - t0
        t, h_rk3 = Rt.t, Rt.dt
        # dt of step 10: an independent instance advanced 9 steps; its 10th step must reproduce u bitwise
        R9 = Residual(case_ws, num)
        R9.advance(nsteps - 1)
        dt_step10, t9 = R9.dt, R9.t
        u9 = R9.advance(1)
        # informational (not a spec check, not gating): first run (job 23954146) showed two instances of the same
        # 10-step build differ at round-off (max|diff| 1.6e-14 at 64^3), so bitwise equality is not required here;
        # the state is R's (E1's path verbatim), dt_step10 is from the second instance.
        C["T1_advance_9_plus_1_vs_10"] = {"bitwise": bool(np.array_equal(npf(u9), npf(u))),
                                          "max_abs": float(np.max(np.abs(npf(u9) - npf(u)))),
                                          "max_abs_over_max": float(np.max(np.abs(npf(u9) - npf(u)))
                                                                    / np.max(np.abs(npf(u)))),
                                          "gating": False}
        del R9, u9
        meta["h_RK3_sources"] = {"h_RK3": "R.dt after step %d (dt JAX-Fluids computes for step %d)" % (nsteps, nsteps + 1),
                                 "dt_next": h_rk3, "dt_used_step10": dt_step10, "t_after_step9": t9,
                                 "t_after_step10": t, "t_minus_t9": t - t9}
        meta["source"] = {"e1_setup": E1_SETUP, "path": "e1_wrapper.make_case_setup + make_numerical_setup(num_weno,'C')"
                          " + Residual(case,num).advance(10) (run_E1.py (a),(b))", "nsteps": nsteps}
        if N == 128 and os.path.exists(E1_STATE_128):
            e1u = np.load(E1_STATE_128)
            d = float(np.max(np.abs(npf(u) - e1u)))
            C["E1_state_diff"] = {"e1_state": E1_STATE_128, "max_abs": d, "bitwise": bool(np.array_equal(npf(u), e1u)),
                                  "max_abs_over_max": d / float(np.max(np.abs(e1u)))}
        # lane-C residual for f_ref: E2Residual on the same case, u overridden (workers do the same)
        R = E2Residual(case_ws, num, heater=False)
        R.set_state_from(Rt)
        R.set_point(t, h_rk3)
        dt_tc = h_rk3
        del Rt
    u = jnp.asarray(u)
    assert u.dtype == jnp.float64 and u.shape == (5, N, N, N), (u.dtype, u.shape)
    meta["t"], meta["h_RK3"] = float(t), float(h_rk3)
    log("%s_%d t=%.10g h_RK3=%.10e dt_tc=%.10e" % (state, N, t, h_rk3, dt_tc))

    # ---------------------------------------------------------------- quantities
    q = quantities(R, case_rs, num, dt_tc)
    meta["quantities"] = q
    C["dt_limits_reproduce_time_control"] = {"binding": q["binding_limit"], "dt_min_limit": q["dt_min_limit"],
                                             "dt_time_control": dt_tc, "rel": q["dt_min_limit_rel_vs_time_control"]}
    if not q["dt_min_limit_rel_vs_time_control"] < TOL_DT:
        fail("dt_limits_reproduce_time_control", C["dt_limits_reproduce_time_control"])
    hs = meta["h_RK3_sources"]
    if "max_alpha_cv_csv" in hs:     # independent reduction of the run's own recorder (L003/L008)
        C["quantities_vs_steps_csv"] = {
            "max_alpha_cv_rel": abs(q["max_alpha_cv"] / hs["max_alpha_cv_csv"] - 1.0),
            "max_sum_abs_ui_plus_c_rel": abs(q["max_sum_abs_ui_plus_c"] / hs["max_sum_uc_csv"] - 1.0),
            "max_T_rel": abs(q["max_T"] / hs["max_T_csv"] - 1.0),
            "min_rho_rel": abs(q["min_rho"] / hs["min_rho_csv"] - 1.0),
            "binding_csv": hs["binding_next_csv"], "binding_here": q["binding_limit"]}
    log("quantities", json.dumps({k: v for k, v in q.items() if k != "material_manager_signatures"}))

    # ---------------------------------------------------------------- f_ref (set C, lane limiters, lane heater)
    fC = jf(R)(u)
    fC_np = npf(fC)
    C["f_C_finite"] = finite(fC_np)
    if not C["f_C_finite"]:
        fail("f_C_finite", {})
    S = None
    if heater:
        hc, S = heater_checks(R, case_rs, t)
        meta["heater_info"] = hc
        C["heater"] = hc
        if not hc["pass"]:
            fail("heater", hc)

    # ---------------------------------------------------------------- E2Residual(heater=False) vs e1 Residual (L008)
    R0 = E2Residual(case_rs, numerical_setup_for(num, "C", info["limiters"]), heater=False)
    R0.set_point(t, h_rk3)
    R1 = Residual(case_rs, numerical_setup_for(num, "C", info["limiters"]))
    R1.t, R1.dt = float(t), float(h_rk3)
    f0, f1 = npf(jf(R0)(u)), npf(jf(R1)(u))
    C["E2_noheater_vs_E1_f"] = {"bitwise": bool(np.array_equal(f0, f1)), "max_abs": float(np.max(np.abs(f0 - f1))),
                                "rel_l2": rel_l2(f0, f1), "finite": finite(f0) and finite(f1)}
    if not (C["E2_noheater_vs_E1_f"]["bitwise"] and C["E2_noheater_vs_E1_f"]["finite"]):
        fail("E2_noheater_vs_E1_f", C["E2_noheater_vs_E1_f"])
    if heater:
        C["f_heater_minus_f_noheater_vs_S"] = {"max_abs": float(np.max(np.abs((fC_np - f0) - S))),
                                               "rel_l2": rel_l2(fC_np - f0, S)}
        if not C["f_heater_minus_f_noheater_vs_S"]["rel_l2"] <= TOL_HEATER:
            fail("f_heater_minus_f_noheater_vs_S", C["f_heater_minus_f_noheater_vs_S"])
    else:
        C["f_C_equals_noheater_f"] = {"bitwise": bool(np.array_equal(fC_np, f0))}
        if not C["f_C_equals_noheater_f"]["bitwise"]:
            fail("f_C_equals_noheater_f", C["f_C_equals_noheater_f"])
    del R0, R1, f0, f1
    gc.collect()

    # ---------------------------------------------------------------- wrapper vs EULER stepper (spec 4.1)
    u_np = npf(u)
    st = {}
    for ts in TERM_SETS:
        for lim in lim_settings(state, ts):
            key = "%s_%s" % (ts, lim)
            try:
                h_ts = heater and ts == "C"
                Rf = build_residual(case_ws, num, ts, lim, h_ts, t, h_rk3)       # the worker construction
                fs_ = npf(jf(Rf)(u))
                RE = Residual(case_rs, numerical_setup_for(num, ts, lim, integrator="EULER"))
                RE.set_state_from(R)
                dt_before = float(RE.jxf.time_control_variables.physical_timestep_size)
                u_new = npf(RE.advance(1))
                diff = u_new - u_np
                g = fs_ + (S if (heater and ts != "C") else 0.0)
                gv = g.ravel()
                dt_fit = float(diff.ravel() @ gv / (gv @ gv))
                e = {"dt_before": dt_before, "dt_before_eq_h_RK3": dt_before == h_rk3, "dt_fit": dt_fit,
                     "dt_after_step": RE.dt, "stepper_adds_heater": bool(heater),
                     "f_includes_heater": h_ts, "S_added_to_f": bool(heater and ts != "C"),
                     "rel_l2_dt_before": rel_l2(diff / dt_before, g), "rel_l2_dt_fit": rel_l2(diff / dt_fit, g),
                     "f_finite": finite(fs_), "u_new_finite": finite(u_new), "norm_f": float(np.linalg.norm(fs_)),
                     "positivity_parsed": {k: str(v) for k, v in
                                           Rf.im.numerical_setup.conservatives.positivity._asdict().items()},
                     "active_physics_parsed": {k: bool(v) for k, v in
                                               Rf.im.numerical_setup.active_physics._asdict().items()}}
                e.update({"cell_" + k: v for k, v in cellwise(diff / dt_before, g, 1e-8).items()})
                e["pass"] = bool(e["rel_l2_dt_before"] <= TOL_STEPPER and e["f_finite"] and e["u_new_finite"])
                # sensitivity limit of the check: the stepper's state is rounded to ulp(u); relative to dt*||g|| this
                # alone produces floor_rms (rms of a uniform +-0.5 ulp error); and cellwise distance of u_new from
                # fl(u + dt_before*g) in ulp(u) of the field maximum (diag job 23960119, H1_128)
                e["floor_rms_state_rounding"] = float(np.linalg.norm(np.spacing(np.abs(u_new)) / np.sqrt(12.0))
                                                      / (dt_before * np.linalg.norm(g)))
                u_ref = u_np + dt_before * g
                fmax = np.max(np.abs(u_np), axis=(1, 2, 3), keepdims=True)
                e["max_abs_u_new_minus_fl_u_plus_dt_g_over_ulp_fieldmax"] = float(
                    np.max(np.abs(u_new - u_ref) / np.spacing(fmax)))
                if not e["pass"] and e["f_finite"] and e["u_new_finite"]:
                    # the same check with the stepper dt (tcv.physical_timestep_size, the only dt the EULER step
                    # uses) and f's dt argument both = DT_SCALE * dt_before: rounding floor / DT_SCALE
                    dts = DT_SCALE * dt_before
                    Rf2 = build_residual(case_ws, num, ts, lim, h_ts, t, dts)
                    g2 = npf(jf(Rf2)(u)) + (S if (heater and ts != "C") else 0.0)
                    RE2 = Residual(case_rs, numerical_setup_for(num, ts, lim, integrator="EULER"))
                    RE2.set_state_from(R)
                    tcv = RE2.jxf.time_control_variables
                    RE2.jxf = RE2.jxf._replace(time_control_variables=tcv._replace(physical_timestep_size=dts))
                    un2 = npf(RE2.advance(1))
                    sc = {"dt_scale": DT_SCALE, "dt": dts, "rel_l2": rel_l2((un2 - u_np) / dts, g2),
                          "floor_rms_state_rounding": float(np.linalg.norm(np.spacing(np.abs(un2)) / np.sqrt(12.0))
                                                            / (dts * np.linalg.norm(g2))),
                          "finite": finite(g2) and finite(un2)}
                    sc["pass"] = bool(sc["rel_l2"] <= TOL_STEPPER and sc["finite"])
                    e["scaled_dt_check"] = sc
                    e["would_pass_with_scaled_dt"] = sc["pass"]
                    if ACCEPT_SCALED and sc["pass"]:
                        e["pass"] = True
                        e["pass_basis"] = "scaled dt x%g (--accept-scaled-dt)" % DT_SCALE
                    del Rf2, RE2, g2, un2
                if e["pass"] and "pass_basis" not in e:
                    e["pass_basis"] = "dt_before"
                if ts == "C" and lim == info["limiters"]:
                    e["f_vs_f_ref_rel_l2"] = rel_l2(fs_, fC_np)
                    e["f_vs_f_ref_bitwise"] = bool(np.array_equal(fs_, fC_np))
                del Rf, RE, fs_, u_new, diff, g
            except Exception as ex:  # noqa: BLE001
                e = {"status": "error", "error": "%s: %s" % (type(ex).__name__, ex),
                     "traceback": traceback.format_exc()[-2000:], "pass": False}
            st[key] = e
            log("stepper", key, "rel(dt_before)=%s rel(dt_fit)=%s pass=%s"
                % (e.get("rel_l2_dt_before"), e.get("rel_l2_dt_fit"), e["pass"]))
            if not e["pass"]:
                fail("stepper_" + key, {k: v for k, v in e.items() if k != "traceback"})
            gc.collect()
    C["wrapper_vs_euler_stepper"] = st
    meta["stepper_check_policy"] = {"threshold": TOL_STEPPER, "accept_scaled_dt": ACCEPT_SCALED, "dt_scale": DT_SCALE}
    other = [f for f in meta["failures"] if not f["check"].startswith("stepper_")]
    meta["verified_if_scaled_dt_accepted"] = bool(not other and all(
        v.get("pass") or v.get("would_pass_with_scaled_dt") for v in st.values()))

    # ---------------------------------------------------------------- write files
    np.save(fs["u"], u_np)
    np.save(fs["f_ref"], fC_np)
    meta["u_sha256"] = sha256_file(fs["u"])
    meta["f_ref_sha256"] = sha256_file(fs["f_ref"])
    meta["case_sha256"] = sha256_file(fs["case"])
    meta["num_sha256"] = sha256_file(fs["num"])
    meta["limiters"] = "none (lane setting)" if info["limiters"] == "none" else "on (lane: NASA flux + interpolation)"
    meta["verified"] = len(meta["failures"]) == 0
    meta["verified_note"] = ("provisional until the worker-path check below; rewritten false on its failure"
                             if meta["verified"] else "failed checks listed in failures")
    jdump(meta, fs["meta"])
    del R
    gc.collect()

    # ---------------------------------------------------------------- worker path (e2_common.State)
    if meta["verified"]:
        try:
            S_ = e2_common.State(state, N)
            Rw = S_.residual("C")
            fw = jf(Rw)(S_.u)
            rel = S_.check_f_ref(Rw, fw)
            C["worker_path_f_ref"] = {"rel_l2": rel, "bitwise": bool(np.array_equal(npf(fw), fC_np)),
                                      "t": Rw.t, "dt": Rw.dt, "heater": Rw.heater, "finite": finite(fw)}
            if not (rel <= TOL_WORKER and C["worker_path_f_ref"]["finite"]):
                fail("worker_path_f_ref", C["worker_path_f_ref"])
        except Exception as ex:  # noqa: BLE001
            C["worker_path_f_ref"] = {"status": "error", "error": "%s: %s" % (type(ex).__name__, ex),
                                      "traceback": traceback.format_exc()[-2000:]}
            fail("worker_path_f_ref", C["worker_path_f_ref"]["error"])
    else:
        # State() refuses an unverified state; the same construction by hand, recorded (not gating)
        try:
            cw, nw = json.load(open(fs["case"])), json.load(open(fs["num"]))
            uw = jnp.asarray(np.load(fs["u"]))
            Rw = build_residual(cw, nw, "C", info["limiters"], heater, meta["t"], meta["h_RK3"])
            fw = npf(jf(Rw)(uw))
            C["worker_path_f_ref"] = {"status": "manual (state not verified; e2_common.State not usable)",
                                      "rel_l2": rel_l2(fw, np.load(fs["f_ref"])),
                                      "bitwise": bool(np.array_equal(fw, np.load(fs["f_ref"]))), "finite": finite(fw)}
        except Exception as ex:  # noqa: BLE001
            C["worker_path_f_ref"] = {"status": "manual error", "error": "%s: %s" % (type(ex).__name__, ex)}
    log("worker path", json.dumps(C["worker_path_f_ref"], default=str)[:400])
    meta["verified"] = len(meta["failures"]) == 0
    meta["verified_note"] = "all checks passed" if meta["verified"] else "failed checks listed in failures"
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    jdump(meta, fs["meta"])
    log("%s_%d verified=%s failures=%d" % (state, N, meta["verified"], len(meta["failures"])))
    return meta["verified"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, choices=sorted(STATES))
    ap.add_argument("--grid", type=int, required=True, choices=(64, 128))
    ap.add_argument("--accept-scaled-dt", action="store_true",
                    help="a stepper check failing at dt_before passes if the x1000 dt check passes (supervisor only)")
    a = ap.parse_args()
    global ACCEPT_SCALED
    ACCEPT_SCALED = bool(a.accept_scaled_dt)
    log("device", jax.devices(), "x64", jax.config.read("jax_enable_x64"))
    ok = build(a.state, a.grid)
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()

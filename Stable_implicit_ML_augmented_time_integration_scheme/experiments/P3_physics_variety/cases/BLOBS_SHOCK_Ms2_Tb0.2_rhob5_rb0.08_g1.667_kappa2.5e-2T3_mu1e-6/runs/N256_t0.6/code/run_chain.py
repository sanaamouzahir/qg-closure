"""P3: production run of ONE try with RESTART CHAINING (GPU), for runs longer than one 6 h slot (BLOBc_k1 256^3).
    python run_chain.py --N 256 --wall-budget-s 19800

Pattern copied (not re-invented) from P2 blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N128_t1.1/code/
run_pilot.py (lane Q10_128, validated: restart test 23706208 32/32, 128^3 chain 23706575/6/7, seam bitwise), merged
with the P3 run_pilot.py (case-agnostic via p3_cases, first dt vs the numpy-IC formula, hardened L018 guard):
 * SEGMENTS.  One call = one segment.  State: <run>/setup/chain_state.json (Q10 layout) + a compact status file
   <run>/tables/chain_status.json (P3 coordinator order).  Segment 1 starts from the IC; segment k > 1 restarts with
   JAX-Fluids' own restart path from the LAST h5 written (largest stored time over all segment folders):
   case "restart": {"is_restart": true, "file_path": ...}; 819edcd from_restart_file reads the primitives and the h5
   "time"; simulation_step restarts at 0 -> global step = offset + local step.  The restart case dict differs from
   the run's case JSON ONLY in "restart" (asserted; written to setup/seg<k>_case.json).
 * Stop guard (wall budget, or --stop-after-steps for the 32^3 restart test) in before_step_start: the segment stops
   BEFORE integrating a step, so every h5 on disk is complete.  Each link of an afterany chain therefore decides from
   on-disk state alone: aborted -> exit 3; complete + post done -> exit 0; complete, post pending -> post; else
   continue from the last h5.  A killed job (no graceful stop) is marked and the next link continues.
 * Seam checks (k > 1): restarted primitives == restart h5 (bitwise), T vs h5, restored t == h5 t == stitched seam
   row t, E_total(restart) == seam row E_total, dt(restart) vs seam row dt_next, first continuation dt_used, the
   forced output of the new segment == the restart h5 (bitwise).  P3 cases have no source: the energy check is
   conservation |E(t) - E(0)|/E(0), < 1e-10 at global step 20 (abort otherwise; Q10 used the source budget here).
 * steps.csv / wall_steps.csv STITCHED from tables/steps_seg<k>.csv, each cut at the next restart time.
 * Post-steps (all segment h5 -> conservative .npy, de-duplicated by time; t_f; timing.json) once t_end is reached.
 * --mem-report: record jax device memory_stats() (peak_bytes_in_use) at the end of the segment (256^3 pre-flight).
 steps.csv columns = P3 run_pilot columns + E_total (diagnostics.py reads the named columns only).
"""
import argparse, copy, glob, hashlib, json, os, re, socket, sys, time
import numpy as np
import h5py
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jaxfluids import InputManager, InitializationManager, SimulationManager
from jaxfluids.callbacks.base_callback import Callback

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)
EXPERIMENTS = HERE
while os.path.basename(EXPERIMENTS) != "experiments":
    if os.path.dirname(EXPERIMENTS) == EXPERIMENTS:
        raise RuntimeError(f"no 'experiments' folder above {HERE}")
    EXPERIMENTS = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code"))   # read-only
from e1_wrapper import Residual, make_numerical_setup   # noqa: E402
sys.path.insert(0, HERE)
from kappa_law import parse_kappa, kappa_of   # noqa: E402
import p3_cases   # noqa: E402

TOL_E_STEP20 = 1e-10
COLS = ("step", "t", "dt_used", "dt_next", "n_interp_lim", "n_flux_lim", "min_rho_stages",
        "min_p_stages", "max_T", "min_rho", "max_alpha_cv", "max_alpha_cp", "max_sum_uc", "max_nu",
        "dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp", "dtlim_heat_cv", "binding_next", "E_total")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class StopSegment(Exception):
    pass


class ConservationFail(Exception):
    pass


def fmt(r):
    return r if isinstance(r, str) else ("%d" % r if isinstance(r, (int, np.integer)) else "%.17g" % r)


class StepRecorder(Callback):
    def __init__(self, reduce_fn, consts, csv_path, wall_budget_s, stop_after_steps, step_offset, t_start, every=200):
        self.rows, self.every, self.t_wall0, self.t_prev = [], every, None, t_start
        self.reduce_fn, self.c = reduce_fn, consts
        self.wall_budget_s, self.stop_after_steps, self.offset = wall_budget_s, stop_after_steps, step_offset
        self.on_first = None
        self.fh = open(csv_path, "w")
        self.fh.write(",".join(COLS) + "\n")
        self.fh.flush()

    def before_step_start(self, jxf_buffers, callback_dict, **kw):
        n_local = len(self.rows)
        el = time.time() - self.t_wall0
        if self.stop_after_steps is not None and n_local >= self.stop_after_steps:
            raise StopSegment(f"step limit {self.stop_after_steps} reached (global step {self.offset + n_local})")
        if el > self.wall_budget_s:
            raise StopSegment(f"wall budget {self.wall_budget_s}s reached at global step {self.offset + n_local}, "
                              f"t={self.t_prev!r}")
        return jxf_buffers, callback_dict

    def after_step_end(self, jxf_buffers, callback_dict, **kw):
        tcv = jxf_buffers.time_control_variables
        step = self.offset + int(tcv.simulation_step)
        t, dtn = float(tcv.physical_simulation_time), float(tcv.physical_timestep_size)
        ni = nf = 0
        mrs, mps = np.inf, np.inf
        for s in jxf_buffers.step_information.positivity:
            pc = s.positivity_counter
            ni += 0 if pc.interpolation_limiter is None else int(pc.interpolation_limiter)
            nf += 0 if pc.flux_limiter is None else int(pc.flux_limiter)
            mrs, mps = min(mrs, float(s.min_density)), min(mps, float(s.min_pressure))
        mf = jxf_buffers.simulation_buffers.material_fields
        red = [float(x) for x in self.reduce_fn(mf.primitives, mf.temperature)]
        maxT, minrho, a_cv, a_cp, suc, nu, etot = red
        c = self.c
        lim = {"acoustic": c["CFL"] * c["dx"] / suc,
               "viscous": c["CFL"] * (3.0 / 14.0) * c["dx"]**2 / nu,
               "heat_cp": c["CFL"] * 0.1 * c["dx"]**2 / a_cp}
        lim_cv = c["CFL"] * 0.1 * c["dx"]**2 / a_cv
        binding = min(lim, key=lim.get)
        row = (step, t, t - self.t_prev, dtn, ni, nf, mrs, mps, maxT, minrho, a_cv, a_cp, suc, nu,
               lim["acoustic"], lim["viscous"], lim["heat_cp"], lim_cv, binding, etot)
        self.t_prev = t
        self.rows.append(row)
        if len(self.rows) == 1 and self.on_first is not None:
            self.on_first()
        self.fh.write(",".join(fmt(r) for r in row) + "\n")
        self.fh.flush()                                   # every row on disk: a killed job leaves a complete log
        # L018 guard, HARDENED (P2 lane K0 / Q10_128 form): dt > 0, finite t, finite reductions
        if not (np.isfinite(dtn) and dtn > 0.0 and np.isfinite(t) and all(np.isfinite(x) for x in red)):
            raise FloatingPointError(f"non-finite/non-positive dt or non-finite fields at step {step}: t={t} "
                                     f"dt_next={dtn} red={red}")
        eres = (etot - c["E0"]) / abs(c["E0"])
        if step == 20 and abs(eres) >= TOL_E_STEP20:
            raise ConservationFail(f"energy conservation at step 20: |E-E0|/E0 = {abs(eres):.3e} >= {TOL_E_STEP20:g}")
        el = time.time() - self.t_wall0
        if step % self.every == 0 or step in (1, 2, 20) or len(self.rows) <= 2:
            print(f"== P3 step {step} t={t:.6f} dt_used={row[2]:.6e} dt_next={dtn:.6e} bind={binding} maxT={maxT:.4g} "
                  f"minrho={minrho:.4g} max_alpha_cv={a_cv:.4g} lim(i,f)=({ni},{nf}) E_rel={eres:.3e} wall={el:.1f}s",
                  flush=True)
        return jxf_buffers, callback_dict


def parse_wall(log_path):
    walls, step = {}, None
    for line in open(log_path, errors="replace"):
        m = re.search(r"CURRENT STEP\s+=\s+(\d+)", line)
        if m:
            step = int(m.group(1)); continue
        m = re.search(r"WALL CLOCK TIMESTEP\s+=\s+([-+0-9.eE]+)", line)
        if m and step is not None:
            walls[step] = float(m.group(1)); step = None
    return walls


def read_h5_prim(path):
    with h5py.File(path, "r") as f:
        rho = f["primitives/density"][()].T
        vel = f["primitives/velocity"][()].T
        p = f["primitives/pressure"][()].T
        t = float(f["time"][()])
    return t, np.stack([rho, vel[0], vel[1], vel[2], p], axis=0)


def h5_time(path):
    with h5py.File(path, "r") as f:
        return float(f["time"][()])


def read_steps(path):
    out = []
    with open(path) as fh:
        hdr = fh.readline().strip().split(",")
        assert tuple(hdr) == COLS, (path, hdr)
        for line in fh:
            v = line.strip().split(",")
            if len(v) != len(COLS):
                continue                                   # a torn last line of a killed job
            out.append([int(v[0])] + [float(x) for x in v[1:18]] + [v[18], float(v[19])])
    return out


def all_h5(rdir):
    """every JAX-Fluids h5 of every segment: [(time, path)] sorted by time, later segment first on ties."""
    items = []
    for d in sorted(glob.glob(os.path.join(rdir, "output", "*", "domain"))):
        for f in glob.glob(os.path.join(d, "data_*.h5")):
            try:
                items.append((h5_time(f), os.path.getmtime(f), f))
            except Exception:                              # noqa: BLE001  (a torn file of a killed job)
                continue
    items.sort(key=lambda x: (x[0], -x[1]))
    return [(t, f) for t, _, f in items]


def stitch(rdir, state):
    segs = state["segments"]
    rows, walls = [], {}
    for j, sg in enumerate(segs):
        p = os.path.join(rdir, "tables", f"steps_seg{sg['k']}.csv")
        if not os.path.exists(p):
            continue
        srows = read_steps(p)
        t_cut = segs[j + 1]["t_start"] if j + 1 < len(segs) else np.inf
        keep = [r for r in srows if r[1] <= t_cut and (not rows or r[1] > rows[-1][1])]
        if j + 1 < len(segs) and keep:
            assert keep[-1][1] == t_cut, f"seg {sg['k']}: last kept t {keep[-1][1]!r} != next restart t {t_cut!r}"
        if rows and keep:
            assert keep[0][0] == rows[-1][0] + 1, f"seg {sg['k']}: step gap {rows[-1][0]} -> {keep[0][0]}"
        rows += keep
        cd = sg.get("case_dir")
        logs = glob.glob(os.path.join(cd, "output*.log")) if cd else []
        if logs:
            kept = {r[0] for r in keep}
            for ls, w in parse_wall(logs[0]).items():
                g = sg["step_offset"] + ls
                if g in kept:
                    walls[g] = w
    with open(os.path.join(rdir, "tables", "steps.csv"), "w") as fh:
        fh.write(",".join(COLS) + "\n")
        for r in rows:
            fh.write(",".join(fmt(x) for x in r) + "\n")
    with open(os.path.join(rdir, "tables", "wall_steps.csv"), "w") as f:
        f.write("step,wall_step_s\n")
        for s in sorted(walls):
            f.write(f"{s},{walls[s]:.10g}\n")
    return rows, walls


def find_case(rdir, n):
    c = glob.glob(os.path.join(rdir, "setup", f"case_*_{n}.json"))
    if len(c) != 1:
        raise RuntimeError(f"expected exactly one setup/case_*_{n}.json in {rdir}, found {c}")
    return c[0], re.fullmatch(rf"case_(.+)_{n}\.json", os.path.basename(c[0])).group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--ntimed", type=int, default=3)
    ap.add_argument("--tf-time", type=float, default=None, help="default t_end/2")
    ap.add_argument("--wall-budget-s", type=float, default=19800.0)
    ap.add_argument("--run-root", default=None, help="default .. ; test/probe runs: a fresh dir (absolute or rel. to code/)")
    ap.add_argument("--stop-after-steps", type=int, default=None, help="restart test / memory probe only")
    ap.add_argument("--save-step", type=int, default=None, help="restart test only (case general.save_step)")
    ap.add_argument("--no-post", action="store_true", help="restart test / probe only")
    ap.add_argument("--force-post", action="store_true", help="restart test only: post-steps on an incomplete chain")
    ap.add_argument("--mem-report", action="store_true", help="record jax device memory_stats at segment end")
    a = ap.parse_args()
    N = a.N
    rdir = RUN_ROOT if a.run_root is None else os.path.normpath(os.path.join(HERE, a.run_root))
    setup_src = os.path.join(RUN_ROOT, "setup")                 # case + numerical JSONs always from THIS run's setup
    case_json, LANE = find_case(RUN_ROOT, N)
    FAM, TRY = p3_cases.by_lane(LANE)
    sp = p3_cases.spec(FAM, TRY, t_end=p3_cases.t_end_from_run_folder(RUN_ROOT))
    num_json = os.path.join(setup_src, "numerical_setup.json")
    case_base, num = json.load(open(case_json)), json.load(open(num_json))
    assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"
    assert float(case_base["general"]["end_time"]) == sp["t_end"], (case_base["general"]["end_time"], sp["t_end"])
    m_run = re.match(r"N(\d+)_", os.path.basename(rdir))           # Q10 form: checks the root actually written
    assert m_run is None or int(m_run.group(1)) == N, f"--N {N} but run folder {rdir}"
    for s_ in ("setup", "tables", "snapshots", "output"):
        os.makedirs(os.path.join(rdir, s_), exist_ok=True)
    os.chdir(HERE)
    commit = open(os.path.join(HERE, "PROVENANCE.txt")).readline().split()[1]
    job = os.environ.get("SLURM_JOB_ID", "local")
    host = socket.gethostname()
    state_p = os.path.join(rdir, "setup", "chain_state.json")
    status_p = os.path.join(rdir, "tables", "chain_status.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {"segments": [], "complete": False,
                                                                        "post_done": False, "aborted": False}

    def save_state(note=""):
        json.dump(state, open(state_p, "w"), indent=1, default=str)
        segs = state["segments"]
        st = {"lane": LANE, "case": sp["case"], "N": N, "t_end": sp["t_end"], "complete": state["complete"],
              "post_done": state["post_done"], "aborted": state["aborted"], "n_segments": len(segs),
              "t_reached": max([s_.get("t_last", s_.get("t_start", 0.0)) for s_ in segs], default=0.0),
              "segments": [{kk: s_.get(kk) for kk in ("k", "job", "host", "status", "t_start", "t_last",
                                                       "step_offset", "n_steps_segment", "wall_simulate_s",
                                                       "started", "ended")} for s_ in segs],
              "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note}
        json.dump(st, open(status_p, "w"), indent=1, default=str)

    print(f"== P3 CHAIN {LANE} ({sp['case']}) N={N} job={job} host={host} devices={jax.devices()} "
          f"jax={jax.__version__} commit={commit} run_root={rdir}", flush=True)
    if state["aborted"]:
        print("== P3 CHAIN previously ABORTED; nothing to do", flush=True); save_state("aborted earlier"); sys.exit(3)
    if state["segments"] and state["segments"][-1]["status"] == "running":
        state["segments"][-1]["status"] = "killed_no_record (job ended without a graceful stop)"
        # 2026-09-27 fix (BLOBc_k1 256^3 link 24069551 died on the HOME quota): a killed segment never reached its own
        # stitch(), so tables/steps.csv (needed for the seam row) may be missing or stale.  Re-stitch from the on-disk
        # per-segment logs (every row was flushed; a torn last line is skipped by read_steps) before continuing.
        rows_k = stitch(rdir, state) [0] if all(os.path.exists(os.path.join(rdir, "tables", f"steps_seg{s_['k']}.csv"))
                                                for s_ in state["segments"]) else []
        if rows_k:
            state["segments"][-1]["t_last"] = rows_k[-1][1]
            state["segments"][-1]["n_steps_segment_recovered"] = sum(1 for r in rows_k
                                                                     if r[0] > state["segments"][-1]["step_offset"])
        print(f"== P3 previous segment killed; re-stitched steps.csv: {len(rows_k)} rows, "
              f"t_last={rows_k[-1][1] if rows_k else None}", flush=True)
        save_state("previous link killed; steps re-stitched")
    if state["complete"] and state["post_done"] and not a.force_post:
        print("== P3 CHAIN complete and post-steps done; nothing to do", flush=True); sys.exit(0)

    base = copy.deepcopy(case_base)
    base["general"]["save_path"] = os.path.join(rdir, "output")
    if a.save_step is not None:
        base["general"]["save_step"] = int(a.save_step)
    eos = base["material_properties"]["equation_of_state"]
    gamma, Rgas = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    cv, cp = Rgas / (gamma - 1.0), gamma * Rgas / (gamma - 1.0)
    mu = float(base["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    kstr = base["material_properties"]["transport"]["thermal_conductivity"]["value"]
    kappa0, kappa_exp = parse_kappa(kstr)
    assert kappa0 == sp["kappa0"] and kappa_exp == p3_cases.KAPPA_EXP, (kstr, sp["kappa"])
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = 1.0 / N
    tf_time = sp["t_end"] / 2.0 if a.tf_time is None else a.tf_time
    meta_p = os.path.join(rdir, "setup", "run_meta.json")

    k = len(state["segments"]) + 1
    restart_file = None
    do_sim = not state["complete"] and not a.force_post
    if do_sim and k > 1:
        h5s = all_h5(rdir)
        assert h5s, "continuation but no h5 in any segment directory"
        t_r, restart_file = h5s[-1]
        case = copy.deepcopy(base)
        case["restart"] = {"is_restart": True, "file_path": os.path.abspath(restart_file)}
        diff_keys = sorted(kk for kk in set(case) | set(base) if case.get(kk) != base.get(kk))
        assert diff_keys == ["restart"], diff_keys
        json.dump(case, open(os.path.join(rdir, "setup", f"seg{k}_case.json"), "w"), indent=2)
    else:
        case = base

    im = InputManager(case, num)
    init = InitializationManager(im)
    nhx, nhy, nhz = im.domain_information.domain_slices_conservatives
    ei = im.equation_information
    idr, idp, idv = ei.ids_mass, ei.ids_energy, list(ei.ids_velocity)

    @jax.jit
    def reduce_fn(prim, T):
        P = prim[..., nhx, nhy, nhz]; Ti = T[..., nhx, nhy, nhz]
        rho, p = P[idr], P[idp]
        c = jnp.sqrt(gamma * p / rho)
        kap = kappa_of(Ti, kappa0, kappa_exp)
        suc = sum(jnp.abs(P[i]) + c for i in idv)
        Ei = p / (gamma - 1.0) + 0.5 * rho * sum(P[i]**2 for i in idv)
        return (jnp.max(Ti), jnp.min(rho), jnp.max(kap / (rho * cv)), jnp.max(kap / (rho * cp)),
                jnp.max(suc), jnp.max(mu / rho), jnp.sum(Ei) * dx**3)

    positivity = {kk: v for kk, v in im.numerical_setup.conservatives.positivity._asdict().items()}
    logging_setup = {kk: v for kk, v in im.numerical_setup.output.logging._asdict().items()}

    if do_sim:
        consts = {"CFL": CFL, "dx": dx}
        jxf = init.initialization()
        mf = jxf.simulation_buffers.material_fields
        t_start = float(jxf.time_control_variables.physical_simulation_time)
        dt_start = float(jxf.time_control_variables.physical_timestep_size)
        r0 = [float(x) for x in reduce_fn(mf.primitives, mf.temperature)]
        seam = {}
        if k == 1:
            cons0 = np.asarray(mf.conservatives[..., nhx, nhy, nhz])
            step_offset = 0
            E_total0 = float(cons0[4].sum() * dx**3)
            lim0 = {"acoustic": CFL * dx / r0[4], "viscous": CFL * (3 / 14) * dx**2 / r0[5],
                    "heat_cp": CFL * 0.1 * dx**2 / r0[3], "heat_cv": CFL * 0.1 * dx**2 / r0[2]}
            exp_lim = p3_cases.dt_limits(p3_cases.ic_on_grid(FAM, N), N, sp["kappa0"], cfl=CFL)   # numpy IC
            first_dt_check = {"expected_numpy_ic": exp_lim, "their_dt0": dt_start,
                              "rel_dev_their_vs_expected": abs(dt_start - exp_lim["dt"]) / exp_lim["dt"],
                              "binding_expected": exp_lim["binding"]}
            print(f"== P3 FIRST_DT {dt_start:.6e}  limits(t=0) {json.dumps(lim0)}  expected(numpy IC) "
                  f"{json.dumps(exp_lim)}  rel_dev {first_dt_check['rel_dev_their_vs_expected']:.3e}  "
                  f"E_total(0)={E_total0:.17g}", flush=True)
            meta = {"lane": LANE, "family": FAM, "try": TRY, "case": sp["case"], "geometry": sp["geometry"],
                    "t_end": sp["t_end"], "save_dt": sp["save_dt"], "slice_z": sp["slice_z"], "T0_ref": sp["T0_ref"],
                    "ic": sp["ic"], "first_dt_check": first_dt_check,
                    "N": N, "case_json": case_json, "numerical_json": num_json,
                    "case_sha256": sha(case_json), "num_sha256": sha(num_json), "commit": commit,
                    "kappa": kstr, "kappa0": kappa0, "kappa_exp": kappa_exp, "mu": mu, "gamma": gamma, "R": Rgas,
                    "cv": cv, "cp": cp, "dt0": dt_start, "limits_t0": lim0, "maxT_t0": r0[0],
                    "positivity": positivity, "logging": logging_setup, "jax": jax.__version__,
                    "devices": [str(d) for d in jax.devices()], "E_total_t0": E_total0,
                    "case_overrides_test_only": ({"save_step": a.save_step} if a.save_step is not None else None),
                    "restart_chaining": "segments in setup/chain_state.json; steps.csv stitched at each restart h5"}
            json.dump(meta, open(meta_p, "w"), indent=1, default=str)
        else:
            meta = json.load(open(meta_p))
            E_total0 = float(meta["E_total_t0"])
            stitched = read_steps(os.path.join(rdir, "tables", "steps.csv"))
            seam_rows = [r for r in stitched if r[1] == t_r]
            if t_r == 0.0:
                step_offset, seam_row = 0, None
            else:
                assert len(seam_rows) == 1, f"restart t {t_r!r}: {len(seam_rows)} matching rows in steps.csv"
                seam_row = seam_rows[0]
                step_offset = seam_row[0]
            _, prim_h5 = read_h5_prim(restart_file)
            prim_rs = np.asarray(mf.primitives[..., nhx, nhy, nhz])
            with h5py.File(restart_file, "r") as f:
                T_h5 = f["primitives/temperature"][()].T if "primitives/temperature" in f else None
            T_rs = np.asarray(mf.temperature[..., nhx, nhy, nhz])
            seam = {"restart_file": os.path.abspath(restart_file), "t_h5": t_r, "t_restart": t_start,
                    "t_restart_equals_h5": t_start == t_r, "t_seam_row": seam_row[1] if seam_row else 0.0,
                    "prim_max_abs_diff_vs_h5": float(np.max(np.abs(prim_rs - prim_h5))),
                    "prim_bitwise_equal": bool(np.array_equal(prim_rs, prim_h5)),
                    "T_max_abs_diff_vs_h5": (float(np.max(np.abs(T_rs - T_h5))) if T_h5 is not None else None),
                    "E_total_restart": r0[6], "E_total_seam_row": seam_row[19] if seam_row else E_total0,
                    "E_total_diff": r0[6] - (seam_row[19] if seam_row else E_total0),
                    "E_rel_vs_E0_at_restart": (r0[6] - E_total0) / abs(E_total0),
                    "dt_restart": dt_start, "dt_next_seam_row": seam_row[3] if seam_row else None,
                    "dt_rel_diff": (abs(dt_start / seam_row[3] - 1.0) if seam_row else None),
                    "step_offset": step_offset}
            print(f"== P3 SEAM k={k} {json.dumps(seam, default=str)}", flush=True)
            assert seam["t_restart_equals_h5"] and seam["prim_bitwise_equal"], seam
            assert seam_row is None or seam["t_seam_row"] == t_r, seam
        consts.update(E0=E_total0)
        seg = {"k": k, "job": job, "host": host, "status": "running", "t_start": t_start, "dt_start": dt_start,
               "step_offset": step_offset, "restart_file": os.path.abspath(restart_file) if restart_file else None,
               "seam_checks": seam, "wall_budget_s": a.wall_budget_s, "stop_after_steps": a.stop_after_steps,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        state["segments"].append(seg)
        save_state(f"segment {k} running")
        rec = StepRecorder(reduce_fn, consts, os.path.join(rdir, "tables", f"steps_seg{k}.csv"),
                           a.wall_budget_s, a.stop_after_steps, step_offset, t_start)
        sm = SimulationManager(im, callbacks=[rec])

        def _on_first():
            seg.update(h5_dir=os.path.abspath(sm.output_writer.save_path_domain),
                       case_dir=os.path.abspath(sm.output_writer.save_path_case))
            save_state(f"segment {k} running")
        rec.on_first = _on_first
        rec.t_wall0 = time.time()
        status = "ok"
        try:
            sm.simulate(jxf)
        except FloatingPointError as e:
            status = f"aborted_nonfinite: {e}"; print("== P3 ABORT", status, flush=True)
        except ConservationFail as e:
            status = f"aborted_conservation: {e}"; print("== P3 ABORT", status, flush=True)
        except StopSegment as e:
            status = f"stopped_segment: {e}"; print("== P3 STOP", status, flush=True)
        rec.fh.close()
        wall_total = time.time() - rec.t_wall0
        seg.update(status=status, wall_simulate_s=wall_total, n_steps_segment=len(rec.rows),
                   t_last=rec.rows[-1][1] if rec.rows else t_start,
                   h5_dir=os.path.abspath(sm.output_writer.save_path_domain),
                   case_dir=os.path.abspath(sm.output_writer.save_path_case),
                   ended=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if a.mem_report:
            try:
                ms = jax.devices()[0].memory_stats() or {}
                seg["memory_stats"] = {kk: ms.get(kk) for kk in ("peak_bytes_in_use", "bytes_in_use", "bytes_limit",
                                                                   "largest_alloc_size")}
                print(f"== P3 MEMORY {json.dumps(seg['memory_stats'])}  peak GB = "
                      f"{(ms.get('peak_bytes_in_use') or 0) / 1e9:.3f}", flush=True)
            except Exception as e:                        # noqa: BLE001
                seg["memory_stats"] = {"error": f"{type(e).__name__}: {e}"}
        if k > 1 and rec.rows:
            r1 = rec.rows[0]
            seg["seam_checks"].update(
                first_row_dt_used=r1[2],
                first_dt_rel_vs_seam_dt_next=(abs(r1[2] / seam["dt_next_seam_row"] - 1.0)
                                              if seam.get("dt_next_seam_row") else None),
                first_row_E_rel=(r1[19] - E_total0) / abs(E_total0))
            fo = [f for f in glob.glob(os.path.join(seg["h5_dir"], "data_*.h5")) if h5_time(f) == t_start]
            if fo:
                _, pa = read_h5_prim(fo[0]); _, pb = read_h5_prim(restart_file)
                seg["seam_checks"]["forced_output_h5_bitwise_equal_restart_h5"] = bool(np.array_equal(pa, pb))
                seg["seam_checks"]["forced_output_h5"] = fo[0]
        if status.startswith("aborted"):
            state["aborted"] = True
        elif status == "ok":
            state["complete"] = True
        save_state(f"segment {k} {status[:60]}")
        rows, walls = stitch(rdir, state)
        meta = json.load(open(meta_p))
        meta.update(status=("ok" if state["complete"] else status), n_steps=len(rows),
                    t_final=rows[-1][1] if rows else 0.0,
                    h5_dir=state["segments"][0].get("h5_dir"), h5_dirs=[s_.get("h5_dir") for s_ in state["segments"]],
                    case_dir=state["segments"][0].get("case_dir"), segments=state["segments"],
                    wall_simulate_s=sum(s_.get("wall_simulate_s", 0.0) for s_ in state["segments"]))
        json.dump(meta, open(meta_p, "w"), indent=1, default=str)
        wv10 = np.array([w for s_, w in walls.items() if s_ >= 10])
        print(f"== P3 segment {k} done status={status} seg_steps={len(rec.rows)} stitched_steps={len(rows)} "
              f"t={meta['t_final']} wall={wall_total:.1f}s wall/step(mean, step>=10, stitched)="
              f"{wv10.mean() if wv10.size else float('nan'):.4e}", flush=True)
        if k > 1:
            print(f"== P3 SEAM_POST k={k} {json.dumps(seg['seam_checks'], default=str)}", flush=True)
        if state["aborted"]:
            sys.exit(3)                                     # L018: no post-processing from a poisoned run
        if not state["complete"]:
            sys.exit(0)                                     # next chained job continues
    if a.no_post:
        sys.exit(0)

    # ================= post-steps (chain complete) ==========================================================
    meta = json.load(open(meta_p))
    rows = read_steps(os.path.join(rdir, "tables", "steps.csv"))
    walls = {}
    with open(os.path.join(rdir, "tables", "wall_steps.csv")) as f:
        next(f)
        for line in f:
            s_, w = line.strip().split(","); walls[int(s_)] = float(w)
    wv = np.array(list(walls.values()))
    wv10 = np.array([w for s_, w in walls.items() if s_ >= 10])
    init0 = InitializationManager(InputManager(base, num))
    cons0 = np.asarray(init0.initialization().simulation_buffers.material_fields.conservatives[..., nhx, nhy, nhz])
    sdir = os.path.join(rdir, "snapshots")
    os.makedirs(sdir, exist_ok=True)
    conv = {"files": [], "h5_dirs": meta.get("h5_dirs")}
    to_cons = jax.jit(im.equation_manager.get_conservatives_from_primitives)
    seen = set()
    for t, path in all_h5(rdir):
        if round(t, 12) in seen:                            # restart forced outputs / final forced output duplicate
            continue
        seen.add(round(t, 12))
        _, prim = read_h5_prim(path)
        assert prim.shape == (5, N, N, N) and np.isfinite(prim).all(), path
        cons = np.asarray(to_cons(jnp.asarray(prim)), dtype=np.float64)
        name = f"cons_t{t:.6f}"
        np.save(os.path.join(sdir, name + ".npy"), cons)
        side = {"t": t, "N": N, "lane": LANE, "case": sp["case"], "kappa0": kappa0, "kappa_exp": kappa_exp,
                "kappa": kstr, "mu": mu, "case_sha256": meta["case_sha256"], "commit": commit,
                "source_h5": os.path.relpath(path, rdir),
                "layout": "(rho, rho u, rho v, rho w, E) x (x,y,z), interior only, float64",
                "converter": "jaxfluids EquationManager.get_conservatives_from_primitives (819edcd)"}
        if abs(t) < 1e-14:
            d = float(np.max(np.abs(cons - cons0)))
            side["check_vs_manager_buffer_t0_max_abs"] = d
            conv["check_t0_max_abs_diff_vs_manager_buffer"] = d
            print(f"== P3 conversion check t=0: max|cons(h5)-cons(buffer)| = {d:.3e}", flush=True)
        json.dump(side, open(os.path.join(sdir, name + ".json"), "w"), indent=1)
        conv["files"].append({"t": t, "npy": name + ".npy", "h5": os.path.relpath(path, rdir)})
    json.dump(conv, open(os.path.join(rdir, "setup", "conversion.json"), "w"), indent=1)
    tsn = min(conv["files"], key=lambda r: abs(r["t"] - tf_time))
    u = jnp.asarray(np.load(os.path.join(sdir, tsn["npy"])))
    R = Residual(dict(base), make_numerical_setup(num, "C"))
    R.t = tsn["t"]
    ts_rows = [r for r in rows if r[1] <= tsn["t"] + 1e-15]
    R.dt = float(ts_rows[-1][3]) if ts_rows else float(meta["dt0"])
    fj = jax.jit(R.f)
    t_c = time.perf_counter(); fu = jax.block_until_ready(fj(u)); t_c = time.perf_counter() - t_c
    ts = []
    for _ in range(a.ntimed):
        t1 = time.perf_counter(); jax.block_until_ready(fj(u)); ts.append(time.perf_counter() - t1)
    ts = np.array(ts) * 1e3
    timing = {"snapshot_t": tsn["t"], "dt_arg": R.dt, "f_finite": bool(np.isfinite(np.asarray(fu)).all()),
              "t_f_ms_mean": float(ts.mean()), "t_f_ms_std": float(ts.std(ddof=1)) if ts.size > 1 else None,
              "t_f_ms_min": float(ts.min()), "t_f_ms_raw": ts.tolist(), "warmup_incl_compile_s": t_c,
              "ntimed": a.ntimed, "wall_step_s_mean_step_ge10": float(wv10.mean()) if wv10.size else None,
              "wall_step_s_std_step_ge10": float(wv10.std()) if wv10.size else None,
              "wall_step_s_mean_all": float(wv.mean()) if wv.size else None, "n_wall_rows": int(wv.size),
              "wall_simulate_s": meta.get("wall_simulate_s"), "n_steps": len(rows), "t_final": meta["t_final"],
              "status": meta["status"], "device": str(jax.devices()[0]), "n_segments": len(state["segments"])}
    json.dump(timing, open(os.path.join(rdir, "tables", "timing.json"), "w"), indent=1)
    print("== P3 timing", json.dumps(timing), flush=True)
    state["post_done"] = True
    save_state("chain complete, post-steps done")


if __name__ == "__main__":
    main()

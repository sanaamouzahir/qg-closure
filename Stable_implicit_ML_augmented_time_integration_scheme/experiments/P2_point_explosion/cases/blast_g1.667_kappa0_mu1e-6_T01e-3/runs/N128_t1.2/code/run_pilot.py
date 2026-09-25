"""P2 lane S production run (P2_SPEC.md sec. 7.2), GPU.  python run_pilot.py --N 64

1. SimulationManager.simulate() with JAX-Fluids' own h5 output (save_dt 0.05, t_end 1.2) and per-step
   logging.  A stateful after_step_end callback records, per step: step, t, the dt computed for the
   NEXT step, the positivity counters summed over the 3 RK stages (interpolation, flux limiter) and
   min rho / min p over the stages (step_information.positivity, all stages since
   is_only_last_stage = false); it aborts on a non-finite t or dt (L018).
2. step_history.csv: step,t,dt_used,dt_next,n_interp,n_flux,min_rho,min_p,wall_step_s.
   dt_used of step k = dt_next of step k-1 (step 1: the dt from initialisation) -- JAX-Fluids
   computes dt after the RK stages for the next step (P1 10k0 lane).  wall = their logged
   WALL CLOCK TIMESTEP.
3. Every h5 output -> conservatives (5,N,N,N) float64 .npy via equation_manager.get_conservatives_from_primitives,
   checked once against the manager's own t=0 buffer (independent path: buffer vs h5 write/read/convert, L008).
4. t_f: E1 Residual f (term set C == this setup, positivity limiters active) on the t~0.5 snapshot
   (sec. 8.2), dt argument = the dt used at that time, 1 warm-up + NTIMED timed calls.
Writes (layout v2, run root = ..): setup/run_meta.json, setup/conversion.json, tables/step_history.csv,
tables/timing.json, snapshots/; JAX-Fluids h5 under output/ (save_path set here; case JSON unchanged).
"""
import argparse, glob, hashlib, json, os, re, sys, time
import numpy as np
import h5py
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jaxfluids import InputManager, InitializationManager, SimulationManager
from jaxfluids.callbacks.base_callback import Callback

HERE = os.path.dirname(os.path.abspath(__file__))
# Layout v2 (restructure 2026-09-25): this file lives in <run>/code/; RUN_ROOT = <run> holds setup/ (case +
# numerical JSONs, run_meta/conversion), tables/, snapshots/, output/ (JAX-Fluids h5), plots/, logs/.
RUN_ROOT = os.path.dirname(HERE)
EXPERIMENTS = HERE                                          # walk up to experiments/ (no fixed ../ count)
while os.path.basename(EXPERIMENTS) != "experiments":
    if os.path.dirname(EXPERIMENTS) == EXPERIMENTS:
        raise RuntimeError(f"no 'experiments' folder above {HERE}")
    EXPERIMENTS = os.path.dirname(EXPERIMENTS)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")  # e1_wrapper.py lives here
sys.path.insert(0, E1_CODE)   # read-only
from e1_wrapper import Residual, make_numerical_setup   # noqa: E402

LANE = "S"
EXPECTED_DT0 = {32: 5.2083e-3, 64: 2.6042e-3, 128: 1.3021e-3}   # acoustic, sec. 6 (64: 2.60e-3)
TF_TIME = 0.5


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class StepRecorder(Callback):
    def __init__(self, live_csv, every=100):
        self.rows, self.every, self.t_wall0, self.live = [], every, None, live_csv

    def after_step_end(self, jxf_buffers, callback_dict, **kw):
        tcv = jxf_buffers.time_control_variables
        step, t, dtn = int(tcv.simulation_step), float(tcv.physical_simulation_time), float(tcv.physical_timestep_size)
        ni = nf = 0
        mr = mp = float("inf")
        for s in jxf_buffers.step_information.positivity:
            pc = s.positivity_counter
            ni += int(pc.interpolation_limiter); nf += int(pc.flux_limiter)
            mr = min(mr, float(s.min_density)); mp = min(mp, float(s.min_pressure))
        self.rows.append((step, t, dtn, ni, nf, mr, mp))
        if not np.isfinite(dtn) or not np.isfinite(t):          # NaN anywhere in the fields poisons the max -> dt
            raise FloatingPointError(f"non-finite dt/t at step {step}: t={t} dt_next={dtn}")
        if step % self.every == 0:
            print(f"== P2 step {step} t={t:.6f} dt_next={dtn:.6e} min_rho={mr:.4e} min_p={mp:.4e} "
                  f"lim(i,f)=({ni},{nf}) wall={time.time() - self.t_wall0:.1f}s", flush=True)
            with open(self.live, "a") as fh:
                fh.write(f"{step},{t:.10e},{dtn:.10e},{mr:.6e},{mp:.6e},{time.time() - self.t_wall0:.2f}\n")
        return jxf_buffers, callback_dict


def limits(prim, T, gamma, Rgas, mu, kappa, CFL, dx):
    rho, u, v, w, p = prim
    cp, cv = gamma * Rgas / (gamma - 1), Rgas / (gamma - 1)
    c = np.sqrt(gamma * p / rho)
    inf = float("inf")
    return {"acoustic": float(CFL * dx / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3 * c)),
            "heat_cp": inf if kappa == 0 else float(CFL * 0.1 * dx ** 2 / np.max(kappa * T**3 / (rho * cp))),
            "heat_cv": inf if kappa == 0 else float(CFL * 0.1 * dx ** 2 / np.max(kappa * T**3 / (rho * cv))),
            "viscous": float(CFL * (3 / 14) * dx ** 2 / np.max(mu / rho))}


def parse_wall(log_path):
    """(step -> WALL CLOCK TIMESTEP) from JAX-Fluids' output.log (logger.log_end_time_step)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--ntimed", type=int, default=10)
    a = ap.parse_args()
    N = a.N
    case_json = os.path.join(RUN_ROOT, "setup", f"case_{LANE}_{N}.json")
    num_json = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
    case, num = json.load(open(case_json)), json.load(open(num_json))
    assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"
    rdir = RUN_ROOT                                            # layout v2: the run root (old path <lane>/results_<N>, pre-2026-09-25)
    m_run = re.match(r"N(\d+)_", os.path.basename(rdir))       # layout v2: one run folder per N
    assert m_run is None or int(m_run.group(1)) == N, f"--N {N} but run folder {rdir}"
    setup_d, tables_d, snap_d = (os.path.join(rdir, s) for s in ("setup", "tables", "snapshots"))
    for d_ in (setup_d, tables_d, snap_d):
        os.makedirs(d_, exist_ok=True)
    os.chdir(HERE)
    case["general"]["save_path"] = os.path.join(rdir, "output")   # h5 -> <run>/output (case file unchanged)
    commit = open(os.path.join(HERE, "PROVENANCE.txt")).readline().split()[1]
    eos = case["material_properties"]["equation_of_state"]
    gamma, Rgas = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    mu = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    kappa = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
    assert isinstance(kappa, float) and kappa == 0.0, kappa
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = 1.0 / N
    print(f"== P2 {LANE} N={N} devices={jax.devices()} jax={jax.__version__} commit={commit}", flush=True)

    # ---- simulate ----------------------------------------------------------------
    im = InputManager(case, num)
    init = InitializationManager(im)
    live = os.path.join(tables_d, "progress_live.csv")
    open(live, "w").write("step,t,dt_next,min_rho,min_p,wall_s\n")
    rec = StepRecorder(live)
    sm = SimulationManager(im, callbacks=[rec])
    jxf = init.initialization()
    nhx, nhy, nhz = im.domain_information.domain_slices_conservatives
    mf = jxf.simulation_buffers.material_fields
    cons0 = np.asarray(mf.conservatives[..., nhx, nhy, nhz])
    prim0 = np.asarray(mf.primitives[..., nhx, nhy, nhz])
    T0 = np.asarray(mf.temperature[..., nhx, nhy, nhz])
    dt0 = float(jxf.time_control_variables.physical_timestep_size)
    lim0 = limits(prim0, T0, gamma, Rgas, mu, kappa, CFL, dx)
    print(f"== P2 FIRST_DT {dt0:.6e}  limits(t=0) {json.dumps(lim0)}  expected(sec6) {EXPECTED_DT0.get(N)}"
          f"  rel_vs_formula={abs(dt0 - min(lim0.values())) / min(lim0.values()):.3e}"
          f"  max_T={T0.max():.9f} min_T={T0.min():.9f} min_rho={prim0[0].min():.6f}", flush=True)
    positivity = {k: str(v) for k, v in im.numerical_setup.conservatives.positivity._asdict().items()}
    logging_setup = {k: str(v) for k, v in im.numerical_setup.output.logging._asdict().items()}
    print("== P2 positivity (parsed):", positivity, " logging:", logging_setup, flush=True)
    meta = {"lane": LANE, "N": N, "case_json": case_json, "numerical_json": num_json,
            "case_sha256": sha(case_json), "num_sha256": sha(num_json), "commit": commit,
            "kappa0": kappa, "mu": mu, "dt0": dt0, "limits_t0": lim0, "expected_dt0": EXPECTED_DT0.get(N),
            "positivity": positivity, "logging": logging_setup,
            "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1)

    rec.t_wall0 = time.time()
    status = "ok"
    try:
        sm.simulate(jxf)
    except FloatingPointError as e:
        status = f"aborted_nonfinite: {e}"
        print("== P2 ABORT", status, flush=True)
    wall_total = time.time() - rec.t_wall0
    h5_dir = sm.output_writer.save_path_domain
    case_dir = sm.output_writer.save_path_case
    meta.update(h5_dir=os.path.abspath(h5_dir), case_dir=os.path.abspath(case_dir), status=status,
                wall_simulate_s=wall_total, n_steps=len(rec.rows))
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1)

    # ---- step history --------------------------------------------------------------
    logs = glob.glob(os.path.join(case_dir, "output*.log"))
    walls = parse_wall(logs[0]) if logs else {}
    max_rel_tdiff = 0.0
    with open(os.path.join(tables_d, "step_history.csv"), "w") as f:
        f.write("step,t,dt_used,dt_next,n_interp,n_flux,min_rho,min_p,wall_step_s\n")
        t_prev, dt_used = 0.0, dt0
        for step, t, dtn, ni, nf, mr, mp in rec.rows:
            max_rel_tdiff = max(max_rel_tdiff, abs((t - t_prev) - dt_used) / dt_used)
            wv = walls.get(step, float("nan"))
            f.write(f"{step},{t:.17g},{dt_used:.17g},{dtn:.17g},{ni},{nf},{mr:.17g},{mp:.17g},{wv:.10g}\n")
            t_prev, dt_used = t, dtn
    meta["max_rel_diff_dt_used_vs_t_increment"] = max_rel_tdiff
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1)
    wv = np.array([walls[s] for s, *_ in rec.rows if s in walls])
    wv10 = np.array([walls[s] for s, *_ in rec.rows if s in walls and s >= 10])
    print(f"== P2 simulate done status={status} steps={len(rec.rows)} t_end={rec.rows[-1][1] if rec.rows else 0}"
          f" wall={wall_total:.1f}s wall/step(mean, step>=10)={wv10.mean() if wv10.size else float('nan'):.4e}"
          f" max_rel(dt_used vs t increment)={max_rel_tdiff:.2e}", flush=True)
    if status != "ok":
        sys.exit(3)                                         # L018: no post-processing from a poisoned run

    # ---- h5 -> conservatives .npy ---------------------------------------------------------
    sdir = snap_d
    os.makedirs(sdir, exist_ok=True)
    em = im.equation_manager
    conv = {"files": []}
    to_cons = jax.jit(em.get_conservatives_from_primitives)
    seen = set()
    for path in sorted(glob.glob(os.path.join(h5_dir, "data_*.h5"))):
        t, prim = read_h5_prim(path)
        if round(t, 12) in seen:                              # final forced output may duplicate the last one
            continue
        seen.add(round(t, 12))
        assert prim.shape == (5, N, N, N) and np.isfinite(prim).all(), path
        cons = np.asarray(to_cons(jnp.asarray(prim)), dtype=np.float64)
        assert cons.shape == (5, N, N, N) and cons.dtype == np.float64
        name = f"cons_t{t:.6f}"
        np.save(os.path.join(sdir, name + ".npy"), cons)
        side = {"t": t, "N": N, "lane": LANE, "kappa0": kappa, "mu": mu, "case_sha256": meta["case_sha256"],
                "commit": commit, "source_h5": os.path.basename(path),
                "layout": "(rho, rho u, rho v, rho w, E) x (x,y,z), interior only",
                "converter": "jaxfluids EquationManager.get_conservatives_from_primitives (819edcd)"}
        if abs(t) < 1e-14:
            d = float(np.max(np.abs(cons - cons0)))
            side["check_vs_manager_buffer_t0_max_abs"] = d
            conv["check_t0_max_abs_diff_vs_manager_buffer"] = d
            conv["check_t0_rel_per_field"] = [float(np.max(np.abs(cons[i] - cons0[i])) / np.max(np.abs(cons0[i])))
                                              if np.max(np.abs(cons0[i])) > 0 else None for i in range(5)]
            print(f"== P2 conversion check t=0: max|cons(h5)-cons(buffer)| = {d:.3e}", flush=True)
        json.dump(side, open(os.path.join(sdir, name + ".json"), "w"), indent=1)
        conv["files"].append({"t": t, "npy": name + ".npy"})
    json.dump(conv, open(os.path.join(setup_d, "conversion.json"), "w"), indent=1)
    print(f"== P2 snapshots {len(conv['files'])}", flush=True)

    # ---- t_f on the t~0.5 snapshot (E1 wrapper, term set C, limiters active) --------------
    tsn = min(conv["files"], key=lambda r: abs(r["t"] - TF_TIME))
    u = jnp.asarray(np.load(os.path.join(sdir, tsn["npy"])))
    R = Residual(dict(case), make_numerical_setup(num, "C"))
    R.t = tsn["t"]
    # dt argument (enters the flux limiter's lambda): dt used by the step that starts at/after t_snapshot
    after = [r for r in rec.rows if r[1] >= tsn["t"] - 1e-15]
    R.dt = float(after[0][2]) if after else float(rec.rows[-1][2])
    fj = jax.jit(R.f)
    t_c = time.perf_counter(); fu = jax.block_until_ready(fj(u)); t_c = time.perf_counter() - t_c
    ts = []
    for _ in range(a.ntimed):
        t1 = time.perf_counter(); jax.block_until_ready(fj(u)); ts.append(time.perf_counter() - t1)
    ts = np.array(ts) * 1e3
    timing = {"snapshot_t": tsn["t"], "dt_arg": R.dt, "f_finite": bool(np.isfinite(np.asarray(fu)).all()),
              "t_f_ms_mean": float(ts.mean()), "t_f_ms_std": float(ts.std(ddof=1)) if ts.size > 1 else None,
              "t_f_ms_min": float(ts.min()), "t_f_ms_raw": ts.tolist(), "warmup_incl_compile_s": t_c,
              "ntimed": a.ntimed,
              "wall_step_s_mean_step_ge10": float(wv10.mean()) if wv10.size else None,
              "wall_step_s_mean_all": float(wv.mean()) if wv.size else None,
              "n_wall_rows": int(wv.size), "wall_simulate_s": wall_total, "n_steps": len(rec.rows),
              "device": str(jax.devices()[0])}
    json.dump(timing, open(os.path.join(tables_d, "timing.json"), "w"), indent=1)
    print("== P2 timing", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()

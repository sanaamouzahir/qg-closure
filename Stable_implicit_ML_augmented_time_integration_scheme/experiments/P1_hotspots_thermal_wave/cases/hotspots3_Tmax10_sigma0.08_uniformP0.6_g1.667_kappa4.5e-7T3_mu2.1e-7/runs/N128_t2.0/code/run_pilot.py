"""P1 lane k0 production run (spec section 7).  GPU.  python run_pilot.py --N 64|128

1. SimulationManager.simulate() with JAX-Fluids' own h5 output (save_dt 0.1) and per-step logging;
   a stateful after_step_end callback records (step, t, next dt) and aborts on a non-finite dt (L018).
2. step_history.csv: step,t,dt_used,dt_next,wall_step_s (wall = their logged WALL CLOCK TIMESTEP).
3. Every h5 output -> conservatives (5,N,N,N) float64 .npy via equation_manager.get_conservatives_from_primitives,
   checked once against the manager's own t=0 buffer (independent path: buffer vs h5 write/read/convert, L008).
4. t_f: E1 Residual f (term set C) on the t~1.0 snapshot, 1 warm-up + NTIMED timed calls.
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

LANE = "k0"
CENTRES = [[0.30, 0.30, 0.30], [0.70, 0.50, 0.40], [0.40, 0.70, 0.70]]
EXPECTED_S5 = {64: {"acoustic": 8.23e-4, "heat_cp": 4.07e-3}, 128: {"acoustic": 4.12e-4, "heat_cp": 1.02e-3}}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class StepRecorder(Callback):
    def __init__(self, every=100):
        self.rows, self.every, self.t_wall0 = [], every, None

    def after_step_end(self, jxf_buffers, callback_dict, **kw):
        tcv = jxf_buffers.time_control_variables
        step, t, dtn = int(tcv.simulation_step), float(tcv.physical_simulation_time), float(tcv.physical_timestep_size)
        self.rows.append((step, t, dtn))
        if not np.isfinite(dtn) or not np.isfinite(t):          # NaN anywhere in the fields poisons the max -> dt
            raise FloatingPointError(f"non-finite dt/t at step {step}: t={t} dt_next={dtn}")
        if step % self.every == 0:
            print(f"== P1 step {step} t={t:.6f} dt_next={dtn:.6e} wall={time.time() - self.t_wall0:.1f}s", flush=True)
        return jxf_buffers, callback_dict


def limits(prim, T, gamma, Rgas, mu, kappa_np, CFL, dx):
    rho, u, v, w, p = prim
    cp, cv = gamma * Rgas / (gamma - 1), Rgas / (gamma - 1)
    c = np.sqrt(gamma * p / rho)
    return {"acoustic": float(CFL * dx / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3 * c)),
            "heat_cp": float(CFL * 0.1 * dx ** 2 / np.max(kappa_np(T) / (rho * cp))),
            "heat_cv": float(CFL * 0.1 * dx ** 2 / np.max(kappa_np(T) / (rho * cv))),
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
    case_json = os.path.join(RUN_ROOT, "setup", f"case_thermal_wave_pilot_{LANE}_{N}.json")
    num_json = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
    case, num = json.load(open(case_json)), json.load(open(num_json))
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
    kstr = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
    kappa_np = eval(kstr, {"jnp": np})
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = 1.0 / N
    print(f"== P1 {LANE} N={N} devices={jax.devices()} jax={jax.__version__} commit={commit}", flush=True)

    # ---- simulate ----------------------------------------------------------------
    im = InputManager(case, num)
    init = InitializationManager(im)
    rec = StepRecorder()
    sm = SimulationManager(im, callbacks=[rec])
    jxf = init.initialization()
    nhx, nhy, nhz = im.domain_information.domain_slices_conservatives
    mf = jxf.simulation_buffers.material_fields
    cons0 = np.asarray(mf.conservatives[..., nhx, nhy, nhz])
    prim0 = np.asarray(mf.primitives[..., nhx, nhy, nhz])
    T0 = np.asarray(mf.temperature[..., nhx, nhy, nhz])
    dt0 = float(jxf.time_control_variables.physical_timestep_size)
    lim0 = limits(prim0, T0, gamma, Rgas, mu, kappa_np, CFL, dx)
    print(f"== P1 FIRST_DT {dt0:.6e}  limits(t=0) {json.dumps(lim0)}  expected(sec5) {json.dumps(EXPECTED_S5.get(N))}"
          f"  max_T={T0.max():.6f} min_rho={prim0[0].min():.6f}", flush=True)
    positivity = {k: str(v) for k, v in im.numerical_setup.conservatives.positivity._asdict().items()}
    print("== P1 positivity (knob, expected all off):", positivity, flush=True)
    meta = {"lane": LANE, "N": N, "case_json": case_json, "numerical_json": num_json,
            "case_sha256": sha(case_json), "num_sha256": sha(num_json), "commit": commit,
            "kappa": kstr, "kappa0": float(kstr.split(":")[1].split("*")[0]), "mu": mu,
            "dt0": dt0, "limits_t0": lim0, "centres": CENTRES, "A": 10.0, "sigma": 0.08,
            "positivity": positivity, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1)

    rec.t_wall0 = time.time()
    status = "ok"
    try:
        sm.simulate(jxf)
    except FloatingPointError as e:
        status = f"aborted_nonfinite: {e}"
        print("== P1 ABORT", status, flush=True)
    wall_total = time.time() - rec.t_wall0
    h5_dir = sm.output_writer.save_path_domain
    case_dir = sm.output_writer.save_path_case
    meta.update(h5_dir=os.path.abspath(h5_dir), case_dir=os.path.abspath(case_dir), status=status,
                wall_simulate_s=wall_total, n_steps=len(rec.rows))
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1)

    # ---- step history --------------------------------------------------------------
    logs = glob.glob(os.path.join(case_dir, "output*.log"))
    walls = parse_wall(logs[0]) if logs else {}
    with open(os.path.join(tables_d, "step_history.csv"), "w") as f:
        f.write("step,t,dt_used,dt_next,wall_step_s\n")
        t_prev = 0.0
        for step, t, dtn in rec.rows:
            wv = walls.get(step, float("nan"))
            f.write(f"{step},{t:.17g},{t - t_prev:.17g},{dtn:.17g},{wv:.10g}\n")
            t_prev = t
    wv = np.array([walls[s] for s, _, _ in rec.rows if s in walls])
    wv10 = np.array([walls[s] for s, _, _ in rec.rows if s in walls and s >= 10])
    print(f"== P1 simulate done status={status} steps={len(rec.rows)} t_end={rec.rows[-1][1] if rec.rows else 0}"
          f" wall={wall_total:.1f}s wall/step(mean, step>=10)={wv10.mean() if wv10.size else float('nan'):.4e}", flush=True)
    if status != "ok":
        sys.exit(3)                                         # L018: no post-processing from a poisoned run

    # ---- h5 -> conservatives .npy ---------------------------------------------------------
    sdir = snap_d
    os.makedirs(sdir, exist_ok=True)
    em = im.equation_manager
    conv = {"files": []}
    to_cons = jax.jit(em.get_conservatives_from_primitives)
    for path in sorted(glob.glob(os.path.join(h5_dir, "data_*.h5"))):
        t, prim = read_h5_prim(path)
        assert prim.shape == (5, N, N, N) and np.isfinite(prim).all(), path
        cons = np.asarray(to_cons(jnp.asarray(prim)), dtype=np.float64)
        assert cons.shape == (5, N, N, N) and cons.dtype == np.float64
        name = f"cons_t{t:.6f}"
        np.save(os.path.join(sdir, name + ".npy"), cons)
        side = {"t": t, "N": N, "kappa0": meta["kappa0"], "kappa": kstr, "case_sha256": meta["case_sha256"],
                "commit": commit, "source_h5": os.path.basename(path), "layout": "(rho, rho u, rho v, rho w, E) x (x,y,z), interior only",
                "converter": "jaxfluids EquationManager.get_conservatives_from_primitives (819edcd)"}
        if abs(t) < 1e-14:
            d = float(np.max(np.abs(cons - cons0)))
            side["check_vs_manager_buffer_t0_max_abs"] = d
            conv["check_t0_max_abs_diff_vs_manager_buffer"] = d
            conv["check_t0_rel_per_field"] = [float(np.max(np.abs(cons[i] - cons0[i])) / np.max(np.abs(cons0[i])))
                                              if np.max(np.abs(cons0[i])) > 0 else None for i in range(5)]
            print(f"== P1 conversion check t=0: max|cons(h5)-cons(buffer)| = {d:.3e}", flush=True)
        json.dump(side, open(os.path.join(sdir, name + ".json"), "w"), indent=1)
        conv["files"].append({"t": t, "npy": name + ".npy"})
    json.dump(conv, open(os.path.join(setup_d, "conversion.json"), "w"), indent=1)

    # ---- t_f on the t~1.0 snapshot (E1 wrapper, term set C) ------------------------------
    tsn = min(conv["files"], key=lambda r: abs(r["t"] - 1.0))
    u = jnp.asarray(np.load(os.path.join(sdir, tsn["npy"])))
    R = Residual(dict(case), make_numerical_setup(num, "C"))
    R.t = tsn["t"]
    fj = jax.jit(R.f)
    t_c = time.perf_counter(); fu = jax.block_until_ready(fj(u)); t_c = time.perf_counter() - t_c
    ts = []
    for _ in range(a.ntimed):
        t1 = time.perf_counter(); jax.block_until_ready(fj(u)); ts.append(time.perf_counter() - t1)
    ts = np.array(ts) * 1e3
    timing = {"snapshot_t": tsn["t"], "f_finite": bool(np.isfinite(np.asarray(fu)).all()),
              "t_f_ms_mean": float(ts.mean()), "t_f_ms_std": float(ts.std(ddof=1)) if ts.size > 1 else None,
              "t_f_ms_min": float(ts.min()), "warmup_incl_compile_s": t_c, "ntimed": a.ntimed,
              "wall_step_s_mean_step_ge10": float(wv10.mean()) if wv10.size else None,
              "wall_step_s_mean_all": float(wv.mean()) if wv.size else None,
              "n_wall_rows": int(wv.size), "wall_simulate_s": wall_total, "n_steps": len(rec.rows),
              "device": str(jax.devices()[0])}
    json.dump(timing, open(os.path.join(tables_d, "timing.json"), "w"), indent=1)
    print("== P1 timing", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()

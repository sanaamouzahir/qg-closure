"""P2 lane Q10 (baseline C3_mu1em6 + sustained Gaussian heat source) production run (P2_SPEC.md sec. 7.2), GPU.
   python run_pilot.py --N 64

Q10 additions vs the baseline: (i) the source field is taken once from JAX-Fluids' OWN
Forcing.compute_custom_forcing at t=0 -> P_discrete = sum(S_E dV) (and the numpy value of the same literal
lambda at the cell centres, independent path) -> run_meta.json; (ii) the per-step reduction also returns
E_total = sum(E dV) of the post-step state -> steps.csv column E_total, so the energy budget
E(t) - E(0) = P_discrete t is checkable at EVERY step (printed with the progress lines, and at steps 1 and 20);
(iii) t_f uses the E1 wrapper f, which passes NO forcing_buffers: it times the rhs WITHOUT the source add
(one (5,N^3) add; recorded as t_f_excludes_source in timing.json).

1. SimulationManager.simulate() with JAX-Fluids' own h5 output (save_dt 0.05, 25 outputs incl. t=0)
   and per-step logging.  A stateful after_step_end callback records per step:
     step, t, dt_used (= t - t_prev, exact), dt_next (their stored dt, computed from the post-step state),
     limiter counts summed over the 3 RK stages (interpolation, flux; step_information.positivity),
     min density / min pressure over the stages (their PositivityStateInformation),
     and from the post-step fields (one jitted reduction): max T, min rho, max alpha_cv = kappa/(rho c_v),
     max alpha_cp, max sum_axes(|u_i|+c), max nu = mu/rho  ->  the three dt limits of the NEXT step and
     which one binds (checked against dt_next).
   Aborts on a non-finite dt/t (L018).  A wall budget (default 3.5 h of the 4 h slot) stops the loop
   cleanly so the post-steps still run; status is recorded (spec deviation only if it triggers).
2. steps.csv (all per-step rows) + output.log wall clock per step.
3. every h5 -> conservatives (5,N,N,N) float64 .npy via JAX-Fluids' OWN
   EquationManager.get_conservatives_from_primitives (interior only; h5 arrays are stored transposed),
   checked once against the manager's t=0 buffer; sidecar json per snapshot.
4. t_f: E1 wrapper f (term set C == this setup, limiters included) on the t~0.5 snapshot,
   1 warm-up + NTIMED timed calls (sec. 8.2).
Writes (layout v2, run root = ..): setup/run_meta.json, setup/conversion.json, tables/steps.csv,
tables/wall_steps.csv, tables/timing.json, snapshots/; JAX-Fluids h5 under output/ (save_path set here;
the case JSON keeps its historical save_path "./results_N" (old path, pre-2026-09-25)).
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

LANE = "Q10"
EXPECTED_S6 = {64: {"acoustic": 2.60e-3, "heat_cp": 8.48e-5, "viscous": 26.2},     # viscous: mu = 1e-6 (README)
               128: {"acoustic": 1.30e-3, "heat_cp": 2.12e-5, "viscous": 6.54}}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class WallBudget(Exception):
    pass


class StepRecorder(Callback):
    COLS = ("step", "t", "dt_used", "dt_next", "n_interp_lim", "n_flux_lim", "min_rho_stages",
            "min_p_stages", "max_T", "min_rho", "max_alpha_cv", "max_alpha_cp", "max_sum_uc", "max_nu",
            "dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp", "dtlim_heat_cv", "binding_next", "E_total")

    def __init__(self, reduce_fn, slices, consts, csv_path, wall_budget_s, every=200):
        self.rows, self.every, self.t_wall0, self.t_prev = [], every, None, 0.0
        self.reduce_fn, self.slices, self.c = reduce_fn, slices, consts
        self.csv_path, self.wall_budget_s = csv_path, wall_budget_s
        with open(csv_path, "w") as fh:
            fh.write(",".join(self.COLS) + "\n")
        self._buf = []

    def flush(self):
        if self._buf:
            with open(self.csv_path, "a") as fh:
                fh.writelines(self._buf)
            self._buf = []

    def after_step_end(self, jxf_buffers, callback_dict, **kw):
        tcv = jxf_buffers.time_control_variables
        step, t, dtn = int(tcv.simulation_step), float(tcv.physical_simulation_time), float(tcv.physical_timestep_size)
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
        self._buf.append(",".join(r if isinstance(r, str) else ("%d" % r if isinstance(r, int) else "%.17g" % r)
                                  for r in row) + "\n")
        if not np.isfinite(dtn) or not np.isfinite(t):          # NaN anywhere in the fields poisons the max -> dt
            self.flush()
            raise FloatingPointError(f"non-finite dt/t at step {step}: t={t} dt_next={dtn}")
        el = time.time() - self.t_wall0
        if step % self.every == 0 or step in (1, 2, 20):
            self.flush()
            bres = (etot - c["E0"] - c["P"] * t) / (c["P"] * t)
            print(f"== P2 step {step} t={t:.6f} dt_used={row[2]:.6e} "
                  f"dt_next={dtn:.6e} bind={binding} maxT={maxT:.4g} "
                  f"minrho={minrho:.4g} max_alpha_cv={a_cv:.4g} lim(i,f)=({ni},{nf}) "
                  f"E_budget_res/(Pt)={bres:.3e} wall={el:.1f}s", flush=True)
        if el > self.wall_budget_s:
            self.flush()
            raise WallBudget(f"wall budget {self.wall_budget_s}s reached at step {step}, t={t}")
        return jxf_buffers, callback_dict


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
    ap.add_argument("--tf-time", type=float, default=0.5)
    ap.add_argument("--wall-budget-s", type=float, default=12600.0)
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
    cv, cp = Rgas / (gamma - 1.0), gamma * Rgas / (gamma - 1.0)
    mu = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    kstr = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
    cf = case["forcings"]["custom_forcing"]
    m_src = re.fullmatch(r"lambda x, y, z, t: ([0-9.eE+-]+) \* jnp\.exp\(-\(\(x-0\.5\)\*\*2 \+ \(y-0\.5\)\*\*2 "
                         r"\+ \(z-0\.5\)\*\*2\) / ([0-9.eE+-]+)\)", cf["p"])
    assert m_src is not None, cf["p"]
    src_q0, src_two_s2 = float(m_src.group(1)), float(m_src.group(2))
    assert all(isinstance(cf[k], float) and cf[k] == 0.0 for k in ("rho", "u", "v", "w")), cf
    assert num["active_forcings"] == {"is_custom_forcing": True}, num.get("active_forcings")
    kappa0 = float(re.fullmatch(r"lambda T: ([0-9.eE+-]+) \* T\*\*3", kstr).group(1))
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = 1.0 / N
    print(f"== P2 {LANE} N={N} devices={jax.devices()} jax={jax.__version__} commit={commit}", flush=True)

    # ---- managers ------------------------------------------------------------------
    im = InputManager(case, num)
    init = InitializationManager(im)
    nhx, nhy, nhz = im.domain_information.domain_slices_conservatives
    ei = im.equation_information
    idr, idp, idv = ei.ids_mass, ei.ids_energy, list(ei.ids_velocity)

    def cons_E(prim):
        """interior total energy E = p/(gamma-1) + 0.5 rho |v|^2 from the primitive buffer (ideal gas)."""
        P = prim[..., nhx, nhy, nhz]
        return P[idp] / (gamma - 1.0) + 0.5 * P[idr] * sum(P[i]**2 for i in idv)

    @jax.jit
    def reduce_fn(prim, T):
        P = prim[..., nhx, nhy, nhz]; Ti = T[..., nhx, nhy, nhz]
        rho, p = P[idr], P[idp]
        c = jnp.sqrt(gamma * p / rho)
        kap = kappa0 * Ti**3
        suc = sum(jnp.abs(P[i]) + c for i in idv)
        Ei = cons_E(prim)
        return (jnp.max(Ti), jnp.min(rho), jnp.max(kap / (rho * cv)), jnp.max(kap / (rho * cp)),
                jnp.max(suc), jnp.max(mu / rho), jnp.sum(Ei) * dx**3)

    consts = {"CFL": CFL, "dx": dx}
    rec = StepRecorder(reduce_fn, (nhx, nhy, nhz), consts, os.path.join(tables_d, "steps.csv"), a.wall_budget_s)
    sm = SimulationManager(im, callbacks=[rec])
    jxf = init.initialization()
    mf = jxf.simulation_buffers.material_fields
    cons0 = np.asarray(mf.conservatives[..., nhx, nhy, nhz])
    # ---- the source: JAX-Fluids' own buffer at t=0 vs numpy of the same literal (independent, L008) ----------
    S0 = np.asarray(sm.forcings_computer.compute_custom_forcing(mf.primitives, 0.0))
    xc = [np.asarray(q).ravel() for q in im.domain_information.get_global_cell_centers()]
    Xc, Yc, Zc = np.meshgrid(*xc, indexing="ij")
    Q_np = src_q0 * np.exp(-((Xc - 0.5)**2 + (Yc - 0.5)**2 + (Zc - 0.5)**2) / src_two_s2)
    P_jf, P_np = float(S0[4].sum() * dx**3), float(Q_np.sum() * dx**3)
    P_cont = src_q0 * (2.0 * np.pi)**1.5 * (src_two_s2 / 2.0)**1.5
    src_info = {"Q0": src_q0, "two_s2": src_two_s2, "s": float(np.sqrt(src_two_s2 / 2.0)),
                "P_discrete_jaxfluids": P_jf, "P_discrete_numpy": P_np, "P_continuum_of_literal": P_cont,
                "P_target_10E0_over_tend": 10.0 * 1.975e-3 / 1.2,
                "max_abs_rho_u_v_w_slots": float(np.max(np.abs(S0[:4]))),
                "p_slot_vs_numpy_max_abs": float(np.max(np.abs(S0[4] - Q_np))), "S_E_max": float(S0[4].max())}
    assert S0.shape == (5, N, N, N) and src_info["max_abs_rho_u_v_w_slots"] == 0.0, src_info
    assert abs(P_jf / P_np - 1.0) < 1e-12 and src_info["p_slot_vs_numpy_max_abs"] < 1e-12, src_info
    E_total0 = float(cons0[4].sum() * dx**3)
    consts.update(E0=E_total0, P=P_jf)
    active_forcings = {k: v for k, v in im.numerical_setup.active_forcings._asdict().items()}
    print(f"== P2 SOURCE {json.dumps(src_info)}  active_forcings={active_forcings}  E_total(0)={E_total0:.17g}", flush=True)
    dt0 = float(jxf.time_control_variables.physical_timestep_size)
    r0 = [float(x) for x in reduce_fn(mf.primitives, mf.temperature)]
    lim0 = {"acoustic": CFL * dx / r0[4], "viscous": CFL * (3 / 14) * dx**2 / r0[5],
            "heat_cp": CFL * 0.1 * dx**2 / r0[3], "heat_cv": CFL * 0.1 * dx**2 / r0[2]}
    positivity = {k: v for k, v in im.numerical_setup.conservatives.positivity._asdict().items()}
    logging_setup = {k: v for k, v in im.numerical_setup.output.logging._asdict().items()}
    print(f"== P2 FIRST_DT {dt0:.6e}  limits(t=0) {json.dumps(lim0)}  expected(sec6) {json.dumps(EXPECTED_S6.get(N))}"
          f"  max_T={r0[0]:.10f} min_rho={r0[1]:.6f}", flush=True)
    print("== P2 positivity (knob):", positivity, " logging:", logging_setup, flush=True)
    meta = {"lane": LANE, "N": N, "case_json": case_json, "numerical_json": num_json,
            "case_sha256": sha(case_json), "num_sha256": sha(num_json), "commit": commit,
            "kappa": kstr, "kappa0": kappa0, "mu": mu, "gamma": gamma, "R": Rgas, "cv": cv, "cp": cp,
            "dt0": dt0, "limits_t0": lim0, "maxT_t0": r0[0], "positivity": positivity,
            "logging": logging_setup, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
            "source": src_info, "active_forcings": active_forcings, "E_total_t0": E_total0,
            "source_lambda": cf["p"]}
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1, default=str)

    rec.t_wall0 = time.time()
    status = "ok"
    try:
        sm.simulate(jxf)
    except FloatingPointError as e:
        status = f"aborted_nonfinite: {e}"
        print("== P2 ABORT", status, flush=True)
    except WallBudget as e:
        status = f"stopped_wall_budget: {e}"
        print("== P2 STOP", status, flush=True)
    rec.flush()
    wall_total = time.time() - rec.t_wall0
    h5_dir = sm.output_writer.save_path_domain
    case_dir = sm.output_writer.save_path_case
    meta.update(h5_dir=os.path.abspath(h5_dir), case_dir=os.path.abspath(case_dir), status=status,
                wall_simulate_s=wall_total, n_steps=len(rec.rows),
                t_final=rec.rows[-1][1] if rec.rows else 0.0)
    json.dump(meta, open(os.path.join(setup_d, "run_meta.json"), "w"), indent=1, default=str)

    # ---- wall clock per step (their log) -------------------------------------------------
    logs = glob.glob(os.path.join(case_dir, "output*.log"))
    walls = parse_wall(logs[0]) if logs else {}
    with open(os.path.join(tables_d, "wall_steps.csv"), "w") as f:
        f.write("step,wall_step_s\n")
        for s in sorted(walls):
            f.write(f"{s},{walls[s]:.10g}\n")
    wv = np.array([walls[s] for s, *_ in rec.rows if s in walls])
    wv10 = np.array([walls[s] for s, *_ in rec.rows if s in walls and s >= 10])
    print(f"== P2 simulate done status={status} steps={len(rec.rows)} t_end={meta['t_final']}"
          f" wall={wall_total:.1f}s wall/step(mean, step>=10)={wv10.mean() if wv10.size else float('nan'):.4e}", flush=True)
    if status.startswith("aborted"):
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
        if round(t, 12) in seen:                            # final forced output may duplicate the last one
            continue
        seen.add(round(t, 12))
        assert prim.shape == (5, N, N, N) and np.isfinite(prim).all(), path
        cons = np.asarray(to_cons(jnp.asarray(prim)), dtype=np.float64)
        assert cons.shape == (5, N, N, N) and cons.dtype == np.float64
        name = f"cons_t{t:.6f}"
        np.save(os.path.join(sdir, name + ".npy"), cons)
        side = {"t": t, "N": N, "lane": LANE, "kappa0": kappa0, "kappa": kstr, "mu": mu,
                "case_sha256": meta["case_sha256"], "commit": commit, "source_h5": os.path.basename(path),
                "layout": "(rho, rho u, rho v, rho w, E) x (x,y,z), interior only, float64",
                "converter": "jaxfluids EquationManager.get_conservatives_from_primitives (819edcd)"}
        if abs(t) < 1e-14:
            d = float(np.max(np.abs(cons - cons0)))
            side["check_vs_manager_buffer_t0_max_abs"] = d
            conv["check_t0_max_abs_diff_vs_manager_buffer"] = d
            print(f"== P2 conversion check t=0: max|cons(h5)-cons(buffer)| = {d:.3e}", flush=True)
        json.dump(side, open(os.path.join(sdir, name + ".json"), "w"), indent=1)
        conv["files"].append({"t": t, "npy": name + ".npy", "h5": os.path.basename(path)})
    json.dump(conv, open(os.path.join(setup_d, "conversion.json"), "w"), indent=1)

    # ---- t_f on the t~0.5 snapshot (E1 wrapper, term set C, limiters in the graph) -------------
    tsn = min(conv["files"], key=lambda r: abs(r["t"] - a.tf_time))
    u = jnp.asarray(np.load(os.path.join(sdir, tsn["npy"])))
    R = Residual(dict(case), make_numerical_setup(num, "C"))
    R.t = tsn["t"]
    ts_rows = [r for r in rec.rows if r[1] <= tsn["t"] + 1e-15]
    R.dt = float(ts_rows[-1][3]) if ts_rows else dt0            # dt the stepper would use from this state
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
              "wall_step_s_std_step_ge10": float(wv10.std()) if wv10.size else None,
              "wall_step_s_mean_all": float(wv.mean()) if wv.size else None,
              "n_wall_rows": int(wv.size), "wall_simulate_s": wall_total, "n_steps": len(rec.rows),
              "t_final": meta["t_final"], "status": status, "device": str(jax.devices()[0]),
              "t_f_excludes_source": True,
              "t_f_note": "E1 wrapper f passes no forcing_buffers: rhs without the (5,N^3) source add"}
    json.dump(timing, open(os.path.join(tables_d, "timing.json"), "w"), indent=1)
    print("== P2 timing", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()

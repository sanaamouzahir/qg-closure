"""P2 lane Q10_128 (lane Q10 = baseline C3_mu1em6 + sustained Gaussian heat source, rerun at 128^3 to t_end = 1.1),
production run with RESTART CHAINING (GPU).   python run_pilot.py --N 128 --wall-budget-s 19800

Copy of lane Q10's run_pilot.py (old path ../Q10/run_pilot.py, pre-2026-09-25) (source record, per-step E_total budget, t_f without the source add) with:
 (a) the HARDENED L018 guard of lane K0's run_pilot.py (old path ../K0/run_pilot.py, pre-2026-09-25): abort on non-finite OR non-positive dt, non-finite t, or any
     non-finite per-step reduction (K0 pre-flight 23692321: fields NaN while dt stayed finite, then dt = -0.0);
 (b) hard pre-long-run checks: P_discrete (JAX-Fluids buffer) == 1.6458342e-2 (rel 1e-7), first dt == the heat
     (c_p) limit on the fields (rel 1e-12) and == the sec.-6 formula value 2.1192763e-5 at 128^3 (rel 1e-4: T = 1
     in the formula vs the sampled max T),
     energy budget |E(t)-E(0)-P t|/(P t) < 1e-10 at global step 20 (else the segment aborts);
 (c) SEGMENTS.  One call = one segment.  State lives in <run>/setup/chain_state.json.  Segment 1 starts from the
     IC.  Segment k > 1 restarts with JAX-Fluids' own restart path (case "restart": {"is_restart": true,
     "file_path": <LAST h5 written, by its stored time>}; 819edcd material_fields_initializer.from_restart_file:
     primitives read from the h5, conservatives recomputed by get_conservatives_from_primitives, the physical time
     read from the h5 "time" dataset; simulation_step restarts at 0 -> global step = offset + local step).
     The restart case dict differs from case_Q10_<N>.json ONLY in the "restart" block (asserted; written to
     <run>/setup/seg<k>_case.json).  The custom-forcing lambda receives tcv.physical_simulation_time
     (forcing.py compute_forcings), i.e. the restored physical time, not 0.
     The stop guard (wall budget, or --stop-after-steps for the CPU restart test) runs in before_step_start, so
     the segment stops BEFORE integrating a step and every h5 already written is complete.
     Seam checks (k > 1), recorded in chain_state.json / run_meta.json:
       - restarted primitives (interior) vs the restart h5 primitives: max |diff| (must be exactly 0),
       - restarted time vs the h5 time vs the stitched steps.csv row at the seam (must be equal),
       - E_total(restarted state) vs the seam row E_total (exact), budget residual continuing across the seam,
       - dt of the first continuation step vs the seam row dt_next (their dt from the same state),
       - the source evaluated by JAX-Fluids at the restored time: P_discrete equal to segment 1's value.
     steps.csv / wall_steps.csv are STITCHED: every segment's own log (tables/steps_seg<k>.csv, global step
     numbers) is cut at the time of the next segment's restart h5 (rows after it were recomputed).
 (d) post-steps (h5 -> conservative .npy over ALL segment h5 directories, t_f, timing.json) run once the chain
     reaches t_end (status ok), in the same job or, if that job ran out of wall, in the next chained call.
 --stop-after-steps / --save-step / --run-root exist for the 32^3 CPU restart test only (restart_test.py);
 layout v2 (2026-09-25): the run root (default ..) holds setup/ (chain_state, run_meta, conversion,
 seg<k>_case.json), tables/ (steps, wall_steps, steps_seg<k>, timing), snapshots/, output/ (every segment's
 JAX-Fluids case folder + restart_forced_h5/); test roots live under ../preflight/<name>_N32/;
 --save-step adds "save_step" to the case in memory and is recorded.
"""
import argparse, copy, glob, hashlib, json, os, re, socket, sys, time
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

LANE = "Q10_128"
CASE_STEM = "Q10"                      # case files case_Q10_<N>.json (build_case.py LANE)
EXPECTED_S6 = {64: {"acoustic": 2.60e-3, "heat_cp": 8.48e-5, "viscous": 26.2},     # viscous: mu = 1e-6 (README)
               128: {"acoustic": 1.30e-3, "heat_cp": 2.12e-5, "viscous": 6.54}}
P_EXPECTED = 1.6458342e-2              # sum(Q dV) of the 8.36 literal, 32^3 = 64^3 = 128^3 (README)
TOL_P = 1e-7
TOL_BUDGET_STEP20 = 1e-10
COLS = ("step", "t", "dt_used", "dt_next", "n_interp_lim", "n_flux_lim", "min_rho_stages",
        "min_p_stages", "max_T", "min_rho", "max_alpha_cv", "max_alpha_cp", "max_sum_uc", "max_nu",
        "dtlim_acoustic", "dtlim_viscous", "dtlim_heat_cp", "dtlim_heat_cv", "binding_next", "E_total")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class StopSegment(Exception):
    pass


class BudgetFail(Exception):
    pass


def fmt(r):
    return r if isinstance(r, str) else ("%d" % r if isinstance(r, (int, np.integer)) else "%.17g" % r)


class StepRecorder(Callback):
    def __init__(self, reduce_fn, consts, csv_path, wall_budget_s, stop_after_steps, step_offset, t_start,
                 every=200):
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
        # L018 guard, hardened as lane K0's run_pilot.py (old path ../K0/run_pilot.py, pre-2026-09-25) (K0 pre-flight 23692321: fields NaN while dt stayed finite for
        # 3 steps and then became -0.0).  Require dt > 0, finite t and finite reductions.
        if not (np.isfinite(dtn) and dtn > 0.0 and np.isfinite(t) and all(np.isfinite(x) for x in red)):
            raise FloatingPointError(f"non-finite/non-positive dt or non-finite fields at step {step}: t={t} "
                                     f"dt_next={dtn} red={red}")
        bres = (etot - c["E0"] - c["P"] * t) / (c["P"] * t)
        if step == 20 and abs(bres) >= TOL_BUDGET_STEP20:
            raise BudgetFail(f"energy budget at step 20: |res|/(P t) = {abs(bres):.3e} >= {TOL_BUDGET_STEP20:g}")
        el = time.time() - self.t_wall0
        if step % self.every == 0 or step in (1, 2, 20) or len(self.rows) <= 2:
            print(f"== P2 step {step} t={t:.6f} dt_used={row[2]:.6e} "
                  f"dt_next={dtn:.6e} bind={binding} maxT={maxT:.4g} "
                  f"minrho={minrho:.4g} max_alpha_cv={a_cv:.4g} lim(i,f)=({ni},{nf}) "
                  f"E_budget_res/(Pt)={bres:.3e} wall={el:.1f}s", flush=True)
        return jxf_buffers, callback_dict


def parse_wall(log_path):
    """(local step -> WALL CLOCK TIMESTEP) from JAX-Fluids' output.log (logger.log_end_time_step)."""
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
    """rows of a steps csv as lists of python values (t etc. exact via %.17g round trip)."""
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
    """stitched steps.csv + wall_steps.csv from the segment logs; returns the stitched rows."""
    segs = state["segments"]
    rows, walls = [], {}
    for j, sg in enumerate(segs):
        srows = read_steps(os.path.join(rdir, "tables", f"steps_seg{sg['k']}.csv"))
        t_cut = segs[j + 1]["t_start"] if j + 1 < len(segs) else np.inf
        # keep rows up to the next restart point; drop anything already covered by earlier segments
        keep = [r for r in srows if r[1] <= t_cut and (not rows or r[1] > rows[-1][1])]
        if j + 1 < len(segs) and keep:
            assert keep[-1][1] == t_cut, f"seg {sg['k']}: last kept t {keep[-1][1]!r} != next restart t {t_cut!r}"
        if rows and keep:
            assert keep[0][0] == rows[-1][0] + 1, f"seg {sg['k']}: step gap {rows[-1][0]} -> {keep[0][0]}"
        rows += keep
        cd = sg.get("case_dir")
        logs = glob.glob(os.path.join(cd, "output*.log")) if cd else []
        if logs:
            kept_steps = {r[0] for r in keep}
            for ls, w in parse_wall(logs[0]).items():
                g = sg["step_offset"] + ls
                if g in kept_steps:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--ntimed", type=int, default=10)
    ap.add_argument("--tf-time", type=float, default=0.5)
    ap.add_argument("--wall-budget-s", type=float, default=19800.0)
    ap.add_argument("--run-root", default=None,
                    help="default .. = this run root; test runs only: e.g. ../preflight/rt_chain_N32")
    ap.add_argument("--stop-after-steps", type=int, default=None, help="restart test only")
    ap.add_argument("--save-step", type=int, default=None, help="restart test only (case general.save_step)")
    ap.add_argument("--no-post", action="store_true", help="restart test only")
    ap.add_argument("--force-post", action="store_true",
                    help="restart test only: run the post-steps on an incomplete chain (exercises conversion/t_f)")
    a = ap.parse_args()
    N = a.N
    case_json = os.path.join(RUN_ROOT, "setup", f"case_{CASE_STEM}_{N}.json")
    num_json = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
    case_base, num = json.load(open(case_json)), json.load(open(num_json))
    assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"
    rdir = RUN_ROOT if a.run_root is None else os.path.normpath(os.path.join(HERE, a.run_root))   # layout v2
    rname = os.path.relpath(rdir, HERE)
    m_run = re.match(r"N(\d+)_", os.path.basename(rdir))       # layout v2: one run folder per N
    assert m_run is None or int(m_run.group(1)) == N, f"--N {N} but run folder {rdir}"
    for s_ in ("setup", "tables", "snapshots", "output"):
        os.makedirs(os.path.join(rdir, s_), exist_ok=True)
    os.chdir(HERE)
    commit = open(os.path.join(HERE, "PROVENANCE.txt")).readline().split()[1]
    job = os.environ.get("SLURM_JOB_ID", "local")
    host = socket.gethostname()
    state_p = os.path.join(rdir, "setup", "chain_state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {"segments": [], "complete": False,
                                                                        "post_done": False, "aborted": False}

    def save_state():
        json.dump(state, open(state_p, "w"), indent=1, default=str)

    print(f"== P2 {LANE} N={N} job={job} host={host} devices={jax.devices()} jax={jax.__version__} commit={commit}",
          flush=True)
    if state["aborted"]:
        print("== P2 CHAIN previously ABORTED; nothing to do", flush=True); sys.exit(3)
    if state["segments"] and state["segments"][-1]["status"] == "running":
        state["segments"][-1]["status"] = "killed_no_record (job ended without a graceful stop)"
        save_state()
    if state["complete"] and state["post_done"] and not a.force_post:
        print("== P2 CHAIN complete and post-steps done; nothing to do", flush=True); sys.exit(0)

    base = copy.deepcopy(case_base)
    base["general"]["save_path"] = os.path.join(rdir, "output")   # layout v2: h5 -> <run root>/output (case file unchanged)
    if a.save_step is not None:
        base["general"]["save_step"] = int(a.save_step)
    eos = base["material_properties"]["equation_of_state"]
    gamma, Rgas = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    cv, cp = Rgas / (gamma - 1.0), gamma * Rgas / (gamma - 1.0)
    mu = float(base["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    kstr = base["material_properties"]["transport"]["thermal_conductivity"]["value"]
    cf = base["forcings"]["custom_forcing"]
    m_src = re.fullmatch(r"lambda x, y, z, t: ([0-9.eE+-]+) \* jnp\.exp\(-\(\(x-0\.5\)\*\*2 \+ \(y-0\.5\)\*\*2 "
                         r"\+ \(z-0\.5\)\*\*2\) / ([0-9.eE+-]+)\)", cf["p"])
    assert m_src is not None, cf["p"]
    src_q0, src_two_s2 = float(m_src.group(1)), float(m_src.group(2))
    assert all(isinstance(cf[k], float) and cf[k] == 0.0 for k in ("rho", "u", "v", "w")), cf
    assert num["active_forcings"] == {"is_custom_forcing": True}, num.get("active_forcings")
    kappa0 = float(re.fullmatch(r"lambda T: ([0-9.eE+-]+) \* T\*\*3", kstr).group(1))
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = 1.0 / N
    meta_p = os.path.join(rdir, "setup", "run_meta.json")

    # ---- segment case ------------------------------------------------------------------------------
    k = len(state["segments"]) + 1
    restart_file = None
    do_sim = not state["complete"] and not a.force_post
    if do_sim:
        if k == 1:
            case = base
        else:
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

    xc = [np.asarray(q).ravel() for q in im.domain_information.get_global_cell_centers()]
    Xc, Yc, Zc = np.meshgrid(*xc, indexing="ij")
    Q_np = src_q0 * np.exp(-((Xc - 0.5)**2 + (Yc - 0.5)**2 + (Zc - 0.5)**2) / src_two_s2)
    P_np = float(Q_np.sum() * dx**3)
    positivity = {kk: v for kk, v in im.numerical_setup.conservatives.positivity._asdict().items()}
    logging_setup = {kk: v for kk, v in im.numerical_setup.output.logging._asdict().items()}
    active_forcings = {kk: v for kk, v in im.numerical_setup.active_forcings._asdict().items()}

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
            sm_tmp = SimulationManager(im)
            S0 = np.asarray(sm_tmp.forcings_computer.compute_custom_forcing(mf.primitives, 0.0))
            P_jf = float(S0[4].sum() * dx**3)
            P_cont = src_q0 * (2.0 * np.pi)**1.5 * (src_two_s2 / 2.0)**1.5
            src_info = {"Q0": src_q0, "two_s2": src_two_s2, "s": float(np.sqrt(src_two_s2 / 2.0)),
                        "P_discrete_jaxfluids": P_jf, "P_discrete_numpy": P_np, "P_continuum_of_literal": P_cont,
                        "P_target_10E0_over_tend": 10.0 * 1.975e-3 / 1.2, "P_expected_lane_Q10": P_EXPECTED,
                        "max_abs_rho_u_v_w_slots": float(np.max(np.abs(S0[:4]))),
                        "p_slot_vs_numpy_max_abs": float(np.max(np.abs(S0[4] - Q_np))), "S_E_max": float(S0[4].max())}
            assert S0.shape == (5, N, N, N) and src_info["max_abs_rho_u_v_w_slots"] == 0.0, src_info
            assert abs(P_jf / P_np - 1.0) < 1e-12 and src_info["p_slot_vs_numpy_max_abs"] < 1e-12, src_info
            assert abs(P_jf / P_EXPECTED - 1.0) < TOL_P, f"P_discrete {P_jf!r} vs expected {P_EXPECTED}"
            E_total0 = float(cons0[4].sum() * dx**3)
            del sm_tmp
            lim0 = {"acoustic": CFL * dx / r0[4], "viscous": CFL * (3 / 14) * dx**2 / r0[5],
                    "heat_cp": CFL * 0.1 * dx**2 / r0[3], "heat_cv": CFL * 0.1 * dx**2 / r0[2]}
            formula_heat_cp = CFL * 0.1 * dx**2 / (kappa0 * 1.0**3 / (1.0 * cp))     # T = 1, rho = 1 (sec. 6)
            dt_checks = {"dt0": dt_start, "field_heat_cp": lim0["heat_cp"], "formula_heat_cp_T1_rho1": formula_heat_cp,
                         "rel_vs_field": abs(dt_start / lim0["heat_cp"] - 1.0),
                         "rel_vs_formula": abs(dt_start / formula_heat_cp - 1.0),
                         "binding": min({q: lim0[q] for q in ("acoustic", "viscous", "heat_cp")},
                                        key=lambda q: lim0[q])}
            assert dt_checks["binding"] == "heat_cp" and dt_checks["rel_vs_field"] < 1e-12, dt_checks
            # the formula uses T = 1; the sampled max T at the nearest cell centre is below 1 by the tanh tail
            # (32^3 pre-flight: rel 3.9e-6; C3_128: 2.119276e-5 vs 2.1192763e-5).  Exact field check is above.
            assert dt_checks["rel_vs_formula"] < 1e-4, dt_checks
            print(f"== P2 SOURCE {json.dumps(src_info)}  active_forcings={active_forcings}  E_total(0)={E_total0:.17g}",
                  flush=True)
            print(f"== P2 FIRST_DT {dt_start:.6e}  checks {json.dumps(dt_checks)}  limits(t=0) {json.dumps(lim0)}  "
                  f"expected(sec6) {json.dumps(EXPECTED_S6.get(N))}  max_T={r0[0]:.10f} min_rho={r0[1]:.6f}", flush=True)
            print("== P2 positivity (knob):", positivity, " logging:", logging_setup, flush=True)
            meta = {"lane": LANE, "N": N, "case_json": case_json, "numerical_json": num_json,
                    "case_sha256": sha(case_json), "num_sha256": sha(num_json), "commit": commit,
                    "kappa": kstr, "kappa0": kappa0, "mu": mu, "gamma": gamma, "R": Rgas, "cv": cv, "cp": cp,
                    "end_time": float(base["general"]["end_time"]),
                    "dt0": dt_start, "dt0_checks": dt_checks, "limits_t0": lim0, "maxT_t0": r0[0],
                    "positivity": positivity, "logging": logging_setup, "jax": jax.__version__,
                    "devices": [str(d) for d in jax.devices()], "source": src_info,
                    "active_forcings": active_forcings, "E_total_t0": E_total0, "source_lambda": cf["p"],
                    "case_overrides_test_only": ({"save_step": a.save_step, "save_path": os.path.join(rdir, "output")}
                                                 if a.save_step is not None else None),
                    "restart_chaining": "segments in chain_state.json; steps.csv stitched at each restart h5"}
            json.dump(meta, open(meta_p, "w"), indent=1, default=str)
        else:
            meta = json.load(open(meta_p))
            E_total0, P_jf = float(meta["E_total_t0"]), float(meta["source"]["P_discrete_jaxfluids"])
            stitched = read_steps(os.path.join(rdir, "tables", "steps.csv"))
            seam_rows = [r for r in stitched if r[1] == t_r]
            # the restart h5 time must be a step of the stitched log (or t = 0)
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
            sm_tmp = SimulationManager(im)
            S_r = np.asarray(sm_tmp.forcings_computer.compute_custom_forcing(mf.primitives, t_start))
            del sm_tmp
            seam = {"restart_file": os.path.abspath(restart_file), "t_h5": t_r, "t_restart": t_start,
                    "t_restart_equals_h5": t_start == t_r,
                    "t_seam_row": seam_row[1] if seam_row else 0.0,
                    "prim_max_abs_diff_vs_h5": float(np.max(np.abs(prim_rs - prim_h5))),
                    "prim_bitwise_equal": bool(np.array_equal(prim_rs, prim_h5)),
                    "T_max_abs_diff_vs_h5": (float(np.max(np.abs(T_rs - T_h5))) if T_h5 is not None else None),
                    "E_total_restart": r0[6], "E_total_seam_row": seam_row[19] if seam_row else E_total0,
                    "E_total_diff": r0[6] - (seam_row[19] if seam_row else E_total0),
                    "budget_res_rel_at_restart": ((r0[6] - E_total0 - P_jf * t_start) / (P_jf * t_start)
                                                  if t_start > 0 else 0.0),
                    "dt_restart": dt_start, "dt_next_seam_row": seam_row[3] if seam_row else None,
                    "dt_rel_diff": (abs(dt_start / seam_row[3] - 1.0) if seam_row else None),
                    "source_P_at_restored_t": float(S_r[4].sum() * dx**3),
                    "source_P_rel_vs_seg1": abs(float(S_r[4].sum() * dx**3) / P_jf - 1.0),
                    "source_time_argument": "tcv.physical_simulation_time (forcing.py compute_forcings) = t_restart",
                    "step_offset": step_offset}
            print(f"== P2 SEAM k={k} {json.dumps(seam, default=str)}", flush=True)
            assert seam["t_restart_equals_h5"] and seam["prim_bitwise_equal"], seam
            assert seam_row is None or seam["t_seam_row"] == t_r, seam
        consts.update(E0=E_total0, P=P_jf)
        seg = {"k": k, "job": job, "host": host, "status": "running", "t_start": t_start, "dt_start": dt_start,
               "step_offset": step_offset, "restart_file": os.path.abspath(restart_file) if restart_file else None,
               "seam_checks": seam, "wall_budget_s": a.wall_budget_s, "stop_after_steps": a.stop_after_steps,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        state["segments"].append(seg)
        save_state()
        rec = StepRecorder(reduce_fn, consts, os.path.join(rdir, "tables", f"steps_seg{k}.csv"),
                           a.wall_budget_s, a.stop_after_steps, step_offset, t_start)
        sm = SimulationManager(im, callbacks=[rec])

        def _on_first():                                    # folders exist after _initialize: record them now
            seg.update(h5_dir=os.path.abspath(sm.output_writer.save_path_domain),
                       case_dir=os.path.abspath(sm.output_writer.save_path_case))
            save_state()
        rec.on_first = _on_first
        rec.t_wall0 = time.time()
        status = "ok"
        try:
            sm.simulate(jxf)
        except FloatingPointError as e:
            status = f"aborted_nonfinite: {e}"
            print("== P2 ABORT", status, flush=True)
        except BudgetFail as e:
            status = f"aborted_budget: {e}"
            print("== P2 ABORT", status, flush=True)
        except StopSegment as e:
            status = f"stopped_segment: {e}"
            print("== P2 STOP", status, flush=True)
        rec.fh.close()
        wall_total = time.time() - rec.t_wall0
        seg.update(status=status, wall_simulate_s=wall_total, n_steps_segment=len(rec.rows),
                   t_last=rec.rows[-1][1] if rec.rows else t_start,
                   h5_dir=os.path.abspath(sm.output_writer.save_path_domain),
                   case_dir=os.path.abspath(sm.output_writer.save_path_case),
                   ended=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if k > 1 and rec.rows:
            r1 = rec.rows[0]
            seg["seam_checks"].update(
                first_row_dt_used=r1[2],
                first_dt_rel_vs_seam_dt_next=(abs(r1[2] / seam["dt_next_seam_row"] - 1.0)
                                              if seam.get("dt_next_seam_row") else None),
                first_row_budget_rel=(r1[19] - E_total0 - P_jf * r1[1]) / (P_jf * r1[1]),
                first_step_dE_minus_P_dt_rel=((r1[19] - seam["E_total_restart"]) - P_jf * r1[2]) / (P_jf * r1[2]))
            # the forced output JAX-Fluids writes at simulation start = the restarted buffer: bitwise vs the source h5
            fo = [f for f in glob.glob(os.path.join(seg["h5_dir"], "data_*.h5")) if h5_time(f) == t_start]
            if fo:
                _, pa = read_h5_prim(fo[0]); _, pb = read_h5_prim(restart_file)
                seg["seam_checks"]["forced_output_h5_bitwise_equal_restart_h5"] = bool(np.array_equal(pa, pb))
                seg["seam_checks"]["forced_output_h5"] = fo[0]
        if status.startswith("aborted"):
            state["aborted"] = True
        elif status == "ok":
            state["complete"] = True
        save_state()
        rows, walls = stitch(rdir, state)
        meta = json.load(open(meta_p))
        meta.update(status=("ok" if state["complete"] else status), n_steps=len(rows),
                    t_final=rows[-1][1] if rows else 0.0,
                    h5_dir=state["segments"][0]["h5_dir"], h5_dirs=[s_["h5_dir"] for s_ in state["segments"]],
                    case_dir=state["segments"][0]["case_dir"], segments=state["segments"],
                    wall_simulate_s=sum(s_.get("wall_simulate_s", 0.0) for s_ in state["segments"]))
        json.dump(meta, open(meta_p, "w"), indent=1, default=str)
        wv10 = np.array([w for s_, w in walls.items() if s_ >= 10])
        print(f"== P2 segment {k} done status={status} seg_steps={len(rec.rows)} stitched_steps={len(rows)} "
              f"t={meta['t_final']} wall={wall_total:.1f}s wall/step(mean, step>=10, stitched)="
              f"{wv10.mean() if wv10.size else float('nan'):.4e}", flush=True)
        if k > 1:
            print(f"== P2 SEAM_POST k={k} {json.dumps(seg['seam_checks'], default=str)}", flush=True)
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
    init0 = InitializationManager(InputManager(base, num))   # t=0 buffer for the conversion check (IC path)
    cons0 = np.asarray(init0.initialization().simulation_buffers.material_fields.conservatives[..., nhx, nhy, nhz])
    sdir = os.path.join(rdir, "snapshots")
    os.makedirs(sdir, exist_ok=True)
    em = im.equation_manager
    conv = {"files": [], "h5_dirs": meta.get("h5_dirs")}
    to_cons = jax.jit(em.get_conservatives_from_primitives)
    seen = set()
    for t, path in all_h5(rdir):
        if round(t, 12) in seen:                            # restart forced outputs / final forced output duplicate
            continue
        seen.add(round(t, 12))
        t_chk, prim = read_h5_prim(path)
        assert prim.shape == (5, N, N, N) and np.isfinite(prim).all(), path
        cons = np.asarray(to_cons(jnp.asarray(prim)), dtype=np.float64)
        assert cons.shape == (5, N, N, N) and cons.dtype == np.float64
        name = f"cons_t{t:.6f}"
        np.save(os.path.join(sdir, name + ".npy"), cons)
        side = {"t": t, "N": N, "lane": LANE, "kappa0": kappa0, "kappa": kstr, "mu": mu,
                "case_sha256": meta["case_sha256"], "commit": commit,
                "source_h5": os.path.relpath(path, rdir),
                "layout": "(rho, rho u, rho v, rho w, E) x (x,y,z), interior only, float64",
                "converter": "jaxfluids EquationManager.get_conservatives_from_primitives (819edcd)"}
        if abs(t) < 1e-14:
            d = float(np.max(np.abs(cons - cons0)))
            side["check_vs_manager_buffer_t0_max_abs"] = d
            conv["check_t0_max_abs_diff_vs_manager_buffer"] = d
            print(f"== P2 conversion check t=0: max|cons(h5)-cons(buffer)| = {d:.3e}", flush=True)
        json.dump(side, open(os.path.join(sdir, name + ".json"), "w"), indent=1)
        conv["files"].append({"t": t, "npy": name + ".npy", "h5": os.path.relpath(path, rdir)})
    json.dump(conv, open(os.path.join(rdir, "setup", "conversion.json"), "w"), indent=1)

    tsn = min(conv["files"], key=lambda r: abs(r["t"] - a.tf_time))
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
    segs_ = state["segments"]
    seg_walls = {}
    for j, s_ in enumerate(segs_):                          # segment j owns stitched steps (offset_j, offset_{j+1}]
        hi = segs_[j + 1]["step_offset"] if j + 1 < len(segs_) else np.inf
        w_ = [w for st, w in walls.items() if s_["step_offset"] < st <= hi and st >= 10]
        seg_walls[str(s_["k"])] = float(np.mean(w_)) if w_ else None
    timing = {"snapshot_t": tsn["t"], "dt_arg": R.dt, "f_finite": bool(np.isfinite(np.asarray(fu)).all()),
              "t_f_ms_mean": float(ts.mean()), "t_f_ms_std": float(ts.std(ddof=1)) if ts.size > 1 else None,
              "t_f_ms_min": float(ts.min()), "t_f_ms_raw": ts.tolist(), "warmup_incl_compile_s": t_c,
              "ntimed": a.ntimed, "t_f_job": job, "t_f_host": host,
              "wall_step_s_mean_step_ge10": float(wv10.mean()) if wv10.size else None,
              "wall_step_s_std_step_ge10": float(wv10.std()) if wv10.size else None,
              "wall_step_s_mean_all": float(wv.mean()) if wv.size else None,
              "wall_step_s_mean_per_segment": seg_walls,
              "n_wall_rows": int(wv.size), "wall_simulate_s": meta.get("wall_simulate_s"), "n_steps": len(rows),
              "t_final": meta["t_final"], "status": meta["status"], "device": str(jax.devices()[0]),
              "n_segments": len(state["segments"]),
              "t_f_excludes_source": True,
              "t_f_note": "E1 wrapper f passes no forcing_buffers: rhs without the (5,N^3) source add"}
    json.dump(timing, open(os.path.join(rdir, "tables", "timing.json"), "w"), indent=1)
    print("== P2 timing", json.dumps(timing), flush=True)
    state["post_done"] = True
    save_state()


if __name__ == "__main__":
    main()

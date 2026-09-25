"""P2 lane C03_mu1em6 (C03 with mu = 1.0e-6) production run (P2_SPEC.md sec. 7.2), GPU.

1. SimulationManager.simulate() on case_C03_mu1em6_<N>.json -> JAX-Fluids h5 every save_dt=0.05 plus
   output.log.  A stateful after_step_end callback (runs outside jit, simulation_manager.py:356)
   records per step: step, t (after the step), the dt USED by the step, the dt stored for the next
   step, the per-RK-stage positivity counters (interpolation + flux limiter; logging
   is_only_last_stage=false so all 3 stages are present) and the stage-min density / pressure
   (information.py:52-73), and a host wall clock between consecutive callbacks.  It raises on a
   non-finite dt (spec sec. 7.2; L018).  dt bookkeeping: JAX-Fluids computes dt from the post-step
   state for the NEXT step (simulation_manager.py:611-628; P1 10k0 job 23679883), so the dt used by
   step k is the value stored after step k-1, and step 1 uses the dt computed at initialisation.
   The step log is written even if the run aborts.
2. <run>/tables/step_log.csv (float64 t/dt from the callback; their WALL CLOCK TIMESTEP from
   output.log joined by step number).
3. every h5 -> conservatives (5,N,N,N) float64 .npy via JAX-Fluids' OWN
   EquationManager.get_conservatives_from_primitives (h5 buffers are stored transposed by
   hdf5_writer, buffer.T, and are transposed back), checked once against the manager's t=0 buffer;
   sidecar json per snapshot.
4. t_f: E1 wrapper f (term set C == this numerical setup, asserted) on the t~0.5 snapshot,
   1 warm-up (compile, reported separately) + NTIMED timed calls, block_until_ready.
Writes <run>/tables/run_summary.json (layout v2; snapshots -> <run>/snapshots/, h5 -> <run>/output/).  Diagnostics (sec. 8) run after this, from the slurm job.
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
sys.path.insert(0, E1_CODE)  # read-only
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402

LANE = "C03_mu1em6"
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--tf-time", type=float, default=0.5)
ap.add_argument("--ntimed", type=int, default=10)
a = ap.parse_args()
N = a.n
case_path = os.path.join(RUN_ROOT, "setup", f"case_{LANE}_{N}.json")
num_path = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
case = json.load(open(case_path)); num = json.load(open(num_path))
assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"
assert num["output"]["logging"]["is_only_last_stage"] is False
OUT = RUN_ROOT                                   # layout v2: the run root (old path <lane>/results_<N>, pre-2026-09-25)
m_run = re.match(r"N(\d+)_", os.path.basename(OUT))
assert m_run is None or int(m_run.group(1)) == N, f"--n {N} but run folder {OUT}"
TABLES, SNAPS = os.path.join(OUT, "tables"), os.path.join(OUT, "snapshots")
for _d in (TABLES, SNAPS):
    os.makedirs(_d, exist_ok=True)
case["general"]["save_path"] = os.path.join(OUT, "output")   # h5 -> <run>/output (case file unchanged)
kstr = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
KAPPA0 = float(re.fullmatch(r"lambda T: ([0-9.eE+-]+) \* T\*\*3", kstr).group(1))
CASE_SHA = hashlib.sha256(open(case_path, "rb").read()).hexdigest()
COMMIT = "unknown"
for line in open(os.path.join(HERE, "PROVENANCE.txt")):
    if line.startswith("LOCAL_GIT_COMMIT"):
        COMMIT = line.split()[1]
summary = {"N": N, "lane": LANE, "kappa0": KAPPA0, "case_sha256": CASE_SHA, "commit": COMMIT,
           "positivity_block": num["conservatives"]["positivity"],
           "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
print("== run_pilot", summary, flush=True)


def _f(x):
    return float("nan") if x is None else float(np.asarray(x))


class StepLogger(Callback):
    """Stateful after_step_end logger (host side)."""

    def __init__(self, dt_init):
        self.rows = []
        self.dt_prev = dt_init          # dt used by the next step
        self.t_last = time.perf_counter()

    def after_step_end(self, jxf_buffers, callback_dict, **kwargs):
        tcv = jxf_buffers.time_control_variables
        dt_next = float(tcv.physical_timestep_size)
        t = float(tcv.physical_simulation_time)
        step = int(tcv.simulation_step)
        stages = jxf_buffers.step_information.positivity or ()
        ip = [_f(s.positivity_counter.interpolation_limiter) for s in stages]
        fl = [_f(s.positivity_counter.flux_limiter) for s in stages]
        mr = [_f(s.min_density) for s in stages]
        mp = [_f(s.min_pressure) for s in stages]
        now = time.perf_counter()
        self.rows.append((step, t, self.dt_prev, dt_next, len(stages), float(np.sum(ip)), float(np.sum(fl)),
                          float(np.min(mr)) if mr else float("nan"), float(np.min(mp)) if mp else float("nan"),
                          now - self.t_last))
        self.t_last = now
        if not (np.isfinite(dt_next) and np.isfinite(t)):
            raise FloatingPointError(f"non-finite dt/t after step {step}: t={t} dt_next={dt_next}")
        self.dt_prev = dt_next
        return jxf_buffers, callback_dict


def write_step_log(rows, wall_their):
    with open(os.path.join(TABLES, "step_log.csv"), "w") as fh:
        fh.write("step,t,dt,dt_next,n_stages,interp_limiter_count,flux_limiter_count,"
                 "min_density_stages,min_pressure_stages,wall_host_s,wall_their_s\n")
        for r in rows:
            fh.write("%d,%.17e,%.17e,%.17e,%d,%.0f,%.0f,%.17e,%.17e,%.6e,%s\n"
                     % (r + (wall_their.get(r[0], "nan"),)))


# ---------------- 1. simulate --------------------------------------------------------------
im = InputManager(case, num)
init = InitializationManager(im)
jxf = init.initialization()
DT_INIT = float(jxf.time_control_variables.physical_timestep_size)   # exact dt of step 1
logger_cb = StepLogger(DT_INIT)
sm = SimulationManager(im, callbacks=[logger_cb])
nhx, nhy, nhz = sm.domain_information.domain_slices_conservatives
cons0_mgr = np.asarray(jxf.simulation_buffers.material_fields.conservatives[..., nhx, nhy, nhz])
np.save(os.path.join(RUN_ROOT, "setup", "cons_t0_manager_buffer.npy"), cons0_mgr)  # t=0 reference, not a snapshot (no sidecar): setup/
summary["dt_init_exact"] = DT_INIT
print("== dt used by step 1 (exact, from initialisation):", DT_INIT, flush=True)
t0 = time.perf_counter()
status = "ok"
try:
    sm.simulate(jxf)
except Exception as e:                      # keep the log of an aborted run, then fail the job
    status = f"ABORTED {type(e).__name__}: {e}"
summary["simulate_wall_s"] = time.perf_counter() - t0
summary["status"] = status
case_dir = sm.output_writer.save_path_case
summary["case_dir"] = case_dir

# ---------------- 2. step log --------------------------------------------------------------
wall_their, cur = {}, {}
pat = {"step": r"CURRENT STEP\s+=\s+(\S+)", "wall": r"WALL CLOCK TIMESTEP\s+=\s+(\S+)"}
try:
    for line in open(os.path.join(case_dir, "output.log")):
        for k, p in pat.items():
            m = re.search(p, line)
            if m:
                cur[k] = m.group(1)
        if len(cur) == 2:
            wall_their[int(cur["step"])] = cur["wall"]
            cur = {}
except OSError as e:
    summary["output_log_error"] = str(e)
rows = logger_cb.rows
write_step_log(rows, wall_their)
print("== simulate %s in %.1f s, %d steps -> %s" % (status, summary["simulate_wall_s"], len(rows), case_dir), flush=True)
if status != "ok":
    json.dump(summary, open(os.path.join(TABLES, "run_summary.json"), "w"), indent=1, default=str)
    sys.exit(2)
W = np.array([float(wall_their.get(r[0], "nan")) for r in rows]); DT = np.array([r[2] for r in rows])
WH = np.array([r[9] for r in rows])
summary.update({"n_steps": len(rows), "t_final": rows[-1][1], "dt_first": rows[0][2],
                "dt_min": float(DT.min()), "dt_max": float(DT.max()),
                "wall_step_their_mean_excl_first2_s": float(np.nanmean(W[2:])),
                "wall_step_their_std_excl_first2_s": float(np.nanstd(W[2:])),
                "wall_step_host_mean_excl_first2_s": float(np.mean(WH[2:])),
                "wall_step_first_s": float(W[0]),
                "interp_limiter_total": float(sum(r[5] for r in rows)),
                "flux_limiter_total": float(sum(r[6] for r in rows)),
                "min_density_stages": float(min(r[7] for r in rows)),
                "min_pressure_stages": float(min(r[8] for r in rows))})
print("== steps", len(rows), "dt_first", summary["dt_first"], "limiters interp/flux",
      summary["interp_limiter_total"], summary["flux_limiter_total"], flush=True)

# ---------------- 3. h5 -> conservatives ----------------------------------------------------
em = sm.equation_manager
ei = sm.equation_information
snapdir = SNAPS; os.makedirs(snapdir, exist_ok=True)
h5s = []
for f in glob.glob(os.path.join(case_dir, "domain", "data_*.h5")):
    with h5py.File(f, "r") as h:
        h5s.append((float(h["time"][()]), f))
h5s = sorted(dict((round(t, 12), (t, f)) for t, f in h5s).values())   # dedupe final duplicate
conv = em.get_conservatives_from_primitives
snap_times = []
for i, (t, f) in enumerate(h5s):
    with h5py.File(f, "r") as h:
        rho = h["primitives/density"][()].T
        vel = h["primitives/velocity"][()].T          # (3,Nx,Ny,Nz)
        p = h["primitives/pressure"][()].T
    prim = np.zeros((5, N, N, N))
    prim[ei.ids_mass] = rho
    for j, iv in enumerate(ei.ids_velocity):
        prim[iv] = vel[j]
    prim[ei.ids_energy] = p
    cons = np.asarray(conv(jnp.asarray(prim)), dtype=np.float64)
    assert cons.shape == (5, N, N, N), cons.shape
    if i == 0:
        assert abs(t) < 1e-14, t
        summary["conv_check_t0_maxabs_vs_manager_buffer"] = float(np.max(np.abs(cons - cons0_mgr)))
        print("== conversion check t=0 max|diff| =", summary["conv_check_t0_maxabs_vs_manager_buffer"], flush=True)
    name = "cons_%02d_t%.6f" % (i, t)
    np.save(os.path.join(snapdir, name + ".npy"), cons)
    json.dump({"t": t, "N": N, "lane": LANE, "kappa0": KAPPA0, "case_sha256": CASE_SHA, "commit": COMMIT,
               "layout": "(5,N,N,N) x,y,z; rows rho, rho*u, rho*v, rho*w, E; interior, no halos",
               "source_h5": os.path.basename(f), "finite": bool(np.isfinite(cons).all())},
              open(os.path.join(snapdir, name + ".json"), "w"), indent=1)
    snap_times.append(t)
summary["n_snapshots"] = len(snap_times); summary["snapshot_times"] = snap_times

# ---------------- 4. t_f on the t~0.5 snapshot ----------------------------------------------
i1 = int(np.argmin(np.abs(np.array(snap_times) - a.tf_time)))
u1 = jnp.asarray(np.load(os.path.join(snapdir, "cons_%02d_t%.6f.npy" % (i1, snap_times[i1]))))
R = Residual(case, num)
R.t = snap_times[i1]
R.dt = float(DT[min(np.searchsorted([r[1] for r in rows], R.t), len(rows) - 1)])
fj = jax.jit(R.f)
tc = time.perf_counter(); fu = jax.block_until_ready(fj(u1)); comp = time.perf_counter() - tc
ms = []
for _ in range(a.ntimed):
    tc = time.perf_counter(); jax.block_until_ready(fj(u1)); ms.append((time.perf_counter() - tc) * 1e3)
summary["t_f"] = {"t_snapshot": R.t, "dt_arg": R.dt, "warmup_incl_compile_s": comp,
                  "mean_ms": float(np.mean(ms)), "std_ms": float(np.std(ms)),
                  "min_ms": float(np.min(ms)), "raw_ms": ms, "f_finite": bool(np.isfinite(np.asarray(fu)).all())}
summary["t_f_over_wall_step"] = summary["t_f"]["mean_ms"] / 1e3 / summary["wall_step_their_mean_excl_first2_s"]
print("== t_f", summary["t_f"], flush=True)
json.dump(summary, open(os.path.join(TABLES, "run_summary.json"), "w"), indent=1, default=str)
print("wrote", os.path.join(TABLES, "run_summary.json"))

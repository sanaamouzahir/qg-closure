"""P1 lane 10k0 production run (P1_SPEC.md sec. 7), GPU.

1. SimulationManager.simulate() on case_10k0_<N>.json -> JAX-Fluids h5 every save_dt=0.1 plus
   output.log (their per-step CURRENT DT / WALL CLOCK TIMESTEP lines, logging frequency 1 =
   the reader default).  The t=0 conservative buffer of the manager is saved before simulate.
2. output.log -> <run>/tables/step_log.csv (step, t, dt, wall_step_s).
3. every h5 -> conservatives (5,N,N,N) float64 .npy via JAX-Fluids' OWN
   EquationManager.get_conservatives_from_primitives (interior only; h5 buffers are stored
   transposed by hdf5_writer, buffer.T, so they are transposed back), checked once against the
   manager's t=0 buffer; sidecar json per snapshot.
4. t_f: E1 wrapper f (term set C == this numerical setup, asserted) on the t~1.0 snapshot,
   1 warm-up (compile, reported separately) + NTIMED timed calls, block_until_ready.
Writes <run>/tables/run_summary.json (layout v2; snapshots -> <run>/snapshots/, h5 -> <run>/output/).  Diagnostics (sec. 8) run after this, from the slurm job.
"""
import argparse, glob, hashlib, json, os, re, sys, time
import numpy as np
import h5py
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jaxfluids import InputManager, InitializationManager, SimulationManager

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

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--tf-time", type=float, default=1.0)
ap.add_argument("--ntimed", type=int, default=10)
a = ap.parse_args()
N = a.n
case_path = os.path.join(RUN_ROOT, "setup", f"case_10k0_{N}.json")
num_path = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
case = json.load(open(case_path)); num = json.load(open(num_path))
assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"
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
summary = {"N": N, "kappa0": KAPPA0, "case_sha256": CASE_SHA, "commit": COMMIT,
           "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
print("== run_pilot", summary, flush=True)

# ---------------- 1. simulate --------------------------------------------------------------
im = InputManager(case, num)
init = InitializationManager(im)
sm = SimulationManager(im)
jxf = init.initialization()
nhx, nhy, nhz = sm.domain_information.domain_slices_conservatives
cons0_mgr = np.asarray(jxf.simulation_buffers.material_fields.conservatives[..., nhx, nhy, nhz])
np.save(os.path.join(RUN_ROOT, "setup", "cons_t0_manager_buffer.npy"), cons0_mgr)  # t=0 reference, not a snapshot (no sidecar): setup/
DT_INIT = float(jxf.time_control_variables.physical_timestep_size)   # exact dt of step 1
summary["dt_init_exact"] = DT_INIT
print("== dt used by step 1 (exact, from initialisation):", DT_INIT, flush=True)
t0 = time.perf_counter()
sm.simulate(jxf)
summary["simulate_wall_s"] = time.perf_counter() - t0
case_dir = sm.output_writer.save_path_case
summary["case_dir"] = case_dir
print("== simulate done in %.1f s -> %s" % (summary["simulate_wall_s"], case_dir), flush=True)

# ---------------- 2. step log --------------------------------------------------------------
rows, cur = [], {}
pat = {"t": r"CURRENT TIME\s+=\s+(\S+)", "dt": r"CURRENT DT\s+=\s+(\S+)",
       "step": r"CURRENT STEP\s+=\s+(\S+)", "wall": r"WALL CLOCK TIMESTEP\s+=\s+(\S+)"}
for line in open(os.path.join(case_dir, "output.log")):
    for k, p in pat.items():
        m = re.search(p, line)
        if m:
            cur[k] = m.group(1)
    if "wall" in cur and len(cur) == 4:
        rows.append((int(cur["step"]), float(cur["t"]), float(cur["dt"]), float(cur["wall"])))
        cur = {}
# The logged "CURRENT DT" after step k is the dt computed from the state AFTER step k, i.e. the
# dt step k+1 will use (simulation_manager.py:611-628 at 819edcd: compute_time_step_size runs
# after the RK stages).  Step 1 uses the dt computed at initialisation.  Verified in pre-flight
# job 23679883 (check0 least-squares dt == dt stored before the step, rel 2.5e-16).
# step_log.csv: dt = dt USED by that step, dt_next = the logged value.
rows = [(s, t, (DT_INIT if i == 0 else rows[i - 1][2]), dtn, w)
        for i, (s, t, dtn, w) in enumerate(rows)]
with open(os.path.join(TABLES, "step_log.csv"), "w") as fh:
    fh.write("step,t,dt,dt_next,wall_step_s\n")
    for r in rows:
        fh.write("%d,%.12e,%.12e,%.12e,%.6e\n" % r)
W = np.array([r[4] for r in rows]); DT = np.array([r[2] for r in rows])
summary.update({"n_steps": len(rows), "t_final": rows[-1][1] if rows else None,
                "dt_first": rows[0][2] if rows else None,
                "dt_min": float(DT.min()), "dt_max": float(DT.max()),
                "wall_step_mean_all_s": float(W.mean()),
                "wall_step_mean_excl_first2_s": float(W[2:].mean()),
                "wall_step_std_excl_first2_s": float(W[2:].std()),
                "wall_step_first_s": float(W[0])})
print("== steps", len(rows), "dt_first", summary["dt_first"], flush=True)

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
    json.dump({"t": t, "N": N, "kappa0": KAPPA0, "case_sha256": CASE_SHA, "commit": COMMIT,
               "layout": "(5,N,N,N) x,y,z; rows rho, rho*u, rho*v, rho*w, E; interior, no halos",
               "source_h5": os.path.basename(f), "finite": bool(np.isfinite(cons).all())},
              open(os.path.join(snapdir, name + ".json"), "w"), indent=1)
    snap_times.append(t)
summary["n_snapshots"] = len(snap_times); summary["snapshot_times"] = snap_times

# ---------------- 4. t_f on the t~1.0 snapshot ----------------------------------------------
i1 = int(np.argmin(np.abs(np.array(snap_times) - a.tf_time)))
u1 = jnp.asarray(np.load(os.path.join(snapdir, "cons_%02d_t%.6f.npy" % (i1, snap_times[i1]))))
R = Residual(case, num)
R.t = snap_times[i1]
R.dt = float(DT[np.searchsorted([r[1] for r in rows], R.t)])
fj = jax.jit(R.f)
tc = time.perf_counter(); fu = jax.block_until_ready(fj(u1)); comp = time.perf_counter() - tc
ms = []
for _ in range(a.ntimed):
    tc = time.perf_counter(); jax.block_until_ready(fj(u1)); ms.append((time.perf_counter() - tc) * 1e3)
summary["t_f"] = {"t_snapshot": R.t, "dt_arg": R.dt, "warmup_incl_compile_s": comp,
                  "mean_ms": float(np.mean(ms)), "std_ms": float(np.std(ms)),
                  "min_ms": float(np.min(ms)), "raw_ms": ms, "f_finite": bool(np.isfinite(np.asarray(fu)).all())}
summary["t_f_over_wall_step"] = summary["t_f"]["mean_ms"] / 1e3 / summary["wall_step_mean_excl_first2_s"]
print("== t_f", summary["t_f"], flush=True)
json.dump(summary, open(os.path.join(TABLES, "run_summary.json"), "w"), indent=1, default=str)
print("wrote", os.path.join(TABLES, "run_summary.json"))

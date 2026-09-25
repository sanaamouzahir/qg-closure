"""P1 lane 10k0 pre-flight (P1_SPEC.md sec. 6), CPU, 32^3.  Writes <run>/preflight/N32/tables/preflight.json (layout v2).

a. IC through JAX-Fluids' own InitializationManager (via the E1 Residual, which builds it):
   rho*T == 1, min rho, max T, p uniform, u=v=w=0.  Independent check (L008): the JAX-Fluids IC
   (their eval of the case lambda, jnp) vs a numpy evaluation of the spec's T(x) on the cell
   centres the domain reports -- two different code paths.  The spec tolerances on min rho /
   max T (1e-6 / 1e-3) assume a cell centre AT a spot centre; the grid-sampled analytic values
   are computed here and reported alongside, so any deviation is attributable.
b. max|T-1| on the six boundary cell layers.
c. dt of the first step as picked by their stepper (Residual.advance(1) reads
   time_control_variables.physical_timestep_size) vs the sec.-5 formula evaluated in numpy on
   the actual IC fields: acoustic, viscous, heat with c_p (their routine) and heat with c_v.
   kappa(T) from their material manager vs 4.5e-6*T^3 in numpy (exercises the CUSTOM path).
d. 20 RK3 steps (19 after the first): finiteness, mass/momentum/energy relative change.
e. E1 check 0 on the post-20-step state: one EULER step of the SimulationManager == u + dt f(u)
   (dt by least squares, as audit_jet.py); one jax.jvp of f in direction f(u) is finite.
"""
import json, os, sys, time, traceback
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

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
E1 = E1_CODE
sys.path.insert(0, E1)                      # read-only import (spec sec. 6e / 10)
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402

N = 32
NSTEPS = 20
OUT = os.path.join(RUN_ROOT, "preflight", f"N{N}")          # layout v2 (old path <lane>/results_32_preflight, pre-2026-09-25)
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
case = json.load(open(os.path.join(RUN_ROOT, "setup", f"case_10k0_{N}.json")))
case["general"]["save_path"] = os.path.join(OUT, "output")
num = json.load(open(os.path.join(RUN_ROOT, "setup", "numerical_setup.json")))
assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"

# parameters from the artifacts (L011)
eos = case["material_properties"]["equation_of_state"]
GAMMA, RGAS = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
CV = RGAS / (GAMMA - 1.0); CP = GAMMA * CV
MU = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
kstr = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
KAPPA0 = float(kstr.split(":")[1].split("*")[0])
assert kstr == f"lambda T: {kstr.split(':')[1].split('*')[0].strip()} * T**3", kstr
CFL = float(num["conservatives"]["time_integration"]["CFL"])
DX = 1.0 / N
CENTRES = [(0.30, 0.30, 0.30), (0.70, 0.50, 0.40), (0.40, 0.70, 0.70)]

out = {"N": N, "kappa0": KAPPA0, "mu": MU, "gamma": GAMMA, "R": RGAS, "cp": CP, "cv": CV,
       "CFL": CFL, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
verdicts = {}


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def limits(rho, u, v, w, p, T):
    """sec. 5 formula in numpy (independent of time_step_size.py); each includes CFL."""
    c = np.sqrt(GAMMA * p / rho)
    kap = KAPPA0 * T**3
    return {"dt_acoustic": CFL * DX / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3.0 * c),
            "dt_viscous": CFL * (3.0 / 14.0) * DX**2 / np.max(MU / rho),
            "dt_heat_cp": CFL * 0.1 * DX**2 / np.max(kap / (rho * CP)),
            "dt_heat_cv": CFL * 0.1 * DX**2 / np.max(kap / (rho * CV))}


def fields(R):
    mf = R.jxf.simulation_buffers.material_fields
    ei = R.sm.equation_information
    P = np.asarray(R.interior(mf.primitives))
    rho = P[ei.ids_mass]; u, v, w = (P[i] for i in ei.ids_velocity); p = P[ei.ids_energy]
    return rho, u, v, w, p


def totals(cons):
    c = np.asarray(cons)
    return {"mass": float(c[0].sum() * DX**3), "mom": [float(c[i].sum() * DX**3) for i in (1, 2, 3)],
            "energy": float(c[4].sum() * DX**3)}


t0 = time.perf_counter()
R = Residual(case, num)
out["build_s"] = time.perf_counter() - t0

# ---------------- (a) IC -----------------------------------------------------------------
rho, u, v, w, p = fields(R)
T = p / (rho * RGAS)
Tbuf = np.asarray(R.interior(R.jxf.simulation_buffers.material_fields.temperature)) \
    if R.jxf.simulation_buffers.material_fields.temperature is not None else None
xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
assert all(len(a) == N for a in xc), [a.shape for a in xc]
X, Y, Z = np.meshgrid(*xc, indexing="ij")
T_ana = 1.0 + 9.0 * sum(np.exp(-((X - a)**2 + (Y - b)**2 + (Z - c)**2) / 0.0128) for a, b, c in CENTRES)
a_ = {"max_abs_rhoT_minus_1": float(np.max(np.abs(rho * T - 1.0))),
      "min_rho": float(rho.min()), "max_T": float(T.max()),
      "max_abs_p_minus_0.6": float(np.max(np.abs(p - 0.6))),
      "max_abs_uvw": float(max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max())),
      "T_temperature_buffer_vs_p_over_rhoR_maxabs": None if Tbuf is None else float(np.max(np.abs(Tbuf - T))),
      "T_vs_numpy_analytic_max_rel": float(np.max(np.abs(T - T_ana) / T_ana)),
      "cell_centre_first": float(xc[0][0]), "cell_centre_spacing": float(xc[0][1] - xc[0][0]),
      "grid_sampled_expected_max_T": float(T_ana.max()),
      "grid_sampled_expected_min_rho": float(1.0 / T_ana.max())}
out["a_ic"] = a_
verdicts["a_rhoT"] = a_["max_abs_rhoT_minus_1"] < 1e-12
verdicts["a_p_uniform"] = a_["max_abs_p_minus_0.6"] < 1e-14
verdicts["a_uvw_zero"] = a_["max_abs_uvw"] == 0.0
verdicts["a_vs_analytic_1e-12"] = a_["T_vs_numpy_analytic_max_rel"] < 1e-12
verdicts["a_min_rho_spec_tol(0.1+-1e-6)"] = abs(a_["min_rho"] - 0.1) <= 1e-6
verdicts["a_max_T_spec_tol(10+-1e-3)"] = abs(a_["max_T"] - 10.0) <= 1e-3
verdicts["a_min_rho_eq_grid_sampled(1e-12)"] = abs(a_["min_rho"] - a_["grid_sampled_expected_min_rho"]) < 1e-12
verdicts["a_max_T_eq_grid_sampled(1e-12)"] = abs(a_["max_T"] - a_["grid_sampled_expected_max_T"]) < 1e-11
print("[a]", a_, flush=True)

# ---------------- (b) face tail ----------------------------------------------------------
faces = np.concatenate([T[0].ravel(), T[-1].ravel(), T[:, 0].ravel(), T[:, -1].ravel(),
                        T[:, :, 0].ravel(), T[:, :, -1].ravel()])
out["b_face_max_abs_T_minus_1"] = float(np.max(np.abs(faces - 1.0)))
out["b_spec_value_on_face_plane"] = 9.0 * float(np.exp(-0.3**2 / 0.0128))
print("[b] face max|T-1| =", out["b_face_max_abs_T_minus_1"], flush=True)

# ---------------- (c) first dt ------------------------------------------------------------
kap_jf = np.asarray(R.mm.get_thermal_conductivity(jnp.asarray(T), None))
out["c_kappa_custom_vs_numpy_max_rel"] = float(np.max(np.abs(kap_jf - KAPPA0 * T**3) / (KAPPA0 * T**3)))
cp_jf = float(np.asarray(R.mm.get_specific_heat_capacity(jnp.asarray(T), None)).ravel()[0])
out["c_their_cp"] = cp_jf
lim0 = {k: float(v) for k, v in limits(rho, u, v, w, p, T).items()}
cons0 = np.asarray(R.state()); tot0 = totals(cons0)
# JAX-Fluids computes dt AFTER the RK stages from the NEW state and stores it for the NEXT step
# (simulation_manager.py:611-628 at 819edcd); the first step uses the dt computed at
# initialisation (time_control_initializer.py:55).  Verified by job 23679883: check0's
# least-squares dt equalled the dt stored BEFORE the Euler step to 2.5e-16.
dt_init = R.dt                               # = jxf.time_control_variables.physical_timestep_size at init
formula_min = min(lim0["dt_acoustic"], lim0["dt_viscous"], lim0["dt_heat_cp"])
R.advance(1)
dt_stored1 = R.dt                            # computed from the state after step 1 (used by step 2)
lim1 = {k: float(v) for k, v in limits(*fields(R), fields(R)[4] / (fields(R)[0] * RGAS)).items()}
formula_min1 = min(lim1["dt_acoustic"], lim1["dt_viscous"], lim1["dt_heat_cp"])
out["c_first_step"] = {"their_dt_used_by_step1": dt_init, **lim0,
                       "formula_min_(acoustic,viscous,heat_cp)": formula_min,
                       "rel_their_vs_formula": abs(dt_init - formula_min) / formula_min,
                       "binding": min(("acoustic", lim0["dt_acoustic"]), ("viscous", lim0["dt_viscous"]),
                                      ("heat_cp", lim0["dt_heat_cp"]), key=lambda z: z[1])[0],
                       "ratio_acoustic_over_heat_cp": lim0["dt_acoustic"] / lim0["dt_heat_cp"],
                       "after_step1": {"their_stored_dt": dt_stored1, **lim1,
                                       "rel_their_vs_formula": abs(dt_stored1 - formula_min1) / formula_min1}}
dt1 = dt_init
verdicts["c_their_dt_eq_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_formula"] < 1e-10
verdicts["c_after_step1_dt_eq_formula(1e-10)"] = out["c_first_step"]["after_step1"]["rel_their_vs_formula"] < 1e-10
verdicts["c_kappa_custom(1e-13)"] = out["c_kappa_custom_vs_numpy_max_rel"] < 1e-13
verdicts["c_their_cp_eq_1.5"] = abs(cp_jf - CP) < 1e-14
print("[c]", out["c_first_step"], flush=True)

# ---------------- (d) 20 steps ------------------------------------------------------------
dts = [dt_init]                          # dts[k] = dt USED by step k+1 (stored before it)
for _ in range(NSTEPS - 1):
    dts.append(R.dt); R.advance(1)
assert len(dts) == NSTEPS
u20 = R.state(); c20 = np.asarray(u20); tot20 = totals(c20)
mom_ref = tot0["mass"] * 1.0                      # reference velocity c0 = 1
out["d_20_steps"] = {"t": R.t, "dts": dts, "finite": bool(np.isfinite(c20).all()),
                     "mass_rel": (tot20["mass"] - tot0["mass"]) / abs(tot0["mass"]),
                     "energy_rel": (tot20["energy"] - tot0["energy"]) / abs(tot0["energy"]),
                     "mom_abs": tot20["mom"], "mom0_abs": tot0["mom"],
                     "mom_over_mass0": [m / mom_ref for m in tot20["mom"]]}
rho20, u20_, v20_, w20_, p20 = fields(R)
out["d_20_steps"].update({"min_rho": float(rho20.min()),
                          "max_mach": float(np.max(np.sqrt(u20_**2 + v20_**2 + w20_**2)
                                                   / np.sqrt(GAMMA * p20 / rho20)))})
verdicts["d_finite"] = out["d_20_steps"]["finite"]
print("[d]", out["d_20_steps"], flush=True)

# ---------------- (e) E1 wrapper check 0 + jvp -------------------------------------------
try:
    fj = jax.jit(R.f)
    fu = fj(u20)
    RE = Residual(case, make_numerical_setup(num, "C", integrator="EULER"))
    RE.set_state_from(R)
    u_new = RE.advance(1)
    diff = np.asarray(u_new - u20).ravel(); fv = np.asarray(fu).ravel()
    dt_fit = float(diff @ fv / (fv @ fv))
    _, jv = jax.jvp(R.f, (u20,), (fu,))
    out["e_check0"] = {"dt_after_step": RE.dt, "dt_fit": dt_fit,
                       "rel_dt_fit_vs_dt": abs(dt_fit - RE.dt) / RE.dt,
                       "rel_err_with_dt_after": rel(diff / RE.dt, fv),
                       "rel_err_with_dt_fit": rel(diff / dt_fit, fv),
                       "f_finite": bool(np.isfinite(fv).all()),
                       "jvp_finite": bool(np.isfinite(np.asarray(jv)).all()),
                       "jvp_norm": float(jnp.linalg.norm(jv)), "f_norm": float(np.linalg.norm(fv))}
    verdicts["e_check0(<1e-11)"] = out["e_check0"]["rel_err_with_dt_fit"] < 1e-11
    verdicts["e_jvp_finite"] = out["e_check0"]["jvp_finite"]
except Exception as e:
    out["e_check0"] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    verdicts["e_check0(<1e-11)"] = False
print("[e]", out["e_check0"], flush=True)

out["verdicts"] = {k: bool(v) for k, v in verdicts.items()}
json.dump(out, open(os.path.join(OUT, "tables", "preflight.json"), "w"), indent=1, default=str)
print("VERDICTS", out["verdicts"], flush=True)
print("wrote", os.path.join(OUT, "tables", "preflight.json"))

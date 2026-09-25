"""P1 lane k0 pre-flight (spec section 6), CPU, 32^3.  Writes <run>/preflight/N32/tables/preflight.json (layout v2) and prints one line per check.

a. IC through JAX-Fluids' own InitializationManager (via the E1 Residual, which calls it) vs an
   independent numpy evaluation of the spec formula on the cell-centre grid built from the case JSON.
b. max|T-1| on the six boundary cell layers (sampled) + the analytic face-plane value.
c. first dt of their stepper vs the section-5 formula on the actual fields (acoustic, heat c_p, heat c_v, viscous).
d. 20 RK3 steps: finiteness + conservation.
e. E1 wrapper check 0 (EULER step == u + dt f(u)) + one jvp of f along f(u).
"""
import copy, hashlib, json, os, sys, time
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
JXF = os.path.join(os.path.dirname(EXPERIMENTS), "JAXFLUIDS")   # project root / JAXFLUIDS
sys.path.insert(0, E1)                                   # read-only import (spec 6e)
from e1_wrapper import Residual, make_case_setup, make_numerical_setup   # noqa: E402

N = 32
NSTEPS = 20
CASE_JSON = os.path.join(RUN_ROOT, "setup", f"case_thermal_wave_pilot_k0_{N}.json")
NUM_JSON = os.path.join(RUN_ROOT, "setup", "numerical_setup.json")
PF_DIR = os.path.join(RUN_ROOT, "preflight", f"N{N}")   # layout v2 (old path <lane>/preflight.json + results_preflight_32/, pre-2026-09-25)
os.makedirs(os.path.join(PF_DIR, "tables"), exist_ok=True)
case = json.load(open(CASE_JSON))
num = json.load(open(NUM_JSON))
out = {"N": N, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
       "case_sha256": hashlib.sha256(open(CASE_JSON, "rb").read()).hexdigest(),
       "num_sha256": hashlib.sha256(open(NUM_JSON, "rb").read()).hexdigest(), "checks": {}}
C = out["checks"]


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def verdict(name, ok, **kw):
    C[name] = dict(kw, passed=bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


# ---- constants FROM the artifacts (L011) -------------------------------------------
eos = case["material_properties"]["equation_of_state"]
gamma, Rgas = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
cv, cp = Rgas / (gamma - 1.0), gamma * Rgas / (gamma - 1.0)
mu = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
kappa_np = eval(case["material_properties"]["transport"]["thermal_conductivity"]["value"], {"jnp": np})
CFL = float(num["conservatives"]["time_integration"]["CFL"])
lo, hi = case["domain"]["x"]["range"]
dx = (hi - lo) / case["domain"]["x"]["cells"]
out["constants"] = dict(gamma=gamma, R=Rgas, cv=cv, cp=cp, mu=mu, CFL=CFL, dx=dx)

# numerical setup must equal the TGV file except the documented edits (spec section 4)
tgv = json.load(open(os.path.join(JXF, "examples", "examples_3D", "01_tgv", "numerical_setup.json")))
exp_num = copy.deepcopy(tgv)
exp_num["active_physics"].update(is_convective_flux=True, is_viscous_flux=True, is_heat_flux=True,
                                 is_volume_force=False)
exp_num["precision"] = {"is_double_precision_compute": True, "is_double_precision_output": True}
verdict("num_setup_equals_tgv_plus_edits", exp_num == num)

# ---- (a) IC -----------------------------------------------------------------------
t0 = time.time()
R = Residual(make_case_setup(case, N, os.path.join(PF_DIR, "output")),
             make_numerical_setup(num, "C"))
out["residual_build_s"] = time.time() - t0
assert R.im.numerical_setup.active_physics.is_heat_flux and R.im.numerical_setup.active_physics.is_viscous_flux
pos = R.im.numerical_setup.conservatives.positivity
out["positivity_setup"] = {k: str(v) for k, v in pos._asdict().items()}
print("positivity setup (expected all off):", out["positivity_setup"], flush=True)
nhx, nhy, nhz = R.slices
mf = R.jxf.simulation_buffers.material_fields
prim = np.asarray(mf.primitives[..., nhx, nhy, nhz])
T_buf = np.asarray(mf.temperature[..., nhx, nhy, nhz])
rho, u, v, w, p = prim
T = p / (rho * Rgas)
verdict("a_rhoT_equals_1", np.max(np.abs(rho * T - 1.0)) < 1e-12, max_abs=float(np.max(np.abs(rho * T - 1.0))))
verdict("a_T_buffer_equals_p_over_rhoR", np.max(np.abs(T_buf - T)) < 1e-12, max_abs=float(np.max(np.abs(T_buf - T))))

# independent numpy evaluation on the cell-centre grid built from the JSON (not from JAX-Fluids)
xc = lo + (np.arange(N) + 0.5) * dx
X, Y, Z = np.meshgrid(xc, xc, xc, indexing="ij")
centres = [(0.30, 0.30, 0.30), (0.70, 0.50, 0.40), (0.40, 0.70, 0.70)]
T_ana = 1.0 + 9.0 * sum(np.exp(-((X - a) ** 2 + (Y - b) ** 2 + (Z - c) ** 2) / (2 * 0.08 ** 2))
                                     for a, b, c in centres)
verdict("a_T_equals_independent_formula", np.max(np.abs(T - T_ana)) < 1e-12,
        max_abs=float(np.max(np.abs(T - T_ana))))
Tmax_s, rhomin_s = float(T_ana.max()), float(1.0 / T_ana.max())
out["sampled_expectation"] = {"T_max": Tmax_s, "rho_min": rhomin_s,
                              "note": "cell-centre sampling: nearest centre to (0.3,0.3,0.3) is 0.003125 off per axis at 32^3"}
verdict("a_min_rho_vs_sampled", abs(rho.min() - rhomin_s) < 1e-12, min_rho=float(rho.min()), sampled=rhomin_s)
verdict("a_max_T_vs_sampled", abs(T.max() - Tmax_s) < 1e-10, max_T=float(T.max()), sampled=Tmax_s)
# the spec's literal tolerances (0.1 +-1e-6, 10 +-1e-3) -- reported as stated
verdict("a_min_rho_spec_literal_0.1pm1e-6", abs(rho.min() - 0.1) < 1e-6, dev=float(rho.min() - 0.1))
verdict("a_max_T_spec_literal_10pm1e-3", abs(T.max() - 10.0) < 1e-3, dev=float(T.max() - 10.0))
verdict("a_p_uniform", np.max(np.abs(p - 0.6)) < 1e-14, max_abs_dev=float(np.max(np.abs(p - 0.6))))
verdict("a_velocity_zero", max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max()) == 0.0,
        max_abs=float(max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max())))

# ---- (b) face tail ----------------------------------------------------------------
dT = np.abs(T - 1.0)
face_cells = max(dT[0].max(), dT[-1].max(), dT[:, 0].max(), dT[:, -1].max(), dT[:, :, 0].max(), dT[:, :, -1].max())
face_plane_ana = 9.0 * np.exp(-0.3 ** 2 / (2 * 0.08 ** 2))
# periodic jump: IC Gaussians are NOT periodised -> T differs across each periodic face
jump = max(np.abs(T[0] - T[-1]).max(), np.abs(T[:, 0] - T[:, -1]).max(), np.abs(T[:, :, 0] - T[:, :, -1]).max())
C["b_face_tail"] = {"max_absTm1_boundary_cell_layers": float(face_cells),
                    "analytic_on_face_plane": float(face_plane_ana),
                    "max_jump_across_periodic_faces": float(jump),
                    "note": "boundary cell centres sit dx/2 inside the face (closer to the spots) -> larger than the face-plane value"}
print("[INFO] b_face_tail:", C["b_face_tail"], flush=True)

# ---- (c) first dt vs formula -------------------------------------------------------
dt_first = float(R.jxf.time_control_variables.physical_timestep_size)
c_snd = np.sqrt(gamma * p / rho)
lim = {"acoustic": CFL * dx / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3.0 * c_snd),
       "heat_cp": CFL * 0.1 * dx ** 2 / np.max(kappa_np(T) / (rho * cp)),
       "heat_cv": CFL * 0.1 * dx ** 2 / np.max(kappa_np(T) / (rho * cv)),
       "viscous": CFL * (3.0 / 14.0) * dx ** 2 / np.max(mu / rho)}
lim = {k: float(x) for k, x in lim.items()}
dt_formula = min(lim["acoustic"], lim["heat_cp"], lim["viscous"])
# their conductivity path (CUSTOM lambda through the material manager) vs numpy kappa(T)
k_jf = np.asarray(R.mm.get_thermal_conductivity(mf.temperature, mf.primitives, mass_fractions=None))
k_jf = k_jf[..., nhx, nhy, nhz] if k_jf.ndim == 3 and k_jf.shape != T.shape else k_jf
verdict("c_kappa_path_equals_numpy", rel(k_jf, kappa_np(T)) < 1e-13, rel=rel(k_jf, kappa_np(T)))
verdict("c_first_dt_equals_formula", abs(dt_first / dt_formula - 1.0) < 1e-10,
        dt_stepper=dt_first, dt_formula=dt_formula, binding=min(("acoustic", "heat_cp", "viscous"), key=lim.get),
        **{"lim_" + k: x for k, x in lim.items()})
alpha_cp_max = float(np.max(kappa_np(T) / (rho * cp)))
out["c_alpha"] = {"alpha_cp_max": alpha_cp_max, "alpha_cv_max": float(np.max(kappa_np(T) / (rho * cv))),
                  "c_max": float(c_snd.max())}

# ---- (d) 20 RK3 steps --------------------------------------------------------------
def totals(uc):
    uc = np.asarray(uc)
    return {"mass": float(uc[0].sum() * dx ** 3), "mom": [float(uc[i].sum() * dx ** 3) for i in (1, 2, 3)],
            "energy": float(uc[4].sum() * dx ** 3)}
u0 = R.state()
tot0 = totals(u0)
Mref = float(np.sum(rho * c_snd) * dx ** 3)
dts = []
for _ in range(NSTEPS):
    R.advance(1)
    dts.append(R.dt)
u20 = R.state()
tot20 = totals(u20)
fin = bool(np.isfinite(np.asarray(u20)).all()) and bool(np.isfinite(np.asarray(R.jxf.simulation_buffers.material_fields.temperature)).all())
cons = {"mass_rel": (tot20["mass"] - tot0["mass"]) / tot0["mass"],
        "energy_rel": (tot20["energy"] - tot0["energy"]) / tot0["energy"],
        "mom_over_Mref": [(a - b) / Mref for a, b in zip(tot20["mom"], tot0["mom"])],
        "Mref_sum_rho_c_dV": Mref}
verdict("d_20_steps_finite", fin, t_after=R.t, dt_min=min(dts), dt_max=max(dts))
verdict("d_conservation", abs(cons["mass_rel"]) < 1e-12 and abs(cons["energy_rel"]) < 1e-12
        and max(abs(x) for x in cons["mom_over_Mref"]) < 1e-12, **cons)
prim20 = np.asarray(R.jxf.simulation_buffers.material_fields.primitives[..., nhx, nhy, nhz])
out["d_state_after"] = {"min_rho": float(prim20[0].min()), "max_speed": float(np.sqrt((prim20[1:4] ** 2).sum(0)).max()),
                        "p_min": float(prim20[4].min()), "p_max": float(prim20[4].max())}
print("[INFO] state after 20 steps:", out["d_state_after"], flush=True)

# ---- (e) E1 wrapper check 0 + jvp ---------------------------------------------------
u = R.state()
fj = jax.jit(R.f)
fu = fj(u)
RE = Residual(make_case_setup(case, N, os.path.join(PF_DIR, "output")),
              make_numerical_setup(num, "C", integrator="EULER"))
RE.set_state_from(R)
dt_step = float(RE.jxf.time_control_variables.physical_timestep_size)
u_new = RE.advance(1)
diff = np.asarray(u_new - u).ravel()
fv = np.asarray(fu).ravel()
dt_fit = float(diff @ fv / (fv @ fv))
e_fit, e_step = rel(diff / dt_fit, fv), rel(diff / dt_step, fv)
verdict("e_check0_euler_equals_u_plus_dt_f", e_fit < 1e-11, rel_err_dt_fit=e_fit, rel_err_dt_step=e_step,
        dt_fit=dt_fit, dt_step=dt_step)
_, jv = jax.jvp(R.f, (u,), (fu,))
jv = np.asarray(jv)
verdict("e_jvp_finite", bool(np.isfinite(jv).all()), jvp_norm=float(np.linalg.norm(jv)),
        f_norm=float(np.linalg.norm(fv)))

gating = [k for k in C if C[k].get("passed") is False and "spec_literal" not in k]
out["gating_failures"] = gating
out["spec_literal_failures"] = [k for k in C if C[k].get("passed") is False and "spec_literal" in k]
json.dump(out, open(os.path.join(PF_DIR, "tables", "preflight.json"), "w"), indent=1, default=str)
print("PREFLIGHT", "PASS" if not gating else "FAIL " + ",".join(gating),
      "| spec-literal deviations:", out["spec_literal_failures"], flush=True)
sys.exit(0 if not gating else 1)

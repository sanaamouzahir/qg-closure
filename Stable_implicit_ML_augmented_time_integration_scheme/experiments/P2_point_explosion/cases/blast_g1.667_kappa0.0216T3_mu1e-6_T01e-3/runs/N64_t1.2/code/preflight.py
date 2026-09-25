"""P2 lane C03_mu1em6 (C03 with mu = 1.0e-6) pre-flight (P2_SPEC.md sec. 7.1), CPU, 32^3.  Writes <run>/preflight/N32/tables/preflight.json (layout v2).

a. IC through JAX-Fluids' own InitializationManager (built by the E1 Residual, read-only import):
   rho == 1 exactly; max T within 1e-6 of the numpy-sampled analytic T at the cell centres the
   domain reports (independent code path, L008); min T = 1e-3 (+-1e-9); p == 0.6*T (T = their
   temperature buffer) to 1e-15; u = v = w = 0.
b. limiter counts: the positivity info JAX-Fluids stores at initialisation, and the per-RK-stage
   counts of step 1 (stage 1 acts on the t=0 state).
c. dt of the first step (the dt computed at initialisation, time_control_initializer.py:55; the dt
   stored after step k is the dt of step k+1, simulation_manager.py:611-628 -- P1 10k0 job 23679883)
   vs the sec.-6 formula evaluated in numpy on the actual fields: acoustic, viscous, heat with c_p
   (their routine) and heat with c_v; same after step 1.  kappa(T) from their material manager vs
   0.0216*T^3 in numpy (CUSTOM path).  Stiffness rates lambda_diff (c_v and c_p) and lambda_ac.
d. 20 RK3 steps: finiteness; mass / momentum / total-energy change; energy budget including the
   background p0/(gamma-1)*V = 9e-4 vs the continuous integral of the IC profile.
"""
import json, os, sys, time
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
sys.path.insert(0, E1)                      # read-only import (spec sec. 10)
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402

LANE = "C03_mu1em6"
N = 32
NSTEPS = 20
OUT = os.path.join(RUN_ROOT, "preflight", f"N{N}")          # layout v2 (old path <lane>/results_32_preflight, pre-2026-09-25)
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
case = json.load(open(os.path.join(RUN_ROOT, "setup", f"case_{LANE}_{N}.json")))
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
# spec sec. 3 constants (the IC produced by the case lambda is checked against them)
T0, TS, R0, INV_DELTA, CEN = 1.0e-3, 1.0, 0.08, 128.0, 0.5
P0 = RGAS * T0

out = {"N": N, "lane": LANE, "kappa0": KAPPA0, "mu": MU, "gamma": GAMMA, "R": RGAS, "cp": CP, "cv": CV,
       "CFL": CFL, "positivity_block": num["conservatives"]["positivity"],
       "logging_block": num["output"]["logging"],
       "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
verdicts = {}


def limits(rho, u, v, w, p, T):
    """sec. 6 formula in numpy (independent of time_step_size.py); each includes CFL."""
    c = np.sqrt(GAMMA * p / rho)
    kap = KAPPA0 * T**3
    return {"dt_acoustic": CFL * DX / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3.0 * c),
            "dt_viscous": CFL * (3.0 / 14.0) * DX**2 / np.max(MU / rho),
            "dt_heat_cp": CFL * 0.1 * DX**2 / np.max(kap / (rho * CP)),
            "dt_heat_cv": CFL * 0.1 * DX**2 / np.max(kap / (rho * CV))}


def rates(rho, u, v, w, p, T):
    """sec. 8.1 stiffness rates."""
    c = np.sqrt(GAMMA * p / rho)
    kap = KAPPA0 * T**3
    ld_cv = 12.0 * np.max(kap / (rho * CV)) / DX**2
    ld_cp = 12.0 * np.max(kap / (rho * CP)) / DX**2
    lac = 3.0 * np.max(np.sqrt(u**2 + v**2 + w**2) + c) / DX
    return {"lambda_diff_cv": float(ld_cv), "lambda_diff_cp": float(ld_cp), "lambda_ac": float(lac),
            "ratio_cv": float(ld_cv / lac), "ratio_cp": float(ld_cp / lac)}


def binding(lim):
    return min(("acoustic", lim["dt_acoustic"]), ("viscous", lim["dt_viscous"]),
               ("heat_cp", lim["dt_heat_cp"]), key=lambda z: z[1])[0]


def fields(R):
    mf = R.jxf.simulation_buffers.material_fields
    ei = R.sm.equation_information
    P = np.asarray(R.interior(mf.primitives))
    rho = P[ei.ids_mass]; u, v, w = (P[i] for i in ei.ids_velocity); p = P[ei.ids_energy]
    return rho, u, v, w, p


def temperature(R):
    return np.asarray(R.interior(R.jxf.simulation_buffers.material_fields.temperature))


def totals(cons):
    c = np.asarray(cons)
    return {"mass": float(c[0].sum() * DX**3), "mom": [float(c[i].sum() * DX**3) for i in (1, 2, 3)],
            "energy": float(c[4].sum() * DX**3)}


def _f(x):
    return None if x is None else float(np.asarray(x))


def pos_info(jxf):
    """per-stage limiter counts + min rho/p from step_information.positivity (information.py:52-73)."""
    rows = []
    for s in (jxf.step_information.positivity or ()):
        pc = s.positivity_counter
        rows.append({"interpolation_limiter": None if pc is None else _f(pc.interpolation_limiter),
                     "flux_limiter": None if pc is None else _f(pc.flux_limiter),
                     "min_density": _f(s.min_density), "min_pressure": _f(s.min_pressure)})
    return rows


t0 = time.perf_counter()
R = Residual(case, num)
out["build_s"] = time.perf_counter() - t0

# ---------------- (a) IC -----------------------------------------------------------------
rho, u, v, w, p = fields(R)
Tbuf = temperature(R)
T = p / (rho * RGAS)
xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
assert all(len(a) == N for a in xc), [a.shape for a in xc]
X, Y, Z = np.meshgrid(*xc, indexing="ij")
r = np.sqrt((X - CEN)**2 + (Y - CEN)**2 + (Z - CEN)**2)
T_ana = T0 + (TS - T0) * 0.5 * (1.0 - np.tanh((r - R0) * INV_DELTA))
a_ = {"rho_max_abs_minus_1": float(np.max(np.abs(rho - 1.0))),
      "max_T": float(Tbuf.max()), "min_T": float(Tbuf.min()),
      "grid_sampled_analytic_max_T": float(T_ana.max()), "grid_sampled_analytic_min_T": float(T_ana.min()),
      "T_vs_numpy_analytic_max_abs": float(np.max(np.abs(Tbuf - T_ana))),
      "p_minus_0.6T_max_abs": float(np.max(np.abs(p - RGAS * Tbuf))),
      "Tbuf_vs_p_over_rhoR_max_abs": float(np.max(np.abs(Tbuf - T))),
      "max_abs_uvw": float(max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max())),
      "max_p": float(p.max()), "min_p": float(p.min()),
      "cell_centre_first": float(xc[0][0]), "cell_centre_spacing": float(xc[0][1] - xc[0][0]),
      "r_min_cell_centre": float(r.min())}
out["a_ic"] = a_
verdicts["a_rho_eq_1_exact"] = a_["rho_max_abs_minus_1"] == 0.0
verdicts["a_maxT_vs_sampled(1e-6)"] = abs(a_["max_T"] - a_["grid_sampled_analytic_max_T"]) < 1e-6
verdicts["a_minT_1e-3(1e-9)"] = abs(a_["min_T"] - 1.0e-3) <= 1e-9
verdicts["a_p_eq_0.6T(1e-15)"] = a_["p_minus_0.6T_max_abs"] <= 1e-15
verdicts["a_uvw_zero"] = a_["max_abs_uvw"] == 0.0
verdicts["a_T_field_vs_numpy(1e-12)"] = a_["T_vs_numpy_analytic_max_abs"] < 1e-12
print("[a]", a_, flush=True)

# ---------------- (c) first dt + rates at t=0 ----------------------------------------------
kap_jf = np.asarray(R.mm.get_thermal_conductivity(jnp.asarray(Tbuf), None))
out["c_kappa_custom_vs_numpy_max_rel"] = float(np.max(np.abs(kap_jf - KAPPA0 * Tbuf**3) / (KAPPA0 * Tbuf**3)))
cp_jf = float(np.asarray(R.mm.get_specific_heat_capacity(jnp.asarray(Tbuf), None)).ravel()[0])
out["c_their_cp"] = cp_jf
lim0 = {k: float(x) for k, x in limits(rho, u, v, w, p, Tbuf).items()}
rates0 = rates(rho, u, v, w, p, Tbuf)
cons0 = np.asarray(R.state()); tot0 = totals(cons0)
pos_init = pos_info(R.jxf)
dt_init = R.dt
formula_min = min(lim0["dt_acoustic"], lim0["dt_viscous"], lim0["dt_heat_cp"])
R.advance(1)
pos_step1 = pos_info(R.jxf)
dt_stored1 = R.dt
f1 = fields(R)
lim1 = {k: float(x) for k, x in limits(*f1, temperature(R)).items()}
formula_min1 = min(lim1["dt_acoustic"], lim1["dt_viscous"], lim1["dt_heat_cp"])
out["c_first_step"] = {"their_dt_used_by_step1": dt_init, **lim0,
                       "formula_min_(acoustic,viscous,heat_cp)": formula_min,
                       "rel_their_vs_formula": abs(dt_init - formula_min) / formula_min,
                       "binding": binding(lim0),
                       "ratio_acoustic_over_heat_cp": lim0["dt_acoustic"] / lim0["dt_heat_cp"],
                       "ratio_viscous_over_heat_cp": lim0["dt_viscous"] / lim0["dt_heat_cp"],
                       "rates_t0": rates0,
                       "after_step1": {"their_stored_dt": dt_stored1, **lim1, "binding": binding(lim1),
                                       "rel_their_vs_formula": abs(dt_stored1 - formula_min1) / formula_min1}}
verdicts["c_their_dt_eq_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_formula"] < 1e-10
verdicts["c_after_step1_dt_eq_formula(1e-10)"] = out["c_first_step"]["after_step1"]["rel_their_vs_formula"] < 1e-10
verdicts["c_kappa_custom(1e-13)"] = out["c_kappa_custom_vs_numpy_max_rel"] < 1e-13
verdicts["c_their_cp_eq_1.5"] = abs(cp_jf - CP) < 1e-14
verdicts["c_binding_is_heat"] = binding(lim0) == "heat_cp"
print("[c]", out["c_first_step"], flush=True)

# ---------------- (b) limiter counts -------------------------------------------------------
out["b_limiters"] = {"at_initialisation": pos_init, "step1_per_stage": pos_step1,
                     "n_stages_step1": len(pos_step1)}
verdicts["b_three_stage_entries"] = len(pos_step1) == 3
print("[b]", out["b_limiters"], flush=True)

# ---------------- (d) 20 steps ------------------------------------------------------------
dts = [dt_init]                          # dts[k] = dt USED by step k+1 (stored before it)
pos_hist = [pos_step1]
for _ in range(NSTEPS - 1):
    dts.append(R.dt); R.advance(1); pos_hist.append(pos_info(R.jxf))
assert len(dts) == NSTEPS
c20 = np.asarray(R.state()); tot20 = totals(c20)
# continuous energy of the IC profile (grid-independent): background over the unit cube plus
# 4*pi*int r^2 dp(r)/(gamma-1) dr for the excess.  The excess profile at r = 0.5 is
# 0.6*0.999*exp(-2*(0.42*128)) ~ 1e-47, so the ball integral equals the cube integral.
rr = np.linspace(0.0, 0.5, 2_000_001)
dp = RGAS * (TS - T0) * 0.5 * (1.0 - np.tanh((rr - R0) * INV_DELTA))
fr = 4.0 * np.pi * rr**2 * dp / (GAMMA - 1.0)
E_exc_cont = float(np.sum(0.5 * (fr[1:] + fr[:-1]) * np.diff(rr)))
E_bg = P0 / (GAMMA - 1.0) * 1.0
E_sharp = (RGAS * TS - P0) / (GAMMA - 1.0) * 4.0 / 3.0 * np.pi * R0**3
rho20, u20, v20, w20, p20 = fields(R)
T20 = temperature(R)
lim20 = {k: float(x) for k, x in limits(rho20, u20, v20, w20, p20, T20).items()}


def cnt(key):
    vals = [s[key] for st in pos_hist for s in st]
    return None if any(x is None for x in vals) else float(np.sum(vals))


out["d_20_steps"] = {"t": R.t, "dts": dts, "finite": bool(np.isfinite(c20).all()),
                     "mass0": tot0["mass"], "mass_rel": (tot20["mass"] - tot0["mass"]) / abs(tot0["mass"]),
                     "energy0": tot0["energy"],
                     "energy_rel": (tot20["energy"] - tot0["energy"]) / abs(tot0["energy"]),
                     "mom_abs": tot20["mom"], "mom0_abs": tot0["mom"],
                     "mom_over_mass0_cs": [m / tot0["mass"] for m in tot20["mom"]],
                     "energy_budget_t0": {"E_total_grid": tot0["energy"], "E_background_9e-4": E_bg,
                                          "E_excess_grid": tot0["energy"] - E_bg,
                                          "E_excess_continuous_tanh": E_exc_cont,
                                          "E0_spec_sharp_sphere": E_sharp,
                                          "E_total_numpy_sampled": float(np.sum(RGAS * T_ana / (GAMMA - 1.0)) * DX**3),
                                          "grid_over_continuous_total": tot0["energy"] / (E_exc_cont + E_bg)},
                     "min_rho": float(rho20.min()), "max_T": float(T20.max()), "min_p": float(p20.min()),
                     "max_mach": float(np.max(np.sqrt(u20**2 + v20**2 + w20**2) / np.sqrt(GAMMA * p20 / rho20))),
                     "limits_after_20": lim20, "binding_after_20": binding(lim20),
                     "rates_after_20": rates(rho20, u20, v20, w20, p20, T20),
                     "limiter_interp_total_20steps": cnt("interpolation_limiter"),
                     "limiter_flux_total_20steps": cnt("flux_limiter"),
                     "per_step_positivity": pos_hist}
verdicts["d_finite"] = out["d_20_steps"]["finite"]
verdicts["d_mass(1e-13)"] = abs(out["d_20_steps"]["mass_rel"]) < 1e-13
verdicts["d_energy(1e-12)"] = abs(out["d_20_steps"]["energy_rel"]) < 1e-12
eb = out["d_20_steps"]["energy_budget_t0"]
verdicts["d_E_grid_vs_numpy_sampled(1e-12)"] = abs(eb["E_total_grid"] / eb["E_total_numpy_sampled"] - 1) < 1e-12
# grid_over_continuous_total is reported, not gated: cell-centre sampling of the delta=1/128 edge at
# dx=1/32 gives 0.98611 (numpy, 2026-09-24, scratchpad exp_c03.py); 1.00054 at 64^3
print("[d]", {k: x for k, x in out["d_20_steps"].items() if k != "per_step_positivity"}, flush=True)

out["verdicts"] = {k: bool(x) for k, x in verdicts.items()}
json.dump(out, open(os.path.join(OUT, "tables", "preflight.json"), "w"), indent=1, default=str)
print("VERDICTS", out["verdicts"], flush=True)
print("wrote", os.path.join(OUT, "tables", "preflight.json"))

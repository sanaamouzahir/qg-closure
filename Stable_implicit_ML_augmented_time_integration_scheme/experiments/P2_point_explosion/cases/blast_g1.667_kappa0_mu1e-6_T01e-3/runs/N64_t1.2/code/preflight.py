"""P2 lane S pre-flight (P2_SPEC.md sec. 7.1), CPU, 32^3.  Writes <run>/preflight/N32/tables/preflight.json (layout v2).

a. IC through JAX-Fluids' own InitializationManager (built by the E1 Residual): rho == 1 exactly;
   max T within 1e-6 of the analytic T sampled at the cell centres (and reported to 1e-12);
   min T = 1e-3 (+-1e-9); p == 0.6*T to 1e-15; u = v = w = 0.  Independent path (L008): the
   JAX-Fluids IC (their eval of the case lambda) vs a numpy evaluation of the spec sec.-3 formula
   on the cell centres the domain reports.
b. Positivity setup as PARSED by JAX-Fluids == the block in numerical_setup.json; logging setup.
c. dt of step 1 (their initialisation) vs the sec.-6 formula on the actual IC fields: acoustic,
   viscous, heat with c_p (their routine) and heat with c_v, each with CFL.  kappa0 = 0, so both
   heat limits are infinite (JAX-Fluids adds EPS to the denominator); kappa from their material
   manager must be exactly 0.
d. Limiter counts of step 1 (all 3 RK stages, from step_information.positivity) = "counts at t=0";
   20 RK3 steps: finiteness, mass / momentum / total energy (incl. the 9e-4 background) change;
   per-step dt, counts, min rho, min p.
The E1 wrapper check (sec. 7.1, lane C3 only) is not run in this lane.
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

N = 32
NSTEPS = 20
OUT = os.path.join(RUN_ROOT, "preflight", f"N{N}")          # layout v2 (old path <lane>/results_32_preflight, pre-2026-09-25)
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
case = json.load(open(os.path.join(RUN_ROOT, "setup", f"case_S_{N}.json")))
case["general"]["save_path"] = os.path.join(OUT, "output")
num = json.load(open(os.path.join(RUN_ROOT, "setup", "numerical_setup.json")))
assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"

# parameters from the artifacts (L011)
eos = case["material_properties"]["equation_of_state"]
GAMMA, RGAS = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
CV = RGAS / (GAMMA - 1.0); CP = GAMMA * CV
MU = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
KAPPA = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
assert isinstance(KAPPA, float) and KAPPA == 0.0, KAPPA
CFL = float(num["conservatives"]["time_integration"]["CFL"])
DX = 1.0 / N
TS, T0, R0, DELTA = 1.0, 1.0e-3, 0.08, 1.0 / 128.0
E_BACKGROUND = RGAS * T0 / (GAMMA - 1.0)            # p0/(gamma-1) * volume 1 = 9.0e-4
E0_SPEC = 1.928e-3                                   # spec sec. 3 (sharp-sphere value)

out = {"N": N, "kappa0": KAPPA, "mu": MU, "gamma": GAMMA, "R": RGAS, "cp": CP, "cv": CV,
       "CFL": CFL, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
verdicts = {}


def limits(rho, u, v, w, p):
    """sec. 6 formula in numpy (independent of time_step_size.py); each includes CFL."""
    c = np.sqrt(GAMMA * p / rho)
    alpha_cp = KAPPA / (rho * CP); alpha_cv = KAPPA / (rho * CV)
    inf = float("inf")
    return {"dt_acoustic": CFL * DX / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3.0 * c),
            "dt_viscous": CFL * (3.0 / 14.0) * DX**2 / np.max(MU / rho),
            "dt_heat_cp": inf if np.max(alpha_cp) == 0 else CFL * 0.1 * DX**2 / np.max(alpha_cp),
            "dt_heat_cv": inf if np.max(alpha_cv) == 0 else CFL * 0.1 * DX**2 / np.max(alpha_cv)}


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


def positivity_info(R):
    """Per RK stage: (interpolation_limiter, flux_limiter, min_density, min_pressure)."""
    rows = []
    for s in R.jxf.step_information.positivity:
        pc = s.positivity_counter
        rows.append({"interp": None if pc.interpolation_limiter is None else int(pc.interpolation_limiter),
                     "flux": None if pc.flux_limiter is None else int(pc.flux_limiter),
                     "min_rho": float(s.min_density), "min_p": float(s.min_pressure)})
    return rows


t0 = time.perf_counter()
R = Residual(case, num)
out["build_s"] = time.perf_counter() - t0

# ---------------- (a) IC -----------------------------------------------------------------
rho, u, v, w, p = fields(R)
T = p / (rho * RGAS)
Tbuf = np.asarray(R.interior(R.jxf.simulation_buffers.material_fields.temperature))
xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
assert all(len(a) == N for a in xc), [a.shape for a in xc]
X, Y, Z = np.meshgrid(*xc, indexing="ij")
r = np.sqrt((X - 0.5)**2 + (Y - 0.5)**2 + (Z - 0.5)**2)
T_ana = T0 + (TS - T0) * 0.5 * (1.0 - np.tanh((r - R0) / DELTA))
a_ = {"rho_eq_1_exact": bool(np.all(rho == 1.0)), "max_abs_rho_minus_1": float(np.max(np.abs(rho - 1.0))),
      "max_T": float(T.max()), "max_T_analytic_sampled": float(T_ana.max()),
      "abs_maxT_minus_sampled": float(abs(T.max() - T_ana.max())),
      "max_abs_T_minus_analytic": float(np.max(np.abs(T - T_ana))),
      "min_T": float(T.min()), "abs_minT_minus_1e-3": float(abs(T.min() - 1e-3)),
      "max_abs_p_minus_0.6T_analytic": float(np.max(np.abs(p - 0.6 * T_ana))),
      "max_abs_p_minus_0.6T_own": float(np.max(np.abs(p - 0.6 * T))),
      "max_abs_uvw": float(max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max())),
      "T_buffer_vs_p_over_rhoR_maxabs": float(np.max(np.abs(Tbuf - T))),
      "cell_centre_first": float(xc[0][0]), "cell_centre_spacing": float(xc[0][1] - xc[0][0])}
out["a_ic"] = a_
verdicts["a_rho_eq_1_exact"] = a_["rho_eq_1_exact"]
verdicts["a_maxT_within_1e-6_of_sampled"] = a_["abs_maxT_minus_sampled"] < 1e-6
verdicts["a_T_eq_analytic_1e-12"] = a_["max_abs_T_minus_analytic"] < 1e-12
verdicts["a_minT_1e-3_pm_1e-9"] = a_["abs_minT_minus_1e-3"] <= 1e-9
verdicts["a_p_eq_0.6T_1e-15"] = a_["max_abs_p_minus_0.6T_analytic"] < 1e-15
verdicts["a_uvw_zero"] = a_["max_abs_uvw"] == 0.0
print("[a]", a_, flush=True)

# ---------------- (b) positivity + logging setup as parsed --------------------------------
pos_parsed = {k: v for k, v in R.im.numerical_setup.conservatives.positivity._asdict().items()}
log_parsed = {k: v for k, v in R.im.numerical_setup.output.logging._asdict().items()}
out["b_positivity_parsed"] = {k: str(v) for k, v in pos_parsed.items()}
out["b_logging_parsed"] = {k: str(v) for k, v in log_parsed.items()}
blk = num["conservatives"]["positivity"]
verdicts["b_positivity_parsed_eq_json"] = all(pos_parsed[k] == v for k, v in blk.items())
verdicts["b_other_limiters_off"] = (pos_parsed["is_thinc_interpolation_limiter"] is False
                                    and pos_parsed["is_volume_fraction_limiter"] is False
                                    and pos_parsed["is_acdi_flux_limiter"] is False)
verdicts["b_logging_all_stages"] = (log_parsed["is_positivity"] is True
                                    and log_parsed["is_only_last_stage"] is False)
print("[b]", out["b_positivity_parsed"], out["b_logging_parsed"], flush=True)

# ---------------- (c) first dt ------------------------------------------------------------
kap_jf = np.asarray(R.mm.get_thermal_conductivity(jnp.asarray(T), None))
out["c_kappa_their_maxabs"] = float(np.max(np.abs(kap_jf)))
cp_jf = float(np.asarray(R.mm.get_specific_heat_capacity(jnp.asarray(T), None)).ravel()[0])
out["c_their_cp"] = cp_jf
mu_jf = np.asarray(R.mm.get_dynamic_viscosity(jnp.asarray(T), None))
out["c_mu_their_max_rel"] = float(np.max(np.abs(mu_jf - MU)) / MU)
lim0 = {k: float(v) for k, v in limits(rho, u, v, w, p).items()}
cons0 = np.asarray(R.state()); tot0 = totals(cons0)
# JAX-Fluids computes dt after the RK stages from the NEW state and stores it for the NEXT step
# (simulation_manager.py compute_time_step_size after do_runge_kutta_stages, 819edcd); step 1
# uses the dt computed at initialisation (P1 10k0 pre-flight jobs 23679883 / 23680129).
dt_init = R.dt
fmin = min(lim0.values())
binding = min(lim0, key=lim0.get)
out["c_first_step"] = {"their_dt_used_by_step1": dt_init, **lim0, "formula_min": fmin,
                       "binding": binding, "rel_their_vs_formula": abs(dt_init - fmin) / fmin,
                       "spec_expected_64": 2.60e-3, "spec_scaled_to_32": 5.21e-3,
                       "rel_their_vs_spec_scaled_32": abs(dt_init - 5.2083e-3) / 5.2083e-3}
verdicts["c_their_dt_eq_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_formula"] < 1e-10
verdicts["c_binding_acoustic"] = binding == "dt_acoustic"
verdicts["c_kappa_zero"] = out["c_kappa_their_maxabs"] == 0.0
verdicts["c_mu_custom(1e-14)"] = out["c_mu_their_max_rel"] < 1e-14
verdicts["c_their_cp_eq_1.5"] = abs(cp_jf - CP) < 1e-14
print("[c]", out["c_first_step"], flush=True)

# ---------------- (d) limiter counts at t=0 and 20 steps ------------------------------------
steps = []
for k in range(NSTEPS):
    dt_used = R.dt
    R.advance(1)
    lim = {kk: float(vv) for kk, vv in limits(*fields(R)).items()}
    steps.append({"step": k + 1, "t": R.t, "dt_used": dt_used, "dt_next": R.dt,
                  "dt_next_rel_vs_formula": abs(R.dt - min(lim.values())) / min(lim.values()),
                  "stages": positivity_info(R)})
out["d_limiter_counts_step1_per_stage"] = steps[0]["stages"]
c20 = np.asarray(R.state()); tot20 = totals(c20)
rho20, u20, v20, w20, p20 = fields(R)
out["d_20_steps"] = {"t": R.t, "steps": steps, "finite": bool(np.isfinite(c20).all()),
                     "mass0": tot0["mass"], "energy0": tot0["energy"],
                     "E0_blast_discrete": tot0["energy"] - E_BACKGROUND, "E_background": E_BACKGROUND,
                     "E0_spec": E0_SPEC,
                     "mass_rel": (tot20["mass"] - tot0["mass"]) / abs(tot0["mass"]),
                     "energy_rel": (tot20["energy"] - tot0["energy"]) / abs(tot0["energy"]),
                     "mom_abs": tot20["mom"], "mom0_abs": tot0["mom"],
                     "min_rho": float(rho20.min()), "min_p": float(p20.min()),
                     "max_T": float((p20 / (rho20 * RGAS)).max()),
                     "max_mach": float(np.max(np.sqrt(u20**2 + v20**2 + w20**2) / np.sqrt(GAMMA * p20 / rho20))),
                     "limiter_interp_total": int(sum(s["interp"] for st in steps for s in st["stages"])),
                     "limiter_flux_total": int(sum(s["flux"] for st in steps for s in st["stages"]))}
verdicts["d_finite"] = out["d_20_steps"]["finite"]
verdicts["d_mass_rel(1e-13)"] = abs(out["d_20_steps"]["mass_rel"]) < 1e-13
verdicts["d_energy_rel(1e-13)"] = abs(out["d_20_steps"]["energy_rel"]) < 1e-13
verdicts["d_mom_abs(1e-15)"] = max(abs(m) for m in tot20["mom"]) < 1e-15
verdicts["d_dt_next_eq_formula(1e-10)"] = max(s["dt_next_rel_vs_formula"] for s in steps) < 1e-10
print("[d]", {k: v for k, v in out["d_20_steps"].items() if k != "steps"}, flush=True)
print("[d] step1 stages", out["d_limiter_counts_step1_per_stage"], flush=True)

out["e_check0"] = "not run: sec. 7.1 E1 wrapper check is lane C3 only"
out["verdicts"] = {k: bool(v) for k, v in verdicts.items()}
json.dump(out, open(os.path.join(OUT, "tables", "preflight.json"), "w"), indent=1, default=str)
print("VERDICTS", out["verdicts"], flush=True)
print("ALL_PASS", all(out["verdicts"].values()), flush=True)
print("wrote", os.path.join(OUT, "tables", "preflight.json"))

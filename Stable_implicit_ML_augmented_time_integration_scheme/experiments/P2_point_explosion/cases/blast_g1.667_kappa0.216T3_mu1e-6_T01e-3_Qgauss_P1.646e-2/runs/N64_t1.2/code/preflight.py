"""P2 lane Q10 (baseline C3_mu1em6 + sustained Gaussian heat source) pre-flight (P2_SPEC.md sec. 7.1), CPU, 32^3.
Writes <run>/preflight/N32/tables/preflight.json (layout v2).

Q10 additions vs the baseline pre-flight:
s. Source: active_forcings as JAX-Fluids parsed it (is_custom_forcing True); the source field from JAX-Fluids' OWN
   Forcing.compute_custom_forcing on the IC (rho,u,v,w slots exactly 0; p slot vs numpy Q(x) at the cell centres,
   an independent code path, L008); P_discrete = sum(Q dV) both ways, next to the continuum value
   Q0 (2 pi)^1.5 s^3 and the target 10 E0/t_end.
d. ENERGY BUDGET over the 20 steps: E(t20) - E(0) == P_discrete * t20 (periodic box: the only energy input is the
   source; SSP-RK3 adds exactly dt*S per step for a source frozen at the step start), residual relative to
   P_discrete*t20 < 1e-6.  If this fails the lane STOPS.
e. The E1-wrapper check FAILS BY DESIGN here: e1_wrapper.Residual.f calls compute_rhs without forcing_buffers,
   while the EULER step of the SimulationManager adds the source.  It is run and reported (not in all_pass);
   an extra check shows the EULER step == u + dt (f(u) + S) with S = JAX-Fluids' own source buffer.
   e1_wrapper.py is NOT modified.

Baseline description follows.

a. IC through JAX-Fluids' own InitializationManager (built by the E1 Residual): rho == 1 exactly,
   max T within 1e-6 of the numpy-sampled analytic T at the cell centres (independent path, L008),
   min T = 1e-3 (+-1e-9), p == 0.6*T (their temperature buffer) to 1e-15, v == 0; energy budget
   at t=0 (thermal total, background 9e-4, E0 excl. background vs the sharp-sphere 1.928e-3).
b. Positivity: the setup the managers were built with (read back from their NumericalSetup), and
   the limiter counts at t=0 (compute_rhs on the IC, counter captured) and per RK stage of the
   first steps (step_information.positivity, is_only_last_stage false -> 3 entries per step).
c. dt of step 1 (the dt computed at initialisation) vs the sec.-6 formula on the actual fields:
   acoustic, viscous, heat with c_p (their routine) and heat with c_v, all x CFL.  Also the dt
   stored after step 1 vs the formula on the post-step fields.  kappa(T) through their CUSTOM path.
d. 20 RK3 steps: finiteness, mass / momentum / total-energy (incl. background) relative change.
e. E1 check 0 with CUSTOM kappa AND both limiters active (lane C3 only, sec. 7.1): one EULER step of
   the SimulationManager == u + dt f(u) (dt by least squares); f's compute_rhs returns non-None
   interpolation- and flux-limiter counters (the limiters are in its graph); f eager == f jitted;
   one jax.jvp of f in direction f(u) finite.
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
sys.path.insert(0, E1)                      # read-only import (spec sec. 7.1 / 10)
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402

LANE = "Q10"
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
# source parameters from the case artifact (L011): the exact lambda form written by build_case.py
import re  # noqa: E402
cf = case["forcings"]["custom_forcing"]
m_src = re.fullmatch(r"lambda x, y, z, t: ([0-9.eE+-]+) \* jnp\.exp\(-\(\(x-0\.5\)\*\*2 \+ \(y-0\.5\)\*\*2 "
                     r"\+ \(z-0\.5\)\*\*2\) / ([0-9.eE+-]+)\)", cf["p"])
assert m_src is not None, cf["p"]
SRC_Q0, SRC_TWO_S2 = float(m_src.group(1)), float(m_src.group(2))
SRC_S = float(np.sqrt(SRC_TWO_S2 / 2.0))
assert all(isinstance(cf[k], float) and cf[k] == 0.0 for k in ("rho", "u", "v", "w")), cf
assert num["active_forcings"] == {"is_custom_forcing": True}, num.get("active_forcings")
P_CONT = SRC_Q0 * (2.0 * np.pi)**1.5 * SRC_S**3            # continuum integral of the literal Q0
P_TARGET = 10.0 * 1.975e-3 / 1.2                           # 10 E0 / t_end (lane spec)
DX = 1.0 / N
T0_BG, TS, R0, INV_DELTA = 1.0e-3, 1.0, 0.08, 128.0      # sec. 3
E_BG_NOMINAL = 0.6 * T0_BG / (GAMMA - 1.0) * 1.0          # 9.0e-4 (unit box)
E0_SHARP = (0.6 * TS - 0.6 * T0_BG) / (GAMMA - 1.0) * 4.0 / 3.0 * np.pi * R0**3   # 1.928e-3

out = {"lane": LANE, "N": N, "source_Q0": SRC_Q0, "source_s": SRC_S, "source_P_continuum": P_CONT,
       "source_P_target_10E0_over_tend": P_TARGET, "kappa0": KAPPA0, "mu": MU, "gamma": GAMMA, "R": RGAS, "cp": CP,
       "cv": CV, "CFL": CFL, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
verdicts = {}


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def limits(rho, u, v, w, p, T):
    """sec. 6 formula in numpy (independent of time_step_size.py); each includes CFL."""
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


def tbuf(R):
    return np.asarray(R.interior(R.jxf.simulation_buffers.material_fields.temperature))


def totals(cons):
    c = np.asarray(cons)
    return {"mass": float(c[0].sum() * DX**3), "mom": [float(c[i].sum() * DX**3) for i in (1, 2, 3)],
            "energy": float(c[4].sum() * DX**3)}


def _int(x):
    return None if x is None else int(np.asarray(x))


def stage_info(R):
    """per-stage positivity info of the LAST step (tuple of PositivityStateInformation)."""
    rows = []
    for s in R.jxf.step_information.positivity:
        pc = s.positivity_counter
        rows.append({"interpolation_limiter": _int(pc.interpolation_limiter),
                     "flux_limiter": _int(pc.flux_limiter),
                     "min_density": float(s.min_density), "min_pressure": float(s.min_pressure)})
    return rows


t0 = time.perf_counter()
R = Residual(case, num)
out["build_s"] = time.perf_counter() - t0

# ---------------- positivity setup as JAX-Fluids parsed it ---------------------------------
ps = R.im.numerical_setup.conservatives.positivity
lg = R.im.numerical_setup.output.logging
out["positivity_setup_parsed"] = {k: v for k, v in ps._asdict().items()}
out["logging_setup_parsed"] = {k: v for k, v in lg._asdict().items()}
verdicts["pos_flux_limiter_NASA"] = ps.flux_limiter == "NASA"
verdicts["pos_interpolation_limiter_on"] = ps.is_interpolation_limiter is True
verdicts["log_positivity_every_stage"] = (lg.is_positivity is True) and (lg.is_only_last_stage is False)
print("[pos]", out["positivity_setup_parsed"], out["logging_setup_parsed"], flush=True)

# ---------------- (s) source as JAX-Fluids parsed and evaluates it ------------------------
af = R.im.numerical_setup.active_forcings
out["s_active_forcings_parsed"] = {k: v for k, v in af._asdict().items()}
verdicts["s_is_custom_forcing_true"] = af.is_custom_forcing is True
verdicts["s_only_custom_forcing"] = [k for k, v in af._asdict().items() if v] == ["is_custom_forcing"]
_mf0 = R.jxf.simulation_buffers.material_fields
S_jf = np.asarray(R.sm.forcings_computer.compute_custom_forcing(_mf0.primitives, 0.0))
S_jf_t1 = np.asarray(R.sm.forcings_computer.compute_custom_forcing(_mf0.primitives, 0.7))
_xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
_X, _Y, _Z = np.meshgrid(*_xc, indexing="ij")
Q_np = SRC_Q0 * np.exp(-((_X - 0.5)**2 + (_Y - 0.5)**2 + (_Z - 0.5)**2) / SRC_TWO_S2)
P_DISC_NP = float(Q_np.sum() * DX**3)
P_DISC_JF = float(S_jf[4].sum() * DX**3)
out["s_source"] = {"shape": list(S_jf.shape), "max_abs_rho_u_v_w_slots": float(np.max(np.abs(S_jf[:4]))),
                   "p_slot_vs_numpy_max_abs": float(np.max(np.abs(S_jf[4] - Q_np))),
                   "p_slot_max": float(S_jf[4].max()), "p_slot_min": float(S_jf[4].min()),
                   "time_independent_max_abs(t=0 vs 0.7)": float(np.max(np.abs(S_jf_t1 - S_jf))),
                   "P_discrete_jaxfluids": P_DISC_JF, "P_discrete_numpy": P_DISC_NP,
                   "P_continuum_of_literal": P_CONT, "P_target": P_TARGET,
                   "rel_Pdisc_vs_continuum": P_DISC_JF / P_CONT - 1.0,
                   "rel_Pdisc_vs_target": P_DISC_JF / P_TARGET - 1.0}
verdicts["s_source_shape"] = tuple(S_jf.shape) == (5, N, N, N)
verdicts["s_rho_u_v_w_slots_zero"] = out["s_source"]["max_abs_rho_u_v_w_slots"] == 0.0
verdicts["s_p_slot_vs_numpy(1e-13)"] = out["s_source"]["p_slot_vs_numpy_max_abs"] < 1e-13
verdicts["s_Pdisc_jf_vs_numpy(1e-13)"] = abs(P_DISC_JF / P_DISC_NP - 1.0) < 1e-13
print("[s]", out["s_active_forcings_parsed"], out["s_source"], flush=True)

# ---------------- (a) IC -----------------------------------------------------------------
rho, u, v, w, p = fields(R)
Tb = tbuf(R)
xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
assert all(len(a) == N for a in xc), [a.shape for a in xc]
X, Y, Z = np.meshgrid(*xc, indexing="ij")
r = np.sqrt((X - 0.5)**2 + (Y - 0.5)**2 + (Z - 0.5)**2)
T_ana = T0_BG + (TS - T0_BG) * 0.5 * (1.0 - np.tanh((r - R0) * INV_DELTA))
Eth0 = float((p / (GAMMA - 1.0)).sum() * DX**3)
a_ = {"rho_min": float(rho.min()), "rho_max": float(rho.max()),
      "max_T": float(Tb.max()), "min_T": float(Tb.min()),
      "grid_sampled_analytic_max_T": float(T_ana.max()),
      "abs_maxT_minus_sampled": float(abs(Tb.max() - T_ana.max())),
      "T_vs_numpy_analytic_max_abs": float(np.max(np.abs(Tb - T_ana))),
      "max_abs_p_minus_0.6T": float(np.max(np.abs(p - 0.6 * Tb))),
      "max_abs_uvw": float(max(np.abs(u).max(), np.abs(v).max(), np.abs(w).max())),
      "cell_centre_first": float(xc[0][0]), "cell_centre_spacing": float(xc[0][1] - xc[0][0]),
      "E_thermal_total": Eth0, "E_background_nominal": E_BG_NOMINAL,
      "E0_excl_background": Eth0 - E_BG_NOMINAL, "E0_sharp_sphere_spec": E0_SHARP,
      "E0_rel_vs_sharp": (Eth0 - E_BG_NOMINAL) / E0_SHARP - 1.0,
      "E0_smoothed_expected_rel(pi^2 delta^2/(4 r0^2))": np.pi**2 / INV_DELTA**2 / (4 * R0**2)}
out["a_ic"] = a_
verdicts["a_rho_eq_1_exactly"] = a_["rho_min"] == 1.0 and a_["rho_max"] == 1.0
verdicts["a_maxT_vs_sampled(1e-6)"] = a_["abs_maxT_minus_sampled"] < 1e-6
verdicts["a_minT_1e-3(1e-9)"] = abs(a_["min_T"] - 1e-3) <= 1e-9
verdicts["a_p_eq_0.6T(1e-15)"] = a_["max_abs_p_minus_0.6T"] <= 1e-15
verdicts["a_uvw_zero"] = a_["max_abs_uvw"] == 0.0
verdicts["a_T_field_vs_analytic(1e-12)"] = a_["T_vs_numpy_analytic_max_abs"] < 1e-12
print("[a]", a_, flush=True)

# ---------------- (b) limiter counts at t=0: compute_rhs on the IC -------------------------
cons0 = R.state()
captured = {}
_orig_rhs = R.ss.compute_rhs


def _capturing_rhs(*args, **kw):
    res = _orig_rhs(*args, **kw)
    captured["counter"] = res[1]
    return res


R.ss.compute_rhs = _capturing_rhs          # instance attribute on OUR object only; JAX-Fluids untouched
try:
    f_eager0 = np.asarray(R.f(cons0))       # eager (no jit), so the counter is concrete
finally:
    del R.ss.compute_rhs                    # restore the class method
pc0 = captured["counter"]
out["b_t0_counts_compute_rhs"] = {"interpolation_limiter": _int(pc0.interpolation_limiter),
                                  "flux_limiter": _int(pc0.flux_limiter),
                                  "f_finite": bool(np.isfinite(f_eager0).all())}
verdicts["b_t0_counters_present"] = (pc0.interpolation_limiter is not None) and (pc0.flux_limiter is not None)
print("[b]", out["b_t0_counts_compute_rhs"], flush=True)

# ---------------- (c) first dt ------------------------------------------------------------
kap_jf = np.asarray(R.mm.get_thermal_conductivity(jnp.asarray(Tb), None))
out["c_kappa_custom_vs_numpy_max_rel"] = float(np.max(np.abs(kap_jf - KAPPA0 * Tb**3) / (KAPPA0 * Tb**3)))
cp_jf = float(np.asarray(R.mm.get_specific_heat_capacity(jnp.asarray(Tb), None)).ravel()[0])
out["c_their_cp"] = cp_jf
lim0 = {k: float(v) for k, v in limits(rho, u, v, w, p, Tb).items()}
tot0 = totals(cons0)
# JAX-Fluids computes dt AFTER the RK stages from the NEW state and stores it for the NEXT step
# (simulation_manager.py:611-628 at 819edcd); step 1 uses the dt computed at initialisation.
dt_init = R.dt
formula_min = min(lim0["dt_acoustic"], lim0["dt_viscous"], lim0["dt_heat_cp"])
binding0 = min(("acoustic", lim0["dt_acoustic"]), ("viscous", lim0["dt_viscous"]),
               ("heat_cp", lim0["dt_heat_cp"]), key=lambda z: z[1])[0]
R.advance(1)
st1 = stage_info(R)
dt_stored1 = R.dt
f1 = fields(R)
lim1 = {k: float(v) for k, v in limits(*f1, tbuf(R)).items()}
formula_min1 = min(lim1["dt_acoustic"], lim1["dt_viscous"], lim1["dt_heat_cp"])
out["c_first_step"] = {"their_dt_used_by_step1": dt_init, **lim0,
                       "formula_min_(acoustic,viscous,heat_cp)": formula_min,
                       "rel_their_vs_formula": abs(dt_init - formula_min) / formula_min,
                       "binding": binding0,
                       "ratio_acoustic_over_heat_cp": lim0["dt_acoustic"] / lim0["dt_heat_cp"],
                       "ratio_viscous_over_heat_cp": lim0["dt_viscous"] / lim0["dt_heat_cp"],
                       "after_step1": {"their_stored_dt": dt_stored1, **lim1,
                                       "rel_their_vs_formula": abs(dt_stored1 - formula_min1) / formula_min1}}
verdicts["c_their_dt_eq_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_formula"] < 1e-10
verdicts["c_after_step1_dt_eq_formula(1e-10)"] = out["c_first_step"]["after_step1"]["rel_their_vs_formula"] < 1e-10
verdicts["c_binding_heat_cp"] = binding0 == "heat_cp"
verdicts["c_kappa_custom(1e-13)"] = out["c_kappa_custom_vs_numpy_max_rel"] < 1e-13
verdicts["c_their_cp_eq_1.5"] = abs(cp_jf - CP) < 1e-14
print("[c]", out["c_first_step"], flush=True)

# ---------------- (d) 20 steps ------------------------------------------------------------
dts = [dt_init]                          # dts[k] = dt USED by step k+1 (stored before it)
stages = [st1]
for _ in range(NSTEPS - 1):
    dts.append(R.dt); R.advance(1); stages.append(stage_info(R))
assert len(dts) == NSTEPS
u20 = R.state(); c20 = np.asarray(u20); tot20 = totals(c20)
rho20, u20_, v20_, w20_, p20 = fields(R)
T20 = tbuf(R)
cnt_i = [s["interpolation_limiter"] for st in stages for s in st]
cnt_f = [s["flux_limiter"] for st in stages for s in st]
out["d_20_steps"] = {"t": R.t, "dts": dts, "finite": bool(np.isfinite(c20).all()),
                     "mass_rel": (tot20["mass"] - tot0["mass"]) / abs(tot0["mass"]),
                     "energy_rel_incl_background": (tot20["energy"] - tot0["energy"]) / abs(tot0["energy"]),
                     "energy_gain": tot20["energy"] - tot0["energy"],
                     "P_discrete_times_t": P_DISC_JF * R.t,
                     "energy_budget_residual_rel": (tot20["energy"] - tot0["energy"] - P_DISC_JF * R.t)
                                                   / (P_DISC_JF * R.t),
                     "sum_dts_vs_t_rel": abs(sum(dts) - R.t) / R.t,
                     "energy0": tot0["energy"], "energy20": tot20["energy"],
                     "mom_abs": tot20["mom"], "mom0_abs": tot0["mom"],
                     "mom_over_mass0": [m / tot0["mass"] for m in tot20["mom"]],
                     "stages_per_step": [len(st) for st in stages],
                     "limiter_counts_sum_all_stages": {"interpolation": int(sum(x or 0 for x in cnt_i)),
                                                       "flux": int(sum(x or 0 for x in cnt_f))},
                     "min_density_stages": float(min(s["min_density"] for st in stages for s in st)),
                     "min_pressure_stages": float(min(s["min_pressure"] for st in stages for s in st)),
                     "min_rho": float(rho20.min()), "max_T": float(T20.max()),
                     "min_p": float(p20.min()),
                     "max_mach": float(np.max(np.sqrt(u20_**2 + v20_**2 + w20_**2)
                                              / np.sqrt(GAMMA * p20 / rho20)))}
verdicts["d_finite"] = out["d_20_steps"]["finite"]
verdicts["d_energy_budget(<1e-6)"] = abs(out["d_20_steps"]["energy_budget_residual_rel"]) < 1e-6
verdicts["d_sum_dts_eq_t(1e-12)"] = out["d_20_steps"]["sum_dts_vs_t_rel"] < 1e-12
verdicts["d_3_stage_infos_per_step"] = all(len(st) == 3 for st in stages)
verdicts["d_counters_non_None"] = all(x is not None for x in cnt_i + cnt_f)
print("[d]", out["d_20_steps"], flush=True)

# ---------------- (e) E1 wrapper check 0 with CUSTOM kappa + limiters, and jvp -------------
try:
    fj = jax.jit(R.f)
    fu = fj(u20)
    # counters of the wrapper's own compute_rhs call on u20 (eager), and eager == jit
    captured.clear()
    R.ss.compute_rhs = _capturing_rhs
    try:
        f_eager = np.asarray(R.f(u20))
    finally:
        del R.ss.compute_rhs
    pcw = captured["counter"]
    RE = Residual(case, make_numerical_setup(num, "C", integrator="EULER"))
    pse = RE.im.numerical_setup.conservatives.positivity
    RE.set_state_from(R)
    u_new = RE.advance(1)
    diff = np.asarray(u_new - u20).ravel(); fv = np.asarray(fu).ravel()
    dt_fit = float(diff @ fv / (fv @ fv))
    _, jv = jax.jvp(R.f, (u20,), (fu,))
    S20 = np.asarray(R.sm.forcings_computer.compute_custom_forcing(
        R.jxf.simulation_buffers.material_fields.primitives, R.t)).ravel()
    out["e_check0"] = {"dt_used_by_euler_step": R.dt, "dt_fit": dt_fit,
                       "rel_dt_fit_vs_dt": abs(dt_fit - R.dt) / R.dt,
                       "rel_err_with_dt_used": rel(diff / R.dt, fv),
                       "rel_err_with_dt_fit": rel(diff / dt_fit, fv),
                       "EXPECTED_FAIL_reason": "e1_wrapper f passes no forcing_buffers; the EULER step adds the source",
                       "rel_err_euler_vs_f_plus_S(dt used)": rel(diff / R.dt, fv + S20),
                       "norm_S_over_norm_f": float(np.linalg.norm(S20) / np.linalg.norm(fv)),
                       "euler_setup_positivity": {k: v for k, v in pse._asdict().items()},
                       "wrapper_counters": {"interpolation_limiter": _int(pcw.interpolation_limiter),
                                            "flux_limiter": _int(pcw.flux_limiter)},
                       "euler_step_stage_counters": stage_info(RE),
                       "f_eager_vs_jit_rel": rel(f_eager.ravel(), fv),
                       "f_finite": bool(np.isfinite(fv).all()),
                       "jvp_finite": bool(np.isfinite(np.asarray(jv)).all()),
                       "jvp_norm": float(jnp.linalg.norm(jv)), "f_norm": float(np.linalg.norm(fv))}
    verdicts["e_check0(<1e-11)"] = out["e_check0"]["rel_err_with_dt_fit"] < 1e-11
    verdicts["e_euler_eq_u_plus_dt(f+S)(<1e-11)"] = out["e_check0"]["rel_err_euler_vs_f_plus_S(dt used)"] < 1e-11
    verdicts["e_wrapper_limiters_in_graph"] = (pcw.interpolation_limiter is not None) and (pcw.flux_limiter is not None)
    verdicts["e_euler_setup_same_positivity"] = pse == ps
    verdicts["e_f_eager_eq_jit(1e-13)"] = out["e_check0"]["f_eager_vs_jit_rel"] < 1e-13
    verdicts["e_jvp_finite"] = out["e_check0"]["jvp_finite"]
except Exception as e:
    out["e_check0"] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    verdicts["e_check0(<1e-11)"] = False
print("[e]", out["e_check0"], flush=True)

out["verdicts"] = {k: bool(v) for k, v in verdicts.items()}
EXPECTED_FAIL = {"e_check0(<1e-11)"}                      # by design (no forcing_buffers in e1_wrapper)
out["expected_fail_verdicts"] = {k: out["verdicts"].get(k) for k in EXPECTED_FAIL}
out["all_pass"] = all(v for k, v in out["verdicts"].items() if k not in EXPECTED_FAIL)
out["energy_budget_pass"] = out["verdicts"]["d_energy_budget(<1e-6)"]
json.dump(out, open(os.path.join(OUT, "tables", "preflight.json"), "w"), indent=1, default=str)
print("VERDICTS", out["verdicts"], flush=True)
print("ALL_PASS (excl. expected-fail E1 check)", out["all_pass"], " expected-fail:", out["expected_fail_verdicts"],
      flush=True)
print("ENERGY_BUDGET_PASS", out["energy_budget_pass"], out["d_20_steps"]["energy_budget_residual_rel"], flush=True)
print("wrote", os.path.join(OUT, "tables", "preflight.json"))

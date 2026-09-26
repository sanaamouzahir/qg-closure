"""P3 physics-variety pre-flight of ONE try (P3_SPEC "Per case", P3_DESIGN sec. 0-1), CPU, 32^3.
Generalises the P2 lane-K1 preflight.py (same structure, same E1 check 0).  Writes <run>/preflight/N32/tables/preflight.json.

Which try: the unique setup/case_<lane>_32.json of this run -> p3_cases.by_lane(lane) (single source of the IC, L009).
a. IC through JAX-Fluids' own InitializationManager (built by the E1 Residual) vs p3_cases.ic_numpy evaluated at OUR
   cell centres (i+0.5)/N -- an independent implementation of the same formulas (numpy, never eval of the lambda
   strings; L008): rho, u, v, w, p and their temperature buffer T, max|jf - numpy| / max|numpy| <= 1e-12 (fields that
   are identically zero in the design must be exactly 0).  Also: their cell centres == ours (<= 1e-15), their T ==
   p/(rho R) of their primitives (<= 1e-13 rel), energy budget at t=0 (E_thermal, E_kinetic, totals).
b. Positivity: the setup the managers were built with (read back from their NumericalSetup), and the limiter counts
   at t=0 (compute_rhs on the IC, counter captured) and per RK stage of the first steps (is_only_last_stage false ->
   3 entries per step).
c. dt of step 1 (the dt computed at initialisation) vs the sec.-6 formula (P3_DESIGN sec. 0) on (i) their fields and
   (ii) the numpy IC (p3_cases.dt_limits): acoustic, viscous, heat with c_p (their routine) and heat with c_v, all x CFL
   (rel <= 1e-10).  Also the dt stored after step 1 vs the formula on the post-step fields.  kappa(T) through their
   CUSTOM path vs kappa_law.parse_kappa(case string); the parsed law must equal p3_cases' (kappa0, 3).
   The binding limit is RECORDED (not a verdict: P3 cases may start acoustic- or heat-bound).
d. 20 RK3 steps: finiteness; mass, momentum (/mass0) and total energy relative change <= 1e-12 (periodic
   conservative finite volumes: round-off only); 3 stage infos per step; counters non-None.
e. E1 check 0 with CUSTOM kappa AND both limiters active (kept unchanged from P2): one EULER step of the
   SimulationManager == u + dt f(u) (dt by least squares); f's compute_rhs returns non-None limiter counters;
   f eager == f jitted; one jax.jvp of f in direction f(u) finite.
"""
import glob, json, os, re, sys, time, traceback
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)                         # <run> holds setup/, preflight/, tables/, ...
EXPERIMENTS = HERE                                       # walk up to experiments/ (no fixed ../ count)
while os.path.basename(EXPERIMENTS) != "experiments":
    if os.path.dirname(EXPERIMENTS) == EXPERIMENTS:
        raise RuntimeError(f"no 'experiments' folder above {HERE}")
    EXPERIMENTS = os.path.dirname(EXPERIMENTS)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")  # e1_wrapper.py lives here
sys.path.insert(0, E1_CODE)                     # read-only import
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402
sys.path.insert(0, HERE)
from kappa_law import parse_kappa, kappa_of  # noqa: E402  (single source of kappa(T), L009)
import p3_cases  # noqa: E402  (single source of the P3 IC, L009)

N = 32
NSTEPS = 20
TOL_STATE = 1e-12
TOL_DT = 1e-10
TOL_CONS = 1e-12


def find_case(n):
    c = glob.glob(os.path.join(RUN_ROOT, "setup", f"case_*_{n}.json"))
    if len(c) != 1:
        raise RuntimeError(f"expected exactly one setup/case_*_{n}.json, found {c}")
    lane = re.fullmatch(rf"case_(.+)_{n}\.json", os.path.basename(c[0])).group(1)
    return c[0], lane


CASE_JSON, LANE = find_case(N)
FAM, TRY = p3_cases.by_lane(LANE)
SP = p3_cases.spec(FAM, TRY)
OUT = os.path.join(RUN_ROOT, "preflight", f"N{N}")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
case = json.load(open(CASE_JSON))
case["general"]["save_path"] = os.path.join(OUT, "output")
num = json.load(open(os.path.join(RUN_ROOT, "setup", "numerical_setup.json")))
assert make_numerical_setup(num, "C") == num, "numerical_setup.json is not term set C"

eos = case["material_properties"]["equation_of_state"]
GAMMA, RGAS = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
CV = RGAS / (GAMMA - 1.0); CP = GAMMA * CV
MU = float(case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
kstr = case["material_properties"]["transport"]["thermal_conductivity"]["value"]
KAPPA0, KAPPA_EXP = parse_kappa(kstr)
CFL = float(num["conservatives"]["time_integration"]["CFL"])
DX = 1.0 / N

out = {"lane": LANE, "family": FAM, "try": TRY, "case": SP["case"], "N": N, "kappa": kstr, "kappa0": KAPPA0,
       "kappa_exp": KAPPA_EXP, "mu": MU, "gamma": GAMMA, "R": RGAS, "cp": CP, "cv": CV, "CFL": CFL,
       "jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "case_json": CASE_JSON}
verdicts = {}


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def limits(rho, u, v, w, p, T):
    """sec. 6 formula in numpy on the given fields (kappa via kappa_law); each includes CFL."""
    c = np.sqrt(GAMMA * p / rho)
    kap = kappa_of(T, KAPPA0, KAPPA_EXP)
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

# ---------------- (a) IC vs the independent numpy analytic ----------------------------------
rho, u, v, w, p = fields(R)
Tb = tbuf(R)
xc_jf = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
assert all(len(a) == N for a in xc_jf), [a.shape for a in xc_jf]
xc = p3_cases.cell_centres(N)
X, Y, Z = np.meshgrid(xc, xc, xc, indexing="ij")
ana = p3_cases.ic_numpy(FAM, X, Y, Z)
jf = {"rho": rho, "u": u, "v": v, "w": w, "p": p, "T": Tb}
a_ = {"cell_centres_max_abs_vs_(i+0.5)/N": float(max(np.max(np.abs(a - xc)) for a in xc_jf))}
verdicts["a_cell_centres_eq_ours(1e-15)"] = a_["cell_centres_max_abs_vs_(i+0.5)/N"] <= 1e-15
for k in ("rho", "u", "v", "w", "p", "T"):
    scale = float(np.max(np.abs(ana[k])))
    d = float(np.max(np.abs(jf[k] - ana[k])))
    a_[f"{k}_min_max_jf"] = [float(jf[k].min()), float(jf[k].max())]
    a_[f"{k}_min_max_numpy"] = [float(ana[k].min()), float(ana[k].max())]
    a_[f"{k}_max_abs_diff"] = d
    if scale == 0.0:
        a_[f"{k}_rel"] = None
        verdicts[f"a_{k}_exactly_zero"] = d == 0.0
    else:
        a_[f"{k}_rel"] = d / scale
        verdicts[f"a_{k}_vs_numpy(1e-12)"] = d / scale <= TOL_STATE
a_["T_buffer_vs_p/(rho R)_max_rel"] = float(np.max(np.abs(Tb - p / (rho * RGAS)) / np.abs(Tb)))
verdicts["a_T_buffer_eq_p/(rho R)(1e-13)"] = a_["T_buffer_vs_p/(rho R)_max_rel"] <= 1e-13
a_["E_thermal"] = float((p / (GAMMA - 1.0)).sum() * DX**3)
a_["E_kinetic"] = float((0.5 * rho * (u**2 + v**2 + w**2)).sum() * DX**3)
a_["max_mach_jf"] = float(np.max(np.sqrt(u**2 + v**2 + w**2) / np.sqrt(GAMMA * p / rho)))
a_["max_mach_numpy"] = p3_cases.max_mach(ana)
out["a_ic"] = a_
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
    f_eager0 = np.asarray(R.f(cons0))
finally:
    del R.ss.compute_rhs
pc0 = captured["counter"]
out["b_t0_counts_compute_rhs"] = {"interpolation_limiter": _int(pc0.interpolation_limiter),
                                  "flux_limiter": _int(pc0.flux_limiter),
                                  "f_finite": bool(np.isfinite(f_eager0).all())}
verdicts["b_t0_counters_present"] = (pc0.interpolation_limiter is not None) and (pc0.flux_limiter is not None)
verdicts["b_t0_f_finite"] = out["b_t0_counts_compute_rhs"]["f_finite"]
print("[b]", out["b_t0_counts_compute_rhs"], flush=True)

# ---------------- (c) first dt ------------------------------------------------------------
kap_jf = np.asarray(R.mm.get_thermal_conductivity(jnp.asarray(Tb), None))
out["c_kappa_custom_vs_numpy_max_rel"] = float(np.max(np.abs(kap_jf - kappa_of(Tb, KAPPA0, KAPPA_EXP))
                                                      / kappa_of(Tb, KAPPA0, KAPPA_EXP)))
cp_jf = float(np.asarray(R.mm.get_specific_heat_capacity(jnp.asarray(Tb), None)).ravel()[0])
out["c_their_cp"] = cp_jf
lim0 = {k: float(v) for k, v in limits(rho, u, v, w, p, Tb).items()}
lim_np = p3_cases.dt_limits(ana, N, SP["kappa0"], cfl=CFL)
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
                       "numpy_ic_limits(p3_cases.dt_limits)": lim_np,
                       "rel_their_vs_numpy_ic_formula": abs(dt_init - lim_np["dt"]) / lim_np["dt"],
                       "rel_each_limit_their_fields_vs_numpy_ic": {
                           q: abs(lim0[f"dt_{q}"] - lim_np[q]) / lim_np[q]
                           for q in ("acoustic", "viscous", "heat_cp", "heat_cv")},
                       "binding": binding0, "binding_numpy_ic": lim_np["binding"],
                       "ratio_acoustic_over_heat_cp": lim0["dt_acoustic"] / lim0["dt_heat_cp"],
                       "after_step1": {"their_stored_dt": dt_stored1, **lim1,
                                       "rel_their_vs_formula": abs(dt_stored1 - formula_min1) / formula_min1}}
verdicts["c_their_dt_eq_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_formula"] < TOL_DT
verdicts["c_their_dt_eq_numpy_ic_formula(1e-10)"] = out["c_first_step"]["rel_their_vs_numpy_ic_formula"] < TOL_DT
verdicts["c_after_step1_dt_eq_formula(1e-10)"] = out["c_first_step"]["after_step1"]["rel_their_vs_formula"] < TOL_DT
verdicts["c_binding_same_both_paths"] = binding0 == lim_np["binding"]
verdicts["c_kappa_custom(1e-13)"] = out["c_kappa_custom_vs_numpy_max_rel"] < 1e-13
verdicts["c_kappa_law_eq_p3_cases"] = (KAPPA0 == SP["kappa0"]) and (KAPPA_EXP == p3_cases.KAPPA_EXP)
verdicts["c_their_cp_eq_1.5"] = abs(cp_jf - CP) < 1e-14 and abs(CP - p3_cases.CP) < 1e-14
print("[c]", out["c_first_step"], flush=True)

# ---------------- (d) 20 steps ------------------------------------------------------------
dts = [dt_init]
stages = [st1]
for _ in range(NSTEPS - 1):
    dts.append(R.dt); R.advance(1); stages.append(stage_info(R))
assert len(dts) == NSTEPS
u20 = R.state(); c20 = np.asarray(u20); tot20 = totals(c20)
rho20, u20_, v20_, w20_, p20 = fields(R)
T20 = tbuf(R)
cnt_i = [s["interpolation_limiter"] for st in stages for s in st]
cnt_f = [s["flux_limiter"] for st in stages for s in st]
mass_rel = (tot20["mass"] - tot0["mass"]) / abs(tot0["mass"])
e_rel = (tot20["energy"] - tot0["energy"]) / abs(tot0["energy"])
mom_rel = [(m1 - m0) / tot0["mass"] for m1, m0 in zip(tot20["mom"], tot0["mom"])]
out["d_20_steps"] = {"t": R.t, "dts": dts, "finite": bool(np.isfinite(c20).all()),
                     "mass_rel": mass_rel, "energy_rel": e_rel,
                     "energy0": tot0["energy"], "energy20": tot20["energy"],
                     "mom_abs": tot20["mom"], "mom0_abs": tot0["mom"], "dmom_over_mass0": mom_rel,
                     "stages_per_step": [len(st) for st in stages],
                     "limiter_counts_sum_all_stages": {"interpolation": int(sum(x or 0 for x in cnt_i)),
                                                       "flux": int(sum(x or 0 for x in cnt_f))},
                     "min_density_stages": float(min(s["min_density"] for st in stages for s in st)),
                     "min_pressure_stages": float(min(s["min_pressure"] for st in stages for s in st)),
                     "min_rho": float(rho20.min()), "max_T": float(T20.max()), "min_T": float(T20.min()),
                     "min_p": float(p20.min()),
                     "max_mach": float(np.max(np.sqrt(u20_**2 + v20_**2 + w20_**2)
                                              / np.sqrt(GAMMA * p20 / rho20)))}
verdicts["d_finite"] = out["d_20_steps"]["finite"]
verdicts["d_3_stage_infos_per_step"] = all(len(st) == 3 for st in stages)
verdicts["d_counters_non_None"] = all(x is not None for x in cnt_i + cnt_f)
verdicts["d_mass_conserved(1e-12)"] = bool(np.isfinite(mass_rel) and abs(mass_rel) <= TOL_CONS)
verdicts["d_energy_conserved(1e-12)"] = bool(np.isfinite(e_rel) and abs(e_rel) <= TOL_CONS)
verdicts["d_momentum_conserved(1e-12 of mass0)"] = bool(all(np.isfinite(m) and abs(m) <= TOL_CONS for m in mom_rel))
print("[d]", out["d_20_steps"], flush=True)

# ---------------- (e) E1 wrapper check 0 with CUSTOM kappa + limiters, and jvp -------------
try:
    fj = jax.jit(R.f)
    fu = fj(u20)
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
    out["e_check0"] = {"dt_used_by_euler_step": R.dt, "dt_fit": dt_fit,
                       "rel_dt_fit_vs_dt": abs(dt_fit - R.dt) / R.dt,
                       "rel_err_with_dt_used": rel(diff / R.dt, fv),
                       "rel_err_with_dt_fit": rel(diff / dt_fit, fv),
                       "euler_setup_positivity": {k: v for k, v in pse._asdict().items()},
                       "wrapper_counters": {"interpolation_limiter": _int(pcw.interpolation_limiter),
                                            "flux_limiter": _int(pcw.flux_limiter)},
                       "euler_step_stage_counters": stage_info(RE),
                       "f_eager_vs_jit_rel": rel(f_eager.ravel(), fv),
                       "f_finite": bool(np.isfinite(fv).all()),
                       "jvp_finite": bool(np.isfinite(np.asarray(jv)).all()),
                       "jvp_norm": float(jnp.linalg.norm(jv)), "f_norm": float(np.linalg.norm(fv))}
    verdicts["e_check0(<1e-11)"] = out["e_check0"]["rel_err_with_dt_fit"] < 1e-11
    verdicts["e_wrapper_limiters_in_graph"] = (pcw.interpolation_limiter is not None) and (pcw.flux_limiter is not None)
    verdicts["e_euler_setup_same_positivity"] = pse == ps
    verdicts["e_f_eager_eq_jit(1e-13)"] = out["e_check0"]["f_eager_vs_jit_rel"] < 1e-13
    verdicts["e_jvp_finite"] = out["e_check0"]["jvp_finite"]
except Exception as e:
    out["e_check0"] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    verdicts["e_check0(<1e-11)"] = False
print("[e]", out["e_check0"], flush=True)

out["verdicts"] = {k: bool(v) for k, v in verdicts.items()}
out["all_pass"] = all(out["verdicts"].values())
json.dump(out, open(os.path.join(OUT, "tables", "preflight.json"), "w"), indent=1, default=str)
print("VERDICTS", out["verdicts"], flush=True)
print("ALL_PASS", out["all_pass"], flush=True)
print("wrote", os.path.join(OUT, "tables", "preflight.json"))
sys.exit(0 if out["all_pass"] else 4)

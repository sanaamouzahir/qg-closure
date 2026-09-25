"""P2 lane K0 NaN triage (CPU): step-by-step state after each RK3 step at 32^3 and 64^3 (first 6 steps).

Pre-flight job 23692321 found non-finite fields after step 1 with constant kappa.  Per step this records:
number of non-finite cells (rho, p, T), min p / min T / min rho over finite cells with the radius of the min p
cell, the positivity info of the 3 stages (min density/pressure, limiter counts), and the stored dt.
Also at t=0: the heat-flux term alone (their compute_rhs with only is_heat_flux) -> energy-rhs sign in the cold
background (r > r0 + 4 delta): max |rhs_E| there and the minimum of E + dt*rhs_E (explicit-Euler positivity probe).
Writes <run>/triage/tables/triage_<N>.json (layout v2; h5 under <run>/triage/output/).  Pure diagnosis; no numerics changed.
"""
import copy, json, os, sys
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
sys.path.insert(0, E1_CODE)
from e1_wrapper import Residual  # noqa: E402

OUT = os.path.join(RUN_ROOT, "triage"); os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)   # layout v2
num = json.load(open(os.path.join(RUN_ROOT, "setup", "numerical_setup.json")))


def radius_grid(R, N):
    xc = [np.asarray(a).ravel() for a in R.sm.domain_information.get_global_cell_centers()]
    X, Y, Z = np.meshgrid(*xc, indexing="ij")
    return np.sqrt((X - .5)**2 + (Y - .5)**2 + (Z - .5)**2)


def snap(R, r):
    mf = R.jxf.simulation_buffers.material_fields; ei = R.sm.equation_information
    P = np.asarray(R.interior(mf.primitives)); T = np.asarray(R.interior(mf.temperature))
    rho, p = P[ei.ids_mass], P[ei.ids_energy]
    bad = ~(np.isfinite(rho) & np.isfinite(p) & np.isfinite(T))
    fin = ~bad
    d = {"t": R.t, "dt_stored": R.dt, "n_nonfinite": int(bad.sum()),
         "r_nonfinite_min": float(r[bad].min()) if bad.any() else None,
         "r_nonfinite_max": float(r[bad].max()) if bad.any() else None,
         "min_p": float(p[fin].min()), "r_min_p": float(r[fin][np.argmin(p[fin])]),
         "n_p_le_0": int((p[fin] <= 0).sum()), "min_T": float(T[fin].min()), "max_T": float(T[fin].max()),
         "min_rho": float(rho[fin].min())}
    try:
        d["stages"] = [{"min_rho": float(s.min_density), "min_p": float(s.min_pressure),
                        "n_interp": None if s.positivity_counter.interpolation_limiter is None else int(s.positivity_counter.interpolation_limiter),
                        "n_flux": None if s.positivity_counter.flux_limiter is None else int(s.positivity_counter.flux_limiter)}
                       for s in R.jxf.step_information.positivity]
    except Exception as e:  # noqa: BLE001
        d["stages"] = str(e)
    return d


for N in (32, 64):
    case = json.load(open(os.path.join(RUN_ROOT, "setup", f"case_K0_{N}.json")))
    case["general"]["save_path"] = os.path.join(OUT, "output", f"h5_{N}")
    res = {"N": N}
    # heat-flux-only rhs at t=0
    nh = copy.deepcopy(num)
    nh["active_physics"].update({"is_convective_flux": False, "is_viscous_flux": False, "is_heat_flux": True})
    RH = Residual(case, nh)
    r = radius_grid(RH, N)
    u0 = RH.state(); fh = np.asarray(RH.f(u0))
    E0 = np.asarray(u0)[4]; rE = fh[4]
    cold = r > 0.08 + 4.0 / 128.0
    dt0 = RH.dt
    trial = E0 + dt0 * rE
    res["heat_only_t0"] = {"dt0": dt0, "max_abs_rhsE_cold": float(np.abs(rE[cold]).max()),
                           "min_rhsE_cold": float(rE[cold].min()), "r_min_rhsE_cold": float(r[cold][np.argmin(rE[cold])]),
                           "E_background": float(E0[cold].max()),
                           "min_E_plus_dt_rhsE": float(trial.min()), "r_min_E_plus_dt_rhsE": float(r.ravel()[np.argmin(trial)]),
                           "n_cells_E_plus_dt_rhsE_le_0": int((trial <= 0).sum()),
                           "rhsE_along_x_axis_from_centre": [float(v) for v in rE[N // 2:, N // 2, N // 2]],
                           "E_along_x_axis_from_centre": [float(v) for v in E0[N // 2:, N // 2, N // 2]]}
    print(N, "heat-only", {k: v for k, v in res["heat_only_t0"].items() if "along" not in k}, flush=True)
    R = Residual(case, num)
    r = radius_grid(R, N)
    rows = [snap(R, r)]
    for k in range(6):
        R.advance(1); rows.append(snap(R, r)); print(N, "step", k + 1, rows[-1], flush=True)
        if rows[-1]["n_nonfinite"] > 0 and k >= 2:
            break
    res["steps"] = rows
    json.dump(res, open(os.path.join(OUT, "tables", f"triage_{N}.json"), "w"), indent=1, default=str)
print("done")

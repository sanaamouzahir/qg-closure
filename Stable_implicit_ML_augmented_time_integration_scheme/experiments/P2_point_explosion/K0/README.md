# P2 point explosion, lane K0 (constant kappa = 0.216, mu = 1.0e-6)

Variant lane of the P2 set (`../P2_VARIANTS_SPEC.md`, row K0). Baseline = lane C3_mu1em6 (`../C3_mu1em6/`).
Everything is identical to the baseline except the conductivity law.

## The one change: kappa = 0.216*T**3 -> kappa = 0.216 (constant)
- Case files: `thermal_conductivity` CUSTOM `"value": 0.216` (a JSON float).
- Why: with constant kappa, alpha = kappa/(rho c_v) is proportional to 1/rho. It GROWS as the Sedov core empties.
  So the conduction stiffness may grow instead of decaying, and dt may collapse
  (baseline min rho ~0.07; pure blast 0.014 -> alpha_cv ~ 17 -> heat dt ~ 7e-7).
- The reader accepts a float. JAX-Fluids 819edcd `read_material_manager.py:305-317` reads the CUSTOM value as
  `(float, str)`. A float goes through `create_wrapper_for_callable(..., is_scalar=True)` and returns the scalar 0.216
  (`setup_reader.py:168-207`). The float `dynamic_viscosity` uses the same path.

## Code changes vs `../C3_mu1em6/` (kappa law + labels + paths + expected numbers only)
Every place that evaluates kappa(T) now uses the case file's law (grep for `T**3` / `**3` done in all four .py files):
- `build_case.py`: `KAPPA0 = 0.216` written as the float CUSTOM value (was the string `"lambda T: 0.216 * T**3"`); `LANE = "K0"`.
- `preflight.py`: asserts the case value is a float; `kappa_law(T) = 0.216` (constant) in the numpy dt limits and in the
  check of their CUSTOM kappa against numpy. Records the shape of their returned kappa.
- `run_pilot.py`: asserts a float case value; the per-step jitted reduction uses `kappa0 * ones_like(T)`
  (feeds max alpha_cv / alpha_cp and the heat dt limits in `steps.csv`). Writes `kappa_law: "constant"` to `run_meta.json`.
- `diagnostics.py`: `kappa_of_T()` follows `run_meta["kappa_law"]` (asserts `constant` and the float value equal to kappa0);
  alpha, lambda_diff and the heat dt limits use it. Convention strings updated.
- Slurm job names `p2_K0_*`, lane path, `deploy.sh` target path. `numerical_setup.json` is a byte copy of the baseline's.
- The E1-wrapper check in `preflight.py` is kept unchanged (not required in variant lanes).
- The 3.5 h wall-budget loop guard in `run_pilot.py` is unchanged: if dt collapses, the loop stops cleanly and the
  post-steps (snapshot conversion, t_f, diagnostics) run on whatever outputs exist.

## Expected first-step limits (CFL 0.5 incl.). At t = 0 rho = 1, so alpha is UNIFORM (0.144 c_p, 0.24 c_v)
| quantity | 32^3 | 64^3 |
|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 |
| heat dt (c_p) = 0.05 dx^2 c_p/kappa | 3.3908e-4 | 8.4771e-5 (spec 8.48e-5) |
| heat dt (c_v) | 2.0345e-4 | 5.0863e-5 |
| viscous dt | 104.6 | 26.2 |
| lambda_diff/lambda_ac (c_v) | 30.7 | 61.4 |

Heat (c_p) binds at t = 0, same as the baseline. The t=0 numbers equal the baseline's because max T ~ 1 there.

## Jobs
(filled in after the runs)

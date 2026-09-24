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
- Pre-flight job 23692321 (CPU, 32^3, node1614): **FAILED (deviation; GPU run not launched).** `build_case --check` IDENTICAL.
  - IC passes (rho = 1, max T = sampled 0.9999987, min T = 1e-3, p = 0.6 T, v = 0). Limiter counts 0 at t=0.
  - First dt 3.390842e-4 = heat (c_p), rel 1.6e-15 vs the formula (acoustic 5.2083e-3, x15.4; heat c_v 2.0345e-4; viscous 104.6).
  - Stage 1 of step 1: min p = -2.65e-4. Stage 2: 48 interpolation-limiter hits. After step 1: 1808 non-finite cells
    (r = 0.027-0.267). Their dt stays 3.39e-4 for steps 2-4, then becomes -0.0 (finite). The E1 check then fails (division by dt = 0).
- Triage job 23692778 (CPU, `triage_nan.py`): a heat-flux-only rhs at t=0 (convection and viscosity off).
  - 32^3: the energy rhs in the cold gas (r > r0 + 4 delta) is negative, min -3.83 at r = 0.142 (outside the hot sphere).
    E + dt rhs_E < 0 in 48 cells (min -3.98e-4; background E 9e-4). These are the same 48 cells the limiter hit.
  - 64^3: min rhs_E in the cold gas is -2.33 (r = 0.118), and E + dt rhs_E stays > 0 (min 7.6e-4). The full scheme runs 6 finite steps.
  - Reading: at 32^3 the T step (delta = dx/4, contrast 1e3) is under-resolved. The heat-flux gradient stencil then drains cold
    cells next to the front. With constant kappa the cold gas has kappa = 0.216; the baseline has 0.216 T^3 ~ 2e-10 there.
    So this is a blow-up of the discretisation, not a code bug.
- Guard fix in `run_pilot.py` (L018): abort also when dt <= 0 or any per-step reduction is non-finite
  (at 32^3 the fields were NaN while dt stayed finite and then became -0.0, which isfinite(dt) misses).
- Pre-flight job 23693071 (CPU, **64^3**, `P2_K0_preflight64.slurm`, same checks): all 25 checks pass (`all_pass` true).
  - First dt 8.477105e-5 = heat (c_p) = 0.05 dx^2 c_p/kappa exactly (rel 1.6e-15). Acoustic 2.6042e-3 (x30.7), heat c_v 5.0863e-5, viscous 26.16.
  - Stored dt after step 1 vs the formula: 1.6e-15. Their kappa is a scalar, equal to 0.216 (rel 0).
  - 20 steps finite (t = 1.693e-3). Mass rel -2.2e-16, energy (incl. background) rel -6.0e-16, momentum/mass0 < 4.4e-22.
    Limiter counts 0 in all 60 stages. Min p over stages 5.07e-4. Max T 0.927, min rho 0.9977, max Mach 0.036.
  - E1 wrapper: EULER-step rel err 5.3e-14; fitted dt vs dt 6.4e-16; limiter counters present; eager vs jit 3.4e-15; jvp finite.
- 64^3 GPU run: NOT launched (STOP on the 32^3 deviation, pending a decision).

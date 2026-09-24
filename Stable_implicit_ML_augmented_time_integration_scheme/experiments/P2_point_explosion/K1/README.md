# P2 point explosion, lane K1 (kappa = 0.216*T, exponent 1; mu = 1.0e-6)

Variant lane of the P2 set (`../P2_VARIANTS_SPEC.md`, row K1). Baseline = lane C3_mu1em6 (`../C3_mu1em6/`).
Spec: `../P2_SPEC.md` (sec. 8 diagnostics, sec. 10 rules).

## The one change: kappa = 0.216*T**3 -> 0.216*T
- Why (spec row): weaker temperature sensitivity. The conduction stiffness should decay more slowly as the core cools.
  Compare the lambda-ratio history and the T = 0.1 front with the baseline.
- Case file: `thermal_conductivity` CUSTOM `"lambda T: 0.216 * T"`. Everything else equals the baseline
  (mu = 1.0e-6, gamma = 5/3, R = 0.6, IC, grid, t_end 1.2, save_dt 0.05, TGV numerics, positivity + logging blocks).
- Code:
  - `build_case.py`: `LANE = "K1"`, `KAPPA_LAW = "lambda T: 0.216 * T"`. Case files differ from the baseline only in
    `case_name` and the kappa string. `numerical_setup.json` is a byte copy of the baseline's.
  - NEW `kappa_law.py`: the single source of kappa(T) for every diagnostic (L009). `parse_kappa(case string)` returns
    (kappa0, n); it accepts `"lambda T: k * T"` (n = 1) or `"... * T**<int>"` and raises on anything else.
  - `preflight.py`: the numpy dt limits (heat c_p and c_v) and the CUSTOM-kappa check use the parsed law
    (the baseline hard-coded `T**3` and asserted the `T**3` form). New verdict `c_kappa_law_K1` (kappa0 = 0.216, n = 1).
  - `run_pilot.py`: the on-device step recorder (alpha_cv, alpha_cp, heat dt limits) uses the parsed law (baseline regex
    required `T**3`). `kappa_exp` is written to run_meta.json and to every snapshot sidecar.
  - `diagnostics.py`: alpha_cv, alpha_cp, lambda_diff and the field dt limits use the law parsed from run_meta["kappa"]
    (baseline: `kappa0 * T**3`). It asserts that run_meta kappa0 equals the kappa0 in that string.
    summary.json now records kappa_exp and the kappa string.
  - Labels only: slurm names/paths (`P2_K1_*.slurm`), deploy target, docstrings, expected-number comments.
  - The E1-wrapper check in the pre-flight is not required in variant lanes. It is kept, with its code unchanged.

## Expected numbers (CFL 0.5 incl.; sampled at the cell centres)
Identical to the baseline at t = 0, because T_s = 1 gives T = T**3. The small differences come from the sampled max T < 1.
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| max T sampled | 0.99999870 | 0.99999996 | 0.99999999 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p), binds | 3.390846e-4 (baseline 3.390855e-4) | 8.477105e-5 (spec 8.48e-5) | 2.1193e-5 |
| heat dt (c_v) | 2.034508e-4 | 5.086263e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.2 | 6.54 |
| lambda_diff/lambda_ac (c_v) | 30.7 | 61.4 | 122.9 |

The 32^3 value tells the two exponents apart (rel 2.6e-6 > the 1e-10 pre-flight tolerance).
Later times: kappa(T)/kappa_baseline = 1/T^2. At T = 0.1 that is 100x, and in the background (T0 = 1e-3) it is 1e6x
(alpha_cv(T0) = 2.4e-4 vs 2.4e-10). The heat limit is expected to bind longer, so more steps than the baseline's 430.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/K1/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json,
timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in after the runs)

# P2 point explosion, lane C30 (kappa0 = 2.16, beta = 30, mu = 1.0e-6)

Variant of the baseline lane C3_mu1em6 (`../C3_mu1em6/`) with 10x the conductivity. Spec: `../P2_VARIANTS_SPEC.md`
(lane row C30) and `../P2_SPEC.md`. Its sec. 4 kappa0 / mu columns are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: kappa = "lambda T: 0.216 * T**3" -> "lambda T: 2.16 * T**3"
- Why (variants spec): conduction-dominated blast (RMTV-like). Does the thermal wave (T = 0.1 front) outrun the shock,
  and does the stiffness ratio persist at 10x the baseline kappa0?
- beta = kappa0 Ts^3/(rho0 c_v r0 c_s) = 2.16/(0.9*0.08) = 30.
- Unchanged: gamma = 5/3, R = 0.6 (c_v = 0.9, c_p = 1.5), mu = 1.0e-6, rho = 1, v = 0, T profile (T_s = 1, T_0 = 1e-3,
  r0 = 0.08, delta = 1/128), p = 0.6 T, numerics (`numerical_setup.json` is a byte copy of C3_mu1em6's), end_time 1.2,
  save_dt 0.05, 64^3.
- Case files differ from C3_mu1em6 only in `case_name` and the kappa lambda (checked by diff).

## Code changes vs `../C3_mu1em6/` (grep for 0.216, 8.48e-5, 2.12e-5, EXPECTED, C3_mu1em6)
- `build_case.py`: `LANE = "C30"`; `KAPPA0_LITERAL = "2.16"` (was "0.216"). Docstring notes the change.
- `preflight.py`: `LANE`; new verdict `k_kappa_lambda_eq_2.16_T3`. dt limits, kappa0, c_v/c_p were already read from the case JSON.
  The E1-wrapper check (not required in variant lanes) is kept unchanged.
- `run_pilot.py`: `LANE`; hard-coded `EXPECTED_S6` table (kappa0 = 0.216 values) -> `expected_s6()` computed from CFL, c_p,
  kappa0, mu of the case (sharp spot), as in lane C3_g140. kappa0 was already parsed from the case lambda.
- `diagnostics.py`: hard-coded `EXPECTED_FIRST_DT` (8.48e-5 / 2.12e-5) -> CFL*0.1*dx^2*c_p/kappa0 from run_meta; lane default label.
- Slurm files renamed `P2_C30_*.slurm` (job names `p2_C30_*`, lane path); `deploy.sh` target path. No other changes.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected numbers (hand-verified 2026-09-24; CFL 0.5 incl.; grid-sampled at the cell centres)
alpha_cp,s = kappa0/c_p = 1.44, alpha_cv,s = 2.40. E0 and background energy as baseline (1.928e-3 sharp; 9.0e-4).

| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 3.3909e-5 | 8.4771e-6 (spec 8.48e-6) | 2.1193e-6 |
| heat dt (c_v) | 2.0345e-5 | 5.0863e-6 | 1.2716e-6 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 153.6 | 307.2 (spec x307) | 614.4 |
| lambda_diff/lambda_ac (c_v) | 307.2 | 614.4 (spec 614) | 1229 |
| lambda_diff/lambda_ac (c_p) | 184.3 | 368.6 | 737.3 |
| E0 excl. background (grid sum) | 1.934e-3 | 1.975e-3 | 1.974e-3 |

Heat (c_p) binds at t = 0, 10x tighter than the baseline. Step count may be large while heat-bound (~1e-5 early);
the 4 h slot is the budget (run_pilot's wall budget stops simulate() cleanly at 3.5 h so the post-steps run); partial
outputs are a result.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C30/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in below as they run)

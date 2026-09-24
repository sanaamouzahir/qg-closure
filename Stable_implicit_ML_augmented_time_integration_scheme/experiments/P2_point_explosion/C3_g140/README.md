# P2 point explosion, lane C3_g140 (kappa0 = 0.216, mu = 1.0e-6, gamma = 1.4)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`, gamma = 5/3) at 64^3 with gamma = 1.4 (the "neutral point").
Spec: `../P2_SPEC.md`. Its sec. 2 gamma = 5/3, R = 0.6 and sec. 4 mu column are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: gamma 5/3 -> 1.4, R = 1/gamma (user-approved, 2026-09-24)
- R = 1/1.4 = 0.7142857142857143, so c_s = sqrt(gamma R T_s) = 1 stays. c_v = R/(gamma-1) = 1.7857, c_p = gamma c_v = 2.5.
- p = rho R T: the p lambda's leading coefficient 0.6 -> 0.7142857142857143 (= repr(R), generated in `build_case.py`).
  p_s = 0.7143, p_0 = 7.143e-4.
- Unchanged: kappa0 = 0.216 (`"lambda T: 0.216 * T**3"`), mu = 1.0e-6, rho = 1, v = 0, T profile (T_s = 1, T_0 = 1e-3,
  r0 = 0.08, delta = 1/128), numerics (`numerical_setup.json` is a byte copy of C3_mu1em6's), end_time 1.2, save_dt 0.05.
- Case files differ from C3_mu1em6 only in `case_name`, the p-lambda coefficient, `specific_heat_ratio` (1.4) and
  `specific_gas_constant` (0.7142857142857143).

## Code changes vs `../C3_mu1em6/` (grep for 0.6, 5/3, 1.6666, c_v = 0.9, c_p = 1.5, 9e-4, 6e-4, 1.928e-3, 8.48e-5)
- `build_case.py`: `LANE = "C3_g140"`; new `GAMMA = 1.4`, `RGAS = 1.0/GAMMA`; EOS block and p-lambda coefficient
  written from them (were literals 1.6666666666666667 / 0.6).
- `preflight.py`: E_bg nominal and E0_sharp were `0.6*...` -> `RGAS*...`; IC check `p == 0.6*T` -> `p == R*T`
  (key `max_abs_p_minus_RT`, verdict `a_p_eq_RT(1e-15)`); verdict `c_their_cp_eq_1.5` renamed
  `c_their_cp_eq_gamma_R_over_gamma_m1` (the value was already CP from the JSON). New verdicts: `k_gamma_1.4`,
  `k_gamma_R_eq_1(1e-15)`, `k_plambda_coef_eq_repr_R`. dt limits, sound speed, c_v/c_p were already read from the case JSON.
- `run_pilot.py`: hard-coded `EXPECTED_S6` table (5/3 values) -> `expected_s6()` computed from CFL, c_p, kappa0, mu of
  the case (sharp spot). Everything else (T via their buffer, reduce_fn c = sqrt(gamma p/rho), alpha_cv/cp, limits) was
  already parameterized from the case JSON.
- `diagnostics.py`: hard-coded `EXPECTED_FIRST_DT` (8.48e-5) -> CFL*0.1*dx^2*c_p/kappa0 from run_meta; comments on
  p0 / E_bg and the pressure-jump convention string (was the literal 1.2e-3 = 2 p0 at 5/3) now state/compute the 1.4 values.
  Primitives (p = (gamma-1)(E - ke), T = p/(rho R), c = sqrt(gamma R T)), energy partition, lambda_diff and dt limits
  were already read from run_meta (gamma, R, c_v, c_p).
- Slurm files renamed `P2_C3_g140_*.slurm` (job names `p2_C3g140_*`, lane path); `deploy.sh` target path.
  No other changes.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected numbers (hand-verified 2026-09-24; CFL 0.5 incl.; grid-sampled at the cell centres)
- beta = kappa0/(r0 c_v) = 1.512. alpha_cp,s = kappa0/c_p = 0.0864, alpha_cv,s = 0.1210.
- E0 = (p_s - p_0)/(gamma-1)(4/3) pi r0^3 = 3.826e-3 (sharp); tanh adds pi^2 delta^2/(4 r0^2) = 2.35%.
  Background thermal energy p_0/(gamma-1) = 1.786e-3 (unit box).
- Strong-shock compression (gamma+1)/(gamma-1) = 6 (reference only; no exact comparison in this lane).

| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 5.6514e-4 | 1.4129e-4 | 3.5321e-5 |
| heat dt (c_v) | 4.0367e-4 | 1.0092e-4 | 2.5230e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 9.22 | 18.43 | 36.86 |
| lambda_diff/lambda_ac (c_v) | 15.5 | 31.0 | 61.9 |
| E0 excl. background (grid sum) | 3.837e-3 | 3.919e-3 | 3.916e-3 |

Heat (c_p) binds at t = 0. Risk: interior emptying is stronger than at 5/3 (rho ~ r^7.5 near the centre in the
inviscid limit), so alpha_cv = kappa T^3/(rho c_v) may spike and collapse dt. Watch min rho, max T, max alpha_cv, dt.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g140/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in below as they run)

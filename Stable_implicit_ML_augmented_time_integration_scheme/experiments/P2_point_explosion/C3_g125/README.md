# P2 point explosion, lane C3_g125 (kappa0 = 0.216, mu = 1.0e-6, gamma = 1.25)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`) at 64^3 with gamma = 5/3 -> 1.25 (user-approved, 2026-09-24).
Spec: `../P2_SPEC.md`. Its sec. 2 gas constants (gamma = 5/3, R = 0.6) and the sec. 4 mu column are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: the gas
| quantity | C3_mu1em6 | C3_g125 |
|---|---|---|
| gamma | 5/3 | 1.25 |
| R | 0.6 | 0.8 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1 is kept) |
| c_v = R/(gamma-1) | 0.9 | 3.2 |
| c_p = gamma c_v | 1.5 | 4.0 |
| p lambda coefficient (p = rho R T) | 0.6 | 0.8 (p_s = 0.8, p_0 = 8e-4) |
| kappa | 0.216 T^3 | 0.216 T^3 (held fixed) |
| mu | 1.0e-6 | 1.0e-6 |
| beta = kappa0/(r0 c_v) | 3.0 | 0.84 |
| alpha_cp,s / alpha_cv,s | 0.144 / 0.240 | 0.054 / 0.0675 |
| E0 sharp sphere = R(Ts-T0)/(gamma-1) (4/3) pi r0^3 | 1.928e-3 | 6.856e-3 (tanh profile adds ~2.35%) |
| background p_0/(gamma-1) (unit box) | 9.0e-4 | 3.2e-3 |
| strong-shock compression (gamma+1)/(gamma-1) | 4 | 9 |
| inviscid centre law rho ∝ r^(3/(gamma-1)) | r^4.5 | r^12 |

T profile, rho = 1, v = 0, grid, numerics, positivity block, horizon: unchanged. No Sedov comparison in this lane.

## Code edits vs C3_mu1em6 (literal grep for 0.6, 5/3, 1.6667, 0.9, 1.5, 9e-4, 6e-4, 1.928, 8.48e-5)
- `build_case.py`: `LANE = "C3_g125"`; new `GAMMA = 1.25`, `RGAS = 0.8` feed the EOS block (was the literal 1.6666666666666667 / 0.6);
  p lambda coefficient 0.6 -> 0.8. Case JSONs differ from C3_mu1em6's in exactly 4 lines (case_name, p lambda, gamma, R).
- `preflight.py`: LANE; `E_BG_NOMINAL` and `E0_SHARP` used the literal 0.6 -> now `RGAS` (from the case JSON);
  the IC check `p == 0.6*T` -> `p == RGAS*T` (key renamed `max_abs_p_minus_RT`, verdict `a_p_eq_RT(1e-15)`);
  verdict name `c_their_cp_eq_1.5` -> `c_their_cp_eq_gammaR_over_gm1` (the test itself already used CP from the JSON). Docstring numbers updated.
- `run_pilot.py`: LANE; printed sec.-6 expectation `EXPECTED_S6` heat_cp 8.48e-5 -> 2.26e-4 (64), 2.12e-5 -> 5.65e-5 (128).
  All physics (c = sqrt(gamma p/rho), c_v, c_p, alpha, dt limits) was already read from the case JSON.
- `diagnostics.py`: `EXPECTED_FIRST_DT` 8.48e-5 -> 2.26e-4 (64), 5.65e-5 (128); default lane label; comments on p0 / E_bg
  and the pressure-jump convention string (2 p0 = 1.6e-3, was "1.2e-3"; the code always used 2*p0 with p0 = R T0 from run_meta).
  Primitives, T = p/(rho R), c, alpha_cv/cp, lambda_diff, dt limits, energy partition: already parameterized from run_meta (gamma, R, cv, cp).
- `e1_wrapper.py` (read-only import): contains no gas constants.
- Slurm files renamed `P2_C3_g125_*.slurm` (job names `p2_C3g125_*`, lane path); `deploy.sh` target path.
- `numerical_setup.json`: byte copy of C3_mu1em6's (identical numerics).

## Positivity block (unchanged, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected first-step limits (CFL 0.5 incl.; T = 1 peak; the grid-sampled peak is slightly below 1)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p = 4.0) | 9.0422e-4 | 2.2606e-4 | 5.6514e-5 |
| heat dt (c_v = 3.2) | 7.2338e-4 | 1.8084e-4 | 4.5211e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 5.76 | 11.5 | 23.0 |
| lambda_diff/lambda_ac (c_v) | 8.64 | 17.3 | 34.6 |

Heat (c_p) binds at t = 0. Risk: the centre empties much more strongly than at 5/3 (r^12); alpha = kappa T^3/(rho c_v) may spike and collapse dt.
A dt collapse is let run within the 4 h slot (wall budget 3.5 h then clean post-steps).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g125/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json,
snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in as they run)

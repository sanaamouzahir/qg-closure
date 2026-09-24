# P2 point explosion, lane C3_g125_b3 (gamma = 1.25, beta = 3 held: kappa0 = 0.768, mu = 1.0e-6)

Variant lane of `../P2_VARIANTS_SPEC.md` (row C3_g125_b3). Baseline = `../C3_mu1em6/` (gamma = 5/3).
Code = real copies of lane `../C3_g125/` (gamma = 1.25, kappa0 = 0.216 held), which already parameterized gamma, R, c_v, c_p
and the p lambda coefficient. The ONLY physics change vs C3_g125 is kappa0.

## Change and reason
| quantity | C3_mu1em6 (baseline) | C3_g125 | C3_g125_b3 |
|---|---|---|---|
| gamma / R | 5/3 / 0.6 | 1.25 / 0.8 | 1.25 / 0.8 |
| c_v / c_p | 0.9 / 1.5 | 3.2 / 4.0 | 3.2 / 4.0 |
| p lambda coefficient (p_s, p_0) | 0.6 (0.6, 6e-4) | 0.8 (0.8, 8e-4) | 0.8 (0.8, 8e-4) |
| kappa | 0.216 T^3 | 0.216 T^3 | **0.768 T^3** |
| beta = kappa0/(r0 c_v) | 3.0 | 0.84 | **3.0** (0.768 = 3 * 0.08 * 3.2) |
| alpha_cp,s / alpha_cv,s | 0.144 / 0.240 | 0.054 / 0.0675 | 0.192 / 0.240 |
| E0 sharp sphere / background (unit box) | 1.928e-3 / 9.0e-4 | 6.856e-3 / 3.2e-3 | 6.856e-3 / 3.2e-3 |

Reason: low gamma at EQUAL initial conduction-to-hydro ratio. Paired with C3_g125 (kappa0 held, beta 0.84) it separates the
gamma effect from the beta effect. alpha_cv,s = 0.240 equals the baseline, so lambda_diff/lambda_ac (c_v) at t=0 is the baseline's.

## Code edits vs `../C3_g125/` (grep for 0.216, 2.26e-4, 5.65e-5, 0.84, C3_g125)
- Label/paths: `C3_g125` -> `C3_g125_b3` in LANE, file names, case_name, slurm job names (`p2_C3g125b3_*`), lane path, deploy target.
- `build_case.py`: `KAPPA0_LITERAL = "0.216"` -> `"0.768"`. Case JSONs differ from C3_g125's in exactly 2 lines (case_name, kappa lambda).
- `run_pilot.py`: printed expectation heat_cp 2.26e-4 -> 6.36e-5 (64), 5.65e-5 -> 1.59e-5 (128).
- `diagnostics.py`: `EXPECTED_FIRST_DT` 2.26e-4 -> 6.36e-5 (64), 5.65e-5 -> 1.59e-5 (128).
- `preflight.py`: label only (kappa0, gamma, R, c_v, c_p all read from the case JSON).
- `numerical_setup.json`: byte copy (identical numerics, positivity NASA + interpolation limiter, logging every stage).

## Expected first-step limits (CFL 0.5 incl.; T = 1 peak; the grid-sampled peak 0.9999987 raises them by ~4e-6 rel)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p = 4.0) | 2.5431e-4 | 6.3578e-5 (spec 6.36e-5) | 1.5895e-5 |
| heat dt (c_v = 3.2) | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 20.5 | 41.0 | 81.9 |
| lambda_diff/lambda_ac (c_v) = 0.96/dx | 30.7 | 61.4 | 122.9 |

Heat (c_p) binds at t = 0. c_v values equal the baseline's (same alpha_cv).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g125_b3/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json,
snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(pending)

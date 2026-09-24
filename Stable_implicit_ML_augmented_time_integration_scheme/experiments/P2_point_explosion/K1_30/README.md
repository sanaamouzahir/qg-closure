# P2 point explosion, lane K1_30 (kappa = 2.16*T, mu = 1.0e-6)

Variant lane of the P2 set (`../P2_VARIANTS_SPEC.md`, row K1_30). BASELINE = `../C3_mu1em6/` (kappa = 0.216*T^3).
Spec: `../P2_SPEC.md`; its sec. 4 kappa0 / mu columns are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: kappa = 0.216*T**3 -> 2.16*T
- Exponent 3 -> 1 and kappa0 x10. At T = 1 the conductivity is 10x the baseline; it decays only linearly with T.
- Why (variants spec): strong AND slowly decaying conduction stiffness, the persistence candidate.
- Case files differ from C3_mu1em6 only in `case_name` and `thermal_conductivity.value` = `"lambda T: 2.16 * T"`.
  `numerical_setup.json` is a byte copy of C3_mu1em6's (identical numerics, positivity and logging blocks).

## Code changes vs `../C3_mu1em6/` (grep for `**3`, `T**3`, `T ** 3`, `0.216`, `8.48e-5`, `2.12e-5`)
Every place that evaluates kappa(T) now uses the SAME law as the case file: kappa0 and the exponent n are
parsed from the case string with `lambda T: <kappa0> \* T(\*\*<n>)?` (bare `T` -> n = 1), and a lane assert pins
(kappa0, n) = (2.16, 1).
- `build_case.py`: `LANE = "K1_30"`, `KAPPA0_LITERAL = "2.16"`, new `KAPPA_LAW = "lambda T: 2.16 * T"` written to the case.
- `preflight.py`: was `KAPPA0 * T**3` (dt limits) and `KAPPA0 * Tb**3` (CUSTOM-kappa check), and an assert that the
  string ends in `* T**3`. Now `KAPPA0 * T**KAPPA_EXP` (both places), regex parse + lane assert; `kappa`,
  `kappa_exponent` added to `preflight.json`. `LANE`, docstring.
- `run_pilot.py`: regex required `\* T\*\*3`; reduce_fn used `kappa0 * Ti**3` (alpha_cv / alpha_cp -> heat limits and
  binding per step). Now `kappa0 * Ti**kexp`; `kappa_exponent` written to `run_meta.json` and the snapshot sidecars.
  `EXPECTED_S6` heat_cp 8.48e-5 / 2.12e-5 -> 8.48e-6 / 2.12e-6. `LANE`, docstring.
- `diagnostics.py`: `kap = kappa0 * T ** 3` (lambda_diff, alpha, dt limits) -> `kappa0 * T ** kappa_exponent`, read from
  `run_meta.json` (no default: missing key fails). `EXPECTED_FIRST_DT` -> {64: 8.48e-6, 128: 2.12e-6}. Convention
  string, summary physics block (adds `kappa`, `kappa_exponent`), lane default label.
- Slurm files renamed `P2_K1_30_*.slurm` (job names `p2_K1_30_*`, lane path); `deploy.sh` target path. No other changes.
  The preflight still runs the E1-wrapper check (baseline code; not required in variant lanes).

## Positivity block (unchanged, see `../C3/README.md`)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}`.

## Expected numbers (hand-computed on the cell-centre grid; CFL 0.5 incl.)
alpha_cp,s = 2.16/1.5 = 1.44, alpha_cv,s = 2.4 (baseline 0.144 / 0.24). beta = alpha_cv,s/(r0 c_s) = 30.
| quantity | 32^3 | 64^3 | 128^3 | baseline 64^3 |
|---|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 | same |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 | 2.6042e-3 |
| heat dt (c_p) | 3.3909e-5 | 8.4771e-6 (spec 8.48e-6) | 2.1193e-6 | 8.4771e-5 |
| heat dt (c_v) | 2.0345e-5 | 5.0863e-6 | 1.2716e-6 | 5.0863e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 | 26.16 |
| acoustic / heat_cp | 153.6 | 307.2 | 614.4 | 30.7 |
| lambda_diff/lambda_ac (c_v) | 307 | 614 (spec 614) | 1229 | 61.4 |
| lambda_diff/lambda_ac (c_p) | 184 | 369 | 737 | 36.9 |
| E0 excl. background (grid sum) | 1.934e-3 | 1.975e-3 | 1.974e-3 | 1.975e-3 |

Heat (c_p) binds at t = 0. Budget: at the t = 0 heat dt, t = 1.2 needs 1.4e5 steps (~52 min at the baseline 22 ms/step).
The 4 h slot (3.5 h wall budget in run_pilot) is the limit; partial outputs are a result.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/K1_30/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in below as they run)

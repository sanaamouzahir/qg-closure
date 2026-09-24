# P2 point explosion, lane C3_128 (baseline C3_mu1em6 physics at 128^3)

Spec: `../P2_VARIANTS_SPEC.md` (lane row C3_128) and `../P2_SPEC.md`. Baseline: `../C3_mu1em6/` (64^3, job 23689824).

## The one change: grid 64^3 -> 128^3
- Why: tests the grid law of the stiffness ratio (lambda_diff/lambda_ac scales as 1/dx) and how long heat binds
  at finer resolution. Also gives t_f at 128^3 with limiters on a blast state (S_128: 43.6 ms).
- Physics and numerics identical to the baseline: gamma = 5/3, R = 0.6, kappa = 0.216*T^3, mu = 1e-6, rho = 1,
  T_s = 1, T_0 = 1e-3, r0 = 0.08, delta = 1/128, p = 0.6*T, t_end = 1.2, save_dt = 0.05, TGV numerics,
  positivity `{"flux_limiter": "NASA", "flux_partition": "UNIFORM", "is_interpolation_limiter": true, "limit_velocity": false}`,
  logging `{"is_positivity": true, "is_only_last_stage": false}`.

## Files (real copies of `../C3_mu1em6/`)
- `build_case.py`, `run_pilot.py`, `diagnostics.py`, `preflight.py`, `numerical_setup.json`,
  `case_C3_mu1em6_{32,64,128}.json`: byte-identical to the baseline. `LANE = "C3_mu1em6"` is kept (as S_128 kept
  `LANE = "S"`), so the case file is `case_C3_mu1em6_128.json` (case name `point_explosion_C3_mu1em6_128`,
  save path `./results_128`, relative to this folder) and `build_case.py --check` byte-compares all three grids
  against a rebuild from the remote JAX-Fluids clone (819edcd). The `lane` field in run_meta.json and the snapshot
  sidecars therefore reads "C3_mu1em6"; the folder identifies the lane.
- `P2_C3_128_run128.slurm`: baseline run script with `--N 128`, `--mem=128G`, `-t 06:00:00`, `--wall-budget-s 19800`
  (5.5 h of the 6 h slot; baseline 3.5 h of 4 h). Diagnostics moved to a separate CPU job.
- `P2_C3_128_diag.slurm`: baseline diagnostics script, default `results_128`, `-t 02:00:00`.
- `deploy.sh`: baseline deploy with target path `.../P2_point_explosion/C3_128`.
- No pre-flight job: the baseline 32^3 pre-flight (job 23688832, all 23 checks pass) covers the physics.

## Expected numbers (128^3, dx = 7.8125e-3, CFL 0.5 incl., grid-sampled; baseline README table)
- First dt 2.1193e-5 = heat (c_p) limit (spec 2.12e-5). Acoustic 1.3021e-3 (x61.4). Heat (c_v) 1.2716e-5.
  Viscous 6.54 (x min rho).
- lambda_diff/lambda_ac (c_v) at t=0: 123 (baseline 61.4; ratio scales as 1/dx).
- Steps: about 4x the baseline's 430 if heat binds most of the way (heat dt scales as dx^2, acoustic as dx).
  Wall about 140 ms/step (S_128), so minutes to tens of minutes.

## Outputs (remote, ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_128/)
`results_128/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json, snapshots_npy/,
diagnostics/); `logs/*.log`.

## Jobs
(filled in after the runs)

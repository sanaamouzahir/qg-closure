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
- Run 23692033 (L40S, node3205, 5 min 41 s total; simulate 306.9 s). Status ok. build_case --check IDENTICAL,
  JAX-Fluids 819edcd, sha256 of all 11 deployed files equal on both sides. The 128^3 case JSON byte-equals
  `../C3_mu1em6/case_C3_mu1em6_128.json`, checked on ORCD. 1693 steps to t = 1.20286 (64^3: 430). 25 outputs, all finite.
  t=0 conversion vs manager buffer 0.0.
  - First dt 2.119276e-5 = heat (c_p) limit on the fields (rel 0; spec 2.12e-5). Acoustic 1.30208e-3 (x61.4),
    heat (c_v) 1.27157e-5, viscous 6.539.
  - Heat (c_p) binds at EVERY step, 1-1693. (64^3: heat binds steps 1-383, acoustic from t = 0.821.)
    dt_acoustic/dt_heat_cp: 61.4 (t=0), 9.69 (0.05), 4.27 (0.10), 2.32 (0.30), 3.25 (0.50), 2.01 (0.80), 1.46 (1.2).
  - lambda_diff/lambda_ac (c_v): 122.9 (t=0), 17.1 (0.05), 7.31 (0.10), 4.11 (0.30), 6.18 (0.50), 3.79 (0.80),
    2.78 (1.2). The 128/64 ratio of this ratio lies between 1.90 and 2.08 at every output (2.000 at t=0).
    lambda_diff scales by 3.90-4.29, lambda_ac by 1.98-2.10.
  - Min rho over all outputs 0.06727 (t = 1.203, centre). Peak max Mach 1.246 (t = 0.20).
    Kinetic energy peaks at 5.41e-4 (t = 0.50), 27.4% of E0 = 1.974e-3.
  - Conservation (max over outputs): mass 9.2e-15, energy (incl. background) 6.8e-14, momentum/mass0 9.2e-21.
    Limiter counts are zero at every step. Min p over all stages 6.0e-4.
  - Wall 145.2 ms/step (steps >= 10). t_f (E1 wrapper, t = 0.5008) is 44.01 +- 0.26 ms.
- Diagnostics 23692773 (CPU, node3110, 31 s): 25/25 outputs, 0 failed checks. Field dt vs dt_next <= 2.2e-13.
  22 null fields = the thermal-front entries after max T < 0.1 (front absent), as in the 64^3 run.
  Copied locally to `results_128/diagnostics/` (not committed).

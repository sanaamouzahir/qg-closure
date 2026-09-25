<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2 / N128_t1.1

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2` ([case README](../../README.md)) |
| run | `N128_t1.1`: N = 128^3, end_time 1.1, save_dt 0.05 |
| old lane id | `Q10_128` (old folder `experiments/P2_point_explosion/Q10_128/results_128/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | `lambda x, y, z, t: 8.36 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)` (steady total-energy source, discrete power P = 1.6458342e-2) |
| case JSON | `setup/case_Q10_128.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `c3bff31136f2e120186cdeef88d7200b50c489e1` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Lane Q10 at 128^3 to t_end = 1.1, restart-chained (two 6 h segments).

**Jobs.** restart test 23706208 (CPU 32^3, 32/32 pass; first attempt 23705976); segment 1 23706575, segment 2 23706576, spare 23706577 (L40S); diagnostics 23861553 (CPU).

**First dt.** 2.1192763e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 218977 steps to t = 1.1000020 (seam at t = 0.8000019, bitwise checks pass); lambda_diff/lambda_ac (c_v) at t = 1.1: 540 (64^3) -> 1074 (x1.99); budget <= 9.5e-12; wall 146.9 ms/step; t_f 44.49 +- 0.59 ms.

## Folder guide (layout v2)
- `code/` the lane's scripts for this run (`*.py`, `*.slurm`, `deploy.sh`, `PROVENANCE.txt`). Submit the Slurm files
  from `code/` (`cd code && sbatch <file>`); logs go to `../logs/`.
- `setup/` case JSONs (bytes unchanged, sha256 pinned in run_meta), `numerical_setup.json`, and the run's
  `run_meta.json` / `conversion.json` / `chain_state.json` / `seg2_case.json`.
- `output/` the JAX-Fluids case folder(s) with `domain/data_*.h5` and `output.log` (both segments + `restart_forced_h5/`) (ORCD only).
- `snapshots/` conservative `.npy` snapshots + sidecars (ORCD; a few runs also carry a local copy).
- `tables/` step logs, timing, run summary, diagnostics csv/json.
- `plots/` runplots layout v2 (`png/`, `pdf/`, `json/`, `animation/`) and `lane_diagnostics_png/` (the lane's own
  diagnostics PNGs, PNG only).
- `logs/` Slurm logs of this run (ORCD).
- `preflight/{restart_test,rt_chain,rt_straight}_N32/` the 32^3 CPU restart test, each laid out like a run root.
  These are the ARCHIVED results of the original (pre-restructure) test run. Since 2026-09-25 `code/P2_Q10_128_rt.slurm`
  no longer writes (or rm -rf's) here: a re-run copies code/ + setup/ into a fresh `~/scratch/rt_<YYYYmmdd_HHMMSS>_<jobid>/`
  and writes every test output there (`restart_test.py --base-dir`, required, must lie under ~/scratch/).

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P2 point explosion, lane Q10_128 (lane Q10 at 128^3, t_end = 1.1, restart-chained)

Lane Q10 (`../Q10/`, completed at 64^3, job 23693394) rerun at 128^3. Approved by the user; t_end set by the coordinator.
Q10 = baseline C3_mu1em6 + a steady Gaussian total-energy source via JAX-Fluids `custom_forcing`:
Q(x) = 8.36 exp(-r^2/0.005) (s = 0.05), discrete power P = sum(Q dV) = 1.6458342e-2 (all three grids).
Everything else as the baseline: gamma 5/3, R 0.6, kappa = 0.216*T^3, mu = 1e-6, save_dt 0.05, TGV numerics,
NASA flux limiter + interpolation limiter, logging is_positivity true / is_only_last_stage false,
`active_forcings: {"is_custom_forcing": true}`.

## Purpose
Decide whether Q10's stiffness (lambda_diff/lambda_ac >= 17.7 throughout, 509 at t = 1.0, alpha maximum in the single
centre cell, scaling as 1/rho there) is physical or set by the resolution of the cavity floor.
Grid law if physical: the ratio roughly doubles (lambda_diff ~ 1/dx^2, lambda_ac ~ 1/dx), and the centre-cell
rho / T / alpha converge.

## Changes vs `../Q10/`
| item | Q10 | Q10_128 | why |
|---|---|---|---|
| grid | 64^3 | 128^3 | the grid law above |
| end_time | 1.2 | 1.1 | at 64^3 the driven shock reached r = 0.49 (one cell from the periodic face) at t ~ 1.2, and the interpolation limiter fired from t = 1.175. Data past ~1.1 are contaminated by periodic images. |
| restart chaining | none | yes | ~2e5+ steps at ~145 ms/step is ~8-10 h, more than the 6 h partition limit |

- `case_Q10_128.json` differs from `../Q10/case_Q10_128.json` ONLY in `end_time` (1.1). It differs from
  `../Q10/case_Q10_64.json` only in cells, end_time, case_name and save_path (`./results_128`).
  `numerical_setup.json` is byte-identical to Q10's. `build_case.py` keeps `LANE = "Q10"`, so the case files are named
  `case_Q10_{32,128}.json`. `END_TIME = 1.1`, `GRIDS = (32, 128)`.
- `run_pilot.py`: copy of Q10's plus (a) the hardened L018 guard of `../K0/run_pilot.py` (abort on dt <= 0, a
  non-finite dt or t, or non-finite reductions); (b) hard checks before the long run is trusted: P_discrete = 1.6458342e-2
  (rel 1e-7), first dt = heat (c_p) limit on the fields (rel 1e-12) and = the formula 2.1192763e-5 (rel 1e-4; the formula uses T = 1, the field its sampled max T), energy
  budget at step 20 < 1e-10 relative to P t; (c) restart chaining (below); (d) post-steps once t_end is reached.
- `diagnostics.py`: copy of Q10's. It indexes the h5 files of every segment folder and puts the segment and seam
  records in summary.json.
- `restart_test.py` (new): the 32^3 CPU restart test. Slurm: `P2_Q10_128_rt.slurm` (CPU test),
  `P2_Q10_128_run.slurm` (one chain segment, GPU), `P2_Q10_128_diag.slurm` (CPU diagnostics).
- `preflight.py` is not copied. The Q10 32^3 pre-flight (job 23693175) covers the physics; the grid is the only change.

## Restart chaining (JAX-Fluids 819edcd, read in a clone at 819edcd2f496e1719d1f7db751d06b9fd9a1f3cc)
- `input/case_setup/read_restart.py`: case block `"restart": {"is_restart": true, "file_path": ...}`.
  `is_reset_time` defaults to false, so the physical time is read from the h5 `time` dataset (f8).
- `initialization/material_fields_initializer.py` `from_restart_file`: the primitives (rho, u, v, w, p) are read from
  the h5. Conservatives are recomputed with `get_conservatives_from_primitives`, then halo update and temperature.
  `simulation_step` restarts at 0, so global step = offset + local step.
- `time_control_initializer`: the first dt is computed from the restarted primitives and temperature.
- `forcing/forcing.py` `compute_forcings`: the custom-forcing lambda gets `tcv.physical_simulation_time`, which
  is the restored time, not 0. The Q10 source does not depend on t, so this matters only for the bookkeeping of P t.
- `io_utils/output_writer.py`: every segment writes a new case folder (`point_explosion_Q10_128`, `-1`, `-2`, ...).
  It starts with a forced output of the restarted state; that file must be bitwise equal to the restart h5 (checked).
  After a restart the save_dt grid is t_restart + 0.05 k (`set_simulation_start_time`). The output times therefore
  move by at most the overshoot of the restart h5 past its nominal time (< one dt, ~1e-5).
- Design: job 1 runs from the IC. The wall-budget guard (5.5 h, checked in `before_step_start`, i.e. before a
  step is integrated) stops it cleanly. Each continuation job (`--dependency=afterany`, same script) restarts from
  the LAST h5 written (largest stored time over all segment folders). The case dict differs from
  `case_Q10_128.json` only in the `restart` block (asserted; saved as `results_128/segments/seg<k>_case.json`).
  Steps after the restart h5 in the previous segment are recomputed. The stitched `steps.csv` cuts each segment's
  own log (`segments/steps_seg<k>.csv`, global step numbers) at the next restart time. `chain_state.json` and
  `run_meta.json["segments"]` record every segment (job, node, restart file, offset, status, seam checks).
- Seam checks at every restart: restarted primitives vs the h5 (must be bitwise equal); restored t = h5 t = the
  seam row t; E_total(restart) = the seam row's E_total; dt(restart) vs the seam row dt_next; first continuation
  dt_used; the source power evaluated at the restored t; budget residual at the seam row and the row after it.

## Expected numbers (128^3, dx = 7.8125e-3, CFL 0.5 included)
- P_discrete = 1.6458342e-2 (numpy, 128^3 cell centres; = 32^3 = 64^3 = the continuum value of the literal).
  Max Q on the grid 8.28.
- First dt 2.1192763e-5 = heat (c_p) limit at T = 1, rho = 1 (C3_128 measured 2.119276e-5). Acoustic 1.30e-3.
- lambda_diff/lambda_ac (c_v) at t = 0: 123 (2x Q10's 61.4).
- Cost: 64^3 took 63405 steps at 20.9 ms/step. At 128^3 the heat-bound dt is ~4x smaller and a step costs ~7x
  (~145 ms). That gives ~2e5+ steps, ~8-10 h, or 2 segments. More if the centre floor deepens with resolution.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/Q10_128/)
`results_32_restart_test/restart_test.json`, `results_32_rt_{straight,chain}/`; `results_128/` (segment case folders
with h5, chain_state.json, segments/, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json,
snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Restart test 23706208 (CPU, 32^3): 32/32 checks pass. First attempt 23705976 stopped on a first-dt formula tolerance of 1e-6, too tight for 32^3
  (sampled max T < 1 there, rel 3.9e-6); the tolerance became 1e-4 and the exact field check stayed at 1e-12.
  Run: straight 40 steps vs 20 steps + restart from the step-20 h5 + 20 steps.
  - Seam: restarted primitives, T and the forced output are bitwise equal to the h5. Restored t = h5 t = seam row t.
    E_total diff 0, dt(restart) diff 0, step offset 20, source power at the restored t identical.
  - Steps 1-20 bitwise equal. Steps 21-40: t, dt, E_total, max T, min rho, alpha, |u|+c agree to <= 2.5e-15 relative.
  - Step-40 h5 fields differ by <= 1.1e-15 relative to max|field|. E_total(40) diff 0. Budget <= 8e-14 on every row, continuous at the seam.
  - Force-post + diagnostics smoke test on the chained directory: 0 failed checks.
- 128^3 chain (L40S, `P2_Q10_128_run.slurm`, afterany):
  - Segment 1, job 23706575 (node3504): checks passed. P_discrete 1.6458342393e-2. First dt 2.1192763e-5, heat (c_p),
    rel 1.4e-15 vs the field limit, 2.2e-8 vs the formula. Budget at step 20 -3.75e-13. Stopped by the 5.5 h guard at step
    135047 (t = 0.8467). 144.1 ms/step.
  - Segment 2, job 23706576 (node3203): restarted from `point_explosion_Q10_128/domain/data_0.8000019171.h5`
    (global step 121639; steps 121640-135047 of segment 1 recomputed). Reached t = 1.1000020 at step 218977, status ok,
    in 4 h 10 min. 150.3 ms/step. Post-steps in the same job: conversion (t = 0 diff 0), t_f = 44.49 +- 0.59 ms (t = 0.5, no source add).
  - Seam at t = 0.800001917: primitives and T bitwise equal to the h5; t exact; E_total(restart) = seam-row E_total
    exactly; dt(restart) = seam dt_next exactly (3.5824442e-6); first dt_used rel 1e-11 (t - t_prev cancellation at
    t = 0.8); source power at the restored t = segment 1 (rel 0); budget residual -5.6587e-12 at the seam row and the
    row after it; first-step dE - P dt = -1.3e-11 relative to P dt; forced output bitwise equal to the restart h5.
  - Job 23706577 (spare) found the chain complete and exited in 5 s.
- Diagnostics 23861553 (CPU): `dedupe_restart_h5.py` moved the one bitwise-equal forced restart output to
  `results_128/segments/restart_forced_h5/`, leaving 23 unique h5 times. 23/23 outputs finite, 0 failed checks. The single null field
  is the t = 0 budget ratio (0/0). Copied locally to `results_128/` (not committed).
  Note: conversion.json / sidecar `source_h5` of t = 0.8000019 names the (bitwise-equal) forced copy, now under segments/.

## Results, 128^3 vs Q10 64^3 (same output times; 64^3 values from ../Q10/results_64)
- dt: heat (c_p) binds at every step on both grids. 218977 steps (64^3: 54235 to t = 1.1; ratio 4.04). dt_128/dt_64 = 0.25 at t = 0,
  0.21-0.25 over t = 0.2-1.1.
- lambda_diff/lambda_ac (c_v), 64 -> 128 (128/64): 61.4 -> 122.9 (2.00) at t = 0; 254 -> 505 (1.98) at 0.5;
  509 -> 1026 (2.01) at 1.0; 540 -> 1074 (1.99) at 1.1. The 128/64 ratio is 1.95-2.04 at every output except t = 0.15 (1.76)
  and t = 0.25 (2.35), during cavity formation. Components: lambda_diff scales by 3.91-4.11 and lambda_ac by 2.00-2.02 at those
  outputs (3.57 and 4.84, and 2.02 and 2.06, at t = 0.15 and 0.25).
- max alpha_cv: 0.848 / 0.841 (t = 0.5), 1.72 / 1.73 (1.0), 1.82 / 1.82 (1.1). At every output except t = 0.1 and 0.3 it sits in
  the centre cell of each grid (r = 0.0135 / 0.0068).
- Centre cell rho, T: 0.1076 / 0.1094, 0.7243 / 0.7264 (t = 0.5); 0.05755 / 0.05758, 0.7443 / 0.7462 (1.0);
  0.05478 / 0.05548, 0.7468 / 0.7487 (1.1). Shell-averaged rho is flat inside r < 0.05 (varies 3%). At the same radius the
  two grids agree to < 0.5% (t = 0.5, 1.0).
- Min rho over steps 0.0528 (64, to t = 1.2) / 0.0555 (128); max T over steps 1.004 / 1.005 (the IC). Peak max Mach 1.282 (t = 0.40) / 1.320 (t = 0.30).
- p-jump shock radius (axis mean) at t = 1.1: 0.4746 / 0.4575. Distance of the outermost axis ray to the face (0.5): 0.025 / 0.043.
  Thermal front at t = 1.1: 0.389 / 0.390. Fit R ~ t^n on the p-jump radius (t >= 0.6): n = 0.490 / 0.496.
- Energy at t = 1.1: E_thermal - bg 0.01556 / 0.01547, E_kinetic 0.00452 / 0.00461, P t 0.0181 / 0.0181. Kinetic share of the
  added energy: 0.225 / 0.229.
- Budget |E - E0 - P t|/(P t): at most 2.3e-12 (64, to t = 1.1) / 9.5e-12 (128, every step incl. the seam). Mass <= 1.6e-12 / 5.4e-12.
  Momentum/mass0 <= 4.3e-19 / 4.0e-20.
- Limiter counts: 0 at every step to t = 1.1 on both grids (at 64^3 the interpolation limiter began at t = 1.175). Min p over stages 6.0e-4.
- Sphericity max/min: p-jump 1.00-1.08 (64) / 1.00-1.03 (128); thermal front <= 1.01 on both.
- Wall 20.9 / 146.9 ms/step. t_f 6.35 / 44.49 ms.

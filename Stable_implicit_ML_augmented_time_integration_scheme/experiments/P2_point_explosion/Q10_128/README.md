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
(filled in as they run)

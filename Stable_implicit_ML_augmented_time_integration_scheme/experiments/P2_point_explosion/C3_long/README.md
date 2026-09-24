# P2 point explosion, lane C3_long (baseline C3_mu1em6 run to t_end = 2.5)

Spec: `../P2_VARIANTS_SPEC.md` (lane row C3_long) and `../P2_SPEC.md`. Baseline: `../C3_mu1em6/` (its README has the baseline tables).

## The one change: general.end_time 1.2 -> 2.5
- save_dt stays 0.05, so 51 outputs incl. t = 0 (baseline 25).
- Why: late-time lambda ratio and binding limit after the core has cooled; does the ratio settle or keep falling.
- Periodic faces sit at r = 0.5 from the centre. Sedov r_s reaches 0.5 at t ~ 2.83 > 2.5.
  Baseline shock radius (pressure jump) was 0.380 at t = 1.2. The report gives the shock distance to the nearest face at t = 2.5.
- Everything else is identical to the baseline: gamma 5/3, R 0.6, kappa CUSTOM `0.216 * T**3`, mu 1.0e-6, same IC lambda,
  same positivity (NASA + interpolation limiter) and logging blocks. `numerical_setup.json` is a byte copy of the baseline's.
- Case JSONs differ from the baseline's ONLY in `general.end_time` (2.5) and `general.case_name` (`point_explosion_C3_long_<N>`); checked by diff for 32/64/128.

## Code (real copies of `../C3_mu1em6/`)
Only these edits: `LANE = "C3_long"` (build_case, run_pilot, preflight), `end_time` 2.5 in `build_case.py` (+ the periodic-box comment),
docstring/comment labels, the diagnostics lane fallback label, slurm job names (`p2_C3long_*`) and lane paths, the deploy target path.
- run_pilot.py reads end_time/save_dt from the case JSON; it has no hard-coded output list. diagnostics.py loops over every snapshot
  in `snapshots_npy/` (no fixed output count or time grid). Its slice/profile/iso times (0.1, 0.5, 1.0) are unchanged.
- No new CPU pre-flight (variant spec: the baseline pre-flight job 23688832 covers the physics; t = 0 state is identical).

## Expected numbers (64^3, CFL 0.5 incl.)
First dt 8.48e-5 (heat, c_p), acoustic 2.60e-3 (x30.7), viscous 26.2. lambda_diff/lambda_ac (c_v) 61.4 at t = 0.
Rows t <= 1.2 must reproduce the baseline (430 steps to t = 1.204). ~600 steps total expected; baseline wall 22.4 ms/step.

## Jobs
(filled below)

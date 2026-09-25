<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3 / N64_t2.5

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t2.5`: N = 64^3, end_time 2.5, save_dt 0.05 |
| old lane id | `C3_long` (old folder `experiments/P2_point_explosion/C3_long/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_long_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `e0ac705f9d694fc46d07ff037c29beec70df2b25` (path-only edits of 2026-09-25 are noted there) |

**What it is.** The P2 baseline run to t_end = 2.5 (late-time lambda ratio).

**Jobs.** production 23692044 (L40S). No pre-flight (baseline 23688832 covers it).

**First dt.** 8.477106e-5 (heat c_p); heat binds steps 1-383, acoustic from step 384.

**Headline numbers.** 559 steps to t = 2.50211; steps 1-430 bit-identical to the baseline; lambda_diff/lambda_ac (c_v) 1.40 (t=1.2) -> 1.056 (t=2.5); the shock is within 1-3 cells of the periodic face at t = 2.5; wall 20.97 ms/step; t_f 6.36 +- 0.31 ms.

## Folder guide (layout v2)
- `code/` the lane's scripts for this run (`*.py`, `*.slurm`, `deploy.sh`, `PROVENANCE.txt`). Submit the Slurm files
  from `code/` (`cd code && sbatch <file>`); logs go to `../logs/`.
- `setup/` case JSONs (bytes unchanged, sha256 pinned in run_meta), `numerical_setup.json`, and the run's
  `run_meta.json` / `conversion.json`.
- `output/` the JAX-Fluids case folder(s) with `domain/data_*.h5` and `output.log` (ORCD only).
- `snapshots/` conservative `.npy` snapshots + sidecars (ORCD; a few runs also carry a local copy).
- `tables/` step logs, timing, run summary, diagnostics csv/json.
- `plots/` runplots layout v2 (`png/`, `pdf/`, `json/`, `animation/`) and `lane_diagnostics_png/` (the lane's own
  diagnostics PNGs, PNG only).
- `logs/` Slurm logs of this run (ORCD).

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P2 point explosion, lane C3_long (baseline C3_mu1em6 run to t_end = 2.5)

Spec: [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md) (lane row C3_long) and [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Baseline: `../C3_mu1em6/` (its README has the baseline tables).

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
- No pre-flight (see above). Deploy: 12/12 sha256 identical local vs remote; `build_case --check` IDENTICAL in the job log.
- 64^3 production job 23692044 (L40S, node3008, 1 min 50 s total; simulate 69.2 s). Status ok. 559 steps to t = 2.50211.
  All 51 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks.
  - Reproduction: steps 1-430 (t, dt_used, dt_next, max T, min rho, max alpha, max sum|u|+c, binding) and all 25 diagnostics
    rows t <= 1.204 are bit-identical to baseline job 23689824 (max rel diff 0; wall-time column excluded).
  - First dt 8.477106e-5, heat (c_p). Heat binds steps 1-383 (t <= 0.8135); acoustic from step 384 to the end. Viscous never binds.
    dt: 9.0e-3 (t=1.2), 9.8e-3 (1.5), 1.03e-2 (2.0), 1.065e-2 (2.5).
  - lambda_diff/lambda_ac (c_v, 3|v|+c): 1.40 (t=1.2), 1.28 (1.5), 1.226 (2.0), 1.056 (2.5). Plateau 1.22-1.24 over t = 1.75-2.10,
    then falls from t = 2.16. c_p version: 0.841, 0.769, 0.736, 0.634. Alpha max in the centre cell (r = 0.0135) at every output from t = 0.45.
  - Min rho 0.0462 at t = 2.502 (centre; global minimum). Max T 0.0583 at t = 2.5. Max Mach 1.212 (t = 0.403); first below 1 at t = 2.354 (0.996); 0.978 at t = 2.5.
  - Fronts at t = 2.5: pressure jump (p = 2 p0) flag 'edge' on all 6 axes (p >= 2 p0 in the last cell, r = 0.4922, 0.0078 from the faces)
    from output t = 2.407 on. Shock max-|drho/dr| (neg) axis lines 0.4922, rays 0.484 (axes) / 0.498 (diagonals); rho peak 0.477 (axes) / 0.480 (diagonals).
    Nearest shock-to-face distance: 0.0078 (p-jump, neg-grad axis line), 0.016 (neg-grad axis ray), 0.023 (rho peak). The spec premise 'shock inside at 2.5' holds for the rho-peak / gradient measures (>= 1 cell), not for the p-jump foot.
  - Energy (t = 2.5): kinetic 4.90e-4 (peak 5.345e-4 at t = 0.55); thermal minus background 1.485e-3. Conservation max over outputs: mass 8.3e-15, energy 2.4e-14, momentum/mass0 2.1e-19.
  - Limiter counts zero at every step. Wall 20.97 ms/step (steps >= 10). t_f (E1 wrapper, t = 0.502) 6.36 +- 0.31 ms.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

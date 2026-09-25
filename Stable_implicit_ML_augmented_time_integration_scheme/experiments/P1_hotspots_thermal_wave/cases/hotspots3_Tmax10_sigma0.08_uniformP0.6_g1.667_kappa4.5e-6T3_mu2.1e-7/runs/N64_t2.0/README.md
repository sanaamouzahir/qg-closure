<!-- layout-v2 run header (restructure 2026-09-25) -->
# hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7 / N64_t2.0

| | |
|---|---|
| case | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7` ([case README](../../README.md)) |
| run | `N64_t2.0`: N = 64^3, end_time 2.0, save_dt 0.1 |
| old lane id | `10k0` (old folder `experiments/P1_thermal_wave_pilot/10k0/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 |
| conductivity | `lambda T: 4.5e-6 * T**3` |
| viscosity mu | 2.1e-07 (constant) |
| initial state | rho = 1/T at t = 0, uniform p = 0.6; T = 1 + 9 sum of 3 Gaussians (sigma 0.08, T_max 10) |
| source Q | none |
| case JSON | `setup/case_10k0_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `8c840dc1e77c3319c52b625428a52e964ad01740` (path-only edits of 2026-09-25 are noted there) |

**What it is.** P1 thermal-wave pilot, lane 10k0 at 64^3: as lane k0 with 10x the conductivity (kappa0 = 4.5e-6).

**Jobs.** pre-flight 23679883 (read the wrong dt), 23680129 (fixed read, PASS); production 23680331 (L40S).

**First dt.** 4.12243e-4 (heat-limited); heat -> acoustic crossover at step 63/64, t = 0.0414.

**Headline numbers.** 1797 steps to t = 2.0003; wall 10.95 ms/step (excl. the two compile steps); t_f = 3.49 +- 0.10 ms.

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
- `preflight/N32/tables/preflight.json` the 32^3 CPU pre-flight.

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P1 thermal-wave pilot, lane 10k0 (kappa0 = 4.5e-6, 64^3 only)

Spec: [`spec/P1_SPEC.md`](../../../../spec/P1_SPEC.md). The only difference from lane k0 is the kappa literal (`lambda T: 4.5e-6 * T**3`).
Viscosity stays at 2.1e-7 (spec §3).

## Files
- `build_case.py` writes `case_10k0_32.json`, `case_10k0_64.json` and `numerical_setup.json`. The numerical setup is
  built from JAX-Fluids' own `examples/examples_3D/01_tgv/numerical_setup.json`. `--check` rebuilds it from the
  REMOTE clone and byte-compares; every job runs this check first.
- `preflight.py` + `P1_10k0_preflight.slurm`: the §6 CPU pre-flight at 32^3. Output: `results_32_preflight/preflight.json`.
- `run_pilot.py` + `P1_10k0_run64.slurm`: the §7 GPU run (L40S), then the §8 diagnostics in the same job.
- `diagnostics.py` (+ `P1_10k0_diag.slurm` to rerun it alone on CPU): §8 CSV, summary and PNGs.
- `deploy.sh` (the E1 pattern, prints sha256 on both sides), `PROVENANCE.txt` (the source commit, L017).

## Knobs (recorded)
- Numerics: TGV setup (halo 5, RK3, CFL 0.5, GODUNOV HLLC/EINFELDT WENO5-Z CHAR-PRIMITIVE, CENTRAL4 dissipative).
  Convective, viscous and heat flux are on; volume force is off; float64 compute and output.
- **Positivity: OFF.** The TGV file has no `positivity` block, so the reader defaults apply (no flux limiter, no
  interpolation limiter). Revisit this if min rho approaches 0.
- Logging frequency is 1 (reader default), so every step's dt and wall clock land in `output.log`.
- Outputs are written at the first step with t >= k*0.1. JAX-Fluids does not clip dt to hit save times, so
  snapshot times are 0.1k + (less than one dt). The exact t is in each h5 file and sidecar.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_thermal_wave_pilot/10k0/)
- `results_64/thermal_wave_pilot_10k0_64/domain/data_*.h5` (JAX-Fluids output) and `.../output.log`
- `results_64/step_log.csv` (step, t, dt, wall_step_s; t and dt at the log's 6 significant digits)
- `results_64/snapshots_npy/cons_XX_t*.npy` ((5,N,N,N) float64, rho, rho u, rho v, rho w, E) plus a `.json` sidecar each
- `results_64/run_summary.json` (conversion check, wall per step, t_f)
- `results_64/diagnostics/` (diagnostics.csv, step_history.csv, summary.json, PNGs)
- `logs/*.log` (Slurm)

## Expected numbers (§5, 10k0 column) and the grid-sampled values
Cell centres sit at (i+0.5)/N, so no cell centre lands exactly on a spot centre.

| quantity | spec (continuous peak) | grid-sampled 32^3 | grid-sampled 64^3 |
|---|---|---|---|
| max T | 10 | 9.97943 | 9.96744 |
| min rho | 0.1 | 0.100206 | 0.100327 |
| acoustic dt | 8.23e-4 (64) | 1.6487e-3 | 8.2485e-4 |
| heat dt (c_p) | 4.07e-4 (64) | 1.6411e-3 | 4.1224e-4 |
| heat dt (c_v) | – | 9.846e-4 | 2.4735e-4 |
| viscous dt | ~25 (64) | 49.9 | 12.5 |
| max abs(T-1), boundary cells | 8.0e-3 (face plane) | 1.62e-2 | 1.14e-2 |

The spec's viscous value leaves out the CFL factor 0.5 (it is (3/14)dx^2/nu = 24.9). Every other column includes CFL.
Heat governs at 64^3 by x2.00. At 32^3 the two limits nearly tie (heat wins by 0.5%).

## Jobs and results (2026-09-24)
- Pre-flight job 23679883 read the wrong dt: the value stored after step 1, which is the dt for step 2.
  JAX-Fluids computes dt from the post-step state for the NEXT step. Pre-flight job 23680129 (the fixed read)
  passed every check. The two exceptions are the spec's min rho / max T tolerances, which cell-centre sampling
  cannot meet; both values equal the analytic cell-centre values to 1e-12.
- Production job 23680331 (L40S, node3006, 2 min 06 s total):
  - 1797 steps to t = 2.0003. The first dt, 4.12243e-4, is heat-limited.
  - Heat to acoustic crossover at step 63/64, t = 0.0414. It shows as a kink in step_log.csv. The value
    diagnostics interpolates between output times (0.065) is too coarse to use.
  - Wall time: 10.95 ms per step, excluding steps 1-2, which both compile (about 26 s each).
    diagnostics' `mean_wall_step_s_steps_ge2` still includes the step-2 compile.
  - t_f (term set C, t = 1.0) = 3.49 ± 0.10 ms.
  - The t = 0 conservative conversion matches the manager buffer exactly (0.0).
- Known limitation: step_log t has the log's 6 significant digits. At a few output times diagnostics'
  dt_used / dt_next / cum_steps can be off by one step (relative dt error up to 3e-4).

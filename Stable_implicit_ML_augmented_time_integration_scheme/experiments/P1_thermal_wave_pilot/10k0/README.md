# P1 thermal-wave pilot, lane 10k0 (kappa0 = 4.5e-6, 64^3 only)

Spec: `../P1_SPEC.md`. The only difference from lane k0 is the kappa literal (`lambda T: 4.5e-6 * T**3`).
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

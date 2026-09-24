# P2 point explosion, lane C03_mu1em6 (kappa0 = 0.0216, beta = 0.3, mu = 1.0e-6)

Spec: `../P2_SPEC.md`. This lane is lane C03 (`../C03/`) rerun with ONE change: **mu = 1.0e-6** instead of
1.008e-2 (= 0.7 kappa0 / c_p, spec §4). The spec's §4 mu column is superseded for this lane (user-approved).

## Why the change
In lane C03 (64^3 job 23686405) mu = 0.7 kappa0 / c_p made the run viscous-bound for 99% of steps
(heat -> viscous crossover at step ~46, t ~ 0.048), max rho 1.31, kinetic energy share 8%: no blast developed.
The viscosity was tied to the conduction coefficient, so its effect could not be separated from conduction's.
This rerun decouples them: mu = 1.0e-6 (the lane-S value, kept nonzero so the viscous path runs) and
kappa0 = 0.0216 as in C03. It isolates the conduction effect; compare against lane S (kappa0 = 0, same mu).

## Files (copies of `../C03/`, commit 23f78ee lineage)
Code is identical to C03 except: `LANE = "C03_mu1em6"` (file names / case_name), `MU = 1.0e-6` in
`build_case.py`, docstring first lines, remote paths in `deploy.sh` and the Slurm scripts
(`P2_C03m_{preflight,run64,diag}.slurm`). `numerical_setup.json` is byte-identical to C03's. The case JSONs
differ from C03's in exactly two lines: `case_name` and `dynamic_viscosity.value` (1e-06).
Numerics, IC, kappa, positivity block and logging are unchanged (see `../C03/README.md`, "Knobs"):
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```

## Expected step sizes at t = 0 (grid-sampled, CFL 0.5 included)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 3.3909e-3 | 8.4771e-4 | 2.1193e-4 |
| heat dt (c_v) | 2.0345e-3 | 5.0863e-4 | 1.2716e-4 |
| viscous dt (mu = 1e-6) | 104.6 | 26.16 | 6.54 |
Heat (c_p) binds at t = 0; viscous is irrelevant unless min rho falls below ~3e-5 (64^3: dt_visc = 26.16 * min rho).
lambda ratios at t = 0 are mu-independent (C03 values: 64^3 6.144 (c_v) / 3.686 (c_p)).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C03_mu1em6/)
`results_32_preflight/preflight.json`; `results_64/` (h5, step_log.csv, snapshots_npy/, run_summary.json,
diagnostics/); `logs/`.

## Jobs and results
(filled in as jobs complete)

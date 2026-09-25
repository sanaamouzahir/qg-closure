<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C03_mu1em6` (old folder `experiments/P2_point_explosion/C03_mu1em6/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.0216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C03_mu1em6_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `f3601eda7dbf581aa077b445a0c06d89c168c19c` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Lane C03 rerun with mu = 1.0e-6 (viscosity decoupled from conduction): weak T^3 conduction blast.

**Jobs.** pre-flight 23688768 (CPU 32^3, 16/16 pass); production 23688914 (L40S, diagnostics in the same job).

**First dt.** 8.47711e-4 (heat c_p); acoustic binds from t = 0.102.

**Headline numbers.** 262 steps to t = 1.20633; wall 20.2 ms/step; t_f 6.34 +- 0.26 ms; max Mach 1.217; limiters 0.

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

# P2 point explosion, lane C03_mu1em6 (kappa0 = 0.0216, beta = 0.3, mu = 1.0e-6)

Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). This lane is lane C03 (`../C03/`) rerun with ONE change: **mu = 1.0e-6** instead of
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
- Deploy: commit f3601ed (PROVENANCE e1cdd2d), sha256 12/12 identical both sides; remote `build_case --check` IDENTICAL.
- Pre-flight job 23688768 (CPU, node3114, 23 s): 16/16 checks pass; numbers reproduced in numpy.
  IC identical to C03 (rho == 1, max T 0.9999986995, p - 0.6 T = 0, v = 0). First dt 3.39086e-3 = heat (c_p),
  rel 1.5e-14 vs formula; acoustic 5.2083e-3, viscous 104.63, heat c_v 2.0345e-3. Limiters 0.
  20 steps (t = 0.0970): finite; mass rel -1.1e-16, energy rel -9.2e-16, momentum <= 6.9e-20.
  At t = 0.097: min rho 0.308 (C03 0.447), max T 0.390 (0.488), max Mach 0.915 (0.81); ACOUSTIC binds (C03: viscous).
- 64^3 GPU job 23688914 (L40S, node3511): simulate() 65.3 s, 262 steps to t = 1.20633 (C03: 3422), status ok.
  First dt 8.47711e-4 (heat c_p), bit-identical to C03. Heat binds at t = 0 and 0.050; acoustic from t = 0.102 to the end
  (heat c_p margin closest 1.17 at t = 0.352). dt 8.48e-4 .. 7.54e-3. Viscous limit = 26.16 x min rho, lowest 0.848.
  min rho: output min 0.0324 (t = 0.254, r = 0.0135); stage min 0.0273 at step 109, t = 0.2796; then re-compression:
  min rho 0.110 by t = 0.320, max T 0.204 (t = 0.303) -> 0.339 (t = 0.352). Limiters 0 at every stage of every step.
  max rho 2.976 (t = 0.402; C03 1.408). Max Mach 1.217 (t = 0.303; C03 0.922). Kinetic share 18-19% after t = 0.15
  (C03 7-8%). Shock radius from p at t = 1.206: 0.362 (C03 0.304 at 1.200). lambda_diff/lambda_ac (c_v): 6.14 (t=0),
  2.58 (0.05), 1.04 (0.10), 0.86 (0.25), 1.67 (0.352), 0.80 (0.50), 0.61 (1.2).
  Wall 20.2 ms/step (steps >= 10); t_f (t = 0.5013) 6.34 +- 0.26 ms. t=0 conversion check 0.0.
  Mass drift <= 2.9e-15, energy <= 1.1e-14. The sec.-8 diagnostics ran in the same job (exit 0): results_64/diagnostics/.

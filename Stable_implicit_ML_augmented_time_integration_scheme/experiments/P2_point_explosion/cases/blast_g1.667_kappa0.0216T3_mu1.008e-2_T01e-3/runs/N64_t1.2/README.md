<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C03` (old folder `experiments/P2_point_explosion/C03/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.0216 * T**3` |
| viscosity mu | 0.01008 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C03_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `23f78ee4df96c96c012d8b58fa5cd1ca13575768` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Blast with weak T^3 conduction (kappa0 = 0.0216, beta 0.3) and the spec's coupled viscosity mu = 1.008e-2.

**Jobs.** pre-flight 23686227 (CPU 32^3, 16/16 pass); production 23686405 (L40S); diagnostics 23687179 (CPU).

**First dt.** 8.47711e-4 (heat c_p); heat -> viscous crossover at t ~ 0.048, viscous binds after that.

**Headline numbers.** 3422 steps to t = 1.20007; wall 19.3 ms/step; t_f 6.06 +- 0.29 ms; limiters 0; viscous-bound, no blast developed (superseded by lane C03_mu1em6).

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

# P2 point explosion, lane C03 (kappa0 = 0.0216, beta = 0.3, mu = 1.008e-2)

Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Lane C03 differs from the other lanes only in the kappa literal
(`lambda T: 0.0216 * T**3`) and mu = 1.008e-2 (= 0.7 kappa0 / 1.5).

## Files
- `build_case.py` writes `case_C03_{32,64,128}.json` and `numerical_setup.json`. The numerical setup is
  built from JAX-Fluids' own `examples/examples_3D/01_tgv/numerical_setup.json`. `--check` rebuilds it from
  the REMOTE clone and byte-compares; every job runs this check first.
- `preflight.py` + `P2_C03_preflight.slurm`: the §7.1 CPU pre-flight at 32^3 -> `results_32_preflight/preflight.json`.
- `run_pilot.py` + `P2_C03_run64.slurm`: the §7.2 GPU run (L40S), then the §8 diagnostics in the same job.
- `diagnostics.py` (+ `P2_C03_diag.slurm` to rerun it alone on CPU): §8 CSV, summary and PNGs.
- `deploy.sh` (E1/P1 pattern, sha256 on both sides), `PROVENANCE.txt` (source commit, L017).
- 128^3 case file exists; no 128^3 run without the coordinator's instruction (§7.3).

## Knobs (recorded)
- Material: ideal gas gamma = 1.6666666666666667, R = 0.6 (c_v 0.9, c_p 1.5); mu CUSTOM 1.008e-2 (constant);
  bulk viscosity 0; kappa CUSTOM `lambda T: 0.0216 * T**3`; all nondimensionalization references 1.0.
- IC: rho = 1.0 (float literal), u = v = w = 0.0, p = the §3 lambda verbatim
  (T0 = 1e-3, Ts = 1, r0 = 0.08, delta = 1/128, centre (0.5, 0.5, 0.5)).
- Domain [0,1]^3, PERIODIC on all six faces (the spec leaves BCs as P1; the Sedov shock reaches
  r_s(1.2) = 0.355 < 0.5, so it never meets a face). end_time 1.2, save_dt 0.05.
- Numerics: TGV setup (halo 5, RK3, CFL 0.5, GODUNOV HLLC / EINFELDT / WENO5-Z / CHAR-PRIMITIVE,
  CENTRAL4 dissipative x3). Convective, viscous and heat flux on; volume force off; float64 compute and output.
- **Positivity: ON.** Exact block written into `numerical_setup.json` -> `conservatives`:
  ```json
  "positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
                 "is_interpolation_limiter": true, "limit_velocity": false}
  ```
  Source at 819edcd: `input/numerical_setup/read_positivity.py` (keys `flux_limiter` in
  `TUPLE_POSITIVITY_FIXES = ("SIMPLE","NASA","HAS")`, default False; `flux_partition` in
  ("UNIFORM","CELLSIZE","WAVESPEED"), default UNIFORM; `is_interpolation_limiter`, `limit_velocity`,
  `is_thinc_interpolation_limiter`, `is_volume_fraction_limiter`, `is_acdi_flux_limiter`, all default False);
  `data_types/numerical_setup/conservatives.py:76` (`PositivitySetup`). NASA = Wong et al. 2021 binary switch to a
  first-order HLLC/WENO1 flux (`solvers/positivity/limiter_flux.py:252-254`). HAS is marked "TODO NEEDS UPDATE"
  (`limiter_flux.py:211`) and is not used. `limit_velocity: false` = the interpolation limiter drops only
  (rho, p) to WENO1 (`limiter_interpolation.py`, `get_limit_ids`, SINGLE-PHASE). The THINC / volume-fraction /
  ACDI limiters are multiphase-only and stay at their default (false). Thresholds in double precision
  (`config/precision.py:54-55`): density 1e-12, pressure 1e-10, so they act only on near-zero or negative states.
- Logging: `"output": {"logging": {"is_positivity": true, "is_only_last_stage": false}}`, so every RK stage's
  `positivity_counter` is stored. `run_pilot.py`'s `after_step_end` callback records them per step
  (limiter counts are not in the h5 files).
- Outputs are written at the first step with t >= k*0.05. JAX-Fluids does not clip dt to hit save times.

## Expected numbers (§6) and the grid-sampled values (numpy, cell centres (i+0.5)/N)
The centre 0.5 is a cell face for even N, so the nearest cell centre is at r = sqrt(3)/(2N).

| quantity | spec | 32^3 sampled | 64^3 sampled | 128^3 sampled |
|---|---|---|---|---|
| max T | 1 | 0.9999986995 | 0.9999999593 | 0.9999999928 |
| min T | 1e-3 | 1.000e-3 | 1.000e-3 | 1.000e-3 |
| acoustic dt | 2.60e-3 (64) / 1.30e-3 (128) | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| viscous dt | 2.6e-3 (64) / 6.5e-4 (128) | 1.0380e-2 | 2.5950e-3 | 6.4876e-4 |
| heat dt (c_p) | 8.48e-4 (64) / 2.12e-4 (128) | 3.3909e-3 | 8.4771e-4 | 2.1193e-4 |
| heat dt (c_v) | - | 2.0345e-3 | 5.0863e-4 | 1.2716e-4 |
| acoustic / heat_cp | ~3 | 1.536 | 3.072 | 6.144 |
| viscous / heat_cp | - | 3.061 | 3.061 | 3.061 |
| lambda_diff_cv / lambda_ac | - | 3.072 | 6.144 | 12.288 |
| lambda_diff_cp / lambda_ac | - | 1.843 | 3.686 | 7.373 |
| E_total(t=0), grid | - | 2.8337e-3 | 2.8752e-3 | 2.8736e-3 |

Heat (c_p) binds at t=0 on all grids. At 64^3 viscous (2.595e-3) is 0.35% below acoustic (2.604e-3).
Energy: background p0/(gamma-1) = 9.0e-4; the continuous excess of the tanh profile is 1.9736e-3
(the spec's 1.928e-3 is the sharp-sphere value; the tanh edge adds 2.4%). Continuous total 2.8736e-3;
the 32^3 grid sum is 1.4% low (cell-centre sampling of a 1/128 edge at dx = 1/32).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C03/)
- `results_32_preflight/preflight.json`
- `results_64/point_explosion_C03_64*/domain/data_*.h5` and `output.log`
- `results_64/step_log.csv` (per step: t, dt used, dt_next, limiter counts summed over the 3 RK stages,
  stage-min rho / p, host and JAX-Fluids wall clock)
- `results_64/snapshots_npy/cons_XX_t*.npy` ((5,N,N,N) float64: rho, rho u, rho v, rho w, E) + `.json` sidecars
- `results_64/run_summary.json`, `results_64/diagnostics/`, `logs/*.log`

## Jobs and results
- Pre-flight job 23686227 (CPU, node3111, 21 s): all 16 checks pass. rho == 1 exactly; max T = 0.9999986995 =
  the sampled analytic value (diff 3.9e-16 over the field); min T = 1.000e-3; p - 0.6 T = 0 exactly; v = 0.
  First dt 3.39086e-3 = heat (c_p) limit, their dt vs formula rel 1.5e-14 (and 1.5e-14 after step 1).
  Acoustic 5.2083e-3, viscous 1.0380e-2, heat c_v 2.0345e-3. lambda_diff/lambda_ac = 3.07 (c_v) / 1.84 (c_p).
  kappa CUSTOM vs numpy rel 3.0e-16; their c_p = 1.5. Limiter counts 0 at initialisation and in all 3 stages of
  step 1. 20 RK3 steps (t = 0.0956): finite; mass rel -5.6e-16, energy rel -1.1e-15, momentum <= 5.4e-20.
  E_total(t=0) = 2.83372e-3 = numpy sum (rel 1.6e-15); 0.9861 x the continuous 2.87364e-3.
  Already at t = 0.0956 (32^3): max T 0.488, min rho 0.447, max Mach 0.81; viscous binds (4.64e-3 vs acoustic
  6.67e-3, heat c_p 1.30e-2); lambda_diff/lambda_ac = 0.93 (c_v) / 0.56 (c_p). Limiters 0 over the 20 steps.
- 64^3 GPU job 23686405 (L40S, node3208): simulate() finished in 129.4 s, 3422 steps to t = 1.20007, status ok.
  First dt 8.47711e-4 (heat c_p). Heat -> viscous crossover at step ~46, t ~ 0.048. After that viscous binds at every
  output; dt falls with the centre density (dt_viscous = 2.595e-3 * min rho) to 2.18e-4 at t = 1.2 (min rho 0.084 in the
  innermost cell, r = 0.0135). lambda_diff/lambda_ac (c_v): 6.14 (t=0), 2.84 (0.05), 1.74 (0.10), 0.93 (0.50), 0.63 (1.2).
  Wall per step 19.3 ms (JAX-Fluids clock, steps >= 10); t_f (t = 0.5 snapshot) 6.06 +- 0.29 ms.
  Limiter counts 0 at every stage of every step. t=0 conversion check 0.0. Mass / energy drift <= 2.0e-13.
  The in-job diagnostics step failed (diagnostics.py was not deployed yet, as planned); diagnostics ran as
  CPU job 23687179 (P2_C03_diag.slurm) after deploying commit 23f78ee: exit 0, results_64/diagnostics/.

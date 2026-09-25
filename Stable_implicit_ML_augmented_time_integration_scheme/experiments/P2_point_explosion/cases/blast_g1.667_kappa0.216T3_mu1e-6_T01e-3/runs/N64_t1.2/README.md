<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_mu1em6` (old folder `experiments/P2_point_explosion/C3_mu1em6/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_mu1em6_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `3570b56c1f6c66758876c6bd218f1c7dbc482add` (path-only edits of 2026-09-25 are noted there) |

**What it is.** The P2 baseline: blast with T^3 conduction kappa0 = 0.216 (beta 3), mu = 1.0e-6, 64^3.

**Jobs.** pre-flight 23688832 (CPU 32^3, 23/23 pass); production 23689824 (L40S).

**First dt.** 8.477106e-5 (heat c_p); heat binds steps 1-383 (t <= 0.8135), acoustic from step 384 (t = 0.821).

**Headline numbers.** 430 steps to t = 1.20404; lambda_diff/lambda_ac (c_v) 61.4 (t=0) -> 1.40 (t=1.2); kinetic peak 27% of E0; wall 22.4 ms/step; t_f 6.40 +- 0.38 ms; limiters 0.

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

# P2 point explosion, lane C3_mu1em6 (kappa0 = 0.216, beta = 3, mu = 1.0e-6)

Rerun of lane C3 (`../C3/`) at 64^3 with the viscosity DECOUPLED from the conduction.
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Its sec. 4 mu column (mu = 0.7 kappa0/c_p = 1.008e-1 for C3) is SUPERSEDED for this lane.

## The one change: mu = 1.008e-1 -> 1.0e-6 (user-approved, 2026-09-24)
- Why: at mu = 0.7 kappa0/c_p the C3 64^3 run (job 23687584) was viscous-bound from step 97 (t = 0.0133) to the end.
  Max Mach was 0.46, max rho 1.19, and the kinetic share stayed below 1%. So there was no blast.
- This rerun keeps everything else identical, so it isolates the conduction effect.
- mu = 1.0e-6 is the value lane S already uses, so the viscous path still runs.
- Code: `build_case.py` sets `MU = 1.0e-6`. Only `dynamic_viscosity.value` and `case_name` differ from the C3 case files.
- Other edits vs `../C3/` (labels only): `LANE = "C3_mu1em6"` (file names `case_C3_mu1em6_*.json`),
  slurm job names / lane path, deploy target path, and the printed sec.-6 viscous expectation in `run_pilot.py`.
  `numerical_setup.json` is a byte copy of C3's (identical numerics, incl. the positivity and logging blocks).

## Files
Same roles as in `../C3/README.md`: `build_case.py` (`--check` rebuilds from the REMOTE JAX-Fluids TGV file
and byte-compares), `preflight.py` + `P2_C3_mu1em6_preflight.slurm` (sec. 7.1, 32^3 CPU, incl. the E1-wrapper
check with CUSTOM kappa and both limiters), `run_pilot.py` + `P2_C3_mu1em6_run64.slurm` (sec. 7.2 L40S run
plus the sec. 8 diagnostics), `diagnostics.py` (+ `P2_C3_mu1em6_diag.slurm`), `deploy.sh`, `PROVENANCE.txt`.

## Case
As C3: unit periodic box, rho = 1.0, v = 0, p = the sec. 3 lambda verbatim, ideal gas gamma = 5/3, R = 0.6
(c_v = 0.9, c_p = 1.5), `thermal_conductivity` CUSTOM `"lambda T: 0.216 * T**3"`,
`dynamic_viscosity` CUSTOM **1.0e-6**, bulk viscosity 0. end_time 1.2, save_dt 0.05.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected first-step limits (CFL 0.5 incl.; grid-sampled at the cell centres)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 3.3909e-4 | 8.4771e-5 (spec 8.48e-5) | 2.1193e-5 |
| heat dt (c_v) | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.2 | 6.54 |
| acoustic / heat_cp | 15.4 | 30.7 | 61.4 |

Heat (c_p) binds at t = 0. At 64^3 dt_visc = 26.2 min rho, so viscous binds only if that falls below the other two limits (min rho < 3.2e-6 against the t=0 heat limit).
Risk (sec. 6): with mu tiny the centre may empty as in lane S (min rho 0.015). alpha = kappa T^3/(rho c_v) could then spike and collapse dt.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_mu1em6/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23688832 (CPU, 32^3, node3103): all 23 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly;
    p - 0.6 T = 0; v = 0; T field vs numpy analytic 3.9e-16. E0 (excl. background) 1.934e-3.
  - First dt 3.39086e-4 = heat (c_p) limit, rel 1.4e-15 vs the formula. Acoustic 5.2083e-3 (x15.4),
    viscous 104.63 (x3.1e5; C3 had x3.06), heat (c_v) 2.0345e-4. Dt stored after step 1 matches the formula to 1.4e-15.
  - 20 RK3 steps, finite (t = 9.731e-3). Mass rel 0, energy (incl. background) rel -9.2e-16, momentum/mass0 < 2e-20.
    Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.760, min rho 0.860, max Mach 0.209,
    dt 7.33e-4. (C3: 0.760, 0.880, 0.40, 7.65e-4.)
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 1.9e-14; least-squares dt equals the
    stepper's dt to 5.6e-16. Wrapper counters non-None for both limiters. f eager vs jit 2.4e-15. jvp finite (norm 1.70e4).
- 64^3 production job 23689824 (L40S, node3406, 1 min 51 s total; simulate 69.5 s). Status ok. 430 steps to
  t = 1.20404 (C3: 8268 steps). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks.
  - First dt 8.477106e-5, heat (c_p) limit (= sampled value; spec 8.48e-5). Acoustic 2.6042e-3 (x30.7), viscous 26.16.
  - Heat (c_p) binds steps 1-383 (t <= 0.8135). Acoustic binds from step 384 (t = 0.821) to the end. Viscous never binds.
    (C3: heat steps 1-96, viscous from step 97.) dt grows 8.48e-5 -> 7.3e-4 (t=0.05) -> 4.3e-3 (t=0.5) -> 9.0e-3 (t=1.2).
  - dt_acoustic/dt_heat_cp: 30.7 (t=0), 4.82 (0.05), 2.11 (0.10), 1.13 (0.30), 1.57 (0.50), 1.01 (0.81), 0.74 (1.2).
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 8.46 (0.05), 3.61 (0.10), 1.98 (0.30), 2.99 (0.50), 1.93 (0.81), 1.40 (1.2).
    c_p version: 36.9, 5.08, 2.16, 1.19, 1.80, 1.16, 0.84. The alpha max sits in the centre cell (r = 0.0135) except
    t = 0.10-0.40, when it is on a shell at r = 0.04-0.09.
  - Centre: min rho 1 -> 0.0725 (t = 0.35, centre) -> 0.121 (t = 0.58, off-centre shell) -> 0.0673 (t = 1.204, centre;
    global minimum, last step). Max T 1 -> 0.118 (t = 0.43) -> 0.140 (t = 0.52, centre) -> 0.0776 (t = 1.2).
    Max alpha_cv 0.240 -> 0.00351 (t = 0.37) -> 0.00473 (t = 0.48) -> 0.00167 (t = 1.2). No dt collapse; dt dips from
    5.8e-3 (t = 0.37) to 4.3e-3 (t = 0.49) during that re-compression.
  - Flow: max Mach 0.73 (t=0.05), > 1 from t ~ 0.15, peak 1.21 (t = 0.40), 1.13 at t = 1.2. Max rho 2.92 at t=0.5
    (r = 0.243), so the rho = 2 iso-surface is populated. Max p/p0 50 (t=0.5), 23 (t=1.0), 19 (t=1.2).
    Pressure-jump radius 0.273 (t=0.5), 0.380 (t=1.2); max-|drho/dr| (neg) radius 0.258 / 0.367.
    Thermal front (T = 0.1): 0.138 (t=0.5), 0.098 (t=0.81); absent from t = 0.91 on (max T < 0.1).
  - Energy: kinetic peaks at 5.34e-4 (t = 0.50-0.60), i.e. 27% of E0 = 1.975e-3 (C3: 1.72e-5). Thermal minus background
    1.975e-3 -> 1.44e-3. Conservation (max over outputs): mass 3.4e-15, energy (incl. background) 1.8e-14,
    momentum/mass0 < 1.5e-19.
  - Limiter counts are zero at every step (all 3 RK stages). min p over all stages 6.0e-4; min rho over all stages 0.06726.
  - Wall time 22.4 ms per step (steps >= 10). t_f (E1 wrapper, limiters in the graph, t = 0.502) is 6.40 +- 0.38 ms.
  - Field dt vs JAX-Fluids dt_next: <= 1.4e-13 while heat binds, <= 5e-16 while acoustic binds (tolerance 1e-9).
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

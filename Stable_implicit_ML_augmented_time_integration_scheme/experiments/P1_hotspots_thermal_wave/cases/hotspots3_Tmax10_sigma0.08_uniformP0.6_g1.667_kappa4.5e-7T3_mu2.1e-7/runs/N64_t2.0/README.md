<!-- layout-v2 run header (restructure 2026-09-25) -->
# hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7 / N64_t2.0

| | |
|---|---|
| case | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7` ([case README](../../README.md)) |
| run | `N64_t2.0`: N = 64^3, end_time 2.0, save_dt 0.1 |
| old lane id | `k0` (old folder `experiments/P1_thermal_wave_pilot/k0/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 |
| conductivity | `lambda T: 4.5e-7 * T**3` |
| viscosity mu | 2.1e-07 (constant) |
| initial state | rho = 1/T at t = 0, uniform p = 0.6; T = 1 + 9 sum of 3 Gaussians (sigma 0.08, T_max 10) |
| source Q | none |
| case JSON | `setup/case_thermal_wave_pilot_k0_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `624f7cdb6b2b67304eb2ceda36febd82c26e43e5` (path-only edits of 2026-09-25 are noted there) |

**What it is.** P1 thermal-wave pilot, lane k0 at 64^3: three Gaussian hot spots (T_max 10) relax by T^3 conduction in a uniform-pressure periodic box.

**Jobs.** pre-flight 23680028 (CPU 32^3, PASS; spec-literal peak tolerances fail by design); production 23680258 (L40S).

**First dt.** 8.2485e-4 (acoustic; equals the recomputed sec. 5 value). Acoustic binds throughout.

**Headline numbers.** 2109 steps to t = 2.0; simulate 84 s; wall 11.5 ms/step; t_f = 3.49 ms.

**Duplicated code/setup (ruling 2026-09-25).** Lane k0 served two runs from one folder. Its `code/` and `setup/`
were copied into both `runs/N64_t2.0/` and `runs/N128_t2.0/`; the two copies are identical except the
run-specific paths (`E=` in the Slurm files, `R=` in `deploy.sh`). Each copy's `run_pilot.py` refuses an `--N`
that does not match its run folder, so use `P1_k0_run64.slurm` from N64_t2.0 and `P1_k0_run128.slurm` from N128_t2.0.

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
- `preflight/N32/tables/preflight.json` the lane's 32^3 CPU pre-flight (it serves both k0 runs).

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P1 thermal-wave pilot: lane k0 (kappa0 = 4.5e-7)

The spec is [`spec/P1_SPEC.md`](../../../../spec/P1_SPEC.md). This lane runs 64^3 first, then 128^3.

## What is set up
- `build_case.py` builds `case_thermal_wave_pilot_k0_{32,64,128}.json` and `numerical_setup.json`. The numerical setup is the TGV file from JAX-Fluids 819edcd, with convective, viscous and heat flux all on, volume force off, and float64 compute and output. The rho lambda is checked byte for byte against the spec string.
- Physics: gamma 5/3, R = 0.6, p0 = 0.6, rho = 1/T at t=0, mu = 2.1e-7 (constant), kappa(T) = 4.5e-7 T^3. All four reference values are 1. The box is periodic and runs to end_time 2.0, saving every 0.1.
- Numerics: RK3 with CFL 0.5, WENO5-Z / HLLC / EINFELDT / CHAR-PRIMITIVE, CENTRAL4 dissipative stencils, 5 halo cells.
- **Positivity knob: OFF.** The TGV file has no positivity block, so JAX-Fluids uses its defaults (all limiters False). The run logs this and writes it to `run_meta.json`. Revisit if min rho gets close to 0.
- `preflight.py` (CPU, 32^3) runs checks a to e from spec section 6. `run_pilot.py` (GPU) runs the simulation, converts snapshots and times t_f. `diagnostics.py` produces the section 8 CSVs and PNGs.
- Slurm scripts: `P1_k0_preflight.slurm` (mit_normal, CPU), and `P1_k0_run64.slurm` / `P1_k0_run128.slurm` (mit_normal_gpu, one L40S, 8 cores, 64G, 4 h).

## Expected numbers (spec section 5, recomputed on the cell-centre grid)
| grid | acoustic dt | heat dt (c_p) | heat dt (c_v) | viscous dt | sampled max T |
|---|---|---|---|---|---|
| 32^3 | 1.649e-3 | 1.641e-2 | 9.85e-3 | 49.9 | 9.9794 |
| 64^3 | 8.249e-4 (spec 8.23e-4) | 4.122e-3 (spec 4.07e-3) | 2.47e-3 | 12.5 (spec "~25") | 9.9674 |
| 128^3 | 4.118e-4 (spec 4.12e-4) | 1.018e-3 (spec 1.02e-3) | 6.11e-4 | 3.11 (spec "~6") | 9.9987 |

Notes on the table:
- The spec's viscous column leaves out the CFL factor 0.5. The other two columns include it. This does not change which limit binds.
- Cell-centre sampling misses the exact peak T = 10. At 32^3 the sampled peak is 9.979, which is outside the spec's literal "10 ± 1e-3". The pre-flight therefore checks the IC against the exact sampled value (tolerance 1e-12) and reports the literal tolerance separately.
- Face tail: the analytic value on the face plane is 8.0e-3. The boundary cell layer sits dx/2 inside the face, so it reads 1.6e-2 at 32^3, 1.1e-2 at 64^3 and 9.5e-3 at 128^3. The IC Gaussians are not periodised, so the field has a small jump across each periodic face.

## Outputs (remote, mirroring this folder)
- `results_<N>/thermal_wave_pilot_k0_<N>/domain/data_*.h5`: JAX-Fluids output (21 files).
- `results_<N>/step_history.csv`, `run_meta.json`, `conversion.json`, `timing.json`.
- `results_<N>/snapshots_npy/cons_t*.npy`: (5,N,N,N) float64, interior only, each with a sidecar json.
- `results_<N>/diagnostics/`: `diagnostics.csv`, `fronts.csv`, `summary.json` and PNGs.
- `logs/`: the Slurm logs.

## Jobs
- Pre-flight: 23680028 (CPU, node1622). PASS. The two spec-literal peak tolerances fail by design, as explained above.
- 64^3: 23680258 (L40S, node3006). 2109 steps, simulate took 84 s. t_f = 3.49 ms, wall per step 11.5 ms.
- 128^3: 23680627 (L40S, node3006). 4218 steps, simulate took 398 s. t_f = 30.5 ms, wall per step 82.8 ms.
- First dt: 8.2485e-4 (64^3) and 4.1178e-4 (128^3). Both equal the recomputed section 5 values, and the acoustic limit binds throughout both runs.

<!-- layout-v2 run header (restructure 2026-09-25) -->
# hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7 / N128_t2.0

| | |
|---|---|
| case | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7` ([case README](../../README.md)) |
| run | `N128_t2.0`: N = 128^3, end_time 2.0, save_dt 0.1 |
| old lane id | `k0` (old folder `experiments/P1_thermal_wave_pilot/k0/results_128/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 |
| conductivity | `lambda T: 4.5e-7 * T**3` |
| viscosity mu | 2.1e-07 (constant) |
| initial state | rho = 1/T at t = 0, uniform p = 0.6; T = 1 + 9 sum of 3 Gaussians (sigma 0.08, T_max 10) |
| source Q | none |
| case JSON | `setup/case_thermal_wave_pilot_k0_128.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `624f7cdb6b2b67304eb2ceda36febd82c26e43e5` (path-only edits of 2026-09-25 are noted there) |

**What it is.** P1 thermal-wave pilot, lane k0 at 128^3 (same case as N64_t2.0, grid refined).

**Jobs.** production 23680627 (L40S). No own pre-flight: the lane's 32^3 pre-flight 23680028 (run N64_t2.0) covers it.

**First dt.** 4.1178e-4 (acoustic; equals the recomputed sec. 5 value). Acoustic binds throughout.

**Headline numbers.** 4218 steps to t = 2.0; simulate 398 s; wall 82.8 ms/step; t_f = 30.5 ms.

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

<!-- end layout-v2 run header -->
## Lane README

Lane k0 had one README for both grids; it is kept in [`../N64_t2.0/README.md`](../N64_t2.0/README.md) (historical text, old paths pre-2026-09-25).

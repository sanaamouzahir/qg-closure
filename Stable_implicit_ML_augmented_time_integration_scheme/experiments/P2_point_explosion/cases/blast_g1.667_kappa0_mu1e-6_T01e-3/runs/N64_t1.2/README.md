<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `S` (old folder `experiments/P2_point_explosion/S/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | none (kappa = 0) |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_S_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `49afe6630ee4a270ba09be85b94f921d9334b909` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Pure Sedov blast (no conduction), 64^3; the reference for the conduction lanes.

**Jobs.** pre-flight 23686409 (CPU 32^3, 19/19 pass); production 23686597 (L40S); diagnostics 23687578 (CPU).

**First dt.** 2.604167e-3 (acoustic, formula rel 1.7e-16). Acoustic binds at every output.

**Headline numbers.** 283 steps to t = 1.2031; wall 20.7 ms/step; t_f 6.23 +- 0.27 ms; interpolation limiter 48 activations (t = 0.254-0.262), flux limiter 0; Sedov shock-radius error 4.79% / 4.31% at t = 0.5 / 1.0 (from the S_128 README).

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

# P2 point explosion, lane S (kappa0 = 0, mu = 1e-6: the pure Sedov blast)

Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Lanes differ only in kappa0 and mu. Numerics are identical across lanes.

## Files
- `build_case.py` writes `case_S_{32,64,128}.json` and `numerical_setup.json`. The numerical setup is JAX-Fluids'
  own `examples/examples_3D/01_tgv/numerical_setup.json` (819edcd) plus four changes: all three flux flags on
  (volume force off), float64 compute and output, the positivity block below, and the logging block below.
  `--check` rebuilds from the REMOTE clone and byte-compares. Every job runs this check first.
- `preflight.py` + `P2_S_preflight.slurm`: sec. 7.1 CPU pre-flight at 32^3. Writes `results_32_preflight/preflight.json`.
- `run_pilot.py` + `P2_S_run64.slurm`: sec. 7.2 GPU run (one L40S). Runs simulate() to t = 1.2, converts the
  snapshots, and times t_f on the t~0.5 snapshot.
- `diagnostics.py` + `sedov_ref.py` + `P2_S_diag.slurm`: sec. 8 diagnostics (CPU, no jax), including the Sedov
  comparison of sec. 8.5.
- `deploy.sh` (the P1/E1 pattern; prints sha256 on both sides) and `PROVENANCE.txt` (source commit, L017).

## Knobs (recorded)
- Case: rho = 1.0, v = 0, p = 0.6*T with T = 1e-3 + 0.999*0.5*(1 - tanh((r - 0.08)*128)) (the sec. 3 lambda, byte-equal
  to the spec string). gamma 5/3, R 0.6, mu = 1.0e-6 (CUSTOM), bulk viscosity 0.0, and thermal_conductivity
  CUSTOM with value 0.0 (a float). Periodic box [0,1]^3, end_time 1.2, save_dt 0.05.
- Numerics: halo 5, RK3, CFL 0.5, GODUNOV HLLC / EINFELDT / WENO5-Z / CHAR-PRIMITIVE, CENTRAL4 dissipative
  stencils. Convective, viscous and heat flux on (heat flux carries exactly zero flux), volume force off, float64.
- **Positivity block** (`conservatives.positivity`). Keys and types come from
  `input/numerical_setup/read_positivity.py` at 819edcd:
  ```json
  "positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
                 "is_interpolation_limiter": true, "limit_velocity": false}
  ```
  Keys left at the reader default (False): `is_thinc_interpolation_limiter`, `is_volume_fraction_limiter`,
  `is_acdi_flux_limiter`. Allowed flux limiters are SIMPLE, NASA and HAS (`solvers/positivity/__init__.py`).
  HAS is not used: its branch in `limiter_flux.py` calls `compute_flux_xi` with a different argument list and
  carries a TODO. For SINGLE-PHASE, NASA blends in a first-order HLLC/WENO1 flux where a pseudo-update would give
  rho < 1e-12 or p < 1e-10. The interpolation limiter falls back to WENO1 face values under the same thresholds
  (`config/precision.py`, double precision). Limiters therefore fire only on near-zero or negative states.
- **Logging block** (`output.logging`): `{"is_positivity": true, "is_only_last_stage": false}`. With this,
  `step_information.positivity` holds all 3 RK stages. The run's `after_step_end` callback sums the
  interpolation and flux limiter counters over the stages and records min rho / min p.

## Expected numbers (spec sec. 3/6, recomputed on the cell-centre grid)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| first dt, acoustic (CFL incl.) | 5.2083e-3 | 2.6042e-3 (spec 2.60e-3) | 1.3021e-3 (spec 1.30e-3) |
| viscous dt (CFL incl.) | 104.6 | 26.2 | 6.54 |
| heat dt | inf (kappa = 0) | inf | inf |
| grid-sampled max T | 0.99999870 | 0.99999996 | 0.99999999 |
| min T | 1.0e-3 | 1.0e-3 | 1.0e-3 |
| blast energy E_total - 9.0e-4 | 1.9337e-3 | 1.9752e-3 | 1.9736e-3 |

- Blast energy. The spec's E0 = 1.928e-3 is the sharp-sphere value. The tanh profile integrates to
  1.9736e-3 in the continuum (+2.35%, the Sommerfeld correction pi^2 (delta/2)^2 / r0^2). The Sedov comparison is
  reported for both values. The radius difference is (1.0235)^(1/5) - 1 = 0.47%.
- Sedov (gamma 5/3): xi0 = 1.1517 (alpha = 0.4936), r_s = 0.330 t^0.4.
- Viscous binds acoustic only if min rho < ~1e-4 (dt_visc = 26.2 * min rho at 64^3).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/S/)
- `results_32_preflight/preflight.json`
- `results_64/point_explosion_S_64/domain/data_*.h5` and `output.log` (JAX-Fluids)
- `results_64/step_history.csv`, `progress_live.csv`, `run_meta.json`, `conversion.json`, `timing.json`
- `results_64/snapshots_npy/cons_t*.npy`: (5,N,N,N) float64, interior only, one sidecar json each
- `results_64/diagnostics/`: diagnostics.csv, summary.json, PNGs
- `logs/`: Slurm logs

## Jobs and results (2026-09-24)
- Pre-flight 23686409 (CPU, node3303, 32^3): all 19 checks pass.
  - First dt 5.208337e-3 = formula (rel 0), acoustic-bound.
  - Limiter counts 0 at step 1 and over 20 steps.
  - 20 steps: mass rel -2.2e-16, energy rel -7.7e-16 (incl. background), momentum 1e-19.
  - Blast energy at t=0: 1.9337e-3.
- 64^3 run 23686597 (L40S, node3203): 283 steps to t = 1.2031, simulate 65 s.
  - Wall 20.7 ms/step (steps >= 10). t_f (t = 0.5007) = 6.23 ± 0.27 ms.
  - First dt 2.604167e-3 (formula rel 1.7e-16).
  - dt min 2.446e-3, max 5.538e-3. Acoustic binds at every output.
  - The t = 0 conversion matches the manager buffer exactly (0.0).
- Diagnostics 23687578 (CPU): 25/25 outputs.
  - Interpolation limiter: 48 activations, 24 each in steps 82 and 83 (t = 0.254-0.262). Flux limiter: 0.
  - Conservation maxima: mass 3.6e-15, energy 1.2e-14, momentum 1.5e-19.
  - Sedov reference: `sedov_ref.py` own Kamm-Timmes-type closed form. It is validated at gamma 5/3 (alpha 0.49359,
    xi0 1.15167) and gamma 1.4, and checked against ExactPack@9bacc47 locally (p 8e-6, u 2.5e-4; rho agrees only for
    r >= 0.2 r_s, ExactPack's documented small-r density weakness). ExactPack is not installed on ORCD.
  - Shock-radius definition: the spec says max |d rho/dr|. `diagnostics.py` uses max(-d rho/dr) with parabolic
    refinement, because |d rho/dr| can lock onto the steep inner flank behind the shock. The |d rho/dr| value is
    also written (`shock_r_absgrad_*`).

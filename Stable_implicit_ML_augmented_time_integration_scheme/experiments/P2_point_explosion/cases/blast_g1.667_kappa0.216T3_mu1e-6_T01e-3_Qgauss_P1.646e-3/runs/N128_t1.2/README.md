<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3 / N128_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3` ([case README](../../README.md)) |
| run | `N128_t1.2`: N = 128^3, end_time 1.2, save_dt 0.05 |
| old lane id | `Q1_128` (old folder `experiments/P2_point_explosion/Q1_128/results_128/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | `lambda x, y, z, t: 0.836 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)` (steady total-energy source, discrete power P = 1.6458342e-3) |
| case JSON | `setup/case_Q1_128.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `c0991e96ccea8ce404c85e520ba58ace9379d3df` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Lane Q1 at 128^3: is the cavity-floor stiffness physical or resolution-set?

**Jobs.** production 23704703 (L40S, one job); diagnostics + compare_centre 23728969 (CPU); runplots 23729408, family 23729438.

**First dt.** 2.119276e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 61810 steps to t = 1.2000023; lambda_diff/lambda_ac (c_v) at t = 1.2: 209.2 (64^3) -> 418.6 (x2.001); max alpha_cv 0.5256 on both grids; the stiffness follows the physical grid law; wall 150.4 ms/step; t_f 44.23 +- 0.59 ms.

## Folder guide (layout v2)
- `code/` the lane's scripts for this run (`*.py`, `*.slurm`, `deploy.sh`, `PROVENANCE.txt`). Submit the Slurm files
  from `code/` (`cd code && sbatch <file>`); logs go to `../logs/`.
- `setup/` case JSONs (bytes unchanged, sha256 pinned in run_meta), `numerical_setup.json`, and the run's
  `run_meta.json` / `conversion.json`.
- `output/` the JAX-Fluids case folder(s) with `domain/data_*.h5` and `output.log` (ORCD only).
- `snapshots/` conservative `.npy` snapshots + sidecars (ORCD; a few runs also carry a local copy).
- `tables/` step logs, timing, run summary, diagnostics csv/json, compare_centre_64_128.*.
- `plots/` runplots layout v2 (`png/`, `pdf/`, `json/`, `animation/`) and `lane_diagnostics_png/` (the lane's own
  diagnostics PNGs, PNG only).
- `logs/` Slurm logs of this run (ORCD).

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P2 point explosion, lane Q1_128 (lane Q1 at 128^3)

Lane Q1 (`../Q1/`: baseline C3_mu1em6 + steady Gaussian energy source, Q0 = 0.836, s = 0.05,
P_discrete = 1.6458342e-3) rerun at 128^3. Approved by the user 2026-09-24.
Specs: [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md), [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md) (sec. 8, 10). 64^3 reference: `../Q1/README.md` (job 23693205).

## The one change: grid 64^3 -> 128^3
- Why: Q1 at 64^3 turns stiff. lambda_diff/lambda_ac rises to 209 at t = 1.2. The maximum alpha sits in the single
  centre cell and scales as 1/rho there. The question: is this physical, or set by how the cavity floor is resolved?
- Grid law if physical: the ratio roughly doubles (lambda_diff ~ dx^-2, lambda_ac ~ dx^-1). Centre-cell rho, T and alpha converge.
- If resolution-controlled: min rho and max alpha change strongly with the grid.
- Physics and numerics identical to Q1: the same `numerical_setup.json` (TGV + positivity + logging +
  `active_forcings = {"is_custom_forcing": true}`) and the same source lambda.

## Files (real copies of `../Q1/`)
- `build_case.py`, `diagnostics.py`, `preflight.py`, `numerical_setup.json`, `case_Q1_{32,64,128}.json`:
  byte-identical to Q1. The exception is the usage line in the `diagnostics.py` docstring (results_128).
  `LANE = "Q1"` is kept (as C3_128 kept its baseline label). So the case file is `case_Q1_128.json`
  (case name `point_explosion_Q1_128`, save path `./results_128`). The `lane` field in run_meta.json and the
  sidecars reads "Q1"; the folder identifies the lane.
- `case_Q1_128.json` vs `case_Q1_64.json`: differ ONLY in `domain/{x,y,z}/cells` (64 -> 128), `general/case_name`
  and `general/save_path` (./results_64 -> ./results_128). It byte-equals `../Q1/case_Q1_128.json`.
  The run job checks this on ORCD (`cmp`) and also runs `build_case.py --check` against the remote TGV file.
- `run_pilot.py`: Q1's, with the HARDENED L018 guard from lane K0. The run aborts on dt_next <= 0,
  on a non-finite dt/t, on any non-finite field reduction, or on a non-finite E_total.
- `P2_Q1_128_run128.slurm`: `--N 128`, `--mem=128G`, `-t 06:00:00`, `--wall-budget-s 19800` (5.5 h).
  Diagnostics run in a separate CPU job.
- `P2_Q1_128_diag.slurm`: sec.-8 diagnostics on CPU, default `results_128`, `-t 02:00:00`; then `compare_centre.py`.
- `compare_centre.py` (new, numpy only): per output, 64^3 (`../Q1/results_64`, read-only) vs 128^3 on stated populations.
  Populations: the 8 centre cells (mean/min rho, T, alpha_cv), global min rho / max alpha_cv (and radius), shell means over the SAME
  physical bins of width 1/64 on both grids, and the mass inside r < 0.05 and r < 0.10.
- `deploy.sh`: Q1's, with the target `.../P2_point_explosion/Q1_128`.
- No CPU pre-flight: Q1's 32^3 pre-flight (job 23693073) covers the physics.

## Expected numbers (128^3, dx = 7.8125e-3, CFL 0.5 incl.; computed locally with numpy on the case's own IC and source)
- P_discrete = 1.6458342393e-3. It is identical to 32^3/64^3 and the continuum value. Max Q on the grid is 0.8284.
- First dt 2.119276e-5, heat (c_p) limit (spec 2.12e-5). Acoustic 1.302083e-3.
- Energy budget: E_total(t) - E_total(0) = P_discrete t to round-off. After 20 steps the relative residual should be < 1e-10.
- Steps: about 4 x 15338 = 61000 if heat binds throughout and the ratio doubles. More if the cavity floor deepens with resolution.
  Wall about 150 ms/step, so about 2.5 h.

## Jobs
- Deploy: 11 files (12 with compare_centre.py on redeploy) match by sha256 on both sides.
- Run 23704703 (L40S, node3203; 2 h 40 min total; simulate 9579 s). Status ok, one job, no restart needed.
  - build_case --check IDENTICAL. The case byte-equals ../Q1/case_Q1_128.json (cmp on ORCD). JAX-Fluids 819edcd.
  - P_discrete: numpy 1.6458342393e-3 = JAX-Fluids' own forcing stack (max |dQ| 1.1e-16; non-energy slots 0).
  - First dt 2.119276e-5, heat (c_p) limit (formula 2.119276e-5, spec 2.12e-5). Acoustic 1.302083e-3.
  - Energy budget: first 20 steps max |E_gain - P t|/(P t) = 8.3e-12. All 61810 steps: <= 8.3e-12.
  - 61810 steps to t = 1.2000023 (64^3: 15338; ratio 4.03). Heat (c_p) binds at EVERY step. Limiter counts 0 throughout.
  - 25 outputs finite. t=0 conversion vs the manager buffer 0.0.
  - Wall 150.4 ms/step (steps >= 10). t_f (E1 wrapper, t = 0.5000, no source term) 44.23 +- 0.59 ms.
- Diagnostics + compare_centre 23728969 (CPU, node1608, 35 s): 25/25 outputs, 0 failed checks.
  Field dt vs dt_next <= 2.4e-15. The one null field is the t=0 budget residual (0/0).
- runplots: run.json written by make_runjson.py (Q_power 1.6458342e-3, E0 1.9736e-3); plots job 23729408 (check_plots PASS: 36 png/pdf, 25+25 frames, 2 mp4, ratio 122.9 -> 418.6);
  P2 family job 23729438 (previous 18 runs + Q1_128).
- Results copied locally to `results_128/` (without snapshots and h5; not committed).

## Result (64^3 -> 128^3, t = 1.2)
- lambda_diff/lambda_ac (c_v, 3|v|max+c): 209.2 -> 418.6 (x2.001). lambda_diff x4.00, lambda_ac x2.00.
  The 128/64 ratio of ratios is 1.72-2.36 up to t = 0.55, and 1.996-2.035 from t = 0.60 on.
- max alpha_cv 0.5256 -> 0.5256. It sits in the 8 centre cells on both grids (r = sqrt(3) dx/2).
- Centre-8-cell mean rho 0.03166 -> 0.03190, T 0.4108 -> 0.4119. min rho 0.03166 -> 0.03190.
- Shell [2/64, 3/64) rho 0.03287 -> 0.03310. Mass inside r < 0.05: 1.694e-5 -> 1.711e-5.
- The cavity floor is a flat, resolved plateau. The stiffness follows the physical grid law.
  It does not come from a single under-resolved cell.

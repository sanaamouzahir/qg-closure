# P2 point explosion, lane Q1_128 (lane Q1 at 128^3)

Lane Q1 (`../Q1/`: baseline C3_mu1em6 + steady Gaussian energy source, Q0 = 0.836, s = 0.05,
P_discrete = 1.6458342e-3) rerun at 128^3. Approved by the user 2026-09-24.
Specs: `../P2_VARIANTS_SPEC.md`, `../P2_SPEC.md` (sec. 8, 10). 64^3 reference: `../Q1/README.md` (job 23693205).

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
(filled in as they run)

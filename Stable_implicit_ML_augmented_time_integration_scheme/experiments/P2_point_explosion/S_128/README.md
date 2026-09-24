# P2 point explosion, lane S at 128^3 (lane S_128: kappa0 = 0, mu = 1e-6, the pure Sedov blast)

Spec: `../P2_SPEC.md` (sec. 7.3: 128^3 on coordinator instruction; approved 2026-09-24).
Physics, numerics and code are lane S (`../S/`, read-only) at grid 128. Only the target folder, the grid and
the Slurm resources differ.

## Files (real copies of `../S/`, unchanged unless stated)
- `build_case.py`, `preflight.py`, `run_pilot.py`, `diagnostics.py`, `sedov_ref.py`: byte-identical to `../S/`.
  `LANE = "S"` is kept, so the case is `case_S_128.json` (case name `point_explosion_S_128`, save path
  `./results_128`, relative to this folder).
- `case_S_{32,64,128}.json`: regenerated here with `build_case.case_dict` (the same code path as
  `build_case.py`). All three are byte-identical to `../S/` (sha256 of case_S_128.json 60dd993a...).
  `numerical_setup.json` is copied from `../S/`. Every job runs `build_case.py --check` against the remote
  JAX-Fluids clone (819edcd) before starting.
- `P2_S128_run128.slurm`: the lane-S run script with `--N 128`, `--mem=128G`, `-t 06:00:00`
  (-p mit_normal_gpu, --gres=gpu:l40s:1, -c 8).
- `P2_S128_diag.slurm`: the lane-S diagnostics script, default run dir `results_128`, `-t 02:00:00`.
- `deploy.sh`: lane-S deploy with the target path `.../P2_point_explosion/S_128`.
- No pre-flight job: the 32^3 pre-flight of lane S (job 23686409) covers the IC.

## Knobs
As `../S/README.md`, including the positivity block
`{"flux_limiter": "NASA", "flux_partition": "UNIFORM", "is_interpolation_limiter": true, "limit_velocity": false}`
and the logging block `{"is_positivity": true, "is_only_last_stage": false}`.

## Expected numbers (128^3)
- First dt 1.3021e-3 = 0.5 dx / (3 c_max), dx = 1/128, c_max from the grid-sampled peak T 0.99999999. Acoustic.
  Viscous dt 6.54 (x min rho). Heat dt inf.
- About 570 steps if the acoustic limit holds (64^3: 283 steps). Wall about 83 ms/step (E1, 128^3).
- Blast energy at t = 0 (E_total - 9.0e-4): 1.9736e-3.
- Risk (spec sec. 6): the 64^3 run showed a central re-compression at t = 0.25-0.28 (min rho 0.015,
  48 interpolation-limiter activations). Watched here.

## Outputs (remote, ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/S_128/)
- `results_128/`: JAX-Fluids h5 (`point_explosion_S_128/domain/`), step_history.csv, progress_live.csv,
  run_meta.json, conversion.json, timing.json, snapshots_npy/, diagnostics/.
- `logs/`: Slurm logs.

## Jobs and results (2026-09-24)
- Run 23688775 (L40S, node3102): build_case --check IDENTICAL, JAX-Fluids 819edcd. 634 steps to t = 1.2008,
  simulate 148 s.
  - First dt 1.302083e-3 = formula (rel 0), acoustic-bound. dt min 1.039e-3 (t = 0.272), max 2.396e-3.
    Acoustic binds at every output.
  - Wall 140.0 ms/step (steps >= 10), not the expected 83 ms. t_f (t = 0.5012) = 43.63 +- 0.37 ms.
    Wall/t_f = 3.2 (64^3: 3.3).
  - The t = 0 conversion matches the manager buffer exactly (0.0). 25 snapshots (2.0 GB).
- Diagnostics 23688988 (CPU): 25/25 outputs.
  - Re-compression: step min rho 0.0135 at t = 0.258. Interpolation limiter: 144 activations in steps
    171-173 (t = 0.261-0.264). Flux limiter: 0. After it: T_max 0.83 and c_max 0.91 at t = 0.30.
    A second, milder dt dip at t = 0.95-1.0 (T_max 0.30 -> 0.39).
  - Conservation maxima: mass 5.3e-15, energy 2.7e-14, momentum 1.6e-20.
  - Sedov, t = 0.5 / 1.0, shock-radius error (axes mean, E0_spec): 2.68% / 3.31% (64^3: 4.79% / 4.31%).
  - Rel-l2 in population A at 128^3 is larger than at 64^3 (rho 0.233 vs 0.179 at t = 0.5).
    86-97% of the rho error^2 in A lies within +-1/32 of r_s. Population B's bands are 2 dx wide, so B is a
    different physical population on each grid. Supervisor cross-check with a fixed band (1/32) is in the
    lane report.

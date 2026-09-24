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

## Jobs and results
(filled in after the run)

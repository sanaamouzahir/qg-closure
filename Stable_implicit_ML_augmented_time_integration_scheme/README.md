# Stable implicit ML-augmented time integration — project root

Environment built on ORCD 2026-09-23; tree restructured 2026-09-25 (was README_SETUP.md).
Every old path -> new path: `PATH_MAP.md`. The order and target layout: `RESTRUCTURE_SPEC.md`.
docs/INCIDENT_LOG.md entries, lane READMEs, commit messages and memory notes from before 2026-09-25 use the old paths.

## Environment (ORCD, `~/Stable_implicit_ML_augmented_time_integration_scheme/`)

    env/         python 3.12.12 venv (miniforge 25.11.0-0), jax 0.11.2 + cuda13 plugin,
                 flax 0.12.9, optax 0.2.8, meshpy 2026.1.1, meshio 5.3.5, numpy 2.5.3
    env_plots/   plot venv of runplots (tools/runplots/tools/plotenv.sh puts env_plots/bin, incl. its ffmpeg link, on PATH)
    JAXFLUIDS/   github.com/tumaer/JAXFLUIDS @ 819edcd, installed editable (jaxfluids 0.2.1)
    jax_fvm/     github.com/guigzair/jax_fvm @ 3d4d3e6 (not a pip package; importable as
                 `jax_fvm.src...` via env/lib/python3.12/site-packages/jax_fvm_parent.pth)

env/, env_plots/, JAXFLUIDS/ and jax_fvm/ are NOT to be moved: their install paths are baked in (editable install,
the .pth file points at this root).

Activate:   source ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/activate
GPU test:   cd ~/Stable_implicit_ML_augmented_time_integration_scheme; mkdir -p logs/smoke
            sbatch tools/smoke/smoke_gpu.sbatch        (mit_normal_gpu, --gres=gpu:1, ~30 s; both tests PASS on L40S)
Plots:      export PYTHONPATH=$PWD/tools; python -m runplots.make_plots <run_dir>   (see tools/runplots/README.md)

Notes
- Do NOT run JAX on the login node: XLA backend init dies with pthread_create EAGAIN
  (ulimit -u 768). Pure-python imports are fine there; anything that touches a device
  goes through Slurm (mit_normal_gpu for GPU, mit_normal for CPU).
- jax_fvm's examples/Euler_example.ipynb is stale: the stepper is
  Time_Integration.time_step_RK2(W, dt, mesh, Euler.residual, **kwargs), not Euler.time_step_RK2.
- jax_fvm plotting sets text.usetex=True at import; there is no LaTeX on ORCD, so
  mesh.plot_* will fail unless rcParams['text.usetex'] is reset to False first.
- Slurm opens a job's `-o` log before the script runs and does not create its directory: every job script names
  its log directory in a comment; `mkdir -p` it before `sbatch`.

## Tree (depth ~4)

The laptop repo copy holds code, setups and docs only; ORCD holds everything (outputs, snapshots, tables, logs, plots).

```
README.md  PATH_MAP.md  RESTRUCTURE_SPEC.md
env/  env_plots/  JAXFLUIDS/  jax_fvm/        unchanged (see above)
tools/
  runplots/                  plotting package (python -m runplots.make_plots with PYTHONPATH=<root>/tools)
    *.py                     make_plots, loaders, paths (the one layout definition), figures, frames, conventions
    README.md  tests/make_toy_run.py
    tools/                   check_plots.py, make_runjson.py, move_to_layout_v2.py, check_palette.py,
                             plot_run.slurm, vtk_test.slurm, plotenv.sh, vtk_offscreen_test.py
  smoke/                     smoke_gpu.sbatch, smoke_jaxfluids.py, smoke_jax_fvm.py (was smoke/)
logs/
  install/                   environment install logs
  smoke/                     smoke job logs, pip_freeze.<jobid>.txt
  runplots/
    slurm/                   plot_run / vtk_test job logs (runs' own plot logs live in <run>/logs/)
    layout_v2/               logs of the layout-v2 plot move and its smoke jobs
    vtk_test_png/            VTK offscreen test images (PNG only)
experiments/
  E1_ad_rung_cost/           cost of exact time-derivative rungs of the JAX-Fluids residual by AD
    README.md  spec/E1_SPEC.md
    code/                    e1_*.py, run_E1.py, merge_E1.py, audit_jet.py, deploy.sh, E1*.slurm, configs*.txt, PROVENANCE.txt
    setup/                   case_hit.json, num_weno.json, num_aldm.json
    debug/jet_min_rule/      jet min/max rule debug (was debug_jet/)
    results/<run>/           rehearsal, production_23614136, rerun_l40s, h200_preempt, audit (h200: future)
      tables/  configs/<cfg>/  logs/
  P1_hotspots_thermal_wave/  (was P1_thermal_wave_pilot) three Gaussian hot spots, thermal wave
    README.md  spec/  family_plots/{png,pdf,json}/
    cases/<case>/            README.md, runs/<run>/
      runs/<run>/            code/ setup/ output/ snapshots/ tables/ logs/ plots/ README.md
  P2_point_explosion/        blast with heat conduction (and variants)
    README.md  spec/  family_plots/{png,pdf,json,superseded_pre_v2}/
    cases/<case>/            README.md, runs/<run>/
      runs/<run>/            code/ setup/ output/ snapshots/ tables/ logs/ plots/ [preflight/ triage/] README.md
```
Case names carry their parameters (e.g. `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3`); runs are named
`N<grid>_t<t_end>` (e.g. `N64_t1.2`). The old lane ids (C3_mu1em6, k0, ...) are listed in each family README, in
PATH_MAP.md, and in every run's `setup/run.json` under `"lane"`.

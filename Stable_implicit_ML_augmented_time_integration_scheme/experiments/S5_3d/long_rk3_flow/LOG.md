# long_rk3_flow — decision log

## D1 (4 Nov): the task and the scope
Sanaa asked for one very long fine-Δt RK3 run of the Kelvin–Helmholtz case and one of the Taylor–Green case at 64³, with the full fields saved and plots. The cases are KHr_64 and TGVL_64, the same ones as jobs 27818706 and 27911326. The branch is long-rk3-flow-20261104, off g10-fullrun-20261104 (a6355ac9). PLAN.md has the numbers.

## D2: the number path is reused
- The case comes from `s5_run.Case(name, refs=False)`, the E31 context. refs=False means no reference is needed to build the case.
- The step is `rk3.make_rk3(case.prob._f, jit=jax.jit)`, called as `step(u, case.h / 4)` once per Python-loop step, as in hfa.py's ref stage.
- No `lax.fori_loop` fusion, so the arithmetic stays bit-identical to the stored references.
- The identity check is a record, not a gate on bit-equality. The stored E31 base references came from an earlier lane, and hfa only proved its last four steps bit-exact. So a roundoff-level difference is recorded, not fatal. Above a relative l2 of 1e-9, the case STOPs.

## D3: T
- KH: window 40,000 h_RK3 (t 1.600 → 16.94, ≈ 31 turnovers λ/ΔU).
- TGV: window 25,000 h_RK3 (t* 2.64 → 25.1).
- The physics estimates are in PLAN.md. The run is cheap (18.8 ms per step), so we err long.
- The start is the case t0, not t = 0. The E31 context starts from the P3 state at t0, and t = 0 would need a different case setup, which the task excludes.

## D4: cadence and sizes
- Frames every 200 steps = 50 h_RK3: 801 KH and 501 TGV frames, 13.65 GB in the pool. That is under the 50 GB budget.
- Every 5000 steps would give only 32 KH frames, too few for a smooth view.
- Scalars every 10 steps, so the guard fires within 10 steps (the request was ≤ 100).
- The frames double as resume checkpoints, so no separate checkpoint files are written.

## D5: partition
mit_preemptable, `--time=06:00:00`. The estimate is about 2 GPU-h, far below 12 h, so mit_normal_gpu is not needed. Requeue resumes from the last frame. A restart cap of 8 is written to STOPPED_RESTART_CAP.txt.

## D6: plots
- Made in the same job, as their own interpreter with no jax, after both cases.
- Colour map: 'seismic', per the project plot rule. ω_z uses a scale symmetric about 0; |ω| runs from 0 to its max.
- There is no mp4: ORCD has no ffmpeg and no imageio-ffmpeg. A PNG frame sequence is made instead.
- Each figure has a caption .txt.
- checks.json holds Parseval (Σ E(k) vs the kinetic-energy scalar) and the mass and total-energy drift. These are the independent consistency checks.

## D7: tests
Static checks only: py_compile, `bash -n`, the CR-byte check, `lrf_stamp.py --check`, and a matplotlib mathtext parse of every title formula (parser only, no data). No laptop simulation. The 13 sha gates match g10.slurm's for the shared files (s5_run, rk3, jaxfluids_heat, rhem2, fields3d, hfa_mainchain).

## D8: fresh review (one reviewer, static reading)
- The reviewer found no number-path or physics defects: the step, dt, case path, vorticity, KE, spectrum normalisation, guard and resume all read correctly.
- One BLOCKER: a stale lrf.py sha pin. It was fixed by restamping after the last edit.
- SHOULD-FIX items, all fixed:
  - Identity record lost when a kill fell between a frame save and the meta write. The check now re-runs on resume if the record is missing, including at the k0 = 4c frame.
  - The frame_extras entry for k0 and the restart entry could be lost the same way. Both are now written at resume.
  - The plot folders mixed PNG with txt/json. Captions and checks.json now go to `<case>_captions/`, so the figure folders are PNG-only.
- NITs fixed:
  - assert N³·dV = 1 (the unit box), on which Parseval and the integrals depend;
  - `meta.get("h_rk3", -1)`;
  - the plots drop non-finite rows, such as the guard's row, before taking the drift maxima.

## D9: deploy and submit (4 Nov evening)
- Deployed commit 07f3aec7 to `~/s5_trees/07f3aec7` with `deploy.sh --dest`: DEPLOY OK, 364 files.
- Login-node dry run passed. All 13 sha gates and the 21 main-chain modules matched. The identity references are present: KH base 401 files plus 16 extension files; TGV base 601 plus 14.
- Submitted job **27934483** (lrf_3d, mit_preemptable, 1 L40S). At that point the queue held only g10 job 27911326.

## D10: flow videos for all 5 cases (5 Nov; FLOW_PLOTS_VIDEOS spec v3, stage 2 approved by Sanaa)
- `code/lrf_plots2.py` (spec v3 layout): case name; gap; equations; gap; initial conditions u(0,x) = ...; panels; under
  the panels the numerics in symbols (periodic cube, N = 64^3, upwind-5, SSP-RK3, dt as the heat number
  r = dt kappa_max sum 1/dx_i^2).  Full mode renders every saved state in parallel (fixed colour scale per sequence from
  every 20th state, stored once in figures/scales.json; existing PNG never redrawn = resume).
  Sequences: omega_z on the z / x / y mid-planes, + T on the three mid-planes for the heat cases, + the combined frame
  (3-D isosurface, translucent, level 0.65 x the state's own max |omega| (flow cases) or the mid-range of T (heat cases),
  + the three mid-planes).
- `code/lrf.py`: three heat cases added (window = the last stored E31 h/4 reference: strong heater 3393, weak heater
  1010, hot bump 93000 h_RK3; 1132 / 1011 / 1241 saved states).  Their identity vs the E31 references is RECORDED, not
  a stop (other runner).  `--frame-every / --scalar-every` default to the case's own values.
- `lrf_videos.slurm`: one job: the three heat runs on the GPU, the renderer in parallel on the CPUs (waits for each heat
  case's DONE.json).  Gates restamped (both .slurm: 14 files, incl. lrf_plots2.py).
- Laptop check renders (KH, TGV; one of each type): Downloads/flow_plot_samples_20261105/v3/.

## D11: deploy and submit (5 Nov)
- Deployed commit 253ef64b to `~/s5_trees/253ef64b` (deploy via the safe wrapper): DEPLOY OK, 366 files.
- Login-node dry run of `lrf_videos.slurm` passed: 14 sha gates, main chain ok, KH / TGV DONE (801 / 501 states),
  E31 heat references present (47 / 51 / 134 h4 files), plot env numpy 2.5.3 / matplotlib 3.11.2 / skimage 0.26.0.
- Submitted job **27994778** (lrf_videos, mit_preemptable, 1 L40S, 16 CPUs, 12 h). Queue then: lowq_g10 27993364 pending.

## D12: the video job split (5 Nov, Sanaa): job A (CPU render KH + TGV), job B (GPU heat runs), job C later
- Job 27994778 (lrf_videos) never started; Sanaa cancelled it.  Split into `lrf_render.slurm` (mit_normal, 32 CPUs,
  96 GB, 12 h, requeue; plotting venv env_plots, no jax: checked at start) and `lrf_heat.slurm` (mit_preemptable L40S,
  --exclude=node3006, requeue + resume, 12 h; the three heat RK3 runs only, no rendering).
- Commit 25f470da deployed to `~/s5_trees/25f470da` (DEPLOY OK, 368 files); both dry runs passed on the login node.
- Sanaa allowed 3 of our jobs this once.  Submitted together once 27994778 was gone (queue: lowq_g10 27993364):
  job A **28003880** (lrf_render, KH + TGV), job B **28003881** (lrf_heat).
- Job C (after job B has DONE.json for its cases), the heat renders:
    T=$HOME/s5_trees/25f470da/Stable_implicit_ML_augmented_time_integration_scheme
    cd $T/experiments/S5_3d/long_rk3_flow && sbatch --export=ALL,S5_CODE_ROOT=$T,LRF_CASES="Q1a_64 H1_64 HOT_64" lrf_render.slurm
- Expected: A ~0.5-1 h (1302 states x 4 PNG, 31 workers); B ~2.5 h (hot bump 372000 steps at ~20 ms; heaters minutes);
  C ~1 h (3384 states x 7 PNG).

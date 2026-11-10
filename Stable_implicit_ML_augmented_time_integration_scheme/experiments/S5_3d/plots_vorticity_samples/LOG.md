# plots_vorticity_samples — decision log

## D1 (9 Nov): vorticity movies from t = 0 (Kelvin–Helmholtz, Taylor–Green, weak heater)
The movies of job 28509811 (code 21f7537c) start at the long runs' window start t0 (KH 1.6004, TGV 1.2000, weak
heater 0.6000), because each long SSP-RK3 run (long_rk3_flow, lrf.py) restarts from a stored state. This job adds the
missing start. Branch vort-movies-t0-20261109, off long-rk3-flow-20261104 (so lrf.py and the number path are the
bytes that made the long runs); the two movie files are copied byte-identical from 21f7537c (sha 1465145… / eed418…,
as job 28509811 ran them).

**Run t = 0 → t0** (`code/vortpre.py`): the long run's solver unchanged — `s5_run.Case(name, refs=False)` (E31
context: UPWIND5 linear weights in JAX-Fluids' HLLC lane f, positivity limiters, gas, λ(T), μ, heater source),
`rk3.make_rk3(case.prob._f, jit=jax.jit)`, dt = h_RK3/4 (asserted equal to run_lrf meta dt), float64, XLA
deterministic. Only differences: the start state, and ONE shortened last step so the run ends exactly at t0
(KH 16693 steps + 0.881 dt; TGV 11764 + 0.297 dt; heater 25897 + 0.327 dt). Guard (non-finite, ρ ≤ 0, p ≤ 0) as lrf.
Acoustic CFL (canonical `acoustic_cfl` and max(|u|+c) dt/dx) and the diffusion number printed and stored at every frame.

**Initial conditions** (`code/ic_t0.py`): rebuilt from each case's own JAX-Fluids setup JSON (the "initial_condition"
lambdas at the cell centres, E = p/(γ−1) + ρ|u|²/2): KH `P3…/KH_…/N64_t2.0/setup/case_KH_k2_64.json`, TGV
`P3…/TGV_…/N64_t4.5/setup/case_TGV_k2_64.json`, weak heater `P2…/blast_…_Qgauss_P1.646e-3/runs/N64_t1.2/setup/case_Q1_64.json`
(the run folder is gone on ORCD; the JSON is in git, now shipped via deploy_extra.txt; the job records whether it is
byte-equal to the E31 state's `orig_case_Q1_64.json`). Laptop test against the archived t = 0 snapshots
(cons_t0.000000.npy, JAX-Fluids' own conversion): KH rel l2 1.1e-16 (worst field 1.3e-16, max abs 4.4e-16), TGV
7.6e-17 (worst 1.0e-16) — equal to roundoff, not bit-equal. The rebuilt state is used; the job records the same
comparison on ORCD.

**Frames**: KH / TGV every 200 steps (= the existing movie's frame_dt 0.0192 / 0.0204): 85 / 60 saved states. Weak
heater: the existing cadence (4 steps, 9.3e-5) would give 6475 states > 3000, so coarsened to every 12 steps
(frame_dt 2.78e-4 = 3× the window's): 2160 states (22.7 GB in the pool). In the movie the heater's pre-window part
therefore plays 3× faster in physical time per frame than the window part.

**Continuity** (record, never a stop): at t0, the new state vs the long run's stored window-start state
(run_lrf/<case>/frames/u_0000000.npy, = the E31 state cut from the archived JAX-Fluids run): relative l2 and max abs
per field (ρ, ρu, ρv, ρw, E) → pre_runs/<case>/continuity.json, printed in the log. For scale, the same norm of the
long run's own change over its first frame interval. A difference is expected: the archived runs used WENO5-Z with
their own CFL steps, the long runs' solver is UPWIND5 at h/4; it is reported as measured.

**Movies** (`code/vortfull_movies.py`): the existing layout, colour rule (fixed, symmetric, vmax = max |ω_z| over the
three mid-planes of ALL frames of the combined movie), ffmpeg command and fps (21; 31.5 heater); no subsampling.
Frames: the pre-run states before t0 (its state AT t0 only feeds the continuity record), then every long-run frame.
Canvas numbers per segment (two runs): pre-run frames show "run from t0 = 0", N from t = 0 and the pre-run's max
acoustic CFL; long-run frames exactly as the existing movie. Frame counts: KH 84 + 801 = 885, TGV 59 + 501 = 560,
heater 2159 + 1011 = 3170. Stills: t = 0, window start, nearest the time mid-point, end. New output folder
/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/ (final/<Name>/…_movie_from_t0_RK3.mp4 + stills/);
the existing movies are not touched.

**Job**: `vmt0.slurm` → `vmt0_body.sh`: mit_preemptable, 1 L40S, --exclude=node3006,node4207, 16 CPUs, 96 GB, 3 h,
requeue + USR1 self-requeue, restart cap 8; per case DONE.json (run) and markers/<case>.done (render); exit = worst
task rc. 21 sha gates (`code/vmt0_stamp.py`), main-tree chain manifest. Estimate: GPU runs KH ~6 min, TGV ~6 min,
heater ~12–16 min (+ ~1 min context / compile each), render ~4615 frames ≈ 10–12 min on 15 workers → ~40 min wall.
`vmt0_dry.slurm`: CPU dry run (mit_normal, 4 CPUs): gates, inputs, plan, the tests on the real inputs (IC vs stored
t = 0, synthetic end-to-end render with a stub ffmpeg), plot venv + ffmpeg; stops before the GPU check.

**Tests** (`code/test_vortfull.py`, laptop): IC builders (shapes, heater values, KH / TGV vs stored t = 0), the step
schedule (n dt + dt_last = t0), end-to-end render on synthetic states (frame order, per-segment canvas numbers, vmax
over all frames, 4 stills, PNG-only stills folder, resume skip): ALL OK.

## D2 (9 Nov): deploy attempt, status, submit line (NOT submitted; Sanaa decides)
- Commit b053e518 pushed (branch vort-movies-t0-20261109). Deploy to `~/s5_trees/b053e518` via the safe wrapper: the
  transfer hit the wrapper's 90 s default timeout (rc 124), and right after the ORCD control socket was down (rc 99).
  STOP per the ORCD rule: no DEPLOY OK, CPU dry run NOT submitted. To finish once the socket is back
  (`wsl -e ssh -fN orcdw`): redeploy the same commit with the transfer timeout passed into WSL
  (`deploy_safe.sh --wt <worktree> --ref b053e518 --dest s5_trees/b053e518`, wrapper call
  `wsl.exe -e env ORCD_TIMEOUT=1800 bash orcd_safe.sh`), check `DEPLOY OK 390 files`, then the CPU dry run:

      T=$HOME/s5_trees/b053e518/Stable_implicit_ML_augmented_time_integration_scheme
      mkdir -p /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/logs
      cd $T/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=$T vmt0_dry.slurm

- The GPU job (exact submit line, after a passing dry run):

      T=$HOME/s5_trees/b053e518/Stable_implicit_ML_augmented_time_integration_scheme; mkdir -p /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/logs && cd $T/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=$T vmt0.slurm

- Submissions: dry run = 3rd of 5, GPU job = 4th of 5 (2 used: 28521298, 28534605).

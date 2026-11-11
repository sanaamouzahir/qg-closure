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

## D2 (10 Nov): job 28546431 — Kelvin–Helmholtz NaN at step 20; fix = stability-limited sub-steps
**Symptom.** Job 28546431 (tree s5_trees/b053e518): Taylor–Green and the weak heater rendered; the KH pre-window run
tripped the guard at step 20 (t = 0.0019, all scalars NaN), so KH was not rendered (worst rc 3).
**Cause.** The pre-run took dt = h_RK3/4 = 9.586e-5 from the long run. h_RK3 is JAX-Fluids' CFL-0.5 step of the WINDOW
state (t0 = 1.6), not of the t = 0 state. At t = 0 the hot layer has T = 4, ρ = 0.25, so λ(T)/(ρ c_v) = 3e-3·4³/(0.25·0.9)
= 0.853 and the diffusion number dt·κ/(ρc_v)·Σ4/dx² = 4.02 (log: 4.021). That is above the explicit RK3 limit for the
CENTRAL4 heat stencil (≈ 2.5/(4/3) ≈ 1.9). No dt limit was applied: the step was never checked against the diffusion number.
**Fix** (`code/vortpre.py`): the outer grid is unchanged (dt = h_RK3/4, n_full steps + one dt_last landing exactly on t0;
frames every K outer steps). The renderer's contract is therefore unchanged: meta dt, frame times t = k·dt, layout, colour rule
and fps. Each outer step H is split into m = ceil(H/dt_stab(u)) equal RK3 sub-steps. dt_stab is computed from the state at the
start of that outer step: dt_stab = min(JAX-Fluids' own rule at CFL 0.5, DN_CAP = 1.0 / (max κ/(ρc_v)·Σ4/dx²)). The JAX-Fluids
rule (time_step_size.py, 0.2.1) is CFL·min(dx/max Σ_i(|u_i|+c), 3/14·dx²/max ν, 0.1·dx²/max λ/(ρc_p)). For γ = 5/3 on a cubic
grid its heat limit is exactly DN = 1.0, so the cap is an explicit guard on the same number. m = 1 wherever h_RK3/4 is
already stable. Recorded per frame: m, dt_stab, the sub-step's CFL and diffusion number; DONE.json: rk3_steps, max_sub_steps.
Canvas "N" stays the outer-step count (renderer untouched). KH t = 0: 5 sub-steps of 1.92e-5 (DN 0.80). Last step:
4 sub-steps (DN 0.89). Upper bound ≈ 16694 × 5 ≈ 83k RK3 steps, ≈ 31 min at the measured ≈ 22 ms/step on an L40S.
`vmt0_body.sh`: VMT0_CASES selects a subset of cases (default: all three, unchanged).
**Test** (`test_vortfull.py` 2b, numpy only): on each case's t = 0 state, h_RK3/4 reproduces the logged diffusion number
(KH 4.0209, heater 0.2733). For every sub-step: DN ≤ 1.0, sub-step ≤ the JAX-Fluids CFL-0.5 dt, m·sub = H, and m is minimal.
max κ/(ρc_v) equals ml3d Fields.kappa. ALL OK.
**Weak-heater continuity (record, not fixed).** At t0 = 0.6, new vs stored window start: rel ℓ2 0.054 overall; ρ 0.053,
ρu/ρv/ρw 0.221, E 0.198. For scale, one long-run frame changes these by 3e-4 to 1e-3. Cause: the stored window start is a
different run with a different flux. It is the archived P2 JAX-Fluids run's own t = 0.6 snapshot (E4 state Q1a_64,
source_kind archive, snapshot_diff bitwise). That run used reconstruction WENO5-Z on characteristic-primitive variables,
HLLC/Einfeldt, NASA positivity flux limiter + interpolation limiter, CENTRAL4 dissipative fluxes, and adaptive CFL-0.5 steps
(binding: heat). The pre-run uses the long run's production flux: UPWIND5 linear weights (e31ctx forces
RUN["recon"] = "UPWIND5") in the same HLLC/positivity lane, at fixed h_RK3/4. The setup is the same (case JSON byte-equal,
heater checked). For the heater's expanding blast front, nonlinear WENO5-Z weights and linear UPWIND5 weights give
different front profiles and positions, so the momentum, which sits at the front, differs by 22%. Taylor–Green is smooth,
and there the same two schemes agree to 1.6e-4 overall. The data are kept. The weak-heater movie caption states the
jump at the window start.

## D3 (10 Nov): canvas numbers — one formatter, every number with its significant digits
**Report.** "max CFL < 0.0000" on the Taylor–Green movie from t = 0. **Not reproduced:** every 40th frame of that MP4 and
every 60th frame of the weak-heater one, plus all their stills, read 0.00943 / 0.00934 / 0.00148 (< 1); the strong-heater
movie (8 Nov) reads 1.55×10⁻⁴. The 6c74a34f rule (CFL < 1e-3 → a×10^e) was already in this tree.
**Real defect found while checking.** The hot-conduction-bump movie (8 Nov) printed python's raw e-notation on its first
~41 frames: t = 2.423e−06 (top label and the bottom line), and its colorbar offset read "1e−5".
**Fix** (`code/vorticity_samples.py`): `num(x, nd)` = "0" for 0; plain %.<nd>g when |x| ≥ 1e-3 and %g stays fixed-point
after rounding (999.96 → '1e+03' is caught); otherwise m×10^e with nd significant digits. Used for t (both labels), t0,
Δt/h_RK3 and the CFL (nd 3). Δt and h_RK3 keep sci(). The colorbar uses ScalarFormatter(useMathText=True) (offset ×10^e).
A shadowing bug (a local `num` in render_slices) was renamed `line`. Unchanged on canvas: every existing CFL, Δt/h_RK3,
t ≥ 1e-3. Changed: t < 1e-3 (hot bump; weak-heater pre-run t = 2.780×10⁻⁴ instead of 0.000278).
**Test** `code/test_canvas_numbers.py`: num() over 1e-12..1e6 (both signs, nd 3/4) parses back within half a unit of the
last digit, no raw e-notation, no all-zero decimals; render_slices end to end on every RUNS_LATE run + the hot-bump
N = 300 / t = 0 frames + a weak-heater pre-run frame: no raw e-notation in any fig.text or axis offset, t / t0 / Δt/h /
CFL parse back, colorbar offset in ×10^e form. ALL OK. test_vortfull --render: ALL OK. vmt0 gates restamped.
**Re-render** `vmrl.slurm` (CPU, mit_normal, 16 CPUs, 1 h): Taylor–Green + weak heater from t = 0, hot bump long window,
from the existing saved states only, into /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_relabel_20261110.
KH job 28621958 (tree ca05a04e) is unaffected: KH pre-run frames are every 200 steps (t ≥ 0.019), CFL 0.0138.

## D4 (10 Nov): renderer spec (Sanaa) — per-frame CFL, plain box, temperature; SAMPLES before any run
- `vorticity_samples.py`: wave_speed_max / acoustic_cfl (max(|u|+c) dt/dx = nnj.py acfl), temperature, views (mid-planes +
  the three visible cube faces x = 1, y = 0, z = 1), scale_of (vorticity symmetric max|wz|; T [min, max]; over mid-planes AND
  faces); render_slices(field = 'wz' | 'T', lim, faces): the box panel is the plain 3-D box (its three visible faces coloured
  by the boundary cells; the cut-away planes and their title removed); the CFL label comes from the run ("acoustic CFL" for
  per-frame values; HERMES sample stills keep "max acoustic CFL", whose number is the max over the run).
- `vortsamples.py`: stills (t = 0, window start, middle, end) + 10 s clips from existing states; per frame the CFL from ITS
  state and ITS dt, cross-checked against the stored scalars' acfl_wave of the same step; colour range = the all-frames rule.
- `test_renderer_spec.py` ALL OK: gaussian interpolation, box = three faces only with the right colours, per-frame CFL from
  the state (= stored acfl_wave, varies over frames), heater stills in both fields, all-frames colour rule.
- `vmsamp.slurm` (CPU, mit_normal, 16 CPUs, 64G, 1 h): the samples. No GPU job is submitted until Sanaa approves them.
- Arithmetic note: high-q Taylor-Green at the run's dt = h_RK3/4 = 1.02e-4: max(|u|+c) ~ 1.45 -> CFL ~ 1.45 x 1.02e-4 x 64 =
  0.0095 (pre-run frame record 0.00927 at t = 0). An O(0.1-1) CFL is not possible at this dt.
- Samples job 28625529 (tree s5_trees/b39a6185; moved from mit_normal, 1020 jobs ahead, to mit_preemptable): COMPLETED in
  4 min, tests ALL OK on ORCD. Per-frame CFL from each state = the stored acfl_wave to <= 4.4e-16 on every frame of all 5
  cases (TGV 560, weak heater 3170, strong heater 1132, hot bump 1241, KH 801). Copied (40 files, sha256 all match) to
  C:\Users\mouza\Downloads\vorticity_movies_from_t0_20261109\SAMPLES_new_renderer\.
- CFL mode option (supervisor, 10 Nov; Sanaa to choose): render_slices reads run["cfl_mode"] in run / ref / both:
  run = smax dt_run / dx; ref = smax dt_ref / dx at a named reference step (e.g. a scheme rung); both = the two numbers.
  Without cfl_mode: unchanged. test_renderer_spec t_cfl_modes ALL OK. Values from the stored max(|u|+c) (W = 2000 h):
  TGV  t=0 / 1.2 / 11.4: run 0.00927 / 0.00882 / 0.00773; N=50 (dt 1.632e-2) 1.48 / 1.41 / 1.24; N=100 (8.160e-3) 0.742 / 0.706 / 0.618.
  KH   t=0 / 1.6 / 16.94: run 0.0153 / 0.0122 / 0.0113; N=50 (dt 1.534e-2) 2.45 / 1.96 / 1.80; N=100 (7.669e-3) 1.23 / 0.978 / 0.902.

## D5 (10 Nov): final movies (Sanaa's final spec) — ARK3 GPU job + one CPU render job
- `code/vmark3.py` + `vmark3.slurm` (GPU, mit_preemptable, 1 L40S, -c 8, 64G, 3 h / time-min 1.5 h, requeue + USR1@300
  requeue, --exclude=node3006,node4207, two parallel processes, XLA_PYTHON_CLIENT_PREALLOCATE=false, done markers):
  ARK3 (integrators/baseline/ark3.py, unchanged) from t = 0, landing exactly on the target times (n equal steps per
  interval), guard after every step (non-finite / blow-up / inadmissible -> the interval retried with 2x .. 32x steps;
  else FAILED.json).
  KH: 0 -> 1.6003562 (the stored long window's start) at frames every 50 h, dt = 10 h_RK3 (5 steps per frame); the movie
  JOINS the 801 stored long-window frames (faster than re-running the window). Margin: ARK3 limit 25 h at the window
  state (smax 1.99); smax 2.50 at t = 0 -> ~19.9 h; CFL at t = 0 ~0.61.
  TGC (low q, lambda 1.242 T^3; ctx16.make_ctx on the lean-jobs setup, UPWIND5 linear weights, production flux): 0 ->
  11.400378 at EXACTLY the high-q movie's 560 frame times (+ t = 1.2 record vs the RK3 spin-up), dt = 12.5 h_RK3(TGVL) =
  frame_dt / 4: acoustic CFL ~0.46 vs TGVL's ARK3 limit 30.77 h (CFL 1.09). TGC's own ARK3 limit is not measured: the
  heat term is implicit; the guard halves on failure.
- `code/vortfinal.py` + `vmfinal.slurm` (CPU, mit_preemptable, 32 CPUs, 96G, 2 h, afterok on vmark3): 7 cases, no CFL
  (cfl_mode none), plain box, vorticity everywhere, temperature for both strong heaters, the weak heater, the hot bump.
  Strong heaters from stored states only: constant density (H1 = SHC): the SHC smooth-flux reference (u(0); warm-up end
  48 h = 5.35e-4; then every 100 h to 48 h + 3393 h = 0.0384) and the stored long window 1.1 -> 1.138 (RK3 h/4), two
  movies; variable density (SHV): u(0), warm-up end 48 h = 3.23e-5, then every 100 h to 0.0379 (smooth-flux reference).
- Tests: test_vmfinal ALL OK (targets = the high-q times exactly, n minimal / lands, 7 cases rendered, captions, no CFL,
  missing ARK3 -> not rendered), test_renderer_spec ALL OK, test_canvas_numbers ALL OK.
- D5b (10 Nov, Sanaa after the samples): no 3-D box for the heat cases (both strong heaters, weak heater, hot bump): the
  three slice panels + colorbar keep their sizes and are centred (no stretching); KH and both Taylor-Greens keep the plain
  box. No CFL on any frame (cfl_mode none) or caption. test_vmfinal now renders the first and last frame of every movie,
  both fields, from vortfinal's own run dicts: no 'CFL' in any text, exactly 3 imshows all 'gaussian', the box only for
  KH / both Taylor-Greens, square slice panels inside the canvas: ALL OK. Render job 28631852 replaced (see AUTONOMY note).

## D6 (10-11 Nov, Sanaa approved): ONE solver per movie; continuity is a gate
**Problem.** Movies from t = 0 joined a pre-run (production UPWIND5 linear-weight flux) onto stored window frames whose
start state came from the archived JAX-Fluids runs (WENO5-Z + HLLC). Weak heater: seam rel l2 rho_u 0.22, E 0.20, rho
0.053 vs one-frame change 3e-4 to 1e-3 (worst field ratio ~250; D2). The queued KH job 28631850 joined its ARK3 landing
at t0 = 1.6 onto the stored KH window the same way (record only), and vortfinal joined regardless.
**Fix.**
- Weak heater (`code/vwin.py`, new): the window t 0.6 -> 0.6936 re-run from the pre-run's OWN landing state
  (pre_runs/Q1a_64/frames/u_0025898.npy, its DONE t_end = the window t0 exactly), the production flux, SSP-RK3 at h_RK3/4
  with vortpre's stability sub-step rule (m = 1 where h/4 is stable), 4040 steps, EXACTLY the stored window's 1011 frame
  times, run_lrf's folder layout (the renderer reads it in place of run_lrf). continuity.json + gate at the join
  (bit-equal by construction); record only: the end state vs the stored window's end.
- Kelvin-Helmholtz (`code/vmark3.py`): ARK3 (dt 10 h_RK3, production flux) from t = 0 straight to t = 16.9387, movie
  frames every 50 h before t0 and then at EXACTLY the stored window's 801 frame times; no join, no stored frame shown.
  Record only: the ARK3 state vs the stored window at t0 and at the end. Window max(|u| + c) peaks at 2.26 < 2.50 (t = 0),
  so the 10 h step keeps its ~2x acoustic margin; the per-step guard / halving retries are unchanged.
- Low-q Taylor-Green: unchanged (ARK3 0 -> 11.4, no join).
- Gate (`code/seam_gate.py`, new; used by vortfinal at every segment join and by vwin): per field
  ||landing - first|| / ||next - first|| (landing = the earlier run's own state at the join time, first / next = the later
  segment's first two frames); max over fields > 10 or the times differ -> the movie is NOT rendered,
  FAILED_<slug>_<part>.json, rc 3; continuity/<slug>_<part>.json always. High-q Taylor-Green's join (pre-run -> stored
  window) passes: worst field rho_w 2.26e-3 vs 2.18e-2 = 0.10.
- `vortfinal.py`: KH = ARK3 frames only; weak heater = pre-run + the re-run (`--q1a-window`), never the stored window
  (missing re-run -> not rendered, rc 1); caption line per join "continuity gate passed ... continues from the earlier
  run's own state"; no 'jump' anywhere. Render settings unchanged (7 cases, no CFL, gaussian, no box for heat cases,
  temperature movies for the heat cases).
- `vmark3.slurm`: three parallel processes on one L40S (KH, TGC, weak-heater window), --exclude node3006,node4207,node4203.
  `vmfinal.slurm`: CPU only (no GPU requested), 32 CPUs, 3 h, output $W/movies/<case folder>/ (new folder; the 9 Nov
  .../vorticity_movies_from_t0_20261109/final/ is untouched). `vmfix_smoke.slurm`: CPU smoke on the real inputs.
- Smoke limits: vmark3 `--max-targets K`, vwin `--max-steps K` (no DONE.json).
**Tests.** test_vmfinal ALL OK locally: gate 0x / 9x pass, 11x / time mismatch / zero one-frame change refused; the
production numbers: weak-heater stored join ratio 247 REFUSED, high-q TG 0.104 passes; vwin.grid starts from the landing
file on the stored grid, refuses a t mismatch; KH targets = 84 frames + EXACTLY the window times, all movie; KH movie from
ARK3 only, no join; weak heater: no stored-window frame, one join, bit-equal (ratio 0), captions without 'jump'/'stored';
a seam > 10x -> refused, not rendered, FAILED json, rc 3; all earlier checks (no CFL, 3 gaussian imshows, box rule).
**Estimates.** KH ARK3: ~4,420 steps at the measured 0.12-0.16 s/step (64^3, L40S) = 9-12 min alone; with the two other
processes on the same GPU, under ~45 min: fits one 3 h job, not split (resume per frame covers preemption). Weak-heater
window: 4040 steps x ~37 ms = ~3 min (+ 1011 frame writes, 10.6 GB). TGC: ~2,240 ARK3 steps.
- **D6b (10 Nov late, Sanaa's order): weak-heater window re-run DROPPED.** Not submitted anywhere (the only trace, a
  4-step CPU smoke call inside smoke job 28649056, was cancelled while that job was still PENDING, 0 elapsed). vwin.py is
  kept in the tree (the lane guard refuses deletions) but no job runs it. The weak-heater movie uses the existing joined output (pre-run + stored window). vortfinal records its gate
  (refused, ratio ~250) and WAIVES it for this one movie only (GATE_WAIVED). The caption states the cause: the stored
  frames come from the archived run with a different flux (WENO5-Z), so there is a jump at the join, with the measured
  ratio. Every other join stays gated (refused -> not rendered, FAILED json, rc 3; tested on a bad high-q Taylor-Green
  seam). The GPU job keeps only KH (ARK3 0 -> 16.94, no join) + the low-q Taylor-Green. The render is CPU only.
- **D6c (10 Nov): CPU smoke 28652510 (tree 14114bdb) caught a pre-existing job-script bug.** Plans on the real inputs OK
  (KH 885 frames, 4418 ARK3 steps; low-q TG 560 frames, 2237 steps), test_vmfinal ALL OK on ORCD, but the KH ARK3 run died
  at import: `No module named 'e31_run_x4r2_v3'`. vmark3.slurm (from ca7f819c) never exported S5_EXPERIMENTS, which is how
  e31ctx finds the E31 runner in the main tree (lrf.slurm / vmt0_body.sh export it). The cancelled original 28631850 would
  have died the same way. Fix: vmark3.slurm + vmfix_smoke.slurm export S5_EXPERIMENTS=$MAIN/experiments.
  GPU job 28652512 and render 28652514 were cancelled while pending (Sanaa's order: no dependency chains in the queue;
  sacct CANCELLED, 0 elapsed). Next job only after the previous has passed and on Sanaa's go.

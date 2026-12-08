# NN2 + halves full runs vs ARK3 at exact equal error, KH and TGV high-q — spec

**Version 1 — 2026-11-02.** Supervisor, from Sanaa's decisions (2 Nov). Binding. Agents do not edit it; questions go to the supervisor and a LOG note.

## 0. Why
Only high-q (q ≥ 0.4, ideally ≈ 1 or above), acoustic CFL ≈ 1 or above cells matter. The strategy is NN2 + halves (on rejection: Δt/2 + Δt/2, NN2 in both; a rejected piece is halved again, NN2 in both; no ramp; pieces use the order-4 one-step member — kept). Part C (job 27632634) only measured single replayed steps; this job measures FULL RUNS and the cost at EXACT equal error at T vs ARK3.

## 1. Cases and Δt
- KH 64³ and TGV 64³, UPWIND5, no slab; same start state, end time T, reference and error norms as the full-T job 27564772 (reuse ft3d code at 42aed9cf and the halves/substep_net code at cf983b31; never re-implement).
- Δt ladder (absolute; Δt/h_RK3 in the shared full-T unit via the shared h-units module):
  - KH: 7.669e-3 (20), 9.586e-3 (25), 1.180e-2 (30.8), 1.534e-2 (40), then 50, 60, 80, 100 × h_RK3 — stop the ladder at the first Δt where the arm breaks.
  - TGV: 1.020e-2 (25), 1.255e-2 (30.8), 1.632e-2 (40), 2.040e-2 (50), then 60, 80, 100 × h_RK3 — same stop rule.
- "Can run" = the full run does not break (every step completes, no non-finite value). No accuracy condition. The largest Δt that does not break is reported per arm.

- **v1.4 (2 Nov, Sanaa):** window T − t0 = 2 000 × h_RK3 (KH 0.76692, TGV 0.81604 time units); rungs N = window/Δt whole (20·h 100, 25·h 80, 30.8·h N = 65, 40·h 50, 50·h 40, 60·h N = 33, 80·h 25, 100·h 20). Cost = COUNTS × unit prices (as in 1-D): count every f, J·f, E⁻¹ action / shifted solve, Krylov vector, L refresh, net forward call (+ its arithmetic count: MACs per point × points) per run; f-eq = counts × the existing unit-price table. Each run is executed ONCE (no timed repeats); its single wall is recorded as a by-product only. Everything else as v1.3.
- **v1.3 (2 Nov, Sanaa, window superseded by v1.4):** ONE window per case, the same for every Δt: T − t0 = 10 000 × h_RK3 (KH: t0 1.600356, h 3.8346e-4 → 3.8346 time units; TGV: t0 1.200003, h 4.0802e-4 → 4.0802). Rungs land exactly on T (Δt = window / N, whole N: 20·h → 500 steps, 25·h → 400, 40·h → 250, 50·h → 200, 80·h → 125, 100·h → 100; 30.8·h → N = 325, 60·h → N = 167). NO reference recompute: EXTEND the existing references (/orcd/pool/005/sanaamz/E31/DS/ref/KHr_64/ to 400·h, …/TGV64/ to 600·h) by continuing RK3 at h/4 from their last stored state (verify bit-exact reproduction of the last stored state first), with an h/8 check run over the extension; store only at every rung's T and on the common error grid. Record q and CFL per step.
- **Equal error, exact, no interpolation (v1.3):** for each arm run with error e at T (rel L2 at T, scheme norm beside), find by integer search the smallest ARK3 step count N* over the same window with err(N*) ≤ e, and confirm err(N* − 1) > e; report BOTH measured runs (N*−1 misses, N* meets). Cost at equal error = the measured cost of the N* run. If err(N) is not monotone near N*, say so and report the measured runs around it. If ARK3 breaks at N* or below, report "ARK3 breaks before reaching this error".
- ~~v1.2 (2 Nov, Sanaa, FINAL: "50 dt of whatever the dt is"):** every run = 50 steps of its own Δt, T_run = t_start + 50·Δt. Equal error per run at its own T (ARK3 over the same window, bracketing step counts). One reference per case over the longest window (KH ≈ 1.9, TGV ≈ 2.0), RK3 h/4 + h/8, stored at every rung's T. Supersedes v1.1.
- ~~v1.1 (2 Nov, Sanaa: "about 50 steps"):~~ one end time per case, the same for all Δt: T_end − t_start = 50 × Δt(20·h_RK3) (KH ≈ 0.383, TGV ≈ 0.408 from the full-T start state; corrected by Sanaa: 50 steps at the 20·h rung). New RK3 reference at h/4 (+ h/8 check) over this window, its own error recorded. Record q and CFL per step over the window (the flow may leave the high-q regime).

## 2. Arms (all: fallback = halves, no ramp)
- (a) Picard + NN2, current weights /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab/weights.pkl, sha256 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab (verify; STOP on mismatch). NN2 in the full-step attempt AND in every piece (normal gate q > 0.2).
- (c) Plain Picard + halves (no net anywhere).
- (b) retrained NN2 is NOT in this job — it will be a short follow-up job on the same tree with only the weights path changed (design for that: weights path + sha as job inputs).
- No plain + ramp arm.

## 3. Comparator: ARK3 only
- ARK3 = integrators/baseline/ark3.py (ARS(3,4,3), heat Jacobian frozen at u_n, implicit heat via the same MG-GMRES heat solve). Same start state, T, reference, norms.
- EXACT equal error at T, no interpolation: for each (a)/(c) run, run ARK3 at the two whole step counts N whose errors at T bracket that run's error (rel L2 at T; scheme norm reported beside). Report both measured ARK3 runs (Δt, N, error, cost) and the two ratios. If ARK3 breaks at a needed N, say so — never interpolate across it.
- EQUAL Δt: ARK3 at the same Δt as each (a)/(c) run, measured; if it breaks, record "ARK3 breaks at this Δt" (that is a result).
- No separate ARK3 stability ladder (the equal-Δt and equal-error runs give it).
- RK3: no new runs. Include existing RK3 data from job 27564772 only where it already brackets an error (state where it does not).

## 4. Recorded per run (every arm and every ARK3 run where applicable)
- Δt, Δt/h_RK3 (shared unit), acoustic CFL at start and its maximum over the run.
- q: full per-pass series in attempts and in pieces (q_k = ‖D_k‖/‖D_(k−1)‖ and plain secant), mean / median / max, fraction > 1 — including REJECTED attempts' passes (they were not recorded in part C — record them).
- Fallbacks: count and fraction of steps, rejection reason (rule, pass, rate), halvings per step, depth histogram, piece lists.
- Passes per attempt, per piece, per step; 60-pass caps; L refreshes.
- Net calls with pass index, ‖c_k‖/‖d_k‖.
- Cost: f-eq total and per step, split attempt vs pieces; raw f; E⁻¹ actions; Krylov vectors; wall (median of 3 timed runs, min, max). Cost = everything the run does (net forward counted; feature build excluded per the standing rule). Do NOT show feature-build or start-phase columns in the comparison tables (bookkeeping only; they may stay in the raw csv).
- Error vs time on a common grid; error at T in both norms; the reference's own error; observed order between rungs.
- Status: completed / broke (time of first non-finite, step index, reason).

## 5. Outputs
- Per (case, Δt): (a) ÷ ARK3 and (c) ÷ ARK3 at exact equal error (both bracketing runs shown), and at equal Δt; (a) ÷ (c).
- Largest Δt that does not break, per arm and for ARK3.
- Cost-vs-error-at-T plots per case with (a), (c), ARK3 (PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, no internal names).
- All-columns csv; fields not recorded listed. Plain Unicode md, no LaTeX. Per (case, Δt), never pooled only.

## 6. Build and run
- Opus coder; new worktree in the session scratchpad (wt_hfa) off cf983b31, new branch halves-fullt-vs-ark3-20261102. NEVER touch scratchpad/wt, wt_cost3d / c3dj, g7p / g7pj, wt_nn1u / n1uj, wt_fullT3d, wt_fbstudy, wt_cond3d, wt_n2rt, wt_n2rt2, wt_pack, wt_ark3cmp. No destructive git; path-limited commits; no Claude co-author / "Generated with Claude Code" lines; push ok, no force-push.
- Tests: tiny toys, real modules, NaN safe, fresh-process stage test (JAX_ENABLE_X64 unset, each stage in its own interpreter). ONE fresh-context Opus reviewer on the diff vs this spec; fix; log.
- ONE Slurm job, --exclude=node3006, mit_preemptable, requeue + resume, self-requeue before 24 h. Deploy /home/sanaamz/s5_trees/<commit>/ with sha stamp (L017); dry run on the login node only. The coder never submits.
- Keep it lean: ship as soon as tests + review + dry run pass; no extra scope.

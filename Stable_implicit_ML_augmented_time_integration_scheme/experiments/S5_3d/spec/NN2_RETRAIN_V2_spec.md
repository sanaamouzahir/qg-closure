# NN2 training v2 (3-D, high q): spec

**Version 0.3 (DRAFT), 2026-11-09.** v0.1 = the builder's draft from the lead's build brief; v0.2 = + the audit lead's
amendments A1-A7 (binding for the build); v0.3 = + the fresh-review fixes R1-R7 and minors (coordinator, 9 Nov). NOT ratified: every change is declared with its reason and needs Sanaa's yes.
Nothing is submitted (training / GPU) until then. All numbers live in experiments/S5_3d/nn2_retrain_v2/code/n2v2_names.py.
Base: v1 = experiments/S5_3d/spec/NN2_SMOOTHFLUX_RETRAIN_spec.md (v1, 8 Nov) + nn2_smoothflux_retrain/LOG.md D1-D7
(branch nn2-smoothflux-retrain-20261108, deployed tree 1baf2d98). Study folder: experiments/S5_3d/nn2_retrain_v2/.
Unchanged: the scheme (rhem3.py byte-identical), the smooth flux and smooth positivity, the cases (KHr_64, TGVL_64), the
ladders (KH N 100..20, TGV N 80..20 over 2000 h_RK3), the 23 inputs / 5 outputs and the features of the net.

Changelog: 0.2 -> 0.3 (fresh review of 349ac74b; each a declared change, needs Sanaa's yes):
- R1 target yield: every threshold is now a factor x the MEASURED floor of the piece map (new task floorprobe per case:
  ~20 accepted pieces of one rung continued to their plateau; floor = median plateau): converged at <= 1 x floor,
  stalled accepted at <= 3 x floor, drop rule 10 x floor (was 1e-13 / 1e-11 / 10 x 3e-11, with 1e-13 unreachable at
  S5_SOLVE_TOL 1e-12); a failed target is refilled from its stratum; per-run yield < 0.8 is a WARN (record only);
  continuation capped at 200 passes (was 500).
- R2 the A1 acceptance gate (dropped the last passes before every stop: a high-q bias) is REPLACED by a record-only
  sanity check |u* - u_acc| <= 10 x the piece's claimed final error F(q)|d| at its stop; the ratio is recorded.
- R3 stall test rate-aware: no new minimum of |d| in 25 passes, OR the median of the last 5 ratios >= 0.999 (was: no
  halving in 25 passes, which flagged healthy q >= 0.97 convergence).
- R4 piece share: reservoirs ceil(0.5 PER_WINDOW) per (window, band) (was ceil(1.5 PER_WINDOW / 6)); a window's piece
  shortfall goes to other windows' pieces, never to attempts; attempts <= floor(10 % of the drawn records) per run; the
  measured shares recorded per run.
- R5 target cache key = solve arrays + thresholds + code sha; failures never cached; the cache is deleted once the run's
  records are written.
- R6 disk: compressed records, u* and the L point stored as float32 differences to u_k, failed records not written; the
  memmaps store 19 field channels + (n, 4) constants (broadcast at load, X23); a free-space check before every data task
  (a hard stop only when free < the task's estimate; the quota recorded).
- R7 honest wall estimate (LOG).
- DISK DECISION FOR SANAA (LOG D3): the job needs ~575 GB, the pool had 259 GB free on 9 Nov. Options: (a) free space /
  another filesystem; (b) smaller per-window quotas (e.g. 30 / 15: ~310 GB, fit set ~3.3x v1); (c) EXACT_DIAG < 1;
  (d) RECORD_STATES off. A whole-job disk preflight refuses before any data is generated.
- minors: test_both = the headline test, test_rung secondary (same time windows as training); no pooled rows in the EV
  tables (per case x rung x third x kind, and per case x rung x kind); a missing / mismatching comparison net is a loud
  failure in the log and the report (rc unchanged); net B's directory from the earlier runs' scripts.

Changelog: 0.1 -> 0.2: piece target by continuing the piece's own map (A1, replaces the frozen-L NK), acceptance gate
(A1), passes up to the cap with k-band strata and pieces >= 90 % (A4, replaces kmax 6), splits renamed train / select /
test (A5), held-out rungs alternate (A5, replaces two interior rungs), preset a config value (A6), the in-loop round
renamed (A7), per-window quota 55 / 28.

## Why (what is wrong with v1; code reading + audit notes a_data.md, c_stop.md)
1. Record mix: 18 full-step + 18 piece records per run, but at run time >= 97 % of the net's calls are piece passes.
2. The target is not the fixed point of the map the passes iterate: (a) exact J.f in the target vs finite-difference J.f in
   the scheme; (b) pieces: the target re-forms L at the root, the piece iteration keeps L at its last refresh point (pass 0
   and slow passes, at most 3 refreshes), so the piece converges to another point (audit T1); (c) the recorded d_k comes
   from inexact pass solves (g10 switch 4), so u* - u_k - d_k carries solve noise no input explains (audit T2).
3. Net dil2t sep, 549 parameters, explained fraction 0.21-0.23 vs ~0.6 for nets A/B (A/B on held-out family points, full
   steps only: not comparable as reported; see C7).
4. "In-loop" is not unrolled: a supervised retrain on records made with the out-of-loop net in the loop.
5. Data 6-8x smaller than nets A/B's (v1: 293 train / 163 val out of loop).
6. Evaluation in sample, and the held-out third was also the early-stopping set.
7. Under g10s many pieces stop at pass index 1 on some rungs (c_stop.md: the pass-1 secant after the forced L refresh is
   biased low 3-7x; the unified floor with F(q) inside then fires). Those pieces have no later passes.
8. Records with q_in <= 0.2 (the net's gate never opens there) were trained on (audit M2), incl. the pass-1 secants
   (q ~ 0.023-0.028) of the prematurely stopped pieces.
9. kmax 6 while pieces run up to 47 passes (audit G1).

## Changes
**C1 / A4 Records where the net runs, every pass.** Per run, [t0, T] is cut into N_WINDOWS = 6 time windows (split thirds
= window pairs). The window of a record is its MACRO step's start time, so a step's attempts and pieces share it.
Candidates: piece passes 1 <= k <= 60 (the pass cap) of every halves-fallback piece (every halving depth, accepted and
rejected pieces) and full-step attempt passes 0 <= k <= 60 without the placeholder, only where the gate is open,
min(1, q) > 0.2 (A2; q = the q_in the net is / would be fed), and |d_k| above the drop floor (C2). Strata: pieces by
(window, k band), bands k = 1 | 2 | 3-4 | 5-8 | 9-16 | 17-60; attempts by window. Reservoirs (Algorithm R, own seeded
generator per run and stratum) choose during the run: pieces ceil(0.5 PER_WINDOW) per (window, band), attempts 12 per
window. At the run's end, per window: n_att = round(min(s_att, 0.10) PER_WINDOW) with s_att the MEASURED gate-open share of
attempt passes in this run (all k); the piece quota PER_WINDOW - n_att is spread over the bands: one per non-empty band
first, then proportional to the band's gate-open piece passes in that window, each capped by its reservoir, shortfalls
passed on (allocate); a window's remaining piece shortfall goes to the other windows' piece reservoirs (allocate over
every (window, band) with room), NEVER to attempts; finally attempts <= floor(0.10 x drawn) per run (R4). The rest of
each stratum is the refill list for failed targets (R1). PER_WINDOW: 55 out of loop, 28 in loop. Pieces are >= 90 % of
the records (A4); the measured shares are in every run's meta. Changed against Sanaa's 8 Nov ruling "keep kmax 6" (v1 LOG D6): DECLARED, needs her
yes (audit G1 / A4).

**C2 / A1 / A3 Targets = the fixed point of the scheme's own map.**
- floor (R1): task floorprobe, one rung per case (KH N 100, TGV N 80) under the plain arm in its own folder, before the
  main draw: ~20 accepted fallback pieces (a reservoir) continued from u_acc with the piece's own map (below) for 120
  passes without a tolerance stop; per piece the plateau = the median residual |d| / (1 + |u|) after its minimum; floor
  = the median plateau over the pieces (json/.../n2v2_floor/<case>.json, every value recorded). Thresholds: tol =
  1 x floor, accept = 3 x floor, drop = 10 x floor. No probe json -> the default floor 3e-11, recorded as 'default'.
- piece (A1): continue the piece's own map on a copy -- L at the piece's last refresh point (recorded per piece: u0 and
  the iterate of every Lfresh row; each record carries the L index in force and the final one), J.f by finite
  difference (the run's 'fd'), tight solves (S5_SOLVE_TOL; the inexact rule acts only inside rhem3._G_at) -- from the
  piece's accepted end state u_acc (the predictor if the piece was rejected) until |d| <= tol (1 + |u|), at most 200
  passes (R1). Status 'converged'; or 'stalled' (R3: no new minimum of |d| in 25 passes, or the median of the last 5
  ratios >= 0.999) / 'diverged' / 'nonfinite' / 'cap': then the best iterate is accepted as 'stalled_accepted' only when
  its residual <= accept, else no target.
- full step: the step map's own fixed point (L re-formed at every iterate, as the g7 passes), FD J.f, tight solves, by
  fixed_point_full_nk to tol (1 + |u|); accepted at <= accept when NK ends early.
- d_tight (A3): d_k recomputed at u_k with tight solves and L at the record's own L point (record only, after the run;
  the trajectory is untouched). Both the recorded (inexact) d_k -- the net's run-time input, in the features -- and
  d_tight are kept; |d_tight - d_rec| / |d_rec| is a column (measures T2).
- target columns (same s = max(q, 1e-3) max|d_k| per field): y_fd_tight = (u* - u_k - d_tight) / s (TRAINED),
  y_fd = (u* - u_k - d_rec) / s, y_exact = v1's target (exact J.f, L re-formed at the root, NK 1e-11:
  n2sf_data.target_solve, unchanged) as the diagnostic column with its distance to u* (dist_v1_target).
- per record: u* - u_k and (pieces) the record's L point - u_k, float32 (A1, R6).
- sanity check (R2, record only; replaces A1's gate): accepted pieces: |u* - u_acc| <= 10 x the piece's claimed final
  error F(q)|d| of its last pass (rhem3.fac_g7); the ratio is a column; no record is dropped by it. No post-step
  positivity fix touches u_acc (rhem3 has none; smooth positivity is inside f), so u_acc is the map's own end state.
- drop rule: a candidate with |d_k| < 10 x floor x (1 + |u^P|) is not offered (counted).
- no target / non-finite -> not written (scalars in the run's meta 'failed'), refilled from the same stratum (R1); the
  run's yield (usable / quota) < 0.8 is a WARN in its meta and log (record only, R1).
- target cache (restart path): keyed by the solve's arrays + the thresholds + the code sha; failures never cached;
  deleted once the run's records are written (R5).

**C3 Wider net.** arch 'dil2t_w8' (layers 23->8 dil 1, 8->8 dil 4, 8->5 dil 8; 'sep'; receptive field 27): 2613
parameters (4.8x dil2t's 549), 2592 MAC per cell (4.8x; charged by the ledger at run time). Same inputs, outputs, features
version, loss (weighted mse, w = min(1, max(q, 1e-2)) / fit-set mean), optimiser (train.fit unchanged: Adam torch
semantics, lr 2e-3, StepLR x0.3 every epochs // 3, batch 32, 120 epochs, patience 40, wd 1e-6, seed 0). Init: torch's
default rule drawn by numpy default_rng(0) (no torch-drawn file for this shape). One additive entry in
ml3d/g7/models.ARCHS; every old arch and the torch-init table unchanged (test).

**C4 More data.** All rungs of both cases: 15 x 330 = 4950 out-of-loop records drawn (10.9x v1's 456); fit split
(8 training-rung runs x 220) ~1760 (6.0x v1's 293); in loop 15 x 168. Record files (compressed npz) hold the inputs
ready (19 field channels float32 + 4 raw constants), three target columns float32, u* - u_k and the L point - u_k float32,
s, q and every scalar: <= ~45 MB per record at 64^3 (R6). Training reads float32 memmaps built once per split set
(resumable): 19 field channels + (n, 4) constants, broadcast to 23 at load. Disk and wall estimates: LOG.

**C5 / A7 Unrolled in-loop: NOT BUILT (infeasible); the in-loop round is "data with the parent net in the loop,
supervised" (DAgger-style).** Reverse mode through the piece map is not available: the map is host-driven Python (GMRES
with float() conversions, the norm-based FD J.f step, admissibility checks), not traceable by jax.vjp (the dry run
records the exception on the real map). Forward mode needs P x m map tangents per record per epoch: P = 2613, m = 2 ->
5226; measured in the dry run 28498041 (16^3 CPU toy): jax.jvp and jax.vjp of the real map both fail
(ConcretizationTypeError), one tangent costs 5.0 maps; at the production piece pass ~0.29 s on the L40S (KH N 100: ~700 s
march, 2418 piece passes) that is ~7500 s per record per epoch, ~150 days per epoch at 1760 records. The dry run measures the map / tangent walls on the CPU toy and
writes the arithmetic (json/.../n2v2_probe/unroll_probe.json). The supervised round: records made with the out-of-loop
net in the attempt and in every piece; fit = train + train_loop, select = select + select_loop; warm start from the
out-of-loop net (its constants), lr / 3, epochs / 2; the parent's epoch-0 select loss recorded; warm worse -> fresh-init
fallback and train.select_after_fallback (unchanged).

**C6 / A5 Out-of-sample validation.** Held-out rungs (whole runs, alternate N): KH N 80, 50, 33, 20; TGV N 65, 40, 25.
Splits (all records of one macro step in one split):
- train: training rungs, thirds 0-1 (fit);
- select: training rungs, third 2 (early stopping and selection ONLY; never reported as a test);
- test_rung: held-out rungs, thirds 0-1; test_both: held-out rungs, third 2 (the reported tests);
- in loop: the same with suffix _loop.
Reported per record kind (pieces / full steps), per case x rung, per window third; never pooled (no row pools cases,
rungs or kinds). HEADLINE = test_both (out of rung and out of time); test_rung is secondary: it shares its time windows
with the training rungs (the flow at the same times on neighbouring rungs is close).

**C7 One explained-fraction function.** For records with targets t, predictions p, weights w (training weight, or 1),
sums over cells and fields: EV0 = 1 - sum w |t - p|^2 / sum w |t|^2 and EVm = 1 - sum w |t - p|^2 / sum w |t - m|^2
(m = the weighted per-field mean of the group). v1's "explained fraction" (1 - val / zero val) = EV0 with the training
weight on one grid size (test). The SAME function (n2v2_train.ev_tables, each record read once) evaluates v2 out / in,
v1 out (8395a6bb) / in (5426eafa), nets A (66884ca4) / B (14ac168d), each with its own constants, on every split and
target column.

**A6 Preset.** The data runs' rule preset is a config value (N2V2_PRESET: g10s default, g10 allowed; arms
<preset>_plain / <preset>_net). Known: g10s has the premature pass-1 stop on pieces (c_stop.md section 1), which changes
which passes exist (fewer late passes on the affected rungs: TGV N 50 / 25 10-leaves, KH N 100 5-leaves); the gate (A2)
removes those pass-1 secant records (q ~ 0.02-0.03) from training. Production preset = Sanaa's choice.

## Not changed / not in this job (declared)
- The stop rule, the gate 0.2, q_in (rhem3.g7_q_in), the features, the weight rule.
- The a-posteriori evaluation (arm ladders + equal-error searches) is NOT in this job: it ends with the trained nets and
  the a-priori tables; the arms run afterwards (n2sf.py arms / cmp on the v2 net dirs; LOG).

## Rules
- Pre-science checks record only; only the memory preflight, the per-run finiteness guard and the GPU check stop work.
- CPU dry run of every task type's real entry point (data gen, targets, train out, train in, the unroll probe, the restart
  paths: kill mid-task and resume) on ORCD, Slurm CPU job (mit_normal, <= 8 CPU, <= 32 GB, <= 1 h,
  --exclude=node3006,node4207), submitted only when the lead frees a slot.
- Path-limited commits, no co-author / "Generated with" lines; push without force; deploy into a new s5_trees/<sha>.

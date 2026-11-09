# NN2 training v2 (3-D, high q): spec

**Version 0.2 (DRAFT), 2026-11-09.** v0.1 = the builder's draft from the lead's build brief; v0.2 = + the audit lead's
amendments A1-A7 (binding for the build). NOT ratified: every change is declared with its reason and needs Sanaa's yes.
Nothing is submitted (training / GPU) until then. All numbers live in experiments/S5_3d/nn2_retrain_v2/code/n2v2_names.py.
Base: v1 = experiments/S5_3d/spec/NN2_SMOOTHFLUX_RETRAIN_spec.md (v1, 8 Nov) + nn2_smoothflux_retrain/LOG.md D1-D7
(branch nn2-smoothflux-retrain-20261108, deployed tree 1baf2d98). Study folder: experiments/S5_3d/nn2_retrain_v2/.
Unchanged: the scheme (rhem3.py byte-identical), the smooth flux and smooth positivity, the cases (KHr_64, TGVL_64), the
ladders (KH N 100..20, TGV N 80..20 over 2000 h_RK3), the 23 inputs / 5 outputs and the features of the net.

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
generator per run and stratum) choose during the run: pieces ceil(1.5 PER_WINDOW / 6) per (window, band), attempts 12 per
window. At the run's end, per window: n_att = round(min(s_att, 0.10) PER_WINDOW) with s_att the MEASURED gate-open share of
attempt passes in this run (all k); the piece quota PER_WINDOW - n_att is spread over the bands: one per non-empty band
first, then proportional to the band's gate-open piece passes in that window, each capped by its reservoir, shortfalls
passed on (allocate); a window short of pieces gives the rest to attempts. PER_WINDOW: 55 out of loop, 28 in loop.
Pieces are >= 90 % of the records (A4). Changed against Sanaa's 8 Nov ruling "keep kmax 6" (v1 LOG D6): DECLARED, needs her
yes (audit G1 / A4).

**C2 / A1 / A3 Targets = the fixed point of the scheme's own map.**
- piece (A1): continue the piece's own map on a copy -- L at the piece's last refresh point (recorded per piece: u0 and
  the iterate of every Lfresh row; each record carries the L index in force and the final one), J.f by finite
  difference (the run's 'fd'), tight solves (S5_SOLVE_TOL; the inexact rule acts only inside rhem3._G_at) -- from the
  piece's accepted end state u_acc (the predictor if the piece was rejected) until |d| <= 1e-13 (1 + |u|), at most 500
  passes. Status 'converged'; or 'stalled' (no halving of the best |d| in 25 passes) / 'diverged' / 'nonfinite' / 'cap':
  then the best iterate is accepted as 'stalled_accepted' only when its residual <= STALL_ACCEPT = 1e-11 (PROVISIONAL:
  the FD J.f noise makes 1e-13 unreachable in general; the laptop stand-in already stalls at 1.7e-12; c_stop.md:
  rejected pieces stall at ~3e-11), else no target.
- full step: the step map's own fixed point (L re-formed at every iterate, as the g7 passes), FD J.f, tight solves, by
  fixed_point_full_nk to 1e-12 (1 + |u|); the same stall acceptance.
- d_tight (A3): d_k recomputed at u_k with tight solves and L at the record's own L point (record only, after the run;
  the trajectory is untouched). Both the recorded (inexact) d_k -- the net's run-time input, in the features -- and
  d_tight are kept; |d_tight - d_rec| / |d_rec| is a column (measures T2).
- target columns (same s = max(q, 1e-3) max|d_k| per field): y_fd_tight = (u* - u_k - d_tight) / s (TRAINED),
  y_fd = (u* - u_k - d_rec) / s, y_exact = v1's target (exact J.f, L re-formed at the root, NK 1e-11:
  n2sf_data.target_solve, unchanged) as the diagnostic column with its distance to u* (dist_v1_target).
- per record: u* (float64) and the record's L point (float32) are stored (A1).
- acceptance gate (A1): where the SAME map has an accepted end state (accepted piece: u_acc; accepted formula step:
  u_next), a record with |u* - u_acc| > 0.1 |u* - u_k - d_tight| is flagged (acc_gate_ok 0) and not trained. Observed on
  the stand-in: it removes the passes just before a piece's stop (3 of 24 records). OPEN POINT for the lead: this is the
  literal rule; if the intent was a sanity check of u* against u_acc, it should be relative to |u_acc - u_k| or a fixed
  tolerance.
- drop rule: a candidate with |d_k| < DROP_K x NOISE_FLOOR x (1 + |u^P|) is not offered (counted). DROP_K 10,
  NOISE_FLOOR 3e-11: PROVISIONAL until the lead sends the measured gap.
- no target -> record kept (counted), not trained.

**C3 Wider net.** arch 'dil2t_w8' (layers 23->8 dil 1, 8->8 dil 4, 8->5 dil 8; 'sep'; receptive field 27): 2613
parameters (4.8x dil2t's 549), 2592 MAC per cell (4.8x; charged by the ledger at run time). Same inputs, outputs, features
version, loss (weighted mse, w = min(1, max(q, 1e-2)) / fit-set mean), optimiser (train.fit unchanged: Adam torch
semantics, lr 2e-3, StepLR x0.3 every epochs // 3, batch 32, 120 epochs, patience 40, wd 1e-6, seed 0). Init: torch's
default rule drawn by numpy default_rng(0) (no torch-drawn file for this shape). One additive entry in
ml3d/g7/models.ARCHS; every old arch and the torch-init table unchanged (test).

**C4 More data.** All rungs of both cases: 15 x 330 = 4950 out-of-loop records drawn (10.9x v1's 456); fit split
(8 training-rung runs x 220) ~1760 (6.0x v1's 293); in loop 15 x 168. Record files hold the inputs ready (19 field channels
float32 + 4 raw constants), three target columns float32, u* float64, the L point float32, s, q and every scalar:
~46 MB per record at 64^3 (~230 GB out of loop, ~115 GB in loop, pool). Training reads float32 memmaps built once per
split set (resumable).

**C5 / A7 Unrolled in-loop: NOT BUILT (infeasible); the in-loop round is "data with the parent net in the loop,
supervised" (DAgger-style).** Reverse mode through the piece map is not available: the map is host-driven Python (GMRES
with float() conversions, the norm-based FD J.f step, admissibility checks), not traceable by jax.vjp (the dry run
records the exception on the real map). Forward mode needs P x m map tangents per record per epoch: P = 2613, m = 2 ->
5226; at the production piece pass ~0.29 s on the L40S (KH N 100: ~700 s march, 2418 piece passes) that is ~25 min per
record per epoch, ~31 days per epoch at 1760 records. The dry run measures the map / tangent walls on the CPU toy and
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
Reported per record kind (pieces / full steps), per case x rung, per window third; never pooled across cases.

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

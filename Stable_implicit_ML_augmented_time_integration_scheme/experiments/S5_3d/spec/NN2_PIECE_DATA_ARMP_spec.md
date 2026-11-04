# NN2 piece data (halves) + arm P (+ arm B if skipped) + coverage, one job — spec

**Version 1 — 2026-11-02.** Supervisor, from Sanaa's decisions on experiments/S5_3d/nn2_retrain_3d/PLAN_better_arms_and_piece_data_20261102.md: (a) arm B is trained regardless and decided in costing; (b) Newton roots for FAILED pieces only; (c) in-loop piece data only; (d) Newton audit as the independent check of the polish proxy; (e) coverage runs yes, arm C no. Launched only after the running retrain job 27703749 has finished (it provides the arm-A pool and data). Binding.

## 1. Data generation (in-loop, halves)
- Same family points and rungs as the retrain (KH ΔU 0.933, 1.067 train, 0.88 held out; TGV V₀ 0.325, 0.375 train, 0.38 held out; rungs r3–r5 / r3–r4), 15 in-loop runs, fallback = halves (Δt/2 + Δt/2, re-halve a rejected piece, depth ≤ 4, no ramp), NN2 66884ca4 in the full-step attempt AND in every piece (gate q > 0.2).
- Piece records: pieces with P ≥ 3 passes, passes 1 ≤ k ≤ P−2 (and the last after polish), ≤ 2 records per piece, ≤ 36 per run. Record the same channels as full-step records (arm A and arm B inputs) + piece size and depth.
- Targets, no Newton for converged pieces: record-only POLISH — after a piece converges, continue plain Picard passes on that piece (uncounted, not used by the march) until the error estimate drops 100× (cap 40 passes); label y = (u_polished − u_k − d_k)/s. The march continues from the unpolished u_P: test bit-identical march with polish on/off.
- Failed pieces: Newton root of the piece's one-step map (onestep_full_nk, record-only, uncounted), ≤ 0.5 GPU-h budget; label as above.
- Audit (pre-registered): real Newton roots on ≤ 20 held-out converged pieces; relative label error r ≤ 0.02 on ≥ 90 % of audited records, else STOP arm P (report).
- Coverage runs (≈ 2.5 GPU-h): one less heat-stiff KH point (Δt/h_RK3 near the costing cells' 20–40) and rungs at KH CFL 0.98 and TGV CFL 0.88 / 1.41, in-loop, halves, full-step + piece records.

## 2. Training
- Arm P = arm A's pool (from 27703749) + piece records + coverage records; warm start 66884ca4 (step-0 equality assert); same loss/recipe as arm A.
- Arm B: if 27703749 skipped it (old k > 6 gate), train it here on the same pool as 27703749's B (+ nothing new), and also B+P (B inputs + piece records) — one change per arm, declared.
- Arm C off. Epoch selection on old val + val_loop only (never the held-out cells).
- Validation = diagnostic only (no gate): EV and true contraction on held-out records, passes where the net is called, k ≤ 3 and all passes in accepting cells, paired vs 66884ca4, bootstrap over whole attempts; a cell counts only with ≥ 20 records from ≥ 5 attempts.

## 3. Costing (decides every arm)
- Halves costing on the 8 high-q cells exactly as 27703749 (same states/steps; NN2 in attempt and every piece; Anderson arm reused from 27703749), reference arms reused from part C. Accept rule (pre-registered, unchanged): cost below plain_halves AND below nn2_halves_subnet(66884ca4) in ≥ 4 of 8 cells, error ≤ 1.5× each, all steps completed.
- Also the arms' rows in the full-run job's format if that job's tree is available (optional follow-up via its HFA_NET hook — not in this job).

## 4. Rules
Opus coder, new worktree (wt_n2p) off 203d8e32 (+ halves code), new branch n2-piecedata-armP-20261102; never touch other worktrees/junctions; no destructive git; path-limited commits; no Claude lines; push ok, no force. Tests: tiny toys, real modules, fresh-process stages (x64 unset), ORCD-module overlay (the e16/e17 lesson), polish bit-identity test, audit test. One fresh-context Opus reviewer; fix; log. Provenance as the full-run job (sha-gated main chain, runtime module record). ONE Slurm job, --exclude=node3006, preemptable + requeue + resume. Deploy with sha stamp; dry run on the login node. Record everything (per-pass q, fallbacks, pieces, counts, cost per attempt/piece/step, errors). The coder never submits; submit only after 27703749 has ended and ≤ 2 of our jobs.

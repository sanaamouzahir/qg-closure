# What would make NN2 speed up 3-D Picard much more? — spec

**Version 1 — 2026-11-01.** Supervisor, at Sanaa's instruction ("one lane investigates what can be changed to make the NN2 improve our Picard much more"). Binding. Agents do not edit it.

## 0. Background (measured)
- High-q costing (experiments/S5_3d/cost_like_1d/run_highq/RESULTS_NOTE_highq_20261101.md): on 8 KH/TGV high-q cells NN2 prevents fallback only in KH 7.669e-3 (82 % still fall back) and TGV 1.020e-2 (15 %); NN2/plain 0.88–1.60.
- On full-Δt (non-fallback) steps NN2 cut Picard passes ~67 % (KH) and ~78 % (TGV) (SCOPE_NN2_in_fallback_20261101.md).
- Held-out in-loop EV (new net 66884ca4…): KH q≥1 0.76, TGV q≥1 0.56, HOT 0.4–1 0.07; q<0.4: KH 0.51, TGV 0.23, HOT 0.26 (0.01–0.1), 0.03 (<0.01). Files: experiments/S5_3d/g7port/run_v4/json/val_loop_picard_noslab_job2PS.md and neighbours.
- Net: in-loop correction c_k added to Picard pass k (D_k = d_k + c_k); 23 inputs incl. log10 h, log10 σ·h, log10 Courant, log10 q; trained on main g7 passes only (train.py:79 SUBSTEPS=[False]).
- Notation: d_k = Φ(u_k) − u_k; D_k = d_k + c_k; q_k = ‖D_k‖/‖D_{k−1}‖; q_exact is the only true quantity.

## 1. Phase 1 — read-only (no GPU)
1. Where NN2's gain is lost, per (case, Δt), from the stored items: in rejected first attempts (does the net lower the rate below 1 or not, pass by pass), in fallback, in passes after the net stops helping. Which quantity limits the saving: EV, the pass gate 0.2, the stop rule, the rate > 1 rejection test (computed on D_k?), feature range.
2. Ranked list of changes, each with measured evidence and an estimated per-cell saving, e.g.: training data (in-loop at high q, rejected attempts, sub-step passes, more KH/TGV high-q cells), target (multi-pass / accelerated update, predicting the converged increment, Anderson-like), loss weighting toward passes that decide rejection, inputs (missing physics — input-completeness rule of LAB_DOCTRINE), capacity, where the net acts (attempt 0 to keep rate < 1). Respect: the net is part of Picard under g7 rules; a g7 rule change is flagged as needing Sanaa.
3. Literature protocol: shortlist prior art (learned acceleration of fixed-point / Picard iterations, neural Anderson acceleration, learned preconditioners/initial guesses) into docs/papers/ style shortlist; state how ours differs. The supervisor judges.
4. Consistency checks (L003) on every number used; per (case, Δt), never pooled only.

## 2. Phase 2 — a proposed job (do not build or submit without the supervisor's go)
ONE job spec that packs the top 1–2 changes (data build + training + in-loop validation + costing on the high-q cells, ablation per change), GPU-h estimate.

## 3. Rules
Read-only on code and ORCD/mseas. Temp files only under %TEMP%/claude/, deleted and listed. Write REPORT to experiments/S5_3d/nn2_improve_3d/REPORT_20261101.md (new folder ok). Plain English, plain Unicode formulas, no LaTeX, no internal code names in headlines.

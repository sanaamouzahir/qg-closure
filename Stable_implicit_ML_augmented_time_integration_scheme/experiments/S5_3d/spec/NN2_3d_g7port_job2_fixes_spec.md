# 3-D g7 port — Job 2 fixes after the k = 0 audit — spec

**Version 1 — 2026-10-28.** Supervisor, at Sanaa's instruction. Binding. Agents don't edit it; questions go to `experiments/S5_3d/g7port/LOG.md`. Base spec: `NN2_3d_g7port_spec.md` v4 (§1c) — still holds unless changed here.

Inputs: `experiments/S5_3d/g7port/job1_results/K0_AUDIT_3D.md` (defects 1–8), `JOB1_WHAT_WAS_DONE.md`, `nan_check_output2.txt`; 1-D rules in strict notation: `C:\Users\mouza\Downloads\qg-closure\HighOrderIntegration_18oct_v2\HighOrderIntegration\results\mseas_fetch_20261028\G7_RULES_STRICT_NOTATION.md`.

## Notation (Sanaa, binding everywhere)
d_k = Φ(u_k) − u_k; c_k = net correction; D_k = d_k + c_k; u_{k+1} = u_k + D_k; q_k = ‖D_k‖/‖D_{k−1}‖; qφ_k = ‖d_k‖/‖d_{k−1}‖; F(x) = x/(1−x); σ_k = ‖Φ(u_k) − Φ(u_{k−1})‖/‖u_k − u_{k−1}‖. All of these are SECANT approximations, not the true contraction (the only true one is q_exact computed against u*). Names in code, comments, records and reports must say which secant they are.

## Rulings (Sanaa, 28 Oct)
1. **Job 1 (ORCD 27092384) runs to the end unchanged.** Nothing is deployed to ORCD while it runs (it self-requeues and re-checks file hashes — a redeploy would break it). The wrong placeholder flags caused by defect 1 are REBUILT in the Job 2 loader from `candidates.json.gz` (and any other stored trace); the rebuild is logged per run (how many records changed flag) and tested.
2. **Fix defect 1 in g7** (both 3-D here and 1-D in the nn23 lane): a non-finite rate rejects the attempt immediately (before any test that compares it), and the carried p (crate_p) and m (_q_meas) are updated only from finite values. Bit-identical to the current g7 whenever all rates are finite — prove with a test. Applies to every NaN-unsafe guard on the scheme path listed in the audit (rhem3.py:1498, 1561, 1592/1634).
3. **The net is fed the same q it was trained on**, at every pass, including k = 0 and k > 0 (fixes audit defects 2 and 3): the runtime q_in is computed by the same function/formula that writes the training record's `rate` (one code path, L004/L009); state the formula in strict notation. Training records and runtime must agree bit-for-bit on a test trace.

## v2 (2026-10-28, later) — clarifications, supersede ruling 3's wording
- **3′. In-loop training ≡ online deployment** (Sanaa: "as long as the in-loop training and online deployment everything is the same it's all good"). One function computes q_in; the scheme feeds it to the net AND writes it into the record; the trainer reads that field (`q_in`), never `rate`. Pass-0 training q is therefore the runtime value max(min(1, m), 1e-3), not min(1, p). Applies to out-of-loop records too (they store the would-be-fed value).
- **3″. 1-D parity (port rule "exactly the 1-D g7", spec v4 §1):** after a net pass the q fed to the net is min(1, σ_k), as in 1-D (HOI rhem3.py:733, 779) — not the uncapped σ_k. Runtime and record both use the capped value. After a no-net pass: qφ_k uncapped (as 1-D).
- **Placeholder at k = 0** is defined by the value actually fed: a pass-0 record is a placeholder iff m has never been measured in the run (fed value = the 1e-3 default), not "p still the seed".
- Tests must assert bit-equality of EVERY net input channel and the output scale (not only q), and exercise a trace with gate 0.2 that has both gate-on and gate-off passes, including "net on after a gate-off pass".

## v3 (2026-10-28, evening) — Sanaa's final pass-0 ruling; supersedes the pass-0 parts of v2 (3′ and the placeholder line)
- **Pass-0 q = min(1, p)** (p = crate_p), matching the 1-D default `pass0_q=train`: one function `g7_q_in(k, p, …)` feeds the net, writes the record's q_in, and is used by the loader and trainer. k ≥ 1 unchanged from v2 3″: min(1, σ_k) after a net pass, qφ_k uncapped after a no-net pass. Gate (m) and stop rule unchanged.
- **Placeholder at k = 0** = p still its 1.0 seed (no real pass-1 rate measured yet in the run). Job 1 records: the loader recomputes q_in = min(1, p_fixed) by replay (p_fixed from real pass-1 rates only); undecidable rows are not trained.
- Implemented per LOG.md §27.

## v4 (2026-10-28, night) — Sanaa: in-loop training is WARM-STARTED
- train_loop (picard, newton) initialises from that variant's train_oof best checkpoint (cost; no fresh-init in-loop run). Supersedes spec v4 §1c "in-loop training from a FRESH init". Parent model + sha recorded in the in-loop manifest; refuse without it.

- **v4b (28 Oct, night):** warm-stage recipe lr = 2e-3/3, 60 epochs, StepLR ×0.3 every 20, patience 40, batch 32 (supervisor recommendation, Sanaa may override). Gate (Sanaa): if the warm in-loop best val ≥ the parent's epoch-0 val on the same in-loop val set, immediately train a fresh-init in-loop model (full recipe: lr 2e-3, 120 epochs) in the same stage; keep both, select the passing one, record the reason. As implemented (LOG §29): the fresh model is selected whenever warm fails (Sanaa 28 Oct, v4c: if fresh is also not below the parent, select the lower-val of warm and fresh and record 'both_worse_than_parent' with all three values; no extra training); a non-finite warm or parent val stops the stage (supervisor: fail loudly, no fallback).

## Also fix (Job 2 only, low)
- Constant-channel normaliser computed on exactly the trained population (audit 5).
- Trainer band table: include q ≥ 1 or label the exclusion (audit 6).
- Report trainable records per run (not placeholder, has target) next to drawn (audit 7).
- Label fixes (audit 4) in NEW records only; Job 1's existing records are read through the loader, never rewritten.

## Rules
- Code in the worktree `C:\Users\mouza\AppData\Local\Temp\g7p` on branch g7port-3d (new commits on top of 48ad6384). Opus writes; own tests + TWO independent fresh-context reviewers (one on the diff vs this spec, one re-deriving the q-consistency and NaN behaviour from code alone); disagreements STOP. Laptop tests tiny only. No ORCD access, no deploy, no submission. No deletions, no destructive git, no Claude co-author. Plain-text formulas in reports (no LaTeX). Incident entry in LOG.md for defect 1.
- Handoff: a summary for the supervisor with the diff list (file:line), test output, reviewer verdicts, and the Job 2 dry-run plan to run AFTER Job 1 finishes.

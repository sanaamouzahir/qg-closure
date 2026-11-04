# 3-D NN1 (learned starting iterate) and NN3 (learned error estimate) under the g7 port — spec

**Version 1 — 2026-10-28, night.** Supervisor, at Sanaa's instruction. Binding. Agents don't edit it; questions/deviations go to `experiments/S5_3d/g7port/LOG.md` (new section) and to the supervisor.

## 0. Order (Sanaa, 28 Oct)
"Start preparing NN1 and NN3 training codes (out and in loop) and test them. We'll deploy them once NN2 is done."
- CODE + TESTS ONLY. Nothing deployed, nothing submitted. Deployment after Job 2 (NN2) finishes.
- Base: worktree `C:\Users\mouza\AppData\Local\Temp\g7p`, branch `g7port-3d`, HEAD 68cf7a11 (NN2 Job 2 code). New code must not change NN2's Job 2 behaviour or any file Job 2 sha-gates; prove it (stamps unchanged, or a separate job script with its own stamps).

## 1. What the nets are (current code, verify)
- **NN1**: u^0 = u_R + s·g(x, c); target (u* − u_R)/s; loss mean log ρ², ρ = ‖u^0 − u*‖_w / ‖u_R − u*‖_w; 37 field channels + 4 FiLM constants; net P1 'nn1d7' sep (ml3d/nn12.py, nn12_train.py, models3d.py; rhem3 pred='nn1' path :1201-1241, :1422, :1460-1493).
- **NN3**: e = e_bound·10^min(0, ŷ); 9 scalar features (features3d.py:188-206); target log10(e_sharp/e_bound); MLP 9→16→16→1 tanh (warm_start_and_learned_estimate/code/wle.py).

## 2. Requirements
1. **Same conventions as NN2's Job 2 wherever they apply** (rulings of 28 Oct): g7 rules + NaN guard; one input-builder code path shared by data writer, trainer and scheme (record = fed value = trainer input, bit-for-bit test); placeholders/pass-0 per the NN2 rulings where relevant; out of loop first, then in loop; in-loop training WARM-STARTED from the variant's out-of-loop net (lr/3, E/2 epochs, StepLR at the same relative points) with the fallback gate (worse than parent → fresh in the same stage; both worse → keep the lower-val, record it); weights sha / parent sha / resume tied to parent; normaliser on the trained population; per-run drawn vs trainable counts.
2. **Data.** Determine from Job 1's actual record layout (data.py) whether Job 1 already stores what NN1 needs (u_R, u_Q, u_n, u_{n−1}, u_{n−2}, f history, u*) and what NN3 needs (the 9 features at each step, e_sharp, e_bound). Note: Job 1 deletes its spool/ctx after the draw. If not stored, design the minimum extra data generation (reusing Job 1's case/design/rung plan, g7 + NaN guard, base scheme with NO nets for the out-of-loop data), stratified like NN2 (thirds, n_dt). State GPU-h/disk estimates. Never invent data that the scheme did not produce.
3. **In loop.** Mirror the 1-D nn23 chronology: NN3 in-loop lane with N3_out in the loop (est='ml'); NN1 in-loop lane with NN1_out as the predictor (pred='nn1'); then a JOINT lane with the final NN2 (from Job 2), NN1 and NN3 all in the loop, and a joint warm stage — propose the job split (as few GPU jobs as possible; each gated, resumable, one job at a time) and state it as a proposal for Sanaa.
4. **Validation**: a-priori tables per (split, case, dt, pass/step) never pooled-only: NN1 = ρ distribution and pass count saved; NN3 = rms of (ŷ − y), fraction ŷ < y (under-estimate, the dangerous side), per case × dt.
5. **Tests (laptop, tiny 4³ toys, no sims)**: input/record/trainer bit-identity; NaN safety (NaN/inf guarded with isfinite, L016); warm start bit-equality + refusal without parent + fallback gate branches; resume; out-of-loop → in-loop order enforced; 3-D → 1-D reduction where a 1-D counterpart exists.
6. **Triple check**: own tests + TWO fresh-context reviewers (diff vs this spec; independent re-derivation of data/target/feature paths); disagreements STOP.
7. Slurm scripts prepared (mit_preemptable L40S, `--exclude=node3006`, self-requeue, sha stamps, no heredocs, dry-run mode), NOT submitted.

## 3. Rules
No ORCD access by the coders (a Sonnet may read small files from ORCD only if the lead needs a fact; ≤1 call / 30 min, orcdw socket). No deletions, no destructive git, no Claude co-author, no commits until handoff (a Sonnet commits). Plain-text formulas in reports.

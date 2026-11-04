# Night campaign: NN2 + halves cheaper than ARK3 in 3-D — spec

**Version 1 — 2026-11-04 (night).** Supervisor, from Sanaa's order: "find a way to get this NN in halves cheaper than
ARK3. There's surely a lot of changes that can be done to get the same success as we had in 1D. The lane works all
night on building the plan and preparing all the codes. Full campaign runs as ONE job only." Binding.

## Facts to build on (read the files; don't re-derive)
- Results so far:
  - experiments/S5_3d/halves_fd_relstop/RESULTS_hfr_20261103.md (job 27818706: arms 1–4);
  - DIAG_error_floor_20261103.md and floor_checks/01–08 (the error floor);
  - job 27843588 (floor fix + order demo, running), output ~/…/halves_fd_relstop/run_hff on ORCD.
- At equal error ARK3 is about 2.75–3× cheaper on KH. Those are the only exact matches, with the start ramp excluded from our cost.
- Arms 1–2 were 3–12× more expensive.
- At large Δt the order-5 step is almost never kept: 100 % fallback. The pieces settle at the size where Picard contracts (0.004–0.010), so the error is flat in Δt.
- E⁻¹ is 66–71 % of cost; pieces are about 71 of 75 actions per step at large Δt (EINV_BREAKDOWN_20261103).
- With tight stops and small Δt (no fallback), the error reaches 1.3e-10 (TGV) and 1.1e-9 (KH) over window 400. The observed order is about 2 at small Δt, rising to 4–4.5 at Δt/h_RK3 12.5–25. Neither θ nor the start causes the order-2 part; it is intrinsic, so far unexplained.
- ARK3 is order 3, with error ≈ 1.15·Δt³ on TGV in the job's units. It fails at N ≤ 66 (KH) and N ≤ 50 (TGV) over window 2000. Its most accurate stored run is about 5e-8.
- Cost convention, final: counts × L40S unit prices; feature build excluded; bookkeeping excluded; refresh counted once; START RAMP EXCLUDED from the headline (its own column); rejected attempts paid. Equal error = exact integer search (N*, N*−1 measured), no interpolation.

## Goal
At least one high-q / CFL ≳ 1 cell family (KH and TGV 64³, the six-case scope) where NN2 + halves is cheaper than ARK3 at EXACT equal error, all steps completed, both norms reported. Then as many cells as possible.

## Levers to evaluate (each gets a cost-impact estimate from existing counts BEFORE any code)
1. **Low-error regime.** Order 5 vs order 3: where does our cost at fixed error beat ARK3's as ε shrinks (the 1-D mechanism)? Use the A1/A2 rows. It needs new ARK3 runs down to 1e-9–1e-10 (now allowed inside this campaign job).
2. **Fewer fallbacks.** Make the full order-5 step converge at larger Δt:
   - NN2 trained on high-q states;
   - Anderson acceleration (4 of 8 cells, but a 19× error on one: fix it);
   - Newton–Krylov for the full step (the old NK scheme beat RK3 in some cases: find why);
   - a better predictor;
   - fewer slow passes before falling back.
3. **Cheaper E⁻¹:**
   - an FFT / spectral exact solve if the operator allows it (periodic boxes; check whether the conductivity is constant or variable);
   - a better preconditioner, fewer V-cycles;
   - complex-shift recycling;
   - mixed precision;
   - fewer actions per pass.
4. **Cheaper pieces:**
   - pieces at the order-5 member, or larger pieces;
   - the arm-P net trained on piece data (job 27794414);
   - piece warm start from the attempt.
5. **The order-2 part:** find its cause (the member's order from arm D of 27843588; W-form / L-lag; the net). Fixing it lowers the cost at fixed error everywhere.
6. Anything from the 1-D success that 3-D lacks. Compare the configurations: 1-D rules, nets, rungs, Δt range, cost split.

## Deliverables by morning
- experiments/S5_3d/beat_ark3_night/PLAN.md: the ranked levers, with estimated gain, evidence, risk, GPU-h, and the arms (one change each plus a combined arm), pre-registered acceptance.
- The code for every arm, tests (static + tiny CPU-only toys only if laptop memory allows; never more than one python process at a time), a fresh-context review, commit, deploy to s5_trees/<commit>, and a login-node dry run.
- ONE Slurm job for the whole campaign (mit_preemptable, L40S, requeue + resume, --exclude=node3006, BatchMode ssh only). It includes the ARK3 exact equal-error searches it needs.
- SUBMIT rule: submit when ready AND ≤ 2 of our jobs (27794414 and 27843588 are running now). Wait for a slot; never exceed 2. Use the results of 27843588 (arm D, the order) in the design if they arrive in time.

## Rules
Opus for code and judgement, Sonnet only for ORCD fetch / launch. Worktrees in the session scratchpad off afd2d2dc (the floor-fix commit). No destructive git; path-limited commits; no Claude lines; push without force. mseas untouched. No laptop sims beyond tiny toys. Record everything: per (case, Δt) tables, never pooled; plain Unicode; no codenames on plots. Log decisions in experiments/S5_3d/beat_ark3_night/LOG.md.

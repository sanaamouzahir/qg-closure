# 3-D costing code that measures cost the way 1-D does — spec

**Version 1 — 2026-10-30.** Supervisor, at Sanaa's instruction. Binding. Agents do not edit it; questions and deviations go to the supervisor (and a note in the code folder's LOG).

## 0. Order (Sanaa, 30 Oct)
"While these runs are running, the 3D lane needs to prepare a costing code / update the existing costing code that mimics the way we measure our cost in 1D (both 1D and plain Picard), as well as the competitors in the reference schemes folder (I think it has rk3, ark3 and others)."

## 1. Methods to cost, per (case, Δt)
1. Picard + NN2 (net in the loop). Weights: the currently pinned 3-D nets (Picard net sha 58901b3c…, Newton net sha 45d409bf…); the code must take a weights path so the in-loop retrained nets (still being produced by jobs 27285019 / 27286052) drop in later without code change.
2. Plain Picard (same scheme, no net).
3. Newton, exactly as the 3-D g7 scheme does it (state: full Jacobian? JVP/Krylov with how many JVPs? frozen/reused? — read the code). One-time per-step setup separately as c_N0.
4. Every competitor in the 3-D reference-schemes folder. Find the folder and list what is there (RK3, ARK3, others). For each: what it is, how it is stepped, what one step costs.
   - ARK3: an earlier ruling says "no ARK3 on ORCD". Build its costing path if the folder has it, but mark it NOT TO RUN on ORCD until the supervisor gets Sanaa's ruling; say so in the handoff.

## 2. Mimic 1-D exactly — reuse, never re-derive (L004/L009/L011)
- Find and read the 1-D cost machinery and copy its definitions, citing file:line:
  - HighOrderIntegration/HighOrderIntegration/ml/nn2_1d_cost_breakeven/ (breakeven_core.py incl. mean_min_max; its spec results/mseas_fetch_20261029/spec/COST_BREAKEVEN_1D_spec.md), laptop root C:/Users/mouza/Downloads/qg-closure/HighOrderIntegration_18oct_v2/HighOrderIntegration/.
  - The 1-D cost_breakdown / cost_vs_error / Cmeas / C_adj code and results/mseas_fetch_20261027/COST_AT_EQUAL_ERROR_fallback_cells.md.
- Find and read the EXISTING 3-D cost code first and UPDATE it rather than writing a parallel copy: experiments/S5_3d/cost_at_matched_accuracy/, experiments/cost_step_count_run_stats/ (E2 cost inventory), and any cost code under the g7 3-D package (ml3d/g7/…). State what was kept, what was changed, why.
- Conventions (binding rulings):
  - Cost = f count per cell (FD-equivalent f optional) + plain measured wall. Both units, always.
  - NN feature builds EXCLUDED from cost; the net forward COUNTED; the excluded amount shown only in its own explicit column.
  - Rejected / fallback sub-steps are part of the cost (they are paid).
  - Absolute Δt everywhere (never M = Δt/h_RK3) in tables and plots.
  - Wall: state device, warm-up, repeats, JIT/compile excluded and shown separately; mean with min/max, the 1-D way.
- Quantities, as in 1-D:
  - per-pass costs c_P, c_PN (= c_P + net forward; feature build separate), c_N, c_N0, and per-step cost for each competitor;
  - error at iteration k = ‖u_k − u*‖ (true error, the only true quantity), plus the secant stop quantities the scheme uses;
  - cost at equal error per (case, Δt) for all methods, competitors included (error vs a reference solution: say which reference and its own error level);
  - cumulative cost vs iteration number C(k), k_conv per method, and the break-even iteration k* (Newton vs Picard + NN2), table BREAKEVEN_3D.md as in 1-D: exists yes/no.
  - Consistency check before any verdict (L003): C(k_conv) from the curves equals the table; f and wall rank the same way or the discrepancy is stated.

## 3. Cases
- The 3-D scope: H1, Q1a, HOT, TGV, KHr, SLABprm at 64³, UPWIND5, plus the NN2 families used by the in-loop jobs. Priority = high-q cells (Sanaa only cares about high-q). Report per (case, Δt), never pooled.
- List the (case, Δt) cells with their q (q_exact where available) in the handoff, and say which are high-q.

## 4. Outputs (when it is later run)
- Plots PNG only, raw units, Δt not h, captions in CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian' wherever imshow is used, no internal code names on canvases.
- Folder convention: <what>/<campaign>/<sub>; one folder per arm.

## 5. Where it lives, how it is built
- 3-D code is on branch g7port-3d (deployed commit 3f9ffb32). NEVER touch the existing worktree …/scratchpad/wt or the junctions C:/Users/mouza/AppData/Local/Temp/g7p and g7pj. Make your OWN new git worktree in the scratchpad (a new path, e.g. …/scratchpad/wt_cost3d) off 3f9ffb32 on a new branch; no destructive git; path-limited commits by explicit file paths; no Claude co-author / "Generated with Claude Code" anywhere; push OK, never force-push.
- Opus writes the code with tests; then one fresh-context reviewer (did not write it) on the diff vs this spec; fix findings; log the review.
- Laptop tests: tiny toys only, no simulations. Test against the REAL modules (fetch the real ORCD-only modules read-only if needed — stubs have failed before). Tests: cumulative-cost identity, break-even finder (exists / not / exactly equal), unit consistency f vs wall, feature-build exclusion, NaN safety (L016: reduce over finite entries only), competitor per-step cost accounting. Delete all test artefacts right after use and list them.
- ORCD: read-only during this task (existing WSL socket only: `MSYS_NO_PATHCONV=1 timeout … wsl.exe -e bash -c "ssh -o ConnectTimeout=20 orcdw '…'"`, never a fresh login, no compute on login nodes). Do NOT submit anything: two lane jobs are running and the account has a 5-job cap.
- Prepare, but do not submit: one packed Slurm job (all cases and methods in one job, GPU, `--exclude=node3006`, GPU-hour estimate), plus a CPU smoke variant on one tiny case; deploy plan (new tree under /home/sanaamz/s5_trees/<commit>/ with sha stamp of every deployed file, L017). The supervisor decides when.

## 6. Handoff
Method list (incl. competitors found, ARK3 status), cost definitions with file:line of the reused 1-D and 3-D code, what existing 3-D cost code was updated, (case, Δt) cell list with q, test output, reviewer verdict, commit sha + branch, job script path + estimate, deleted-artefact list. Plain English, plain Unicode formulas, no LaTeX.

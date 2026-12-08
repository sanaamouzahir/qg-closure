# 3-D ARK3 (IMEX RK3, heat Jacobian implicit) as the cost comparator, one job — spec

**Version 2 — 2026-11-01 (adds part C, §1b).** **Version 1 — 2026-11-01.** Supervisor, at Sanaa's instruction ("RK3 is not a good comparator at cost; a better comparator is IMEX RK3 with the heat Jacobian computed implicitly … that way it can run at bigger Δt and we can compare"; she confirmed ARK3 may run on ORCD). Binding. Agents do not edit it.

## 0. Background
- experiments/S5_3d/fallback_study/EXPLAIN_fallback_and_imex_20261101.md (Part 2: inventory; integrators/baseline/ark3.py = ARS(3,4,3), heat Jacobian frozen at u_n, 3 real shifted solves on the same MG-GMRES heat solve as our scheme; ran on ORCD 25–26 Oct at M 5–10).
- Full-T results: experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/ (RESULTS_NOTE, md/TABLES_PICARD_NN2_RK3_20261101.md, csv/FULLT_3D_ALLFIELDS.csv).
- High-q costing: experiments/S5_3d/cost_like_1d/run_highq/.
- c3d.py gates ARK3 behind --allow-ark3 + C3D_ARK3_RULED=1 (c3d.py:38/142 at e358c11c): set both; log that Sanaa lifted the gate on 1 Nov.

## 1. Two parts, one job
A. **Full-T ARK3 ladders** on the 5 full-T cases (strong heater, weak heater, hot bump, KH, TGV at 64³, UPWIND5, no slab), same start states, same T, same references and error norms as job 27564772 (reuse ft3d code, commit 42aed9cf, never re-implement). Δt ladder: from 1 × h_RK3 up to the largest Picard Δt of each case and beyond until ARK3 fails or its error exceeds the largest Picard error — so that EVERY Picard and Picard + NN2 error level in the full-T table has an ARK3 run bracketing it. State the ladder per case. Stability over the WHOLE run (finiteness guard; flag blow-up time; flag order breakdown as marginal).
B. **Per-step ARK3 on the 8 high-q cells** (KH 7.669e-3, 9.586e-3, 1.180e-2, 1.534e-2; TGV 1.020e-2, 1.255e-2, 1.632e-2, 2.040e-2), same states and steps as job 27483236 (reuse c3d.py), so cost at equal error vs plain Picard, Picard + NN2 (both from 27483236), NN2-in-sub-steps (fallback study run_fb) and RK3.
Also an RK3 stability probe at 2.5, 3, 4, 6 × h_RK3 on the strong heater, weak heater and hot bump (marched over the whole window), to turn the full-T "bound only" RK3 entries into real numbers or confirm the limit.

## 1b. Version 2 addition (1 Nov, Sanaa): part C — "halves" fallback with NN2
Sanaa: "when a step gets rejected with the NN, simply halve the Δt (no Δt/4, Δt/16 etc.), and solve with NN in Δt/2 then the other Δt/2."
Evidence (experiments/S5_3d/fallback_study/run_fb/md/SUBSTEP_HALF_DETAIL_20261101.md): the net acts almost only in the Δt/2 sub-step (pass-1 rate ≤ 0.132 in the smaller ones, gate shut); with the net, KH 1.534e-2's Δt/2 solve converges without halving in 5 of 7 steps (4–7 passes vs plain 11.4 and always halved); TGV 2.040e-2 Δt/2 passes 16.0 → 4.4. Sub-steps are 58–80 % of the net arm's step cost.
- New switch `fallback_schedule` = "ramp" (default, today's Δt·(1/16, 1/16, 1/8, 1/4, 1/2)) | "halves" (Δt/2 then Δt/2, both from the start of their half). The existing nested halving on a failed piece is unchanged (a failed half → two quarters, depth ≤ 4). Use 6e6a7660's `substep_net` for the net inside sub-steps. With both switches off, results must be byte-identical to e358c11c (test).
- Arms on the SAME 8 high-q cells and steps as job 27483236 (replay from its recorded states, as the fallback study did): (1) ramp, no net in sub-steps; (2) ramp + net in sub-steps; (3) halves, no net in sub-steps; (4) halves + net in sub-steps. The full-step attempt uses NN2 66884ca4 in all four (as picard_nn2). Plain Picard (no net anywhere) with ramp and with halves as references.
- Record per step and per sub-step piece: size, passes, per-pass rate, net calls (and which passes), failed → halved (depth), cost of each piece (f-eq + wall — add per-piece ledger entries; they were "not recorded" before), error at the end of each piece AND at step end vs the reference.
- Report per cell: cost ÷ plain-ramp at equal error (interpolate on each arm's own error ladder if needed; otherwise state cost at its own error with the error ratio beside it), fraction of halves that fail, and the same against ARK3 and RK3.
- This is a g7 fallback-schedule change proposed by Sanaa: default stays "ramp"; label the arms clearly.

## 2. Reporting (record everything)
- One row per (case, Δt, method): Δt, Δt/h_RK3, acoustic CFL, error at T (both norms), error vs time summary, f-eq, raw f, shifted solves / Krylov vectors, wall median/min/max, stable/marginal/unstable over the window.
- Equal-error tables: Picard + NN2 ÷ ARK3, plain Picard ÷ ARK3, ARK3 ÷ RK3, by log-log interpolation between measured runs only; outside the measured range write "ARK3 not run at an error this large" (never extrapolate). Per (case, Δt), never pooled only. f-eq and wall both.
- An all-columns csv; fields not recorded listed. PNG plots: cost vs error per case with all methods (PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, no internal code names).

## 3. Rules
- Opus coder; new worktree in the session scratchpad (wt_ark3cmp) off the right base, new branch ark3-comparator-3d-20261101. NEVER touch scratchpad/wt, wt_cost3d / c3dj, g7p / g7pj, wt_nn1u / n1uj, wt_fullT3d, wt_fbstudy, wt_cond3d, wt_n2rt, wt_pack. No destructive git; path-limited commits; no Claude co-author / "Generated with Claude Code" lines; push ok, no force-push.
- Tests: tiny toys, real modules, NaN-safe, plus a FRESH-PROCESS stage test (each stage in its own interpreter with JAX_ENABLE_X64 unset, as the job runs — the 1 Nov cond3d incident rule).
- Fresh-context Opus reviewer on the diff vs this spec; fix; log; INCIDENT_LOG entry if anything is fixed.
- ONE Slurm job, --exclude=node3006, mit_preemptable, requeue + resume, self-requeue before 24 h. Deploy /home/sanaamz/s5_trees/<commit>/ with sha stamp (L017); dry run on the login node only. The coder never submits; the Sonnet launcher submits from the orders-file queue (≤ 2 of our jobs running).
- Plain Unicode md, no LaTeX.

## 4. Handoff
Ladders per case, tests (incl. fresh-process), reviewer verdict, commit, tree, exact sbatch line, dry-run output, GPU-h / wall / memory estimate.

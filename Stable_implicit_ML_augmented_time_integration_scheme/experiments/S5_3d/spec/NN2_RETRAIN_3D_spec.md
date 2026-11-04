# 3-D NN2 retrain where decisions happen (warm start, in- and out-of-loop data), one job — spec

**Version 1 — 2026-11-01.** Supervisor. Sanaa approved the 11-item plan "as recommended" and: "3D lane submits its job (out and in loop)". Binding. Agents do not edit it; questions/deviations go to the supervisor + a LOG note in the code folder.

## 0. Background (read first)
- experiments/S5_3d/nn2_improve_3d/REPORT_20261101.md — where NN2's gain is lost (EV on deciding passes; training stops at pass 6; first-pass EV 0.11–0.46; break-even needs EV 0.74–0.86).
- experiments/S5_3d/cost_like_1d/run_highq/RESULTS_NOTE_highq_20261101.md and SCOPE_NN2_in_fallback_20261101.md.
- Code: ml3d/g7/{train,features,models,data,validate}.py and rhem3.py at e358c11c (branch cost3d-like-1d); the in-loop retrain that produced 66884ca4 (job 27409097; find its commit via git log).
- Notation: d_k = Φ(u_k) − u_k; c_k = net correction; D_k = d_k + c_k; q_k = ‖D_k‖/‖D_(k−1)‖; q_exact is the only true quantity; e_k = ‖u_k − u*‖ vs the Newton root.

## 1. The 11 decided elements
1. **Warm start** from the in-loop NN2 /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab/weights.pkl, sha256 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab (verify at start, STOP on mismatch). New input channels get zero-initialised weights, so at step 0 every arm reproduces 66884ca4 exactly — assert this on a batch (output difference = 0) before training.
2. **Cells for new data:** KH and TGV 64³ (UPWIND5, no slab), Δt rungs extended out to ~1.6e-2 (KH) and ~2.1e-2 (TGV), covering the 8 high-q costing cells' Δt. Keep the existing training set (incl. HOT) in the pool so the net does not forget it. Conduction-sweep cells NOT included.
3. **Passes and records:** passes 0–20 (not 0–6). BOTH in-loop records (Picard + current NN2 66884ca4 in the loop) AND out-of-loop records (plain Picard). Keep rejected first attempts. No fallback sub-step passes.
4. **Arms, one change at a time:** A = new data only (same inputs, loss, size). B = A + new inputs (previous applied update D_(k−1), per-field scale ratios, a progress channel). C = B + loss weighted toward pass 0 and q ≥ 0.9. Each its own folder.
5. **Net size unchanged** (inputs before capacity).
6. **Split:** whole trajectories per split; held-out (case, Δt) cells (name them, include at least one high-q KH and one high-q TGV cell); never per-sample splits.
7. **Validation:** EV per (case, Δt, pass, q band), in the loop, plus true per-pass contraction ρ_k = e_(k+1)/e_k vs the Newton root; also the old validation set (no regression on HOT) — table per cell, never pooled only.
8. **Costing:** the same 8 high-q cells (KH 7.669e-3, 9.586e-3, 1.180e-2, 1.534e-2; TGV 1.020e-2, 1.255e-2, 1.632e-2, 2.040e-2), same start states and steps as job 27483236, cost at equal error vs plain Picard, Newton and RK3 — reuse 27483236's measured plain/Newton/RK3 tables (same states, same steps), measure only the new arms (light mode as the old picard_net arm). f-eq + plain wall, feature build excluded, net forward counted.
9. **Pre-registered rules:** STOP B and C if A's late-pass (k > 6) EV is not better than 66884ca4's on the held-out cells. ACCEPT an arm if cost < plain Picard in ≥ 4 of 8 cells with error ≤ 1.5× plain.
10. **Classical Anderson acceleration (no net)** as one cheap costing arm on the same 8 cells (state depth m and mixing; under g7 safeguards; flag as a non-ML comparator).
11. **Budget:** ~13–19 GPU-h, ONE job, L40S, preemptable with requeue + stage resume, 24 h limit (self-requeue before limit like nn1u_job.slurm). If the estimate exceeds 22 h, trim (drop arm C first) and log it.

## 2. Rules
- New worktree in the session scratchpad (wt_n2rt) off the right base, new branch n2-retrain-3d-20261101. NEVER touch scratchpad/wt, wt_cost3d / c3dj, g7p / g7pj, wt_nn1u / n1uj, wt_fullT3d, wt_fbstudy, wt_cond3d. No destructive git; path-limited commits; no Claude co-author / "Generated with Claude Code" lines; push ok, no force-push.
- Reuse, never re-implement (L004/L009/L011): data builder, trainer, validator, costing driver from the existing code; in-loop data via the existing in-loop collection path.
- Float64 where the existing pipeline uses it; finiteness guard (L018); NaN-safe metrics (L016).
- Opus coder: code + tests (tiny toys, real modules). Fresh-context Opus reviewer on the diff vs this spec; fix; log.
- Deploy /home/sanaamz/s5_trees/<commit>/ with sha stamp of every file (L017; payloads in .py, never heredocs). Dry run on the login node only. --exclude=node3006. The coder never submits; a Sonnet launcher submits from the orders-file queue (2-job cap).
- Plots: PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian', no internal code names on canvases. Plain Unicode md, no LaTeX.

## 3. Handoff
Held-out cells, data counts per (case, Δt, pass band, in/out-of-loop), the step-0 equality assert output, tests, reviewer verdict, commit + branch, tree, exact sbatch line, dry-run output, GPU-h / wall / memory estimate, Anderson settings.

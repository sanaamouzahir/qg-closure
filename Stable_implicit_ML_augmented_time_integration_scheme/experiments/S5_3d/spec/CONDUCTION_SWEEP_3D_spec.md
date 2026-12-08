# 3-D conduction sweep: does stiffer conduction let the implicit step beat RK3 on KH / TGV? One job — spec

**Version 1 — 2026-11-01.** Supervisor, from the where-we-beat-RK3 lane and Sanaa's instruction ("maybe we just have to add more conduction"; lanes may launch, at most 2 jobs at a time, one job per lane). Binding. Agents do not edit it.

## 0. Why
- We never beat RK3 in wall time on a case that is not only heat-stiff. KH and TGV 64³ are already conduction-limited (κ₀T³), but RK3's step is only 4.2× (KH) to 8.2× (TGV) below the acoustic step.
- Cost rule: R = P / (1.5·M), M = Δt/h_RK3, P = our priced f-eq per step, RK3 priced at 2·h_RK3. P is set by the acoustic CFL (Picard contracts up to CFL ≈ 0.6: ~8 passes on KH, P ≈ 100; ~18 on TGV, P ≈ 200), so a win needs M ≳ 60 (KH), ≳ 130 (TGV). The rule separates all past wins and losses within 1.5×; it is fitted on the same runs, so this job is its real test.

## 1. Cells
- KH and TGV at 64³, UPWIND5, no slab, each from its existing initial condition with ONLY κ₀ changed: κ₀ × F, F ∈ {1, 4, 16}.
  - KH κ₀ = 3e-3, 1.2e-2, 4.8e-2 (layer Péclet 0.035, 0.009, 0.002; NN2 trained on 0.01–0.3).
  - TGV κ₀ = 0.05, 0.2, 0.8 (Péclet 0.20, 0.05, 0.012; NN2 range 0.05–1).
  - Mark F = 16 (and KH F = 4) OUT of the NN2 training distribution on every table and caption.
- Spin up each to t₀ = 0.3, then the measured window; reference RK3 at h/4 (state its own error level).
- Δt ladder (absolute): KH 1.8e-3, 2.9e-3, 4.3e-3, 5.8e-3; TGV 2.75e-3, 4.4e-3, 6.6e-3, 8.8e-3 (acoustic CFL ≈ 0.25–0.8). Report Δt/h_RK3 per (case, F, Δt), computed from the actual h_RK3 of each F.
- State the physical regime honestly in the report: higher κ₀ only lowers thermal Péclet (Prandtl already ≤ 1e-3); KH becomes shear roll-up with a weaker density contrast.

## 2. Arms
Plain Picard (g7 rules + NaN guard, warm start OFF); Picard + in-loop NN2 (sha 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab, verify at start, STOP on mismatch); Newton (F = 1 and 4, two smallest Δt only); RK3 at 1, 1.25, 1.5, 2, 2.5 × h_RK3 marched over the whole window (stability over the window, not one Δt). ARK3 not run on ORCD.
- Comparator caveat to state in the report: once conduction is stiff, super-time-stepping (RKL2, Meyer–Balsara–Aslam 2014: ~s² × the explicit diffusion step from s stages) is the fair explicit comparator, not plain RK3. Do NOT implement it; give an analytic RKL2 cost estimate per cell (stages needed for the conduction limit at each Δt, × cost per stage) beside the RK3 numbers, clearly labelled as an estimate.

## 3. Pre-registered rule
Win = wall ratio < 1 at equal error on ≥ 2 Δt of one F. If F = 16 fails with plain Picard, the conduction lever is closed for this solver. Report per (case, F, Δt), never pooled only; f-eq and plain wall both; feature build excluded, net forward counted.

## 4. Build and run
- Reuse, never re-implement: the cost machinery of branch cost3d-like-1d (commit e358c11c) and the case builders of the existing 3-D campaigns. New worktree in the session scratchpad (e.g. wt_cond3d) off e358c11c, new branch. NEVER touch scratchpad/wt, wt_cost3d / c3dj, g7p/g7pj, wt_nn1u / n1uj, wt_fullT3d, wt_fbstudy.
- Opus coder: code + tests (tiny toys, real modules, NaN safe, L018 finiteness guard). Fresh-context Opus reviewer on the diff vs this spec; fix; log.
- ONE Slurm job, --exclude=node3006, preemptable with requeue + resume, ~6.5–7 L40S-h (trim: drop TGV F = 16 or Newton if > 8 h). Deploy /home/sanaamz/s5_trees/<commit>/ with sha stamp of every file (L017); dry run on the login node only. No sbatch by the coder.
- Plots: PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian', no internal code names on canvases. Plain Unicode md, no LaTeX. No Claude co-author / "Generated with Claude Code" lines; path-limited commits; push ok, no force-push.

## 5. Handoff
Cells with actual h_RK3 and Δt/h_RK3, tests output, reviewer verdict, commit + branch, tree path, exact sbatch line, dry-run output, GPU-h / wall / memory estimate.

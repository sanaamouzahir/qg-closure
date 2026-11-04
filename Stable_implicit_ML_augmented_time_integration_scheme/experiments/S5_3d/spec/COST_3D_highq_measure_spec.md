# 3-D cost at equal error on the high-q cells, one job — spec

**Version 1 — 2026-10-31.** Supervisor, at Sanaa's instruction ("yes so long as it's one job"). Binding. Agents do not edit it; questions and deviations go to the supervisor and a LOG note in the code folder.

## 0. Why
Job 27386074 (c3d_reuse, commit 0d9076d3, branch cost-3d-like-1d) measured only 2 steps of ONE cell (KHr 64³, Δt 7.669e-3). On both, Picard's attempt 0 was rejected (rate > 1) and the step went to sub-step fallback; the report then gave Picard and Picard + NN2 cost "n/a" and break-even "undefined". The rest was a recost of 1032 old runs with no error column. We still have no cost at equal error per (case, Δt).
Results: experiments/S5_3d/cost_like_1d/run_reuse/ (md/cost_breakeven_3d_like_1d/*.md, log/c3d_reuse.27386074.log).

## 1. Methods, per (case, Δt)
1. Plain Picard (g7 rules, no net), charged for its stop cost.
2. Picard + NN2 in the loop, NEW weights: /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab/weights.pkl, sha256 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab (verify at job start, STOP on mismatch). Optionally also the old out-of-loop Picard net (sha 58901b3c…) as a second NN arm if cheap; say which.
3. Newton exactly as the g7 3-D scheme does it (c_N0 separate).
4. RK3 at its own stable step (the reference competitor); ARK3 NOT run (no ARK3 on ORCD).

## 2. Cells
- 3-D scope WITHOUT slab: H1, Q1a, HOT, TGV, KHr at 64³, UPWIND5.
- High-q cells by the existing 3-D NN1 rule (Sanaa ruling 30 Oct): q > 1 (rate > 1 rejections in ≥ 10 % of a cell's steps) OR design CFL > 1. List every selected (case, Δt) with its q statistic and CFL in the plan before submitting. Steps right after a fallback are kept and tagged.
- Enough steps per cell for a meaningful cost (state how many and why; not 2).

## 3. Fallback steps are costs, not "n/a" (fix)
- A step whose attempt 0 is rejected and then completes by sub-step fallback has a finite paid cost (rejected attempt + all sub-steps) and a finite error at its end. Cost at equal error, C(k), k_conv and break-even must use the COMPLETED step as paid. "n/a" only for a step that never completes; count those per (case, Δt).
- Report per (case, Δt): fraction of steps with fallback, their cost share.

## 4. Check before running (from c3d_reuse)
- picard_net and newton_net arms gave byte-identical paid cost (163 / 304 f, 16 / 25 n_f) on both steps. Determine from the code whether that is correct (both arms run identical Picard passes until the rate > 1 rejection) or a wiring error (arm flag ignored). State file:line. Fix if a bug.
- The ZLASCL "parameter number 4 illegal value" LAPACK warning (4×, after the KHr measures; diagnosed 30 Oct in experiments/S5_3d/g7port/job1_results/DIAG_20261030_gateA_zlascl_Bnamespace.md): confirm it does not touch any cost or error number.

## 5. Conventions (binding, as COST_3D_like_1D_spec.md §2)
f count per cell + plain measured wall (device, warm-up, repeats, compile excluded and shown separately; mean with min/max); NN feature builds EXCLUDED, net forward COUNTED, excluded amount in its own column; rejected / fallback paid; absolute Δt everywhere. Error = ‖u − u_ref‖ vs a stated reference with its own error level. Consistency check before any verdict: C(k_conv) from curves = table; f and wall rank the same or the difference is stated. Report per (case, Δt), never pooled only. PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian', no internal names on canvases.

## 6. Build and run
- Extend the existing costing code (branch cost-3d-like-1d, commit 0d9076d3; worktree …/scratchpad/wt_cost3d, junction c3dj). Never touch …/scratchpad/wt or the g7p/g7pj junctions. Path-limited commits, no destructive git, no Claude co-author / "Generated with Claude Code" lines; push OK, no force-push.
- Opus coder writes code + tests (tiny toys, real modules, NaN safe; delete own test artefacts under %TEMP%/claude/ and list them). Then a fresh-context Opus reviewer on the diff vs this spec; fix findings; log.
- ONE Slurm job: all cells, all methods, then the report and plots. GPU, --exclude=node3006, GPU-hour and wall estimate, memory estimate. Deploy as a new tree /home/sanaamz/s5_trees/<commit>/ with sha stamp of every deployed file (L017). Dry run on the login node only (no compute).
- The NN1 job 27409146 is running; the account cap is 5. Submission is done by a Sonnet launcher after the supervisor says go, never by the coder.

## 7. Handoff
Cell list with q and CFL, steps per cell, the identical-arms finding, the fallback-cost fix (file:line), tests output, reviewer verdict, commit + branch, tree path, job script, dry-run output, GPU-h / wall / memory estimate. Plain English, plain Unicode, no LaTeX.

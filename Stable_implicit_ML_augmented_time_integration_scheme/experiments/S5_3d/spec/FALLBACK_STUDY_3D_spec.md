# 3-D fallback study: NN2 inside the fallback + the e_prev cascade, one job — spec

**Version 1 — 2026-11-01.** Supervisor, at Sanaa's instruction ("1 lane for this cheap test … one lane for this … pack as much as possible in one job"). Binding. Agents do not edit it; questions and deviations go to the supervisor and a LOG note in the code folder.

## 0. Background (read first)
- experiments/S5_3d/cost_like_1d/run_highq/RESULTS_NOTE_highq_20261101.md (high-q costing, job 27483236)
- experiments/S5_3d/cost_like_1d/run_highq/SCOPE_NN2_in_fallback_20261101.md (fallback anatomy, headroom table, implementation sketch)
- Code: branch cost3d-like-1d, commit e358c11c (rhem3.py fallback 838–1018, e_prev reset 899, net call 1601/1662; c3d.py ARMS 99–103, make_scheme 447–452).

## 1. Two questions, two separate switches (one change at a time)
A. **NN2 inside the fallback sub-steps.** Switch `substep_net`, default "off". In `_onestep_1d_solve`, call the existing NN2 correction on passes k > 0 with rate > pass gate 0.2; stop/rate tested on the applied update as g7 does; non-finite correction → c = 0 for that pass, counted. All other g7 sub-step rules unchanged. Net = new in-loop NN2, sha 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab (verify at job start, STOP on mismatch).
B. **The e_prev cascade.** Hypothesis: after a fallback e_prev = None (rhem3.py:899), the next step is a strict first-step attempt, is rejected again, and falls back again — so fallback repeats on every step.
   - **First, with NO GPU (from the stored items/sub-step records of job 27483236):** is the attempt-0 rejection after a fallback caused by the missing history (the first-step strictness), or by rate > 1 itself (q_map > 1 means Picard diverges at that Δt regardless)? Per cell: q_map, rejection reason recorded, rate at rejection. If rejections are rate > 1 in a cell, B cannot help there — say so per cell.
   - Only if the data leave B open in some cells: switch `keep_eprev_after_fallback`, default "off" (carry the last sub-step's e_prev, or an e_prev rebuilt from the completed step — state which and why, file:line). Plain g7 stays the baseline.
   - Also measure, per cell, the cost share of rejected first attempts (7–65 % of plain cost) and what a "skip attempt 0 when the previous step fell back" rule would save — report as an estimate only; do NOT build that rule (it is a g7 rule change needing Sanaa).

## 2. Cells and arms
- Cells: the 3 slow-sub-step cells KH 64³ Δt 1.180e-2, KH 1.534e-2, TGV 2.040e-2, plus KH 9.586e-3 as a control. Same start states and same steps as job 27483236 (reuse its march/state files; resume logic).
- Arms (ablation, each its own folder): plain Picard; Picard + NN2 (as before); + A; + B (if built); + A + B. Each reported per (case, Δt): paid cost (f-eq + plain wall), error vs the same reference, passes per step and per sub-step, fallback fraction, rejection count and reason.
- Cost at equal error vs plain Picard, Newton and RK3 from the 27483236 tables (reuse, never re-implement).

## 3. Rules
- New worktree in the scratchpad (e.g. …/scratchpad/wt_fbstudy) off e358c11c, new branch. NEVER touch …/scratchpad/wt, wt_cost3d / c3dj, g7p/g7pj, wt_nn1u / n1uj, wt_fullT3d. No destructive git, path-limited commits, no Claude co-author / "Generated with Claude Code" lines; push OK, no force-push.
- Opus coder: code + tests (tiny toys, real modules, NaN safe; switches off ⇒ byte-identical results to e358c11c on a toy). Fresh-context Opus reviewer on the diff vs this spec; fix; log.
- ONE Slurm job (all cells, all arms, report, plots), --exclude=node3006, mit_preemptable with requeue, resume on requeue. Deploy as /home/sanaamz/s5_trees/<commit>/ with sha stamp of every file (L017); dry run on the login node only. GPU-h / wall / memory estimate (scope note: ~1.2–2.5 GPU-h).
- Nobody but the Sonnet launcher submits, and only via the orders-file queue (2-job cap).
- Plots: PNG only, raw units, Δt not h, CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian', no internal code names on canvases. Plain Unicode in all md, no LaTeX.

## 4. Handoff
The §1B no-GPU finding per cell, design decisions with file:line, tests output, reviewer verdict, commit + branch, tree path, job script, dry-run output, estimate.

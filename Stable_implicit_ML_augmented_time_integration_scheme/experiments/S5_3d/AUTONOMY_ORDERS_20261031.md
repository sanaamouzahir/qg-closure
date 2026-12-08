# 3-D lane autonomy — 31 Oct 2026 (Sanaa away)

Sanaa: "I am going to step away so that lane needs to work autonomously. But no more than 2 jobs at a time."

## Hard limits
- At most 2 ORCD jobs (running + pending) at any time, all ours.
- Standing rules unchanged: existing WSL socket only, --exclude=node3006, no compute on login nodes, no scancel by agents, mseas untouched, no deletes, ≤ 4 laptop agents.

## Jobs
1. 27409146 nn1u_job — 3-D NN1 without slab (running).
2. 27483236 c3d_highq — high-q per-step costing, 8 KH/TGV cells, warm start OFF (pending at submit).
3. Full-T + group-meeting plots (one job, ~4 GPU-h): submitted ONLY when one of 1/2 has left the queue and its code is reviewed, deployed and dry-run.

### Full-T job READY (commit 42aed9cf, deployed, dry run rc 0, 47 sha checks ok)
Submit ONCE when fewer than 2 of our jobs are in squeue:
```
mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/log
cd $HOME/s5_trees/42aed9cf/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fullT_group_meeting_plots_3d && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/42aed9cf/Stable_implicit_ML_augmented_time_integration_scheme ft3d.slurm
```
Before submitting, check squeue for an existing ft3d job (never submit twice). ~3 GPU-h.

## UPDATE 1 Nov 2026 (Sanaa away again; "launch at most 2 jobs at a time")
- 27483236 c3d_highq FINISHED (fetched, analysed: run_highq/RESULTS_NOTE_highq_20261101.md).
- Full-T IS SUBMITTED as 27564772 — never submit it again.
- Our jobs now: 27409146 nn1u_job + 27564772 fullT3d. Cap 2 still binding.
- Four lanes (specs in experiments/S5_3d/spec/):
  1. FALLBACK_STUDY_3D_spec.md — NN2 in fallback sub-steps + e_prev cascade, ONE job (coder lane).
  2. WHERE_WE_BEAT_RK3_nonheating_spec.md — read-only; proposes one job.
  3. NN2_IMPROVE_3D_spec.md — read-only; proposes one job.
- JOB QUEUE (submit in this order, one at a time, only when < 2 of ours in squeue, only entries marked READY with an exact sbatch line written here by the supervisor):
  - Q1 fallback study — **READY** (arm A only: NN2 inside fallback sub-steps; B closed without GPU — every after-fallback rejection is rate > 1). Commit 6e6a7660, tree s5_trees/6e6a7660, dry run rc 0, 43 gates, reviewed. ~1 GPU-h, 8 h limit. Before submitting, check squeue/sacct for an existing fbs job (never submit twice). Sbatch:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fallback_study/run_fb/log && cd /home/sanaamz/s5_trees/6e6a7660/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fallback_study && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/6e6a7660/Stable_implicit_ML_augmented_time_integration_scheme fbs.slurm
    ```
  - NN1 27409146 CANCELLED by Sanaa 1 Nov 15:14.
  - Q2 conduction sweep — **SUBMITTED as 27576175 (1 Nov ~15:15). NEVER submit again.** Our jobs now: 27564772 fullT3d + 27576175 cond3d. On start: check node ≠ node3006, sha gates ok, first 40 log lines. Was: **READY** (commit 91a15c41, tree s5_trees/91a15c41, dry run rc 0, reviewed; KH ladder 1.5625e-3/2.5e-3/3.75e-3/5.0e-3 at CFL 0.25–0.8 approved by supervisor). Before submitting, check squeue/sacct for an existing cond3d job (never submit twice). Sbatch:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/conduction_sweep/run_20261101/log && cd /home/sanaamz/s5_trees/91a15c41/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/conduction_sweep && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/91a15c41/Stable_implicit_ML_augmented_time_integration_scheme cond3d.slurm
    ```
  - Q3 NN2 retrain, in- and out-of-loop data, warm start 66884ca4, + Anderson arm (spec/NN2_RETRAIN_3D_spec.md, ~13–19 GPU-h) — APPROVED by Sanaa 1 Nov; NOT READY (being built).
  - Sanaa 1 Nov: NN1 job 27409146 may be killed (she runs scancel herself; agents never do).
  - Q3 is now **READY** (commit 1191d67f, tree s5_trees/1191d67f, dry run rc 0, 45 gates, reviewed; arms A,B + Anderson; arm C off; ~20.4 GPU-h, self-requeue). Submit AFTER Q1 (Q1 first at the next free slot, then Q3 at the following one). Before submitting, check squeue/sacct for an existing n2rt job (never submit twice). Sbatch:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_3d/run_20261101/log && cd /home/sanaamz/s5_trees/1191d67f/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_3d && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/1191d67f/Stable_implicit_ML_augmented_time_integration_scheme n2rt.slurm
    ```
  - NOTE (supervisor, 1 Nov): RK3 priced at 2·h_RK3 in 27483236 may be unstable over a window (cond3d: unstable from 1.5·h_RK3). RK3 ratios in any report that reuses those tables are provisional; acceptance rules vs plain Picard are unaffected.
  - Order: Q1 then Q3, one per free slot.
  - cond3d 27576175 CANCELLED by Sanaa ~16:45 (dtype bug in Picard/NN2 cells; fix in progress). Do NOT resubmit it on its own.
  - **Q9 NN3 g7 confirmation — BUILT, HELD for Sanaa's go** (commit 40201c38, tree s5_trees/40201c38, dry run passes; ~3 GPU-h). Sbatch:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn3_g7_confirm/run_n3g/log && cd /home/sanaamz/s5_trees/40201c38/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn3_g7_confirm && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/40201c38/Stable_implicit_ML_augmented_time_integration_scheme n3g.slurm
    ```
  - Standing (3 Nov): every agent ssh to ORCD uses -o BatchMode=yes (an agent's call fell back to a fresh login on 3 Nov; refused at auth).
  - **Q8 SUBMITTED as 27794414 (n2p), 3 Nov. NEVER submit again.**
  - **Q10 halves full runs with all changes (spec/HALVES_FD_RELSTOP_spec.md + 3 Nov additions; arms 3 = NN2 66884ca4 + all changes, 4 = arm-A net 14ac168d + all changes; arms 1–2 reused) — Sanaa 3 Nov: launch AS SOON AS built + tested + reviewed + deployed + dry-run passes (no further approval needed); ≤ 2 of ours (27794414 + this). The supervisor sends Sanaa the old → new equation list at launch.**
    - **SUBMITTED 3 Nov ~17:45: job 27818706 (hfr3d), commit 3160b723, tree ~/s5_trees/3160b723, mit_preemptable, 12 h, requeue, --exclude=node3006.** Laptop tests (4)–(6) were skipped by Sanaa's decision (logged); the login-node dry run passed. Rulings: piece floor 1e-9, identity error tolerance relative 1e-10 with exact counts. Log: run_hfr/log/hfr3d.27818706.log. Ended ~21:20 3 Nov; the identity check passed 4/4 bit-equal.
  - **Q11 (Sanaa 3 Nov ~21:25): error-floor fix + rerun, AUTONOMOUS.** Errors at T are flat at 2e-8..1e-7 vs Δt (not order 5). A diagnosis agent will name the floor (reference / start-phase 1e-7 stop / iteration stop / order-4 pieces), writing experiments/S5_3d/halves_fd_relstop/DIAG_error_floor_20261103.md. Whatever the conclusion and fix, the 3-D lane re-prepares the job (fix, tests, review, deploy, dry run) and SUBMITS it without further approval; ≤ 2 of ours; --exclude=node3006; BatchMode. Report the fix as old → new to Sanaa at launch.
    - **SUBMITTED 3 Nov late: job 27843588 (hff3d), commit afd2d2dc, tree ~/s5_trees/afd2d2dc, branch halves-floorfix-20261103.** Arms B, C, A1, A2, A3, D, plus the e_ref bug fix. Output run_hff/; report md/FLOORFIX_ORDER.md. About 5–8 GPU-h. Diagnosis: halves_fd_relstop/DIAG_error_floor_20261103.md + floor_checks/01–08.
  - **Q12 NIGHT 4 Nov (Sanaa): make NN2 + halves cheaper than ARK3.** Spec: spec/BEAT_ARK3_NIGHT_20261104_spec.md. Folder: experiments/S5_3d/beat_ark3_night/. Research R1–R4 (1-D vs 3-D, cheaper E⁻¹, low-error crossover, fewer fallbacks) → a lead builds PLAN + code + ONE campaign job → submit when ≤ 2 of ours. Costs exclude the start ramp (headline) and show it in its own column. Also: recompute 27818706/27843588 tables with the start excluded.
    - **Launch rule (Sanaa, 4 Nov ~00:15):** the night campaign is submitted as ONE job as soon as floor-fix 27843588 has FINISHED (its slot), and the build is deployed + dry-run. Not before 27843588 ends.
    - **SUBMITTED 4 Nov 01:22: job 27859760 (bn.slurm), commit 2e3e65c6, tree ~/s5_trees/2e3e65c6, output beat_ark3_night/run_bn.** About 8.7 GPU-h, limit 11:55. Plan: beat_ark3_night/PLAN.md (4 open decisions for Sanaa in §6). Order-2 cause identified as stiff order reduction of the rational weights (Prothero–Robinson toy: order 5.0 at λ = −1, 3.0 at λ = −1e4); the fix = new uniformly accurate weights (out of tonight's scope).
  - **Q13 (Sanaa 4 Nov): g10 LOCKED + full-run comparison.** Spec: spec/G10_LOCK_AND_FULLRUN_spec.md. **SUBMITTED job 27911326 (g10_3d), commit a6355ac9, tree ~/s5_trees/a6355ac9, branch g10-fullrun-20261104.** 4 arms under g10 (nets 66884ca4, 14ac168d, 97f70692 piece-data; plain), KH 8 + TGV 7 rungs at window 2000; identity gate, then the arms, then ARK3 cold + warm exact searches in both norms, then the report. Log: g10_fullrun/run_g10/log/g10_3d.27911326.log. About 3–4.5 GPU-h.
  - Q8 APPROVED by Sanaa 3 Nov (as listed: D stop kept, (a) pooled 90 % / min 10, (b) KH ΔU1.2, (c) B/B+P not trained, (d) pieces+coverage bundled). Submit now.**
  - **Q8 piece data + arm P — BUILT, HELD** (commit 63288978, tree s5_trees/63288978, dry run passes with expected STOPs for 27703749's missing outputs). Submit ONLY after 27703749 has ended AND Sanaa has answered decisions (a)–(d) in the hand-back; ≤ 2 of ours:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_piecedata_3d/run_20261103/log && cd /home/sanaamz/s5_trees/63288978/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_piecedata_3d && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/63288978/Stable_implicit_ML_augmented_time_integration_scheme n2p.slurm
    ```
  - **Q7 SUBMITTED as 27728303 (hfa3d), 2 Nov ~21:30. NEVER submit again.** Our jobs: 27703749 n2rt + 27728303 hfa3d (cap full). On start: node ≠ node3006, sha gates, base_dir assert, reference bit-exact check, first stage. 27632634 and 27590366 have ENDED (known; results fetched).
  - Was: **Q7 READY (FINAL) — commit d65444c6, tree s5_trees/d65444c6, dry run rc 0, 52 gates, main-chain gate PASS, import walk PASS. SUPERSEDES the 7d011ec2 line below.** Submit ONCE if no hfa job exists and ≤ 1 other of ours in squeue:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fullT_vs_ark3/run_hfa/log && cd /home/sanaamz/s5_trees/d65444c6/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fullT_vs_ark3 && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/d65444c6/Stable_implicit_ML_augmented_time_integration_scheme hfa.slurm
    ```
  - (superseded) Q7 READY (commit 7d011ec2, tree s5_trees/7d011ec2, dry run rc 0, 49 gates). Submit ONCE after 27632634 has left squeue (Sanaa cancels it) and no hfa job exists:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fullT_vs_ark3/run_hfa/log && cd /home/sanaamz/s5_trees/7d011ec2/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fullT_vs_ark3 && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/7d011ec2/Stable_implicit_ML_augmented_time_integration_scheme hfa.slurm
    ```
  - Q7 was: **halves full-run vs ARK3 (spec/HALVES_FULLT_VS_ARK3_spec.md v1.4, ~2.5 GPU-h) — being built.** Sanaa 2 Nov: when it is deployed + dry-run, 27632634 (a3c3d) is to be cancelled (BY SANAA — agents never scancel) and Q7 submitted in its place. If 27632634 has already ended, submit Q7 directly (still ≤ 2 of ours).
  - **Q6 SUBMITTED as 27703749 (n2rt), 2 Nov 16:33, node4308. NEVER submit again.** Our jobs: 27632634 a3c3d + 27703749 n2rt (cap full). Log …/nn2_retrain_3d/run_20261101/log/n2rt.27703749.log.
  - Was: **Q6 NN2 retrain v2 (halves) READY** (commit 203d8e32, tree s5_trees/203d8e32, dry run rc 0, 51 gates; in-loop data ON). Submit ONCE (check no n2rt job in squeue):
    ```
    cd /home/sanaamz/s5_trees/203d8e32/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_3d && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/203d8e32/Stable_implicit_ML_augmented_time_integration_scheme n2rt.slurm
    ```
  - **Q5 SUBMITTED as 27632634 (a3c3d), 2 Nov 00:37, node4402. NEVER submit again.** Our jobs: 27590366 pack3d + 27632634 a3c3d (cap full). Watch both hourly; log ~/…/experiments/S5_3d/ark3_comparator/run_ark3cmp/log/a3c3d.27632634.log.
  - Was: **Q5 ARK3 comparator (C → A → B) READY** (commit cf983b31, tree s5_trees/cf983b31, dry run rc 0, 50 gates + net). Submit ONCE (check no a3c job exists):
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/ark3_comparator/run_ark3cmp/log && cd /home/sanaamz/s5_trees/cf983b31/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/ark3_comparator && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/cf983b31/Stable_implicit_ML_augmented_time_integration_scheme a3c.slurm
    ```
  - **Q4 PACK SUBMITTED as 27590366 (pack3d), 1 Nov. NEVER submit again.** Full-T 27564772 has left the queue (fetch + summarize its results).
  - Was: **Q4 PACK READY** (commit b3cde573, tree s5_trees/b3cde573, dry run rc 0, 132 gates; parts fbs 6e6a7660 → cond3d be4a87c1 → n2rt 1191d67f). Submit ONCE when < 2 of ours in squeue and no pack job exists:
    ```
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/pack_fbs_n2rt/run_20261101/log && cd /home/sanaamz/s5_trees/b3cde573/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/pack_fbs_n2rt && sbatch pack.slurm
    ```
  - **1 Nov, later (Sanaa): pack THREE independent parts into one job: fallback study → conduction sweep (fixed tree) → NN2 retrain; a failure in one never stops the others.**
  - **SUPERSEDED 1 Nov (Sanaa): Q1 and Q3 are packed into ONE job (wrapper being built, pack_fbs_n2rt). Do NOT submit Q1 or Q3 separately.** The packed job will be listed here as Q4 READY with its sbatch line when built.
- The heartbeat never submits anything not listed READY here.

## Loop (hourly heartbeat)
- squeue/sacct; on start of 27483236 confirm warm start OFF from its log.
- On any job end: fetch results (text/png only), per (case, Δt) tables, consistency checks (L003), write a short results note in that job's folder.
- On a failure: diagnose; a fix ≤ the job's own size may be resubmitted once, within the 2-job cap; log it.
- mseas: NN3 table-fix qsub was not run by Sanaa; nothing to do there.

## Q14 (5 Nov 2026, status at Sanaa's sign-off)
- g10 full run 27911326 COMPLETED rc 0 (4 h 24 min). Identity PASS on both cases; report g10_fullrun/run_g10/md/G10_FULLRUN.md. No arm beats ARK3 in any (case, Δt) cell (best 1.56× ARK3, plain Picard, TGV Δt/h_RK3 30.8); the fallback-piece floor persists under g10.
- Long fine-Δt RK3 run 27934483 COMPLETED rc 0. KH 801 frames to t 16.9, TGV 501 frames to t 11.4; plots in long_rk3_flow/run_lrf/; frames (12 GB) stay on ORCD pool.
- ORCD queue empty. No job queued: next 3-D step (small-Δt order-2 cause vs fallback piece size) awaits Sanaa.
- ORCD socket incident: agents use ~/.claude/orcd_safe.sh only.

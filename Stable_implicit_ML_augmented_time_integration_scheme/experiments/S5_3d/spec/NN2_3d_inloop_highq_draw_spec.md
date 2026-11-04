# 3-D NN2 in-loop data: more high-q records — spec

**Version 1 — 2026-10-29, afternoon.** Supervisor, at Sanaa's instruction. Binding. Agents don't edit it; questions go to `experiments/S5_3d/g7port/LOG.md` (new section) and to the supervisor.

## 0. Order (Sanaa, 29 Oct)
"The in-loop Picard NN2 uses more of the q > 1 and q > 0.1 data than it currently uses." Trigger: the out-of-loop Picard band table (val, n = 425): explained 0.19 (q 0.01–0.1, n 38), 0.51 (0.1–0.4, n 156), 0.66 (0.4–1, n 201), 0.29 (q ≥ 1, n 30). Read as data starvation at high q.

## 1. Constraints (hard)
- Job 2 (ORCD 27206406) is RUNNING and sha-gates `ml3d/g7/data.py`, `train.py`, `g7port_stages.sh` and more (job/g7port_job2_train.slurm). NOTHING is deployed while it runs. Any change ships only via a planned stop-at-a-stage-boundary + redeploy + resubmit that Sanaa approves.
- Already-finished stages (data_oof, train_oof_picard, and train_oof_newton if done by then) must NOT be redone or invalidated. Determine from the code exactly what a resubmitted Job 2 with new pins does at each finished stage (ok-mark re-gate; do record/model metas carry a code hash that the gate compares?). If a code change would invalidate finished stages, say so and STOP.
- Out-of-loop records (Job 1) are never rewritten. Same NaN guard, g7 rules, q_in single code path, placeholder rule as now.
- Disk: the current loop plan is 192 runs; at ~1.1 GB per run at 18 records that is ~210 GB. State the pool quota/free space (ask the supervisor for a fact if needed; no ORCD access by the coder) and the disk of every option.

## 2. What to design (CODE + TESTS ONLY, nothing deployed)
Option A (supervisor recommendation, no extra disk): the in-loop draw keeps PER_RUN = 18 per run and the time-third stratification, but WITHIN each third draws from candidates with q ≥ 0.1 first, with half of each third's quota reserved for q ≥ 1 candidates when they exist; shortfalls fall back to the next band, then to the rest (so a run with no high-q passes is drawn exactly as today). State which q the draw uses: it must be a quantity known at draw time (the record's secant qφ_k / q_unc, NOT q_exact — u* is computed after the draw); say that in names and the report.
Option B (more data, more disk): PER_RUN_LOOP = 36 with the extra 18 drawn by the Option-A rule. Disk and Newton-solve cost stated.
Option C (trainer only, no new data): oversample/upweight q ≥ 0.1 and q ≥ 1 records in train_loop. State plainly that this adds no information.
For each: the exact rule, the expected band counts (estimate from Job 1's candidate q distribution — the steps/candidates traces and report_*.json q per third; laptop copies under experiments/S5_3d/g7port/job1_results/), the disk, the GPU cost, what changes in which file, and which sha pins change.
Implement Option A behind a flag (default = today's draw, bit-identical — prove with a test), applied ONLY to the '_loop' splits, Picard AND Newton variants alike unless the supervisor says otherwise. Report per (split, family, rung) drawn counts per band in the run report.

## 3. Tests + review
Laptop, tiny: default draw bit-identical to today on a recorded candidate list; Option-A draw on synthetic candidate lists (all-low-q run = today; mixed; all q ≥ 1); generator chaining unchanged for the default; per-band counts in the report. Two fresh-context reviewers (diff vs this spec; independent re-derivation of the draw and the stage-resume behaviour). Disagreements STOP.

## 4. Handoff
Summary for the supervisor: the stage-resume analysis (can Job 2 be stopped after train_oof_newton and resubmitted with new pins without redoing anything?), Options A/B/C table, diff (file:line), test output, reviewer verdicts, new sha pins, and the exact stop/redeploy/resubmit sequence + its timing relative to Job 2 (data_loop_picard must not have started).

## v2 (2026-10-29, ~15:00) — Sanaa's ruling; SUPERSEDES Options A/B/C of section 2
- **The in-loop draw quota (Sanaa):** of each run's in-loop records, at most 15 % with q < 0.4, 35 % with 0.4 ≤ q < 1, and 50 % with q ≥ 1. If the run has too few q ≥ 1 candidates to fill its 50 %, the shortfall goes to 0.4 ≤ q < 1 next (then, only if still short, to q < 0.4 — supervisor's reading; flag it in the handback). Same time-third spreading as the out-of-loop draw (6 per third at PER_RUN = 18; apply the band quota inside each third, shortfalls redistributed by the same rule). q = the record's secant known at draw time (qφ_k uncapped, q_unc), never q_exact; say so in names and reports. Rounding of 15/35/50 % of 6 per third: propose an exact integer rule (e.g. per run 18 → 3 / 6 / 9, distributed across thirds) and state it.
- **Applies to the '_loop' splits ONLY.** The out-of-loop draw (Job 1's records) is unchanged and never rewritten. Open point for Sanaa (state it, do not decide): train_loop trains on train ∪ train_loop, so the in-loop TRAINING mix is not 15/35/50 overall unless the out-of-loop records are also subsampled; report the expected overall band mix of the in-loop training set under the rule.
- **Job split (Sanaa):** two NEW GPU job scripts, each sha-gated, resumable, self-requeueing, `--exclude=node3006`, dry-run mode, no heredocs:
  - Job 2N (Newton): resume train_oof_newton from its saved per-epoch state (no restart from epoch 0; prove from code that the resume is accepted under the new pins — the fit config / data sha must match) → val_oof_newton → data_loop_newton (NEW draw rule) → train_loop_newton (warm-start recipe + fallback gate as now) → val_loop_newton.
  - Job 2P (Picard): val_oof_picard (if not done) → data_loop_picard (NEW draw rule) → train_loop_picard (warm start from the finished out-of-loop Picard net, same recipe/gate) → val_loop_picard. Must not retrain the finished out-of-loop Picard net.
  - Both read the existing status marks; finished stages are re-gated, never redone. Both must be safe to run at the same time (no shared output file written by both; separate logs; the records/_chain.json generator chain for '_loop' — make the two variants' chains independent or prove the shared chain is safe under concurrency).
- **Sequencing (Sanaa):** Job 2 keeps running (Newton out of loop iterating) until BOTH new jobs are coded, tested, reviewed and dry-run-ready. Only then: kill Job 2 at its next epoch checkpoint, redeploy, submit Job 2N and Job 2P. If data_loop_picard would start in Job 2 before the code is ready, report the timing to the supervisor at once.

## v3 (2026-10-29, ~15:30) — Sanaa's rulings
- **Which q the in-loop draw bands use:** a pass is in the q ≥ 1 priority band if EITHER secant is ≥ 1: qφ_k = ‖d_k‖/‖d_{k−1}‖ (plain Φ, uncapped) OR q_k = ‖D_k‖/‖D_{k−1}‖ (with the net correction). Supervisor's reading, applied to every band edge: band by q_band = max(qφ_k, q_k), each from finite values only (a non-finite secant → the pass is divergent → q ≥ 1 band; a missing secant (pass 0) → the other one alone; both missing → the lowest band, counted). State this in names ('q_band = max(qphi_unc, q_D)') and reports. Out of loop the two coincide (no net), so nothing changes there.
- **Quota confirmed** on the '_loop' records only; the in-loop training set (train ∪ train_loop) is diluted — accepted. All other sampling conventions unchanged (PER_RUN 18, kmax 6, time thirds, three-step candidates only, rejected/divergent kept, placeholder rule, chained generator).
- **Lanes:** (1) the draw-rule agent builds ONLY the draw code now (data.py + tests + §36 interface in LOG.md); (2) a Picard agent builds Job 2P on top of §36; (3) a Newton agent builds Job 2N (resume out-of-loop Newton → val → in-loop Newton data → train → val, ONE job) on top of §36. Lanes 2 and 3 never edit data.py / train.py / g7port_stages.sh.

## 5. Rules
No ORCD/mseas access by the coder. No deletions, no destructive git, no Claude co-author, no commits (a Sonnet commits after review). Worktree `C:\Users\mouza\AppData\Local\Temp\g7p` (long paths: junction `...\Temp\g7pj`), branch g7port-3d. Plain-text formulas.

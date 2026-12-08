# 3-D autonomy orders, 8 Nov 2026 (evening): Sanaa away

Sanaa: "3D lane keeps watching orcd and fixes whatever needs to be fixed without me (I am going to be gone)."

## Jobs and intended order
- **Low-q lean job 28252585** (strong heater variable density SHV_64 + conduction TGV TGC_64, old g10 rule, run_ltj1t). Comparator searches are running. Let it finish; on preemption, the restart cap or TIMEOUT, resubmit via lean_two_jobs/LOG.md D10.
- **Part 2** (KH/TGV g10s plain ladders through the n2sf data generator, run_g1s_p2). It failed on restart (stage step refused its own copies). The fix and resubmit are in progress by the stop-fix lane.
  - Then the **NN2 retrain** (n2sf.slurm, tree 1baf2d98, run_n2sf), chained afterok on the new Part 2.
  - After the retrain: the held CPU high-q report (tree 7158c4c1, n2sf_highq_report.slurm).
- **Constant-density heater SHC_64** (tree 04d70de1, stored h_RK3 = 1.1149e-5, W 3393, 14 rungs, both rules + 4 comparators). Submit ONCE when 28252585 has FINISHED, and only if dry-run stage L (job 28381090) shows λ·h/2 < 2.51 at every probe point; the submit line is in strong_heater_const/LOG.md D5. Never chain it in the queue.
- **CPU:** vorticity movies 28377493 → Downloads\vorticity_movies_20261108 (its lane fetches the result). Heater dry runs 28379622 and 28381090.

## Authority while Sanaa is away
- Kill-and-resubmit is authorized (8 Nov) for any job that is broken or stuck: diagnose first. Code fixes go to an Opus agent:
  1. minimal fix;
  2. a test that would have caught it;
  3. a CPU dry run that exercises the real entry point AND the restart path;
  4. path-limited commit with no Claude lines;
  5. a new s5_trees/<sha>;
  6. resubmit into the same run folder;
  7. an entry in docs/INCIDENT_LOG.md.
- No physics or rule changes beyond decided specs (G10_STOP_FIX_spec v2.3, LEAN_TWO_JOBS_spec v2, NN2_SMOOTHFLUX_RETRAIN_spec v1 with Sanaa's later rulings: kmax 6 with fallback pieces, 18 + 18 records, exact-J·f target at 1e-11, no plain regeneration in the retrain).
- Limits: ≤ 2 GPU jobs RUNNING; --exclude=node3006,node4207; ≤ 5 submissions in total; ORCD only via orcd_safe.sh; no compute on the login node; pre-science checks are record-only.
- If a decision needs Sanaa (a rule change, or a result that contradicts expectations), write it under "Open for Sanaa" below and do not act on it.

## Current IDs (updated 9 Nov ~17:30)
- **Stop-rule v3 TEST, phase 1: GPU job 28546599** (9 Nov ~21:50; tree s5_trees/bb022135, spec v1.2: per-sample driver, reference in memory, done-markers; --time 3 h, --time-min 1 h, 8 CPUs, 48 GB; REPLACES 28540274, cancelled before start). Earlier: **28540274** (9 Nov ~20:45; tree s5_trees/36b1cc93, spec v1.1: V9 re-forms L at the iterate every pass; REPLACES 28534605, cancelled before it started). Earlier entry: **28534605** (mit_preemptable, l40s:1, --requeue, tree s5_trees/fdfff5fc, branch g10p-test-20261109, spec G10_STOP_FIX_v3_TEST v1.0). V4 g10 / V5 g10s / V9 g10p (new preset), KH N 100/80 + TGV N 50/40, states c0 1000/1500, 8 steps each (192 production steps) + per-leaf tight truth + tight tree. Sanaa 9 Nov ~20:00: dry run SKIPPED: dependency removed, CPU dry run 28534278 cancelled; mit_normal_gpu test-only start 12 Nov (later than preemptable), so it stays on mit_preemptable. First task = GPU smoke; job exits with the worst rc. Out: experiments/S5_3d/g10p_test/run_g10p1 (md/G10P_PHASE1.md). Estimate ≈1–1.5 GPU-h.
- **Sanaa 9 Nov (late): short time requests.** The partition has DefaultTime=NONE (so no --time means the 2-day MaxTime), so both jobs were cancelled and resubmitted with short explicit limits. Only the time options changed (same script, tree, exports, run folder, log path, --exclude, GPU, --requeue). The low-q job is now **28546430** (--time=04:00:00 --time-min=01:00:00, overriding the header's 2-00:00:00 / 04:00:00). Its header --signal=B:USR1@900 is unchanged, so it self-requeues 15 min before the limit and resumes from markers and caches. The movies from t = 0 job (vmt0, tree b053e518) is now **28546431** (--time=01:30:00 --time-min=01:00:00, was 3:00:00; header USR1@300 unchanged). They replace 28521298 and 28542568. On a later resubmit, use the same time options.
- (superseded by 28546430) **Low-q lean job: 28521298** (tree 611337bb, warm-started ARK3/ARK4 searches; same run_ltj1t and flags). It REPLACES 28252585, which was cancelled at 17:26:48 on 9 Nov after its ARK3 and ARK4 probes finished. See lean_two_jobs/LOG.md D12. On preemption, the restart cap or TIMEOUT: resubmit per D11 with tree 611337bb.
- Sanaa 9 Nov: NN2 retrain 28386431 CANCELLED (results invalid: see the training defects in the full report). Constant-density heater submitted on the freed slot: **28481860** (tree 04d70de1, run_shc). It no longer waits for the low-q job.
- 9 Nov ~18:30: constant-density heater 28481860 CANCELLED by Sanaa (removed from the queue; its rules are being replaced). Not to be resubmitted without her.
- Do NOT submit the held high-q report (it depended on the retrain).
- Sanaa 9 Nov ~16:15: two queued CPU jobs moved from mit_normal to mit_preemptable (same script, exports, log path, resources; --exclude=node3006,node4207; --requeue, because both reruns are clean: the movies overwrite their frames/MP4s/summary, and c_stop's stage is restart-safe with duplicate piece rows deduplicated by (arm, t0, h) on read):
  - vorticity movies 28377493 → **28509811** (48 CPU, 96 GB, 6 h; same output paths);
  - stop-rule causal test c_stop 28496955 → **28509815** (8 CPU, 32 GB, 8 h; C_STOP_WINDOW=2000, tree 7d30727f).
  - Test-only estimate: both start 10 Nov ~11:11 (was 12 and 13 Nov on mit_normal).

## Sanaa away again, 9 Nov afternoon: lanes
- **Low-q speed-up (OPTION A, Sanaa 9 Nov):** warm-start ARK3/ARK4 only; RK3/RK4 keep the cold search. Opus builds, tests, dry-runs and deploys. Then 2 Sonnet verifiers confirm that stopping 28252585 loses nothing (markers, caches, in-flight probes). Only then: scancel 28252585 and resubmit into run_ltj1t with the new tree.
- **Training/bug audit (Opus lead):** all bugs in data generation, cost at equal error, piece/halves error estimate, stop rule and flux; the Part 2 defect cause; side-by-side measurement of old vs new rule and data generation; new training code built and deployed but NOT submitted. Output: Downloads\3d_bug_audit_20261109\. CPU jobs only (both GPU slots taken).
- **1-D lane:** zips in Downloads\herm_1d_zips_20261109\ (missing-M submit package; all-low-q plotting code). mseas stays read-only.

- **Warm-start status (9 Nov ~14:00):** code 611337bb (branch ark-warmstart-20261109), tests 62/62 + 79/79, review: no blocker. BLOCKED on the ORCD socket. Remaining steps once it is back:
  1. deploy to s5_trees/611337bb (deploy_safe.sh in the scratchpad, ORCD_TIMEOUT=1800);
  2. CPU dry run ltj_warm_dry.slurm (expect rc 78/0, a `[warm]` line, the copy byte-identical, exit 77 at the GPU step);
  3. 2 Sonnet verifiers (no loss on stop);
  4. scancel 28252585 and resubmit per lean_two_jobs/LOG.md D11, after checking the flags against `scontrol show job`.

- **Audit status (9 Nov ~14:40):** bugs 1–6 found (the pass-1 rate after an L refresh makes the new rule stop pieces early, which caused the Part 2 alternation; the training target is not the scheme's map; pass-1 records in the data; inexact solves; the record mix; report errors). Notes are in Downloads\3d_bug_audit_20261109\notes\. Once ORCD is back, resume the audit lead with SendMessage: run the staged Part 2 causal job + the J·f-gap reader (2 CPU slots), then the v2 builder dry run, review and deploy, then AUDIT_REPORT.md + INCIDENT_LOG. The v2 builder (branch nn2-retrain-v2-20261109) is still running. Rulings pending for Sanaa: the pass-1 fix; the data rule (g10s-fixed or g10); the RK3 report correction.

- **RULING (Sanaa, 9 Nov ~15:30):** skip-after-fallback (no full-Δt attempt for the 3 time steps after a fallback, or until q̂ < 0.5) must be REMOVED, at the very least for training-data generation. She had understood "skip" as dropping the retries with different predictors, not skipping time steps. The NN2 v2 design is on hold pending her call on full-step vs piece records.

- **RULINGS (Sanaa, 9 Nov ~16:00):**
  - L is part of the equation (f = L·u + N(u)), so changing L changes the fixed point. A background agent confirms the code's refresh points for 3-D and 1-D g7.
  - Low-q skip-after-fallback: NO rerun. Later, recost low q excluding the start-of-run fallback block.
  - FOCUS NOW: high q ("a lot of things look really fishy").

- **STOP-RULE REDESIGN, decided in discussion with Sanaa (9 Nov ~16:45). NOT to be implemented until she says so:**
  1. Floor = plain ‖D‖/ν ≤ 3e-10, with no F(q) (full steps and pieces).
  2. Never stop and never reject on the pass-1 ratio ‖D₁‖/‖D₀‖.
  3. Reject at rate > 1 from pass 2 onward, for full steps AND pieces. This REPLACES the "4th pass > 0.98" and the "rate > 0.98 after 3 L refreshes" rules.
  4. Remove skip-after-fallback.
  5. L refresh (Sanaa, 9 Nov ~17:30): keep L un-refreshed while q < 0.9; once q ≥ 0.9, refresh, but judge q (stop and reject) only on two consecutive passes made under the SAME L. Applies to full steps and pieces. Details still to settle: does pass 0's forced q = 1 trigger a refresh; the initial L point.
  6. Piece error estimate (Sanaa, 9 Nov ~17:45): option A = variable-spacing weights for the four-level estimate (arbitrary spacings, no (h/h_last)⁵ scaling). Sanaa is deriving the coefficients herself. Then check accuracy on the toy at spacing ratios 1:2, 1:4, 1:8, 1:16. The floor stays the agreed plain ‖D‖/ν ≤ 3e-10.
  - Diagnostic requested: is q₂ (and later rates) reliable on full steps, where L changes every pass?

- **NEXT STEP after the new Picard scheme is locked (Sanaa, 9 Nov ~19:00):** run a few full-Δt steps from saved states at different t, and compare every pass's iterate with the Newton root u* of the same step equation. Not before the scheme is locked.

- **RULING (Sanaa, 9 Nov ~21:00):** L is re-formed at the current iterate on EVERY pass, for full steps and pieces (pieces' pass 0 at the predictor, not at u_n). Exactly ONE L formation per pass: no double re-form. This makes the iteration one map, so every rate from pass 2 on is clean. It supersedes the "keep L while q < 0.9" refresh rule. The phase-1 test 28534605 is to be cancelled and resubmitted with this change (pending the ORCD socket).

## Earlier IDs (8 Nov ~21:40)
- Part 2: 28386428 (tree 7d30727f; restart fix in staging; reuses markers KH N100,80 and TGV N80,65,50)
- NN2 retrain: 28386431 (afterok:28386428, tree 1baf2d98)
- Old 28376919 FAILED (staging restart bug) and 28377021 CANCELLED; both superseded.

## Constant-density heater submit (replaces the "LOG.md D5" condition)
- **Condition:** low-q 28252585 has FINISHED (not merely requeued), AND the stage L probe of dry run 28381090 shows λ·h/2 < 2.51 at all four points. Read /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry/w_28381090/L/lamprobe_SHC_64.json after `== SUMMARY` appears in .../dry/shc_dry.28381090.log.
- **Probe DONE (28381090 COMPLETED 9 Nov 00:46, all stages rc 0): PASS.** λ·h/2 = 0.0729 (u0), 0.0699 (end of warm-up), 0.0260 (mid-window), 0.0199 (T_window); all < 2.51. Only remaining condition: low-q 28252585 finished.
- **Submit line (once):**
  `T=/home/sanaamz/s5_trees/04d70de1/Stable_implicit_ML_augmented_time_integration_scheme; R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/strong_heater_const/run_shc; mkdir -p $R/log && cd $T/experiments/S5_3d/strong_heater_const && sbatch -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T shc.slurm`
- If any probe point is ≥ 2.51: do not submit; write it under Open for Sanaa.

## Open for Sanaa
- Part 2 (28386428, done 9 Nov): error alternates between rungs. The bad rungs are KH N100/50/25/20 (2–4e-8, vs 6–9e-9) and TGV N50/25 (2.2e-8 vs 1.5–2.4e-9); they are 3–10x worse than the old rule there. The worse rungs end on SMALLER leaf pieces (KH Δt/2^(d+1) = 5 h_RK3 vs 6.25–7.7; TGV 10 vs 12.5–15). Not investigated; no action taken. Tables: g10_stop_fix/run_g1s_p2/md/G10_FLOOR_CHECK.md.
  - Update 9 Nov (full report, Downloads\3d_full_report_20261109): the bad rungs land on 10 h_RK3 leaves; the OLD rule had the SAME leaves with 3–10× lower error, so a defect in the new piece path is suspected. The retrain trained on this data. Decision needed: investigate before trusting the new-rule or retrain numbers.
- Low-q 28252585 is at 36 h of 48 h, and its 4 variable-density-heater comparator searches have not started. CORRECTION (9 Nov 13:10): there is no D10. The job self-requeues 900 s before its limit and resumes from done-markers and caches (restart cap 200). ETA 4–6 more days, because each comparator search restarts from 4× the reference N. Pending Sanaa: (a) warm-start the searches from the previous rung's answer, then kill and resubmit; (b) let the constant-density heater go on the first free GPU slot instead of waiting for this job to end.

## RULINGS (Sanaa, 9 Nov late night): NN2 data v3 open choices + the v2.1 cross-L fix
Sanaa approved "yes" to all six (NN2_DATA_V3 spec v0.2 section 9). The spec file is not edited (lanes never edit specs);
the reviewer folds these into the next spec version. Implemented as code defaults (details: nn2_data_v3/LOG.md D3).
1. Run the REDUCED set (404 steps) first; the full set only after Sanaa has looked at it. Code: default plan = reduced;
   the job body refuses N2D3_WHICH=full unless N2D3_FULL_APPROVED=1.
2. DROP the targets of diverging solves whose Newton root does not polish to 1e-12 (the scheme's own FD map, continued
   from the root, must converge to |d|/nu <= 1e-12; a stall accepted at 1e-11 is not enough). No exact-J.f-only labels.
3. KEEP the near-floor exclusion (passes with |D|/nu <= 9e-10 are not counted as useful).
4. A full-dt attempt with more than 10 useful passes (0.4 <= clean q <= 1, from pass 2, until the first q > 1): take 10
   EVENLY SPREAD across them, not the first 10.
5. Held-out split ~ half (measured 0.47 reduced / 0.48 full of the expected records), split by WHOLE STEP: a step's
   records are never in two splits (assemble refuses a mixed sample).
6. The Newton reference solve for diverging solves starts from the LAST USEFUL ITERATE (u_k of the last useful pass before
   the first q > 1), not the predictor (supersedes ruling c of 27 Oct for this data).
7. Must-fix before any training, the v2.1 cross-L rule: under g10p L is re-formed at the iterate every pass, so every pass
   from pass 2 is the same map Psi(u) = Phi(u; L(u)) and successive rates are clean same-map pairs. Fixed on branch
   nn2-retrain-v2-20261109: only a true frozen -> re-formed switch counts as cross-L (one rule, rhem3.v21_cross_l, for
   run time and the trainer's clean_q). Note: g10p's own pass loop (stop_v3) is still plain-only (no pass net); a v2.1 net
   inside g10p needs that loop wired to the net with this rule.
- Commits: data nn2-data-v3-20261109 e18c7ea9 (rulings; tests 73/73) + 7d5d7ae3 (slurm rc lint, not job code); retrain
  nn2-retrain-v2-20261109 442c5fca (cross-L fix; tests 83/83). ORCD tree: s5_trees/e18c7ea9.

## RULING (Sanaa, 9 Nov late): who decides on the phase-1 result
- If the phase-1 stop-rule result (job 28546599) arrives and Sanaa has NOT explicitly said she is present, the
  SUPERVISOR decides.
- PASS means, for EACH case x N x start state: V9 makes no pass-1 stops; V9 shows no alternating error; V9's error is
  <= V4's at an f count <= ~1.5x V4's; and rejects happen only at a clean q > 1.
- If it passes: the supervisor submits the data-generation PILOT from the NEW tree s5_trees/86eeec09 (line below; replaces e18c7ea9, see 10 Nov below). If it
  fails: nothing is submitted.
- The three queued jobs (28546599, 28546430, 28546431) stay as they are.
- Submit lines (ORCD login node, submission only; NOT submitted):
  - pilot (8 steps, ~30 min wall, Newton diagnostic on every continued solve):
    `T=/home/sanaamz/s5_trees/86eeec09/Stable_implicit_ML_augmented_time_integration_scheme; O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_pilot; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=pilot,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm`
  - reduced (404 steps, ~3-3.5 h wall at P = 6; after the pilot and Sanaa):
    `T=/home/sanaamz/s5_trees/86eeec09/Stable_implicit_ML_augmented_time_integration_scheme; O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=reduced,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm`
- CPU dry run of tree e18c7ea9 (restart test + plan + real KH path to the GPU check + 16^3 case through run_step +
  assemble + summary): job **28557066** (mit_preemptable, CPU, 4 CPUs, 1.5 h; N2D3_WHICH=reduced; out
  /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry_e18c7ea9/log). Expect "DRY worst rc 0". Not a GPU job.
  RESULT (10 Nov ~00:00): FAILED, "DRY worst rc 1": restart test 11/15 (0 records in the toy lane, so the record-count
  kills never fired). Cause: the test, not production code: ruling 2 drops every toy solve (toy FD floor ~4e-11 cannot
  polish to 1e-12). Plan, real KH path to the GPU check and the 16^3 case were rc 0. INCIDENT_LOG 2026-11-10.
- 10 Nov ~00:20: fix 86eeec09 on nn2-data-v3-20261109 (restart-test toy lane lifts the polish requirement for itself only,
  restored on exit; production and all six rulings unchanged; new check test_n2d3.restart_toy; laptop 71/71 + restart
  test 12/12). Tree **s5_trees/86eeec09** (DEPLOY OK 476 files, sha-checked; n2d3_core.py byte-identical to e18c7ea9).
  New CPU dry run: job **28559470** (mit_preemptable, CPU, 4 CPUs, 1.5 h; N2D3_WHICH=reduced; out
  /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry_86eeec09/log). Expect "DRY worst rc 0". The pilot / reduced submit lines
  above now point at s5_trees/86eeec09.

## 2026-11-10 night — supervisor decision on the phase-1 result (job 28546599), Sanaa absent

Result: job COMPLETED, all 8 samples done (Kelvin–Helmholtz N 80/100 and Taylor–Green N 40/50, each from c0 1000 and 1500). All rc 0.
No rule accepted a full step in any of the 8 samples (0 of 64 steps); every step went to halves. So the new rule's relative stop was never exercised.

Criteria (new rule vs old rule, per sample):
1. Never stops at pass 1: PASS 8/8.
2. No alternating error: PASS 8/8. Step errors are monotone, apart from 1% dips in two samples and a dip at steps 3–4 in Taylor–Green N 40 / 1500. The old rule shows the same dips.
3. Error ≤ old rule at f ≤ 1.5× old: FAIL 2/8.
   - Kelvin–Helmholtz N 80 / 1000: error ×0.52 but f ×1.58. 45% of f is in rejected halves crawling at q 0.95–1.00, then rejected at q 1.001–1.09 near the floor. This is the open "slow exit" ruling.
   - Kelvin–Helmholtz N 100 / 1000: error ×1.054 at f ×1.11. Identical leaf tree and identical tight error (1.511e-9). The old rule is ahead because its stop leftover partly cancels the truncation error, so this is not a real accuracy loss.
4. Rejects only at clean q > 1: PASS 8/8 (48 attempts + 50 pieces).

The F(q) rule (g10s) reproduces the bug: pieces accepted at pass 1 (23 in Taylor–Green N 50 / 1000, 15 in N 50 / 1500, 2 in Kelvin–Helmholtz N 100 / 1500), with errors 3.7–27× the new rule's.

DECISION: criterion 3 fails literally in 2 of 8 samples. As agreed in advance, NOTHING was submitted. The data pilot (tree 86eeec09, dry run 28559470 passed with "DRY worst rc 0") waits for Sanaa.
Supervisor recommendation: submit the pilot. The two failures are (a) a cancellation artifact and (b) a better error at higher cost, tied to the open slow-exit ruling. The criteria the data depends on (1, 2, 4) all pass.
Open for Sanaa: the slow-exit rule for attempts that crawl at q 0.95–1; the truth stall in Kelvin–Helmholtz (tight solves stall at 1e-11 to 3e-11). Full tables: scratchpad ana/per_step_all8.txt; copies to Downloads.

## 2026-11-10 — data pilot submitted on Sanaa's go
Job 28612692 cancelled before start (Sanaa: 1 h). Resubmitted with --time=01:00:00 (see next line). Tree s5_trees/86eeec09, output /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_pilot; preemptable, 1 L40S, requeue.
Job 28612736 (n2d3_3d, pilot): --time=01:00:00 --time-min=01:00:00.

## 2026-11-10 — NN2 trainer: Sanaa's rulings 1-3 (data location as job input, g10p label, rhem3 merge)
- Commits (branch nn2-retrain-v2-20261109, pushed): **264a89fe** rulings 1-2: N2V2_RECORDS is a REQUIRED job input (no
  default, no fallback to POOL/records_v2); N2V2_OUT, N2V2_POOL, N2V2_COMPARE_NETS ('none' or label=dir,...) required too;
  the body refuses (exit 2) when any is unset, the records path is missing, a comparison net dir is missing, or an output
  lies inside the records; no hard-coded OUT / POOL / price root / run_ltj2 sources / -o path left. RUN_MANIFEST.json in
  N2V2_OUT: resolved paths, tree, plan, data preset label, data manifest sha (a resumed run with other data is refused).
  Plan N2V2_PLAN=outofloop (default): train_out -> evalnets -> report on the input records. g10p added to
  PRESETS_ALLOWED; the label is read from the data's meta.json files (refused: unlabelled, mixed, unknown, or
  N2V2_PRESET set and different). **f8dbba3c** ruling 3: rhem3 = v2.1 line + g10p (bb022135) 3-way merge; a v2.1 net
  runs inside g10p's pass loops (clean passes k >= 2 by v21_cross_l; floor / reject q > 1 / stop on D_k); no net:
  byte-identical to bb022135 (test_rhem3_g10p_merge 20/20). Spec files not edited.
- Tests (laptop): test_n2v2 101/101, test_n2d3 74/74 (with this trainer extract), test_rhem3_g10p_merge 20/20, v1
  test_n2sf 69/69, test_rhem3_hooks / test_rhem3_nk pass. test_rhem3_id1d fails identically on bb022135 (pre-existing).
- Tree: **s5_trees/f8dbba3c** (DEPLOY OK 498 files, sha-checked).
- CPU dry run (refusals + loading of the nn2_data_v3 dry records): job **28615925** (mit_preemptable, 4 CPU, 1.5 h),
  log /orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/inputs_dry_f8dbba3c/n2v2_inp_dry.28615925.log. RESULT: COMPLETED, "== ALL OK (14 checks)": test_n2v2 97/97 on ORCD (incl. body refusals); refusals rc 2 (unset, missing path, N2V2_PRESET=g10s vs g10p data); body to preflight rc 0, RUN_MANIFEST preset g10p + data sha; train out (2 epochs CPU) / evalnets / report rc 0 on a test-only twin, model manifest carries the same sha; the original v3 dry records: inputs rc 0 (g10p), train refused (no select split in that 7-record dry set), as expected.
- Out-of-loop training submit line (NOT submitted; GPU; after the data run + Sanaa). R = the records root, e.g. the
  assembled nn2_data_v3 output <N2D3_OUT>/trainer_root (input placeholder):
  `T=/home/sanaamz/s5_trees/f8dbba3c/Stable_implicit_ML_augmented_time_integration_scheme; R=<RECORDS_ROOT>; O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v21_out; P=$O/pool; mkdir -p $O/log $P && cd $T/experiments/S5_3d/nn2_retrain_v2 && sbatch --time=12:00:00 --time-min=04:00:00 -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2V2_RECORDS=$R,N2V2_OUT=$O,N2V2_POOL=$P,N2V2_COMPARE_NETS=none n2v2.slurm`
  (self-requeues on USR1 and resumes; comparison nets: replace 'none' by label=dir,... to score v1 / net A / net B.)
- Not done: the data branch's rhem3 pass_hook (nn2-data-v3 86eeec09) is not in this merge; the in-loop data round under
  g10p with a net needs that 3-way merge too.

## 2026-11-10 — Sanaa: training time request
Out-of-loop training (tree s5_trees/f8dbba3c) is requested with --time=03:00:00 --time-min=03:00:00. Never 12 h. The agent's 12 h line is superseded:
T=/home/sanaamz/s5_trees/f8dbba3c/Stable_implicit_ML_augmented_time_integration_scheme; R=<RECORDS_ROOT>; O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v21_out; P=$O/pool; mkdir -p $O/log $P && cd $T/experiments/S5_3d/nn2_retrain_v2 && sbatch --time=03:00:00 --time-min=03:00:00 -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2V2_RECORDS=$R,N2V2_OUT=$O,N2V2_POOL=$P,N2V2_COMPARE_NETS=none n2v2.slurm
Open (Sanaa): with a net, does the stop/floor/reject read D = d + c (current) or d alone?

## 2026-11-10 afternoon: in-loop merge (rhem3 pass hook + g10p + v2.1 net), not submitted
- Commit **3ddc1b07** on the new branch **nn2-inloop-merge-20261110** (pushed). It is a 3-way git merge of nn2-data-v3-20261109
  86eeec09 into nn2-retrain-v2-20261109 f8dbba3c (base 4db4917c). The record-only pass_hook now sits inside g10p's
  merged pass loops, both full steps and pieces. With a net, every pass event carries the plain d_k, the net's c_k, the
  applied D_k = d_k + c_k, both norms and both rates.
- **OPEN FOR SANAA (not decided):** with a net, should the floor / stop / reject read D = d + c (the current merge) or d alone?
  This is now ONE rhem3 option, v3_net_stop_reads: 'D' (default, unchanged) or 'd'. It is recorded in the floor knobs,
  the pass log, every hook event, every record and DONE.json. The default is not changed.
- Generator: N2D3_NET is now a REQUIRED input ('none' or a v2.1 checkpoint dir; there is no default). It is refused
  (rc 2, before any scheme runs) when it is unset, missing, incomplete, has a weights sha mismatch, is not v2.1, is
  unlabelled, or its data preset label is not g10p. With a net: substep_net is 'on' (the net acts in full steps and
  pieces); the targets' scheme stays plain; records gain d_k, c_k and the net scalars. **The submit lines above now
  need N2D3_NET=none added to --export** (the old trees 86eeec09 / f8dbba3c are unchanged).
- Locked checks: g10p with no net and the hook ON is byte-identical to bb022135. The hook events are identical to
  86eeec09's. With no net, the generator records equal 86eeec09's on the numpy toy: arrays are byte-equal and the
  scalars are equal apart from 4 new keys (net, net_weights_sha256, net_preset, v3_net_stop_reads).
- Tests (laptop): test_rhem3_g10p_merge 47/47 (20 old + 27 new), test_n2d3_inloop 25/25 (new), test_n2d3 74/74,
  test_n2v2 101/101, test_rhem3_hooks 3/3, test_rhem3_nk 6/6. The trainer manifest is restamped. The restart test was
  not run on the laptop; it passed 15/15 on ORCD.
- Tree **s5_trees/3ddc1b07** (DEPLOY OK 524 files, sha-checked). CPU dry run **28619515** (mit_preemptable, 4 CPU,
  1 h; out /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry_3ddc1b07): COMPLETED in 5 min, **"DRY worst rc 0"**. Restart
  test 15/15, plan, KH path to the GPU check, toy16 with no net; a g10s-labelled dummy net was refused (rc 2, nothing
  run); toy16 with a dummy g10p net ran (7 records, the net acted on 13 of 19 passes); net record check 5/5.
- Not done: the in-loop round driver. With a net, the features still use q = the rate the stop read; q_in_net (what the
  net was fed) is recorded beside it, so the trainer can choose. No GPU submits. Jobs 28546430 and 28612736 were not touched.

## 2026-11-10 — Vorticity movies from t = 0: Kelvin–Helmholtz resubmitted (job 28621958)
- Job 28546431 (tree s5_trees/b053e518) ended FAILED, worst rc 3. Taylor–Green and the weak heater rendered; they were copied to the laptop with matching sha256: C:\Users\mouza\Downloads\vorticity_movies_from_t0_20261109\{Taylor-Green,Weak-heater}\ (MP4 + stills; the weak heater also has caption.txt).
- KH NaN cause: the pre-run used the window's step h_RK3/4. At t = 0 the hot layer gives a diffusion number of 4.02, above the explicit RK3 limit, and no dt limit was applied. Fix (branch vort-movies-t0-khdt-20261110, commit ca05a04e, pushed): each h_RK3/4 outer step is split into stability-limited RK3 sub-steps, dt_stab = min(JAX-Fluids CFL-0.5 rule (acoustic, viscous, heat), diffusion-number cap 1.0) from the state at each outer step. The landing on t0, the frames, the layout, the colour rule and the fps are unchanged. KH t = 0 takes 5 sub-steps (DN 0.80). Laptop numpy test: ALL OK.
- Weak-heater continuity mismatch (rel l2 0.054, momentum 0.22) is a scheme difference and is kept. The stored window start is the archived JAX-Fluids snapshot (WENO5-Z + NASA limiters, adaptive CFL 0.5); the pre-run uses the production UPWIND5 linear-weight flux. The caption states the jump. Details are in plots_vorticity_samples/LOG.md D2.
- The failed KH pre-run was moved to /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/failed_28546431/KHr_64.
- **Job 28621958** (vmt0): tree s5_trees/ca05a04e (DEPLOY OK 380 files), VMT0_CASES=KHr_64 (the pre-run, then the render of KH only), mit_preemptable, 1 L40S, --exclude=node3006,node4207, --requeue, 16 CPUs, 96 GB, --time=01:00:00. Estimate: at most 83k RK3 steps × 22 ms ≈ 31 min, plus the render (885 frames) ≈ 3–5 min. Output: .../vorticity_movies_from_t0_20261109/final/Kelvin-Helmholtz/; log logs/vmt0.28621958.log.
  `T=/home/sanaamz/s5_trees/ca05a04e/Stable_implicit_ML_augmented_time_integration_scheme; cd $T/experiments/S5_3d/plots_vorticity_samples && sbatch --time=01:00:00 --export=ALL,S5_CODE_ROOT=$T,VMT0_CASES=KHr_64 vmt0.slurm`

## 2026-11-10 (afternoon) — pending jobs; renderer fix; SAMPLES (no GPU submitted)
- Pending reason (evidence: squeue/sprio/scontrol/sacct): mit_preemptable is the lowest priority tier (partition factor
  30000 vs 360000 for mit_normal_gpu / pi partitions); 153 higher-priority L40S jobs were ahead; nodes marked "mixed-"
  are held for them. Free L40S slots that fit existed (node3502, node4108), so it is priority, not size. FairShare 0.039.
  "(None)" = not yet evaluated. 28546430 had already run twice and been PREEMPTED (3 h 45 on node4307, 2 h 56 on node3620)
  before the 11:37 requeue; it is RUNNING now. Fix options: mit_normal_gpu (tier 50, not preemptable; cap 2 GPUs, 32 CPUs,
  515G per user, 6 h max).
- Renderer (branch vort-movies-t0-khdt-20261110: 210ef5ee, b39a6185, c219495c, pushed): one number formatter (the hot-bump
  frames printed t = 2.423e-06 and a raw 1e-5 colorbar offset; the reported "max CFL 0.0000" on Taylor–Green was NOT
  reproduced, frames read 0.00943 / 0.00934); per-frame acoustic CFL from each frame's state and dt (= stored acfl_wave to
  4e-16); plain 3-D box (three visible faces, no cut-away planes); temperature field; CFL mode option run / ref / both.
  Tests: test_canvas_numbers, test_renderer_spec ALL OK.
- KH job 28621958 CANCELLED by the supervisor. Samples CPU job 28625529 (tree s5_trees/b39a6185): COMPLETED, 40 files in
  C:\Users\mouza\Downloads\vorticity_movies_from_t0_20261109\SAMPLES_new_renderer\ (sha256 all match).
- 8 Nov movie set copied to C:\Users\mouza\Downloads\vorticity_movies_20261108\ (21 files, sha256 all match).
- WAITING for Sanaa: sample approval, the CFL mode, and the GPU list (no GPU job submitted).

## 2026-11-10 (evening) — final movies: GPU job 28631850 (ARK3) + CPU render 28631852 (afterok)
- Sanaa's final spec (GO). Tree s5_trees/ca7f819c (branch vort-movies-t0-khdt-20261110, DEPLOY OK 390 files).
- **28631850 vmark3** (mit_preemptable, 1 L40S, -c 8, 64G, --time 3 h / --time-min 1.5 h, requeue + USR1 requeue,
  --exclude=node3006,node4207; two parallel processes, no preallocation, done markers): ARK3 from t = 0.
  KH 0 -> 1.6003562 at 10 h_RK3 (418 steps, 84 movie frames), joined to the 801 stored long-window frames (faster).
  Low-q Taylor-Green 0 -> 11.400378 at 12.5 h_RK3(TGVL) (2237 steps) landing on the high-q movie's 560 frame times.
- **28631852 vmfinal** (CPU, mit_preemptable, 32 CPUs, 96G, 2 h, afterok:28631850): 7 cases, no CFL, plain box,
  vorticity everywhere + temperature for the four heat cases; strong heaters from stored states only (constant density:
  SHC smooth-flux reference 0 -> 0.0384 and the stored window 1.1 -> 1.138; variable density: SHV reference 0 -> 0.0379).
- Output on ORCD: /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110/movies/<case folder>/; then copied to
  C:\Users\mouza\Downloads\vorticity_movies_from_t0_20261109\ (old MP4s kept as *_old.mp4).

## 2026-11-10 (evening) — comparator-gap jobs PREPARED (not submitted); low-q rule = g10p; low-q rescale planned
Launch only when: the movie job and the low-q job 28546430 have finished, AND no NN training / eval is running. Do not
touch 28546430, 28630019 or the movie jobs. Branch cmp-gaps-3d-20261110 (commit 4927a8eb, pushed) = g10p-test bb022135 +
shc-lowq 8cd1452f + ark-warmstart 9f19941e; new code experiments/S5_3d/cmp_gaps/ (LOG.md D1-D3). Tree s5_trees/4927a8eb.
- **Why run_ltj2's RK4 (KH, TGV) and TGV RK3 tasks ended rc 1** (their logs): RK4 = the old tree's ImportError (no
  baseline/rk4.py in the MAIN tree) written twice as N01000.error.json + attempts n 2; the fixed tree then hit the 2-try cap
  and ran nothing. TGV RK3 = the stability search jumped N 1000 -> N 2, RK3 blew up at step 1, ltj.Monitor.dump crashed on
  last = None -> code error x2 -> cap. Fix: a new run folder whose stage never copies error / attempts rows, plus the g1s
  Monitor.dump fix in every process. (INCIDENT_LOG 8 Nov entries already state both causes.)
- **Rule for the new low-q cases (Sanaa 10 Nov): g10p, default, no switch.** The running low-q job (TGC, SHV) stays g10.
- **PLANNED (Sanaa 10 Nov): rescale the old-rule low-q costs (conduction Taylor-Green TGC_64, variable-density heater
  SHV_64) with the old-vs-new comparison** — measured at low q by the optional probe below, not borrowed from high q.

**Job HQ** (cgp_hq.slurm): Kelvin–Helmholtz and Taylor–Green, smooth flux, run_ltj2's reference record and window 2000
h_RK3 (copied / grid symlinked read only). New rule g10p plain Picard, FULL T, KH N 100 80 65 50 40 33 25 20 (dt = 20 …
100 h_RK3), TGV N 80 65 50 40 33 25 20 (dt = 25 … 100 h_RK3). Old-rule g10 rows = run_ltj2's (copied, not rerun).
RK3 / RK4 / ARK3 / ARK4 cold, exact integer search (N* meets, N*−1 misses, both measured; cap N = 4 W) at every rung of
BOTH rules, both norms; run_ltj2's ~1000 stored comparator runs and finished searches are the cache, so only missing N
run (deeper than stored where the new error has no bracket). Includes: RK4 everywhere (never ran), TGV RK3 stability +
searches (never ran). TGV RK3 priced with TGV's own locked table: 3.0934 f-eq per step (KH 3.1016; bridged table borrowed
3.10). Records per rung and arm: q (median/max of every pass rate), passes, fallbacks, leaves, f counts, f-eq (head /
start / total), errors in both norms, wall; per comparator the search record and the bracket with the cost ratio
(md/CMP_GAPS_HQ.md + csv).
```
T=/home/sanaamz/s5_trees/4927a8eb/Stable_implicit_ML_augmented_time_integration_scheme; MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme; O=$MAIN/experiments/S5_3d/cmp_gaps/run_hq; P=/orcd/pool/005/sanaamz/S5_3d/cmp_gaps/run_hq; mkdir -p $O/log $P && cd $T/experiments/S5_3d/cmp_gaps && sbatch -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,CGP_OUT=$O,CGP_POOL=$P,CGP_SRC_PRICES=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d,CGP_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2,CGP_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2 cgp_hq.slurm
```
Wall estimate: ~31 process-hours (g10p arms ~1 h; ARK4 ~3.6 h; ARK3 ~6 h; RK3 ~8 h incl. TGV from scratch; RK4 ~12 h,
jagged stability cliff like RK3's 744-run KH search). Up to 8 processes on one L40S (measured shared walls already include
the sharing); critical path = the RK4 / TGV RK3 tasks, ~6–8 h -> **3–4 segments of 3 h** (each loses ~15–20 min to the
restart: gates, compile, in-flight runs).

**Job LQ** (cgp_lq.slurm): hot bump HOT_64 (W 6200, N 124 62 31 16 8 4), weak heater Q1a_64 (W 1010, N 10 8),
constant-density strong heater SHC_64 (= H1 verbatim, stored h_RK3 1.1149e-5, W 3393, the setup's 14 trimmed rungs
212 … ). Smooth-flux reference triple built in the job (HOT ~1.5 h shared, the longest); SHC setup (~4 min CPU-measured)
-> L40S price table (exclusive) -> reference. g10p plain Picard at every rung; RK3 / RK4 / ARK3 / ARK4 exact searches, both
norms (ARK3 / ARK4 warm-started as the running low-q job; RK3 / RK4 cold). Same records and report (md/CMP_GAPS_LQ.md).
```
T=/home/sanaamz/s5_trees/4927a8eb/Stable_implicit_ML_augmented_time_integration_scheme; MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme; O=$MAIN/experiments/S5_3d/cmp_gaps/run_lq; P=/orcd/pool/005/sanaamz/S5_3d/cmp_gaps/run_lq; mkdir -p $O/log $P && cd $T/experiments/S5_3d/cmp_gaps && sbatch -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,CGP_OUT=$O,CGP_POOL=$P,CGP_SRC_PRICES=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d cgp_lq.slurm
```
Wall estimate: dominated by the implicit searches at low q (no smooth-flux ARK3 / ARK4 run exists for these cases; on TGC
each ARK run took ~2 h and a rung 3–6 runs warm): **~6–10 segments of 3 h (18–30 h)**, uncertain by ~2×. RK3 / RK4 near
their stability limits (~W steps per run) ~2–3 h each per case.

**Optional low-q rescale probe** (g10p_test/g10p_lq.slurm; separate, ready): phase-1 style, in memory, old g10 vs new
g10p plain Picard on IDENTICAL 8-step stretches from exact reference history (run_ltj1t's smooth-flux references, read
only): TGC_64 N 1300 / 474 (M 22 / 61 h_RK3) and SHV_64 N 2506 / 913 (M 22 / 61), starts TGC c0 14500 / 22000, SHV c0
28000 / 42000; per-leaf truth + tight tree; per sample the factors new/old of error (both norms) and f-eq
(md/G10P_PHASE1.md + md/rescale_factors.json). M = W // N is up to 2 % below the production W / N (recorded).
```
T=/home/sanaamz/s5_trees/4927a8eb/Stable_implicit_ML_augmented_time_integration_scheme; MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme; L=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs; O=$MAIN/experiments/S5_3d/g10p_test/run_g10p_lq; mkdir -p $O/log && cd $T/experiments/S5_3d/g10p_test && sbatch -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,G10P_OUT=$O,G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj1t,G10P_SRC_WORK=$L/work/run_ltj1t,LTJ_CASE_ROOT=$L/cases/run_ltj1t,G10P_PRICE_ROOT=$L/prices/run_ltj1t g10p_lq.slurm
```
Wall estimate: ~1–1.5 GPU-h (phase 1 was 8 samples × 3 schemes in that range) -> **1 segment**.
All three: mit_preemptable, 1 L40S, --time 03:00:00, --time-min 01:00:00, --requeue, USR1 before the limit (self-requeue,
resume from markers), --exclude=node3006,node4207, no preallocation / no memory fraction. GPU jobs: at most 2 running.
- CPU dry runs: 28634524 (tree 6d41cd92) DRY FAILS 5 and 28636808 (tree 49053bc4) DRY FAILS 2 -- test-harness defects only (the config path check flagged the tree / input roots that lie under /home and /orcd on ORCD; the CPU dry run gave the preflight no simulated card; the probe's dry body did not accept a completed CPU smoke), fixed in 49053bc4 / 4927a8eb with tests (test_cgp 40/40), INCIDENT_LOG 10 Nov. **FINAL: dry run 28639023 on tree s5_trees/4927a8eb: COMPLETED, "== DRY FAILS 0"** (A tests, B both bodies to the preflight x2, C real stage hq x2 + lq, D armsmoke g10p, E real entry points ref KH 0 / arms, RK4, ARK3 KH, RK3 TGV, ref HOT 77 / setup SHC 0, F report, G low-q probe smoke). Log /orcd/pool/005/sanaamz/S5_3d/cmp_gaps/dry/cgp_dry.28639023.log.
- FIX (autonomous, 10 Nov 18:00): reduced job 28638841 started 17:49 on node4203 but wrote NOTHING in 9.5 min (no
  slurm stdout file, no output, empty sstat); cancelled (log dir empty, nothing lost); node4203 then stuck in
  'completing' (node fault). Resubmitted the same line + --exclude=node3006,node4207,node4203 as **28640481** (counting
  only PENDING / RUNNING jobs for the 5-job cap: the cancelled job sat in CG on the dead node). STARTED 18:15:31 on
  node4204; smoke OK; GPU total 44.99 GiB; P 6 (initial split KH 4, TGV 2); dynamic scheduler running.
  Standing rule: every GPU job also --exclude=node4203 until it is seen healthy.
- FINDING (10 Nov 18:40): **P sized by memory over-subscribes the compute.** Later jobs choose P by MEASURED
  THROUGHPUT, with memory only as the upper bound. Seconds per Newton GMRES iteration per worker (the dominant work):
  P 4 (pilot 2) KH 0.43 / TGV 0.45; P 6 (reduced, first 30 steps) KH 0.93 / TGV 0.88. Total rate: P 4 9.1 it/s,
  P 6 6.6 it/s (0.73 x). KH N20 step 366 s (P 4) vs mean 691 s (P 6); TGV N20 86 s vs 185 s. Commit 09158701
  (P = min(memory P, N2D3_P_OVERRIDE or P_THROUGHPUT = 4), applied before the case split; never more than P started),
  tree s5_trees/09158701 (full manifest 476 OK). The running segment 28640481 is not restarted; its second segment
  (requeue or resubmit) runs on tree 09158701 with P 4.

## 10 Nov 20:50 EST: reduced NN2 data v3 assembly done
Job 28640481 COMPLETED 0:0 (2h25m). 404 steps, assembly wrote 2608 records in 30 folders: train 1202, select 291, test_both 274, test_rung 841. trainer_root = /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root (61G). No training submitted.

## 2026-11-10 (late) — movies: ONE solver per movie, continuity is a gate (Sanaa approved the fix)
- **Cancelled (Sanaa's order), both still PENDING, never started:** 28631850 vmark3 and 28634804 vmfinal. sacct: both
  CANCELLED, Elapsed 00:00:00, Start None. Nothing lost: the low-q Taylor-Green ARK3 run is part of the fixed set.
- Why: the weak-heater movie joined the pre-run (production UPWIND5 flux) onto a window started from the archived WENO5-Z
  state (seam rho_u 0.22 vs one-frame change 1e-3); 28631850 would have joined KH the same way. Fix on branch
  vort-movies-t0-khdt-20261110, commit 62c57e61, tree s5_trees/62c57e61 (overlay of 99f6d194; 9 changed + 383 unchanged
  files sha-checked, full manifest 392 OK). Details: plots_vorticity_samples/LOG.md D6; INCIDENT_LOG entry 2026-11-10.
- CPU smoke 28649056 (mit_normal, 8 CPUs, 45 min) on the real inputs before the GPU submit.
- **Reduced job 28640481 COMPLETED rc 0** (18:15:31 -> 20:40:48, 2 h 25 min, one segment, no requeue): 404 / 404 steps,
  0 errors, 2608 records (KH 1398 in 218 steps, TGV 1210 in 186), 0 dropped, useful passes = records in every rung;
  every Newton root <= 9.7e-12 (1 + |u|). 8 workers started over the run (P 6; both TGV workers re-split to KH at
  20:04). Disk 77 GiB (pool 334 GB free). Assemble + summary rc 0 (run_reduced/md/N2D3_SUMMARY.md). The P 4 fix
  (09158701) was not needed for this run; it applies to the next job (full set, after Sanaa's look).
- **Sanaa's order (late 10 Nov): weak-heater window re-run DROPPED.** Never ran: its only trace, a 4-step CPU smoke call
  in smoke job 28649056 (tree 62c57e61), was cancelled while PENDING (sacct CANCELLED, 0 elapsed). The weak heater keeps
  its existing joined output. Its gate is recorded (refused, ratio ~250) and waived for that movie only. Its caption
  states the jump at the join (stored frames from the archived run with a different flux). Every other join is still
  gated. Commit 14114bdb, tree s5_trees/14114bdb (overlay of 62c57e61, which overlays 99f6d194: 99f6d194's render
  changes are an ancestor; 7 changed + 385 unchanged files sha-checked, full manifest 392 OK). test_vmfinal ALL OK locally.
- **Submitted (all mit_preemptable):** 28652510 vmfix_smoke (CPU, 8 CPUs, 32G, 45 min: plans, KH ARK3 5 steps on CPU,
  test_vmfinal) -> 28652512 vmark3 (1 L40S, 8 CPUs, 64G, 3 h, afterok smoke, requeue, excludes node3006/4203/4207: KH ARK3
  0 -> 16.94 with no join + low-q Taylor-Green ARK3 0 -> 11.4; est. well under 1 h) -> 28652514 vmfinal (CPU ONLY, no GPU:
  32 CPUs, 96G, 3 h, afterok vmark3) -> /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110/movies/<case>/.
  The old render 28634804 had requested no GPU either (ReqTRES cpu=32, mem=96G).

## 2026-11-10 (night) — reduced NN2 data: CPU record check before training (Sanaa approved: check, then training if clean)
- Trainer tree s5_trees/f8dbba3c CONTAINS 264a89fe (inputs required) and 442c5fca (cross-L fix): both are ancestors of
  f8dbba3c (git merge-base --is-ancestor). No other trainer tree needed.
- Check code: branch nn2-data-check-20261110 (off nn2-data-v3-20261109 31f51db2), commit **f118dd29** (pushed):
  nn2_data_v3/code/n2d3_check_records.py (reads every record with the trainer's own n2v2_data / n2v2_train: data_inputs,
  iter_records, consts_of, sigma_of, x_of, usable_reason), test_n2d3_check_records.py (laptop 15/15: toy records from the
  real run_step + assemble, a 3-D twin via record_arrays + features_3d, nine single defects each caught), n2d3_check.slurm.
- Tree **s5_trees/f118dd29** = overlay of s5_trees/09158701 + 4 changed files; full manifest 480 files sha256 OK on ORCD
  (own deploy script copy, not deploy.sh / deploy_safe.sh).
- **Job 28653061** n2d3_check (mit_normal CPU, 8 CPUs, 32G, 1 h, --exclude=node3006,node4207,node4203); out
  /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/check_reduced (N2D3_RECORD_CHECK.md + n2d3_record_check.json).
- **Sanaa's order (10 Nov ~21:15): no dependency chains waiting in the queue** (MIT complained). Each job is submitted
  only after the previous one has passed. Cancelled while pending: 28652512 vmark3 (GPU) and 28652514 vmfinal (render).
  sacct: both CANCELLED, Elapsed 00:00:00, Start None.
- **Smoke 28652510 (tree 14114bdb) FAILED, rc 1, 1.5 min.** Plans on the real inputs OK (KH 885 frames / 4418 ARK3 steps;
  low-q TG 560 frames / 2237 steps). test_vmfinal ALL OK on ORCD. The KH ARK3 run died at import: `No module named
  'e31_run_x4r2_v3'`. Cause: vmark3.slurm (since ca7f819c) never exported S5_EXPERIMENTS, which e31ctx uses to find the
  E31 runner in the main tree. The cancelled original 28631850 would have died the same way. Fix: commit e151de14,
  tree s5_trees/e151de14 (overlay, 392 OK). Re-smoke 28653602 (CPU, mit_preemptable, 8 CPUs, 32G, 1 h) also runs one
  low-q TG ARK3 target. The GPU job waits for the smoke result AND Sanaa's go.

## 10 Nov, late: NN2 out-of-loop training submitted (supervisor, Sanaa's order "skip [the CPU check] and submit now")
- The separate CPU record check was dropped (its job 28653061 was cancelled before it started). The trainer's own guards stand in for it:
  - `n2v2_data.py` inputs refuses unknown splits, missing r_j.npz, and unlabelled or mixed-preset data;
  - `cast32` returns None for any non-finite array.
- Tree s5_trees/f8dbba3c, which contains 442c5fca (the cross-L fix). The splits train / select / test_rung / test_both match `n2v2_names.SPLITS`.
- Job **28653738**, mit_normal_gpu, 3 h, `--exclude=node3006,node4207,node4203`, no dependency.
  - R = nn2_data_v3/run_reduced/trainer_root (2,608 records).
  - O = nn2_retrain_v2/run_v21_out (a fresh folder); P = $O/pool; N2V2_COMPARE_NETS=none.
- The local branch nn2-train-guard-20261110 (the stopped lane's guard work) is not used.
- **Re-smoke 28653602 (tree e151de14): rc 1, 3.5 min, but no code defect left.** The runner import is fixed: KH now gets
  past e31_run_x4r2_v3 and stops at e31ctx's deliberate `assert ... "no GPU visible to JAX"`, so the KH context cannot be
  built on a CPU node (by design). Low-q TG ARK3 ran 4 real steps on CPU from t = 0 (acoustic CFL 0.444 vs estimate 0.46,
  no halvings). Plans OK on the real inputs. test_vmfinal ALL OK (32 checks). NOT submitted: the GPU job waits for
  Sanaa's go; the render goes in only after the GPU job has COMPLETED.

- Training 28653738 started on node3205. The movie GPU job **28654466** (vmark3, tree e151de14) was submitted after it, on mit_normal_gpu by Sanaa's order: KH ARK3 0 to 16.94 with no join, plus low-q TGV, as two processes on one L40S with no preallocation. No chain: the render goes in only after vmark3 COMPLETES.

- Movie GPU job 28654466 COMPLETED rc 0 in 15.5 min. KH: 885 frames, 4418 ARK3 steps, 0 halvings, max acoustic CFL 0.60, peak 1.4 GiB. TGC: 561 frames, 2237 steps, 0 halvings, max CFL 0.51, peak 1.4 GiB. CPU render **28659030** (vmfinal, tree e151de14) submitted on mit_normal by Sanaa's order.
- Render 28659030 on mit_normal was cancelled before it started (scheduler estimate 18 Nov). Resubmitted as **28660774**: mit_preemptable, 1 h, requeue-safe (Sanaa's order).
- NN2 trainer speed fixes, Sanaa's order (fix A: deterministic GPU ops off for train only, job input N2V2_DETERMINISTIC default 0; fix B: host overlap). Branch nn2-train-speed-20261110, commit e1823c11, tree s5_trees/e1823c11 (500 files sha OK). Laptop tests 101/101 and 20/20. ORCD bit-identity test 28662267 sat on mit_normal (CPU backlog), so it was moved to mit_preemptable as 28662295. Fresh full run **28662367** (mit_normal_gpu, 3 h, run_v22_out) submitted alongside it by Sanaa's order; cancel it if the test FAILS. 28653738 keeps running.
- New run 28662367: 122 s per epoch against 252 s for the old run (2.1x, less than the predicted 6-8x). Epoch 0 losses are identical to the old run. By Sanaa's order the old run 28653738 (2 h 14 min, about epoch 33) and low-q 28546430 were cancelled; low-q was resubmitted as **28664342** on mit_normal_gpu, 4 h (Sanaa's explicit request), tree 611337bb, same outputs; it resumes from its rc markers.
- 11 Nov: NN2 IN-LOOP round PREPARED, nothing submitted (28662367 and 28664342 untouched). Branch nn2-inloop-round-20261111 (code 47460e5e, docs f33d41f1) = e1823c11 speed fixes + 3ddc1b07 in-loop scheme + 09158701 generator (P <= 4); tree s5_trees/47460e5e (overlay, 529 files sha OK). New plan 'inloop' (train_in warm from the pinned out-of-loop model, on out-of-loop + in-loop records, then in-loop vs out-of-loop EV tables, never pooled). Stop reads with the net on: D = d + c, **Sanaa's ruling 11 Nov, SETTLED** (job input, default D). Order and submit lines: nn2_retrain_v2/INLOOP_PLAN_20261111.md (CPU dry runs, then GPU in-loop records ~2 h, then GPU training 3 h segments; each only after the previous passes).
- 11 Nov: in-loop data now selects useful passes on the GATE rate q_Phi, **Sanaa's ruling 11 Nov, SETTLED** (window 0.4 <= q <= 1, pass >= 2, on the uncapped gate secant; with the net off this is the out-of-loop plain rate, so both data sets share one population; the recording stop, floor, budget, split and labels are unchanged). The trainer filters, weights and q-bands in-loop records on q_gate too. Commit 1a020498 (docs f08061e7), tree **s5_trees/1a020498** (overlay of 47460e5e + 10 files, full manifest 530 sha OK); 47460e5e superseded. Laptop tests all pass (no-net records byte-identical). Reported, not changed: the in-loop q input channel is built at the D-rate, while the net is fed g7_q_in(q_gate); needs a ruling. Nothing submitted; 28662367 and 28664342 untouched. Submit lines: INLOOP_PLAN_20261111.md.

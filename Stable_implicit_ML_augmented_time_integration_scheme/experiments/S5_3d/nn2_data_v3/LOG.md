# NN2 data v3 (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md): log

## D1. 9 Nov evening: built and tested, NOT submitted (GPU)
- Branch nn2-data-v3-20261109 off g10p-test-20261109 (36b1cc93). Code commit 773742ce (spec v0.2).
- Sanaa's rulings implemented: useful passes only (clean q in [0.4, 1] from pass 2, until a solve's first q > 1), up to
  10 per step, full-dt attempt first, no per-solve cap; steps = the union of the three old runs' maps (670 of 681, every
  rung); P worker processes on one L40S, rename-claimed queue of reference groups, longest first, P from the smoke's
  measured peak memory (floor 5.5 GB + 0.6 GB context per worker: P = 6 at 82 % of 46 GB), OOM preflight (rc 8).
- Laptop tests: test_n2d3.py 61/61 with the v2.1 trainer extract (9a4fb3c8: n2v2_data / n2v2_train / n2v2_names) and
  58/58 without; n2d3_restart_test.py 12/12 (phase C, SIGTERM, POSIX only: on ORCD); test_g10p.py 51/51.
  One of ten laptop restart-test runs: a surviving worker's sample errored in D2 (rc 1), not reproduced in 9 reruns;
  suspected Windows file locking on os.replace; the Linux CPU job below is the authority.
- Fresh-context review (9 Nov) and actions:
  - MAJOR 1, the sample's full attempt starts with no estimate (rational predictor, no relative stop): declared in the
    spec (section 1). It is the production state after a fallback under g10p (pred_after_fallback = rational), and at
    high q no full step was ever accepted, so no estimate exists there either.
  - MAJOR 2, labels from two maps (FD-J.f continuation vs exact-J.f Newton): every Newton root is now polished by the
    scheme's own FD map (continued to 1e-12 / stall <= 1e-11); its root is the label when it converges, the gap is
    recorded; otherwise the exact-J.f root is kept and the record says target_map = exact J.f.
  - MINOR: pass-cap solves go to continuation first; the last iterate formed lazily; RefSweep levels computed once per
    group (one forward sweep); a missing stored state is a RuntimeError (sample error), not an exit; c recomputed from
    the step index; the USR1 trap installed before the smoke (which now runs in the background); the -o log path
    documented as mandatory.
- Line endings: this clone has core.autocrlf = true, so `git archive` emitted CRLF (sbatch refused the first CPU submit:
  "DOS line breaks"; no job was created). The committed blobs are LF. Redeployed with `git -c core.autocrlf=false
  archive`; checked: no CR byte in the payload.

## Deploy
- Tree /home/sanaamz/s5_trees/773742ce/Stable_implicit_ML_augmented_time_integration_scheme (472 files: integrators,
  ml3d, experiments/S5_3d + deploy_extra.txt; committed bytes of 773742ce by git archive with autocrlf off; every
  sha256 checked on ORCD against the local manifest, DEPLOY_MANIFEST.sha256 in the tree). Sent through the safe socket
  wrapper only (orcd_safe.sh).

## CPU job (restart test + dry run): 28548936
- mit_normal, 4 CPUs, 1.5 h limit; out /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry (log/n2d3_dry.28548936.log).
- Outcome: see D2.

## D2. CPU job 28548936: COMPLETED, exit 0:0, 2 min 03 s; DRY worst rc 0
- Restart test 15/15 on Linux: hard kill mid-write (rc 137) -> resume: finished steps untouched, the interrupted one
  redone, records bit-identical to an uninterrupted run, no tmp file; SIGTERM (rc -15) -> resume: all done, identical,
  assemble OK; 3 workers on one queue: every sample run exactly once, queue drained; a worker killed inside its group:
  the others finish (rc 0), the restart rebuild reclaims exactly its 2 unfinished samples, identical records.
  (The one laptop D2 flake did not appear on Linux.)
- Plan: pilot 8 steps. The real KH path reached the GPU check (expected stop on CPU).
- 16^3 wiring case through the real run_step on CPU: M 1 -> 0 records (converged fast); M 6 -> 7 full-attempt records,
  target by continuation, assembled into the trainer layout. Pilot diagnostic on that solve: the exact-J.f Newton root
  (residual 7.7e-13) vs the continued FD-map target: gap 1.3e-11 x nu (Newton wall 16.8 s on CPU).

## GPU submit lines (NOT submitted: wait for the phase-1 test 28540274 and Sanaa)
n2d3.slurm: mit_preemptable, l40s:1, --time=04:00:00, --time-min=01:00:00, --requeue, --signal=B:USR1@600,
--exclude=node3006,node4207, 16 CPUs, 128 GB. On ORCD (login node: submission only):

    T=/home/sanaamz/s5_trees/773742ce/Stable_implicit_ML_augmented_time_integration_scheme
    # pilot (8 samples, ~30 min wall)
    O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_pilot; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=pilot,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm
    # full (670 samples, ~5-6 h wall at P = 6: two segments of the 4 h request, requeue resumes) -- after the pilot
    O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_full; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=full,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm
    # reduced fallback: the same with N2D3_WHICH=reduced and O=.../run_reduced

## D3. 9 Nov night: Sanaa's six rulings (approved "yes" to all six; spec v0.2 section 9) implemented as the defaults
Spec file not edited (lanes never edit specs): these rulings resolve open choices 1-5 and 7 of NN2_DATA_V3 v0.2 section
9; the reviewer folds them into the next spec version. Also recorded in experiments/S5_3d/AUTONOMY_ORDERS_20261108.md.
1. REDUCED set first (404 steps): n2d3_names.DEFAULT_WHICH = reduced (plan_list and every --which default); the job body
   defaults N2D3_WHICH to reduced and refuses full unless N2D3_FULL_APPROVED=1 (after Sanaa has looked at the reduced).
2. Newton labels only when polished to 1e-12: a Newton (exact-J.f) root becomes the label only if the scheme's own FD map
   continued from it CONVERGES to |d|/nu <= 1e-12 (status converged; a stall accepted at 1e-11 is not enough). Otherwise
   the solve's records are dropped and counted (dropped reason "Newton root not polished ...", route
   "...+unpolished_dropped"). NEWTON_POLISH_REQUIRED = True. The Picard-continuation route is unchanged.
   Consequence to watch in the first run: the toy's FD map stalls at ~4e-11 (all its Newton labels drop); v1 saw 3-D FD
   NK stall at 3e-12 to 1.4e-11, so some 3-D Newton-routed solves may drop. The summary's dropped column counts them.
3. Near-floor exclusion kept (|d_k|/nu <= 9e-10 not counted): unchanged default, now asserted by a test.
4. More than 10 useful full-attempt passes: 10 evenly spread (first and last kept): unchanged default, now asserted.
5. Held-out ~ half, split by WHOLE STEP: the split is a property of the sampled step (its rung and the third of its start
   c), never of a record; held-out share of the expected records 0.47 (reduced) / 0.48 (full). assemble now refuses a
   sample whose records name two splits. SPLIT_UNIT = step.
6. Newton starts from the LAST USEFUL ITERATE: u_k of the solve's last useful pass (before its first q > 1), held by the
   Collector (_uuse, k_last_useful in the solve summary); passed to ml3d/g7/data.ustar_of as u_pred / uP;
   NEWTON_START = last_useful (supersedes ruling c of 27 Oct for this data). The Newton info records start and start_k.
- Tests: test_n2d3.py 73/73 with the trainer extract of nn2-retrain-v2-20261109 (61 -> 73: 12 ruling checks; the
  routing test now passes a converged polish; the pre-ruling end-to-end toy lifts the polish requirement for its own
  run only, because the toy's FD floor cannot reach 1e-12, and the ruling-2 check shows the same toy step dropping).
  n2d3_restart_test.py not run on the laptop this time (multi-process); the ORCD CPU dry run is the authority.
- Trainer side (branch nn2-retrain-v2-20261109): the v2.1 cross-L rule fixed for g10p (see that branch's LOG D5).

## D4. 10 Nov ~00:10: CPU dry run 28557066 of tree e18c7ea9 FAILED ("DRY worst rc 1"): the restart test, not the code
- Symptom: n2d3_restart_test 11/15: R "8 steps done, 0 records"; A "killed with rc 0 (137 expected)"; C "assemble on the
  resumed output (0 folders)"; D2 "killed worker rc 0". Plan, the real KH path (stopped at the GPU check, expected) and
  the 16^3 case (7 records via Picard, assembled) all rc 0.
- Cause: ruling 2 (Newton labels need the FD-map polish to converge to 1e-12) works as designed; the toy's FD map stalls
  at ~4e-11, so every toy solve (all are pieces cut -> Newton-routed) is dropped -> 0 records. The restart test's kills
  trigger on the record count (A after 13, D2 after 3), so they never fired. test_n2d3.one_step had been given the
  polish lift for this reason; the restart test (multi-process, not run on the laptop in D3) had not.
- Fix (test only; NEWTON_POLISH_REQUIRED stays True in production): n2d3_restart_test.lane lifts the polish requirement
  for the toy lane only and restores it on exit. New check test_n2d3.restart_toy: the restart test's toy lane must give
  > 13 records and leave the ruling on (fails on e18c7ea9: 0 records). Laptop: test_n2d3 71/71 (no trainer extract);
  n2d3_restart_test 12/12 (phase C is POSIX-only, skipped on Windows; 80 records in the reference lane).

## D5. 10 Nov evening: Sanaa's ruling: NO polish requirement (supersedes ruling 2 of D3); pilot rerun as run_pilot2
- Why: pilot 28630019 (tree s5_trees/86eeec09, out run_pilot) completed rc 0 in 12.6 min but kept 3 records of 48
  useful passes: 45 were dropped because the FD map, continued from the Newton root, stalls at ~1e-11 to 3e-11 and
  never polishes it to 1e-12. Almost every solve was routed to Newton. The one diagnostic (TGV N 65 s031): Newton res
  1.3e-13, gap / nu 1.0e-12 against the Picard target.
- Change: n2d3_names.NEWTON_POLISH_REQUIRED = False. Label rule now in effect (n2d3_core.solve_target):
  1. Picard route unchanged: continuation root (converged to |d|/nu <= 1e-12, or a stall / cap accepted at <= 1e-11).
  2. Newton route: the root is used ONLY when Newton converged by its own test |Phi(u) - u| <= NEWTON_TOL (1 + |u|),
     NEWTON_TOL = 1e-11 (ustar_of returns no root otherwise; solve_target now also refuses a returned iterate whose
     info is not converged). Then: polish CONVERGED to 1e-12 -> the polished root (route +fd_polish); otherwise the
     Newton ROOT itself (route +newton_root). A stalled / accepted polish iterate is never the label (the old False
     branch would have used it: fixed).
  3. Newton not converged / no root -> no label; records dropped and counted (reason in dropped[]).
  NEWTON_POLISH_REQUIRED True still restores ruling 2 (tested).
- Stored per record (scalars): target_route, target_label, target_newton_converged / _res / _tol, target_polish_status /
  _best (reached level) / _passes, target_polish_gap_over_nu (Newton root vs the polish's best iterate, now computed
  even when the polish is not accepted), target_cont_status / _best, target_cont_gap_over_nu (Newton root vs the
  continuation's best iterate, when the continuation ran and failed), target_diag_gap_over_nu (pilot diag, Picard
  route), newton_polish_required. The summary gains a per-solve target table (md/N2D3_SUMMARY.md).
- Continuation -> Newton rule (UNCHANGED, reported): a solve the scheme ended 'diverged' goes to Newton directly. A
  'converged' / 'cut' / 'capped' solve is continued with its own map (from u_acc / the last iterate, L at the iterate,
  tight solves, <= 120 passes) and goes to Newton when the continuation is not accepted: accepted = |d|/nu <= 1e-12, or
  'stalled' (no new minimum by > 0.1 % in 4 passes) / 'cap' with best |d|/nu <= 1e-11. Not accepted = best > 1e-11 at
  a stall / cap, 'diverged' (from the 3rd continuation pass |d|/nu > 10 x best, or a stall whose last 4 passes all grew
  and end above 2 x best), or nonfinite. A map floor at 1e-11 to 3e-11 therefore sends converged solves to Newton.
- Tests: test_n2d3.py 79/79 on the laptop (no trainer extract; ruling-2 checks replaced by 10 Nov checks: converged
  polish -> polished root; stalled / accepted / failed polish -> the Newton root itself; non-converged Newton -> dropped;
  no root -> dropped; end-to-end toy: Newton-routed solves labelled +newton_root with residual <= tol, no 'not polished'
  drops; ruling 2 still selectable). The restart-test toy lane is unaffected (its lift is now a no-op).
- Deploy: s5_trees/b884e145 = copy of s5_trees/86eeec09 + the 5 files changed 86eeec09..b884e145 (sha256 checked; the
  other 471 manifest files re-checked OK; DEPLOY_COMMIT.txt says overlay). Job **28635101** (mit_normal_gpu, 1 L40S,
  --time 1 h, --time-min 1 h, N2D3_WHICH=pilot), out /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_pilot2.

## D6. 10 Nov evening: pilot 2 result; reconciliation; reduced-set run prepared (dynamic re-split, P from the GPU total)
- Pilot 2 (job 28635101, tree b884e145, run_pilot2): COMPLETED rc 0, 13.6 min. Recount from the DONE.json files of
  both pilots, per step: identical scheme runs (passes 90/65/21/15/44/26/23/18, solves 17/11/3/3/9/5/3/3, useful
  10/6/4/1/10/5/7/5 in both). Useful passes 48 in both; records 3 -> 48, dropped 45 -> 0. A report headline that said
  "51 of 51" was an arithmetic slip in the report, not a count: the data say 48 / 48. Deterministic: no STOP.
- Dynamic re-split (Sanaa 10 Nov: no lane left alone at the end): a worker holds ONE case and exits when its case's
  todo is empty; the job body now runs n2d3_sched.sh: P slots kept busy, every freed slot gets a NEW worker for the case
  with the largest expected todo seconds per worker (n2d3_core.next_case, 'n2d3.py nextcase'), while any todo remains.
  Claims, queue rebuild at a (re)start, DONE markers: unchanged. Worst worker rc still the job rc.
- P from the PHYSICAL GPU memory: pcount used JAX's bytes_limit (33.3 GiB = a per-process cap, ~75 % of the card with
  preallocation off) as the GPU total -> budget 0.82 x 33.3 = 27.3 GiB -> P 4. Now N2D3_GPU_TOTAL_GB = nvidia-smi
  memory.total (46068 MiB = 45.0 GiB): budget 0.82 x 45.0 = 36.9 GiB; per worker max(5.5 floor, 1.3 x peak) + 0.6
  context = 6.1 GiB (largest measured peak 3.10 GiB, KH N20 s007: 1.3 x 3.10 = 4.0 < 5.5) -> P 6 (36.6 GiB = 81 %).
  pcount now takes the LARGEST peak of the smoke and of every finished step (the smoke's 2.18 GiB was below the KH N20
  peak). OOM preflight unchanged.
- Tests: test_n2d3 82/82 (new: next_case; the real n2d3_sched.sh with fake workers on a real queue: every group once,
  freed KH slots re-split to TGV, <= P alive, worst rc propagated; restart rebuild unchanged). slurm_rc_lint 0 findings.

## D7. 10 Nov 18:40: P sized by memory OVER-SUBSCRIBES the compute -> P = min(memory P, P_THROUGHPUT = 4)
- Reduced job 28640481 (P 6) runs slower in TOTAL than P 4. Work-normalized walls from the DONE.json files (target
  solves dominate the step wall): seconds per Newton GMRES iteration per worker: P 4 (pilot 2) KH 0.43, TGV 0.45;
  P 6 (reduced, first 30 steps) KH 0.93, TGV 0.88. Total iteration rate: P 4 = 4 / 0.44 = 9.1 it/s; P 6 = 6 / 0.90 =
  6.6 it/s (0.73 x). Same picture in raw step walls: KH N20 366 s at P 4 vs 518-859 s (mean 691) at P 6 (x 1.9);
  TGV N20 86 s vs 149-259 s (mean 185, x 2.2). The 64^3 kernels saturate the L40S at <= 4 processes; memory (6 x 6.1
  GiB = 81 %) was not the limit. P 1 (the smoke, includes the JIT compile) 0.78 s/it: P 3 is not measured.
- Change: n2d3_names.P_THROUGHPUT = 4; pcount takes P = min(memory P, N2D3_P_OVERRIDE or P_THROUGHPUT) BEFORE the case
  split (the body applied the override after the split: KH + TGV could exceed P); the scheduler never starts more than
  P workers at the start. Memory preflight still bounds P from above. Tests 82/82 (the scheduler test now asks KH 3 +
  TGV 1 at P 3).
- The running segment is NOT restarted; the second segment (requeue or resubmit) runs on the new tree with P 4.

## D5m. 10 Nov: in-loop merge (branch nn2-inloop-merge-20261110, off nn2-retrain-v2-20261109 f8dbba3c)
- 3-way git merge of nn2-data-v3-20261109 (86eeec09) into the trainer line (base 4db4917c). rhem3.py: the trainer's merged
  g10p + v2.1-net loops kept; the data branch's record-only pass_hook re-applied in them (begin / pass / end, full attempts
  and fallback pieces). Without a net the hook events are 86eeec09's exactly (test_rhem3_g10p_merge, every key and array).
- With a v2.1 net the pass event also carries the plain d_k, the net's c_k (None when the net did not act), the applied
  D_k = d_k + c_k, |d_k|, |D_k|, q_d, q_D, q_gate, q_in, stop_reads; nd / q = what the stop read. The Collector keeps
  c_k and these scalars; its last iterate is u_k + D_k; d_prev stays the plain d (the net's own input).
- OPEN QUESTION for Sanaa (not decided): with a net, does the floor / stop / reject read D = d + c (the merge, default)
  or d alone? One rhem3 option v3_net_stop_reads 'D' (default, unchanged) | 'd'; recorded in the floor knobs, the pass
  log, every hook event, every record (v3_net_stop_reads) and DONE.json.
- Generator: N2D3_NET is a REQUIRED input ('none' or a v2.1 net checkpoint dir; no default). n2d3_core.net_input
  refuses: unset, missing, incomplete, weights sha mismatch, not v2.1 (no target_norm), no data preset label
  (manifest inputs.preset), a label other than g10p. Driver and job body refuse with rc 2 before any scheme runs. With a
  net: substep_net 'on' (net in full steps and pieces); targets' scheme always plain. Records gain arrays d_k, c_k and the
  net scalars; every record (also 'none') gains net, net_weights_sha256, net_preset, v3_net_stop_reads. assemble refuses
  two net inputs in one output; meta.json names the net.
- No net: records equal to 86eeec09's on the numpy toy (arrays byte-equal; scalars equal except the 4 new keys).
- Not built: the in-loop round driver. Features with a net still use q = the rate the stop read (as before); q_in_net
  (what the net was fed) is recorded beside it.
- Dry run: dummynet (TEST ONLY, untrained tiny v2.1-format net) + toy16 with it + a g10s-labelled refusal + n2d3_netcheck.

## D8. 11 Nov: in-loop records prepared (branch nn2-inloop-round-20261111, 47460e5e; NOT submitted)
- A net run's records are labelled phase 'in', split <base>_loop (split_base kept); assemble writes <root>/in/<split>_loop
  (both phase folders rebuilt from scratch). No net: unchanged (tests: no split_base key, out/ only).
- N2D3_NET_SHA256: the pinned weights sha (full 64 hex; refused on mismatch, rc 2). The body requires it for a net outside
  the dry run, requires an explicit fresh N2D3_OUT (never run_<which>), and pins net + sha + stop reads across segments
  in N2D3_OUT/NET_INPUT.txt.
- N2D3_V3_NET_STOP_READS: job input, default D = **Sanaa's ruling of 11 Nov (SETTLED): with the net on the stop reads
  D = d + c**; passed to rhem3 as an arm option and asserted; 'd' only on request; other values refused (rc 2).
- n2d3_inloop.slurm: mit_normal_gpu, 3 h, requeue, USR1 600, exclude node3006,node4207,node4203; P = min(memory P, 4).
- test_n2d3_inloop's no-net reference moved 86eeec09 -> 09158701 (the merged no-polish rule adds target scalars).
  Tests: test_n2d3_inloop 41/41, test_n2d3 82/82. Plan: ../nn2_retrain_v2/INLOOP_PLAN_20261111.md.

## D9. 11 Nov: in-loop selection on the gate rate q_Phi (Sanaa's ruling, SETTLED); commit 1a020498, tree s5_trees/1a020498
- With a net in the loop the Collector's useful window [0.4, 1], k >= 2, reads q_gate (uncapped gate secant), not the
  D-rate; the recording stop (first q > 1), floor, budget, split and label rules are the scheme's / unchanged. In-loop
  records: q_clean = q_phi = q_gate, q_stop = q_D, select_rate 'q_phi' (q_d, q_in_net kept). No net: records
  byte-identical to 47460e5e (test_n2d3_inloop 45/45). Details: nn2_retrain_v2/LOG.md D10.

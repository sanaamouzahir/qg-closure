ORCD CALL HUNG 10:04 EDT (rc=124, zero bytes over the refreshed socket while another agent bulk-fetches; no retry per the rule). If it persists: user runs ssh -O exit orcdw; ssh orcdw

# Autonomy log — cluster supervisor, 2026-10-09 (times EDT, laptop clock). Continues AUTONOMY_LOG_20261008.md.

- 09:50 RESUMED after a second fleet outage (the coordinator's resume message was the stale one from 21:4x on
  2026-10-08; those steps — rule test on ORCD, three watchers, queue snapshot — had been completed at 21:26 and the
  E19 watcher added at 21:42; see the 10-08 log). First poll: the orcdw socket is STALE ("mux_client_request_session:
  read from master failed: Broken pipe" then "Permission denied (keyboard-interactive)" on the fallback). Rule: no
  retry, no new login attempt; ORCD work stopped; notice written at the top of both autonomy logs.
- State of the cluster at the last good snapshot (2026-10-08 21:42 EDT), all detached and self-sustaining:
  - E15: strong-heater chain 25325267 RUNNING (x10/x20/x50/x90 done, on x450 → x1000 → arm c ladder → Run D →
    RK3c/split runs), successor 25343325 queued; the other four cases ALL_DONE; the last chain submits e15_final
    (tables + plots + FINAL_DONE); watcher w_E15 25346415 (+ 25346531) writes results/STATUS.md every 10 min.
  - E16: smoke 25347129 RUNNING (fixed code), chains 25347130/31 afterok; watcher w_E16 25346416 (+ 25346533); after
    FINAL_DONE, succ.sh runs R16 (damped first pass → strong heater) and R16b (E21: item 2 off counterpart).
  - E17: smoke 25347133 pending on the GPU quota (fixed SETUP gate), chain 25347134 afterok; watcher w_E17 25346417
    (+ 25346532); after FINAL_DONE, succ.sh runs R17 (decision recorded; E22 not written).
  - E19: GPU 25347152 (nice 400) → tables 25347153 (afterany); watcher w_E19 25348071.
  - Every watcher self-resubmits every 3.5 h (cap 40 generations ≈ 6 days), resubmits missing chains/smokes, and
    never cancels. Nothing on the cluster needs an agent to finish and produce its tables.
- Still owed once the socket is back (resume checklist, in order):
  1. one poll (sup/poll_all.sh): queue, markers, STATUS.md files, WATCH.log tails, SUCCESSORS.md;
  2. fetch E15 strong-heater entries + E15_tables.md/plots from the final job → complete report/E15_report.md §5 and
     confirm/revise the interim verdict §10 (candidate = E1 with item 2 off; needs the strong-heater Run D at 450 h);
  3. E16/E17/E19/E21 tables → their report/E1x_report.md (skeletons prepared on the laptop today);
  4. WENO tangent redeploy (sup/deploy_weno.sh; refuses while an E15/E16 job runs) — only after E15 and E16 end;
  5. successors from the results (larger-M probes where cells converge; κ′ preconditioner work on the strong heater
     past its limit; E22 if R17 says switching is the stall).
- 09:58 Laptop-side work done while the socket is stale: report skeletons written from the specs
  (experiments/E16_positivity_and_heat_limit/report/E16_report.md, experiments/E17_tgv_linear_weights/report/
  E17_report.md: definitions, run tables with every required field, encoded-successor rules, pending markers).
  Laptop processes: one python (PID 8388, the E18 study) and another agent's ssh — not touched. No ORCD attempt made.
  Supervisor session ends here; resume with the checklist above once the socket is restored.
- 10:02 Coordinator: socket refreshed by the user; another agent bulk-fetches E15/E16/E17/E19/E20/E21 into the local
  study folders (do not duplicate). Resumed from the checklist.
- 10:04 First poll over the refreshed socket HUNG: timeout 150 s, rc=124, zero bytes (not even the date line). Per the
  binding rule: no retry, no login attempt, ORCD work stopped; notice at the top of this log. Likely cause: the bulk
  fetch saturating the one multiplexed connection; the cluster itself is detached (watchers, chains, encoded
  successors) and needs no agent. Laptop-side continuation: wait for the local copies to land, then build the tables
  and the verdict from them.
- 10:28 Socket refreshed again by the user; short spaced calls only (a fetch agent is bulk-copying). Queue: only
  w_E17 (25379113 + successor). Markers: E15 FINAL_DONE + SUCC_DONE + WATCH_COMPLETE (e15_final 25367093 ran); E16
  FINAL_DONE + SUCC_DONE (chains 25347130/31 completed in 51 min / 2 h 15, final 25365652); E19 FINAL_DONE + GPU_DONE
  (GPU 25347152 took 10 min 51, 23 entries ok); E21 FINAL_DONE (GPU 25371313 34 min, 12 item-2-off cells incl. the
  gate extra 1250 that E16 ran; end job 25373914). Encoded decisions: R15 none; R16 NONE — the damped first pass does
  not extend the hot bump (largest counting/completed Δt_cond multiple: arm i 200/200, arm ii 3000/3000, arm iii
  200/200 — the PREDICTOR start is what fails beyond 200; u⁰ = u_n completes 3000); R16b submitted E21 as designed.
- 10:30 E17 smoke 25347133 FAILED a second time: the new SETUP gate PASSES (polynomial reproduction 0–1.6e-16; degree 5
  = classical to 0 / 3e-16, orientations left/right), but REF4|TGVL_64 ends "error:TypeError" and everything behind it
  is not_run. Watcher w_E17 idles correctly ("SMOKE_FAIL present"). Fetching the traceback.
- 10:31 WENO tangent wrapper REDEPLOYED to ORCD (sup/deploy_weno.sh: refused-if-running guard passed, backup
  .pre_20261008_* kept, sha 7b17c953…0799 equal both sides, PROVENANCE_weno_tangent.txt appended). From now on every
  new job imports the cancellation-free weight tangent. E17's resubmitted smoke will be the first (its smoke is the
  smoke test before a new chain).
- 10:40 E17 second-failure cause: references ordered before the probe that writes the plan (run_ref p["K"] on None).
  Fixed (order SETUP, PROBE, REF4, REF2 + not_run guard), tests PASS laptop + ORCD, deployed, attempt 2 archived,
  smoke + chain resubmitted (ids below). Incident logged (two E17 smoke incidents in two days → the machine check
  "prerequisites appear earlier in entries()" is added to the rule for future studies).
- 10:43 E17 resubmitted: smoke 25408478 (--nice=300), chain 25408479 (afterok). Queue otherwise empty but w_E17.
- 11:20 Coordinator priorities received (1 E21 contradiction: handled, rerun 25409030 queued, E21 marked invalid for the strong heater until its first-step G0 reads 226.68; 2 E1 acceptance-bound ruling proposal; 3 fair split curves on both heaters = E23; 4 strong heater item 2 off with u0 = u_n = E24; 5 non-monotone strong-heater error = unreconciled, cheap check). Agents launched: E15 final report (incl. T5 ruling proposal and T6 U-21 check), E23 builder, E24 builder; the E16/E19/E21 report agent follows. A bash quoting error delayed the brief files by a few minutes; the agents were redirected to the corrected briefs.
- 10:54 E24 (strong heater 128^3, E15 arm c = reuse item 2 off, with the chord iteration started at u0 = u_n instead of the predictor; one change) deployed (sha-checked) and submitted: GPU e24_gpu 25410104 (L40S 6 h, nice 300, self-resubmitting, cap 6), watcher w_E24 25410105 (E20 watch.slurm gained the E24 case, redeployed). Smoke = one plain arm-c step at 1000 x h_RK3 must reproduce G0 = 226.68 from E15's record.
- 10:55 E23 (fair split curves, heaters only: kappa re-evaluated per SDIRK2 stage, weak heater 1-450 h_RK3 + own max on 2700 h_RK3, strong heater 1-1000 h_RK3 + own max on 9000 h_RK3): deployed + submitted. GPU e23_gpu 25410129 (nice 400, self-resubmitting, cap 6; smoke = E19 arm-ii 100 h_RK3 reproduction to 1e-10 gates the ladder), watcher w_E23 25410130; end job submitted by the last generation. Budget ~1.5 h L40S.
- 11:50 E24 queued detached (GPU 25410104 nice 300 with the G0 = 226.68 wiring smoke first, watcher w_E24 25410105; budget 2–3 GPU-h). E23 queued detached (GPU 25410129 nice 400, smoke = reproduce E19 arm ii at 100 h to 1e-10, watcher w_E23 25410130; budget ~1.5 GPU-h; heaters only, weak heater ladder 1…300, 450 + own max, strong heater 1…450, 1000 + own max). E16/E19/E21 report agent launched. watch.slurm now carries E19/E23/E24 cases (both agents' edits present).
- 12:00 E15 FINAL report written in place (report/E15_report.md, 636 lines; analysis_code f1–f6 with .out files). Verdict §10: heaters — adopted configuration DO NOT ADOPT (answer check 0/30 across both heaters, errors 1.4–2.05× E12); arm c (item 2 off) ADOPT against E12 pending the item-2 ruling (27/30; errors 0.98–1.19× E12 at 0.50–0.83× f); blasts — adopt against E12 conditionally (completes only by accepting 1e-3–1e-2 ‖G0‖ residuals; split 5.7–6.6× cheaper); Taylor–Green — do not adopt. New: every heater readout against the split is provisional (frozen-κ handicap; the E19-scaled estimate makes the fair split 2.7–4.0× cheaper than arm c on the weak heater) until E23; strong heater 1.11×/1.19× of arm c at 10/20 h explained by looser accepted residuals (5.1e-7 vs 3.6e-7; 3.5e-6 vs 2.6e-7). Ruling proposal §9: E1 may accept only if ‖G_k‖ ≤ c‖G0‖, c = 1e-3 on heaters and Taylor–Green (refuses nothing with item 2 off, refuses every artefact seen), c = 1e-2 provisional on the blasts (1e-3 would refuse exactly the steps where E12 failed). U-21: the 10 h strong-heater error is the sum of per-step solve errors left by the 1e-6 clause (predictor 89× further from the answer at 10 h than at 20 h): 0.89–1.20 of the observed error; the deciding run (1e-6 → 1e-8 at 10 h, or predictor τ_P 1e-6) is a stop-rule change → listed under rulings needed, not launched.
- 12:08 Poll: E17 smoke 25408478 PASSED (third attempt); chain 25408479 marching (probe passed 20 h; linear weights). E21 rerun 25409030 (one process per entry): first strong-heater step at 1000 Δt_RK3 reads G0 = 226.68091039 = E15 arm c = E16 arm i; 5 passes, inner [3, 10, 2, 4, 4], ‖G‖/‖G0‖ 2.9e-5, clause E1 — same behaviour as E15 arm c (5 passes, [3, 9, 3, 4, 10], 1.3e-5). The one-process state leak is CONFIRMED as the cause of the invalid first run; the rerun is valid. 1000 and 1500 recorded, 2000 running; the end job rebuilds the tables. E23 (25410129) and E24 (25410104) pending on the GPU quota (watchers running).
- 12:20 Reports written by the agent: E16 (report/E16_report.md: no arm completes AND converges at any Δt_cond ≥ 200 — at 200 arm i has 27/30 steps above 1e-3 ‖G0‖ (max 3.38), arm iii 28/30, arm ii 7/30; arms i/iii lose p at the bump centre in the first update of step 1 for every Δt ≥ 500; the damping is undone at pass 2 (0 new vectors, lands on arm i's iterate); ‖G(u^P)‖/‖G(u_n)‖ = 123 at 200 and 3.5e9 at 3000; strong heater: 1250 Δt_RK3 largest under the 90 % rule, no rung with every step converged, inner its reach 1.5× the control at 1500 where Δt·|λ_N| = 1.39), E19 (report/E19_report.md), E21 hot bump (report/E21_report.md). SECOND E21 LEAK found by the agent: in the one-process first run E16's damped-pass wrapper was installed only for the first entry (install guarded by a one-shot flag; E12's _imports swaps the shim each call), so iii5 at 500/1000/3000 Δt_cond are copies of i5 and 7 of 8 hot-bump entries lack positivity records. Valid: i5 step dynamics at every rung, iii5 at 200. Action: the six entries (i5 and iii5 at 500/1000/3000) + steps archived (E16 results/entries_attempt1_HOT_item2off, steps_attempt1_HOT_item2off); E21's queued generation 2 (afterany on 25409030, one process per entry) reruns them and its last generation submits the end job. Incident addendum written. Rulings needed added by the agent: ratify the ≤ 1e-3 every-step convergence criterion for E16/E21 verdicts; arm ii with item 2 off (not run); E16's entry check on every E21 entry before tables.
- 14:35 Sanaa ruling 1 (2026-10-09) executed by the E26 agent. Verified first on ORCD (read-only): Taylor–Green
  linear-weight chain generation 2 (25410133, pending on the GPU quota): E17 results show ALL_DONE_TGVL_128,
  FINAL_DONE, SUCC_DONE, WATCH_COMPLETE, and `e17_gpu.py --remaining TGVL_128` = 0 (CHAIN_JOBS lists it as the gen-2
  successor submitted 10:55 after the resubmitted gen 1 25408479 finished the case). Start-at-u_n study generation 2
  (25414956, pending): E24 results show FINAL_DONE + END_SUBMITTED + WATCH_COMPLETE, `e24_gpu.py --remaining` = 0,
  `--next` empty. Both had no work: scancel 25410133 25414956 (14:35). Queue after: w_E23 25410130 (+25410440),
  e23_gpu 25410129 pending, e25_H 25422247 / e25_W 25422248 running (successors 25423166 / 25423274), e25_T 25422249
  pending.
- Evening: Sanaa rulings of 2026-10-09 recorded and implemented on the laptop by the E25 band agent (no ORCD runs: our
  scheme is paused on the cluster until order 4 is recovered). RULING A — the floor fail-safe must not be a round-off
  cliff: tolerance band in E25 code/e25_guard.py (BAND["on"], default ON for new studies, OFF = E25 as run): floor ≤ 1e-3
  ‖G0‖ unchanged; 1e-3 < floor ≤ 2e-3‖G0‖ one rescue pass at τ_in/10 (inner cap unchanged), accept if ‖G‖ ≤ 1e-3‖G0‖ or
  E1 + guard, else fail; > 2e-3 fail. Unit tests 59/59 PASS. Offline replay of logged numbers (not a run): the band fires
  on the 3 failed strong-heater 1000 h_RK3 step-2 floors (1.029e-3; rescue must cut ‖G‖ by 2.9 %), outcome unknown until
  the GPU run; the blast 64³ 2 h failure (floor 9.6e-3) still fails. RULING B — hot conduction bump: u⁰ = u_n + item 2
  off + E1 guard 1e-3 ADOPTED as the hot-bump family default (E25 FAMILY_DEFAULTS; heaters keep the predictor start).
  Both to be rechecked with the new weights after order 4: E25 spec/BAND_VALIDATION_TODO.md (ready to run, not queued).
- 21:50 HEARTBEAT (weekend checker, read-only; nothing resubmitted, nothing killed).
  ORCD (socket orcdw up): RUNNING e27_GA 25454278 (node3507, 48 min), e27_GB 25456783 (node4102, 7 min). PENDING
  e27_GA 25454757 + e27_GB 25457071 (Dependency = gate chain successors), o2_SD 25456782 + o2_S5 25456294
  (QOSMaxGRESPerUser, nice 1000, behind the gate). GPU use 2 / 2 (mit_normal_gpu per-user limit gres/gpu=2).
  sacct last 6 h: no FAILED / TIMEOUT / OOM / NODE_FAIL. Five 4-s e27_GB completions 21:28-21:33 (25455528, 25456415,
  25456460, 25456562, 25456648) + cancelled 25456752 = the self-reported "empty-successor spiral" (E27 LOG incident,
  fixed). o2_S5 25455616/20/46 cancelled = the nice-1000 resubmission (logged).
  E26 comparators: COMPLETE on ORCD (FINAL_DONE, GROUP_DONE_T/W/H/B, remaining 0, e26_end 25450427 built
  report/E26_tables.md, 0 STOP items, order_diag 20/20). No resubmission needed. Laptop copy stale: E26 LOG.md last
  line 15:22 and report/GATE_status_auto.md (20:56) still says GROUP_DONE False - no live agent to pull/log the results.
  Recorded outcomes worth a look: SPLF|H1_128 (corrected split own max, strong heater) = nonfinite; DIAG|TGVL_128 x2..x20
  'tight' = failed_step (consistent with Part B' fact 1: 1e-10 |G0| unreachable, FD floor 3e-10..1e-9).
  Gate: GATE_STATUS.md does not exist yet -> not PASS. Taylor-Green 128^3 pe_run order 3.64 (10->20), but 150x fails
  at step 1 (floor 7.7e-3 |G0|) and strong heater 1000 h fails at step 1 (floor 0.020 |G0|); heater ladders pending.
  Orders recomputed from error pairs: O1 table rat 2.43, kex 3.34, r2_4443 3.60, pe_run 3.64, pe_r2 3.62, pe_pfloor
  3.66; gate ladder 10->20 3.64, 20->40 4.77; O2 converged solve 2.69 / 3.67; developed start 2.04 / 3.61, running
  2.90 / 2.45 - all match the tabulated values.
  Anomalies: (1) LOG timestamps ahead of the wall clock: E27 LOG "~22:45", "~23:00", Part B' item 2 "~22:40", E28 T1
  "22:00", all written before 21:50 EDT - lane times are unreliable. (2) O1_tables: pe_r2 and pe_pfloor 10x error
  rows are identical to 3 digits at all 10 window points (different clause counts, different denominators claimed) -
  check the pfloor denominator really differs from the 4443 one. (3) Laptop saturated: CPU load 93 %, 1.0 of 16 GB RAM
  free, ~20 python processes (E28 T1/T2/T3/T4/T7/T8 streams, E29 p5_inner_diag + p3_states); t2_comp wave_rest_h1000
  PID 20136 alive since 15:32 (6 h 20 min). E28 T1 already reported that load drift corrupted wall benchmarks; any
  laptop wall-second cost measured now is load-contaminated.
  Last entries: E27 21:36 (O2 group SD drift/reset/recomp/tight submitted; S5 behind it), O1 tables 20:53, Part B'
  21:11, E29 21:46 (true-residual standing rule; CFL 4/8 re-check arms running), E28 21:48 (T1/T4/T8 false-convergence
  re-solves with true_check running). No lane silent > 3 h except E26 (finished, unlogged).
- 00:50 HEARTBEAT (weekend checker, read-mostly; nothing submitted, nothing killed).
  ORCD (orcdw up, 00:48): RUNNING gate chain A2 e27_GA2 25464139 (Taylor-Green 64^3 + weak heater; node3207, started
  00:18) and chain C e27_GC 25464140 (hot bump; node4206, started 00:47). PENDING e27_GA2 25466774, e27_GC 25468512
  (Dependency = successors), o2_S2 25462558, o2_SD 25462669 (QOSMaxGRESPerUser, priority 256.5k < e27 257.3k). GPU 2/2.
  Queue order honoured: A2/C were submitted 23:39; at that time the 2 GPUs held o2_SD 25456782 (started 23:16, before
  A2/C existed) and e27_GB 25456783; A2 took the GB slot at 00:18, C took the o2_SD slot at 00:47. No O2 job started
  after 23:39. sacct 4 h: no FAILED/TIMEOUT/OOM/NODE_FAIL; cancellations 25457071 (e27_GB), 25460787 (o2_S5) = owners.
  Split replay 25457845: done 22:43, synced and logged by the E26 agent at 22:44 (sha re-verified now). Verdict: the
  conduction SDIRK2 solve, not RK3, makes the negative pressure: strong heater 2898 h_RK3 -> conduction HALF 2 (208
  cells, min T -0.374 at the centre, Picard unconverged 9.4e-3 after 3 updates); hot bump one 3.00e-3 step ->
  conduction HALF 1 (480 cells, min T -0.668 at the centre, Picard 2.9e-2). Density positive throughout.
  Laptop: 17 python processes, 0.45 / 15.5 GB RAM free (tighter than at 21:50), CPU snapshot 1 %. t2_comp
  wave_rest_h1000 PID 20136 alive since 15:32 (9 h 16 min).
  Gate: GATE_STATUS.md exists (00:03), IN PROGRESS, candidate pe_run. Taylor-Green 128^3 10->20 3.64 (recomputed:
  1.777e-9/1.422e-10 -> 3.64), floor-free 3.86 / 3.46; strong heater order ~1.0 for every set (case-limited;
  recomputed 0.98), interpretation (a) = decision for Sanaa. Orders re-derived from error pairs: S5 2.21/2.77/3.74,
  fit A M^2 + B M^4 consistent, 1D kappa T^3 3.73/3.68/2.54, kconst 3.74/3.87/3.92, linear 3.73/3.86/3.72 - all match.
  Anomalies: (1) GATE_STATUS "2.16 (80->120)": the 80x cell ends at 400 h, the 120x cell at 360 h (different end
  times); from the tabulated cells the ratio gives 2.45, not 2.16 - either a common checkpoint was used (not stated)
  or it is wrong; label or drop it. (2) Lane timestamps still ahead of the wall clock: E27 LOG "~03:30/~04:00/~04:30",
  Part B' item 6 "~05:30", all written before 00:48 EDT. (3) Earlier pfloor/pe_r2 identity flag resolved (LOG 21:59:
  different poles and set shas verified).
  Activity: E27 LOG 23:52, Part B' 00:24, E29 00:36 (single-Horner A_lin, fixed-window ladder after the
  different-end-time incident), E28 00:15. No lane silent > 3 h with work pending.
- 03:50 HEARTBEAT (weekend checker, read-mostly; nothing submitted, nothing killed).
  ORCD (orcdw up, 03:47): RUNNING temperature-form gate chains e27_GT2 25473068 (strong heater, node4108, since 02:53;
  now LOCK|H1_128|x90) and e27_GT3 25473069 (weak heater, node3508, since 03:41; NEW|Q1a_128|x10|g failed_step at
  step 198, G/G0 0.426, same as production 6c -> consistent with "T form does not rescue"). PENDING
  (QOSMaxGRESPerUser): e27_GTP 25478687 (pe_pfloor + T form reserve), e27_GT1 25474983, e27_GC3 25474758 (successors,
  likely empty: their chains reported remaining 0), o2_STALL 25475617 (priority 256285 < gate 257185); e27_GT3
  25478908 / e27_GT2 25476194 = Dependency successors. GPU 2/2, both gate. No O2 job started after 02:10 (last O2
  start o2_CG 25468579 at 01:42); O2 is at <= 1 GPU. sacct 4 h: no FAILED/TIMEOUT/OOM/NODE_FAIL; cancellations are
  owner cancels (O2 chain re-heads, GT first submission). GPU-visibility asserts ('not an L40S: cpu') in the last 3 h:
  0 (the one in the 6 h log window is e26_splfdiag_cpu 25457959, 22:13, CPU partition; the C2 case at ~01:40 was
  already requeued as C3 and is now asserted at job start).
  Gate: GATE_STATUS 03:39 IN PROGRESS (candidate pe_run + T-form 6c). Orders recomputed from error pairs at common
  times: TGV 128^3 10->20 3.64, 20->40 4.77, 40->80 2.40, 80->120 at 240 h 2.16 (common checkpoint now stated:
  00:50 flag resolved); floor-free 3.86 / 3.46; running 1.71 / 2.27; strong heater 0.98 / 1.00 / 1.02 / 1.00; weak
  heater 50->90 0.95, 100->300 1.04; hot bump 50->100->200->500 1.21 / 1.06 / 0.88; GATE_T TGV 20->40 4.65
  (1.638e-9 -> 4.10e-8). All match.
  Laptop: 0.68 / 15.8 GB free. Python: E29 p4_ladder 30888 (1.08 GB private, 528 CPU-s), p5_inner_diag diag11 21944
  (0.82 GB, 46 CPU-s), E28 t7_recheck 17284 and t8_march 29428 (0.6 CPU-s each since ~01:00). CPU-time unchanged over
  a 20 s sample for all four -> NO laptop cell is computing. E29 ladder win36_peT: last cell finished 02:41 (CFL 1 AC,
  35/35, err 3.13e-5), idle at its 0.8 GB gate since. heat-1000 reference pid 20136 has finished (comp json 03:04).
  Anomalies: (1) LAPTOP DEADLOCK: diag11 (21944) was to be stopped "after its current cell" (A1 incident 03:27,
  watcher logs/kill_diag11.log empty), but it is idle - apparently itself waiting at P4.wait_ram before its next cell
  (p5_inner_diag.py line 23) - while holding 0.82 GB; the ladder waits for 0.8 GB, E28 T8 waits for 1.5 GB. The
  watcher will not fire; the INCIDENT_LOG entry "diagnostic stopped" is not yet true. Owner (A1) action needed.
  (2) E28 LOG 03:16 says T8 "kept running"; it is RAM-gated (t8_ramgate 1.5 GB) and has not computed since ~01:00.
  (3) E27 LOG 03:38: "TGV 2-120x 0.1-1 %" vs the same line's 20x 1.638e-9 vs 1.777e-9 (7.8 %) and 40x 4.10e-8 vs
  4.84e-8 (15 %): the 0.1-1 % range does not cover 20x/40x (solve-error-inflated cells); wording to fix.
  (4) Part B' items 4-6 still stamped "~03:30/~05:30" (known, 00:50 flag).
  INCIDENT_LOG: weekend entries already committed by A1 in 2f4d856b (03:50, no trailer); nothing left to commit.
  Activity: E27 LOG 03:38, GATE_STATUS 03:39, Part B' 02:29, O1_tables 20:53 (no new O1 table since; GATE_STATUS
  carries the numbers), E29 03:27, E28 03:16. No lane silent > 3 h with work pending (E29 ladder cells 1 h 9 min idle).
- 13:09 HEARTBEAT (weekend checker, read-mostly; nothing submitted, nothing killed, no ORCD login attempted).
  ORCD UNREACHABLE: socket expired, needs Sanaa Duo re-auth. `ssh -O check orcdw` (local probe only): no control
  socket. E27 code/orcd_call.sh (new, 13:06) wrote results/ORCD_DOWN at 13:06:41 after one "Permission denied" login
  and now refuses further calls. Job states since 03:50 (GT2/GT3, GTP 25478687, o2_STALL 25475617) are UNKNOWN; no
  squeue/sacct this round.
  LAPTOP SLEPT ~04:03 -> 13:04 (Kernel-General time-change events 13:04:27; no file written by any lane 04:02-13:04;
  T8 log shows "wave_m03_h30 cg5 CFL 8: cell wall cap after step 12, wall/step 2707 s" = the sleep was counted as wall
  time, a sleep artifact, NOT a result). That gap explains why every lane has been silent for 9 h; no agent stall.
  Laptop now: 0.8 GB free at 13:06, 2.3 GB at 13:09. Python (20 s CPU delta): E29 p4_ladder 30888 (1.05 GB private,
  +30 CPU-s, computing), E28 t7_recheck 38808 (wave_rest_h1000, +16 CPU-s, computing), E28 t8_march 12944 (started
  13:05:53, wave_m03_h30 cg7, +16 CPU-s, computing). diag11 21944, t8 29428, t7 17284 and the heat-1000 reference
  20136 are gone (20136 finished 03:04). The 03:50 RAM deadlock is resolved (A1 stopped diag11 at 03:50).
  Gate: GATE_STATUS unchanged since 04:01, IN PROGRESS (pe_run + T-form 6c). Orders recomputed from error pairs: TGV
  10->20 3.64, 20->40 4.77, 40->80 2.40, 80->120 at 240 h 2.16; floor-free 3.86 / 3.46; T-form 20->40 4.65; strong
  heater 10->20 0.98, 90->450 1.00; weak heater 50->90 0.95; hot bump 1.21 / 1.06 / 0.88. All match. The orders above 4
  (4.77, 4.65) are labelled "production/solver-inclusive, not a scheme order" in GATE_STATUS and LOG: OK.
  New numbers (laptop, solver-inclusive, small grids): E29 win36_peT (pe_run, Taylor-Green 16^3) AC k=2 face CFL 1
  3.13e-5 (= HT = H to 3 digits), CFL 2 4.78e-4 -> 3.93 (compare option-B win36 3.94). Caveat: 35 vs 17 steps (M 7.5
  vs 14.9) -> state the common end time before calling this an order. E28 T8 wave_m03_h30 cg5 CFL 2 9.86e-4,
  CFL 4 8.97e-3 -> 3.19; CFL 16 fails at step 1 (floor); cg7 CFL 2 = cg5 to 3 digits. E28 T7 recheck wave_rest_h1000
  CFL 8: H / F2 / F2a hit the inner cap with true relative residual 12 / 3.4 / 2.2 (the solve does not converge).
  Anomalies: (1) the ORCD auth failure at 13:06 = one failed login (fail2ban risk); marker now blocks retries. Every
  lane must stay off ORCD until Sanaa re-auths. (2) The T8 CFL 8 "wall cap" must be rerun, not recorded as a ceiling.
  (3) Laptop wall seconds measured across 04:03-13:04 are void (cg7 CFL 2: 1.6 s/step vs cg5 0.3 s/step).
- 15:50 HEARTBEAT (weekend checker, read-mostly; nothing submitted, nothing killed).
  ORCD back (orcd_call.sh, 15:47; ORCD_DOWN markers gone). RUNNING: e29_A1 25508545 (mit_normal, node4205, 46 min),
  e29_A1L 25510245 (preemptable, 1 h 45), e30_B 25509943 (preemptable, 1 h 58). PENDING mit_normal: e27_C1k 25518542
  (nice 100), o2 single entries 25516999-25517011 (nice 500; TL 25517012-15 afterok), e30_C1 25516555 / e30_C2 25517352
  (nice 800), e29_A1 25515116 (dependency). PENDING preemptable (Priority): e30_A 25510106 (nice 0), e27_C1h/C1i (100),
  o2_STALL 25508752 / o2_P2 25508753 (1000); dependency e29_A1L 25510304, e30_B 25510271 (nice 0). mit_normal 1/2 GPUs
  at 15:47 (C1j 25516932 ended 15:44; C1k next). sacct since 13:00: only failure e29_A1 25508416 (13:34, 2 s, "NO GPU
  visible to JAX: refusing" = the start assert worked; rerun). C1d 25511095 KeyError 'Jfn' (14:07) = fixed code bug,
  rerun 25511225 COMPLETED. No TIMEOUT/OOM/NODE_FAIL. Preemptable progressing: e30_A, C1b, C1d, C1t, C1prof COMPLETED.
  O2: last job START 13:31 (o2_STALL normal); its chains pending 2 h 05 -> not yet starved (> 3 h at ~16:30).
  Laptop: 2.07 / 15.45 GB free, ZERO python processes: E28 streams gone, E29 laptop ladder finished (LOG 15:15 table +
  15:29 tau_ac/heater arms written; heater window ladder "relaunched" 15:29 is NOT running now - check it finished).
  Recomputed: E27 Taylor-Green starters at 400 h 10/20/40/80x RK3 3.62/4.73/2.58, ts2 4.18/3.17, tsr 4.73/2.59, ts1
  2.96/3.78/2.83 (match); C1 cg4 -11/-14 % f, -9 % wall, 90 h +4.6/+7 % wall (match). E30: cloud 3.84/3.95/3.82, 2->5
  2.59; KH 2.17/1.79/2.19/2.90/3.33; TG-P3 4.01/3.96/3.88/3.63, 2->5 0.08 (flagged by R1); cost cloud 1156 f/18.1 s
  split -> 0.64/0.79 (as run), TG-P3 0.54/0.92 (start excluded; as run 0.60/0.95), KH 1.04/1.63 (match).
  E29 GPU 80x ac k=2 -21 % f / +32 % wall (match).
  Anomalies: (1) E30 blast RK3 "order 1.09, reference error 4.5e-5": errors are measured vs RK3 h/4, so the ratio of
  e(h)-e(h/4) to e(h/2)-e(h/4) = 2.13 implies (1+2^-p)/2^-p = 2.13 -> p ~ 0.2 and reference error ~3e-4 (order 1 would
  give ratio 3.0). The blast reference is not converged; every blast error (1e-4) is below it. Other cases pass this
  check (cloud p 3.00, KH 2.9, TG-P3 3.0). (2) E29 GPU ladder 10x 1.08e-9 vs 20x 1.13e-9 (order ~0.07): a ~1e-9 floor
  at K = 1200 not labelled (RK3 3.34e-12). (3) E29 laptop orders 2->3 / 3->4 quoted 3.78 / 2.96; from the errors with
  M ratio 1.5 / 1.333: 3.73 / 2.91. (4) R1 preemptable gen-2 links e30_A 25510106 / e30_B 25510271 at nice 0 outrank
  C1 (100) and O2 (1000) there, against the priority order (R1 last; "at most 1 GPU, nice 1000"); R1 can hold 2
  preemptable GPUs. (5) LOG 14:31 / WEEKEND line 14:32 cost ratios (2.47x / 3.3x wall) do not say start included; the
  C1 tables do ("(a) as run incl. the starter").
  INCIDENT_LOG: no uncommitted edits; nothing to commit.
  Activity: E27 LOG 15:41, C1 tables 15:44, E29 LOG 15:40, E30 tables 15:43 / LOG 15:21, O2 lane report 14:49,
  GATE_STATUS 13:25 (unchanged, FAIL-BEST provisional). No lane silent > 3 h with work pending.

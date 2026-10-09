# E12 log (coordinator events)

- 2026-10-07 15:10 EDT: background read (E11 FULL_REPORT Parts 0, 7–9, 12; PENDING_RESULTS; E10 step-C code and
  CONFIG; E8 step/worker/paths; E9 A2.5 Arnoldi code).
- 15:25 EDT: one probe of ORCD through orcdw: OK. ORCD E8/E10 code sha256 = laptop for every file. Deciding runs v2
  (25167230 running, 25173319 pending) untouched. Track D-6c 25166991 COMPLETED (successor not in the queue at the
  probe). Pool: 753 GB free. TGV 128³ state verified (E5 VSTEP pass).
- 15:40 EDT: spec/SPEC.md written (request verbatim + concrete choices: M_th rounded down 70/36/11/22; T_end = smallest
  common multiple of the M's ≥ 20·max M: 1400/1800/1100/1100 h_RK3; blast arm b clears the GCRO kept space at each
  refresh).
- 15:55 EDT: code/e12_gpu.py, e12_chain.slurm, e12_smoke.slurm, deploy_e12.sh written; PROVENANCE.md with sha256.
  No laptop JAX available: tested on the laptop only for syntax, the plan and the would-fail rule; the GPU smoke is the
  gate.
- 16:00 EDT: deployed (6 files, sha256 equal both sides). Submitted smoke 25189169 and the four case chains
  (Taylor–Green 128³ 25189171, blast 128³ 25189172, Taylor–Green 64³ 25189173, blast 64³ 25189174), each afterok on
  the smoke and gated by results/SMOKE_PASS.
- 16:05 EDT: USER ORDER on cost reporting: exactly two cost columns (theoretical f-count; plain wall seconds, warm-up
  excluded). spec/SPEC.md §B10 added. Split method counted as 3 per flow step + 0.012 n_Lκ (not 3(1 + t_fheat/t_f)).
  No code change needed.
- 16:15 EDT: USER RULINGS AND PLAN CHANGES received (stop rule; M_th arm dropped for a 20-step bisection probe M_obs;
  heaters added and run first; new ladders; split on the same Δt ladder + own max step; observed-order reference
  certificate per case and M; heater 6c test arms past the cap; two-column cost). spec/SPEC.md Part C written; the
  ruling appended to E11 LOG.md.
- 16:17 EDT: CANCELLED my own pending case chains 25189171 (Taylor–Green 128³), 25189172 (blast 128³),
  25189173 (Taylor–Green 64³), 25189174 (blast 64³): they encode the superseded plan (M_th arm, old stop rule). The
  smoke 25189169 is left running: it tests the reference/split/new-scheme machinery that the new plan reuses.
- (Times above were estimated from the ORCD clock; laptop clock: probe ~15:25, submit ~15:34, rulings ~15:45.)
- 15:54 EDT: smoke v1 (25189169, 11.5 min) recorded: references, split runs and the Taylor–Green 64³ march fine;
  blast 64³ at 10× arm b non-finite before the first solve (f at the predictor). Verdict "fail" by the v1 rule (status
  nonfinite) — a physical/solver outcome at 10×, not a code fault. Results copied to results/smoke_v1/.
- 15:55–16:05 EDT: v2 code written for the rulings (S0Ruling stop rule swapped into StepR; 20-step bisection probe;
  heaters with V1235/τ_in 3e-2/6c and item-5 memory; separate resumable h/4, h/2, RK3 entries; split on the ladder;
  heater test arms (a) second exact-L correction, (b) coupling in the CG factor; e12_tables v2).
- ~15:57 EDT: v2 deploy HUNG on orcdw (> 20 min, empty remote sha list); another agent's 5-h-old ssh sessions also
  hung. Killed my own local ssh only; no login retried. HARD BLOCKER: socket stale. Incident logged.
- Found while waiting: smoke v1 timed JIT compilation inside the start interval (36 s for 10 RK3 steps). Fixed in v2
  (warm-up before the timer). Incident logged.
- STATE AT HANDBACK: nothing of E12 running or queued on ORCD. v2 not deployed (remote may hold a partial deploy; no
  job uses it). To resume after `ssh -O exit orcdw; ssh orcdw`: `bash code/deploy_e12.sh` (full payload,
  sha-checked), then run code/submit_v2.sh on ORCD through orcdw (smoke2 + six case chains, heaters first).
- 17:16 EDT: socket refreshed by the user. One probe OK: ORCD held the v1 files only (no partial v2). Full v2 payload
  deployed, sha256 equal both sides (6 files). Submitted smoke2 25199172 and chains (afterok smoke2): weak heater
  25199173, strong heater 25199174, Taylor–Green 128³ 25199175, Taylor–Green 64³ 25199176, blast 64³ 25199177,
  blast 128³ 25199178.
- 17:43 EDT: smoke2 25199172 PASSED (24 min). Chains released (pending on priority).
- 18:09 EDT: weak heater chain 25199173 running (node3203); the other five chains wait on QOSMaxGRESPerUser (per-user
  GPU limit), so the cases run largely in sequence. Weak heater probe recorded (M = 90 passed: 19 of 20 by 1e-6).
  Heater test arms recorded with status base_failed: at the chosen M the 6c base step hit the pass cap at step 1
  (fails under the ruling), so the lockstep test has 1 step (arms: answer ratio 0.040 and 0.038, both also capped).
  Weak heater reference h/4 started.
- ~18:50 EDT: USER DECISION (binding): ruled stop rule stays everywhere; ADD the repaired-S2 arm on both heaters.
  spec/SPEC.md Part D. Code: S2Repaired + stop_rule_factory (main arms get exactly S0Ruling, behaviour unchanged),
  make_s2_class (cached history L products), NEWS2 entries gated on results/SMOKE3_PASS; e12_smoke3.slurm; tables:
  S2 vs ruled section. The running weak-heater chain is not changed (its entry list is unchanged until SMOKE3_PASS).
- ~18:55 EDT: v2.1 deployed (8 files, sha equal). Smoke3 25206351 submitted (S2 arm, weak heater 64³). Weak heater chain: references and RK3 done, split ladder running.
- ~19:10 EDT: USER ORDER: all costs measured. Code: counted_rhs / per_call_counts / verify_runtime_counts, RK3c,
  SPLc, SPLFc entries (replace RK3/SPL/SPLF in the plan), counted start interval, predictor B applications counted.
  SPEC Part E. Smoke3 (still pending) now also exercises RK3c/SPLc/SPLFc on the weak heater 64³ and checks traced =
  run-time counts. The weak-heater formula-count RK3/SPL entries already on disk are kept as superseded.
- ~19:20 EDT: RK3c/SPLc/SPLFc listed only after SMOKE3_PASS (so the running weak-heater chain goes on with its new-scheme ladder; untested code does not run in the main chain). Tables: new-scheme f-count uniform n_f + 0.055 n_L + 0.012 n_Lκ for all entries (weak heater 10× and 20× were recorded before the predictor count was added); predictor operator applications listed separately where recorded.
- 19:24 EDT: WEAK HEATER chain done (ALL_DONE_Q1a_128): probe, test arms, references, formula-count RK3/split (now
  superseded), new-scheme ladder 10/20/50/90/100. Strong heater chain 25199174 running (probe: 600× and 500× fail).
- 19:26 EDT: queue reorder for the user's priority (heaters first): CANCELLED my own never-started pending chains
  25199175 (Taylor–Green 128³), 25199176 (Taylor–Green 64³), 25199177 (blast 64³), 25199178 (blast 128³) and
  resubmitted them as 25208806 / 25208807 / 25208808 / 25208811, submitted after smoke3 so that smoke3 is older in the queue (higher age priority). They carry NO dependency on smoke3 and need none (correction 19:50: earlier wording 'behind smoke3' meant queue order only). Weak-heater resume chain 25208805
  (afterany smoke3) runs the measured RK3/split and the S2 arm once SMOKE3_PASS exists.
- ~19:45 EDT (user going offline; ONE ORCD batch): deployed e12_chain.slurm v2.3 (+ unchanged e12_gpu.py, tables,
  plots, PROVENANCE), sha256 equal both sides for all 5 files. Chain changes: (1) exits if another job of the same
  case is RUNNING (it picks up new entries itself), so resume jobs cannot double-run entries; (2) loud WARNING in the
  log when SMOKE3_PASS is missing (S2 arm and measured RK3/split not listed), with the SMOKE3_FAIL reason; (3) every
  chain end rebuilds report/E12_tables.md and report/plots on ORCD (matplotlib 3.11.2 present in env), so the last
  chain leaves the final tables laptop-free. Queued strong-heater resume 25209138 (afterany smoke3 25206351; smoke3
  always exits 0, so afterany = afterok; the pass marker is checked by the entry gating and warned about). Already
  queued: weak-heater resume 25208805 (afterany smoke3), strong-heater successor 25207855, Taylor–Green 128³
  25208806, Taylor–Green 64³ 25208807, blast 64³ 25208808, blast 128³ 25208811. Every chain queues its own afterany
  successor at start while entries remain (guard 5 h, generation cap 12). The S2 arm needs no separate submission:
  the heater chains list it once SMOKE3_PASS exists.
- ~19:50 EDT (one ORCD batch): strong-heater clash check. The two pending strong-heater jobs (25207855 afterany
  25199174; 25209138 afterany smoke3) are guarded by (a) the same-name RUNNING check at chain start and, now, (b) an
  atomic per-case lock (mkdir results/LOCK_<case>, holder job id inside, stale lock taken only if its holder is not
  running, removed on exit). Deployed e12_chain.slurm sha 4965f428…af02, equal both sides. Entries are also written
  atomically and recorded entries are skipped, so a second job never redoes a recorded cell. No re-queue needed.
  Fetched the weak-heater results (17 entries).
- ~20:00 EDT: interim weak-heater tables written (report/E12_interim_weak_heater.md, code/e12_interim_q1a.py); report status updated.

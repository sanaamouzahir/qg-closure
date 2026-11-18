# cs16 -- conduction-strength (kappa0) sweep, HERM vs HERMES, LOG

## 16 Nov -- build, probe, dry runs, Job A
Spec: coord/cs_build_spec.md + Sanaa's rulings (16 Nov). Branch cs-20261116 off wp-20261116; new files only.

Rulings in force:
- kappa0: TGV 0.1 0.2 0.252 0.317 0.4 0.8; KH 0.0101 0.0336 0.0502 0.075 0.112 0.373. Endpoints reused (TGV 0.05 / KH 0.003
  = wp16 run_1; TGV 1.242 = TGC_64 g10s records, no HERMES; KH 1.242 not run).
- Stage 1 (Job A, approved 16 Nov): build + references + price tables + q probe for TGV (all 6) and KH 0.0101 0.0336
  0.0502 0.075. KH 0.112 / 0.373 LEFT OUT for now. Stage 2 (HERM / HERMES ladders) waits for Sanaa's go on the q table.
- HERMES = round-5 champion (zm 6ae0b75c..., unmarked 01cd5f9e...): round 6 (29351947) had not finished (requeued at its
  6 h limit). Every new kappa0 is OUTSIDE the net's training range.

h_RK3 probe (job 29391773, alone on the L40S): h at u(0) and at the parent's developed start with kappa swapped. Findings:
- ljc's h rule at the parents' own state and kappa0 gives 1.91 x the stored parent h (TGV and KH): the new cases' h are
  on ljc's (TGC's) scale; dt / h_RK3 is NOT comparable with the endpoints -> every table in absolute dt.
- The developed-state estimate is ~17 % high vs TGC_64's own record (1.242: 3.29e-5 vs 2.80e-5).
- KH u(0) is ~16 x stiffer than its developed state: the fixed-step spin-up (ljc rule) cost 2-22 h per KH case.

Deviations (Sanaa 16 Nov, cost cuts):
- (b) ADAPTIVE spin-up (cs_case.spinup_adaptive): same stability rule h = 0.9 x 2.51 / |lambda_max(J(u))| (40 power its,
  seed 7001, operators traced at dt 1.0) re-measured every 1000 steps; step = the adopted h, re-adopted and the stepping
  operators rebuilt when the measured h is below it or > 1.10 x it; last step lands on t0. ljc's rule: fixed step
  t0 / ceil(t0 / h(u(0))).
- (c) Reference (cs_ref.py): RK3 h/4 over the FULL window (unchanged); the h/8 and h/2 self-convergence legs over the
  sub-window c = 0 .. min(2000, W) h_RK3 only; observed order + Richardson error (8/7)|h4 - h8| at the sub-window end,
  linear-growth extrapolation to T beside it (labelled ESTIMATE); grid points after the sub-window carry None.
- Window: the spec's fixed physical window W = round(2000 x h_parent / h_RK3) (not 2000 own h).
- Price table for nof's in-run cost (ljc.prices) + the g7 feature-build key (cs_prices.py; excluded from cost). Headline
  cost = the V2 table (cs_table.py = wp_table.py), HERMES families at 3 dts of the q-probe rungs (smallest, middle,
  largest); its sample states computed in the packed phase (cs_samples.py, rcs.gen_states).
- q probe: HERM (g10p) --max-steps 3 at 13 rungs per case = wp16's ladders interleaved by sqrt(2) (the same physical dt
  as the parents: same T_phys).

Dry runs (mit_preemptable): 29392052 / 29396349 (fixes: HERMES unpriced, dry rung rule; INCIDENT_LOG), 29399238
(tree d7209617, TGV 0.1 + KH 0.075, every task type incl. the full table step: all rc 0), 29401525 (tree eb758c0e,
allocator peaks at the production caps). Allocator peaks (polled): setup 0.96 GB, reference 1.56, samples 1.51,
prices 2.55, HERM / HERMES / q 1.51, V2 table 3.2 (alone). Caps (1.8 x peak, L40S 47.7 GB): 0.085 (4.05 GB) for setup /
ref / samples / q; 0.10 (4.77 GB) for prices; 0.95 for the tables (alone). The 4.3 GB nvidia-smi process of dry 2 was
the prices task at cap 0.085 (XLA's pool grows to the cap; its allocator peak is 2.55 GB -> 1.8 x = 4.59 GB > 4.05: cap
raised to 0.10).

Job A READY, NOT SUBMITTED (Sanaa 16 Nov: mit_normal_gpu only, submitted when round 6 29351947 or HERMES-long B 29385643
is gone from squeue). Tree s5_trees/ca9b3088 (commit ca9b3088071bc18d4d639a6985f8d5a77ce69d6e; this LOG addendum is a
later, text-only commit), RUN /orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1 staged (TREE, INPUTS, RUN_INPUTS 16 files,
CODE_SHA256 14 files). Before submitting: squeue (<= 5 jobs; no mit_normal_gpu slot unless one of the two is gone).
    T=~/s5_trees/ca9b3088/Stable_implicit_ML_augmented_time_integration_scheme; RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
    sbatch -p mit_normal_gpu --time=06:00:00 -J cs16_A -D $RUN -o $RUN/log/slurm_%j.out --export=ALL,RUN=$RUN,S5_CODE_ROOT=$T,CS_MODE=build,CS_NPROC=10,CS_QSTEPS=3,CS_MF_SETUP=0.085,CS_MF_REF=0.085,CS_MF_PRICES=0.10,CS_MF_SOLVER=0.085,CS_MF_TABLE=0.95 $T/experiments/S5_3d/nn2_inloop1/cs16/cs.slurm
(cs.slurm carries the L40S gres, the 14-node exclude, -c 16, --mem 160G, --requeue, --signal B:USR1@600; startup:
tree / inputs / code sha checks, il2_env.sh overlay + guard, trace_pool --fail, L40S + GPU smoke.)
Contents: 10 cases x (setup, reference, prices, samples, 13 q-probe runs) = 170 packed tasks (10 at a time, longest
first), then 10 V2 tables alone, then report/qprobe.csv / .md + ladder_proposed.json. Wall estimate 3.5-4.5 h (critical
path KH 0.075: adaptive spin-up ~1 h, reference ~1-1.3 h, q probe ~0.5 h; tables ~0.5-0.8 h); one segment expected.

SUBMITTED 16 Nov (Sanaa: mit_preemptable instead of mit_normal_gpu, same resources / tree ca9b3088 / run_1): job 29411090
(squeue before: hl_B 29385643 running, hl_A 29385642 and il6_train 29351947 pending; 3 jobs). State at submit: PENDING,
ReqNodeNotAvail (reserved for maintenance), no start estimate.

Job A 29411090 STARTED 21:03 (node3504; time limit 2:55 set by the coordinator before the 17 Nov maintenance; USR1 at
-600 s -> requeue). Preemption: mit_preemptable PreemptMode=REQUEUE, Requeue=1 -> requeued by the scheduler; CORRECTION (coordinator):
GraceTime 0 does NOT mean no time -- Slurm's KillWait (~30 s) still separates SIGTERM and SIGKILL (HERMES-long A,
preempted 20:35:39, saved its restart states in ~17 s), so a TERM trap is worth having;
finished tasks skipped (rc / outputs; ref and prices idempotent on their records), running ones resume from their
checkpoints. cs2.slurm (+ TERM trap) and cs_progress.py (running progress record) deployed in s5_trees/26e36418 for
later submissions / ticks; first tick 21:08 (all 10 builds running).

cs2.slurm (bounded TERM path: children TERMed, at most 15 s wait, requeue; nothing saved in the trap, the tasks'
checkpoints are periodic) is the script for EVERY requeue / resubmission. The running segment 29411090 still uses
cs.slurm (a requeue reuses the job's own script), so after its USR1 requeue (~23:48): scancel the PENDING requeued job,
update run_1/TREE.txt + CODE_SHA256.txt to the cs2 tree (stamps only; nothing of the run changes), resubmit with
cs2.slurm (same resources, -p mit_preemptable, the coordinator's time limit), squeue first.

BUG FIX (coordinator-approved, 16 Nov ~22:15; INCIDENT_LOG): KH 0.0101's adaptive spin-up went non-finite at step 9600
(t 1.027). The v1 step used ljc's real-axis RK3 factor 2.51; v2 steps at 0.9 x sqrt(3) / |lambda_max| (0.69x), recorded
h_RK3 / window rule unchanged; KH spin-ups resume from their last clean v1 checkpoints. sqrt(3) vs 2.51 accounts for a
factor 1.45 only: of the 1.91x gap between ljc's h rule and the parents' stored h, 1.91 / 1.45 = 1.32 remains UNEXPLAINED.
Next segment (after the USR1 requeue ~23:48, start after maintenance): the new tree with cs2.slurm, --time 6:00.

17 Nov 00:00: 29411090 ended TIMEOUT 23:58:56 (USR1 trap hung on the monitor loop; INCIDENT_LOG); checkpoints sha-intact.
Swap (~/cs16_swap.sh, job-gone mode, DRY first): 54 markers moved to run_1/done/superseded_spinup_v1/ (README), run_1
re-stamped to 7bac924b, resubmitted cs2.slurm mit_preemptable 6:00 as job 29428984 (PENDING, maintenance).
v1 outcomes: KH 0.0101 / 0.0502 / 0.075 blew up (t 1.027 / 0.613 / 0.516); their v2 resumes start from v1 checkpoints
at k 5000 / 15000 / 20000 (0.075: only 900 steps before its blowup -> watch the recorded high-k fraction). KH 0.0336
FINISHED under v1 (finite; setup complete, q probes ran on it): flagged, kept unless ruled otherwise.

17 Nov 00:05 -- coordinator decisions on the KH spin-ups (cs_spinguard.py, cs3.py, cs3.slurm; additive):
(1) Resume-point override (run_1/spinup_override.json): the spin-up keeps only its LATEST checkpoint, so no earlier one
    exists; rule ">= 3000 steps before the blowup, else restart" -> KH 0.075 (k 20000 vs blowup 20900) and KH 0.0502
    (k 15000 vs 17900) RESTART from u(0) under the v2 step (their v1 checkpoints moved to superseded_ckpt_v1/, kept).
    KH 0.0101 resumes from k 5000 (4600 steps before its blowup at 9600).
(2) KH 0.0336 cleanliness check (high-k energy fraction |k| > 24 per field rho, rho u, rho v, rho w, E):
      0.0336 ckpt k 20000 (t 1.225): 7.6e-5 1.5e-6 1.7e-5 4.3e-3 5.4e-5
      0.0336 final k 23387 (t 1.600): 1.3e-5 5.7e-6 1.4e-5 9.8e-3 1.9e-5   (max growth 3.8x rho u, 2.3x rho w; no 10x)
      other KH states: 0.0101 ckpt k5000 max 8.9e-4; 0.0502 ckpt k15000 max 7.9e-3; 0.075 ckpt k20000 max 1.5e-2
    -> comparable, no 10x growth: KH 0.0336 KEPT (built under the v1 step, finished finite; flagged).
    Caveat: this fraction is a WEAK detector of the RK3 instability here: the last clean states 100 steps before each
    blowup (0.0101 k9500 max 3.2e-3; 0.0502 k17800 9.8e-3; 0.075 k20800 1.9e-2) look like the earlier ones -- the
    growth goes from invisible to non-finite within < 100 steps.
(3) Hard guard on every KH spin-up: the high-k fraction at each 1000-step check; > 10x growth between consecutive
    checks (values floored at 1e-4) -> the task stops, flagged, recorded in <spinup dir>/hf_guard.json. Given the caveat
    above it may only catch slower growth; the finiteness guard (every 100 steps) stays.
Tests: test_cs.py 5/5, test_cs3.py 2/2 (override moves once and keeps later v2 checkpoints; guard passes 4x, stops 100x).

17 Nov 00:10: run_1/spinup_override.json staged (KH 0.075, 0.0502 restart), run_1 re-stamped to 2fa4ab30 (old stamps in
done/superseded_spinup_v1/), pending job 29428984 (cs2.slurm) cancelled before start and replaced by cs3.slurm: job
29429010 (mit_preemptable, 6:00, PENDING: maintenance).

17 Nov ~12:00 -- ruling: absolute KH guard (any field |k|>24 fraction > 5e-2 stops), cs_spinguard2.py; KH 0.0101 / 0.0502 /
0.075 re-built by a second job (cs4.py / cs4.slurm, markers kh2_*, phase build_kh2, stamps TREE_kh2 / CODE_SHA256_kh2) in run_1,
resuming from their newest checkpoints (0.0101: the k 5000 one -- no later checkpoint was written; 0.0502 / 0.075: their
v2 checkpoints) and waiting for the main job's setup task of the same case to be over. The main job's given-up KH markers
stay until it ends (else its scheduler would relaunch them under the old guard), then go to superseded_spinup_v1/.
Tests: test_cs4.py 3/3, test_cs3.py 2/2, test_cs.py 5/5.

17 Nov: table race closed (coordinator): cs5.py / cs5.slurm -- the kh2 job computes KH V2 tables only after the main job
(CS_MAIN_JOB 29429010) is gone from squeue (the main job's table code cannot honour a lock without an edit); wp_table writes
its json atomically (temp + os.replace) and a complete table is skipped. Pending 29437200 (cs4) replaced by cs5.

17 Nov -- STAGE 2 GO (Sanaa) on the 7 ready cases: cs6.py / cs6.slurm (HERM + HERMES, net from CS_NET_DIR / CS_NET_SHA256,
CS_ARMS; cs.py runs / tables; wp_report5b + wp_report6 + cs_runtable + cs_optcheck + cs_report), ladder_stage2.json (copied to
run_1/ladder.json), stamps TREE_s2 / CODE_SHA256_s2, inputs + wp16_hermes_row.json (option check).

17 Nov -- Eref arms (Sanaa): design confirmed by the coordinator (points 1-6): cs_eref.py installs on the scheme INSTANCE
(fallback pieces only): floor -> reject rho>1 (k>=2) -> F(q)|D_k| <= 0.1 e_ref (h/dt_ref)^5 (k>=2); e_ref = rhem3 _piece_eref
'capped' (self._fb, computed at every g10p fallback, unread by v3 pieces); none -> floor only. cs_solver_eref.py
(CS_PIECE_EREF on/off), test_cs_eref.py 2/2, cs_erefsmoke.slurm + cs_erefcmp.py (TGV 0.2 N 20 / 65, HERM + HERMES, base / off / on).
Coverage concern (coordinator): e_ref only from accepted full steps; q-probe cells with ZERO accepted full steps in 3 steps:
KH 0.0336 N 40 57 80 113 160; TGV 0.1 / 0.2 N 20 26 33 46 65 92; TGV 0.252 / 0.317 N 26 33 46 65 92 130; TGV 0.4 N 33 46 65 92
130; TGV 0.8 N 46 65 92 130.

Eref follow-up job ready: cs7.py / cs7.slurm (runs in RUN/eref, same refs / tables), cs_cmp4.py (4-arm envelope at
half decades 1e-3..1e-10, both norms, both pricings; runs_4arm.csv with piece stop kinds and passes per piece).
Submission order (5 jobs now): smoke cs_erefsmoke.slurm when a slot frees -> check with the coordinator -> cs7.slurm.

17 Nov -- RULING (Sanaa) on the Eref e_ref source: PRIMARY the most recent ACCEPTED estimate, full step (rhem3 _eref_acc)
or piece (rhem3 _piece_level at each fallback piece start, as the unified path calls it, -> _e_last), e_piece = e_last
(h / h_last)^5, src last_full / last_piece; FALLBACK while none was ever accepted: the capped _piece_eref (self._fb), src
capped_fallback; else none (floor only). Per piece: eref_pieces.csv (t0, h, src, e_piece, stop) + row v3_counters cs_src_*.
Order floor -> reject -> theta (k >= 2), theta 0.1, D-based for HERMES, off = no hook. test_cs_eref.py 3/3.

17 Nov -- Sanaa: cs16_S2 / cs16_K cancelled (coordinator). STAGE 2 as ONE job, 4 arms, mit_normal_gpu: cs8.py / cs8.slurm
(gate = the Eref smoke TGV 0.2 N 20 / 65, HERM + HERMES, base / off / on; off != base -> no Eref arms; then 604 runs in one
pool, 12 at a time, cap 0.07 = 3.34 GB >= 1.8 x 1.51 GB; tables; reports floor + Eref + 4 arms). KH rebuild not resubmitted.

17 Nov ~17:40 -- coordinator decision: cancel 29456263, resubmit floor-only with fixes (cs9.py / cs9.slurm: packing check vs the card
total, OOM retry; cs_report5c.py: rc 6 pricing-only = completed, flag arith_price_failed; comparator fix). Eref arms ON HOLD
(CS_EREF_GO unset) until the two smoke questions are explained.

17 Nov ~18:00 -- Eref smoke explained from the records (job 29456263, run_1/eref_smoke; Eref arms still ON HOLD):
1. HERMES N65 passes per piece 9.67 -> 11.42: pieces 0-3 identical off / on (no e_ref for 0-2; piece 3 has one but the
   pre-floor fires first). Piece 4 (t0 1.27195) is the FIRST difference: on = theta stop at pass 5 (D/nu 1.7e-9; off reached
   the floor at pass 8, D/nu 2.5e-10). From piece 5 on, the pieces start from that looser end state and converge more
   slowly: pass-1 D/nu 1.6e-6 vs 8.1e-7 off, rates up to 0.83 vs <= 0.69, theta at 12-14 passes vs the pre-floor at 9.
   The theta test itself fired correctly; the looser piece end makes later pieces harder (the trajectories diverge).
2. HERM+Eref 0 theta stops: theta e_piece / (floor nu) = 0.165..322, median 0.28 (N20; most pieces' e_piece is BELOW the
   floor) and 1.29..1.59 (N65). HERM piece rates near the end are slow (q median 0.57 at N20, 0.85 at N65), so the closest
   any pass came to the theta test is F(q)|D| = 3.8 (N20) / 3.45 (N65) x 0.1 e_piece: the floor fires first.  Expected design
   consequence, not a bug.
Segfault (HERM KH 0.0336 N1280, attempt 1, rc -11): no Python fatal-error record was written (run_1/log/faulthandler.3428666
holds only the 10-min watchdog dumps; the last, ~10 min before the crash, is inside GMRES: jaxfluids_heat._gmres_right_x0 ->
jax Array.__float__ device sync); copy kept in run_1/report/segfault/. The HERMES-long lane's HT4.log (repro_papers/
hermes_long/run/logs) ends with 'DONE HT4' and holds no segfault text: its crash record must be elsewhere (asked).
scancel of a RUNNING cs8/cs9 job: the TERM trap requeues it (needed a second scancel on 29456263); to cancel, scancel twice.

17 Nov ~18:30 -- segfault vs watchdog: HERM KH N1280 crash (end 16:10:16) 2-3 s after a watchdog dump cut off mid-write
(file last written 16:10:13.6), same pattern as HERMES-long HT4. cs10.slurm: watchdog OFF (IL_FAULT_LOG unset), PYTHONFAULTHANDLER=1.

17 Nov ~18:45 -- decision (coordinator, option B): cs16_S9 29467377 keeps running with the watchdog on (crashed attempts are
retried). If it requeues at its 6 h limit, ~/cs16_swap10.sh (refuses unless PENDING) replaces it by cs10.slurm (watchdog off),
same settings, carrying the s9 phase markers over to s10. ALL future sweep submissions (KH stage 2, Eref arms if approved)
use cs10.slurm.

17 Nov ~20:15 -- Sanaa: Eref arms GO (hold lifted). Gate re-evaluated with the fixed comparator (record_s excluded) on copies of
the smoke records: off == base bit for bit on all 4 runs (passes / pieces / steps / ledger) -> run_1/done/eref_gate_v2.json
(ok true; eref_gate.json of 29456263 kept). Own job cs11.slurm (cs11.py: cs7 tasks + cs9 packing / OOM rules, 9 x 0.085,
watchdog off, round-5 net), reports on RUN/eref + cs_cmp4 + cs_passcmp.py (passes floor-only vs Eref per run and on the
Pareto envelope of eps vs total passes).

17 Nov ~20:45 -- Sanaa: (1) HERMES RERUN with the round-6 net b16x64 epoch 20 (zm 9ebf7611b24e89fa8964e7d5c33847de71f8a8d30d6b8a580390faebb93ada15, unmarked
f8f4ff1e6c5d71c032666b41098f79d903b74ed4e670b2054111aee54e551f59; both verified on ORCD; 2,829 params, 2,808 MAC/pt = round 5's
architecture -> 9 x 0.085 and the measured prices kept): cs12.py / cs12.slurm, tree RUN/r6 (HERM reused by symlink), submit ONLY
after the floor-only (S9/cs10) and Eref (E11) jobs ended, no afterok. (2) PENDING, rebuild LATER: KH kappa0 0.0101, 0.0502, 0.075
(their v1 spin-ups blew up; v2 restart / resume prepared in cs_spinguard2 / cs4-cs5; markers in done/superseded_spinup_v1/).
E11 29480557 RUNNING since ~20:20.

17 Nov 23:23 -- S9 29467377 requeued at its limit (USR1 23:15:41, clean stop in 2 s; 3 segfaults in total, all retried); swapped by
~/cs16_swap10.sh to cs10 (watchdog off): cs16_S10 29498737 (mit_normal_gpu, 9 x 0.085). Floor-only 256 / 302 runs done; Eref
E11 118 / 302. r6 rerun NOT submitted (Sanaa paused the in-loop / net work). Round 7 and the KH rerun cancelled by Sanaa.

18 Nov -- Sanaa: floor-only continuation cs16_S10 29498737 CANCELLED (scancel by another agent; note a RUNNING cs10 job
needs scancel twice, its TERM trap requeues). Floor-only arms stop at ~256 / 302 finished runs (kept as they are); no
resubmit / swap. Ticks monitor only E11 29480557 (Eref arms). r6 rerun on hold.

## 18 Nov -- rules4: ONE job, 4 arms, round-5 champion (Sanaa: SUBMIT WHEN READY)
New files only (r4*.py, r4.slurm, r4_cells.json, r4_budget.json / .md, test_r4.py); no existing file edited.
Arms (r4_solver.py = cs_solver.py + in-process installs; RUN/rules4/<arm>/solver/...):
- A1 HERMES, rules fixed, floor pieces: (i) gate caps ON (il_gen GATE 2.5 / 1.1, not il_gen_nocap), (ii) piece_floor_reads
  'D', (iii) r4_rules.install_rate_fix: a plain pass right after a net pass rejects on q_d = |d_k|/|d_(k-1)| (floor and
  full-step theta unchanged, theta still reads the scheme's q). Full steps and pieces. Net, preset, tolerances, ramp, estimate unchanged.
- A2 = A1 + cs_eref.install (the cs11 / E11 Eref piece stop, ruled e_ref source).
- A3 HERM + exit rule (r4_rules.install_exit_rule): at a FULL-step pass k >= 2 (0-based) after floor / rate > 1 / theta gave
  no decision: target = max(floor nu, 0.1 e_ref (1-q)/q if e_ref), passes_needed = ceil(ln(|d_k|/target)/ln(1/q)),
  k + passes_needed > BUDGET -> reject 'pass_budget' -> dt/2 + dt/2. ASSUMPTION: full steps only (pieces not covered by the text).
- A4 = A3 + cs_eref.install.
BUDGET (r4_budget.py on the laptop copy of the sweep's HERM runs, V2 tables; r4_budget.md has the 48-row table):
  per cell P* = (C_split - o_F) / b_F, C_split = 2 (o_P + b_P nbar_dt/2), b_F / b_P = V2 cost per full / dt/2-piece pass
  (per-solve ledgers, wp_report.price_run), nbar = measured mean passes per dt/2 piece of the same run (h = dt/2),
  o_F / o_P = non-pass work per attempt / piece (least squares per case). 29 cells with pieces: P* 9.7 .. 58.7, MEDIAN 20.84
  (locked in-run prices: 20.47, cross-check). Finishing is dearer than splitting beyond floor(20.84) = 20 total passes ->
  BUDGET = 19 (the rule's k is 0-based: predicted total = k + passes_needed + 1). 19 cells have no dt/2 pieces (N >= 147
  TGV, KH 320): no measured split cost, not in the median. Per-solve kbar pricing closes the run total to 1-6 % (c2 kbar^2
  is not additive over solves): stated, P* unaffected at the pass level.
Gate (r4.py pre, in a short job before the main one): TGVk0p1_64 N73 full window, A1 with (i)-(iii) off (rate hook INERT)
vs the sweep's HERMES run, A3 with the exit rule INERT vs the sweep's HERM: passes / pieces / steps CSVs (timing dropped,
cs_erefcmp rule) + row ledger bit for bit -> rules4/done/r4_gate.json; smoke: each arm TGVk0p8_64 N130 --max-steps 3 with
live-settings checks -> r4_smoke.json. r4.py runs refuses unless both ok at the same tree, budget sha and net sha.
Report (r4_report.py; cs_report5c V2 pricing per tree; baselines B_floor -> RUN/solver, B_eref -> RUN/eref/solver, not
rerun): per arm x cell tables, cap closures, first update / floor, exit-rule rejects, Pareto envelope ratios, price guard,
TGV 0.8 N73 / N92 watch. cs_runtable (wp_runtable has no main) and wp_report6 (needs a comparator grid) dropped from the chain.
Tests: test_r4.py 180/180 (real rhem3 / rhem5 on the numpy toy: inert hooks bit-identical, exit / rate decisions recomputed,
Eref composition, arm table); report chain run on laptop copies of 3 cells.

18 Nov -- E11 COMPLETE (05:37, 302 / 302: 254 rc 0, 34 rc 6, 14 broken coarse HERMES+Eref N 6-14). Its report crashed
(wp_report5 pricing effect, None arithmetic price; INCIDENT_LOG). Fix: cs_report5d.py (None-safe, skipped rows listed, broken
runs listed as failures) + CPU-only report job cs_rep.slurm for both trees, then cs_cmp4 / cs_passcmp / cs_progress.

18 Nov 07:21 -- report job 29530959 (cs_rep): both trees reported, but (a) 34 Eref + floor rc 6 runs were not counted completed
(their cost_problems also hold "step pricing error ... axpy_slope" / "feq_step not finite", missed by cs_report5c's test) and
(b) cs_runtable called a non-existent wp_runtable.main. Fix: cs_report5e.py (pricing-only test widened), cs_runtable2.py
(wp_runtable.build), cs_rep2.slurm; rerun as a CPU job.

18 Nov 09:20 -- rep2 29531184 COMPLETED 07:43 (all steps rc 0). Not completed: Eref 14 = 13 HERMES+Eref + 1 HERM+Eref (KH N 6, start
ramp), all broken; floor-only 25 = 23 never run (S9 ended + S10 cancelled) + 2 failed, i.e. 279 summaries = 277 completed + 2 failed
(my 256 was the 23:23 count; S10 ran a while before it was cancelled). KNOWN_DEFECT_fullstep_counts.md added to both report folders
(summary.json undercounts full-step rejections when a full step dies with LinAlgError, 139 runs at N <= 34; no rerun).

18 Nov 09:20 -- rules4 main 29517505 COMPLETED 08:02 (one segment, node4102): 192/192 runs ok (164 rc 0, 28 rc 6 = in-run
arithmetic net price refused). Report stage rc 1: cs_report5c (i) did not count 14 HERMES rc-6 runs per tree (TGV 0.317 /
0.4, every N; problem text 'step pricing error: PricingError' outside its keyword list) as completed -> left out of the
envelopes in the new arms AND the sweep baselines; (ii) wp_report5.effect crashed on their None arithmetic price after
runs_all.csv was written (A1, A2, B_floor, B_eref). Additive fix: r4_report5d.py (pricing_only also accepts
PricingError; effect None-safe), r4_rerep.py + r4_rerep.slurm (report stage again on a CPU node; nothing rerun).

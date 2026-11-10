# cmp_gaps: decision log

Branch cmp-gaps-3d-20261110 = g10p-test bb022135 (rhem3 preset g10p) + merge shc-lowq 8cd1452f (SHC_64 in ljc, g1s
Monitor.dump fix via g10_stop_fix) + merge ark-warmstart 9f19941e (ltj_warm, ARK3 / ARK4 warm search).  No edit of rhem3,
hfa, foc, sfc, ltj, ljc, g1s: everything is an in-process patch in code/cgp.py (P1-P4, listed in its docstring).

## D1. 10 Nov: why the high-q RK4 tasks and the TGV RK3 task of run_ltj2 ended rc 1 (read from their logs, ORCD)
- RK4 (KH and TGV): the first tree (6d5663ac) imported integrators from the MAIN tree (lean D10), which has no
  baseline/rk4.py: N01000.error.json "cannot import name 'rk4' from 'integrators.baseline'", twice, so
  N01000.attempts.json n = 2.  The fixed tree fb21a303 then hit hfa's 2-try cap on that stale counter: "rk4 N 1000: code
  error, given up after 2 attempts" without running anything.
- TGV RK3: the stability search went from N 1000 (rel l2 1.9e-9) straight to N 2 (order-3 guess toward STAB_ERR 0.1); RK3
  blows up on the first step there; ltj.Monitor.dump unpacked self.last = None -> TypeError -> a CODE error row, twice ->
  the same 2-try cap.  (Both already in docs/INCIDENT_LOG.md, 8 Nov.)
- Fix here: a NEW run folder (job input CGP_OUT); the stage copies run_ltj2's stored runs / searches but never an
  .error.json / .attempts.json (test_cgp: stage filter + fake tree); the Monitor.dump fix (g1s) is active in every process
  (P4).  With the fix the N 2 run is a recorded break and the search bisects up from it.

## D2. 10 Nov: the two jobs (spec = the coordinator's brief of 10 Nov + Sanaa's ruling of 10 Nov on low q)
- HQ (cgp_hq.slurm): KH / TGV, window 2000, run_ltj2's reference record (copied) and reference grid (symlink, read only).
  Old-rule g10_plain rows = run_ltj2's (copied, not rerun).  New rule: g10p_plain full T at KH 100 80 65 50 40 33 25 20,
  TGV 80 65 50 40 33 25 20.  RK3 / RK4 / ARK3 / ARK4 cold exact searches, both norms, at every rung of both rules; stored
  runs are the cache (finished old-rule searches are skipped; deeper searches run only the missing N, cap 4 W).
  TGV RK3 price: TGV's own locked table gives 3 f + 5 axpy + 2 scale = 3.0934 f-eq per step (KH 3.1016; the bridged
  table borrowed 3.10); the report prices every RK3 row with its own case's table.
- LQ (cgp_lq.slurm): HOT_64 (window 6200, rungs 124 62 31 16 8 4), Q1a_64 (window 1010, rungs 10 8) from the lowq
  registry, smooth-flux reference built in the job; SHC_64 = H1 verbatim through ljc (stored h 1.1148977326439335e-05,
  W 3393, the setup record's trimmed ladder), setup -> L40S prices -> reference.  Sanaa 10 Nov: the three new low-q cases
  run the NEW rule g10p only (default, no switch).  ARK3 / ARK4 warm-started search (as the running low-q job), RK3 / RK4
  cold.  No identity task (record only in the lean jobs; HOT / Q1a have no stored identity window).
- Both: ltj_sched (admission by measured GPU memory; PREALLOCATE false, no memory fraction; up to 8 processes on one
  L40S), mit_preemptable, 3 h, time-min 1 h, requeue, USR1 900 s before the limit, --exclude=node3006,node4207;
  markers + per-N run files + match files = resumable.  Every data path is a job input (CGP_*), refused when unset.
- Report: md/CMP_GAPS_<PART>.md + csv: per case x rung x arm: errors (both norms), f-eq (head / start / total), f counts,
  passes, q median / max, fallbacks, leaves, stops, wall; per comparator: the search record and the bracket among all
  runs on disk with the cost ratio.  Nothing pooled.
- Optional, separate (g10p_test/g10p_lq.py + g10p_lq.slurm): the low-q rescale probe (old g10 vs new g10p plain Picard,
  phase-1 style, in memory) on TGC_64 N 1300 / 474 and SHV_64 N 2506 / 913 from two grid states each.

## D3. tests (laptop): test_cgp 36/36; test_ltj 79/79, test_ltj_warm 62/62, test_g10p 56/56, test_shc 86/86 on the
merged tree.

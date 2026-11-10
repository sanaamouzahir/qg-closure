# lean_two_jobs: decision log

Spec: experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md (v1 + Job 1 v2, 6 Nov). Supersedes the combined job 28061413.

## D1. 6 Nov: build
- Branch lean-two-jobs-20261106 off combined-3d-20261106 (d0648178): it carries smooth_flux_cmp (sfc.py = the SMOOTH
  LOCAL WAVE SPEED flux, 2ad0550d lineage), smooth_positivity (spos.py, f3492d8b), fourth_order_cmp, lowq_g10, hfa, g10,
  lowq_new_cases, combined_3d (lqc.py). Nothing of theirs is edited; the frozen-alpha0 tree (111328d2) is not used.
- The previous fix agent's work (d0648178: sequential schedule + budget preflight for c3d) is on ORCD (s5_trees/d0648178)
  and was never submitted; its CPU sim job 28105811 COMPLETED. Not reused (the spec replaces the combined job).
- Failed run folder moved aside: combined_3d/run_c3d -> run_c3d_failed_28061413_20261106 (ORCD, not deleted).
- New code (experiments/S5_3d/lean_two_jobs/code/):
  - ltj_sched.py: in-job task-queue scheduler. Admission = deps rc 0 AND alive < max_procs AND sum of per-type
    estimates <= 0.92 x card AND nvidia-smi free - reserve(alive) >= est + 2 GiB margin AND every exited task's pids
    gone from the card (or 20 s). est(type) = declared (conservative, 8-12 GiB) until a task of the type finished,
    then its measured peak (nvidia-smi per pid, every 5 s; the process's own JAX peak + 600 MiB context when larger),
    never below what an alive task of the type uses. Exclusive tasks (price tables) run alone. Preflight (exit 4):
    budget > 0.92, PREALLOCATE not false, a memory fraction set, declared + margin > budget, first wave of declared
    peaks > 0.92 card, unknown deps. Markers state/rc/*.rc (0 / 7 skip / failure retried once). TERM/USR1: tasks
    stopped (process groups), no rc, exit 0. Exit 10 if every task failed.
  - ltj.py: driver. sfc commands wrapped in-process: smooth flux (sfc) THEN spos sigma 0.5 in every process
    (reference fingerprint taken with both: a process without either is refused by sfc's own check); per-step probe
    (finite state, finite f, min rho, min p, faces theta < 1, flux-limiter sum) on every observed state of every run
    and every RK3 step of the reference process; finiteness guard (dump last clean + first bad, abort, BREAK row);
    scope cut to the job's cases; report columns cut to cold RK3 / RK4 / ARK3 / ARK4. Commands config / ident / setup /
    prices / ref / arms / ark3 / cmp / selftest / report.
  - ljc.py (Job 1 v2 cases; separate Opus agent): see D2.
  - ltj_checks.py: LEAN_CHECKS.md (identity, reference monitor + RK3 self-convergence, every run's monitor + q per dt
    (attempts and pieces separately), orders from the ladders, reference cross-check vs the finest RK3, memory).
  - ltj_body.sh + ltj1.slurm / ltj2.slurm (mit_preemptable, L40S, --exclude=node3006,node4207, 2-00:00:00,
    time-min 04:00:00, requeue, USR1@900); ltj_dry.slurm (CPU dry run); ltj_drytest.py; test_ltj.py (laptop).
- One-step production identity: RK3 h/4 from the stored u0 to the first stored c > 0 of the stored production
  reference (KH, TGV: c 1 = 4 steps; H1: c 1), production flux + limiter; PASS iff rel l2 <= 1e-12. Job 1's new cases
  have no stored production result: their identity runs on the parent stored cases (H1_64 for the heater, TGVL_64 for
  the conduction TGV); the same tree/solver stack. A FAIL skips that case's science (rc 3 -> rc 7 downstream).
- Member order: NOT recorded (the main ladders hold no member-only run; the spec forbids separate runs).
- Theta census: the counted f at each observed END state of a step (not at every stage).
- Flux limiter: production (spos replaces the interpolation limiter only; the flux limiter is counted every step).

## D2. 6 Nov: Job 1 v2 (spec change, Sanaa): two NEW cases (ljc.py, written by a separate Opus agent)
- SHV_64: the strong heater's setup (P2 Q10 lane: Q = 8.36 exp(-|x-1/2|^2/0.005), kappa 0.216 T^3, mu 1e-6, limiters on)
  with u = 0, uniform p = 0.6, T = 1 + 3*0.5(1 - tanh(128(r - 0.08))), rho = p/(R T); built by ctx16.make_ctx with a
  heater-capable State16 subclass (no edit of ctx16 / e2_wrapper); heater buffer content checked.
- TGC_64: TGVL with kappa0 raised. kappa0 rule (interpretation, recorded): acoustic CFL 0.25 at dt = 100 h_RK3(kappa0)
  (100 = TGVL's largest old dt/h_RK3; = "heat ~280x stiffer"), calibrated AT THE DEVELOPED START: spin-up to t0 = 1.2
  at the trial kappa 1.5, fixed point there, respin at kappa0 if > 1 % off; refused outside [0.5, 4.5]; flagged when
  the final CFL at 100 h_RK3 is > 10 % from 0.25. (The fresh review found that calibrating at u(0) would give ~0.28
  and refuse: at u(0) T_max = 1.5, rho 0.67, the diffusivity is ~5x the developed one.)
- Both: h_RK3 = 0.9 x 2.51 / |lambda_max(J)| at the start (pinned bit for bit to the setup record in every process:
  sfc.apply_smooth compares exactly); window = the old physical window / h_RK3 (TGC capped at W = 1e6 if 4 W > 4e6);
  rungs N = 4, x1.4 (half up), up to the first rung with acoustic CFL <= 0.5 (at the pre-warm-up start); start rule
  half2 (the parents'; ramp K=4 is the hot bump's only); alpha0 record from the start state only (no production
  trajectory: record only for the smooth-speed flux); L40S price tables built in the job (exclusive task, alone).
- Identity for the new cases: on the parent stored cases (H1_64, TGVL_64).
- Job 1 tasks: ident H1_64 / TGVL_64, setup + prices per case, ref, plain arm (rungs/window resolved from the record),
  RK3 / RK4 / ARK3 / ARK4 cold, both norms. Job 2 unchanged.

## D3. 6 Nov: fresh reviews and fixes
- Review of 84f23eb9 (lean code): CRITICAL guard rows became hfa 'error:options' (no scheme options) -> FIXED: status
  'broke:exception' + guard_break; CRITICAL stale rc marker during a retry skipped dependents -> FIXED (marker removed
  at relaunch; final() false while alive). MAJOR fixed: comparators wait for the arm ladders to FINISH (any rc, '~'
  deps, as sfc_stages.sh); measured peaks from rc-0 tasks only; stall rules (over-budget task admitted alone; held on
  foreign memory 30 min -> exit 12); nvidia-smi failures never crash the scheduler, an internal error stops tasks
  without markers; identity gate 1e-9 (1e-12 recorded as 'tight'); compact monitor storage. MINOR fixed: stop checked in
  the admission loop, KILL every stopped group, cross-check excludes dt = h/4, LEAN_CHECKS annotates sfc_report's
  'limiters on' sentence, restart cap 20, manifest pins ljc.py. Declared: member order not recorded (spec item; needs a
  ruling); the theta census is at each step's end state.
- Review of ljc.py: CRITICAL kappa0 calibration at u(0) -> FIXED (developed start, D2); MAJOR h_RK3 pin -> FIXED; minor:
  IC STOP before kappa, heater buffer check, lambda_max at final operators, interpretations block -> FIXED.
- Dry run 28109354 (tree 84f23eb9): the job-2 body passed gates + config + preflight (rc 0) and refused budget 0.95
  (rc 4). The sim suite failed by design error in the TEST (its first wave of 8 x 12000 MiB was refused by our own
  first-wave preflight) -> test redesigned (budget hold now after a dependency). The CPU selftest / ident failed:
  an E31 context asserts a GPU (e31ctx.context) -> removed from the CPU dry run; the identity runs on the GPU as the
  first task of each job (seconds).

## D4. 6 Nov: dry runs, wall estimates, submissions
- Dry 28112396 (tree 43c5bdbc, job 2) and 28112397 (tree d376c4ff, job 1), CPU mit_preemptable: the tree's full gates
  + config + preflight pass (rc 0) for both jobs; LTJ_BUDGET 0.95 refused (rc 4) for both; scheduler sim 14 / 15
  checks OK (budget hold then measured-peak admission, retry + rc-7 skip, '~' finished deps, retry-then-pass releases
  its dependent, marker resume, all-fail exit 10, TERM exit 0 with no markers / no stub alive + rerun, foreign-memory
  hold); the 15th failed in the TEST config (6 x 4000 MiB legitimately below 0.92) -> fixed in 74538cb0, re-dry 28113949.
  Job 1 setups on CPU (LJC_DRY): SHV_64 all checks pass (heater buffer verified): h_RK3 6.7395e-07, W 56129 h_RK3
  (0.03783 physical), reference 224516 steps at h/4, rungs N 11 / 8 / 6 / 4 = dt/h_RK3 5103 / 7016 / 9355 / 14032,
  acoustic CFL 0.44 / 0.61 / 0.81 / 1.21. TGC_64 at u(0): kappa0 0.294 (k1 0.2944, k2 0.2940): the u(0) value, as the
  review predicted; the job calibrates at the developed start (expected ~1.5).
- Mid-dry cleanup (coordinator): my own superseded pending dry copies 28110815, 28112085 cancelled (account cap).
- Wall estimates (shared L40S, up to 8 processes admitted by memory; single-process walls from jobs 27911326 /
  27564772 / smooth_flux_cmp D7, + ~33 % for the per-step probe's extra f on explicit steps):
  - Job 2 (KH, TGV; ident, ref, 6 arm ladders, RK3 / RK4 / ARK3 / ARK4 cold both norms): ~10-12 GPU-h of
    single-process work -> wall ~5-8 h (critical path: ref ~0.3 h -> arms ~1.5 h -> the ARK4 / RK4 KH searches ~3-4 h).
  - Job 1 (SHV, TGC): setups ~0.2 h (SHV) + 1.2-2.5 h (TGC: one or two spin-ups of ~2.2e5 RK3 steps to t0 = 1.2);
    price tables ~0.3 h (alone); SHV reference triple ~7.9e5 RK3 steps ~5-6 h (critical), TGC ~4.5e5 steps ~3 h;
    RK3 / RK4 at their stability limits on 3e4-6e4-step windows: ~10-20 runs per search at 0.2-0.4 h each -> 6-12 h
    per explicit comparator (in parallel). Total wall ~12-20 h. Both well under the 2-day limit; requeue resumes.
- Dry 28113949 (tree 74538cb0, job 1): scheduler sim ALL OK (15 / 15), gates + config + preflight rc 0, budget 0.95
  refused rc 4, SHV_64 setup rc 0 (TGC_64 setup identical code to 28112397, rc 0 there).
- SUBMITTED (6 Nov, our GPU jobs = 2): Job 2 = 28112997 (ltj2_3d, tree s5_trees/43c5bdbc, reviewed + dry-run 28112396
  clean except the test-config check fixed later); Job 1 = 28115352 (ltj1_3d, tree s5_trees/74538cb0, dry 28113949).
  Logs: lean_two_jobs/run_ltj{1,2}/log/ltj{1,2}_3d.<id>.log; markers run_ltj{1,2}/state/; pool
  /orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/{work,lastfield,monitor,dumps,cases,prices}/run_ltj{1,2}.
- Open for Sanaa: member order not measurable from the main ladders (no member-only run allowed); the TGC kappa0 rule
  reading (CFL 0.25 at 100 h_RK3 at the developed start); SHV start rule half2 (parent's).

## D5. 6 Nov afternoon: Job 1 HELD, rung rule corrected (coordinator), NOT submitted
- 28115352 HELD (scontrol hold; JobHeldUser). Not cancelled: Sanaa decides (release it, or cancel it and submit the
  fixed one below).
- Correction (coordinator): Job 1 rungs are dt in units of h_RK3: dt = 4 x 1.4^k h_RK3, N = round(W / (4 x 1.4^k)) steps
  over the window, duplicates dropped, up to and including the first rung with acoustic CFL >= 0.5; UNION with the
  first build's coarse rungs. Same rule for both cases at runtime. Commits ed34cc5a (rule) + bb86d9ab (fresh review:
  no CRITICAL; fixed: a setup record of another rung rule is refused, the price-table dt stays at the middle of the
  coarse ladder (prices unchanged), a rung below 3 steps is refused). Nothing else changed.
  (Note: Job 2's N = 100 ... 20 are STEP COUNTS over the 2000-h_RK3 window, dt/h_RK3 = 2000/N = 20 ... 100 (hfa.py
  LADDER_N comment), so q rises as N falls; Job 2 is unaffected.)
- Dry 28117193 (tree bb86d9ab): scheduler 15/15, gates + preflight rc 0, budget 0.95 refused rc 4, both setups rc 0.
  - SHV_64 (h_RK3 6.7395e-07, W 56129, h/4 reference 224516 steps): 27 rungs, N = 14032 10023 7159 5114 3653 2609 1864
    1331 951 679 485 347 248 177 126 90 64 46 33 23 17 12 | 11 | 9 | 8 6 4 = dt/h_RK3 4.00 ... 6237 (CFL 0.0003 ... 0.538)
    + coarse 11, 8, 6, 4 (dt/h 5103 / 7016 / 9355 / 14032, CFL 0.44 / 0.61 / 0.81 / 1.21).
  - TGC_64 (DRY values at u(0), kappa 0.294; the run calibrates kappa0 at the developed start, so its h_RK3 / W / rungs
    are set at runtime): h_RK3 2.7466e-05, W 29711, h/4 reference 118844 steps; 25 rungs, N = 7428 ... 131 (dt/h 4.00
    ... 226.8, CFL 0.010 ... 0.566) + the coarse rule's 112 80 57 41 29 21 15 11 8 6 4 (CFL 0.66 ... 18.5).
    FLAG for Sanaa: on TGC the coarse union adds 11 rungs at acoustic CFL 0.66 to 18.5 (union as ordered; they will
    mostly break / fall back, recorded).
- New wall estimate (Job 1): arm ladders ~49 000 g10 steps (SHV) + ~26 000 (TGC) at ~0.3-1 s each = 4-14 h + 2-7 h
  (one task per case, sequential); references ~5.5 h (SHV) / ~3 h (TGC) + spin-ups 1-2.5 h; the exact equal-error
  searches now cover up to ~27 error levels per case x 2 norms x 4 comparators (RK3 / RK4 runs ~W steps = 10-25 min
  each). Total ~30-60 h wall: likely past the 2-day limit once; USR1 -> requeue resumes from the markers (restart cap 20).
- READY (do not submit until Sanaa rules; a separate run folder, so it can never collide with the held 28115352):
  P=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs; R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1v3; T=/home/sanaamz/s5_trees/bb86d9ab/Stable_implicit_ML_augmented_time_integration_scheme; mkdir -p $R/log && cd $T/experiments/S5_3d/lean_two_jobs && sbatch -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,LTJ_OUT=$R,LTJ_WORK=$P/work/run_ltj1v3,LTJ_LASTFIELD=$P/lastfield/run_ltj1v3,LTJ_MON=$P/monitor/run_ltj1v3,LTJ_DUMP=$P/dumps/run_ltj1v3,LTJ_CASE_ROOT=$P/cases/run_ltj1v3,LTJ_PRICE_ROOT=$P/prices/run_ltj1v3 ltj1.slurm

## D6. 6 Nov: Sanaa "cancel and resubmit the corrected trimmed version (3)"
- 28115352 CANCELLED (Sanaa-authorised; sacct CANCELLED). The D5 ready line (bb86d9ab, 4 x 1.4^k) is superseded, never run.
- Commit 310a5295: fine rungs dt = 16 x 1.4^k h_RK3 (N = round(W / dt), duplicates dropped, to the first acoustic CFL
  >= 0.5), union with the coarse rungs, every rung with acoustic CFL > 1.5 dropped; record-rule refusal (RUNG_WORDS now
  'TRIMMED ...': records of both earlier builds refused) and < 3-step refusal kept. Fresh review: no CRITICAL / MAJOR.
  Minor noted: the price dt stays the middle of the UNFILTERED coarse ladder (unchanged rule); for TGC it may be a dropped
  (CFL > 1.5) dt -- prices are per-component unit prices, recorded with their dt.
- Dry 28120433 (tree 310a5295): scheduler 15/15, gates + preflight rc 0, budget 0.95 refused rc 4, both setups rc 0.
  - SHV_64 (h_RK3 6.7395e-07, W 56129): 22 rungs N 3508 2506 1790 1278 913 652 466 333 238 170 121 87 62 44 32 23 16 12
    11 8 6 4 = dt/h_RK3 16.0 ... 14032, acoustic CFL 0.0014 ... 1.21 (~12 300 arm steps).
  - TGC_64 (u(0) DRY proxy; runtime values from the developed start): 13 rungs N 1857 1326 947 677 483 345 247 176 157
    126 112 80 57 = dt/h_RK3 16.0 ... 521, CFL 0.040 ... 1.30 (~6 600 arm steps).
- Wall estimate: arms ~1-3.5 h (SHV) + ~0.5-2 h (TGC); references ~5.5 h (SHV, critical) / ~3 h (TGC) + TGC spin-up(s)
  1-2.5 h; comparator searches over up to ~22 error levels x 2 norms x 4 methods ~5-15 h (parallel). Total ~15-30 h.
- SUBMITTED Job 1 = 28121460 (ltj1_3d, tree s5_trees/310a5295, run folders run_ltj1t: OUT experiments/S5_3d/lean_two_jobs/
  run_ltj1t, pool .../{work,lastfield,monitor,dumps,cases,prices}/run_ltj1t). Our GPU jobs: 28112997 (job 2) + 28121460.

## D7. 7 Nov: both jobs died at the identity gate -- a GATE BUG (sfc's patch check), fixed; resubmitted into the same run folders
- Symptom: 28112997 (job 2) FAILED exit 10 after 10 min: ident:KHr_64 / ident:TGVL_64 rc 2 twice, "REFUSED: smooth flux
  patch not active (rel change of f 0.147 / 0.17, J v 0.0436 / 0.0428, hvp 2.3e-15 / 3.1e-15, finite True)"; every other
  task rc 7. 28121460 (job 1) COMPLETED exit 0 after 2 h 04 m: setups + prices SHV / TGC rc 0 (TGC setup 6929 s),
  ident:H1_64 / ident:TGVL_64 rc 2 (f 0.0559, J v 0.162, hvp 6.06e-14), all science rc 7.
- Root cause (not an inverted condition, not a missing patch): ident runs the PRODUCTION identity, then (record only)
  installs the smooth flux via ltj.install_x(verify=True) -> smooth_flux_cmp/code/sfc.py:168-206 install_smooth_flux,
  whose gate sfc.py:187-203 probes the Hessian-vector product along v = 1e-3 u_at.  The replaced convective Riemann flux
  (HLLC and the smooth Rusanov alike) is homogeneous of degree 1 in u, so f'(u) u = f(u) and f''(u)[u, w] = 0 for BOTH:
  the hvp along u cannot see the patch (the viscous / heat / heater terms are unpatched and cancel in the difference).
  The measured hvp changes 2e-15 .. 6e-14 are round-off; f and J v changed 4-17 %: the patch WAS installed and active.
  sfc's verify path had never run on a GPU before (the smooth_flux_cmp job was superseded before running; its toy had
  no _hv).  The same check sits in sfc.ref (sfc.py:361), so every ref task would have died the same way.
- Fix (ltj.py only; sfc.py untouched, it is another study's sha-gated file): ltj.install_flux_verified calls sfc's
  install with verify False (the identical patch + jax.clear_caches) and redoes sfc's checks with the hvp along
  v = w = f(u_at), same 1e-10 thresholds; the hvp along u is recorded (rel_change_of_hvp_along_u), not gated.  Every
  verify=True path goes through it: ident, sfc.ref (module-global swap by wire), selftest, fluxcheck.  Fresh review
  MAJOR applied: ident's record-only smooth comparison now catches a refusal and records it; the identity verdict is the
  production identity's alone (the ref stage keeps the install check as its gate).
- Scheduler: tasks flagged "gate" (ident, ref); exit 11 when every gate ended final with rc != 0 (job 1 had exited 0);
  `ltj_sched.py reset-failed --state DIR` removes every rc != 0 marker and its try count, keeps rc-0 markers (setups,
  price tables) and measured peaks, records the reset in sched.json.
- Tests: test_ltj.py 44/44 (new: a 1-D Euler toy through the REAL sfc.install_smooth_flux / soft_flux with an exact
  hyper-dual hvp: sfc's own verify refuses the active patch with hvp 4e-14 (the bug reproduced), install_flux_verified
  accepts it (hvp along f 4e-4, along u 4e-14), a no-op patch is refused, a 2nd install is refused; gate verdict;
  reset-failed).  ltj_drytest 3b: all gates fail while a setup passes -> exit 11; reset-failed + rerun -> setup not
  relaunched, exit 0.  ltj_dry.slurm E: ltj.py fluxcheck on the real JAX-Fluids f of SHV_64 / TGC_64 at u(0) (CPU).
- Commits eb4ead22 (fix) + ea79eff3 (review MAJOR); fresh Opus review: no CRITICAL.  Tree s5_trees/ea79eff3.
- Open (flag to smooth_flux_cmp's owner): sfc.py's own install check keeps the blind hvp-along-u gate.
- CPU dry run 28231941 (tree ea79eff3, mit_preemptable; 28230345 on mit_normal cancelled: queued till ~17:00): scheduler
  sim 17/17 (incl. 3b exit 11 + reset-failed resume), bodies to preflight rc 0, budget 0.95 refused rc 4, both setups
  rc 0, fluxcheck on the REAL JAX-Fluids f at u(0): SHV_64 f 1.3e-4, J f 3.2e-5, hvp along f 5.9e-6, hvp along u 1.5e-20;
  TGC_64 f 6.1e-7, J f 6.5e-8, hvp along f 9.7e-9, hvp along u 1.2e-16.  The real f confirms the blindness of the old
  direction (along u is exactly round-off) and that the patch is active.

## D8. 7 Nov: Sanaa order "remove these gates ... I just want these runs to happen": every pre-science check RECORD ONLY
- Commit 6d5663ac (tree s5_trees/6d5663ac).  Still RUN and RECORDED (PASS/WARN/FAIL label + sfc.warn line), never
  blocking: the one-step identity (ident always rc 0; a crash is recorded as FAIL; NO task depends on it: job 1 refs
  depend on setup only, job 2 refs on nothing); the smooth-flux patch check (label PASS/FAIL in the install record);
  sfc.apply_smooth fingerprint (fingerprint_label), start-file sha, stock t0 / h, d round-trip; sfc reference-record /
  stored-record commit; sfc wire_case window / record sha; sfc.ref h_RK3 vs job 27564772 and the c 0 alignment; alpha0
  samples (alpha0 falls back to the wave speed at u0, record only); ljc rung-rule record, setup / start sha, rebuilt u(0)
  and h_RK3 (the record's h stays pinned), registry readback; ltj.scope; the job body's manifest and tree gates.  The
  reference self-convergence verdict was already record only.  Warnings go into the reference record
  (warnings_record_only) and the case tag.  sfc.slurm's sfc.py sha line updated.
- KEPT (the only refusals): memory preflight + scheduler admission, per-run finiteness guard (BREAK row, ladder goes
  on), the L40S check.  Also kept: genuine missing inputs (a record without d, a non-finite reference / warm-up).
  Exit 11 now = every reference failed.
- Diagnosis answer to the exception clause: the smooth flux IS installed in every science process (f changed 5-17 %
  in the failed GPU identities; the CPU fluxcheck confirms on the real f); nothing to fix there.
- Light review (fresh Opus): no breakage found.  Tests: test_ltj 44/44, test_ljc ALL OK, test_sfc ALL OK (refusal
  tests turned into WARN tests).
- reset-failed on run_ltj2 (18 markers removed) and run_ltj1t (14 removed; KEPT setup:SHV_64 / setup:TGC_64 /
  prices:SHV_64 / prices:TGC_64 rc 0, so the 6929 s TGC setup and both price tables are reused).
- RESUBMITTED into the existing run folders: Job 2 = 28233542 (ltj2_3d, run_ltj2), Job 1 = 28233543 (ltj1_3d,
  run_ltj1t), both tree s5_trees/6d5663ac, --exclude=node3006,node4207; scheduler CPU dry run 28233544.
- Wall estimate unchanged: Job 2 ~5-8 h; Job 1 ~15-30 h (setups / prices reused, so ~2 h less than D6).

## D9. 7 Nov: robustness on mit_preemptable (GraceTime 0, REQUEUE; preemptions every 15-60 min) -- built, NOT submitted
- Found read-only: (1) sfc.ref's reference triple saves no progress (a preemption restarts the ~5.5 h SHV reference from
  zero); (2) ltj_sched counted a try at every LAUNCH, never given back on a hard kill: run_ltj1t's sched.json had
  ref:SHV_64 / ref:TGC_64 at tries 2 with no marker, so their next real failure would have been final; (3) restart cap 20
  (job 2 reached 3 restarts in 40 min).
- Commit ec4b8298 (code robustness only; no number path changed; sfc.py untouched):
  A. ltj.py swaps sfc.build_reference (module global, called by sfc.ref) for build_reference_ckpt: the same loops, the
     same step sequence; checkpoint at c boundaries every LTJ_REF_CKPT_S = 600 s (or LTJ_REF_CKPT_STEPS) and at every leg
     end, in <work>/ltj_ref_ckpt/<case>/ (state + the per-step monitor series so far, each with its sha; meta.json written
     last; tmp + fsync + rename).  Each leg (h/4, h/8, h/2) resumes on its own, finished legs are kept; the warm-up
     (192 steps) is redone and the checkpoint is keyed on the sha of the warmed start (a different start is never
     resumed); walls summed over segments.  After the final record: json/<camp>/ltj_ref_resume/<case>.json (resumes,
     segments), then the folder is deleted; a kill between the final record and the monitor record rebuilds the latter
     from the checkpoint series.  Arms / comparators: not touched (hfa / foc rung + run caches).
  B. ltj_sched: a try = an rc marker written (reap); hard kills and the scheduler's own TERM stop use none; an old
     sched.json is migrated once (no marker -> 0 tries, a marker keeps its count; tries_migrated recorded); a launch
     counter (warned past 20).
  C. ltj_body.sh: MAXRESTART=${LTJ_MAX_RESTARTS:-200} (was 20), guard (exit 6) kept.
- Tests: test_ltj.py 65/65 on the laptop (REAL sfc.build_reference and REAL integrators/baseline/rk3 on a numpy toy):
  ckpt version == sfc.build_reference bit for bit; 3 interruptions (h/4, h/8, h/2 legs) + resume -> record (same key
  order), grid files, final state and monitor series bit-identical, resumes 3; corrupt state -> refused, fresh start;
  other start -> never resumed; kill right after a resume keeps the count; finish deletes only after the final record,
  rebuilds a missing monitor record; tries: hard kill uses no try, fail + kill + pass passes, TERM stop no try, two
  failures final, migration once.  test_ljc ALL OK.  ltj_drytest scenario 7 (hard kill of scheduler + task, then
  fail-once -> pass); ltj_dry.slurm F (ltj.py refresume: real JAX-Fluids f of SHV_64 on CPU, SIGKILL twice, resume,
  bit-identity compare).
- Fresh Opus review (resume + tries only): no CRITICAL; 1 MAJOR (kill between the final record and the monitor record
  lost the monitor series) FIXED; MINOR fixed: meta key order (unsorted, so the record bytes are unchanged by a
  resume), resume count saved at once, monitor 'last clean' reset; MINOR noted: the h/4 grid files are not sha-checked
  on resume (the key pins the start; nothing else writes that folder); if XLA were not bit-reproducible across nodes,
  every resume would be refused (safe, no progress): check the log for "resumed at c", not "not resumed (key".
- Deployed (safe wrapper): s5_trees/ec4b8298, DEPLOY OK 441 files.
- CPU dry run 28245569 (tree ec4b8298, mit_preemptable, LTJ_DRY_JOBS=1, fluxcheck skipped): ALL OK.  A scheduler sim 19/19
  (incl. 7 hard kill: no marker, tries {}; rerun fail-once -> pass, tries 2, rc 0); B job 1 body to preflight rc 0, budget
  0.95 refused rc 4; D both setups rc 0; F refresume on the REAL f of SHV_64 (CPU): uninterrupted rc 0 (46 monitor rows);
  SIGKILL at step 11 (h/4 leg) rc 137, resumed + SIGKILL at step 25 (h/8 leg) rc 137, resumed to the end rc 0; record,
  grid files, final state and monitor series bit-identical, resumes 2 (legs ref, fine).
- Live state seen read-only (28233543 running 1 restart, tree 6d5663ac): run_ltj1t markers setup / prices / ident rc 0,
  refs running with launch-counted tries 2.  On resubmission the new code migrates those to 0 (no marker); no
  reset-failed is needed unless a failed marker (rc != 0) appears before then.  The running references have no
  checkpoint (old tree): they restart once from zero, then checkpoint.
- READY (NOT submitted; only after Sanaa approves cancelling 28233543 and it has left the queue -- the guard refuses
  otherwise; same partition mit_preemptable, same run folders, markers reused):
  P=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs; R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1t; T=/home/sanaamz/s5_trees/ec4b8298/Stable_implicit_ML_augmented_time_integration_scheme; squeue -h -u $USER -n ltj1_3d | grep -q . && echo "STOP: ltj1_3d still queued/running" || { ls $R/state/rc; cd $T/experiments/S5_3d/lean_two_jobs && sbatch -p mit_preemptable --exclude=node3006,node4207 -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,LTJ_OUT=$R,LTJ_WORK=$P/work/run_ltj1t,LTJ_LASTFIELD=$P/lastfield/run_ltj1t,LTJ_MON=$P/monitor/run_ltj1t,LTJ_DUMP=$P/dumps/run_ltj1t,LTJ_CASE_ROOT=$P/cases/run_ltj1t,LTJ_PRICE_ROOT=$P/prices/run_ltj1t ltj1.slurm; }
  (only if a marker with rc != 0 is listed first: $HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python -B $T/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py reset-failed --state $R/state)

## D10. 7 Nov: job 2 (28233542) arms all rc 1 -- the MAIN tree's integrators shadowed the stamped tree's; fixed, Job 2 resubmitted
- Symptom: 28233542 COMPLETED exit 0; ident + ref KHr_64 / TGVL_64 rc 0 (kept); all 6 arms rc 1 (`module
  'integrators.scheme.rhem3' has no attribute 'preset_switches'`, hfa.py:183 expected_options); all 8 cmp "no arm rows yet".
- Root cause (import trace, CPU job 28249803): fourth_order_cmp/code/foc.py:47-48 APPENDS SI after site-packages; the
  venv's jax_fvm_parent.pth puts the MAIN root there first (sys.path index 31 main, 32 SI); c3d.py:78 / a3c.py:44 /
  s5_run.py:38 skip their insert(0, SI) (SI already present). So integrators + ml3d came from the main tree in every
  process of both lean jobs (first import: s5_run.py:102 via hfa.wire_case). The main tree's rhem3 predates g10.
- References unaffected: every main-tree integrators / ml3d module loaded (provenance records of run_ltj2 + run_ltj1t)
  is byte-identical to the stamped copy except integrators/rhs/jaxfluids_heat.py, which differs ONLY by an added function
  (L3D.solve_tx, the inexact solve), never called by an RK3 reference.  ident / ref markers kept.
- Fix (commit fb21a303, ltj.py only on the number path): SI moved to sys.path[0] before any import; a per-process exit line
  "[ltj] tree check: OK (n modules ...)" (record only).  ltj.py armsmoke (CPU): hfa's real ref + arms entry point on TGV16
  (toy base, window 4 h_RK3), g10_plain, then one RK4 (foc) + one RK3 (s5_run) comparator step; all integrators / ml3d
  from SI.  ltj_dry.slurm G: armsmoke + the job-2 arms task command lines (plain, netA) to the E31 context (exit 77).
  Scheduler: exit 13 when every arms task ("arms": true) failed; drytest 3c.  test_ltj 73/73 (laptop).
- Fresh Opus review (import fix + smoke): import fix holds (no later path change can put the main root ahead of SI);
  MAJOR: s5_run.rung gives a rhem scheme at least 3 steps, so --Ns 1 ran 3 steps and the row was completed=False (still
  status ok) -- fixed in a follow-up commit (--Ns 3, requires completed and Nt 3); MINOR: tree-check line prints OK at
  n = 0 -- fixed ("NONE LOADED").  Exit-13 logic: no defect.
- Deployed s5_trees/fb21a303 (441 files, sha verified in place; the deploy's own echo was cut by the 90 s wrapper timeout).
  CPU dry run 28251156 (fb21a303, mit_preemptable): A scheduler sim 21/21 (incl. 3c exit 13), B job 2 to preflight rc 0,
  budget 0.95 rc 4, G1 armsmoke rc 0 (row ok, err_T rel l2 1.83e-8, preset g10 effective, RK4 / RK3 steps finite, rhem3 =
  fb21a303's, 14/14 modules from SI), G arms plain / netA to the context rc 77 with tree check OK (5 / 8 modules).
- Job 2 RESUBMITTED: reset-failed on run_ltj2 (14 markers removed: 6 arms + 8 cmp; ident / ref rc 0 kept) -> 28251823
  (ltj2_3d, tree fb21a303, mit_preemptable, --exclude=node3006,node4207).
- Job 1 (28233543, tree 6d5663ac) still running its references; its arms would hit the same crash.  Cancel was approved by
  Sanaa via the coordinator, but the scancel was blocked by this session's permission system: NOT cancelled.  READY:
  scancel 28233543; then, once it has left the queue:
  P=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs; R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1t; T=/home/sanaamz/s5_trees/fb21a303/Stable_implicit_ML_augmented_time_integration_scheme; squeue -h -u $USER -n ltj1_3d | grep -q . && echo "STOP: ltj1_3d still queued/running" || { ls $R/state/rc; cd $T/experiments/S5_3d/lean_two_jobs && sbatch -p mit_preemptable --exclude=node3006,node4207 -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,LTJ_OUT=$R,LTJ_WORK=$P/work/run_ltj1t,LTJ_LASTFIELD=$P/lastfield/run_ltj1t,LTJ_MON=$P/monitor/run_ltj1t,LTJ_DUMP=$P/dumps/run_ltj1t,LTJ_CASE_ROOT=$P/cases/run_ltj1t,LTJ_PRICE_ROOT=$P/prices/run_ltj1t ltj1.slurm; }
  (reset-failed first only if a marker with rc != 0 is listed:
  $HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python -B $T/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py reset-failed --state $R/state)
- Standing rule (INCIDENT_LOG): every dry run exercises each task type's REAL entry point; a provenance line "loaded
  from outside the stamped tree" for integrators / ml3d is a defect, not a note.

## D11. 9 Nov: ARK3 / ARK4 warm-started equal-error search (Sanaa, option A) -- built, NOT deployed, NOT submitted
(Asked for as "D10"; D10 already exists, so this is D11.)
- Why: job 28252585 (ltj1_3d, tree fb21a303, run_ltj1t) spends 6-19 ARK3 / ARK4 runs per rung at ~2 h each; the
  TGC_64 ARK3 / ARK4 error curves are monotone at every measured point.  RK3 / RK4 sit on a jagged stability cliff
  (a different start can change the pair): they keep the cold search, unchanged.
- Commit 611337bb (branch ark-warmstart-20261109 off 728a2231, so rhem3 / g10 = the running tree's): ltj_warm.py +
  ltj.py search_start(); hfa.py / foc.py NOT edited (their sha gates hold).  Job-1 config adds `--search-start warm`
  to the ARK3 and ARK4 commands only; ltj.py strips it and swaps hfa.search in that process.
  Rule: guess N*_prev (e_prev / e)^(1/p), p 3 / 4, from the nearest finished rung (same case, comparator, norm,
  window); runs on disk = cache; secant / bisection to the same measured pair (N* meets, N*-1 misses) + the N*-2 check
  run.  No finished rung, unclosed, N*-1 breaks, or ANY measured run inconsistent with the pair -> hfa.search cold
  from the arm's N, unchanged; the match JSON records search_start, warm_fallback, warm_attempt (record only).
- Tests (laptop): test_ltj_warm 62/62, test_ltj 79/79.  Replay of the measured TGC_64 rel l2 probes (warm guess
  values between measured points are log-log interpolated; every pair and N*-2 is a measured run):
    ARK3 rung 1821: cold 9906 (6 runs), warm = cold (first rung)   ARK3 rung 1300: 9633 / 9633, 6 -> 3 runs (13.1 -> 6.6 h)
    ARK4 rung 1821: cold 5604 (6 runs), warm = cold (first rung)   ARK4 rung 1300: 5482 / 5482, 6 -> 4 runs (10.9 -> 8.2 h)
                                                                   ARK4 rung  929: 5075 / 5075, 6 -> 4 runs ( 9.9 -> 7.6 h)
- Fresh review (one agent, diff + spec only): no blocker; minor: stale ltj.py hash in LTJ_MANIFEST (fixed before
  commit); residual risk only on a multi-crossing curve (watch warm_fallback / non_monotone); the swap's reach into the
  real hfa.ark3 / foc.cmp is covered by the dry run (stage D), not by laptop tests.
- PENDING (ORCD socket down at 13:5x 9 Nov, orcd_safe exit 99): deploy, then the CPU dry run on a COPY of run_ltj1t:
    bash <scratchpad>/deploy_safe.sh --wt <worktree> --ref 611337bb --dest s5_trees/611337bb   (ORCD_TIMEOUT=1800)
    T=/home/sanaamz/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
    cd $T/experiments/S5_3d/lean_two_jobs && sbatch --export=ALL,S5_CODE_ROOT=$T ltj_warm_dry.slurm
  Pass = A1/A2 rc 0, D every ARK3 / ARK4 command rc 78 or 0 with a [warm] line naming the previous rung, copy
  byte-identical, E ARK3 / ARK4 / RK3 rc 77 (WARM line for ARK3 / ARK4 only, tree check OK).
- READY resubmit (do NOT run until the verifiers pass and Sanaa says so; same script and flags as 28252585):
  scancel 28252585; then, once ltj1_3d has left the queue:
  P=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs; R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1t; T=/home/sanaamz/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme; squeue -h -u $USER -n ltj1_3d | grep -q . && echo "STOP: ltj1_3d still queued/running" || { ls $R/state/rc; cd $T/experiments/S5_3d/lean_two_jobs && sbatch -p mit_preemptable --exclude=node3006,node4207 -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,LTJ_OUT=$R,LTJ_WORK=$P/work/run_ltj1t,LTJ_LASTFIELD=$P/lastfield/run_ltj1t,LTJ_MON=$P/monitor/run_ltj1t,LTJ_DUMP=$P/dumps/run_ltj1t,LTJ_CASE_ROOT=$P/cases/run_ltj1t,LTJ_PRICE_ROOT=$P/prices/run_ltj1t ltj1.slurm; }
  (--requeue, the L40S request, 2-00:00:00 and USR1@900 come from ltj1.slurm itself; reset-failed only if a marker
  with rc != 0 is listed: $HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python -B $T/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py reset-failed --state $R/state)
  Check the flags against `scontrol show job 28252585` before use (not verified: ORCD was down).
- Expected first lines that prove a resume:
    main log:  == lean job 1  tree /home/sanaamz/s5_trees/611337bb/... (611337bb...)  out .../run_ltj1t ...
               == lean_two_jobs manifest: ok (8 files)
               [sched ...] launch cmp:TGC_64:ark3 / cmp:TGC_64:ark4 / ... (NO launch of the rc-0 setup / prices / ref /
               arms tasks: their markers are kept)
    task log (log/task_cmp_TGC_64_ark3.log):
               [ltj HH:MM:SS] search start: WARM for TGC_64 ARK3 rel_l2 (variant cold, window <W>; runs .../ark3/TGC_64__T<W>; ...)
               [ltj HH:MM:SS] [warm] TGC_64 ARK3 rel_l2 rung N_arm 929 (e 8.42e-10): from rung N_arm 1300 (N* 9633, e 6.45e-10), p 3 -> guess N ...; <n> runs on disk
               (rungs 1821 and 1300 print nothing: their match JSONs exist and are skipped; 8350 / 8699 load from disk)
    task log (log/task_cmp_TGC_64_ark4.log): the same with ARK4, rung N_arm 663, from rung N_arm 929 (N* 5075), p 4.
    RK3 / RK4 task logs: no "search start: WARM" line.

## D12. 9 Nov: warm-start deployed, dry-run passed, 28252585 cancelled, job 1 resubmitted as 28521298 (tree 611337bb)
- Deploy: 611337bb -> /home/sanaamz/s5_trees/611337bb (DEPLOY OK 444 files; DEPLOY_COMMIT.txt = 611337bb54a3...).
- Dry run 28502674: A-D all OK, but stage E never exited 77: the cmp tasks wire their case from the case root (ljc) and
  never reach e31ctx.context, so S5_TEST_STOP_AT_CONTEXT cannot fire; the first new N started a real CPU ARK3 run
  (in the copy only).  Cancelled.  Fix e544a0f8 (ltj_warm_dry.slurm only): stage E under `timeout 420`, 124 counted
  as 77, warm lines required for ARK3 / ARK4, none for RK3, no Traceback.  Shipped by sha (2f03261e) to
  /orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/dry/fix_e544a0f8/ and run against the 611337bb tree (tree unchanged).
- Dry run 28506106 (CPU, node3310): every stage OK.  A1 62/62-replay, A2 OK; C: ARK3 / ARK4 commands warm, RK3 / RK4
  cold; D: 8 ARK3 / ARK4 commands rc 78, copy byte-identical; E: ARK3 / ARK4 / RK3 real entry point + real case
  wiring into the first new run.  Warm lines: TGC_64 ARK3 rung 929 from rung 1300 (N* 9633), p 3 -> guess 8816,
  29 runs on disk; TGC_64 ARK4 rung 663 from rung 929 (N* 5075), p 4 -> guess 3490, 21 runs on disk.
- Two independent read-only verifiers (Sonnet): both GO on data safety (rc markers + match / per-N JSONs present
  and read by the new code via the writers' own path functions; wjson is temp + os.replace, so a killed probe leaves
  no N*.json; the scheduler only deletes a launched task's own peak / rc; ltj1.slurm, ltj_body.sh, ltj_sched.py
  byte-identical to fb21a303; RK3 / RK4 get no flag).  Both made it conditional on deploy + dry run first and on
  letting the ARK4 probe finish.
- Timing (judgement): the in-flight ARK3 probe (N 8734) and ARK4 probe (N 3250) were runs the warm search needs as
  well, so waiting cost nothing: waited for both (ARK3 17:20:51, ARK4 17:25:52; both rung pairs now closed:
  ARK3 rung 929 N* 8735 / 8734, ARK4 rung 663 N* 3251 / 3250).  scancel 28252585 at 17:26:48 (CANCELLED, restarts 2,
  no requeue copy).  Lost: ARK3 ~6 min, ARK4 ~1 min, RK3 ~4 min, RK4 ~42 min of in-flight probes (~0.9 probe-h).
- Resubmit 17:28:08: job 28521298, line of D11 verbatim (tree 611337bb); scontrol: mit_preemptable,
  ExcNodeList node[3006,4207], 1 L40S, 16 cpu, 128G, 2-00:00:00, Requeue=1, StdOut run_ltj1t/log/ltj1_3d.28521298.log;
  every LTJ_* path equal to 28252585's SubmitLine.  All 10 rc markers rc 0 (no reset-failed needed).

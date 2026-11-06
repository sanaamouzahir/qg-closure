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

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

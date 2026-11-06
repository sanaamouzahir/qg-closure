# LOG -- new low-q 3-D cases (lowq_new_cases)

## D1. 5 Nov late: design, code, laptop tests
- Read: order_loss AUDIT_PIPELINE.md, run_ol1 ORDER_LOSS.md, PLAN section 6 + ol3.py, job 28030008 CAUSES.md (heaters:
  limiters fire on 289 / 289 states, limiters off -> NaN; hot bump: no limiter, RK3 3.01), s5_run.Case, e31ctx, the
  E31 runner's make_ctx31 / E26 make_ctx, DXA's hot-bump state builder (dxa_prep_hot.py, copy of e8b build_hotcond),
  HOTCOND_64's setup files and state.json on ORCD, ctx16.py (the S5 wiring context builder).
- Choice of context path: ctx16.make_ctx(name, N=64) with the candidate's setup registered in ctx16.CASES16 at run time
  (no stored state folder, no E31 registry patches, ctx16.py unchanged).  Same residual (e2_wrapper.build_residual),
  e6_core operators, temperature tangent and upwind-5 swap as the E31 contexts; declared differences in PLAN section 2.
- Candidates LQ1 / LQ2 / LQ3 (PLAN section 2); design numbers from lq_cases.estimates (numpy).
- Pass rule written in PLAN section 3 and as constants in code/lq.py before any run.
- Laptop tests (test_lq.py, numpy only): set-ups serialise, IC strings periodic in value and slope, O(1) p / rho,
  conduction-limited h_RK3 (ratio > 100), verdict logic on synthetic records (pass / fail / no verdict / STOP, one
  smooth flux suffices, invalid RK3 harness gives no verdict, production order not ruled), report on an empty OUT.

## D2. Deploy, dry run, CPU smoke
- Commit 49f80b94 (code 70e00382 + gates) pushed; deployed through the safe wrapper to ~/s5_trees/49f80b94: DEPLOY OK
  384 files.  Dry run on the login node (lq.slurm, lq_smoke.slurm): 23 sha gates, main-tree chain, the four main-tree
  context modules, import walk PASS, lq imports without jax, test_lq.py passes on ORCD.
- CPU smoke job 28036059 (16^3, reference h/2, wiring only, never a reported number): rc 0, all three entry points end
  to end (LQ1 stock, LQ2 lf, LQ3 lfsoft): u(0) vs the IC formula 8e-17 - 9e-17; 0 limited states; formula without
  fallback at CFL 0.04 / 0.08 / 0.17; q medians 0.02-0.18 (16^3); formula pair orders 5.2-6.0 where above the (coarse
  smoke) reference floor; member arms run (every member step carries substep_fallback by construction, as in ol).
- GPU job: waiting for fewer than 2 of our GPU jobs (4 sfc jobs queued at submission time of the smoke).
- 20:22 queue check: 4 of our GPU jobs (sfc_lf / sfc_soft, pending): not submitted.  At the next check (20:42) the safe
  wrapper returned 99 (ORCD_SOCKET_DOWN), confirmed once: STOP per the access rule.  The GPU job is NOT submitted.
  To launch once the socket is back and fewer than 2 of our GPU jobs are queued / running:
    cd ~/s5_trees/49f80b94/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lowq_new_cases &&
    sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/49f80b94/Stable_implicit_ML_augmented_time_integration_scheme lq.slurm
  Output: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lowq_new_cases/run_lq1/md/LOWQ_SCREEN.md

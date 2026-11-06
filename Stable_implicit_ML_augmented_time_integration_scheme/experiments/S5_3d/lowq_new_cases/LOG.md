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

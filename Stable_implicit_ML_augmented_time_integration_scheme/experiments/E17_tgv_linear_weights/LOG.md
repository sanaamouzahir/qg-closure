# E17 log (coordinator events; times EDT, laptop clock)

- 2026-10-08 18:40: START. Read E15 (spec, log, e15_gpu.py), E12 (e12_gpu.py, Taylor–Green rows 186g–186m), E11 Track
  S2b (e11s2b_gpu.py, the UPWIND5 mechanism in e11s_gpu.py). One ORCD probe (orcdw, login007): socket OK; E15 heater
  chains running, E15 blast/Taylor–Green and E16 pending (per-user GPU limit 2). JAX-Fluids 819edcd: PositivityCounter
  has interpolation_limiter (limited faces) and flux_limiter (Σ(1 − θ), the NASA limiter); per-field counts not
  available. E12 Taylor–Green 128³: K = 400, 82 reference checkpoints incl. 400 (h4_000400.npy present). E15 Taylor–Green
  entries: none yet.
- ~18:45: user addition: ladder of rows 2 and 3 extended with 60h and 70h (same end-time rule).
- ~18:50: spec/SPEC.md written (Part A plan + additions; Part B choices). End-time rule: largest multiple of Δt ≤ 400h
  (30h → 390h, 60h → 360h, 70h → 350h); the hand-over "360h" for 30h conflicts with its own "12 steps" (= 390h); 390h used.
- ~18:55: user additions: limiter counts in every cell (both limiters, total and max per step), cross-reference
  difference linear vs WENO-Z h/4 reference at 400h (by field, by |k| shell, slice plot), incident-log correction.
  SPEC Part A items 4–5 and B2/B5.
- ~19:30: code written: e17_gpu.py (imports e15_gpu / e12_gpu read-only; UPWIND5 copied verbatim from E11; one counted
  f for every method; own RK3/split/reference loops with limiter counts), e17_tables.py (incl. the cross-reference),
  e17_plots.py, e17_chain.slurm / e17_smoke.slurm / e17_final.slurm (all --nice=300), deploy_e17.sh,
  test_chain_rules.sh. Laptop tests: test_chain_rules.sh PASS; tables + plots on an empty set and on a fake set built
  from E12's Taylor–Green entries: no crash.
- ~19:40: deployed 10 files (sha equal). ORCD: test_chain_rules.sh PASS; JAX-Fluids module sha256 recorded from the ORCD
  install (new standing rule). Submitted smoke 25333623 and chain e17_TGVL_128 25333624 (afterok smoke), --nice=300.
  Incident-log correction (Part H "version mismatch") appended to docs/INCIDENT_LOG.md. One waiter, 25-min polls.
- 2026-10-08 ~21:23 (found 21:50 by the supervisor; the E17 coordinator had died): smoke 25333623 FAILED at SETUP:
  verdict impulse_equals_classical_le_1e-14 false because the impulse response had NO nonzero output
  (nonzero_weights = [] for both sides) — the test's index-layout assumption (impulse at the padded centre, output
  searched for 5 nonzeros) does not hold for reconstruct_xi's output layout. Every other SETUP check passed:
  reconstruction additivity and homogeneity 3.4e-16 (6 axis/side combinations), f_lin vs f_WZ rel. 3.6e-2,
  WENO5-Z contrast 0.16–0.19, counted = uncounted bitwise, RK3 builders bitwise equal, uncounted RC.f disabled.
  Every other smoke entry was "not_run:setup_not_ok".
- 21:58: fix: the impulse response is recorded only (with the output shape and nonzero count); the GATE is a
  layout-independent polynomial test (e17_gpu.poly_tests): cell-average fields of degree 1 identify every output face
  coordinate (half-integers), degrees 2–4 must be reproduced exactly (≤ 1e-12 rel.), the degree-5 field must equal the
  classical (2, −13, 47, 27, −3)/60 formula (≤ 1e-12 rel.; left/right orientation tried and recorded). Verified on the
  laptop against a numpy mock of classical upwind5 (errors 3e-16 … 2e-15; a 4th-order central negative control fails
  at degree 4 by 7e-7 and at degree 5 by 3.5e-6). Tables row added. py_compile + test_chain_rules.sh PASS; deployed
  (sha equal). results/smoke moved to results/smoke_attempt1 (kept); SMOKE_FAIL renamed SMOKE_FAIL_attempt1; smoke and
  chain resubmitted (--nice=300). Detached watcher w_E17 25346417 (E20) writes results/STATUS.md.
- 2026-10-09 01:10–01:16: second smoke 25347133 FAILED: SETUP now passes every gate (polynomial reproduction
  0–1.6e-16, degree 5 = classical to ≤ 3e-16, orientations left/right), but REF4|TGVL_64 ended
  "error:TypeError: 'NoneType' object is not subscriptable" at run_ref: p = get_plan(case) is None because the plan is
  written only after the probe, and the entry order was SETUP, REF4, REF2, PROBE. Everything behind REF4 was not_run.
- 10:40 (supervisor): fix — entry order SETUP, PROBE, REF4, REF2 (the probe needs no reference; E15 ran its probe
  first too); run_ref returns a clear not_run status if the plan is still missing; test_chain_rules.sh order assertion
  updated. py_compile + test PASS (laptop, ORCD). Deployed (e17_gpu.py 66257361…). results/smoke →
  results/smoke_attempt2, SMOKE_FAIL → SMOKE_FAIL_attempt2 (kept). Smoke + chain resubmitted (ids in the autonomy log).
  This smoke is the first job importing the redeployed cancellation-free WENO tangent (not used with linear weights,
  but imported by the E2 wrapper).
- 14:45 (E26 agent, coordinator item 5) Laptop copy synced read-only from ORCD: PROVENANCE.md, report/E17_tables.md, report/plots, report/smoke, results/{STATUS.md, SUCCESSORS.md, CHAIN_JOBS, WATCH.log, plan_TGVL_128.json, curves.json, xref.json, SMOKE_PASS, FINAL_DONE, ALL_DONE_TGVL_128, entries/}. (On ORCD results/ is a symlink to /orcd/pool/005/sanaamz/E17/results; the laptop holds a plain folder.) Pending successor 25410133 had no work and was cancelled per Sanaa ruling 1 (see the E11 autonomy log 2026-10-09 14:35).

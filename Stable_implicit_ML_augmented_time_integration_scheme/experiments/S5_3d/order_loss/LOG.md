# Order-loss investigation, 3-D: log (5 Nov 2026)

Spec: experiments/S5_3d/spec/ORDER_LOSS_3D_INVESTIGATION_spec.md v1 (binding). Branch order-loss-3d-20261105, off
faster-scheme-20261105 at 982f17f8. Job plan and the verdict rules: PLAN.md (written before the run).

## D1. Static analysis: the 3-D step against the 1-D step (same rule set)

Files compared:
- 3-D: integrators/scheme/rhem3.py at 982f17f8 (sha 4fbcebd9..., the module the g10 jobs import; byte-equal to the
  faster lane's gate) and integrators/rhs/jaxfluids_heat.py (the JAX-Fluids adapter).
- 1-D: HighOrderIntegration_18oct_v2/.../integrators/sanaa/rhem3.py (laptop working copy WITH its uncommitted 30 Oct
  edits; read only, nothing committed there) and coefficients.py.

Line by line (3-D file:line = 1-D file:line):

1. Weights. 3-D reads the exact rationals from weights/rhem3_Q23.json (sha asserted, rhem3.py:65-89) and asserts the
   order conditions at x = 0 (rhem3.py:84-86). They equal coefficients.py:186-194 (HEM3, ALPHA3, PRED3_N, PRED3_ND,
   QUINTIC) entry for entry. E^-1 by partial fractions (rhem3.py:127-157, residues checked to 1e-13 at three points);
   1-D forms E(hL)^-1 directly. Same operator.
2. History part r (f-form). rhem3.py:2044-2046 = 1-D rhem3.py:586: P u_n + h EW0 f_n - X EW0 u_n + h EWm1 f_m - X EWm1
   u_m + h EWm2 f_q - X EWm2 u_q, one Horner in X = h L. Identical terms, identical L for every term.
3. Pass map. rhem3.py:2075-2084 = 1-D rhem3.py:618-621: u - E^-1[r + h EW1 f(u) - X EW1 u + h^2 EWd (J f + f_t)(u) -
   h X EWd f(u)]. Identical.
4. Stage time. Both evaluate f, J f and f_t at t_{n+1} = t_n + h only (rhem3.py:2025, 2079-2081; 1-D :556, :618). There
   are no intermediate stage times in this scheme.
5. History storage and indexing. 3-D keeps S = {u, um, uq, f, fm, fq, Jf, t} (rhem3.py:2024) and shifts it as
   (u, um, uq) <- (u_{n+1}, u_n, u_{n-1}), (f, fm, fq) likewise, Jf <- J f at u_{n+1} (rhem3.py:2328-2329; after a
   sub-step fallback rhem3.py:1471-1473, the same shift with f and J f recomputed at the macro-step end). 1-D keeps
   (t, u) per level and re-evaluates f from a cache (1-D :556-558). Same data, same order (q = n-2, m = n-1, n).
6. The Δt of the history. 3-D stores NO per-level times: the levels are assumed spaced by the current h. 1-D computes
   w1 = (t_n - t_{n-1})/h, w2 (1-D :561) but with varstep False (its default, :562) it ALSO uses the uniform weights.
   The 3-D histories are uniform by construction: start_ramp1d puts the levels at t0 + dt, + 2 dt, + 3 dt
   (rhem3.py:1993-2009: sub-steps dt/16, dt/16, dt/8, dt/4, dt/2 to t0 + dt, then two macro steps of two dt/2 halves);
   exact_history at t0, + dt, + 2 dt (rhem3.py:3490-3497); a fallback always completes the whole macro step
   (rhem3.py:1457-1467); march3 marches at constant dt and restarts with the start rule after a halving
   (march3.py:44-82; g7 rules never halve). No path builds a non-uniform history. Units: dt is absolute everywhere.
7. Quintic predictor and estimate. rhem3.py:860-866 (kernels), :2109, :2259-2260 = 1-D :658, :1046-1048.
8. How f, J f and t are passed. 3-D: f(u, tn1), jvp(u, f, tn1) + ft(u, tn1) through the counted problem
   (rhem3.py:882-894, rhem2.py:251-257). jf 'fd' (g10 switch 1) replaces J v by [f(u + eps v) - f(u)]/eps,
   eps = sqrt(eps_mach)(1 + |u|)/|v| (rhem3.py:902-933): relative error ~1e-8, the same f, same t.
9. The JAX-Fluids RHS (jaxfluids_heat.py). Prob3D.f(u, t) returns ops._f(u): t is IGNORED (:106-107); ft = 0
   (:121-122); jvp = ops._jC = jit(jax.jvp(RC.f)) (:110; e6_core Ops:202-208), the forward-mode tangent of the same
   residual (UPWIND5 = LinState: stable_tangent False, no custom JVP). The residual closes over t and dt FROZEN at
   the state's build time (e2_wrapper.set_point; e17_gpu make_counted passes Rr.t, Rr.dt to compute_rhs, :300).
   With no heater (KH, TGV) f is autonomous, so a frozen t is exact; JAX-Fluids' "forcings computed once per step"
   does not arise because the scheme never calls JAX-Fluids' integrator, only its residual. The heater cases are
   different: there f(u, t) ignores the heater's time dependence (order 1 for EVERY method, RK3 included, in
   order_tables_per_case_20261105.md, strong / weak heater): not the subject of this spec.
   Hidden state seen statically: L3D.__init__ sets ops.un = uP and ops.force_exact_5field = True
   (jaxfluids_heat.py:154-155). ops._f / ops._jC do not read ops.un (they are jits of RC.f), so f should not
   depend on it; the job checks it bitwise (H2). The residual keeps JAX-Fluids' positivity block ON (e6_state
   STATES limiters 'on', e2_wrapper numerical_setup_for): interpolation / flux limiters are switches in f; the job
   counts their activity (H2). The convective flux is HLLC with Einfeldt speeds: branch switches (min / max of speeds,
   sign of S*) make f only Lipschitz across them (H3).

**D1 verdict: no difference in the formula path.** Weights, the history part, the pass map, the predictor, the
estimate, stage times, history order and spacing, and the f / J f / t plumbing are the same as the 1-D step. No bug.

## D2. Laptop checks (numpy, one process, no JAX-Fluids)

- integrators/tests/test_rhem3_id1d.py: the 3-D code against the 1-D code step by step on the 1-D Burgers-conduction
  and heater equations: max relative difference 5e-16 - 8e-16 per step, identical pass traces; "production rules on
  the 1-D problem: observed order 5.01". (The last cell, rules '1d' steep h 0.3, reports a pass-trace mismatch with
  equal states to 1.7e-15; that cell exercises sub-step fallbacks and the 1-D tree carries uncommitted 30 Oct edits:
  not an order question, noted only.)
- code/ol_toy1d.py (new): the 3-D code under the g10 preset and the order-arm setting on the same 1-D problem, ramp
  start and exact start, h 0.04 / 0.02 / 0.01: formula orders 4.87-5.39 (g10), 4.94-4.99 (order arm); member alone
  3.92-3.99. The 1-D code itself: 4.98 (then its own stop floor).
- code/ol.py h1 --xp numpy (new, the job's H1 test): the 3-D code on a (5, 8, 8, 8) array, f = Lam u (exact) and
  f = Lam u + 0.5 sin u (RK4 reference), L = the stiff diagonal of field 4, exact start, N = 8 / 16 / 32: formula LS
  order 5.07 (linear) / 4.78 (nonlinear), member 4.09 / 3.79, g10 preset (FD J.f, quintic, inexact, warm, bound
  estimate) 5.03 / 4.79.

So the 3-D code keeps order 5 (formula) and 4 (member) whenever f is smooth, with the production switches on. The
3-D p ≈ 2 (also for the member alone and with L = 0, job 27859760) must come from f itself or from how f behaves
along the 3-D trajectory: H2 (hidden state / limiters), H3 (flux branch switches), H4 (J v vs f). No fix is
written: there is no code bug to fix in the scheme. The decisive GPU job (PLAN.md) tests H2-H4 on the real f and
repeats H1 with jax arrays.

## D3. The job (PLAN.md), review, commit, deploy, submit
- First commit b64a4cf1 (PLAN v1, code, tests). Fresh-context review (a separate reviewer agent, code only): 6
  must-fix items, all fixed before any run:
  1. error floor at small Δt (an order-5 error at Δt/h 1 over 32 h can sit at the 1e-12 stop floors) -> point used
     only above max(1e-12, 10 x ref self-error), floor-control rerun at Δt/h 1 with tighter stops, >= 3 points or no
     slope;
  2. step-count bias (the exact start used 2 of the window's steps: 30/14/6/2 steps, LS bias -0.29) -> the window is
     [c0+16, c0+48] and the history sits before it: every arm takes 32/Δt steps;
  3. the local member rows were all dropped (member steps always carry substep_fallback) -> fell_back None there;
  4. the limiter census would fail on the unbound e17 jnp -> the E31 runner's guard (Z.L.jnp = Z.jnp);
  5. the H2 rule left out the only non-trivial check (fresh jit after L at another point) -> included;
  6. missing / None slopes read as pass or fail -> NO VERDICT; the PLAN consistency checks implemented as STOPs.
  Also: FD at s = 1e-1 dropped and minima over finite values; h/16 check keeps only the end state; GPU memory 7 x 0.11
  (h1 numpy on the CPU); census on both fluxes over 48 h; J v changed-check for the smooth patch; restart cap; the
  import walk in the dry run; kcache.py gated. test_ol 4/4 (new no-verdict cases).
- Coordinator's input (parallel pipeline audit, AUDIT_PIPELINE.md: start-transient hypothesis, the start states come
  from a WENO5-Z run while f is upwind-5): added BEFORE submission as test H5 (ol.py h5, report section, PLAN v3): the
  production ladder 2.5 / 5 / 10 h_RK3 from c = 0 and c = 100, one-step local orders at c = 0 and c = 100; the
  coordinator's verdict rule (>= 4 cause, <= 2.5 not). Note that H3 already measures from c0 = 200 (past the
  transient) with exact history. Superseded deploy: 2317ab92 (never run).
- Commit 6aaa2b5e deployed (safe wrapper only) to ~/s5_trees/6aaa2b5e: DEPLOY OK 372 files. Dry run on the login node:
  20 sha gates, main-tree chain, stored references, import walk PASS (jax not imported), probe options = fs.probe_opts.
- squeue: one GPU job running (heat RK3 28013386), the CPU render job already gone. SUBMITTED job 28022370 (ol1_3d,
  mit_normal_gpu, one L40S, --exclude=node3006, 03:00:00). Output: ~/Stable_implicit_ML_augmented_time_integration_scheme/
  experiments/S5_3d/order_loss/run_ol1 (md/ORDER_LOSS.md = the verdicts). Expected wall 1.5-2.5 h after start.

## D4. Job 28022370 finished rc 0; fetch; reconciliation; job 2 prepared
- Fetched run_ol1 (md / json / log, 240 KB, via the safe wrapper; --skip-old-files) to the laptop main tree.
- Reconciliation of the H3 STOP and the reading: RESULTS_ol1.md. Production flux p ≈ 2 (formula and member); smooth
  flux restores ≈ 5 / ≈ 4 on the resolved points; TGV smooth 3.1 = floor points; H4 shows J f is not the time
  derivative of f on the production flux.
- Job 2 (ol2.slurm, PLAN section 5) built, committed, deployed, dry run; NOT submitted.

## D5. Job 2 (28025536) result; job 3 built (every remaining cause, PLAN section 6)
- Job 2 finished (rc of the report: STOP on the local-vs-global rule, as in job 1). Hand-computed pairs, scheme norm,
  no-fallback rows: KH production formula 1.99, 1.45, 1.89, 2.77, 2.37 (LS 2.07), member LS 2.03; KH smooth formula
  5.04, 4.99, 5.02, 5.02 (Δt/h 2→8), member ≈ 4.0; TGV production formula 1.93 / member 1.79; TGV smooth formula
  4.7-5.0 (points under the 2e-11 floor rule, so the scripted slope is void), member ≈ 4.0 at Δt/h 6-12; RK3 3.0 on
  both fluxes. The STOP rule assumes a smooth f (local = global + 1); on the production flux local ≈ global ≈ 2 is the
  kink signature itself. Reading: the kinks of the production convective flux cap the order at 2; a smooth flux gives 5 / 4.
- Static reading of the heater f (JAX-Fluids at the deployed tree): the heater is a CONSTANT source
  Q = 8.36 exp(-r²/0.005) (Q1a 0.836), no t, no ramp; compute_custom_forcing evaluates the lambda on the mesh and
  ignores the primitives, so freezing it at build time is exact. Positivity: NASA flux limiter = BINARY switch to the
  first-order positive flux when a pseudo-step u ± 2 dt σ/dx F breaks ε (dt = the frozen state h_RK3); interpolation
  limiter = binary switch to first-order face values when a face p < 1e-10 or ρ < 1e-12. A switch is a jump in f
  (order 1 for every method), not a kink. Heater ambient p = 6e-4 with a ×1000 jump, front width 1/128 < dx = 1/64.
  Records: Q1a RK3 error grows in one-step jumps (c 105→111→112: 4.55e-7 → 5.08e-7 → 5.62e-7, scheme norm);
  the reference's own h/4-vs-h/8 difference is 5.3e-7 against an RK3 error of 1.86e-6 at Δt = h. No heater limiter census
  exists in any record (E16 has only cell min p).
- Job 3 = code/ol3.py + ol3_report.py + ol3.slurm, rules PLAN section 6 written before the run. Laptop test
  (scratchpad t_ol3.py: import without jax, report on synthetic records incl. an empty OUT): pass.
- Commit 7339dcee deployed (safe wrapper only, scratchpad deploy_safe.sh) to ~/s5_trees/7339dcee: DEPLOY OK 377 files.
  Dry run: sha gates, references (heater / hot bump c0 = 100 files), import walk PASS, ol3 imports without jax, report on
  an empty OUT gives NO VERDICT. No GPU job of ours queued or running (28025536, 28026140 completed): SUBMITTED job
  28030008 (ol3_3d, mit_normal_gpu, one L40S, --exclude=node3006, 02:30:00). Output run_ol3/md/CAUSES.md (partial
  report after wave A = the aux checks, full after wave B).
- WVU job 28026140 (run_wvu1/md/WVU.md, all checks pass): the upwind-5 RK3 local error from the WENO5-Z start is
  1.7e-8 (KH) / 7.5e-9 (TGV) at c 0 and decays to 2e-11 / 5e-12 by c 20-30 (the start transient is real; all order
  windows of jobs 2-3 start at c >= 224). Heaters: the RK3 local error per step is round-off (H1 ~5e-16, Q1a ~1e-13) at
  almost every c, with isolated one-step jumps (Q1a c 0: 8.6e-8, c 20: 2.4e-7, c 75: 2.1e-10), yet H1 is 9.9e-8 off
  its h/4 reference by c 99: the heater error enters as discrete events, the signature of a switch (jump) in f.

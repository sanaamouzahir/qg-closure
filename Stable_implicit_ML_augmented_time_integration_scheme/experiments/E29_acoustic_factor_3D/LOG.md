# E29 LOG (lane A1, acoustic factor 3D build; newest at the bottom)

- 2026-10-09 A1 start. Read: weekend orders, E29 spec (ends after section 1), E28 spec/brief T7/T0/T6/T6_cost/T7/LOG and
  code, E18 spec (the "E14 3.2 / 3.3" of the spec text is E18 spec 3.2 heat-consistent L_ac and 3.3 elimination), memory
  notes, lessons. Production 3D step mapped (E27 A4 'rat' chain: e26_gpu.run_new -> e15_gpu.march15 -> e10_reuse.StepR;
  6c = e10_lev6.MHeatX; E1 + guard = e15_gpu.E1Rule + e26_guard; f = e2_wrapper.build_residual with UPWIND5 from E17).
  Facts that bind the build: (1) the floor band lives only in E25 e25_guard.py (E26/E27 use e26_guard.py without it);
  (2) the 3D 6c heat block has five identical REAL factors (gamma from e6_weights); complex-shifted factors for Route-2
  weights exist only in E28's 1D code; (3) no deterministic-XLA flag is set anywhere in production; (4) the heaters'
  production items (1, 3, 5) include item 3 = chord WITHOUT the W_d term, which makes the inner factor
  mu(z) = 1 - (29/48) z only - inconsistent with the spec's A (with W_d). E29 laptop runs use the full chord (item 3 off)
  on every case; flagged as a decision item in the draft spec.

- 2026-10-09 P1 (one vs two complex solves), 1D part DONE: code/p1_onesolve_1d.py -> results/P1/onesolve_1d.json/.md.
  E28 operators imported read-only; 9 E28 states x CFL (c+|u|) {1, 4, 8, 16, 32}; F1 with exact scalar LU, F1 with
  Jacobi-COCG 1e-6, F2 (T6 elimination, exact scalar); right sides H^-1 G0 and white noise (270 cells).
  mu^-1 one-solve vs two-solve: worst max-norm relative difference 2.1e-16; backward errors |mu(B) z - q|/|q| equal for
  both forms in every cell (round-off: 1e-16..2.5e-13 with exact scalar solves, = the COCG tolerance level with COCG).
  Cost: shifted solves and scalar S matvecs exactly halved (e.g. F1 COCG at CFL 16: 52 -> 26 S matvecs per application).
  Full GCRO(10) inner solve with F1 (COCG 1e-6), unheated states: identical iteration counts in all 15 cells, solutions
  agree to <= 7e-16 (2.9e-9 in one capped cell, wave Mach 0.3 CFL 16, both forms at the 100 cap). Heated states:
  counts differ by 1-3 and solutions by up to O(1) relative - hypothesis: the production heat block (CG at 1e-3) is a
  NONLINEAR operator (E28 T4 found the same), so round-off perturbations change its CG counts. Addendum running with
  the exact heat block (CG 1e-10): code/p1_onesolve_exh.py.
  3D part: unit test T6 (code/test_e29_ops.py, 6^3 random smooth state, w heat-consistent and 0): one vs two 6.1e-16 /
  1.2e-15, backward error 3.9e-13 / 5.7e-13 at COCG 1e-13, S matvecs 20 vs 40 and 11 vs 22 (exactly half).

- 2026-10-09 3D operators: code/e29_ops.py (JAX): L_conv (upwind-5 derivative of the cell flux Jacobian + Roe |A|
  dissipation, |A| v = p(A) v with the quadratic interpolating |lambda| at u-c, u, u+c; exact for Euler), B_P (heat-
  consistent at rest, central-6), pi-elimination to one complex scalar Helmholtz equation + COCG with the FFT
  conditioner at mean coefficients (GMRES fallback on breakdown, counted), MuInv ('one' default, 'two' kept), ALin,
  InnerGMRES (flexible, k iterations from zero, scaled by the production norm weights). Weights are a WeightSet
  parameter (E28 e28_weights, env E28_WEIGHTS); mu from the set's x -> 0 values.
  Unit tests code/test_e29_ops.py: ALL PASS (|A|v polynomial vs eig 9.7e-15 incl. supersonic; jvp A v vs analytic
  4.3e-16; L_conv on a uniform state vs its symbol 5.0e-15; B_P matvec vs dense 1.9e-16; pi-elimination vs dense
  shifted solve 1.0e-15 / 2.3e-15; COCG+FFT 1e-12 vs dense 6e-13 (18 / 10 its); mu^-1 one vs two 6e-16 / 1.2e-15;
  A_lin vs dense 3.8e-16; inner GMRES k = n vs dense A_lin^-1 3.8e-15).
  Laptop cases: code/e29_jxf.py builds the REAL linear-weight JAX-Fluids residual (lane numerics, UPWIND5, limiters on)
  at any N from the production case JSONs (TGV P3 TGV_k2, heaters P2 Q1 / Q10), production e6_core.Ops on a laptop
  State, plus the viscous-only residual (term set V) for L_visc = its jvp. h_RK3 = JAX-Fluids' own step at CFL 0.5.
  Developed states: IC advanced with JAX-Fluids RK3 to the production restart time (TGV 1.2, Q1 0.6, Q10 1.1), cached.
  Unit walls at 16^3 (laptop, 2 threads): f 27 ms, heat JVP 9 ms, viscous JVP 12 ms.

- 2026-10-09 L_lin check (code/p3_llin_check.py -> results/P3/llin_check.json): uniform state with mean flow in all three
  directions, heat on, 16^3: |dt(J - L)v - dt L_lin v| / |dt(J - L)v| = 5.2e-16 / 5.3e-16 (jvp of the real f; smooth /
  white directions) - PASS (spec: 1e-10). Against the production FD product (eps 1e-7): 1.0e-6 / 1.6e-6 = the FD error
  (FD vs jvp 3.4e-7 / 3.9e-7). On the developed TGV 16^3 state (t = 1.20): 7.1 % / 7.6 % - the variable-coefficient and
  characteristic-reconstruction part that the frozen-coefficient L_lin does not carry (not a pass criterion; it is what
  the outer GCRO corrects).

- 2026-10-09 first 3D step smoke (code/e29_step.py, code/p3_smoke.py; TGV 16^3 at the t = 0 IC, 1 step): with the t = 0
  IC the chord contraction is poor already at CFL 2-3 for both forms (G/G0 falls by ~2 per pass at CFL 3) because the
  t = 0 temperature field diffuses on the step (heat nonlinearity, not acoustics). Production states are restarts at
  t ~ 1.2, so the small-grid tests use developed states (one change, declared). On the IC at CFL 1: heat-only 4 passes,
  inner 9/10/8/8, 80 f; AC (k = 2) 4 passes, inner 3/3/3/3, 34 f. At CFL 4 heat-only hits the inner cap (100) in pass 1.

- 2026-10-09 P1 addendum DONE (code/p1_onesolve_exh.py -> results/P1/onesolve_1d_exH.json): with the EXACT heat block
  (CG 1e-10, one change) the heated GCRO comparisons give IDENTICAL iteration counts one vs two in every cell run
  (e.g. wave rest heat 30 CFL 4/8: 5/5, 15/15; spot rest CFL 4/8: 11/11, 28/28; wave Mach 0.3 heat 30 CFL 4/8: 51/51,
  59/59), solution differences 5e-6..5e-3 = the inner tolerance level (tau_in 3e-2/3e-3), shifted solves and S matvecs
  exactly halved. The 1-3 iteration differences with the production heat block are the heat block's nonlinearity
  (hypothesis confirmed). VERDICT P1: one complex solve = two-shift partial fractions to round-off; cost of mu^-1
  halved (S matvecs 2x fewer; wall per M^-1 10-45 % lower in 1D where the heat block dominates).
  Default: E29 code uses ONE solve (e29_ops.MuInv mode 'one'). E28's e28_precond.py (owned by the running T1/T2
  streams) keeps 'two' while their sweeps run: switching the default under resumable sweeps would mix cost counters
  within one table. Request posted in E28 LOG; flip when those sweeps end.

- 2026-10-09 developed-state smoke (TGV 16^3 at t = 1.20, h_RK3 6.53e-3, CFL(h_RK3) 0.134, 1 step):
  | CFL | M | form | status | passes | inner per pass | f | wall s |
  |---|---|---|---|---|---|---|---|
  | 1 | 7.5 | heat-only | ok (E1) | 2 | 9, 10 | 44 | 31.9 |
  | 1 | 7.5 | AC k=2 | ok (E1) | 2 | 3, 3 | 18 | 37.5 |
  | 2 | 15.0 | heat-only | ok | 3 | 38, 32, 27 | 202 | 49.2 |
  | 2 | 15.0 | AC k=2 | ok | 3 | 6, 5, 6 | 42 | 33.4 |
  | 4 | 29.9 | heat-only | FAIL floor | 5 | 100 x5 | 1012 | 264.6 |
  | 4 | 29.9 | AC k=2 | ok | 4 | 22, 24, 25, 18 | 188 | 110.3 |
  | 8 | 59.8 | heat-only | FAIL floor | 1 | 100 | 204 | 54.1 |
  | 8 | 59.8 | AC k=2 | FAIL floor | 1 | 100 | 204 | 159.4 |
  So the heat-only ceiling is between CFL 2 and 4 (as predicted, ~2-3); AC k=2 passes CFL 4 but inner counts are not
  flat (3 -> 6 -> 22) and it fails at CFL 8.

- 2026-10-09 coordinator notes received (E28 T7 finished): best 1D arm = F3 with candidate (a) (upwind-5 derivative of
  the operator's own flux + Roe dissipation) in BOTH A_lin and the inner product preconditioner; (a) in A_lin alone is
  worse; with heat all arms fail at CFL 8 on step 1 (outer iteration + production heat CG 1e-3, heat-consistent vs
  adiabatic sound speed in the dissipation, F2 boost velocity defect); F2(a) variable-u elimination not derived ->
  use the spec structure (product at rest inside the f-free inner GMRES on the coupled A_lin); heat CG tolerance inside
  the preconditioner must be a parameter and inner / heat costs logged separately.
  Done: AcPrec(tau_cg=...) builds its own 6c block at that tolerance; counters now report heat CG its, heat exact-L
  uses, A_lin wall, mu^-1 wall separately. Our A_lin already carries (a) (L_conv = upwind-5 + Roe of the full Euler
  Jacobian with Doppler). Added the at-rest candidate-(a) B_P (e29_ops.AcRestA): at rest |Ahat_d| = Ahat_d^2/c_e gives
  |Ahat_d| v = (pi/c_e, c_e m_d e_d, eta pi/c_e), so the shifted solve STILL reduces to one scalar equation in pi, with
  nested directional inverses K_d = a - dt Q_d(c_e .) (well conditioned, |K| >= |a|; FFT-preconditioned Richardson):
    S pi = R pi - dt^2 sum_d [alpha D_d K_d^-1 D_d pi + beta D_d(eta K_d^-1 D_d pi)],
    R pi = a pi - dt sum_d [alpha Q_d(pi/c_e) + beta Q_d(eta pi/c_e)]   (derivation in the AcRestA docstring).
  Unit tests T9 running.

- 2026-10-09 diagnosis at CFL 8 (TGV 16^3 developed, step 1, isolated GCRO(10) on A delta = G0, tau 3e-3, cap 100):
  product (k = 1) / k = 2 / k = 5 all hit the cap with true residual 0.14 / 0.20 / 0.19: more inner iterations on
  A_lin with the at-rest product do NOT help. A vs A_lin (code/p5_alin_vs_A.py): B vs dt(J - L) mismatch 2.6 % (smooth
  v), 5.8 % (white), 4.4 % (G0); A vs A_lin 1.6-2 % on white / G0 but 73 % on a smooth direction (18 % at CFL 2).
  Running: k = 10, 30 and the exact heat block inside the preconditioner (tau_cg 1e-10).

- 2026-10-09 CFL 8 diagnosis, more arms (same right side): product k = 10: cap, true residual 3.8e-2; with the EXACT
  heat block inside the preconditioner (tau_cg 1e-10, one change): heat-only cap 7.0e-2, product k = 1 cap 4.5e-2
  (vs 1.4e-1 with CG 1e-3), k = 2 cap 2.3e-1. Exact heat helps the product but nothing converges at CFL 8.
  (exH k = 5 arm stopped by its PID 33520 to free the CPU; k = 30 still running.)

- 2026-10-09 GAP DECOMPOSITION (coordinator request; code/p6_gap_decomp.py -> results/P6/gap_TGV_16_ks1.json).
  Telescoping chain of EXACT jvps at u_n on the developed TGV 16^3 state, one change per link, |J_k v - J_{k+1} v| /
  |J0 v| for a smooth / white direction:
  | link | smooth | white |
  |---|---|---|
  | real C minus heat -> real convective (A) + viscous jvp (additivity) | 2.8e-16 | 4.2e-16 |
  | positivity limiters on -> off | 4.4e-16 | 3.0e-16 |
  | real -> own replica (primitive linear upwind-5 + HLLC/Einfeldt; primal 3.5e-14) | 8.1e-16 | 5.4e-16 |
  | (i) HLLC -> Roe flux | 5.4e-4 | 8.1e-4 |
  | (ii) Roe -> Roe with |A| frozen at the base face Roe averages | 2.9e-3 | 1.7e-3 |
  | (iii) primitive -> conserved-variable reconstruction | 1.1e-2 | 7.0e-2 |
  | (iii') face-based frozen form -> cell-centred L_conv (|A|, A at cells, inside D6 / delta6) | 7.1e-2 | 8.5e-2 |
  | total real -> L_lin | 7.1e-2 | 7.6e-2 |
  Reading: (i) HLLC vs Roe is NOT the cause (5e-4..8e-4); viscous and heat parts are exact (jvp); the limiters are
  inactive. The 7 % is the frozen-coefficient PLACEMENT: products A(u_n)v formed at cell centres and differentiated by
  D6/delta6, against the scheme's face states (primitive reconstruction, flux at the reconstructed face state).
  One-change fix (arm llin=face): L_conv = exact jvp of the replica with frozen face Roe |A| (link J5); measured gap
  1.9e-3 (white) vs 7.5e-2 cell-centred; wall 18.2 ms vs 13.0 ms (f 25.5 ms, viscous jvp 15.3 ms, heat jvp 9.9 ms, full
  J jvp 81.8 ms at 16^3, 2 threads).

- 2026-10-09 STANDING RULE implemented (coordinator, after E28 T1's false convergences): true residual at every
  convergence claim. Outer: e29_step.GCROTrue (production GCRO + after each 'ok' claim |b - A delta| by one chord
  product (2 f, counted); > 1.5 x max(claimed, tol|b|) -> continue from the true residual with the remaining budget,
  logged; assert in Step29.run that every 'ok' pass carries a check). Inner GMRES on A_lin: early-exit (breakdown)
  claims checked by one A_lin product. COCG shifted solves: one explicit S matvec per claim, > 1.5x -> GMRES restart
  from the true residual. Counters in e29_ops.TRUE_RES and in every step record ('true_res'). ON by default.
  Re-check of CFL 4 / CFL 8 with it on: running (code/p5_inner_diag.py, tags diag2_*), arms one change each from
  AC k = 2: llin=face; bp=a (E28 T7 candidate (a) B_P at rest); then both (declared bundle, after the singles).

- 2026-10-09 21:52 EDT CFL 8 arms (diag2, true-residual rule ON; isolated GCRO(10) on step-1 A delta = G0, cap 100;
  counts are the primary cost, wall seconds marked LOADED: laptop at ~93 % CPU, re-time in a quiet window):
  | arm (one change from AC k=2) | its | true residual | f | L | S matvecs | L_lin |
  |---|---|---|---|---|---|---|
  | AC k=2 (cell L_conv, central-6 B_P) | 100 cap | 2.0e-1 | 202 | 3307 | 801 | 400 |
  | llin=face | 100 cap | 5.3e-2 | 202 | 3307 | 800 | 400 |
  | bp=a (candidate (a) B_P at rest) | 100 cap | 9.7e-2 | 202 | 3307 | 800 | 400 |
  Earlier (no true-residual rule, cell L_conv): k = 30 CONVERGES in 22 outer its (true 2.9e-3, 46 f, L 8741,
  S 1982, L_lin 1320) - A_lin^-1 is good enough; the inner product preconditioner is the weak link. w = s/(1+s) = 0.97
  on this state (sound is nearly isothermal at the acoustic scale), Mach 0.35: the at-rest product ignores Doppler
  (E28 T0: F1 at Mach 0.3 with heat is near-singular at CFL 8). Running: face+bp=a with exact heat CG / k = 5 / k = 10
  with frozen-kappa x in A_lin (cost lever: L_k is a scalar stencil) / k = 10.
  Process budget: <= 4 E29 processes (coordinator); currently 3 (two diagnosis queues, one heater-state build).

- 2026-10-09 22:11 EDT more CFL 8 arms (TGV 16^3 step 1, true-residual rule on; counts primary, wall LOADED):
  | arm | its | true residual | f | L | S | L_lin |
  |---|---|---|---|---|---|---|
  | k=2, face, bp=a (bundle of the two singles) | 100 cap | 8.3e-2 | 202 | 3307 | 801 | 400 |
  | k=2, face, bp=a, heat CG 1e-10 in P | 100 cap | 3.7e-2 | 202 | 3307 | 801 | 400 |
  | k=5, face, bp=a | 100 cap | 3.9e-2 | 202 | 7207 | 2003 | 1000 |
  | k=10, face, bp=a, frozen-kappa x in A_lin | 100 cap | 5.1e-2 | 202 | 707 (+ L_k) | 4002 | 2000 |
  | k=1, face, bp=f2k (Doppler-boosted heat-consistent product, 3D, Krylov shifted solve) | 100 cap | 3.9e-1 | 202 | 707 | 2976 | 0 |
  The Doppler-boosted product is WORSE than the at-rest one (3.9e-1 vs 1.4e-1): consistent with E28 T7's F2 boost
  defect under sign-changing velocity with stiff heat (w = 0.97 here). k = 2 arm of it stopped by its PIDs.
  New 3D operator AcF2A (boost T(u)^-1 (Ahat0_d + u_d) T(u) with candidate-(a) |.|) unit-tested before use: = rest (a) at
  u = 0 to 1.4e-16, = exact Euler L_conv at w = 0 to 2.3e-16, mu^-1 via one Krylov shifted solve backward error 1.5e-12.
  (A first version applied D6 along the wrong array axis; caught by these tests before any run.)
  CFL 4 recheck WITH the true-residual rule: heat-only cap (true 8.0e-2, 202 f); AC k=2 22 its ok (true 2.3e-3, 48 f,
  L 740, S 176, L_lin 88); AC k=2 face 21 its ok (2.6e-3, 46 f). No false-convergence event in these solves: the
  earlier 18-25 inner counts at CFL 4 stand.
  Heater states: first build failed (heater numerics need active custom forcing, as in the P2 setup); fixed in
  e29_jxf.LapState and relaunched. Running: k = 30 with face L_conv (exact / frozen x) at CFL 8; first ladder
  (TGV 16^3, CFL 1-8, heat-only vs AC k=2 face vs AC k=2 cell, 5 steps, error vs RK3 h/4).

- 2026-10-09 23:36 EDT CFL 8 understanding (TGV 16^3 step 1; counts primary, wall LOADED):
  inner GMRES residual on A_lin (new instrumentation, |b - A_lin x|/|b| after k iterations): k = 10 face: median 0.67
  (max 0.99), outer converges in 72 its (148 f); same with the exact heat block inside P (0.69, 72 its): the heat CG
  tolerance is NOT the limiter. k = 30 face + bp=a: median 0.69, 95 outer its. k = 30 face with frozen-kappa x in
  A_lin: cap (2.9e-2) -> frozen x dropped (exact L needed in A_lin).
  Ritz values (40-step Arnoldi from G0, LINEAR preconditioners: heat CG 1e-10, COCG 1e-10; code/p7_ritz.py):
  | operator | min Re | max abs | min abs | negative |
  |---|---|---|---|---|
  | A_lin M_heat^-1 (heat only) | -25.3 | 38.3 | 4.0 | 27 of 40 |
  | A_lin P^-1, product central-6 (face L_lin) | 0.21 | 38.4 | 0.49 | 0 |
  | A_lin P^-1, product candidate (a) | -0.12 | 13.5 | 1.13 | 2 |
  | A_lin P^-1, Doppler-boosted F2(a) product | -1.46 | 13.3 | 0.49 | 9 |
  | A P^-1 (outer, product central-6) | 0.23 | 38.4 | 0.54 | 0 |
  | A M_heat^-1 (outer, heat only) | -25.4 | 38.4 | 3.1 | 27 |
  Reading: the acoustic factor removes the indefiniteness of the heat-only operator (27 negative Ritz values -> 0),
  but leaves a wide spread (|lambda| 0.5..38); candidate (a) cuts the top from 38 to 13.5 (the grid-scale dissipation
  mismatch, as T7 found in 1D) at the price of two slightly negative values; the boost makes it worse. One change
  queued: arm (a') = candidate (a) with its |Ahat| rescaled by c/c_e so the grid-scale dissipation speed equals the
  adiabatic c of A_lin (eigenvectors kept; elimination unchanged with g1 = s/c_e, g2 = s c_e; tests T9 'hc-c').
  Memory note: laptop free RAM ~0.4 GB at 23:20 EDT; E29 kept to <= 3 processes.

- 2026-10-09 23:36 EDT LADDER 1 (TGV 16^3 developed, t0 = 1.20, h_RK3 = 6.526e-3, acoustic CFL of h_RK3 = 0.134;
  1 RK3 start + 5 steps; error vs RK3 at h_RK3/4 at the end time, production norm). Medians per step; counts
  measured, wall LOADED:
  | CFL | M | form | steps | passes | inner/step | f/step | error |
  |---|---|---|---|---|---|---|---|
  | 1 | 7.5 | heat-only | 5/5 | 2 | 20 | 50 | 2.02e-5 |
  | 1 | 7.5 | AC k=2 face | 5/5 | 2 | 6 | 22 | 2.01e-5 |
  | 1 | 7.5 | AC k=2 cell | 5/5 | 2 | 6 | 22 | 2.01e-5 |
  | 2 | 14.9 | heat-only | 5/5 | 3 | 105 | 224 | 4.39e-4 |
  | 2 | 14.9 | AC k=2 face | 5/5 | 3 | 18 | 50 | 4.39e-4 |
  | 2 | 14.9 | AC k=2 cell | 5/5 | 3 | 18 | 50 | 4.39e-4 |
  | 3 | 22.4 | heat-only | 5/5 | 3-4 (every pass at the inner cap) | 400 | 810 | 2.16e-3 |
  | 3 | 22.4 | AC k=2 face | 5/5 | 3-4 | 33 | 80 | 2.16e-3 |
  | 3 | 22.4 | AC k=2 cell | 5/5 | 3-4 | 34 | 82 | 2.16e-3 |
  | 4 | 29.9 | heat-only | FAILED step 1 (floor > 1e-3) | 5 | 500 | 1012 | - |
  | 4 | 29.9 | AC k=2 face | 5/5 | 4 | 77 | 172 | 5.68e-3 |
  | 4 | 29.9 | AC k=2 cell | 5/5 | 4 | 79 | 176 | 5.68e-3 |
  Consistency: errors identical across arms at each CFL (same converged step). [INVALID - see the 2026-10-10 00:00
  entry: the orders 4.4 / 3.9 / 3.4 first written here were computed from errors at DIFFERENT end times (fixed 5 steps
  per cell); the error column of this table is not an accuracy measure. Stability and cost columns stand.]
  CFL 6 and 8 running.

- 2026-10-10 00:03 EDT LADDER 1 continued: CFL 6 (M 44.8): heat-only FAILED step 1; AC k=2 face STABLE (5/5 steps),
  passes 4-5, inner 185-279 per step, 388-580 f per step (median 488), L 7827, L_lin 940, S 1880 per step.
  INCIDENT (coordinator STOP, reconciled): the order numbers derived from ladder 1 are INVALID. Each cell ran a fixed
  1 start + 5 steps, so the end times differ between CFLs (T = 6 dt) and the errors were compared at different times;
  with N fixed the error scales like N dt^(p+1) and its time dependence contaminates the ratio (the flat 5.68e-3 ->
  5.91e-3 from CFL 4 to 6 was the symptom). No accuracy verdict at any CFL from ladder 1; CFL 6 = 'stable (5/5 steps)'.
  Action: p4_ladder.py fixed-window mode "W<n>@<cflref>": common window T = n dt(cflref) for every cell (asserted
  integer step counts and equal end times), 1 RK3 start + (N - 1) steps, one RK3 h_RK3/4 reference at the common T.
  Running: TGV 16^3, T = 36 dt(CFL 1) = 6 steps at CFL 6 (N = 36 / 18 / 12 / 9 / 6 at CFL 1 / 2 / 3 / 4 / 6), AC k=2
  face and heat-only; then the tight-solve arm (tau_in 1e-6) at CFL 3 and 6 on the same window. The queued fixed-step
  tight run was cancelled by its PID (27776) before it started. Incident logged in docs/INCIDENT_LOG.md.

- 2026-10-10 00:31 EDT CFL 8 arms continued (TGV 16^3 step 1, isolated GCRO(10), cap 100; E28 T1 lessons 2 and 3):
  | arm (one change from AC k=2 face, heat CG 1e-3) | its | true residual | inner residual after k=2 (median) |
  |---|---|---|---|
  | baseline (heat CG 1e-3) | 100 cap | 5.3e-2 | - |
  | heat CG 1e-5 inside P | 100 cap | 6.9e-2 | 0.88 |
  | heat CG 1e-7 inside P | 100 cap | 4.3e-2 | 0.89 |
  | adiabatic B_P (w = 0) | 100 cap | 3.3e-1 | 0.71 |
  | B_P (a') speed-matched dissipation, k=2 | 100 cap | 1.5e-1 | 0.66 |
  | B_P (a'), k=10 | 100 cap | 7.5e-2 | 0.71 |
  | (ref) central-6 B_P, k=10 | 72 ok | 2.9e-3 | 0.67 |
  On this 3D state the heat CG tolerance does not bind at CFL 8 (1e-3 / 1e-5 / 1e-7 / 1e-10 all cap or give the same
  72 its); the adiabatic base is worse (as T1 found at rest with heat it is the heat-consistent base that hurts; here,
  in moving heated gas, w = 0 is worse). (a') has no negative Ritz value (min Re 0.06, max |lambda| 13.3) but performs
  worse than central-6 in GCRO. Best CFL 8 arm so far: central-6 product, face L_lin, k = 10 (72 its, 148 f).
  Next diagnostic queued: plain GMRES residual history on A_lin P^-1 (40 its, G0 and white right sides).
  Fixed-window ladder (T = 36 dt(CFL 1)): CFL 1 done - AC k=2 face 35/35 steps, 22 f/step, error 3.04e-5; heat-only
  35/35, 50 f/step, error 3.04e-5 (equal: same converged steps). Wall per step on the loaded laptop: heat-only 7-13 s,
  AC 22-47 s (the A_lin products, 13 L + 2 L_lin each, dominate on CPU) - flagged: raw f favours AC 2.3x at CFL 1,
  laptop wall favours heat-only ~3x; the GPU unit costs of L / L_lin decide (cluster).

- 2026-10-10 00:36 EDT COST CHANGE (one change, identical algebra): ALin now evaluates
  E(x)v - EW_{n+1}(x)Bv - EW_d(x)B(xv + Bv) in ONE Horner pass over the combined coefficient vectors (as production
  A8): 6 x-applications per A_lin product instead of 13 (option B). Check vs the dense polynomial assembly 3.7e-16.
  Runs started before 00:36 (ladder 1, the fixed-window ladder win36 and win36_tight, diag9) used the
  13-L form: their L counts are 13 per A_lin product; later runs 6 per product.

- 2026-10-10 00:59 EDT FINDING (heat block inside P): GMRES on A_lin P^-1 makes NO progress on a white-noise right
  side (relative residual 1.00 after 40 iterations, CFL 8; 0.27 on G0) - code/p8_inner_hist.py, code/p8b_white.py.
  Cause, isolated by field: the production 6c heat block H is an accurate inverse of E(x) only on the energy row.
  |E(x) H v - v| / |v| at CFL 8 (exact heat CG 1e-10): E-noise 5.1e-3, rho-noise 5.1e+2, m-noise 1.3e+1.
  E(x) is block-triangular (x = dt L has only an energy row, and L acts on T(rho, m, E)), so the exact inverse must
  slave dE to the temperature: dE = M_EE^-1(r_E - e_T) + e_T, e_T = u.dm - |u|^2/2 drho + c_v T drho (energy change at
  fixed T). The production 6c only reaches the rho/m -> E coupling through one Richardson correction per factor, whose
  frozen-vs-exact error is amplified by |E(x)| ~ 1e5 at CFL 8. Temperature-form block (AcPrec heat='T', same CG,
  same factors, inside P only): rho-noise 4.6e-3, m-noise 1.6e-4, all fields 2.6e-3. Check: E-noise identical
  (5.1e-3) to production, as it must be.
  First CFL 8 arm with it (k = 2, face): still capped (true residual 4.3e-2; inner residual median 0.89), so it is not
  the only limiter at CFL 8; it will be carried as a one-change arm in the ladders. Note for the base (not edited by
  E29): the production heat-only preconditioner has the same block-triangular defect on rho/m components.
  Memory rule (coordinator): <= 3 E29 processes, start a cell only with >= 1.5 GB free RAM (p4_ladder.wait_ram, also
  in p5_inner_diag); side diagnostic diag10 stopped by its own PIDs (25788, 3388, 18400) after its first arm, to give
  the fixed-window ladder priority.

- 2026-10-10 01:49 EDT FIXED-WINDOW ladder (TGV 16^3, T = 36 dt(CFL 1) = t0 + 1.756, all cells end at t = 2.9562; option-B
  weights; error vs RK3 h_RK3/4 at T):
  | CFL | M | N | AC k=2 face: steps / error | heat-only: steps / error | order from the previous CFL |
  |---|---|---|---|---|---|
  | 1 | 7.5 | 36 | 35/35, 3.043e-5 | 35/35, 3.043e-5 | - |
  | 2 | 14.9 | 18 | 17/17, 4.683e-4 | 17/17, 4.683e-4 | 3.94 |
  | 3 | 22.4 | 12 | 11/11, 2.157e-3 | 11/11, 2.157e-3 | 3.77 |
  | 4 | 29.9 | 9 | 8/8, 5.083e-3 | FAILED step 1 | 2.98 |
  | 6 | 44.8 | 6 | (window cell running; ladder 1's CFL-6 cell is the same cell: 1 start + 5 steps ends at the same T, error 5.908e-3) | FAILED | 0.37 (4 -> 6) |
  Reading: order ~4 through CFL 3 on equal end times; beyond acoustic CFL ~3 the error saturates near 5-6e-3. Two
  candidate causes, to be separated: (i) the solve tolerance (tight arm tau_in 1e-6 on the same window, queued); (ii)
  the acoustic part of the flow is no longer time-resolved at acoustic CFL > ~3 (the error then approaches the size of
  the acoustic content and stops scaling with dt; per-field errors are now saved to test this). Option-B weights; the
  same ladder with O1's candidate set pe_run (results/O1/sets/pe_run.json via E28_WEIGHTS; mu unchanged) is queued.
  Ladder 1 CFL 8 (stability): heat-only and both AC k=2 arms FAILED step 1 (first pass at the inner cap, then floor).

- 2026-10-10 02:01 EDT Fixed window CFL 6: AC k=2 face 5/5, error 5.908e-3, counts identical to ladder 1's CFL-6 cell (same
  cell: deterministic CPU reproduction, a consistency check). Heat-only FAILED step 1.
  COORDINATOR (heat block confirmed on the production GPU code: TGV 128^3 at 135x rho-noise error 3.4e4 production vs
  2.7e-2 temperature form; temperature form alone restores the 150x ceiling with pe_run; provisional gate base pending
  Sanaa): temperature-form 6c is now the DEFAULT M_heat inside P^-1 in all E29 runs (AcPrec heat='T'); production 6c
  only as the labelled control arm (heat=prod). New heat-only base arm 'HT' = the temperature-form block alone; 'H' =
  production heat-only (control). Every step now records the heat |x|max (stencil estimate dt (56/27) max|diag L_EE|
  and a 20-iteration power estimate of the exact L energy block; diagnostic, not counted).
  Queue restructured (my PIDs 31792, 6632, 14536, 28348 stopped at a cell boundary; the tight arm had just started and
  would have mixed the new default into the option-B comparison):
    1. win36_peT: pe_run weights (E28_WEIGHTS), T = 36 dt(CFL 1), CFL 1/2/3/4/6, arms AC k=2 face (T-form heat),
       HT (T-form heat-only base), H (production control).
    2. win36_tight_prod: option-B weights, AC k=2 face with heat=prod (= win36's config), tau_in 1e-6, CFL 3 / 6:
       one change (solve tolerance) against win36.
  cfl8_probe (one step at CFL 8: k=2 / k=5 with heat=T, k=5 production heat) waiting for RAM.
- 2026-10-10 02:34 EDT RAM rule revised (coordinator): a cell starts with >= 0.8 GB free (1 E29 process; a 2nd process only with >= 1.5 GB); p4_ladder.wait_ram default 0.8 (env E29_RAM_MIN). win36_peT chain relaunched (the waiting process had not started a cell; stopped by its PIDs).
- 2026-10-10 02:53 EDT E28 T4 note (coordinator): the 3D shifted solve ALREADY uses COCG conditioned by the FFT inverse at the mean coefficients (e29_ops.make_shift_solver cond='fft', default since the first build; GMRES fallback on breakdown); one-change arm queued after the priority ladder: tau_ac 1e-1 and 1e-3 vs 1e-6 (isolated CFL 4 solve, T-form heat), pick the cheaper at equal outer counts. Heater fallback (strong contrast): exact/GMRES path kept.

- 2026-10-10 03:27 EDT INCIDENT (self-inflicted, reconciled with the coordinator): I reported one E29 process waiting at its
  RAM gate; there were two. The tau_ac arm (diag11) had been queued behind a shell loop meant to wait for the ladder,
  but the loop's PowerShell process query failed on quoting (CimException 0x80041017 in logs/p5_diag11.log), so the
  loop ended at once and diag11 started (419 MB, the memory the ladder was waiting for). Action: diag11 stopped by its
  PIDs after its current cell (watcher logs/kill_diag11.log), to be requeued after the ladder; 9 stale background wait
  loops and 5 stale tail processes of mine stopped. Rule: queue-after-X waits test a FILE written by X (or the PID
  recorded at launch), never a process-name query; check the waiter's log once right after launching it.
- 2026-10-10 03:50 EDT diag11 had itself been waiting at its own RAM gate (46 s CPU in ~1 h; no cell started), i.e. both E29 processes were blocked on each other's memory; stopped by PID 21944 at that boundary (watcher 21688 stopped too). Free RAM afterwards 0.96 GB: the ladder resumed.

- 2026-10-10 13:22 EDT CLUSTER (coordinator: gate FAIL-BEST, E29 proceeds on the best base; ORCD back):
  base = gate set pe_pfloor (results/O1/sets/pe_pfloor.json, sha 79139cbf..., asserted in code) + temperature-form 6c
  (o1_gate.install_heat_wrapper(tform=True)) + E25 guard with band + deterministic flag, E26/E15/E10 production step
  code; E29 adds the acoustic factor as the OUTERMOST MHeat wrapper (code/e29_gpu.py; AcPrec k = 2, tau_ac 1e-6, face
  L_lin, heat='prod' inside AcPrec because the installed block is already T-form; viscous L_lin part off: production Ops
  has no viscous-only residual, mu = 1e-6, viscous share 1e-5 measured). Entries: PREP (acoustic CFL of h_RK3 at the
  128^3 state), COST (GPU wall of f, L, L_lin, A_lin, one-solve mu^-1, T-form heat block, full M^-1, against f),
  REF (RK3 h/4 to the window end), RK3 (RK3 at h_RK3 on the same window), then E29 cells at 10/20/40/80/120/200 h_RK3,
  heat-only base vs acoustic factor, FIXED window K = 1200 h_RK3 (N = 120/60/30/15/10/6).
  Deployed by sha-checked transfer (code/deploy_e29.sh: 6 E29 files + E28 e28_weights.py; ORCD results/ = symlink to
  /orcd/pool/005/sanaamz/E29/results). Chain e29_job.slurm: 1 L40S, nice 100, one python per entry, successor afterany,
  stops on a recorded code error. Submitted job 25507943 (pending, priority). All ORCD calls via O1's orcd_call.sh.
  Laptop: after the 04:03-13:04 sleep the ladder process (PID 30888) is alive and continuing; wall seconds of cells that
  span the sleep are VOID (the HT CFL-2 cell; re-time later). Note on the earlier order question: the fixed-window
  orders (3.94 CFL 1->2, 3.77 2->3) are on the COMMON end time t = 2.9562 (N = 36 / 18 / 12 steps incl. the RK3 start
  interval), so they stand.
- 2026-10-10 13:35 EDT ORCD: COST entry recorded a code error (AcPrec read ops._jV unconditionally; production Ops has none) -> fixed (getattr + assert visc='off'), error record moved to results/GPU/superseded_code_error/ (not deleted); job 25508416 landed on node3006 whose GPU failed cuInit (CUDA_ERROR_UNKNOWN), the GPU guard refused to run; resubmitted at nice 0 (PHASE 2: A1 = GPU priority 1) excluding node3006. PREP (TGV 128^3 state): vmax 1.3636, acoustic CFL of h_RK3 = 0.01780 -> 10/20/40/80/120/200 h_RK3 = CFL 0.18/0.36/0.71/1.42/2.14/3.56.

- 2026-10-10 13:46 EDT GPU COST (job 25508509, L40S node3511, mit_normal_gpu, deterministic flag on; TGV 128^3 stored state,
  dt = 40 h_RK3; median walls): f 61.1 ms. Per one f: exact heat JVP L 0.038; L_lin (face-based frozen L_conv, viscous
  off) 0.236; A_lin product (6 L + 2 L_lin, single Horner) 0.897; mu^-1 by ONE COCG/FFT shifted solve to 1e-6 (3 COCG
  its) 0.214; temperature-form 6c heat block (CG 1e-3, 5-9 its per factor) 0.645; full acoustic-factor M^-1 with k = 2
  = 3.50 f.
  Consequence (consistency with the counts): one outer inner iteration costs 2 f (chord FD products) + M^-1:
  heat-only 2.65 f, acoustic factor k = 2 5.50 f, product only (k = 1: heat + mu^-1) 2.86 f. So k = 2 pays only if it
  cuts the outer inner iterations by > 2.1x, the product (k = 1) by > 1.08x. The k = 1 arm 'ack1' is added to every
  ladder cell (one change against 'ac'). Every entry now records partition and node.
- 2026-10-10 13:47 EDT driver: + long-window ladder E29_TGV128L (K = 2400 h_RK3; 200/300/400/600 x = acoustic CFL 3.6/5.3/7.1/10.7; N = 12/8/6/4; own RK3 h/4 reference + RK3 at h) and the corrected split (E26 run_split) at 10/20/40 x on the K = 1200 window; arms base / ac (k=2) / ack1 (k=1) everywhere.
- 2026-10-10 13:49 EDT chains split by case (no overlap): e29_A1 (mit_normal_gpu, job 25508509 + successor) = E29_TGV128 only (DEFAULT_CASES); e29_A1L (mit_preemptable, restartable: entries atomic, REF checkpointed) = E29_TGV128L, job 25510245; successors keep their partition.

- 2026-10-10 14:33 EDT INCIDENT (cluster, caught by the first ladder numbers): the ac / ack1 cells at 10x were IDENTICAL to the
  base (same f 2857, same 953 inner its) and recorded 0 acoustic-factor instances. Cause: install_ac set F.R.MHeat once;
  the march re-installs the heat class at every cell (X.make_step_classes -> e10_prec.install("l6c")), overwriting it
  (O1's T-form wrapper survives because it wraps e10_prec.install itself). Action: install_ac now wraps
  e10_prec.install the same way (outermost, idempotent flag) and applies once immediately (COST entry was valid: it
  instantiated the wrapper directly, 3 COCG its etc.); machine check: an acoustic arm with 0 instances records
  status error:acoustic_factor_not_applied (stops the chain). The invalid ac/ack1 entries (10x ac, 10x ack1, 20x ac)
  were moved to results/GPU/superseded_ac_not_applied/ (not deleted) and rerun; any further old-code ack1 entry gets
  the same treatment. Base cells so far: 10x err 1.08e-9, 2857 f (33 start + 2824 steps), 338 s (2 + 336);
  20x err 1.13e-9, 1945 f (63 + 1882), 252 s. RK3 at h_RK3 on the same window: 3.34e-12, 3600 f, 191 s.

- 2026-10-10 14:54 EDT CLUSTER WALL FIX (one change, no algebra change): with the wiring fixed, the 10x ac cell ran at 32 s per
  step against 2.8 s for the base, far above the measured unit costs (8 inner its x 3.5 f x 61 ms ~ 1.7 s): every step
  built new per-instance jax.jit closures (shifted-solve S / rhs / back / FFT conditioner, face L_conv jvp), i.e. ~25-30 s
  of XLA compile per step. Now jit-once module-level kernels with the coefficients as arguments (e29_ops _c6_S /
  _c6_rhs / _c6_back / _fft_apply, ConvFace cache keyed by gas and dx). Laptop check: S / rhs / back identical
  (0 / 2.2e-16 / 0), mu^-1 backward error 2.8e-12, face L_conv identical (3.8e-16), a second instance's first call
  1 ms (no recompile). Deployed; the 10x ac cell was cancelled with its job (25508509, scancel own job) and the
  acoustic arms now start at acoustic CFL >= 0.7 (80/120/200 x on the K = 1200 window; 10/20/40 x base only):
  at CFL 0.18 the heat-only solve already converges in 2.9 passes / 8 inner its per step.

- 2026-10-10 15:15 EDT LAPTOP fixed-window ladder on the provisional base (pe_run weights, T-form heat block; TGV 16^3 developed,
  T = t0 + 36 dt(CFL 1), common end t = 2.9562; 1 RK3 start + N-1 steps; medians per step; counts primary):
  | CFL | M | heat x_max (power) | AC k=2 face: steps, error, f/step, inner/step | HT (T-form heat-only base): steps, error, f/step, inner/step | H (production control) |
  |---|---|---|---|---|---|
  | 1 | 7.5 | 8.3 | 35/35, 3.129e-5, 22, 6 | 35/35, 3.128e-5, 50, 20 | 35/35, 3.128e-5, 50, 20 |
  | 2 | 14.9 | 16.5 | 17/17, 4.781e-4, 50, 18 | 17/17, 4.779e-4, 216, 101 | 17/17, 4.779e-4, 220, 103 |
  | 3 | 22.4 | 24.8 | 11/11, 2.170e-3, 78, 32 | 11/11, 2.169e-3, 608, 300 | 11/11, 2.170e-3, 608, 300 |
  | 4 | 29.9 | 33.1 | 8/8, 5.011e-3, 169, 76 | FAILED at step 2 | FAILED step 1 |
  | 6 | 44.8 | 49.6 | 5/5, 5.695e-3, 466, 224 | FAILED step 1 | FAILED step 1 |
  Orders on the common end time (AC): 3.93 (1->2), 3.78 (2->3), 2.96 (3->4), 0.31 (4->6).
  TIGHT-SOLVE control (option B, production heat, tau_in 1e-6 instead of 3e-3, one change vs win36): CFL 3 error
  2.156572e-3 vs 2.156534e-3, CFL 6 5.907837e-3 vs 5.907713e-3 - identical to 4-5 digits: the saturation is NOT solve
  error. Error anatomy (saved end states, AC arm): the velocity error is 96-100 % DILATATIONAL at every CFL; relative
  velocity error 8.2e-5 / 1.3e-3 / 5.9e-3 / 1.39e-2 / 1.38e-2 at CFL 1 / 2 / 3 / 4 / 6 - it saturates at ~1.4 % = the
  size of the acoustic content once acoustic CFL > ~3-4 (the acoustic waves are no longer time-resolved; their error is
  their amplitude). The vortical part is not where the error is. Reading for the verdict: past acoustic CFL ~3 the
  acoustic factor buys stability and cost, and the accuracy price is the (small) acoustic content of the flow; error
  vs RK3 in the scheme norm then stops scaling with dt, for any implicit scheme.

- 2026-10-10 15:29 EDT tau_ac arm (laptop, TGV 16^3 developed, CFL 4, isolated GCRO(10) on step 1, T-form heat, k = 2 face):
  tau_ac 1e-6: 22 its, 48 f, 176 S matvecs; 1e-3: 21 its, 46 f, 126 S; 1e-1: 21 its, 46 f, 84 S -> equal outer counts
  at half the shifted-solve work (agrees with E28 T4). k = 1 (product only, tau 1e-6): 36 its, 76 f, 144 S, no A_lin.
  GPU-cost reading (per inner it: k=2 5.5 f, k=1 2.86 f): k=2 22 x 5.5 = 121 f-eq vs k=1 36 x 2.86 = 103 f-eq at CFL 4.
  HEATER (laptop Q1 16^3 developed, t = 0.60; h_RK3 1.758e-3, acoustic CFL of h_RK3 0.0184, T from 1.0e-3 to 0.38,
  heat x_max ~62 at CFL 1): the face-based L_conv returned NaN - the frozen face Roe average takes sqrt of a negative
  pressure where the linear upwind-5 reconstruction of the cold/hot contact overshoots (the real f's interpolation
  limiter acts there). Fix (one change, Replica 'roe_frozen'): positivity fallback to the Roe average of the two
  adjacent CELL states where a base face state has rho <= 0 or p <= 0; Taylor-Green unchanged (gap 1.863e-3 before and
  after); heater finite, gap vs J 8.2 % (the limiter's nonlinear part). Also: inner GMRES now keeps the iterations
  before a non-finite column (counted) and falls back to P^-1 instead of raising. Both deployed (no effect on the
  running Taylor-Green cells). Heater window ladder relaunched (T = 24 dt(CFL 1); AC k=2, HT, AC k=1).

- 2026-10-10 15:40 EDT GPU LADDER (TGV 128^3, pe_pfloor + T-form, K = 1200 h_RK3, error at t0 + 0.1224; f = raw, wall = s,
  start / steps / total; L40S mit_normal_gpu; deterministic flag):
  | M | CFL | arm | steps | error | f | wall | passes | inner |
  |---|---|---|---|---|---|---|---|---|
  | 10 | 0.18 | base | 119/119 | 1.08e-9 | 33 / 2824 / 2857 | 2 / 336 / 338 | 340 | 953 |
  | 20 | 0.36 | base | 59/59 | 1.13e-9 | 63 / 1882 / 1945 | 3 / 248 / 252 | 177 | 705 |
  | 40 | 0.71 | base | 29/29 | 2.70e-8 | 123 / 1582 / 1705 | 7 / 241 / 247 | 110 | 652 |
  | 80 | 1.42 | base | 14/14 | 2.02e-7 | 243 / 1400 / 1643 | 13 / 264 / 277 | 35 | 651 |
  | 80 | 1.42 | ac k=2 | 14/14 | 2.04e-7 | 243 / 1060 / 1303 | 13 / 354 / 367 | 28 | 488 |
  | 80 | 1.42 | ack1 (k=1) | 14/14 | 2.04e-7 | 243 / 1812 / 2055 | 13 / 359 / 372 | 28 | 864 |
  RK3 at h_RK3 on the same window: 3.34e-12, 3600 f, 191 s. At 80x (CFL 1.4) the heat-only solve is NOT acoustic-limited
  (2-3 passes, ~39 inner per step): k=2 saves 21 % raw f but costs +32 % wall. In-situ profile (step 3, from the cell's
  own counters): the heat block costs 0.157 s per apply (~2.6 f; 74 CG its per apply, against 5-9 per factor in the
  random-vector COST probe) and k=2 applies it twice per M^-1: heat 11.6 s / mu^-1 1.4 s / A_lin 4.9 s of 18.3 s M^-1
  wall. Base: 0.17 s per heat-block M^-1, 0.15 s per chord product. One-change lever arms queued at 120x and 200x
  (where the heat-only solve stalls): heat CG 1e-1 inside P (ac_tcg1), tau_ac 1e-1 (ac_tau1), k = 3 (ac_k3).
  True-residual rule now MONITOR-ONLY (coordinator: never helped in 3D, its restart diverged in 1D): logged, no restart.

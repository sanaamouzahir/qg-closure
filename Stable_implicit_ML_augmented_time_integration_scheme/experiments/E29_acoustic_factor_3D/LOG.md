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

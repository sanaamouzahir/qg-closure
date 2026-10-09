# Brief: stream T4 (cost model). Read COMMON_RULES.md first.

## Read first
- experiments/E18_candidate_A_acoustic_factor/code/mu_shift1d.py and results/mu_shift/mu_shift1d.md (two-shift momentum
  elimination S m = rhs, S = I - g^2 D(alpha D + beta D eta), g = dt/r; COCG / GMRES+Jacobi counts).
- experiments/E13_sound_in_L_team/code/base3d (numpy 16^3 toys: e9_toy.py, e9_toy_g.py, e9_h.py) and
  report/parts/PART_D*.md (JAX-Fluids on Windows may be blocked: if real JAX-Fluids 16^3 is needed and blocked, use the
  numpy 16^3 toy f, or WSL, and DECLARE which).
- experiments/E28_acoustic_factor_F123/code/e28_weights.py; the T6 module code/t6_f2_elim.py when it appears (LOG line
  "T6 F2 ELIM READY") for the Doppler-aware operator; the T1 library code/e28_precond.py when "T1 LIB READY" appears.

## T4 tasks
1. w_S: measured wall of ONE scalar-operator product (the S matvec of a shifted solve, complex) divided by the wall of
   ONE f, in 1D (N = 128, 256) and 16^3 (numpy; write a 3D S operator on the 16^3 toy grid, and a 3D f of the toy).
   Median of many repeats, state hardware and threads. This w_S is the counted-cost weight; report separately from raw
   counts.
2. Iterations per shift vs CFL (0.5..16) and blend weight w (0, 0.25, 0.5, 0.75, 0.97-1, and the hc cellwise blend) on
   real 1D states (uniform, heater contrast, spot, flowing wave), both shifts, F1 and F2 operators.
3. Conditioners for the shifted scalar solve: none, Jacobi, FFT (constant-coefficient periodic inverse at mean
   coefficients, as a preconditioner), real-shifted CG (solve with the real part of the shift / a real positive
   definite surrogate as preconditioner). Inner method COCG (complex symmetric) or GMRES, stated per row. Report
   iterations, matvecs, wall per mu^-1 application, and breakdowns.
4. tau_ac ladder: inner tolerance of the shifted solves in {1e-1, 3e-2, 1e-2, 1e-3, 1e-6, exact}: for each, the OUTER
   GCRO iteration counts on T1's cells (use the T1 library; if not ready, run on E18 diag_dense2-type states with your
   own chord, declared) — find the cheapest (tau_ac, conditioner) whose outer counts match T1's exact-mu^-1 counts
   (within +1 iteration or +10%, state the criterion).
5. Deliverables: results/T4/*.json, results/T4/T4_tables.md, report/T4.md: w_S (1D and 16^3), the per-shift iteration
   table, the conditioner comparison, the cheapest (tau_ac, conditioner). Post a "T4 w_S READY" line in the LOG as soon
   as w_S is measured (the T6 cost estimate uses it).

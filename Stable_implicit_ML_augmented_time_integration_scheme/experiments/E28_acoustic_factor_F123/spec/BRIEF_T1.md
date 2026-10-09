# Brief: stream T1 (isolated inner solve on real 1D states) + owner of the shared library. Read COMMON_RULES.md first.

## Read first
- experiments/E18_candidate_A_acoustic_factor/report/E18_report.md (all), code/stepA.py (the 1D mirror of the adopted
  step: 'l6c' kappa' preconditioner, acoustic kinds hc/dop/lin, 'alin'), code/diag_dense2.py (isolated inner solve,
  linear-weight chord), code/mu_shift1d.py (two-shift momentum elimination for the at-rest operator, verified 6e-15).
- experiments/E27_order4_recovery/code/e27_step1d.py (READ-ONLY; shows linear recon + E25 guard in 1D; do not run it).
- experiments/E10_step_reuse/code/e10_reuse.py class GCRO (numpy GCRO), and the production GCRO pass in
  experiments/E17_tgv_linear_weights/code/e17_gpu.py (GCROPass) / E15 e15_gpu.py (GCROD) for the exact production
  semantics: GCRO(10), kept space carried across passes/steps of a family, reuse item 2 OFF.
- experiments/E28_acoustic_factor_F123/code/e28_weights.py.

## Library you own: code/e28_precond.py (other streams import it; keep the API stable, document it in the docstring)
1. State builders for the T1/T2 states on the E13 PART_E 1D setup (N = 128, dx = 1/128, gamma = 5/3, R = 0.6; reuse
   the E18/E13 problem definitions): wave at rest with heat ratio 0 / 30 / 1000; heated spot; flowing smooth wave
   Mach 0.3 and 0.7 with heat 0 / 30; heated moving spot. Heat ratio = h_ac/h_heat as in E13/E18. Describe each.
2. f with LINEAR weights (omega_k = d_k = 1/10, 6/10, 3/10; euler1dh.linear5_left as E27 uses), the exact heat
   Jacobian L at u_n, the chord A on linear-weight products (FD products of the linear-weight f, c = 1e-7, as
   production; and the dense linear-weight Jacobian as a labelled check).
3. Preconditioners, all with the swappable WeightSet:
   - H: heat-only kappa' 6c (as stepA 'l6c').
   - F1: mu(B)^-1 [H^-1 r], L_ac heat-consistent at rest (w = s/(1+s), s = dt|L_EE|).
   - F2: same, L_ac Doppler-aware (local velocity, blended pressure closure).
   - F3(k), k in {1,2,3}: k inner GMRES iterations on A_lin = E(x) - EW_{n+1}(x) B - EW_d(x) B (x + B), preconditioned
     by F1 or F2 (label F3k-F1 / F3k-F2). Note F3 is a variable preconditioner: the outer GCRO must be flexible.
   - mu^-1 ONLY by the two complex-shifted eliminations (partial fractions). F1's elimination: port mu_shift1d. F2's
     elimination is being derived by the T0/T6 stream in code/t6_f2_elim.py (watch the LOG for "T6 F2 ELIM READY").
     Until then you may use an exact banded/sparse complex shifted solve of (B - r I) for F2, labelled "F2-direct",
     then switch and confirm identical counts.
   - Controls for T2 (implement here as options): pure adiabatic (w = 0), pure isothermal (w = 1), reversed order
     (mu^-1 first).
4. GCRO(10) port matching production semantics (flexible; kept space; item 2 off); expose Ritz values (harmonic Ritz /
   Hessenberg eigenvalues) of the preconditioned operator so extremes can be reported. Counters: f-calls, H applies,
   shifted solves, scalar-operator matvecs, wall per component (perf_counter).
Put "T1 LIB READY" + the API summary in the LOG as soon as states + H + F1 + GCRO work (the T2/T3 stream waits on it).

## T1 runs
GCRO on A delta = G (G = the step's first residual at the state, tau_in as production: 3e-2 heat cases, 3e-3 flow
cases; ALSO a fixed 1e-3 column for comparison with E18), linear-weight chord, CFL (c+|u|) in
{0.5, 1, 2, 3, 4, 6, 8, 12, 16}, every state x {H, F1, F2, F3k-F1/F2 for k = 1,2,3, plus controls}.
Report per (state, form, CFL): iterations, Ritz extremes (min Re, max |.|), wall and counted cost of one M^-1 (f units,
measured), and the M^-1 cost ratio to H. Cross-check iteration counts against dense eigenvalues of A M^-1 at selected
cells (and against the T0 symbol table when it appears in results/T0/). Pass/deliverable (spec): iterations flat to
CFL 8 at rest, to CFL 4 against flow at Mach 0.3; M^-1 cost <= 2x heat-only for F1/F2, <= 4x for F3. Report which
cells pass/fail and why. Results: results/T1/*.json, results/T1/T1_tables.md, report/T1.md.
Rerunnability: one command reruns everything with E28_WEIGHTS=<E27 json>; write that command in report/T1.md.

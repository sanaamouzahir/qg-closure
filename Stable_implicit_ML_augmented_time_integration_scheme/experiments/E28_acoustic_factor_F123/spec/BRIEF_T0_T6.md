# Brief: stream T0 + T6 (symbols and algebra, no marches). Read COMMON_RULES.md first.

## Read first
- experiments/E18_candidate_A_acoustic_factor/report/E18_report.md section 1 (tables 1, 2, ladders; U1-U3), section 2c,
  code/sym_candA.py, results/sym/sym_tables.md(.json); spec/E18_spec.md (Sanaa's original tables with her digits).
- experiments/E13_sound_in_L_team/code (base/lac1d, factorN.py, exact factor, euler1dh; report/parts/PART_*.md).
- experiments/E28_acoustic_factor_F123/code/e28_weights.py (weights, mu, partial fractions).

## T0: symbol reconciliation (deliverable: one surviving table + a line-by-line explanation)
Build code/t0_symbols.py with ONE shared definition set, stated at the top of results/T0/T0_tables.md:
- CFL = (c+|u|) dt/dx. Also give the c-alone convention as a labelled secondary table (explains E18 U3).
- Heat stencil = the code's actual heat stencil (the 1D mirror's, euler1dh / lac1d diagLk), r_h as E18 defines it
  (|lambda_heat|max dx / c); gas constants of the 1D mirror (gamma = 5/3, R = 0.6); state them.
- J = linear-weight (optimal WENO weights d = 1/10, 6/10, 3/10, i.e. upwind-5) Euler flux Jacobian WITH Roe-matrix
  dissipation |A_Roe| and Doppler (local u): analytic symbol, cross-checked against FD columns of the real 1D f.
- Forms: heat-only E(x) preconditioner; F1 (product, heat-consistent at rest, w = s/(1+s), s = dt|L_EE|); F2 (product,
  Doppler-aware L_ac linearised about the local velocity, blended pressure closure); F3-exact (M = A_lin =
  E(x) - EW_{n+1}(x) B - EW_d(x) B (x + B), applied exactly). Chord A = production A8 form with the WeightSet.
- Grid: Mach {0, 0.3, 0.7} x r_h {0, 30, 1000} x CFL {0.5, 1, 2, 3, 4, 6, 8, 12, 16}. Number = min over theta of
  min Re eig(M^-1 A); also max |eig| and spread, so iteration expectations can be read.
- Dense check: one real 1D state per class (rest, Mach 0.3, Mach 0.7; with and without heat): dense 3N x 3N eigenvalues
  of M^-1 A at a few CFLs vs the symbol numbers (agreement or explained difference).
- Explain line by line the two conflicting Mach-0.3 tables: Sanaa's table 2 (hc product 0.95/0.85/0.56/0.44 at r_h 30)
  vs E18's (0.72/0.28/0.05/0.01), and E18's "c alone" reproduction of her heat-only column. For each row: which
  definition differs (CFL convention, heat stencil, the stiffness measure in w, product vs coupled, Doppler,
  dissipation) and by how much each moves the number (a ladder of single definition swaps). Also reconcile: E18's
  claimed at-rest cap "about 8-14" vs its symbol ladder (about 10, about 0 at 12, negative at 16) vs the dense chord
  (negative eigenvalue at CFL 3.6 for A); and that the 49-iteration result at CFL 7.2 holds only on the linear-weight
  chord. Deliver ONE surviving table and say which earlier numbers it replaces.
T0 is minutes of compute: do it first; write report/T0.md as soon as ready and put "T0 READY" in the LOG.

## T6: algebra checks, no runs (inputs to E20's spec)
- F2 elimination: the shifted solve (B - r I) x = q with the Doppler-aware L_ac eliminated to one scalar (momentum)
  equation, as E18 code/mu_shift1d.py does for the at-rest operator. Derive the Doppler-aware version (the advective
  term makes the slaved rows non-trivial: derive it, or state the exact structure if it is not a pure scalar
  elimination). Verify against the dense 3N x 3N solve to <= 1e-12 relative, random and real states, 1D,
  N = 64/128/256, CFL 0.5..16. Write code/t6_f2_elim.py; the T1/T2/T4 streams IMPORT it. Provide:
  build_lac(state U, dt, dx, kind in {'F1','F2'}, ws) -> coefficient object; B_matvec(coeffs, v);
  solve_shifted(coeffs, r, q, inner='direct'|'krylov', tol) -> x (direct = sparse/banded exact for verification;
  krylov = COCG/GMRES on the scalar operator S with an optional conditioner hook); mu_inv(coeffs, q, ws, ...) =
  the two-shift partial-fraction application. Put "T6 F2 ELIM READY" in the LOG once verified. Do this EARLY (right
  after T0's first table): the T1 stream is waiting on it. If T1 has already written an equivalent F1 elimination in
  code/e28_precond.py, reuse/align with it rather than duplicating (read it first).
- Partial fractions: mu^-1 = combination of the two shifted solves verified to <= 1e-14 (scalar over a complex grid,
  and on dense matrices relative to mu(B)^-1 by direct dense solve).
- nabla_D symbol check: the discrete derivative used inside L_ac (D6 / the code's operator): its symbol vs i k, the
  modified wavenumber, and consistency with the flux-derivative symbol in J (where they differ, and the consequence
  for M^-1 A at grid scale).
- One-page 128^3 cost estimate (report/T6_cost_128.md): per production step at 128^3, the cost of F1/F2 (two
  complex-shifted solves per application, each a scalar Helmholtz-type solve with an inner method; use T4's measured
  iteration counts and wall ratios once results/T4/ has them, else E18 section 3 numbers, declared), F3 (k = 1, 2, 3),
  vs the heat-only preconditioner and vs one f; memory (GCRO(10) vectors + factor storage). State assumptions.

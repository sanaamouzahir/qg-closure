# E28 LOG (coordinator + helper streams; newest at the bottom)

- 2026-10-09 coordinator: folder created; spec saved verbatim (spec/E28_spec.md). Shared weight-set module
  code/e28_weights.py written: option B loaded read-only from E8 e8_weights.py; mu derived from the set's x->0 values
  (a1 = 0.6041666666666666 = 29/48, a2 = 0.125); roots 2.4166666666666665 +- 1.4695993407123669 i; partial-fraction
  identity error 2.0e-15 on a 41x41 complex grid (T6 tightens this to 1e-14 on its own grid). Laptop only (no ORCD).

- [T1] 2026-10-09 T1 LIB READY. Shared library code/e28_precond.py (owner T1; import read-only; full API in its
  docstring). Self-test code/t1_selftest.py -> results/T1/selftest.json (3 states, option B), all passing:
  step algebra with WeightSet coefficients vs production e8_formulas: A8 2e-16, F8 0, Lhs8 3e-13 (the WeightSet builds
  E by polypow, not E8's stored ECO; 1e-16 coefficient differences amplified by |X|^5 at heat CFL 4, harmless);
  mu^-1 by the two complex-shifted eliminations + partial fractions vs dense mu(B)^-1: 3e-16..1.5e-15 for hc/ad/iso
  (scalar momentum elimination, LU on the scalar) and for Doppler (F2-direct); COCG(1e-10) vs LU 1e-11; FD chord
  product (c = 1e-7) vs dense linear-weight chord 2-5e-7; matrix-free A_lin vs dense 5e-16; GCRO true residual meets
  tol. Heat block H (6c) vs dense E(X)^-1: 8e-3 at tau_cg 1e-3 (inexact by design: frozen-kappa CG + one exact
  Richardson correction).
  API summary:
    ws = get_ws()  (WeightSet.from_env)
    STATE_NAMES = wave_rest_h0 / _h30 / _h1000, spot_rest_h30, wave_m03_h0 / _h30, wave_m07_h0 / _h30, spot_m03_h30
    st = build_state(name)  -> U0, dx, kap0, heat_ratio, mach, smax, h_ac, h_heat, h_rk3, tau_in (3e-2 rest, 3e-3 flow), desc
    dt = dt_of_cfl(st, cfl)  [(c+|u|) dt/dx];  un1, un, nf = start_pair(st, dt);  f_lin(U, dx, kap0) (linear weights)
    s = Step28(un, un1, fn, fn1, dt, dx, kap0, ws, cfg=None, un2=None, fn2=None)
        s.A(v) chord (FD products of linear-weight f, c=1e-7); s.Adense() dense check; s.first_residual() -> G0, uP, F
        prec = s.make_prec(form, ac=None, order='spec', k=2, base='F1', scalar='cocg', tau_S=1e-3, f2_route='auto')
          form 'H' | 'F1' (ac hc) | 'F2' (ac dop) | 'F3' (k, base F1/F2) | 'ALIN' (dense LU reference)
          controls: ac='ad' (w=0), 'iso' (w=1), 'dop_ad', 'dop_iso'; order='rev' (mu^-1 first)
        s.inner_solve(prec, tau, cap=100) -> (delta, rec)  one GCRO(10) solve of A delta = G0 (rec: its, status, ritz, cnt, tim)
        s.run(prec_form, prec_opts, wall_limit=None) -> (u, fu, info)  full guarded-E1 step: GCRO(10) passes with kept
          space carried across the step's passes, item 2 OFF, E1 only if |G_k| <= 1e-3 |G0|, ruled fail-safe, caps 10/100
        s.cnt / s.tim: f, Lx, Sh, heat_fac, H, shift, S, Bmv, Alin, lu_c, Minv, A / walls per component
    GCRO, Kept, arnoldi_ritz, dense_op, ritz_extremes, unit_costs(st, dt), counted_cost(cnt, unit_costs)
  F2 currently runs "F2-direct" (exact sparse complex LU of (B - rI)); switches automatically to code/t6_f2_elim.py
  when it is importable (f2_route='auto'); labels carry [direct] until then.

- [T4] 2026-10-09 T4 w_S READY. w_S = wall of ONE complex shifted-solve scalar matvec S / wall of ONE f (median of
  many repeats, perf_counter; laptop Intel Core Ultra 7 255U, 12 cores / 14 logical, 16 GB, Windows 11; ONE thread:
  OMP/OPENBLAS/MKL = 1, XLA intra-op 1; other streams were loading the machine, so 1D numbers scatter about +-30%).
  Weights optionB (roots 2.416667 +- 1.469599 i). Files: code/t4_ws.py, code/t4_ws_jax.py, results/T4/t4_ws_*.json.
    1D numpy, N = 128 and 256, F1 S (3 D6 per matvec) over the WENO5-Z f (euler1dh.f_full): w_S = 0.26-0.44
      (vs the linear-weight f: 0.32-0.50). Both sides are Python-overhead bound at these sizes (S costs the same at
      N = 128 and 256), so the 1D ratio is NOT a flop ratio; F2 S (incl. one nested P^-1 by banded LU): 0.28-0.48.
    3D 16^3, numpy toy (E13 base3d toy f re-written in numpy: LF-split WENO5-Z + energy-row heat; DECLARED toy, lighter
      than JAX-Fluids), F1 S in the pressure-like unknown (9 D6 per matvec; 3D elimination verified to 9e-16 on a
      dense 6^3 problem): w_S = 0.072 (rest) / 0.099 (Mach 0.35).
    3D JIT (JAX CPU, same S jitted): vs the REAL JAX-Fluids residual (laptop U1 clone 0.2.1, lane numerical setup,
      term set C, limiters on; f = 18.8 ms at 16^3, 70.7 ms at 32^3): w_S = 0.025 at 16^3, 0.041 at 32^3;
      vs the JAX toy f: 0.093 / 0.114.
    Recommended counted-cost weight for the 128^3 estimate: w_S ~ 0.04 (JIT vs real JAX-Fluids, 32^3), bracket
      0.025-0.10 (upper end = numpy toy); the real-shift surrogate matvec ~ 0.8-1.0 x S; the elimination's
      right-hand side + back-substitution per shifted solve ~ 3.5 x S (0.09-0.12 f in JIT vs JAX-Fluids; 0.17-0.19 f
      numpy toy); one FFT apply (16^3 complex) ~ 0.8 x S.
- [T4] 2026-10-09 CONTRADICTION (with E18, reconciled): E18 mu_shift1d's GMRES column (e.g. 2001-iteration caps and
  residuals 1e19 at CFL 8) is an artifact. Its complex Givens rotation is not unitary (it rotates with c = H_jj/rr
  without conjugation), so it fails whenever the Hessenberg is complex. Same operator, same right side, uniform
  state, adiabatic: E18 GMRES 54 / 2001 (true residual 3e7) / 533 iterations at CFL 4 / 8 / 16, against 10 / 19 / 38
  with T6's corrected GMRES (true residual <= 1e-3 every time). E18's COCG column is unaffected and agrees with
  ours. Every T4 count uses T6's GMRES (t6_f2_elim._gmres, unitary rotations, Z stored) or COCG. Consistency checks:
  shifts r1 and r2 = conj(r1) give identical counts on real right sides, as they must.

- [T6] 2026-10-09 15:30 T6 F2 ELIM READY. code/t6_f2_elim.py (import it; API in its docstring): build_lac(U, dt, dx,
  kind 'F1'|'F2', ws, kap0=, w=None|override, w_scale=1) ; B_matvec ; B_sparse ; solve_shifted(co, r, q, inner=
  'direct'|'krylov', tol, method 'gmres'|'cocg', cond 'auto'|'jacobi'|None|callable) ; mu_inv(co, q, ws, mode 'two'|'conj').
  What F2 is: the at-rest heat-consistent matrix Ahat0 = [[0,1,0],[w cT^2, 0, (1-w)(gamma-1)],[0, (1-w)h + w e, 0]]
  Galilean-boosted to the local velocity, Ahat = T(u)^-1 (Ahat0 + u I) T(u), T = (drho, m - u drho, dE - u m + u^2/2 drho);
  L_ac x = -D6(Ahat x). It reduces to F1 at u = 0 exactly and to the exact Euler flux Jacobian at w = 0 (self test 2e-16).
  E18's 'dop' does neither (its isothermal energy row uses h instead of e); it is NOT F2.
  Structure of the shifted solve: drho is slaved to m (mass row (0,1,0)); for F2 the energy row is an advection-shift
  equation P dE = ..., P = r I + dt D((1+beta) u .), so F2 is NOT a pure scalar elimination: the reduced operator on m
  is a Schur complement with ONE nested scalar P^-1 per S application (1D: banded LU; 3D: an inner solve, well
  conditioned since |symbol of P| >= Re r = 2.42 for constant u). At u = 0 it collapses to E18's S = I - g^2 D(alpha D + beta D eta).
  Verification (results/T6/t6_f2_elim_verify.md, 288 cells: N 64/128/256, CFL (c+|u|) 0.5/2/8/16, F1/F2, w hc
  (r_h 30) and 0, six states: random smooth rest, random smooth Mach 0.7, random rough Mach 0.3, E13 spot, smooth
  wave in Mach-0.3 flow, E13 heater): direct elimination vs dense 3N x 3N complex solve worst 5.5e-15 (PASS <= 1e-12);
  scalar S residual 1.3e-15; GMRES(30) at tol 1e-13 vs dense 2.5e-13; mu^-1 by partial fractions vs dense mu(B)
  solve 2.4e-14; the one-solve form mu^-1 q = Im[(B - r1)^-1 q]/(a2 Im r1) (real B, real q) equals the two-solve
  form to 8.7e-17 -> one complex shifted solve per mu^-1 application suffices (halves the F1/F2 cost; default stays
  'two' per COMMON_RULES 6 -> ruling item). Wall 88 s.
  Side finding (same as T4's CONTRADICTION entry, found independently): E18's complex GMRES Givens rotation was not
  unitary; t6 _gmres uses G = [[conj c, conj s], [-s, c]]. E18's real-arithmetic FGMRES in the marches is unaffected.

- [T2] 2026-10-09 15:40 T2/T3 stream started (laptop only). Built: code/t2_comparators.py (RK3 and the CORRECTED SPLIT on
  the same linear-weight f; the split ported to 1D from E19 arm ii / E23 / E26 = ALL_RUNS rows 226-230: Strang,
  conduction dt/2 by L-stable SDIRK2 on the internal energy with kappa + Jacobi diagonal re-evaluated at every stage,
  <= 3 fixed-point updates to 1e-10, Jacobi-CG 1e-10; RK3 on f - f_heat; conduction dt/2; cells above the split's
  acoustic max CFL 0.9 recorded not_run as in E26, plus the split at its own max step), code/t2_common.py (ladder, arms,
  cell timing), code/t2_comp.py (reference + comparators per state), code/t2_march.py (resumable march driver on
  e28_precond.Step28.run), code/t2_queue.py (background queue, single-thread processes), code/t2_tables.py.
  Cell definition (declared): u(-1) = U0 at t = 0, u(0) = RK3 start over dt in substeps <= h_RK3/2 (start_pair, same
  for every arm), then 30 scheme steps, end time T = 31 dt (E26 hot-bump convention "1 RK3 start + 30 steps");
  checkpoints after steps 10/20/30. All checkpoint times are integer multiples of the CFL-0.25 step, so ONE reference
  run and one RK3-own run per state serve every cell. Comparators run from U0 at t = 0 to the same end times.
  Reference: RK3 at hb = min(h_RK3/4, dt at CFL 1/32) and 2 hb in lockstep, e_ref = |u_2hb - u_hb|/7. It uses a faster
  implementation of the SAME f (primitive linear reconstruction = characteristic one exactly when the weights are
  linear, since R L = I; agreement 1e-15 to 7e-12 relative to max|f| on all states); never used for costed runs.
  Check passed: with kap0 = 0 the split equals RK3 (errors identical to 3 digits at every checkpoint) - independent
  consistency check of the split code. Split order check on the heated spot: errors 1.97e-2 / 5.12e-3 / 1.29e-3 at
  dt halved twice (order 2, as SDIRK2 + Strang must give).
  Horizon note: at CFL 32 the cell end time is T = 7.6 (wave at rest), past the steepening time of the 1e-2 wave
  (about 3); the reference stays third-order convergent there (e_ref 2.8e-5 at T = 7.6 on the unheated wave).
  Cost note: f costs about 1 ms in numpy; the heat preconditioner dominates step wall (wave+heat 30, H, CFL 1:
  33 of 44 s in heat CG matvecs). The heat-1000 reference needs about 4.4e6 base steps (about 2 h, background).
  Housekeeping (rule 2, reported honestly): I removed two of my OWN first test files (comp/wave_rest_h0.json and
  ref/ref_wave_rest_h0.npz, written minutes earlier by a version whose RK3-own step was wrongly capped at CFL 0.25);
  they were regenerated by the corrected code. From here on superseded outputs are moved, not removed.

- [T0] 2026-10-09 16:05 T0 READY. report/T0.md; code/t0_symbols.py; results/T0/T0_tables.md/.json, T0_f3_B_choice.json.
  No march: constant-coefficient 1D symbols of M^-1 A (min over wavenumber of min Re eig), Mach {0, 0.3, 0.7} x r_h
  {0, 30, 1000} x CFL (c+|u|) {0.5..16} x forms heat-only / F1 / F2 / F3-exact; plus a 3N x 3N dense check on real
  1D states (N = 64, 160 cells) to check that the symbol describes the real operator. Wall 4 min. Definition set: the
  1D mirror's gas (gamma 5/3, R 0.6), the code's heat stencil with rho/m coupling, w from the stencil diagonal,
  linear-weight J with Roe dissipation and Doppler (FD check 3.7e-8), production A8 chord with the WeightSet.
  Reconciliation: every digit of Sanaa's two tables is reproduced (+-0.01) by a ladder of single swaps from E18's set:
  air gamma 1.4; c-alone CFL (table 2); heat Jacobian linearised at rest (table 2); w from the grid-scale heat
  eigenvalue; heat ~1.69x stiffer (only needed by the near-singular adiabatic-product column; factor unidentified);
  A_lin with the ADIABATIC acoustic operator. The Mach-0.3 product gap (0.95/0.85/0.56/0.44 vs 0.72/0.28/0.05/0.01)
  is almost entirely ONE definition: the heat Jacobian at rest vs the code's (which conducts T, a Galilean
  invariant). With the code's heat the at-rest product F1 collapses in moving conducting gas; the Galilean-boosted F2
  restores 0.97/0.89/0.69 at CFL 1/2/4 (0.23 at 8). E18 U1, U2, U3 resolved. At-rest cap: ~12 without heat, ~13-14
  with heat (dissipation mismatch at theta ~0.93 pi); E18's single negative eigenvalue at CFL 3.6 is not in the exact
  linear operator (dense min Re 1.00, 0 negative) -> artifact of E18's FD-probed dense chord (T1 can confirm with Adense).
  RULING ITEM for T1/coordinator: F3 should build A_lin with the ADIABATIC B (w = 0; = exact chord minus dissipation);
  the heat-consistent B (e28_precond 'F3', "B as in the base") counts heat twice and is worse through CFL 8 in every
  class (e.g. Mach 0.3 r_h 30 CFL 8: 0.94 adiabatic vs 0.54 heat-consistent, F3/F2). One named change.
  Contradictions among T0's own numbers: none (identities F1 = F3/F1 at r_h 0, F1 = F2 at rest hold in every cell).

# Brief: stream T7 (dissipation-matched L_ac: go beyond CFL 12). Read COMMON_RULES.md first.

Sanaa's ruling (verbatim in spec/E28_spec.md, "Amendment 2026-10-09", item 2) is your task statement. Summary:
T0 (report/T0.md sections 2 and 5) found every form (F1, F2, F3) turns negative between CFL 12 and 16; the minimum sits
at grid scale (theta ~ 0.92-0.95 pi) where the central-6 symbol s6 -> 0 inside L_ac while J keeps the upwind
dissipation d6 |A|. Fix: an L_ac whose derivative carries the matching dissipation. One change at a time.

## Read first
- report/T0.md, code/t0_symbols.py (reuse its symbol machinery and definition set: gamma 5/3, R 0.6, CFL (c+|u|),
  code heat stencil with velocity terms, linear-weight J with Roe dissipation, w = s/(1+s) from the stencil diagonal).
- code/t6_f2_elim.py (build_lac / B_matvec / solve_shifted / mu_inv; the F1/F2 shifted eliminations), results/T6/.
- code/e28_precond.py (T1's library: states, chord, H/F1/F2/F3, GCRO(10)); report/T1.md when it exists.
- code/e28_weights.py. results/T4/ (w_S, inner-solve conditioners).
Do not edit those modules (owned by other streams): write your own code/t7_*.py that wraps or subclasses them. If you
need a hook in e28_precond.py (e.g. a pluggable L_ac derivative), write a "[T7 -> T1 request]" line in LOG.md and work
around it meanwhile (e.g. subclass).

## Candidates (each a single named change to L_ac's derivative; F3 uses the ADIABATIC B per ruling 1)
(a) D in L_ac = linear-weight upwind-5 flux-split derivative with Roe dissipation (exactly the linear part of J's
    acoustic block) — for F1 at rest / F2 boosted to the local velocity; for F3, B = dt x (the linear-weight J itself).
(b) central-6 + explicit matched 6th-order dissipation |A| dx^5 D^6 scaled to J's d6 (state the scale).
(c) any cheaper variant you identify (e.g. dissipation on the pressure/energy rows only, or a scalar |A| ~ (c+|u|)
    Rusanov-type matched term), justified by the symbol.

## Deliverables, in order
1. Symbol table as in T0: min Re eig(M^-1 A) at Mach {0, 0.3, 0.7} x r_h {0, 30, 1000} x CFL {0.5, 1, 2, 3, 4, 6, 8,
   12, 16, 24, 32}, forms F1, F2, F3-adiabatic, each candidate beside the T0 baseline (central-6). Also max|eig| and
   spread. Post the table early in report/T7_dissipation_fix.md and "T7 SYMBOL READY" in the LOG.
2. Dense check on one real 1D state per class (rest, Mach 0.3, Mach 0.7; heat 0 and 30).
3. Elimination: show whether mu^-1 by the two complex shifts still reduces to one scalar (momentum) equation per shift
   with the dissipative derivative (it may change S's structure: state it exactly); verify against dense to 1e-12 and
   partial fractions to 1e-14; state the extra cost per M^-1 application (S matvec wall vs T4's w_S, inner iterations per
   shift with the best T4 conditioner).
4. T1-style isolated inner-solve iterations (GCRO(10), linear-weight chord) on the T1 real 1D states at CFL {0.5, 1, 2,
   4, 8, 12, 16, 24, 32}, forms F1/F2/F3ad-k with the best candidate vs baseline; Ritz extremes; M^-1 cost ratio to H.
5. 1D marches, T2 protocol (use the T2 stream's driver code/t2_*.py read-only via import, or wrap it), for the best
   candidate, ladder up to CFL 32.
Pass: min Re > 0 and iteration counts flat beyond CFL 12, with M^-1 cost within T1's bounds (<= 2x heat-only for F1/F2,
<= 4x for F3). Name the chosen candidate and why (cost, stability, accuracy together).
Rerunnability with E28_WEIGHTS=<E27 json> (write the command in the report).
CPU budget: at most 3 cores (the machine is shared by five streams); BLAS threads 1.

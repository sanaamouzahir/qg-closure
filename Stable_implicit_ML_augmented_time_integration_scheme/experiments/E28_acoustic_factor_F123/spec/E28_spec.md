# E28 — acoustic factor, forms F1 / F2 / F3 (Sanaa's spec, verbatim, received 2026-10-09)

Folder note (coordinator, not part of Sanaa's text): laptop only, no ORCD. The weight set is a swappable input
(code/e28_weights.py, env E28_WEIGHTS); runs now use option B, to be rerun with E27's set when chosen.

---

What is under test — one object, three forms

F1 product at rest: $M^{-1}r=\mu(B)^{-1}[M_{heat}^{-1}r]$, heat-consistent $L_{ac}$ (blend $w=s/(1+s)$, $s=\Delta t|L_{EE}|$).
F2 product, Doppler-aware: same with $L_{ac}$ linearised about the local velocity, blended pressure closure.
F3 coupled: $M^{-1}\approx A_{lin}^{-1}$ by $k\in\{1,2,3\}$ inner GMRES iterations preconditioned by F1/F2, $A_{lin}=E(x)-EW_{n+1}(x)B-EW_d(x)B(x+B)$.
$\mu^{-1}$ always by the two complex-shifted eliminations (partial fractions, shifts $2.416667\pm1.469599\,i$); GCRO(10) as in production, not FGMRES.

The tests

test    what    runs    pass / deliverable
T0 symbol reconciliation    one shared definition set ($c+|u|$ CFL, the code's heat stencil, Roe-matrix dissipation and Doppler in $J$); heat-only / F1 / F2 / F3-exact at Mach {0, 0.3, 0.7}, $r_h$ {0, 30, 1000}, CFL {0.5…16}; dense check on one state per class    minutes    the two conflicting Mach-0.3 tables explained line by line; one surviving table
T1 isolated inner solve, real 1D states    wave at rest (heat 0 / 30× / 1000×), heated spot, flowing wave Mach 0.3 / 0.7 (heat 0 / 30×), heated moving spot; GCRO on $A\delta=G$, linear-weight chord, CFL {0.5…16}; Ritz extremes    hours    iterations flat to CFL 8 at rest, 4 against flow at Mach 0.3; $M^{-1}$ cost ≤ 2× heat-only (F1/F2), ≤ 4× (F3)
T2 1D marches    same states, 30 steps, guarded E1, linear weights, ladder CFL {0.25…32}; RK3 and corrected split on the same $f$; controls: pure adiabatic, pure isothermal, reversed order    hours–day    cost at target error, one row per target; largest guarded step
T3 what binds next    classify every early stop (inner cap / guard / floor / non-finite); slope floor vs stable-tangent slope; Sod no-harm check    hours    the next limiter named per state
T4 cost model    wall of one scalar product ÷ $f$ (1D and 16³); iterations per shift vs CFL and blend weight; Jacobi / FFT / real-shifted-CG conditioners; $\tau_{ac}$ ladder    hours    $w_S$ for the counted cost; cheapest ($\tau_{ac}$, conditioner) keeping T1's counts
T5 16³ copy (if spend allows)    wave at rest, vortex Mach 0.35, heater state; CFL {0.5…16}; F1 / F2 / F3($k$=2); Arnoldi before/after    day    T1/T2 reproduced in 3D
T6 no runs    F2 elimination verified to $10^{-12}$; partial fractions to $10^{-14}$; $\nabla_D$ symbol check; a one-page 128³ cost estimate    hours    inputs to E20's spec

Sanaa's note: if T5 has a cost issue it can be run alone after T1–T4 have completed.

---

## Amendment 2026-10-09 (Sanaa rulings, relayed by the coordinator)
1. F3: the ADIABATIC B (w = 0; Euler central-6 Jacobian, heat enters only through x) inside
   A_lin = E(x) - EW_{n+1}(x)B - EW_d(x)B(x+B) is now the spec arm for F3 in T1/T2/T3/T5. The heat-consistent-B F3 is
   kept as a clearly labelled secondary comparison arm only where already running or cheap; no data dropped.
2. New stream T7 (approved): the fix to go beyond CFL 12. T0 found every form turns negative between CFL 12 and 16
   because of the grid-scale dissipation mismatch between the central-6 derivative inside L_ac and the upwind (Roe /
   linear-weight upwind-5) dissipation in J. Design and test, one change at a time, an L_ac whose derivative carries the
   matching dissipation. Candidates: (a) replace central-6 D in L_ac by the linear-weight upwind-5 flux-split derivative
   with Roe dissipation (exactly the linear part of J's acoustic block); (b) central-6 plus an explicit matched 6th-order
   dissipation term |A| dx^5 D^6 scaled to J's; (c) any cheaper variant identified. For each: symbol table as in T0 (min
   Re of preconditioned chord, at rest / Mach 0.3 / 0.7, heat 0/30/1000, CFL 0.5...32) for F1, F2, F3-adiabatic; dense
   check on one state per class; verify the complex-shifted elimination still applies (mu^-1 by the two shifts, partial
   fractions to 1e-14) and state the extra cost per M^-1 application; then T1-style isolated inner-solve iterations on the
   real 1D states up to CFL 32, and 1D marches (T2 protocol) for the best candidate. Pass: min Re > 0 and iteration counts
   flat beyond CFL 12 with M^-1 cost within the T1 bounds. Report: report/T7_dissipation_fix.md, logged in LOG.md.

## Amendment 2 (Sanaa rulings relayed by the main thread, 2026-10-10)
1. One-solve mu^-1 ADOPTED: for a real right side, mu^-1 q = Im[(B - r1)^-1 q] / (a2 Im r1). This is one complex
   shifted solve instead of two; verified by the 3D lane to 2e-16, with exactly half the shifted solves. It becomes the
   E28 default only after the running T2 and T4 sweeps finish, so that no table mixes cost counters. Earlier tables
   carry the two-solve counters, and they are labelled as such.
2. True-residual check at GCRO convergence claims: ON by default in E28 (and E29). CORRECTION 2026-10-10: this is the MAIN THREAD's standing rule while Sanaa is away, NOT a ruling by Sanaa (item 1 is Sanaa's ruling). Production is unchanged pending the
   GPU measurement (lane O2) and Sanaa's decision.
3. T8 includes the F3 variant whose base preconditioner also uses the adiabatic B, with scalar tolerance 1e-6.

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

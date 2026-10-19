# Only what is new (15 Oct)

Everything below is absent from the locked-scheme document and, on the evidence of the check, from the literature. Numbers are from `novelty_calculations.zip`.

## A. New components to add to the scheme

1. **One-step HEM-S start** (data $N_0,\dot N_0,N_1,\dot N_1$). Same $E$; unique numerators, pattern $(P_4, EW_1^{(4)}, EW_0^{(3)}, EW_{d0}^{(2)}, EW_{d1}^{(3)})$; Padé(2,2) at $x=0$; A-stable; order 4; second-order stiff accurate. Replaces the ramp and its $(1/96)h_r^3\ddot N$ floor with one solve at full $\Delta t$.
2. **Embedded error estimator from the reused tangent $\dot N_n$.**
   $\alpha = \Delta t\dot N_n + \tfrac14N_{n-1} + N_n - \tfrac54N_{n+1} + \tfrac12\Delta t\dot N_{n+1}$,
   $e_{\rm est} = h\,\lVert E^{-1}EW_\omega\,\alpha\rVert$, $EW_\omega = 0.11586 - 0.015523x + 0.0019315x^2$.
   Exact leading local error for every $x$ (within 1% of $\int_0^1 e^{x(1-s)}\omega_3\,ds$; decays as $-4/x^3$). Free bound: $e_{\rm est}\le 0.1159\,h\lVert\alpha\rVert$, which is the current $(7/1440)\Delta tD_4$ at $x=0$ but needs no $N_{n-2}$.
3. **Variable-step weights.** Nodes $(-\omega,0,1,1')$: $x=0$ weights for $\omega=\tfrac12,1,2$ are $(-\tfrac2{27},\tfrac12,\tfrac{31}{54},-\tfrac19)$, $(-\tfrac1{48},\tfrac5{12},\tfrac{29}{48},-\tfrac18)$, $(-\tfrac1{216},\tfrac38,\tfrac{17}{27},-\tfrac5{36})$; rational numerators by the same $21\times25$ solve per ratio; stiff accuracy holds for every $\omega$. With item 2 this gives step control.
4. **Factored chord preconditioner (proposal, untested).** At $x=0$ the chord operator $E - zEW_{n+1} - z^2EW_d$ factors into $(1-\alpha z)(1-\beta z)$, $\alpha,\beta = 0.3021\pm0.1836i$: one complex first-order shifted solve instead of a quadratic-in-stiffness operator. Target: Taylor–Green inner iterations at 120–200×.
5. **Double-precision numerators** regenerated from $E$ (the 6-digit set costs $5\times10^{-6}$ relative exactness, visible as an error floor).

## B. New theorems / provable claims

1. **Stiff-limit theorem.** For any variation-of-constants multistep method, $u_{n+1}\to-\sum_m h\,p^{(m)}(1)/x^{m+1}$; the $m$-th slow-manifold term is exact iff $p^{(m)}(1)=h^mN^{(m)}$. (Exact arithmetic.)
2. **Second-order stiff accuracy (SOSA).** Hermite data at the new node gives the first two terms exactly, the third to $O(h^4)$; values-only methods of any order have defect $c\,h^3N^{(4)}/\lambda^2$ in the second term.
3. **Prothero–Robinson consequence.** Error $C_1h^4 + C_2h^4\varepsilon^2$ (HEM₂) vs $C_1'h^4 + C_2'h^4\varepsilon$ (order-4 exponential Adams–Moulton), $\varepsilon = 1/|h\lambda|$. Predicted ratio $\tfrac23\varepsilon$; measured $1/70$ vs predicted $1/75$. Stiffness in $N$: values-only methods of order ≥3 are unstable (Dahlquist), HEM₂ is A-stable with error $\propto\varepsilon^2$. (Proof to write.)
4. **Two-parameter stability.** For every real $z_L\le0$, A-stable in $z_N$; spectral radius $1.000, 0.907, 0.482, 0.211, 0.056,\dots$ at $z_L = 0,-0.1,-1,-3,-10$. (Proof to write.)
5. **Construction/uniqueness.** Given $E$ and the stiff-decay degree pattern, strict accuracy of order 4 + order 4 at $x=0$ determine all numerators uniquely; reproduces the locked set to $2\times10^{-6}$.
6. **Decoupling.** Principal error function of the rational scheme = exact scheme's within 1% for all $x\in[-10^4,0]$. $E$ controls only transients, stability and cost.
7. **Minimal denominator degree = 5.** Infeasible at degrees 2, 3, 4; unique at 5; one free parameter at 6. Five solves per step is a floor.
8. **Family theorem.** The $k$-step Hermite method's $x=0$ limits are Enright's Table 1 exactly for $k=1,\dots,4$: HEM$_k$ = "exponential Enright", order $k+2$, his stiff-stability table as anchor.
9. **Order independent of $L$** (W-property): $L=\tfrac12J$ and $L=0$ keep order ≈3.7 on the nonlinear mirror.
10. **Acoustic property.** $z_L=0$: $\max|\zeta(iy)| = 1.000$ for $y\le1$, $0.667$ at $5$, $0.091$ at $50$; BDF2 is $0.933$ at $y=1$ already. Essentially non-dissipative for resolved acoustics ($|\zeta|\ge0.9995$ for $y\le1$), L-stable-like for unresolved, at order 4.
11. **Exact discrete conservation** incl. the $\dot N$ term (one line from $\mathbf 1^{\!\top}L=0$).
12. **Maximality.** Order 4 is the Daniel–Moore bound for A-stable two-derivative methods; using $\dot N_n$ for order 5 forfeits A-stability (why Schütz's two-step member is A(α)); we use it for item A2 instead.

## C. New facts that change decisions

- No refit of $E$ for accuracy (B6). pe_run vs pe_pfloor is transient damping vs cost; $(1-\gamma x)^5$, $\gamma\ge0.25$ is A-stable and within 1.3–3× in accuracy, with a 100× worse transient fit. Test: pe_run + HEM-S start on the hot bump.
- The lag of $L$ is not the dominant error (evaluating $L$ ahead is slightly worse); the heater order loss is in acceptance, not in $\kappa'$.
- The current estimator overestimates error on heat-stiff modes by ~$|x|^3/35$, loosening E1's tolerance exactly there: a testable cause of a solve-error floor on the heaters (swap estimators on one ladder).
- $L=0$ is only 2.5× less accurate than $L=J$: the exponential part buys solvability and transient damping, not accuracy. Say so.
- Nonlinear mirror: HEM₂ is 5–7× more accurate than order-4 exponential Adams–Moulton at 2–40× the explicit limit; rational = exact to 3 digits.

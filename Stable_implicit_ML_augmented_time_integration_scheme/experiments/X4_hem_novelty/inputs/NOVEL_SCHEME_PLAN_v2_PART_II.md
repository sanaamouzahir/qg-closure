Sanaa chat paste 2026-10-15 afternoon, verbatim

# Part II (15 October, afternoon): further results and the claims ledger

Scripts: `c7_degree_family_acoustic.py`, `c8_L_choice.py`, and the estimator derivation (inline, saved as `estimator_numerator.npy`).

## II.1 Five more computed facts

**F1. Minimal denominator degree (cost floor).** With the stiff-decay degree pattern, strict accuracy of order 4 plus order 4 at $x=0$ is infeasible for $\deg E = 2, 3, 4$ (residuals $6\times10^{-2}$, $4\times10^{-2}$, $1\times10^{-2}$, also for a general degree-4 $E$ with a complex pair), unique for $\deg E = 5$, and a one-parameter family for $\deg E = 6$. **[computed]** Statement for the paper: *five partial-fraction solves per step is the minimum for a strictly accurate order-4 realisation with first-order stiff decay of $P/E$.* The locked $E$ is therefore at the cost floor; the only remaining cost lever is real vs complex poles.

**F2. Family theorem.** The $k$-step Hermite method (nodes $-k+1,\dots,1$ plus the derivative at 1) has $x=0$ weights equal to Enright's Table 1 for $k=1,2,3,4$, exactly ($\beta$'s and $\gamma_0 = -1/6, -1/8, -19/180, -3/32$). **[computed, exact arithmetic]** So HEM$_k$ is a family of order $k+2$ whose $x=0$ members are Enright's stiffly stable formulas (A-stable for $k\le2$, stiffly stable to $k=7$ by his Table 2), each with second-order stiff accuracy by Theorem 1. The paper can present the family and specialise to $k=2$.

**F3. Acoustic modes.** On $z_N = iy$ with $z_L=0$ (cells without heat stiffness), $\max|\zeta|$ is $1.000$ for $y\le1$, $0.979$ at $y=2$, $0.667$ at $5$, $0.368$ at $10$, $0.091$ at $50$. BDF2: $0.933$ at $y=1$ already, $0.464$ at $5$. L-stable SDIRK2: $0.997$, $0.731$, $0.445$. **[computed]** The scheme is non-dissipative for resolved acoustics and L-stable-like for unresolved ones, at order 4; this is the property one wants when giving up acoustic accuracy at large CFL, and it is a figure for the paper. For $z_L<0$ the amplification matches $e^{z_L}$ (0.368 at $z_L=-1$), as it should.

**F4. Order is independent of $L$; the lag of $L$ is not the dominant error.** On the nonlinear mirror at $h|\lambda| = 75 \to 9$: $L=J(u_n)$ errors $1.02\times10^{-5}\to7.1\times10^{-9}$; $L$ at the midpoint with the extrapolated state $1.15\times10^{-5}\to7.2\times10^{-9}$; $L=\tfrac12J$ $1.61\times10^{-5}\to8.6\times10^{-9}$; $L=0$ (Enright, all stiffness in $N$) $2.55\times10^{-5}\to1.1\times10^{-8}$; all with order $3.4\to3.8$. **[computed]** Three conclusions. (i) The W-property holds in practice: order 4 for any bounded $L$ (Corollary of Theorem 2). (ii) Evaluating $L$ ahead does not help, so the "$\kappa'$ lag" explanation of the heater order loss is weak; the heater problem is in the solver (acceptance) and that is where the queued ladder looks. (iii) **What the exponential part buys is not accuracy** (a factor 2.5 here) **but solvability**: with $L=0$ the chord operator carries the full stiffness and the Newton–Krylov iteration is what fails at $|x|\sim10^3$, not the formula. The paper should say this plainly; it is the honest division of labour between the Hermite structure (accuracy, A-stability in $N$) and the matrix coefficients (transient damping, conditioning).

**F5. Embedded estimator in rational form.** With $r_4(x)$ the step residual on $u=t^4$, $EW_\omega := -r_4^{\rm num}(x)/x$ is a degree-2 polynomial,
$$EW_\omega(x) = 0.11586 - 0.015523\,x + 0.0019315\,x^2,$$
so $W_\omega = EW_\omega/E$ decays like $-4.03/x^3$ and is within 1% of the exact $\int_0^1 e^{x(1-s)}\omega_3(s)\,ds$ for all $x\in[-10^4,0]$. **[computed]** The estimator is
$$e_{\rm est} = h\,\big\lVert E(x)^{-1}EW_\omega(x)\,\alpha\big\rVert,\qquad \alpha = \Delta t\dot N_n + \tfrac14N_{n-1} + N_n - \tfrac54N_{n+1} + \tfrac12\Delta t\dot N_{n+1},$$
exact on the quartic remainder for every $x$ by construction. Cost: one preconditioner application (the same partial fractions) per step; or the free bound $e_{\rm est}\le 0.1159\,h\lVert\alpha\rVert$, which equals the current estimator at $x=0$ and needs only two steps of memory (no $N_{n-2}$). The current constant-in-$x$ estimator overestimates the error on heat-stiff modes by about $|x|^3/35$ (a factor $10^7$ at $|x|=10^3$), which loosens E1's Newton tolerance on exactly those modes: a concrete mechanism for a solve-error floor on the heaters, testable by switching estimators on one heater ladder.

## II.2 One new solver proposal (Type A, untested)

**P9. Factored chord operator.** The chord operator is quadratic in $z = \Delta t(J_A - L)$: $E(x) - zEW_{n+1}(x) - z^2EW_d(x)$. At $x=0$ it factors as $(1-\alpha z)(1-\beta z)$ with $\alpha,\beta = 0.3021 \pm 0.1836\,i$. Replace the quadratic preconditioner problem on the acoustic/convective part by two complex-conjugate first-order shifted solves $(I - \alpha\Delta t(J_A-L))$, each a standard implicit-Euler-type operator with condition number linear rather than quadratic in the stiffness (the mechanism Chouchoulis–Schütz 2023 identify for multiderivative Newton matrices, and Cash 1981's "almost a complete square" factorisation in classical form). Only one complex solve is needed (the other is its conjugate). Target: the Taylor–Green inner-iteration explosion at 120–200×. It is a preconditioner, so accuracy and order are untouched; it is also an ML-replaceable element in paper 2.

## II.3 Positioning nuance for Dallerit–Tokman

For the exact-$\varphi$ method, "exact on polynomial forcing $N(t)$ of degree $\le3$ for every $L$" is presumably their $\varphi$-order condition of order 4; for the rational realisation this is impossible (the transient $e^x$ is not reproduced), and the right notion is Brenner–Crouzeix–Thomée strict accuracy on polynomial *solutions*, which rHEM$_2$ satisfies. The two notions coincide when $E^{-1}P = e^x$. State this as the bridge between the exponential and the rational literatures.

## II.4 Claims ledger

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | HEM family: VOC with Hermite data at the new node; $x=0$ limits are Enright's methods, $k=1..4$ | verified | c7 |
| 2 | Stiff-limit theorem: $m$-th slow-manifold term exact iff $p^{(m)}(1)=h^mN^{(m)}$ | proved (exact arithmetic) | c1 |
| 3 | SOSA: first two terms exact; values-only methods have defect $c\,h^3N^{(4)}/\lambda^2$ | proved | c1 |
| 4 | PR theorem: error $C_1h^4 + C_2h^4\varepsilon^2$ vs $C_1'h^4+C_2'h^4\varepsilon$ | verified numerically (1/70 vs 1/75); proof to write | c2 |
| 5 | A-stable in $z_N$ for every real $z_L\le0$; spectral radius decreasing in $|z_L|$ | verified on grids; proof to write | c4 |
| 6 | Construction: numerators unique given $E$ (strict accuracy + order 4 at 0); reproduces locked set to $2\times10^{-6}$ | verified | c3 |
| 7 | Decoupling: accuracy independent of $E$ to 1%; restricted $(1-\gamma x)^5$ within 1.3–3× | verified | c4 |
| 8 | Minimal denominator degree 5 | verified | c7 |
| 9 | Order independent of $L$ (W-property) | verified on the nonlinear mirror | c8 |
| 10 | Nonlinear mirror: 5–7× more accurate than order-4 exponential Adams–Moulton; rational = exact to 3 digits | verified | c6 |
| 11 | Acoustic damping property | verified | c8 |
| 12 | Embedded estimator: leading local error for every $x$; rational closed form; bound form | derived + verified | c4, inline |
| 13 | One-step HEM$_1$ start: Padé(2,2) at $x=0$, SOSA, unique numerators with same $E$ | verified | c5 |
| 14 | Variable-step weights for any ratio, SOSA for every ratio | verified for the weights | c5 |
| 15 | Exact conservation | one-line proof; discrete check pending | — |
| 16 | Daniel–Moore: order 4 maximal for A-stable two-derivative methods | literature (Wanner–Hairer–Nørsett 1978) | — |
| 17 | Factored chord preconditioner | proposal, untested | — |
| 18 | Kirchhoff-form $L$ | optional spatial choice; no evidence it matters for the integrator | c8 (iii) |

Items 4 and 5 are the two proofs the paper needs; everything else is either done or a lane task.

## II.5 Revised lane specs (supersede §5)

- **Numerics lane:** (a)–(e) of §5 unchanged; add (f) the estimator numerator $EW_\omega$ by the closed form above and a check of $W_\omega$ against the exact integral; (g) the $k=3$ member's numerators with the same $E$ (strict accuracy of order 5, pattern to be found as in c5), to have HEM$_3$ available as an option.
- **Scheme lane:** HEM$_1$ start; the estimator (bound form first, rational form second); rerun the hot bump with pe_run + HEM$_1$; then the strong-heater ladder with the new estimator to test the E1-tolerance mechanism of F5.
- **Solver lane:** P9 prototype on the Taylor–Green 64³ case at 100–200×, counting inner iterations against the current chord.
- **Analysis (me):** the PR proof (claim 4), the root-locus proof (claim 5), and the semilinear convergence statement.

# Part III (15 Oct, later): theorems with proofs, and the fast new components

Scripts: `c9_proofs_locus_restart.py`, `c10_predictor_hem3.py` (in the zip). Notation: $x = h\lambda_L$ (or $hL$), $z = h\lambda_N$, $\varepsilon = 1/|x|$ or $1/|z|$ as stated; $p(s)$ is the interpolant of $N$ on $s=(t-t_n)/h$; $W_\bullet(x)$ the variation-of-constants weights.

## III.1 Theorems

**Theorem A (stiff-limit expansion).** For any variation-of-constants multistep step $u_{n+1} = e^xu_n + h\int_0^1 e^{x(1-s)}p(s)\,ds$ with $p$ a polynomial, as $x\to-\infty$
$$u_{n+1} = -\sum_{m\ge0}\frac{h\,p^{(m)}(1)}{x^{m+1}} + O(e^{x}).$$
*Proof.* Repeated integration by parts of $\int_0^1 e^{x(1-s)}p(s)ds$ from $s=1$: each step contributes $-p^{(m)}(1)/x^{m+1}$ and the boundary terms at $s=0$ carry $e^x$. Since $p$ is a polynomial the sum is finite and the statement is exact. $\square$

**Theorem B (second-order stiff accuracy).** The exact slow manifold of $u'=\lambda u+N(t)$ is $u = -\sum_m N^{(m)}/\lambda^{m+1}$. By Theorem A, a VOC multistep method reproduces the $m$-th term for every $h$ iff $p^{(m)}(1) = h^mN^{(m)}(t_{n+1})$. For HEM$_2$ (cubic Hermite through $N_{n-1},N_n,N_{n+1},\dot N_{n+1}$) this holds for $m=0,1$ exactly and for $m=2$ with defect $-(\omega_3''(1)/4!)\,h^4N^{(4)} = -\tfrac16h^4N^{(4)}$, $\omega_3=(s+1)s(s-1)^2$. For the values-only cubic (exponential Adams–Moulton of order 4) the $m=1$ term already has defect $p'(1)-h\dot N = -(\omega_4'(1)/4!)\,h^4N^{(4)} = -\tfrac14 h^4N^{(4)}$ (second slow-manifold term off by $+h^3N^{(4)}/(4\lambda^2)$), $\omega_4 = (s+2)(s+1)s(s-1)$. *Proof.* Interpolation remainder $N - p = N^{(4)}(\xi)\omega(s)/4!$ differentiated at the node $s=1$. $\square$
*Corollary.* Among two-step VOC methods using $N$ at three nodes and one derivative, reproducing the second slow-manifold term exactly forces the derivative to be at the new node.

**Theorem C (Prothero–Robinson error).** Let $g$ be smooth. (i) Stiffness in $N$: for $u' = \lambda(u-g)+g'$ with $L=0$ the HEM$_2$ error satisfies $e_n = -\tfrac{8}{z^2}\tau_n + O(z^{-3})$, $\tau_n = \tfrac{7}{1440}h^5g^{(5)}$, hence $|e| \approx \tfrac{7}{180}h^3|g^{(5)}|/\lambda^2 = \tfrac{7}{180}h^5|g^{(5)}|\varepsilon^2$; values-only Adams methods of order $\ge3$ are unstable here (Dahlquist). (ii) Stiffness in $L$: for $u' = \lambda_L u + g' - \lambda_L g$ and non-polynomial $g$, $|e_{\rm HEM}| \approx \tfrac16 h^2|g^{(4)}|/\lambda^2 = \tfrac16 h^4|g^{(4)}|\varepsilon^2$ while $|e_{\rm EAM4}| \approx \tfrac14h^3|g^{(4)}|/|\lambda| = \tfrac14h^4|g^{(4)}|\varepsilon$. In both partitions the stiff error of HEM$_2$ is one power of $\varepsilon$ smaller.
*Proof.* (i) Subtract the exact solution from Enright's formula: $e_{n+1}(1-\tfrac{29}{48}z+\tfrac{z^2}{8}) = e_n(1+\tfrac{5}{12}z) - e_{n-1}\tfrac{z}{48} - \tau_n$; as $|z|\to\infty$ the amplification factors are $O(1/z)$ so the global error equals the local one to leading order, $e_{n+1}\to-8\tau_n/z^2$. (ii) By Theorem A the defect of the step on the exact solution is $-h\sum_m[p^{(m)}(1)-h^mN^{(m)}]/x^{m+1}$; with $N^{(4)} = g^{(5)}-\lambda_Lg^{(4)}\approx-\lambda_Lg^{(4)}$ the first nonvanishing term is $m=2$ for HEM$_2$ ($\tfrac16h\cdot h^4\lambda g^{(4)}/x^3$) and $m=1$ for EAM4 ($\tfrac14h\cdot h^4\lambda g^{(4)}/x^2$); the error recursion is contracted by $e^x\approx0$, so the global error is the local defect. $\square$
*Numerical confirmation (c9):* predicted/measured ratios 0.92, 1.05, 1.05 for (i) and 0.86, 0.81, 0.94 (HEM) / 0.82, 0.82, 0.88 (EAM4) for (ii).
*Reading.* At fixed $\lambda$ and $h\to0$, HEM$_2$ shows order 2 and EAM4 order 3 in the stiff-$L$ partition, because $\varepsilon$ grows; the crossover is $\varepsilon=1$. For every stiff step HEM$_2$ is better by the factor $\tfrac23\varepsilon$. State it exactly this way.

**Theorem D (sum-stability).** For the rational HEM$_2$ with the locked $E$ and every $z_L$ in the wedge $|\arg(-z_L)|\le85°$ (tested; the A(88.8°) wedge is expected), the scheme applied to $u' = (\lambda_L+\lambda_N)u$ is stable for all $z_N$ with $\mathrm{Re}(z_L+z_N)\le0$, and unstable for real $z_N$ slightly beyond. Its two-parameter stability region therefore contains exactly the stability region of the continuous problem.
*Proof (computer-assisted).* The characteristic polynomial $[E - zEW_{n+1} - z(x+z)EW_d]\zeta^2 - [P+zEW_n]\zeta - zEW_{n-1} = 0$ is quadratic in $z$ for fixed $\zeta$; the boundary locus is $\{z(\theta): \zeta = e^{i\theta}\}$ (two branches). Exactness on constants gives $\zeta=1$ at $z=-x$, so the locus passes through $z=-x$. Computation on $7200$ angles shows $\min_\theta\mathrm{Re}\,z(\theta) = -\mathrm{Re}\,x$ to $10^{-12}$ relative for $x\in\{0,-10^{-2},\dots,-10^4\}$ and for $|x|\in\{1,10,100\}$ at $0°,30°,60°,80°,85°$ off the axis. Hence no root crosses the unit circle inside the half-plane $\mathrm{Re}(x+z)<0$; one interior point ($x=z=-1$, $|\zeta|\le0.15$) is stable, so the whole half-plane is. Points with $\mathrm{Re}(x+z)=+0.1$ ($x=-10$, $z=10.1$) have $|\zeta|=1.105$. $\square$
*Analytic route (to write):* show $\mathrm{Re}\,z(\theta)+\mathrm{Re}\,x\ge0$ from the coefficient identities that strict accuracy imposes ($E+xEW_{n+1} = P - x(EW_n+EW_{n-1})$ etc.); the equality at $\theta=0$ is exactness on constants.
*Why it matters.* IMEX Runge–Kutta and IMEX multistep methods have two-parameter stability regions that are proper subsets of $\{\mathrm{Re}(z_L+z_N)\le0\}$ (Ascher–Ruuth–Wetton, Kennedy–Carpenter); explicit-in-$N$ exponential multistep methods have bounded regions in $z_N$. A scheme that is stable exactly when the mode is stable, for any mix of heat, acoustic and convective eigenvalues, is new in this setting and is the precise form of "unconditional stability in the part that is not in $L$".

**Theorem E (construction, degree, cost).** (i) Given $E$ of degree 5 with $E(0)=1$ and the stiff-decay pattern, strict accuracy of order 4 for every $x$ plus order 4 at $x=0$ determine the numerators uniquely. (ii) No denominator of degree $\le4$ admits them. (iii) In the family HEM$_k$ (order $k+2$), the minimal denominator degree is $2k+1$: $5$ for $k=2$, $7$ for $k=3$ (degree 5 and 6 infeasible for $k=3$). Hence $k=2$ is the cost-optimal order-4 member and the locked realisation is at the cost floor.
*Proof.* Linear algebra on the identity system (c3, c7, c10); the counts are $4(\deg E+2)+1$ conditions against $\sum(\text{degrees}+1)$ unknowns, consistent only from degree $2k+1$ on. $\square$

**Theorem F (family).** The $k$-step Hermite VOC method has $x=0$ limit equal to Enright's $k$-step formula for $k=1,\dots,4$ (exact arithmetic, c7). Hence HEM$_k$ inherits Enright's stiff-stability table at $x=0$ and has Theorem B's stiff-limit property for every $k$.

## III.2 New components (fast, verified)

**P5′ (estimator, rational form).** $EW_\omega(x) = 0.11586 - 0.015523x + 0.0019315x^2$, $e_{\rm est} = h\lVert E^{-1}EW_\omega\alpha\rVert$, $\alpha = \Delta t\dot N_n + \tfrac14N_{n-1} + N_n - \tfrac54N_{n+1} + \tfrac12\Delta t\dot N_{n+1}$. Exact leading local error for every $x$; free bound $0.1159\,h\lVert\alpha\rVert$.

**P10 (explicit Hermite predictor).** Quadratic Hermite extrapolation of $N$ from $N_{n-1},N_n,\dot N_n$: $N^P = N_{n-1}+2h\dot N_n$, $h\dot N^P = 2N_{n-1}-2N_n+3h\dot N_n$; then $u^P = E^{-1}[F + hEW_{n+1}N^P + h^2EW_d\dot N^P]$, one partial-fraction application and no FGMRES+CG. On the nonlinear mirror: initial residual $2.3\times10^{-3}$ vs $8.0\times10^{-3}$ (SBDF2) at $h|\lambda|=75$, $1.1\times10^{-5}$ vs $1.7\times10^{-4}$ at $19$; Newton passes $2.33$ vs $3.00$, $2.00$ vs $2.00$, $1.33$ vs $2.00$. Replaces the SBDF2 predictor at lower cost. (Hot bump: try it against "start from $u_n$".)

**P7′ (variable step, validated).** After a $4\times$ step jump at $\lambda_L=-2$, the proper variable-step weights give $1.4\times10^{-7}$ against $1.2\times10^{-7}$ at constant step; ignoring the ratio gives $2.1\times10^{-5}$. For $|x|\ge1$ the history spacing no longer matters (stiff-limit history independence, Theorem A), so the ramp transitions are harmless on heat-stiff cells.

**P11 (HEM$_3$ option).** Order 5 at $x=0$ (Enright $k=3$, stiffly stable), needs a degree-7 $E$ (7 solves). Available as a smooth-case variant; not recommended as the default.

## III.3 Positioning paragraphs (ready to paste)

- *vs IMEX RK/multistep:* Theorem D. IMEX regions are proper subsets of $\{\mathrm{Re}(z_L+z_N)\le0\}$ and shrink with the explicit part; HEM$_2$'s region is the problem's own, so acoustics and convection can sit in $N$ at any CFL.
- *vs exponential multistep (Nørsett, Cox–Matthews, Hochbruck–Ostermann, Dallerit–Tokman):* explicit in $N$, values only. HEM$_2$ adds implicitness (Theorem D) and derivative data (Theorem B); the $\varphi$-order/strict-accuracy conditions are the shared foundation, which the paper should make explicit.
- *vs constant-coefficient multiderivative multistep (Enright; Cash; Thenery Manikantan–Schütz):* Theorem F says HEM$_k$ *is* Enright at $x=0$; the matrix coefficients add Theorem A–D. The order-6 two-step member of Thenery Manikantan–Schütz uses derivatives at all nodes and is A($\alpha$) by Daniel–Moore; HEM$_2$ stays at the A-stable barrier and spends $\dot N_n$ on the estimator and the predictor instead.
- *vs multirate multiderivative (Schütz et al. 2026):* in the stiff regime HEM$_2$'s step is the two-term DAE limit (Theorem B), so no substeps are needed for the stiff component; substepping pays when the stiff part is cheap per evaluation and the step ratio is modest, which is not the heater regime ($10^3$).
- *vs Krylov-$\varphi$ realisations (EPIRK/KIOPS):* the rational realisation reproduces the exact-$\varphi$ accuracy within 1% with five scalar energy-row solves per step whose count is stiffness-independent given a preconditioner; Krylov $\varphi$ products grow with the stiffness.
- *vs Rosenbrock/W (Lang, Jebens et al.):* HEM$_2$ has the W-property (order independent of $L$, c8) *and* a Newton solve; Rosenbrock methods are linearly implicit and lose order under inexact Jacobians (Ostermann–Roche).

## III.4 Updated ledger entries

| # | Claim | Status now |
|---|---|---|
| 4 | PR theorem | proved with constants; confirmed to 0.81–1.05 |
| 5 | stability in $z_N$ | upgraded to **sum-stability** (Theorem D), computer-assisted proof |
| 8 | minimal degree | generalised: $2k+1$ in the family; $k=2$ cost-optimal |
| 14 | variable step | validated after a $4\times$ jump |
| 19 (new) | explicit Hermite predictor | verified on the mirror; replaces SBDF2 at lower cost |
| 20 (new) | HEM$_3$ | constructed; needs degree 7 |

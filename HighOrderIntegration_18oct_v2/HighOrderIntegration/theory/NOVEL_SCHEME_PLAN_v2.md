# Turning the implicit-slope scheme into a novel method: plan v2

Date: 15 October 2026. Everything marked **[computed]** was verified today with the scripts in `/home/claude/novelty/` (`c1`–`c6`); everything marked **[to prove]** is a theorem the paper still has to write out. Nothing here changes the step you run; it changes what the step *is called*, what is proved about it, and three solver-level pieces (start, error estimate, step control).

---

## 0. The short version

The scheme is, and should be presented as, **a Hermite exponential multistep (HEM) method**: the variation-of-constants formula with the nonlinear part interpolated by the cubic Hermite polynomial through $N_{n-1}, N_n, N_{n+1}, \dot N_{n+1}$, realised with rational functions sharing one denominator $E$. Three things make it a method in its own right rather than a recombination:

1. **Second-order stiff accuracy (SOSA).** Its stiff limit reproduces the slow manifold to two terms, $u \to -L^{-1}N - L^{-2}\dot N$, exactly, for every step size and every history. No values-only exponential multistep method does. Consequence, verified: the order-reduction term is $O(h^4\varepsilon^2)$ instead of $O(h^4\varepsilon)$, $\varepsilon = 1/|h\lambda|$. **[computed, to prove]**
2. **Decoupled design.** Given $E$, strict accuracy of order 4 plus order 4 at $x=0$ determine every other coefficient uniquely; and the resulting scheme's accuracy on smooth solutions is independent of $E$ to within 1%. So $E$ is a pure stability-and-cost choice and the accuracy is a pure interpolation choice. **[computed]**
3. **Unconditional stability in the part that is not in $L$.** For every real $z_L \le 0$ the scheme is A-stable in $z_N$. This is what lets acoustics live in $N$ at CFL 100 and is unavailable to the explicit-in-$N$ exponential literature. **[computed, to prove]**

Plus four cheap additions that fall out of the same construction and each remove a known weakness: an embedded stiffness-consistent error estimator from the reused tangent $\dot N_n$ (replaces the $7/1440$ estimator), a one-step HEM start (replaces the ramp), variable-step weights (enables step control), and a Kirchhoff-form $L$ (reduces the $\kappa'$ defect).

The order-4 base formula is Enright's, and that is a feature: by the Daniel–Moore theorem (Wanner–Hairer–Nørsett 1978), 4 is the maximal order of an A-stable method with two derivatives, so the design is at the barrier.

---

## 1. Literature positioning, updated with the seven new papers

| Paper | What it has | Why it is not the scheme | Must cite as |
|---|---|---|---|
| Thenery Manikantan & Schütz 2024, multi-step Hermite–Birkhoff predictor–corrector [read in full today] | Multistep + second derivatives + Hermite–Birkhoff quadrature; two-step member of order 6 using $\dot\varphi$ at **all** nodes; SDC-like corrections; A($\alpha$) up to 89.99° | Constant coefficients (no $hL$ dependence); order 6 forces A($\alpha$) not A (Daniel–Moore); no stiff-limit property; no variation of constants | the closest constant-coefficient relative; the reason we keep the derivative at the new level only |
| Dallerit & Tokman 2025, stiffness-resilient exponential integrators, $\varphi$-order conditions (BIT) [abstracts only; journal page blocked] | Order conditions that cancel the dominant stiff error terms; exponential RK, multistep and multivalue classes | From the abstracts, values of $N$ only and explicit in $N$; whether their $\varphi$-conditions coincide with our strict accuracy must be checked against the full text | essential; our strict accuracy is most likely their $\varphi$-order conditions, and our $\dot N$ term is the extension they do not have |
| Thenery Manikantan, Partzsch, Schütz & Speck 2026, multi-derivative SDC | How the implicit correction is solved and preconditioned is a contribution | different method class | for the chord/preconditioner discussion |
| Schütz, Ishimwe, Moradi & Thenery Manikantan 2026, multirate multiderivative | Fast/slow split with cheap substeps | our comparison must say when a large implicit step beats substepping (heat: when $\Delta t/\Delta t_{\rm par}$ is in the thousands) | comparator rationale |
| Eghbaljoo, Hojjati & Abdi 2024; the two second-derivative peer papers (2025–26) | Second-derivative multistep/peer families | abstracts only; read coefficient tables before claiming | listed in prior art |
| Tan, Aslam & Bertozzi 2025, RKL/RKG super-time-stepping [read today] | Monotonicity proof for RKL/RKG; explicit, no solves; cheaper than implicit at comparable accuracy on parabolic blow-up | explicit, order 2 | strengthens RKL2 as the mandatory comparator and gives its monotonicity theory |
| Enright 1974; Cash 1981 (both); Liniger–Willoughby 1970; Sanz-Serna 1981 (Lambert–Sigurdsson class); Brenner–Crouzeix–Thomée 1982 [all read] | see the novelty report | scalar fitting, first derivatives only, or single-step | the classical ancestry |

Net: the claim "Hermite data at the new level inside matrix-function multistep weights, with strict accuracy for every $hL$, and the stiff-accuracy and stability consequences" is still unanticipated. The weakest flank is Dallerit–Tokman 2025, which must be read in full before submission.

---

## 2. What was computed today, and what it establishes

**C1. Stiff-limit structure (exact weights).** For any variation-of-constants multistep method with interpolant $p(s)$, as $x = h\lambda \to -\infty$:
$$u_{n+1} \to -\sum_{m\ge0} \frac{h\,p^{(m)}(1)}{x^{m+1}} = -\frac{p(1)}{\lambda} - \frac{p'(1)}{h\lambda^2} - \frac{p''(1)}{h^2\lambda^3} - \cdots$$
The exact slow manifold is $-\sum_m N^{(m)}/\lambda^{m+1}$. Hence **the $m$-th slow-manifold term is reproduced exactly iff $p^{(m)}(1) = h^m N^{(m)}(t_{n+1})$**, i.e. iff the interpolant osculates to order $m$ at the new node. Cubic Hermite: $p(1)=N$, $p'(1)=h\dot N$ exactly; $p''(1) = h^2\ddot N + O(h^4 N^{(4)})$ with the $h^3$ term vanishing. Values-only cubic (Adams–Moulton 4): $p'(1) - h\dot N = -h^4N^{(4)}/4$, i.e. a second-term defect of $+h^3N^{(4)}/(4\lambda^2)$. **[computed, exact arithmetic]**

**C2. Prothero–Robinson scaling, $u' = \lambda_L u + \lambda_N(u-g) + g' - \lambda_L g$.**
- Stiffness in $N$ ($\lambda_L=0$): Adams–Moulton 3 and 4 explode (not A-stable, Dahlquist); Hermite is stable and its error falls as $\varepsilon^2$ (×87 and ×98 per decade of $\lambda_N$). **[computed]**
- Stiffness in $L$ ($\lambda_L=-10^3$, $N$ non-polynomial): Hermite error $\approx h^4 g^{(4)}\varepsilon^2/6$, AM4 error $\approx h^4 g^{(4)}\varepsilon/4$; predicted ratio $\tfrac23\varepsilon = 1/75$, measured $1/70$. At fixed $\lambda$ the Hermite scheme shows order 2 in $h$ and AM4 order 3, because $\varepsilon$ grows as $h \to 0$; the crossover is $\varepsilon = 1$, so for every stiff step Hermite wins by the factor $\varepsilon$. **[computed]** This is the content of T1(c) and it must be stated this way, not as "order 4 uniformly".
- With exact numerators, the rational scheme reproduces the exact-$\varphi$ scheme to three digits in both tests. **[computed]**

**C3. Construction.** Given $E$ (degree 5) and the degree pattern that encodes the stiff decay rates ($P_4$, $EW_{n+1}^{(4)}$, $EW_n^{(3)}$, $EW_{n-1}^{(2)}$, $EW_d^{(3)}$), exactness on cubics for every $x$ leaves a one-parameter family; adding order 4 at $x=0$ makes it unique, and the unique solution is the documented set to $2\times10^{-6}$ (their rounding). One degree lower is infeasible. **[computed]**

**C4. Error function, denominators, stability, estimator.**
- Principal error on $u=t^4$: rational/exact ratio 0.993–1.009 for all $x \in [-10^4, 0]$. $E$ is accuracy-neutral. **[computed]**
- Restricted $E=(1-\gamma x)^5$, $\gamma \ge 0.25$: A-stable in $L$ ($\max|P/E(iy)| = 1.0000$), transient fit 100× worse ($2\times10^{-2}$–$2\times10^{-1}$), accuracy within 1.3–3× of exact. So pe_run-type denominators lose only transient fidelity. **[computed]** This explains the hot-bump failure of pe_run (a huge start transient) without any accuracy loss elsewhere.
- Two-parameter stability: for $z_L \in \{0,-0.1,\dots,-10^4\}$ real, A(90°) in $z_N$; max root modulus $1.000, 0.907, 0.482, 0.211, 0.056, \dots$ **[computed]**
- Embedded estimator weight $W_\omega(x) = \int_0^1 e^{x(1-s)}(s+1)s(s-1)^2\,ds$: equals $7/60$ at $x=0$ (recovering Enright's $7/1440$) and $-4/x^3$ asymptotically, matching the measured stiff error exactly. **[computed]**

**C5. Members of the same family.**
- One-step HEM (data $N_0,\dot N_0,N_1,\dot N_1$): at $x=0$ it is $u_1 = u_0 + \tfrac h2(N_0+N_1) + \tfrac{h^2}{12}(\dot N_0 - \dot N_1)$, the Obreshkov/Padé(2,2) method, A-stable, order 4; $p'(1)=h\dot N_1$ so it is SOSA; its rational numerators with the same $E$ are unique with pattern $(P_4, EW_1^{(4)}, EW_0^{(3)}, EW_{d0}^{(2)}, EW_{d1}^{(3)})$. **[computed]**
- Variable step (nodes $-\omega, 0, 1$, derivative at 1): the $x=0$ weights for $\omega = 1/2, 1, 2$ are $(-2/27, 1/2, 31/54, -1/9)$, $(-1/48, 5/12, 29/48, -1/8)$, $(-1/216, 3/8, 17/27, -5/36)$; SOSA holds for every $\omega$; the rational numerators are a scalar $21\times25$ solve per step ratio with the same $E$. **[computed]**

**C6. Nonlinear 1-D mirror, $u_t = (u^3u_x)_x + s$, $L$ rebuilt each step, Newton.** At $h|\lambda_{\max}| = 75, 38, 19, 9.4, 4.7$: Hermite $1.0\times10^{-5} \to 4.9\times10^{-10}$ (order → 3.8), AM4 $7.1\times10^{-5} \to 2.6\times10^{-9}$; Hermite is 5–7× more accurate at every step, and the rational realization matches it to three digits. **[computed]**

---

## 3. The method, stated as the paper should state it

**Definition (HEM$_2$).** For $u' = f(u)$, with $L_n$ the exact Jacobian of the stiff part at $u_n$ and $N(u) = f(u) - L_nu$:
$$u_{n+1} = e^{x}u_n + h\big[W_{n-1}(x)N_{n-1} + W_n(x)N_n + W_{n+1}(x)N(u_{n+1})\big] + h^2 W_d(x)\dot N(u_{n+1}),\quad x = hL_n,$$
with $W_\bullet$ the $\varphi$-combinations of the cubic Hermite basis (C1), $\dot N = (J - L_n)f$, and the history $N_{n-1}, N_n$ re-formed with $L_n$. **rHEM$_2$** replaces $e^x, W_\bullet$ by $P/E, EW_\bullet/E$ with the construction of C3.

**Theorem 1 (second-order stiff accuracy).** (a) For every VOC multistep method, the stiff limit is $-\sum_m h\,p^{(m)}(1)/x^{m+1}$. (b) HEM$_2$ reproduces the first two slow-manifold terms exactly for every $h$ and every history; a values-only method of any order reproduces the second term with defect $c\,h^3N^{(4)}/\lambda^2$. (c) On the Prothero–Robinson problem the global error is $C_1h^4 + C_2h^4\varepsilon^2$ for HEM$_2$ versus $C_1'h^4 + C_2'h^4\varepsilon$ for the order-4 Adams–Moulton analogue. (a),(b) are exact-arithmetic facts; (c) **[to prove]** by the error recursion $e_{n+1} = R(z)e_n + \delta_n$ with the stiff defect structure of C1; the numbers in C2 are the check.

**Theorem 2 (construction and decoupling).** Given $E$ with $E(0)=1$ and poles in $\mathrm{Re}>0$, and the decay-rate degree pattern, the numerators of rHEM$_2$ are uniquely determined by strict accuracy of order 4 plus order 4 at $x=0$ (BCT's strict accuracy transposed to two steps with Hermite data); the principal error function of rHEM$_2$ equals that of HEM$_2$ plus a term bounded by the rational mismatch acting only on the quartic remainder. **[computed; proof is linear algebra plus BCT Lemma 1]**

**Theorem 3 (two-parameter stability).** For every real $z_L \le 0$, rHEM$_2$ with the locked $E$ is A-stable in $z_N$, and the spectral radius decreases monotonically in $|z_L|$. **[computed on grids; proof: at $z_L=0$ it is Enright's A-stability (his Table 2); for $z_L<0$ the root-locus argument on the quadratic.]** Stability in $z_L$ off the real axis is A(88.8°) (numerics lane), which covers the nonsymmetry that $\kappa'$ introduces.

**Proposition 4 (maximality at $x=0$).** By Daniel–Moore (Wanner–Hairer–Nørsett 1978), an A-stable linear multistep method with two derivatives has order $\le 4$, for any number of steps; at $x=0$ HEM$_2$ attains it. The bound concerns the constant-coefficient limit only; stability for $x\neq0$ is Theorem D. Adding $\dot N_n$ to raise the order to 5 forfeits A-stability, which is why Thenery Manikantan–Schütz's two-step member is A($\alpha$). We use $\dot N_n$ for the estimator instead (Prop. 5).

**Proposition 5 (embedded estimator).** $\dot N_n$ costs one application of $L_n$: the tangent $(Jf)_n$ was evaluated in the last residual of the previous step and is reused; only $L_nf_n$ changes when $L$ is re-formed. The quartic Hermite–Birkhoff interpolant through the same data plus $\dot N_n$ differs from the cubic by $\alpha\,\omega_3(s)$, $\omega_3 = (s+1)s(s-1)^2$, $\alpha = h\dot N_n - p_3'(0)$, and the leading local error of the step is exactly $h\,W_\omega(x)\,\alpha$, with $W_\omega$ as in C4. At $x=0$ this is the current $(7/1440)h\,D_4$ estimator; for $x\ne0$ it carries the correct $x$-dependence, decaying like $4/x^3$ on stiff modes. Realisation: $W_\omega = EW_\omega/E$ with $EW_\omega$ from the same strict-accuracy machinery, applied to one vector, i.e. one partial-fraction solve per step (or the polynomial-numerator approximation when a bound suffices). **[computed; derivation is three lines]**

**Proposition 6 (self-starting).** HEM-S (the two-point Hermite one-step method of C5; not the $k=1$ family member) has the same $E$, is A-stable, order 4 and SOSA; one HEM-S step from $u_0$ supplies $(u_1, N_1, \dot N_1)$ and HEM$_2$ starts at full $\Delta t$. The ramp, its Taylor history and the predicted $(1/96)h_r^3\ddot N$ start defect disappear. Cost: one implicit solve of the same structure, $\dot N_0$ by one JVP.

**Proposition 7 (variable step).** For step ratio $\omega$, the Hermite basis on $(-\omega,0,1,1')$ gives weights $W_\bullet(x,\omega)$; strict accuracy fixes the rational numerators per $\omega$; SOSA holds for every $\omega$; with Prop. 5 this gives standard step control. **[computed for the weights; implementation is the scalar solve per step]**

**Proposition 8 (discrete conservation).** If $\mathbf 1^{\!\top}L = 0$ (true structurally for the energy-row divergence) and $\mathbf 1^{\!\top}f = 0$ (no sources), then $\mathbf 1^{\!\top}N = 0$ and $\mathbf 1^{\!\top}r(hL)v = \mathbf 1^{\!\top}v$ for every rational $r$, so rHEM$_2$ conserves mass, momentum and total energy up to the solver tolerance (exactly with exact solves), $\dot N$ term included. **[one-line proof; to check that the Kirchhoff/energy-row form keeps $\mathbf 1^{\!\top}L=0$]**

**Section (Kirchhoff form).** For $\kappa=\kappa_0T^n$, $\nabla\cdot(\kappa\nabla T) = \nabla^2\Phi$, $\Phi = \kappa_0T^{n+1}/(n+1)$: $L$ built in $\Phi$ is exact in the flux and nonlinear only through the diagonal capacity; cite Dallerit–Tokman–Joseph 2022 for the transformed variable with EPIRK. Optional for paper 1, but it attacks the $\kappa'$-driven part of the order loss at fronts and costs one diagonal change.

---

## 4. What changes in the locked scheme

| Item | Change | Why | Who |
|---|---|---|---|
| $E$ and numerators | **Keep $E$**; regenerate numerators in double precision from C3 (the 6-digit values cost $5\times10^{-6}$ relative exactness, visible as an error floor in C2) | accuracy is $E$-independent; refit gains $\le1.3\times$ on the transient | numerics lane, one script |
| A-stability in $L$ | Only if the measured spectrum of $\Delta tL$ (with $\kappa'$) leaves the 88.8° wedge; then add $|P/E(iy)|\le1$ to the Remez fit | cost of the constraint is small | numerics lane (already queued) |
| Error estimate | Replace $(7/1440)h D_4$ by Prop. 5 | consistent for all $x$; fixes E1's tolerance on stiff modes; frees $N_{n-2}$ | Type-A change, no accuracy impact |
| Start | Replace the ramp by one HEM$_1$ step | removes the start defect floor; one solve | scheme change but same family |
| Step control | Prop. 7 + Prop. 5, later | needed for the paper's adaptivity claim; not for the lock | after the lock |
| $L$ | Kirchhoff form, optional | reduces order loss at fronts | after a 1-D check |
| Everything else | unchanged | | |

The denominator ruling (pe_run vs pe_pfloor) is now a cost-vs-transient decision, not an accuracy one: pe_run is A-stable and within 1.3–3× in accuracy, with real solves only; pe_pfloor damps transients 100× better. If the hot bump's start transient is the only place pe_run fails, HEM$_1$ as the start may remove that failure and make pe_run viable everywhere. That is a cheap experiment worth queueing.

---

## 5. Specs to hand to the lanes

1. **Numerics lane.** (a) Regenerate double-precision numerators from the locked $E$ with `c3_strict.solve_numerators_full`; (b) same for HEM-S (`c5`, pattern (4,4,3,2,3)); (c) compute $EW_\omega$ for the estimator by the same linear algebra (exactness of $hW_\omega\alpha$ on the quartic remainder; I can supply the system); (d) verify Theorem 3 on the full two-parameter grid including complex $z_L$ within the 88.8° wedge; (e) the restricted-denominator sweep $\gamma \in [0.25, 0.4]$ with the Remez-fitted $P$ for pe_run, reporting max$|P/E|$ on the negative and imaginary axes.
2. **Scheme lane.** HEM-S start in the code (one implicit solve, same chord operator with $W_{d1}$ in place of $W_d$ and the extra $\dot N_0$ term on the right); the embedded estimator; rerun the hot bump at 200–1000 with pe_run + HEM-S start.
3. **Analysis (me).** Theorem 1(c) proof on the PR model; Theorem 3 root-locus proof; the semilinear convergence theorem statement in the Hochbruck–Ostermann framework with the implicit term; the Dallerit–Tokman comparison once the paper is readable.

---

## 6. Paper 1 outline and claim map

1. Introduction: stiff conduction in compressible flow; exponential methods are explicit in $N$; implicit second-derivative multistep methods are constant-coefficient; the gap is the combination, and the property it buys (SOSA).
2. HEM$_2$: derivation (Hermite variation of constants); the $x=0$ limit is Enright's method; Prop. 4 (why order 4).
3. Theorem 1 with the PR analysis and the C2 figures.
4. rHEM$_2$: Theorem 2, the degree pattern, the decoupling result, denominators (complex vs restricted) as a stability/cost choice.
5. Theorem 3 and the stability region figures.
6. Props. 5–8: estimator, start, variable step, conservation.
7. Realisation in JAX-Fluids: heat-only $L$ with $\kappa'$ (and Kirchhoff), JVP for $\dot N$, Newton–chord + GCRO, partial-fraction solves.
8. Experiments: 1-D mirror (C6 extended), then the 3-D cases with the comparator set (RK3, IMEX-ARK, RKL2 split, exponential Rosenbrock, ESDIRK-JFNK), work–precision.
9. Limitations: order reduction at fronts (honest, with the $\varepsilon^2$ bound), WENO residuals, limiter switching.

Claims that survive: the family, SOSA and its PR theorem, the decoupled construction, A-stability in $z_N$ for all $z_L$, the estimator, the self-start, conservation, the application and benchmark. Claims to avoid: "new class", "exponential integrator" unqualified, "A-stable" in $L$ (say A(88.8°) unless refit), "order 4 uniformly in stiffness", "minimax" unqualified, "15× from optimal" (withdrawn: constrained optimum $1.13\times10^{-4}$).

---

## 7. Open items and risks

- **Dallerit–Tokman 2025 full text.** If their $\varphi$-order conditions include derivative data at the new level, Theorem 1(b) shrinks to "first implicit/rational realisation". Highest priority read.
- **Theorem 1(c) in the semilinear nonlinear setting** needs the Hochbruck–Ostermann machinery with an implicit term; the PR theorem is what paper 1 can safely prove.
- **$\kappa'$ and the spectrum of $L$.** Measure it on the heaters before any A-stability statement.
- **The strong heater at first order.** Not explained by anything here; it is upstream of all of this (solver acceptance or limiter), and the queued factor ladder is the right test. If it persists with the new estimator and HEM-S start, the diagnosis moves to the chord/stop rule.
- **Conservation with the energy-row $L$.** Check $\mathbf 1^{\!\top}L=0$ holds for the discrete operator actually built (it should, as a divergence of face fluxes).

---
---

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
| 13 | One-step HEM-S start: Padé(2,2) at $x=0$, SOSA, unique numerators with same $E$ | verified | c5 |
| 14 | Variable-step weights for any ratio, SOSA for every ratio | verified for the weights | c5 |
| 15 | Exact conservation | one-line proof; discrete check pending | — |
| 16 | Daniel–Moore: order 4 maximal for A-stable two-derivative methods | literature (Wanner–Hairer–Nørsett 1978) | — |
| 17 | Factored chord preconditioner | proposal, untested | — |
| 18 | Kirchhoff-form $L$ | optional spatial choice; no evidence it matters for the integrator | c8 (iii) |

Items 4 and 5 are the two proofs the paper needs; everything else is either done or a lane task.

## II.5 Revised lane specs (supersede §5)

- **Numerics lane:** (a)–(e) of §5 unchanged; add (f) the estimator numerator $EW_\omega$ by the closed form above and a check of $W_\omega$ against the exact integral; (g) the $k=3$ member's numerators with the same $E$ (strict accuracy of order 5, pattern to be found as in c5), to have HEM$_3$ available as an option.
- **Scheme lane:** HEM-S start; the estimator (bound form first, rational form second); rerun the hot bump with pe_run + HEM-S; then the strong-heater ladder with the new estimator to test the E1-tolerance mechanism of F5.
- **Solver lane:** P9 prototype on the Taylor–Green 64³ case at 100–200×, counting inner iterations against the current chord.
- **Analysis (me):** the PR proof (claim 4), the root-locus proof (claim 5), and the semilinear convergence statement.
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

# The HEM scheme, v1 (15 October 2026)

**Rational Hermite exponential multistep (rHEM₂) for compressible Navier–Stokes with stiff nonlinear conduction.**

Every item carries two tags.
- Version 1.2 (15 Oct, 16:45): Theorem D‴ (cubic sum-stable for every complex $z_L$ in the closed half-plane, proved); numerics-lane mismatches applied; HEM$_3$ stated with its degree pattern.
- Version 1.1 (15 Oct, 16:20): sum-stability proof for real $z_L$, cubic family in closed form, feasibility lemma, lane review applied.
- Change tag against the locked scheme of 14 October (the document you sent): **[UNCHANGED]**, **[CHANGED]**, **[NEW]**, **[OPTIONAL]** (available, off by default for the lock).
- Novelty tag against the literature, as established by the novelty check and today's calculations: **[K]** known element, cite; **[K→N]** known element whose use, combination or property here is new; **[N]** not found in the literature.

Coefficients are from `hem_coefficients.py` (double precision, regenerated from $E$ by the strict-accuracy construction). Numbered claims (C1–C20) refer to the claims ledger in the plan.

---

## 0. The scheme in one paragraph

Given $u' = f(u)$, build $L_n$ = exact Jacobian of the conduction term at $u_n$ and $N(u) = f(u) - L_nu$. Advance by the variation-of-constants formula in which $N$ is replaced by its cubic Hermite interpolant through $N_{n-1}, N_n, N(u_{n+1})$ and $\dot N(u_{n+1})$; realise the matrix functions of $x = \Delta tL_n$ by rational functions sharing one denominator $E(x)$, with numerators fixed uniquely by exactness on cubic solutions for every $x$ and order 4 at $x=0$; solve the implicit step by Newton–chord with GCRO and a partial-fraction heat preconditioner. Start with one step of the one-step member HEM-S; predict with the explicit Hermite predictor; estimate the local error with the embedded Hermite–Birkhoff estimator; accept by the existing stop rule with that estimate. The step formula, the splitting, the space discretisation and the Newton–Krylov core are those of the locked scheme. What is new is the derivation, four components (start, predictor, estimator, variable step), the option of a degree-3 denominator, and the properties that are now proved or verified.

---

## 1. Problem and space discretisation **[UNCHANGED] [K]**

$\partial_t u = f(u)$, $u = (\rho, \rho\mathbf v, E)$, JAX-Fluids finite volumes on periodic boxes:
$f = -\nabla\!\cdot F_{\rm conv}(\text{HLLC, Einfeldt speeds}) + \nabla\!\cdot F_{\rm visc} + \nabla\!\cdot(\kappa_0T^3\nabla T)\ (+\text{heater source})$; ideal gas, $\mu = 10^{-6}$, float64, deterministic GPU reductions. Reconstruction: linear upwind-5 (weights $1/10, 6/10, 3/10$) on characteristic primitives; fourth-order central dissipative fluxes; JAX-Fluids positivity limiters on. (WENO5-Z with frozen weights for the shock family is the pending fix, not part of this document.)

## 2. Splitting **[UNCHANGED] [K→N]**

- $L_n$: exact Jacobian of the conduction term alone at $u_n$, energy row, $\kappa'$ included; rebuilt every step. No acoustics in $L$.
- $N(u) = f(u) - L_nu$; $\dot N(u) = J(u)f(u) - L_nf(u)$, with $J(u)f(u)$ one exact forward-mode tangent (`jax.jvp`).
- History: $N_{n-1}, N_n$ re-formed every step with the current $L_n$ (Hochbruck–Ostermann's linearised-Adams device **[K]**). The tangent $(Jf)_n$ from the previous step's final residual is **stored** and reused; re-forming $\dot N_n$ costs one application of $L_n$ **[NEW bookkeeping]**.
- Property (verified, C9): the order of the scheme does not depend on the choice of $L$ (W-property); $L$ buys transient damping, not accuracy (at most $2.5\times$ on the mirror, c8). Whether it also buys solvability (fewer Newton–Krylov iterations at $|x|\sim10^3$) is open until the multigrid-preconditioner run reports iteration counts. **[K→N]** (the W-principle is Steihaug–Wolfbrandt's; its verification for this scheme is new.)
- Optional **[OPTIONAL] [K]**: Kirchhoff form, $L$ built in $\Phi = \kappa_0T^4/4$ (Dallerit–Tokman–Joseph use the transformed variable with EPIRK). No evidence it changes the integrator's error (C8); spatial choice.

## 3. The step

### 3.1 Derivation **[NEW framing] [N]**

Exact: $u(t_{n+1}) = e^{x}u_n + h\int_0^1 e^{x(1-s)}N(t_n+sh)\,ds$. Replace $N$ by the cubic Hermite interpolant $p(s)$ with $p(-1)=N_{n-1}$, $p(0)=N_n$, $p(1)=N_{n+1}$, $p'(1)=h\dot N_{n+1}$. With $\varphi_0 = e^x$, $\varphi_{k+1}(x) = (\varphi_k(x) - 1/k!)/x$, the exact weights are
$$W_{n-1} = -\tfrac14\varphi_2 + \varphi_3 - \tfrac32\varphi_4,\quad W_n = \varphi_1 - \varphi_2 - 2\varphi_3 + 6\varphi_4,\quad W_{n+1} = \tfrac54\varphi_2 + \varphi_3 - \tfrac92\varphi_4,\quad W_d = -\tfrac12\varphi_2 + 3\varphi_4,$$
and the step is
$$u_{n+1} - hW_{n+1}(x)N(u_{n+1}) - h^2W_d(x)\dot N(u_{n+1}) = e^xu_n + hW_n(x)N_n + hW_{n-1}(x)N_{n-1}.\qquad(\text{HEM}_2)$$
At $x=0$: $W = (-\tfrac1{48}, \tfrac5{12}, \tfrac{29}{48}, -\tfrac18)$, Enright's two-step second-derivative method (1974, Table 1, $k=2$) **[K]**. The $k$-step version reproduces Enright's table for $k=1..4$ (C-F); HEM$_2$ is the $k=2$ member.

### 3.2 Rational realisation **[UNCHANGED formula; CHANGED coefficients] [K→N]**

$e^x, W_\bullet \to P/E,\ EW_\bullet/E$:
$$E(x)u_{n+1} - \Delta t\,EW_{n+1}(x)N(u_{n+1}) - \Delta t^2EW_d(x)\dot N(u_{n+1}) = P(x)u_n + \Delta t\,EW_n(x)N_n + \Delta t\,EW_{n-1}(x)N_{n-1}.$$
**Construction (C6, proved for the given $E$):** given $E$ with $E(0)=1$ and poles in $\mathrm{Re}>0$, and the degree pattern that encodes the stiff decay ($P/E, W_{n+1}\sim1/x$; $W_n, W_d\sim1/x^2$; $W_{n-1}\sim1/x^3$), the numerators are **uniquely** determined by (i) exactness on every cubic-in-time solution for every $x$ (Brenner–Crouzeix–Thomée strict accuracy of order 4 **[K]**, transposed to two steps with Hermite data **[N]**) and (ii) exactness on $t^4$ at $x=0$. Shared complex-pole denominators and partial fractions are Schmelzer–Trefethen's device **[K]**; the uniqueness and the decoupling below are new **[N]**.

**Decoupling (C7, verified):** the principal error function of the rational scheme equals the exact scheme's within 1% (degree 5) or 13% (degree 3) for all $x\in[-10^4,0]$. $E$ controls transient damping, stability and solver cost only.

**Default denominator, degree 5 (pe_pfloor), [UNCHANGED $E$; numerators now double precision]**

| polynomial | ascending coefficients |
|---|---|
| $E$ | 1, −0.70061, 0.232401, −0.047439, 0.0063571, −0.00047864 |
| $P$ | 1, 0.29939, 0.031791, 0.001323666667, 1.693333333e-05 |
| $EW_{n+1}$ | 0.6041666667, −0.2106335133, 0.04578492667, −0.0063571, 0.00047864 |
| $EW_n$ | 0.4166666667, 0.007876906667, 0.003221293333, 1.693333333e-05 |
| $EW_{n-1}$ | −0.02083333333, 0.002146606667, −0.0002435533333 |
| $EW_d$ | −0.125, 0.02914178667, −0.004929646667, 0.00047864 |
| $EW_\omega$ (estimator) | 0.1158576267, −0.01552308, 0.001931493333 (full-precision $E$: 0.115855, −0.0155229, 0.00193190; $EW_\omega(0)=\tfrac7{60}+24c_5$) |

Poles $4.157$; $3.450\pm2.505i$; $1.113\pm5.139i$ → 1 real + 2 complex factor solves. $\sup_{[-2000,0]}|P/E-e^x| = 1.47\times10^{-4}$; $P/E\to0$ like $-0.036/x$; A(88.8°)-stable in $x$; sum-stable (§7) on the real $z_L$ axis (proved) and for complex $z_L$ with $|\arg(-z_L)|\le74.88°$ (lane certificate), critical angle $78.8°$ at $|z_L|\approx4.2$. **Caution on the tables:** this table, the estimator row and the HEM-S table were generated from the 6-digit $E$ above, which is off the production $E$ by $1.4\times10^{-6}$; the production numerators are already exact (regenerating from the full-precision $E$ reproduces them to $10^{-16}$), so the scheme lane keeps its own and regenerates anything new with `two_step(E_full)`. The documented 6-digit *numerators* (not $E$) were the source of the $5\times10^{-6}$ floor in the linear tests.

**Alternative denominator, degree 3 [NEW] [N]** — the cubic family (SUM_STABILITY_PROOF.md §4–5)

The cubic denominators that admit a strictly accurate order-4 realisation form the line $E_e = 1-\tfrac x2+\tfrac{x^2}{12}+e\,x(x^2-4x+6) = \lambda Q_{2,2}+(1-\lambda)Q_{1,3}$, $\lambda = 1+24e$ (through the Padé(2,2) and Padé(1,3) denominators); all numerators are affine in $e$ and exact:

| polynomial | closed form | at $e=-\tfrac1{32}$ (recommended) | lane's point $e=-0.0327613$ |
|---|---|---|---|
| $E$ | $1,\ 6e-\tfrac12,\ \tfrac1{12}-4e,\ e$ | $1, -\tfrac{11}{16}, \tfrac5{24}, -\tfrac1{32}$ | 1, −0.6965676083, 0.2143784056, −0.03276126806 |
| $P$ | $1,\ \tfrac12+6e,\ \tfrac1{12}+2e$ | $1, \tfrac5{16}, \tfrac1{48}$ | 1, 0.3034323917, 0.01781079722 |
| $EW_{n+1}$ | $\tfrac{29}{48},\ -(\tfrac1{12}-4e),\ -e$ | $\tfrac{29}{48}, -\tfrac5{24}, \tfrac1{32}$ | 0.6041666667, −0.2143784056, 0.03276126806 |
| $EW_n$ | $\tfrac5{12},\ \tfrac1{12}+2e$ | $\tfrac5{12}, \tfrac1{48}$ | 0.4166666667, 0.01781079722 |
| $EW_{n-1}$ | $-\tfrac1{48}$ | $-\tfrac1{48}$ | −0.02083333333 |
| $EW_d$ | $-\tfrac18,\ -e$ | $-\tfrac18, \tfrac1{32}$ | −0.125, 0.03276126806 |
| $EW_\omega$ | $\tfrac1{12}-2e$ | $\tfrac7{48}$ | 0.1488558694 |

Properties of the family, proved: A-stable in $x$ for every $e<0$ with $|E(iy)|^2-|P(iy)|^2 = e^2y^6$ exactly, all poles in $\mathrm{Re}\,x>0$, stiff decay $P/E\sim(2+\tfrac1{12e})/x$ ($=-\tfrac2{3x}$ at $e=-\tfrac1{32}$); **sum-stable on the real $z_L$ axis iff $e\le-\tfrac1{48}$** ($\lambda\le\tfrac12$; $Q_{2,3}$ at $e=-1/60$ is *not* admissible; necessity is rigorous for $e\le-\tfrac1{96}$); and at $e=-\tfrac1{32}$ **sum-stable for every complex $z_L$ in the closed left half-plane — proved** (Theorem D‴, SUM_STABILITY_PROOF.md §4b: the cubic's locus coefficients are affine in $z_L$, which turns the question into a positive-real-function statement decided by one exact quartic discriminant; the certificate also passes at the lane's point, $-\tfrac1{24}$, $-\tfrac1{16}$, $-\tfrac18$). Accuracy price besides the transient fit: the cubic's stiff-part error constant is larger than the exact-weights one by $1.25\times$ at $x=0$ ($EW_\omega(0)=\tfrac7{48}$ vs $\tfrac7{60}$) and $1.167\times$ at $-\infty$; the 1% decoupling holds for degree 5 only. Recommended point $e=-\tfrac1{32}$: poles $2.886$; $1.890\pm2.741i$ → **1 real + 1 complex factor solve per step (3 instead of 5)**; transient fit $\sup_{[-2000,0]}|P/E-e^x| = 9.9\times10^{-3}$, the minimum on the line (lane's point $1.19\times10^{-2}$); same acoustic damping as degree 5 (set by $x=0$). The transient fit ($67\times$ worse than degree 5) is the only price. Status: candidate pending the hot-bump test (§10). Degree 3 is the minimal degree (feasibility lemma: degree 2 is impossible; every degree-5 $E$ is feasible; degree 4 needs one linear condition $[E(D)t^4](1)=0$). `hem_coefficients.deg3_family(e)`.

### 3.3 Variable step **[NEW capability] [N]**

For a step ratio $\omega = h_{n-1}/h_n$ the interpolant uses nodes $(-\omega, 0, 1, 1')$; the exact $x=0$ weights for $\omega = \tfrac12, 1, 2$ are $(-\tfrac2{27}, \tfrac12, \tfrac{31}{54}, -\tfrac19)$, $(-\tfrac1{48}, \tfrac5{12}, \tfrac{29}{48}, -\tfrac18)$, $(-\tfrac1{216}, \tfrac38, \tfrac{17}{27}, -\tfrac5{36})$; the rational numerators are the same $21\times25$ scalar solve per $\omega$ with the same $E$ (`two_step(E, omega)`). Second-order stiff accuracy holds for every $\omega$. Validated: after a $4\times$ jump the proper weights reproduce the constant-step error; for $|x|\ge1$ the history spacing stops mattering (stiff-limit history independence). Off at constant step.

---

## 4. One step (numbered as in the base document)

**1. $L$ and history [UNCHANGED].** Build $L_n$ at $u_n$; re-form $N_n, N_{n-1}$; form $\dot N_n = (Jf)_n^{\rm stored} - L_nf_n$ **[NEW: reuse of the stored tangent]**.

**2. Predictor [CHANGED] [N].** Explicit Hermite predictor replaces SBDF2:
$N^P = N_{n-1} + 2h\dot N_n$, $h\dot N^P = 2N_{n-1} - 2N_n + 3h\dot N_n$ (quadratic Hermite extrapolation of $N$),
$u^P = E^{-1}\big[F + hEW_{n+1}N^P + h^2EW_d\dot N^P\big]$ with $F$ from item 3. Cost: one partial-fraction application; no FGMRES(10)+CG solve. On the 1-D nonlinear mirror the initial residual is 3.5–15× smaller than SBDF2's and the pass count drops by 0.3–0.7 per step (C19). Hot bump: compare with $u^0 = u_n$ before switching.

**3. Right side [UNCHANGED].** $F = Pu_n + \Delta tEW_nN_n + \Delta tEW_{n-1}N_{n-1}$.

**4. Heat-block preconditioner (temperature form) [UNCHANGED structure; CHANGED count if degree 3] [K].** One factor per pole of $E$ (real pole first, then each complex pair as one complex solve plus partial fractions); each factor: frozen-$\kappa$ Jacobi-CG to $10^{-3}$, maxit 3000, one exact-$L$ Richardson correction; $\rho, m$ rows identity, $\delta E = e_T + M_E^{-1}(r_E - e_T)$, $e_T = u\cdot\delta m - \tfrac12|u|^2\delta\rho + c_vT\delta\rho$. With the degree-3 $E$: 3 factors. **[OPTIONAL]** multigrid/Chebyshev factor solves (Type A; lane build in progress).

**5. Pass 0 [UNCHANGED].** True residual $G^0$, cost 1 $f$ + 1 tangent; scheme norm scaled by $s_i = \max|u_{n,i}|$.

**6. Newton–chord [UNCHANGED] [K].** At most 10 passes; $A\delta = G$ by GCRO(10); inner tolerance $3\cdot10^{-2}$ heaters/hot bump, $3\cdot10^{-3}$ elsewhere; inner cap 100 new vectors per pass; kept space reused across passes, fresh each step; chord operator $Av = Ev - \Delta tEW_{n+1}(J_A - L)v - \Delta t^2EW_d(J_A - L)J_Av$ (2 tangents per Krylov vector); chord point $u_n$ on heater/smooth families, rebuilt every pass on cloud/blast. **[OPTIONAL] [N]** factored-chord preconditioner: at $x=0$, $E - zEW_{n+1} - z^2EW_d = (1-\alpha z)(1-\beta z)$, $\alpha,\beta = 0.3021\pm0.1836i$; precondition the acoustic/convective part by one complex first-order shifted solve (untested; target: Taylor–Green inner iterations at 120–200×).

**7. Stop rule [CHANGED only in $e_{\rm est}$].** Tested in order: divergence guard ($g > 10g_0$ or non-finite → fail); E1: accept if $\rho d/(1-\rho) \le 0.1\,e_{\rm est}$ ($\rho<0.9$, ≥2 updates); guard: E1 refused unless $g\le10^{-3}g_0$ ($10^{-2}$ cloud/blast); fail-safe $g\le10^{-6}g_0$; floor after 2 consecutive non-contracting passes, accept once $g\le10\cdot$floor if floor $\le10^{-3}g_0$, else fail; pass cap 10. **Error estimate [CHANGED] [N]:**
$$\alpha = \Delta t\dot N_n + \tfrac14N_{n-1} + N_n - \tfrac54N_{n+1} + \tfrac12\Delta t\dot N_{n+1},\qquad e_{\rm est} = \Delta t\,\big\lVert E^{-1}EW_\omega\,\alpha\big\rVert\ \ (\text{rational form}),\quad e_{\rm est}\le EW_\omega(0)\,\Delta t\lVert\alpha\rVert\ \ (\text{bound form, no solve}).$$
This is the leading local error for every $x$ (embedded quartic Hermite–Birkhoff interpolant; weight $W_\omega = \int_0^1e^{x(1-s)}(s+1)s(s-1)^2ds$, equal to $7/60$ at 0 and $-4/x^3$ asymptotically; the rational $EW_\omega$ is within 1% of it). The base estimator $(7/1440)\Delta tD_4$ is its $x=0$ value, constant in $x$, and overestimates the error on heat-stiff modes by $\sim|x|^3/35$; it also needs $N_{n-2}$, which the new one does not. Bound form first (cost 0), rational form second (one preconditioner application).

**8. Accept or fail [UNCHANGED].** No retry at fixed step. **[OPTIONAL]** step control with the estimator and §3.3 (standard PI control on $e_{\rm est}$), off for the lock.

---

## 5. Start **[CHANGED] [N]**

The ramp ($h_r, h_r, 2h_r, \dots, \Delta t/2$ with Taylor history) is replaced by **one step of HEM-S**, the two-point Hermite one-step member: data $N_0, \dot N_0, N_1, \dot N_1$; exact weights $W_0 = \varphi_1 - 6\varphi_3 + 12\varphi_4$, $W_{d0} = \varphi_2 - 4\varphi_3 + 6\varphi_4$, $W_1 = 6\varphi_3 - 12\varphi_4$, $W_{d1} = -2\varphi_3 + 6\varphi_4$; at $x=0$ it is $u_1 = u_0 + \tfrac h2(N_0+N_1) + \tfrac{h^2}{12}(\dot N_0 - \dot N_1)$ (Obreshkov/Padé(2,2), A-stable, order 4 **[K]**); it is second-order stiff accurate; its rational numerators with the same $E$ are unique (pattern $(4,4,3,2,3)$):

| | ascending coefficients (degree-5 $E$) |
|---|---|
| $EW_1$ | 0.5, −0.19990048, 0.04456716, −0.0063571, 0.00047864 |
| $EW_0$ | 0.5, −0.00070952, 0.004195506667, 1.693333333e-05 |
| $EW_{d0}$ | 0.08333333333, −0.008586426667, 0.0009742133333 |
| $EW_{d1}$ | −0.08333333333, 0.02484857333, −0.00444254, 0.00047864 |

($P$ as in §3.2; solvable for the degree-3 $E$ too.) One implicit solve of the same structure at the full $\Delta t$ (chord operator with $EW_1, EW_{d1}$ in place of $EW_{n+1}, EW_d$; $\dot N_0$ by one tangent), then HEM$_2$ from step 2 with $(u_0,N_0),(u_1,N_1,\dot N_1)$. Removes the ramp's predicted $(1/96)h_r^3\ddot N$ floor and the "step-1 form" of the estimator.

---

## 6. Cost per step

- $n_f = n_p + 1$ **[UNCHANGED]**; $n_{\rm tan} = (n_p + 1) + 2n_K$ **[UNCHANGED]**, with $n_p$ expected to fall by 0.3–0.7 from the predictor.
- Predictor: one partial-fraction application instead of FGMRES(10)+CG **[CHANGED]**.
- Heat block: 5 factor solves per application (degree 5) or 3 (degree 3) **[CHANGED if degree 3]**.
- Estimator: 0 (bound form) or one partial-fraction application (rational form) **[CHANGED]**.
- Start: one implicit solve instead of $K+1$ ramp steps **[CHANGED]**.

---

## 7. Properties (status as of 15 Oct)

| Property | Statement | Status | Tag |
|---|---|---|---|
| Stiff-limit expansion | $u_{n+1}\to-\sum_mh\,p^{(m)}(1)/x^{m+1}$; the $m$-th slow-manifold term is exact iff $p^{(m)}(1)=h^mN^{(m)}$ | proved (exact) | [N] |
| Second-order stiff accuracy | HEM reproduces $-L^{-1}N - L^{-2}\dot N$ exactly for every $h$ and history (defects $\delta_0=\delta_1=0$, $\delta_2 = h^2N^{(4)}/(6\lambda^3)$, $\delta_m := $ computed $-$ exact $m$-th term); values-only order-4 methods have $\delta_1 = h^3N^{(4)}/(4\lambda^2)$ | proved (exact); rational version proved by the lane incl. the $P/E$ tail | [N] |
| Prothero–Robinson error | stiffness in $L$: $\tfrac16h^4|g^{(4)}|\varepsilon^2$ vs $\tfrac14h^4|g^{(4)}|\varepsilon$ (Adams–Moulton 4); stiffness in $N$: $\tfrac7{180}h^5|g^{(5)}|\varepsilon^2$, with order ≥3 values-only methods unstable | proved (exact-$\varphi$); constants confirmed 0.81–1.05; rational: numerical | [N] |
| Sum-stability | stable for all $z_N$ with $\mathrm{Re}(z_L+z_N)\le0$: the $L/N$ split loses nothing; the region strictly contains that half-plane (locus leaves the origin at 4th order with coefficient $\propto\rho_4=-xEW_\omega>0$) | **proved for real $z_L\le0$** (both denominators; SUM_STABILITY_PROOF.md: three identities + ten positive polynomials); complex $z_L$: locked $E$ to $74.88°$ (lane certificate; critical angle $78.8°$), **cubic $e=-\tfrac1{32}$: proved for the whole closed half-plane** (Theorem D‴) | [N] |
| Acoustic modes at $z_L=0$ | $|\zeta|\ge0.9995$ for $y\le1$; $0.667$ at 5, $0.091$ at 50 (BDF2: 0.933 at 1) | computed | [K→N] |
| Construction uniqueness | numerators unique given $E$; feasibility lemma (with the stiff-decay pattern $P,EW_{n+1}$: $d-1$; $EW_n,EW_d$: $d-2$; history: $d-3$): $E$ of degree $d$ admits a realisation iff $E(x)e^x$ has no Taylor terms of orders $d..4$ (every degree-5 $E$; a 3-dim family at degree 4; the line at degree 3). For HEM$_3$ the minimal degree is pattern-dependent (3 with this pattern, unique $E=Q_{2,3}$; 4 if the oldest weight is forced to decay like $x^{-4}$), and HEM$_3$ is A($87.88°$) in $z_N$ at $z_L=0$ (Enright $k=3$, Daniel–Moore), never A-stable | proved (exact rank / left null space) | [N] |
| Decoupling | accuracy independent of $E$ to 1% (deg 5) / 13% (deg 3) | verified | [N] |
| Minimal stable degree | 3 | verified by unrestricted search | [N] |
| Family | $k$-step members' $x=0$ limits are Enright's table ($k\le4$) | proved (exact) | [K→N] |
| W-property | order unchanged for $L=J, \tfrac12J, 0$ on the mirror | verified | [K→N] |
| Nonlinear mirror | 5–7× more accurate than exponential Adams–Moulton 4 at 2–40× the explicit limit; rational = exact to 3 digits | verified | [N] |
| Estimator | leading local error for every $x$; reduces to $7/1440$ at 0 | derived + verified | [N] |
| Conservation | mass, momentum, energy to solver tolerance when $\mathbf 1^{\!\top}L=0$, $\mathbf 1^{\!\top}f=0$ | one-line | [K] |
| Maximality at $x=0$ | order 4 is the Daniel–Moore bound for A-stable two-derivative methods | literature | [K] |

---

## 8. Differences from the base scheme, in one table

| Item | Base (14 Oct) | v1 (15 Oct) |
|---|---|---|
| Name / derivation | "implicit-slope scheme", weights "polynomial-exact" | HEM$_2$: Hermite variation of constants; rational realisation by strict accuracy |
| Coefficients | 6-digit table | double precision from $E$ (`hem_coefficients.py`); same $E$ |
| Denominator | degree 5 only | degree 5 default; degree 3 candidate (3 solves) |
| Predictor | SBDF2 with exact $L$, FGMRES(10)+CG; $u_n$ on the hot bump | explicit Hermite predictor, one partial-fraction application |
| Error estimate | $(7/1440)\Delta tD_4$, needs $N_{n-2}$, constant in $x$ | embedded estimator $\Delta t\lVert E^{-1}EW_\omega\alpha\rVert$, $x$-dependent, two-step memory |
| Start | ramp $h_r,\dots,\Delta t/2$ with Taylor history | one HEM-S step at full $\Delta t$ |
| Variable step | none | weights for any ratio; step control optional |
| History bookkeeping | $\dot N$ only at $t_{n+1}$ | stored tangent $(Jf)_n$ reused for predictor and estimator |
| Stop rule, Newton–chord, GCRO, chord operator, preconditioner structure, splitting, space, limiters | — | unchanged |
| Optional, untested | — | factored-chord preconditioner; Kirchhoff $L$; multigrid factors |

## 9. Where the novelty is, explicitly

1. **The method as a class member with a derivation:** Hermite data at the new level inside variation-of-constants multistep weights that are matrix functions of a partial operator, implicit in $N$. Exponential multistep methods (Nørsett, Cox–Matthews, Hochbruck–Ostermann, Dallerit–Tokman) are explicit in $N$ and use values only; constant-coefficient second-derivative multistep methods (Enright; Cash; Thenery Manikantan–Schütz) have no operator dependence; matrix-coefficient multistep methods (Lambert–Sigurdsson; Sarkany–Liniger) have no derivative term. **[N]**
2. **Second-order stiff accuracy** and the stiff-limit theorem behind it, with the Prothero–Robinson consequence ($\varepsilon^2$ vs $\varepsilon$). **[N]**
3. **Sum-stability:** the split into an exponential part in $L$ and an implicit Hermite part in $N$ loses nothing — the two-parameter region contains the unsplit problem's half-plane, proved on the real $L$-axis for both denominators and **for every complex $L$-eigenvalue in the closed left half-plane for the cubic** (sum-stability is automatic for an A-stable method applied *without* splitting; it is not for exponential multistep methods, explicit in $N$, nor for SBDF/ARK splittings). **[N]**
4. **The construction theorem** (uniqueness given $E$) and the **decoupling** (accuracy independent of $E$), which turn the denominator into a pure stability/cost design and yield the **degree-3 realisation**. **[N]**
5. **Embedded stiffness-consistent estimator** from the reused tangent. **[N]**
6. **Self-starting with HEM-S** and **variable-step weights** for this class. **[N]**
7. **Explicit Hermite predictor** (solve-free). **[N]**
8. The application: heat-only exact Jacobian with $\kappa'$, JVP for $\dot N$, rational partial fractions on the energy row, in a differentiable GPU finite-volume code, with the comparator set. **[K→N]**

What is *not* claimed: a new class of integrators; "exponential integrator" unqualified; A-stability in $L$ for the degree-5 set (A(88.8°); the degree-3 set is A-stable); order 4 uniformly in stiffness; the first implicit exponential multistep; the first second-derivative stiff multistep.

## 10. Pending before lock (unchanged list from the campaign, plus the new items)

- From the campaign: WENO fix at the failing step sizes (shock family only); per-case grid verdicts; the strong-heater factor ladder (first-order finding).
- New: (a) hot bump at 200–1000× with $E_{\rm deg3}$ + HEM-S start (decides the denominator); (b) one heater ladder with the new estimator (tests the E1-tolerance mechanism); (c) predictor A/B on the hot bump; (d) multigrid/Chebyshev factor solves (Type A); (e) ~~analytic proof of sum-stability for complex $z_L$ on the cubic family~~ done (Theorem D‴); for the locked $E$ the wedge stays computer-certified ($74.88°$); (e′) Newton–Krylov iteration counts at $|x|\sim10^3$ from the multigrid run (decides the solvability sentence); (f) full-text Thenery Manikantan–Schütz for the paper's comparison section.

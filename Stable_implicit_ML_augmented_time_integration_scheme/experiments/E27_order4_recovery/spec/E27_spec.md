Folder note (added by the agent, not part of Sanaa's text): Sanaa's spec below calls this study "E21". The number E21 is already used by another study (experiments/E21_e16_item2_off), so this study lives in experiments/E27_order4_recovery. "E21" in the text below means this study, E27.

---

# E21 — Recover order 4 on the heat-dominated cases (linear weights): diagnosis, then the weights

Scope: weak heater 128³ (Δx = 1/128), strong heater 128³ (Δx = 1/128), Taylor–Green 128³ and 64³, hot bump 64³, all with linear weights $\omega_k=d_k$; the implicit-slope scheme in its adopted configuration (κ′, linear-residual update off, E1 with the guard $c=10^{-3}$, GCRO per family, predictor start). $\Delta t_{\mathrm{RK3}}$ = the RK3 step at CFL number 0.5 on the most restrictive of the acoustic, viscous and heat limits; every Δt written $M\times\Delta t_{\mathrm{RK3}}$ with its value; $x=\Delta tL$; $|x|_{\max}$ = the largest $\Delta t|\lambda(L)|$ of the case at that Δt. Numbers in tables; one change at a time; nothing posted; laptop first, GPU only in A4 and Part C.

## 0. The problem, in one formula
The exact step for $u'=Lu+N$ is
$$u_{n+1}=e^{x}u_n+\Delta t\sum_{j}\varphi\text{-weights}(x)\,N_j+\Delta t^2\,\varphi\text{-weight}(x)\,\dot N_{n+1},$$
the weights being combinations of $\varphi_0(x)=\dfrac{e^x-1}{x}$, $\varphi_{k+1}(x)=\dfrac{\varphi_k(x)-1/k!}{x}$ (variation of constants with the cubic Hermite interpolant of $N$ through $N_{n-1},N_n,N_{n+1},\dot N_{n+1}$). It is fourth order for every $x$. The running scheme replaces $e^x$ by $P/E$ and each weight by $(EW_k)/E$, $E=(1-\gamma x)^5$, matched to the exact functions by Taylor conditions at $x=0$ only. For $|x|\gtrsim1$ the mismatch is $O(1)$ relative, so the local error carries a term $[W_k-\varphi\text{-weight}_k]\,\Delta t\,N_k$ that is fifth order only where $|x|$ is small — stiff order reduction (Prothero–Robinson). Observed: order 3.9–4.9 at $\kappa_0/100$; order ≈ 2 at production κ on Taylor–Green with linear weights ($|x|_{\max}$ 2–150), on the heaters ($|x|_{\max}$ to 1100) and on the 1D entropy wave ($|x|=2$–$34$).

## Part A — diagnosis: is it the weights? (laptop, hours; A4 on the cluster)
- A1. Exact weights. In the 1D mirror (linear weights, exact heat Jacobian $L$, same solver), replace $P/E$ and the four weights by the exact $e^x$ and $\varphi$-combinations computed densely (matrix exponential of the dense $L$, 128 cells). Derive the exact weights symbolically from the Hermite interpolant and check: at $x\to0$ they return $\tfrac{29}{48},\tfrac5{12},-\tfrac1{48},-\tfrac18$, and their $E$-multiplied Taylor expansions satisfy the four joint fourth-order conditions already on record.
- A2. Cases and ladder: the 1D entropy wave with conduction and a 1D heated pulse, at $|x|_{\max}\in\{2,8,34,150,600\}$, 20 steps from the same state, reference RK3 at $\Delta t_{\mathrm{RK3}}/4$; the scalar model as a cross-check ($\lambda_N=0$ and $\lambda_N=0.3\,i$).
- A3. Read-out: observed order from the error ladder, rational weights against exact weights, one table per case.
- A4. One 3D cell: Taylor–Green 128³ (Δx = 1/128), linear weights, $20\times\Delta t_{\mathrm{RK3}}=2.04\cdot10^{-3}$, window 400 $\Delta t_{\mathrm{RK3}}$, with $e^{x}u_n$ and the $\varphi$-weights applied by a Krylov approximation of the matrix functions of $\Delta tL$ (Arnoldi, 30–60 vectors, tolerance $10^{-10}$ on the matrix-function residual), everything else the adopted configuration; the same cell with the rational weights beside it. Read-out: error against the reference, and the order between $10\times$ and $20\times$ (run $10\times$ too). This is the definitive check; cost is not the point here.

| outcome | meaning | next |
|---|---|---|
| exact ≥ 3.8, rational ≈ 2 | the weights | Part B |
| both ≈ 2 | the $N$ interpolation (κ(T) nonlinearity over the step with $L$ frozen at $u_n$) | Part B′: rebuild $L$ at the predictor / mid-step correction — separate spec |
| both ≥ 3.8 in 1D but not in A4 | the 3D floor is elsewhere (solve, FD slope, start interval, end time) | the running $10^{-10}$-floor diagnostic decides |

## Part B — the weights: uniform accuracy on the stiff axis (laptop, scalar model)
Goal: weights that keep the Taylor conditions at 0 (so the $x\to0$ order 4 and the inner-operator factor $\mu(z)=1-\tfrac{29}{48}z+\tfrac18z^2$ are unchanged) and are uniformly accurate on $x\in[-X,0]$, $X=2000$ (strong heater at $1000\times$: $|x|\approx1100$).
- B1. Route 1 — repeated pole kept, $E=(1-\gamma x)^5$ (five real factor solves; nothing in the solver changes). Unknowns: $\gamma$, the coefficients of $P$ (degree 4, optionally 5) and of $EW_{n+1},EW_n,EW_{n-1},EW_d$ (degrees 4, 2, 2, 3, optionally one higher each). Constraints: the joint fourth-order conditions at 0; $P/E\to0$ and all $W_k\to0$ as $x\to-\infty$ with $W_d\sim-1/x^2$ (no pole, $W_d<0$ on $x<0$); scalar-model stability $\rho\le1$ over the map used for option B. Objective: minimise $\max_{x\in[-X,0]}$ of $|P/E-e^x|$ and $|W_k-\varphi\text{-weight}_k|/(|\varphi\text{-weight}_k|+10^{-3})$ (minimax: Remez, or a dense sample with a smooth maximum). Report the achieved sup error against degree.
- B2. Route 2 — distinct poles, $E=\prod_{j=1}^5(1-x/p_j)$ with complex-conjugate $p_j$ (the best rational approximation of $e^x$ on the negative axis of type (5,5) is uniformly accurate to about $10^{-5}$; numerators of $P$ and the $EW_k$ fitted with that common $E$). Cost in the solver: five complex-shifted factor solves instead of five real — the same elimination and κ′ correction, complex arithmetic, as used for the acoustic $\mu^{-1}$.
- B3. For each candidate set: the $x\to0$ values; sup errors on $[-X,0]$; the $\rho$-map; the inner operator $\mu$ unchanged; the local error constant ($\tfrac7{1440}$ in $e_{est}$ is unchanged if the Hermite interpolant is unchanged — verify). Then A2 rerun with each set: order ≥ 3.8 at $|x|_{\max}$ up to 600 is the pass.
- B4. Pick the cheapest set that passes B3: Route 1 if it reaches sup error $\le10^{-3}$; Route 2 otherwise.

## Part C — 3D confirmation (cluster, after B4)
- C1. Taylor–Green 128³, linear weights, the ladder 2 / 5 / 10 / 20 / 40 / 80 / 120 / 150×, window 400 $\Delta t_{\mathrm{RK3}}$, guarded: order from the ladder ≥ 3.5 from $10\times$ up; answer checks at 20× and 80×; cost per step against the current weights on the same cells.
- C2. Weak heater 10 / 20 / 50 / 90 / 100 / 300 / 400× (window 2700) and strong heater 10 / 20 / 50 / 90 / 450 / 1000× (window 9000): order ≥ 3.5; largest guarded step unchanged or better; cost at target error against RK3 and the corrected split (both on linear weights).
- C3. Report: one table per case — Δt, error, order, f-calls, wall, stop clause — current weights beside the new set; the cost-at-target-error table against RK3 and the corrected split, one row per target error.

## What does not change
Step structure, $L$, slope, residual, chord, κ′ preconditioner (Route 1) or its complex-shift form (Route 2), GCRO reuse, E1 + guard, fail-safe, caps, $\varepsilon$ values, linear weights. If Route 2 is chosen the preconditioner factors change shape, not the algorithm. Nothing posted; running studies untouched.

---
Addendum (coordinator, Sanaa rulings 2026-10-09, Part C only): hot-bump 64^3 cell set 50/100/200/500/1000/3000 dt_cond,
30 steps (start u^0 = u_n, item 2 off, E1 + guard 1e-3), new weights beside current; ruled floor fail-safe tolerance
band (floor in (1e-3, 2e-3]|G0| -> one rescue pass at tau_in/10) used in Part C with the new weights; run
E25_e1_guard/spec/BAND_VALIDATION_TODO.md alongside Part C. Strong heater reproducible largest step (current weights)
= 450 h_RK3.

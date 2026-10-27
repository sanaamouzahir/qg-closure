# Part B — lane O2 (remaining order loss, solver robustness) and lane C1 (cost)

Scope: every test of lanes O2 and C1 in `experiments/E27_order4_recovery`, Fri 2026-10-09 ~20:30 EDT to now
(2026-10-12). Sources: `spec/E27_PartBprime_spec.md`, `report/PartBprime_findings.md` (items 1–14),
`report/O2_tables.md`, `O2_CG_tables.md`, `O2_cost_split.md`, `O2_stall2_cost_equal_error.md`, `O2_STALL_tables.md`,
`O2_lane_report.md`, `C1_cost_decomposition.md`, `C1_starter_tables.md`, `LOG.md`, `results/O2_1d/*.json`,
`results/C1_*/entries/*.json`, the code in `code/o2_*.py`, `code/c1_*.py`, `code/o1_gate.py`, the E11 `ALL_RUNS_TABLE.md`
rows (study "E27-B′ O2", section 11) and `docs/INCIDENT_LOG.md`.

**Sync state.** The O2 GPU results live on ORCD (`/orcd/pool/005/sanaamz/E27/O2`). The laptop has no `results/O2`
folder, so every O2 3D number below comes from the reports and the LOG, not from entry files. The last E27 commit is
2026-10-10 16:18 EDT. ORCD has been marked down since 2026-10-12 10:59 EDT (`results/ORCD_DOWN`). Every job queued after
2026-10-10 ~15:30 EDT has **no result on the laptop**. Section B.3 lists them. The C1 entry files are on the laptop. Four
C1 folders hold results that were never reported. They are marked **[UNREPORTED]** and analysed here for the first time.

---

## B.0 Shared definitions (this part only)

**Units.** $h$ = h_RK3, the RK3 step of the case at CFL 0.5 on its most restrictive limit. $M=\Delta t/h$. Hot bump:
the unit is $\Delta t_{\rm cond}=3.2305\times10^{-8}$, the conduction RK3 step.

**Cases.** All 3D cases are on the unit periodic box: compressible Navier–Stokes with heat conduction, ideal gas,
JAX-Fluids, HLLC flux, positivity limiters on, float64. In every cell of this part the reconstruction uses **linear**
weights (UPWIND5, $d = 0.1/0.6/0.3$) instead of WENO5-Z. Definitions are from ALL_RUNS §2 and the gate tables:

| name in this part | grid, Δx | physics | $t_0$ | $h$ | window |
|---|---|---|---|---|---|
| Taylor–Green 128³ | 128³, 1/128 | Taylor–Green vortex, Mach 0.35, ΔT 0.5, γ = 1.667, μ = 1e-6, κ = 0.05 T³ | 1.2000250 | 1.0200e-4 (heat-limited) | 400 h → T = 1.2408247 |
| Taylor–Green 64³ | 64³, 1/64 | same | 1.2000025 | 4.0802e-4 | 200 h |
| Taylor–Green P3 64³ | 64³, 1/64 | Taylor–Green, largest-Mach state (E30 definition) | 0.30014655 | 2.7306e-4 | 400 h |
| strong heater 128³ | 128³, 1/128 | blast with a Gaussian heater of power 1.646e-2, γ = 1.667, μ = 1e-6, T₀ = 1e-3, κ = 0.216 T³ | 1.1000020 | 2.8021e-6 (heat) | 9000 h → T = 1.125221 |
| weak heater 128³ | 128³, 1/128 | same with heater power 1.646e-3 | 0.6000004 | 2.3097e-5 (heat) | 2700 h → T = 0.662362 |
| hot bump 64³ | 64³, 1/64 | gas at rest, $T_{bg}$ = 0.392556, p = 6.0e-4; Gaussian T bump, peak $4T_{bg}$, σ = 6 cells; κ = 0.216 T³ | 0 | $\Delta t_{\rm cond}$ = 3.2305e-8 ($\lambda_{\max}=-6.99\times10^7$); $h_{ac}$ = 1.13e-2 | $31M\Delta t_{\rm cond}$ (per cell) |

A cell with an RK3 start ends at $T_M=\lfloor K/M\rfloor M\,h$ ($K$ = the window), so 120× ends at 360 h, 150× at
300 h, and weak heater 400× at 2400 h.

**Heat stiffness and acoustic CFL.** $|x|_{\max}=\Delta t\,|\lambda_{\rm heat}|_{\max}$. Recorded values: Taylor–Green
128³ $\approx 1.0\,M$ (A4 power-iteration estimate: 1.99 at 2×, 19.9 at 20×); hot bump $2.258\,M$. Heaters: not recorded.
Acoustic CFL of $h$ on Taylor–Green 128³ is 0.018 per direction, so $0.018M$. Heaters and Taylor–Green 64³: not
recorded. Hot bump: $\Delta t/h_{ac}\le 8.6\times10^{-3}$ for every M used.

**The step (implicit-slope scheme, as coded; `c1_gate.py` docstring, ALL_RUNS §1.2).**
$$E\,u_{n+1}-\Delta t\,(EW_{n+1})\,N(u_{n+1})-\Delta t^2(EW_d)\,\dot N(u_{n+1}) = P\,u_n+\Delta t\,(EW_n)N_n+\Delta t\,(EW_{n-1})N_{n-1},$$
with $N=f-Lu$ and $\dot N = Jf-Lf$. $L$ is the exact heat-conduction Jacobian at $u_n$, including $\kappa'$, frozen in the
step. $x=\Delta t L$. $E$, $P$ and the numerators $EW_\bullet$ are polynomials in $x$. The FD slope is
$\dot N(u)=[f(u+\varepsilon f)-f]/\varepsilon-Lf$ with $\varepsilon=10^{-7}(1+\|u\|)/\|f\|$.

Weight sets (coefficients of $x^0, x^1, \dots$, from `results/O1/sets/*.json`):
- **running weights ("rat", option B):** $E=(1-\gamma x)^5$, γ = 0.2780538411364523. $EW_{n+1}$ = 29/48 − 0.6274543117664x + 0.2269162520229x² − 0.01844955068984x³ + 0.001662051569492x⁴. $EW_n$ = 5/12 − 0.2792788357009x + 0.02029165429711x². $EW_{n-1}$ = −1/48 + 0.01646394178505x − 0.002536456787138x². $EW_d$ = −1/8 + 0.1154503173769x − 0.03292788357009x² + γ⁵x³.
- **exact weights ("kex"):** $W=\sum_k c_k\,k!\,\varphi_{k+1}(X)$ for the cubic Hermite basis on $N_{n-1},N_n,N_{n+1},\Delta t\dot N_{n+1}$. Applied by Krylov to relative tolerance 1e-10.
- **pe_run** (polynomial-exact, running denominator): E = [1, −1.39027, 0.773139, −0.214974, 0.0298872, −0.00166205]; P = [1, −0.390269, −0.117130, 0.0296971, 0.0114377]; $EW_{n+1}$ = [0.604167, −0.627454, 0.223454, −0.0298872, 0.00166205]; $EW_n$ = [0.416667, −0.279279, 0.0249076, 0.0114377]; $EW_{n-1}$ = [−0.0208333, 0.0164639, −0.00369044]; $EW_d$ = [−0.125, 0.115450, −0.0306199, 0.00166205]. Poles all at x = 3.5964.
- **pe_pfloor** (polynomial-exact, P-floor denominator): E = [1, −0.700609, 0.232401, −0.0474391, 0.00635715, −0.000478643]; P = [1, 0.299391, 0.0317929, 0.00132472, 1.73268e-5]; $EW_{n+1}$ = [0.604167, −0.210632, 0.0457855, −0.00635715, 0.000478643]; $EW_n$ = [0.416667, 0.00787679, 0.00322196, 1.73268e-5]; $EW_{n-1}$ = [−0.0208333, 0.00214676, −0.000243653]; $EW_d$ = [−0.125, 0.0291412, −0.00492988, 0.000478643].

**Solver (gate configuration, "E26 arm g").** The predictor is exact-L SBDF2:
$(\tfrac32 I-\Delta tL)u^P = 2u_n-\tfrac12u_{n-1}+\Delta t(2\bar N_n-\bar N_{n-1})$ (hot bump: start from $u_n$, arm
"ii5g"). Residual: $G(u)=-Eu+\Delta t\,EW_{n+1}N(u)+\Delta t^2EW_d\dot N(u)+F$, with 2 f per true residual. Chord frozen at
$u_n$. GCRO(10) with a kept Krylov space (reuse item 1), one FD product per Krylov vector (item 3), and a pass-0 slope
extrapolated from stored quotients (item 5). Item 2 is off. Inner tolerance $\tau_{in}$ = 3e-2 on heaters and 3e-3 on
Taylor–Green; caps are 10 passes and 100 inner iterations. Heat preconditioner **6c**: $M=(I-\gamma\Delta tL_\kappa)^5$,
five frozen-κ energy-row Jacobi-CG solves at $\tau_{CG}$ = 1e-3, each followed by one exact-L Richardson correction
$w=w_0+M_\kappa^{-1}(r-(I-\gamma\Delta tL)w_0)$. **"T form"** applies the same factors in temperature variables
($dE=M^{-1}(r_E-e_T)+e_T$, $e_T=u\cdot dm-\tfrac12|u|^2d\rho+c_vT\,d\rho$ at $u_n$; ρ and m kept; `o1_gate.install_heat_wrapper`).
XLA runs with `--xla_gpu_deterministic_ops=true`.

**Stop rule (gate rule = E1 + guard + ruled fail-safe + band; `e15_gpu.E1Rule`, `e25_guard`).** Update norms
$d_k=\|\delta_k\|$, $\rho=d_k/d_{k-1}$, $\hat s=\rho\,d_k/(1-\rho)$ if ρ < 0.9 (else ∞), and
$e_{\rm est}=\|(7/1440)\Delta t^5N^{(4)}\|$ from divided differences. The clauses are tried in this order:
1. **E1:** accept if $\hat s\le 0.1\,e_{\rm est}$, but only if the guard holds: $\|G_k\|\le c\|G_0\|$, with c = 1e-3 on heaters and Taylor–Green.
2. **S0:** accept if $\|G\|\le 10^{-6}\|G_0\|$.
3. **Floor:** the floor is registered at the first pass with $\|G_k\|\ge0.9\|G_{k-1}\|$, as the minimum over the passes. If floor ≤ 1e-3‖G0‖, accept at ≤ 10·floor. If 1e-3 < floor ≤ 2e-3, the **band** runs one rescue pass at $\tau_{in}/10$. If floor > 2e-3 (or the rescue fails), the step FAILS with clause `FAIL_floor_gt_1e-3`.
4. **Pass cap:** reaching the cap fails the step.

**Scheme norm (every 3D error in this part).** Divide each field by max|u_field| of the reference state, take the RMS
over every cell, then the RMS over the 5 fields. There is no mask, so the population is all cells. **Band split** = the
share of the squared error in $|k|_\infty\le N/16$ (low), $\le N/4$ (mid) and $>N/4$ (high). Errors are against RK3 at
$h/4$: E17's certified reference on Taylor–Green 128³, and E26's references on the other cases. **Order** = $\log_2[e(2M)/e(M)]$ at the
common end time. Unless marked "scheme order (tight solve)", every order here is a **production order**: the solver
error is included.

**Reference adequacy.** Taylor–Green 128³: the h/4 error is about 1e-13 (test O2-2). Heaters: O1 found RK3 to be about
first order on the strong heater (h vs h/2 ratio 0.33–0.88), so the h/4 reference error is **not certified** there.
RK3 at h itself differs from it by 8.42e-8 (strong) and 6.36e-7 (weak), which is ≥ 19× below every heater error quoted
here. Hot bump: RK3 errors are 5e-11 … 6e-10, against scheme errors ≥ 1e-5.

**Cost.** Raw f = counted full right-hand-side calls. Wall = measured seconds on ORCD L40S nodes (mit_normal_gpu or
mit_preemptable, as recorded), device-synced, compile and warm-up excluded, diagnostic f calls excluded. "Start" = the
RK3 interval ($3M$ f, at 3 f per RK3 substep) or the cheap starter. The 1D runs ran on the laptop; whether it was
loaded **was not recorded**, so their walls are indicative only. **Split** = the comparator from the gate tables:
Strang with conduction $\Delta t/2$ (L-stable SDIRK2, γ = 1 − 1/√2, Jacobi-CG to 1e-10 per stage), RK3 on $f-f_{\rm heat}$ with
acoustic CFL 0.9 substeps, then conduction $\Delta t/2$.

---

## B.1 Lane O2

### O2-1 Why the tight 1e-10 solve "fails" (record analysis, no new run)
- **Goal.** Explain why E26's tight solve (accept only at $\|G\|\le10^{-10}\|G_0\|$) failed at step 1 at every M.
- **What it does.** Reads the E26 per-step records `DIAG__*tight*` (read-only on ORCD). Compares Newton-update norms with true-residual norms pass by pass.
- **Equations.** True residual $G$ as in B.0; update $d_k=\|\delta_k\|$ in the scheme norm.
- **Case and grid.** Taylor–Green 128³, Δx = 1/128, running weights.
- **Time steps.** M = 2, 5, 10, 20 (Δt = 2.04e-4, 5.10e-4, 1.02e-3, 2.04e-3). $|x|_{\max}\approx$ 2, 5, 10, 20.
- **Simulation time.** Step 1 only (after the RK3 start interval of M RK3 steps).
- **Error.** The step-1 error against the RK3 h/4 reference at $t_0+2M h$ (one interval after the start), in the scheme norm.
- **Cost.** None (records only).
- **Results.**

| M | floor of true ‖G‖/‖G0‖ | tight step-1 error | adopted step-1 error |
|---|---|---|---|
| 2 | 3.4e-10 | — | — |
| 5 | 1.2e-9 | 1.6879e-10 | 1.6880e-10 |
| 10 | 9.6e-10 | 9.241e-10 | 9.243e-10 |
| 20 | 4.8e-10 (8.2e-11 absolute) | 4.608e-9 | 4.623e-9 |

At 20× the updates fall 1.7e-4 → 2.4e-7 → 1.5e-10 → 1.3e-13 and then stay flat at 9.3e-14.
- **Verdict and later corrections.** The residual floor is FD-rounding noise in the slope; the iterate is converged. A stop at 1e-10‖G0‖ can never fire. Findings item 1: do not use 1e-10 as a stop anywhere. A stop on the update reaching round-off is the converged reference. No correction followed.

### O2-2 Reference convergence (RK3 at h/8 vs the h/4 reference)  [hypothesis (e)]
- **Goal.** Is the h/4 reference converged far enough to judge orders?
- **What it does.** Marches RK3 at $h/8$ from $t_0$ and compares it with the stored h/4 reference at two checkpoints.
- **Equations.** SSP-RK3. Assuming order 3, the h/4 error is $\approx \tfrac87\,\|u_{h/8}-u_{h/4}\|$.
- **Case and grid.** Taylor–Green 128³ (1/128) and 64³ (1/64).
- **Time steps.** $h/8$ = 1.275e-5 (128³) and 5.100e-5 (64³).
- **Simulation time.** 128³: $t_0$ → 400 h (3200 RK3 steps). 64³: $t_0$ → 200 h (1600 steps).
- **Error.** Scheme norm, all cells, at c = 40 h and at the end.
- **Cost.** 128³: 272 s wall. 64³: 17 s. Raw f was not recorded (3 per step ⇒ 9600 / 4800 by count).
- **Results.**

| case | checkpoint | ‖h8 − h4‖ | h/4 error (×8/7) |
|---|---|---|---|
| 128³ | 40 h | 2.53e-14 | 2.89e-14 |
| 128³ | 400 h | 8.51e-14 | 9.72e-14 |
| 64³ | 40 h | 1.95e-12 | 2.23e-12 |
| 64³ | 200 h | 2.56e-12 | 2.92e-12 |

- **Verdict.** The reference error is ≈ 1e-13 on 128³, three decades below the smallest scheme error. It is not the floor. Resolved.

### O2-3 Time-derivative profile along the reference  [hypothesis (a1)]
- **Goal.** Does the start state carry a fast heat-stiff transient?
- **What it does.** Takes forward differences of the RK3 h/4 trajectory with δ = h/4 and computes $\|d^ku/dt^k\|$ for k = 1…4 and the share of each in $|k|_\infty>N/4$. Machine checks: $|D_1-f(u)|/|f(u)|=O(\delta)$, and the marched state vs the stored reference (bitwise 0).
- **Equations.** $D_k$ = k-th forward difference / δ^k.
- **Case and grid.** Taylor–Green 128³ and 64³.
- **Time steps.** δ = h/4 = 2.55e-5 (128³) and 1.02e-4 (64³).
- **Simulation time.** t/h = 0, 1, 2, 5, 10, 20, 40, 100, 200, 400 (64³ to 200).
- **Error.** No error. Diagnostic norms only, in the scheme norm per unit time.
- **Cost.** Not recorded separately.
- **Results (128³).**

| t/h | ‖u′‖ | ‖u″‖ (hi) | ‖u‴‖ (hi) | ‖u⁗‖ (hi) |
|---|---|---|---|---|
| 0 | 0.2505 | 2.489 (0.19) | 5.644e3 (1.00) | 3.611e7 (1.00) |
| 10 | 0.2504 | 2.243 (0.01) | 77.59 (0.78) | 1.829e5 (0.93) |
| 20 | 0.2503 | 2.234 (0.01) | 53.23 (0.71) | 1.429e4 (0.76) |
| 400 | 0.2476 | 1.991 (0.00) | 27.27 (0.08) | 4.071e3 (0.82) |

64³: ‖u‴‖ 2.194e3 at t0 → 48.0 at 20 h. D1-vs-f checks 1.0–1.3e-4 (128³) and 3.8–6.1e-4 (64³) = O(δ); march vs reference 0.0 where a reference file exists.
- **Verdict.** A high-k transient is real and decays in 10–20 h. Whether it matters for the order is tested in O2-4.

### O2-4 Developed start (scheme started at $t_0$ + 100 h)  [hypothesis (a2)]
- **Goal.** Does the start layer cause the order deficit?
- **What it does.** The scheme starts from the reference state at $t_0+100h$ and runs the window 100 → 400 h. The start procedure is unchanged (RK3 over the first interval). Weight sets: running, pe_run, exact.
- **Equations.** B.0 step and the gate stop rule (Taylor–Green settings: item 1 only, $\tau_{in}$ 3e-3; E1 / S0 / floor).
- **Case and grid.** Taylor–Green 128³.
- **Time steps.** M = 5, 10, 20 (Δt = 5.1e-4, 1.02e-3, 2.04e-3); $|x|_{\max}\approx$ 5, 10, 20; acoustic CFL 0.09, 0.18, 0.36.
- **Simulation time.** 1.210225 → 1.240825 (300 h). Steps = 300/M − 1 after the RK3 start interval of M RK3 steps: 59 / 29 / 14.
- **Error.** Scheme norm against E17 RK3 h/4 at 400 h; band split as in B.0. Order from pairs at 400 h.
- **Cost.** Raw f (start + steps) and wall s (start + steps), L40S.
- **Results.**

| weights | M | error at 400 h | low/mid/high | f | wall s | clauses |
|---|---|---|---|---|---|---|
| running | 5 / 10 / 20 | 2.713e-10 / 2.022e-9 / 1.095e-8 | 0.00/0.24/0.75 · 0.00/0.32/0.68 · 0.00/0.43/0.57 | 1234 / 729 / 507 | 94 / 58 / 41 | S0 dominant |
| pe_run | 5 / 10 / 20 | 2.853e-11 / 1.172e-10 / 1.426e-9 | 0.20/0.45/0.35 · 0.17/0.40/0.42 · 0.02/0.41/0.56 | 1244 / 729 / 507 | 95 / 58 / 41 | S0 59 / 29 / 11 (+E1 3) |
| exact (Krylov) | 20 | 1.215e-9 | 0.00/0.36/0.64 | 581 | 287 | E1 14 (5827 Krylov L) |

Orders: running 2.90 (5→10), 2.44 (10→20) [from $t_0$: 2.43]; pe_run 2.04, 3.61 [from $t_0$: 3.64]. Recomputed:
log₂(2.022e-9/2.713e-10) = 2.90, log₂(1.095e-8/2.022e-9) = 2.44, log₂(1.172e-10/2.853e-11) = 2.04, log₂(1.426e-9/1.172e-10) = 3.61. All match.
- **Verdict.** The developed start changes the end error by ≤ 25 % and leaves the order unchanged. Hypothesis (a) is closed. No start-up remedy is needed (findings item 2).

### O2-5 Converged solve from $t_0$ ("dconv")  [hypothesis (c2)]
- **Goal.** How much of the error and of the order loss is solver tolerance?
- **What it does.** One change, the stop rule: accept when $d_k\le10^{-12}$ (scheme norm) or when the update has stalled ($d_k\le10^{-9}$ and $d_k\ge0.5d_{k-1}$). Pass cap 15. E1, S0 and the floor never decide. pe_run weights. A pe_run 5× cell with the adopted rule is run as its comparator.
- **Equations.** As B.0 with the dconv clause above (`o2_gpu.py` VAR_DESC).
- **Case and grid.** Taylor–Green 128³.
- **Time steps.** M = 5, 10, 20 (5.1e-4, 1.02e-3, 2.04e-3).
- **Simulation time.** $t_0$ → 400 h. RK3 start interval of M steps, then 79 / 39 / 19 scheme steps.
- **Error.** Scheme norm vs E17 h/4 at 400 h, plus along the window every 20 h. This is the scheme order (converged solve).
- **Cost.** f and wall include the start.
- **Results.**

| M | dconv error | band low/mid/high | passes | f | wall s | adopted-rule error |
|---|---|---|---|---|---|---|
| 5 | 1.929e-11 | 0.00/0.24/0.76 | 352 | 2480 | 196 | 3.135e-11 (237 passes, 1684 f, 129 s) |
| 10 | 1.248e-10 | 0.00/0.36/0.64 | 195 | 1581 | 132 | 1.422e-10 (gate) |
| 20 | 1.593e-9 | 0.00/0.38/0.62 | 103 | 1093 | 97 | 1.777e-9 (gate) |

Orders (dconv) 2.69 (5→10) and 3.67 (10→20). Recomputed: log₂(6.47) = 2.69 and log₂(12.76) = 3.67. From $t_0$ the 5× and 10× errors are still **decaying** at 400 h (5×: 1.06e-10 at 20 h → 1.93e-11).
- **Verdict.** The adopted 1e-6‖G0‖ clause costs 10–40 % of the error (adopted vs converged: 38 / 12 / 10 %), all of it in |k|∞ ≤ 8. It is not the 10→20 gap.

### O2-6 Clean ladder: developed start + converged solve, 2/5/10/20×, and the $AM^2+BM^4$ fit  [group S5]
- **Goal.** Measure the order with the start, the solve and the weights all removed as causes.
- **What it does.** Same as O2-5 (dconv, pe_run) but from the developed start $t_0+100h$, with a 2× rung added.
- **Equations.** dconv stop as in O2-5. Fit $e=AM^2+BM^4$ through the 10× and 20× points.
- **Case and grid.** Taylor–Green 128³.
- **Time steps.** M = 2, 5, 10, 20 (2.04e-4 … 2.04e-3). $|x|_{\max}\approx$ 2 … 20.
- **Simulation time.** 100 → 400 h; 149 / 59 / 29 / 14 scheme steps after the start interval.
- **Error.** Scheme norm at 400 h vs E17 h/4. Scheme order (converged solve).
- **Cost.**

| M | error at 400 h | low/mid/high | passes | f | wall s |
|---|---|---|---|---|---|
| 2 | 1.743e-12 | 0.02/0.15/0.82 | 596 | 3883 | 292 |
| 5 | 1.320e-11 | 0.00/0.25/0.75 | 272 | 1886 | 148 |
| 10 | 9.031e-11 | 0.00/0.34/0.66 | 145 | 1171 | 97 |
| 20 | 1.210e-9 | 0.00/0.37/0.63 | 78 | 837 | 73 |

- **Results.** Orders 2.21 (2→5: ln(7.57)/ln 2.5), 2.77 (5→10) and 3.74 (10→20); all recomputed and matching. Fit: A = 1.958e-13, B = 7.073e-15 (recomputed from the 10× and 20× points; the LOG quotes 1.96e-13 and 7.07e-15). The fit predicts 8.96e-13 / 9.31e-12 at 2× / 5× against observed 1.74e-12 / 1.32e-11. Per-band orders 10→20: low 3.19, mid 3.80, high 3.71.
- **Verdict.** One low-order error term, about 2e-11 at 10× and mostly in the high band, holds 10→20 at 3.74. Without it, 10× would be 7.07e-11 and log₂(1.210e-9/7.07e-11) = 4.10. Findings items 4 and 6.

### O2-7 FD-slope ε test (ε × 0.1, ε × 10)  [group S5]
- **Goal.** Is the low-order term the FD slope?
- **What it does.** Same as O2-6 (developed start, dconv, pe_run). One change: every FD ε (slope and Krylov products) is multiplied by 0.1 (1e-8) or by 10 (1e-6).
- **Case, grid, steps, time.** As O2-6, at M = 5 and 10.
- **Error.** As O2-6.
- **Cost / Results.**

| variant | M = 5 error (bands) | M = 10 error (bands) | f (5 / 10) | wall s |
|---|---|---|---|---|
| ε × 0.1 | 1.315e-11 (0.00/0.25/0.75) | 9.028e-11 (0.00/0.34/0.66) | 1814 / 1141 | 142 / 94 |
| ε × 10 | 1.647e-11 (0.16/0.36/0.48) | 9.244e-11 (0.02/0.36/0.63) | 1932 / 1173 | 153 / 97 |

- **Verdict.** ε × 0.1 matches the baseline to three digits in every band, so the FD slope is ruled out for the term. ε × 10 only adds a low-band error (6.5e-12 at 5×).

### O2-8 Where L is frozen, 3D (Lmid, Lpred; oracle Lref1)  [hypothesis (d), group S2]
- **Goal.** Is the term caused by $\kappa'$ being frozen at $u_n$ in $L$?
- **What it does.** dconv plus one change: $L$ (exact heat Jacobian with κ′) is rebuilt at $(u_n+u^P)/2$ (Lmid), at $u^P$ (Lpred), or at $u_{\rm ref}(t_{n+1})$ (Lref1, oracle). The rebuilt $L$ is used in the history $N_n, N_{n-1}$, the right side, the residual, the slope and the chord. The preconditioner stays at $u_n$.
- **Case, grid, time.** Taylor–Green 128³, developed start, 100 → 400 h, pe_run.
- **Time steps.** Lmid at M = 5, 10, 20; Lpred at 5 and 10.
- **Error.** As O2-6.
- **Results.**

| variant | 5× | 10× | 20× | f (5/10/20) | wall s |
|---|---|---|---|---|---|
| L at $u_n$ (dconv) | 1.320e-11 | 9.031e-11 | 1.210e-9 | 1886 / 1171 / 837 | 148 / 97 / 73 |
| Lmid | 1.320e-11 | 9.031e-11 | 1.210e-9 | 1880 / 1173 / 841 | 156 / 98 / 77 |
| Lpred | 1.320e-11 | 9.030e-11 | — | 1880 / 1169 | 154 / 101 |
| Lref1 | void | void | — | — | — |

The patch is active: G0 differs in the 4th digit.
- **Verdict and later corrections.** The placement of L is irrelevant to four digits. Lref1 (and S64) first ran on a node where JAX saw no GPU and recorded void error entries (incident 2026-10-10 13:30). They were moved to `superseded_nogpu/` and requeued; there is no result on the laptop.

### O2-9 Taylor–Green 64³ smoke cells (exact-weight dconv; running-weight Lpred)  [group SMK; S64 void]
- **Goal.** Smoke the wiring on 64³ and start hypothesis (f), resolution.
- **What it does.** Developed start $t_0+40h$. Cell 1: exact weights + dconv. Cell 2: running weights + Lpred.
- **Case and grid.** Taylor–Green 64³, Δx = 1/64, h = 4.0802e-4.
- **Time steps.** M = 20 (Δt = 8.160e-3).
- **Simulation time.** 40 → 200 h; start interval + 7 steps.
- **Error.** Scheme norm vs E26's 64³ RK3 h/4 at 200 h.
- **Results.**

| cell | status | error at 200 h | low/mid/high | f | wall s | Krylov L |
|---|---|---|---|---|---|---|
| exact + dconv | failed_step (cap at the last step) | 9.032e-8 | 0.00/0.19/0.80 | 859 | 115 | 9796 |
| running + Lpred | ok | 2.179e-7 | 0.00/0.28/0.72 | 603 | 12 | 0 |

- **Verdict and later corrections.** The exact-weight dconv failure was a stall threshold below the Krylov noise. The updates stuck at 1.0e-10 because the weights carry 1e-10 tolerance noise (incident "update-norm stop with exact Krylov weights stalls at 1.0e-10"). The stall threshold was raised to 1e-9. The S64 resolution group was void (no GPU) and requeued; no result is on the laptop.

### O2-10 1D mirror: production κ(T), constant κ, fully linear heat  [laptop, `o2_1d_dev.py`]
- **Goal.** Reproduce the 3D small-Δt order drop in 1D and isolate the heat nonlinearity as its cause.
- **What it does.** Entropy wave with conduction, exact φ-weights (dense), tight solve, developed start. The reference (classical RK4 at h/32) first marches the analytic state for 100 h. The history $u_{-1}, u_0$ = exact reference states. Fixed window 160 h. Three heat variants, one change each: "nl" = $\kappa=\kappa_0T^3$ (production); "kconst" = κ frozen at $\kappa_0T_c^3$ (heat linear in T, κ′ = 0); "klin" = constant κ and $T=E/(\rho_0c_v)$ in the heat term (L exact, N = flow only).
- **Equations.** The B.0 step with exact weights. Tight solve = accept at 1e-10 or at the tight floor (A2 definition). Error $\|(u-u_{\rm ref})w\|_2$ with $w=1/(\max|u_{\rm field}|\sqrt{3\cdot128})$ of the developed state, i.e. RMS over 128 cells × 3 fields.
- **Case and grid.** 1D periodic [0,1), N = 128, Δx = 1/128, γ = 5/3, R = 0.6. Entropy wave: ρ = 1 + 0.2 exp(−((x−0.5)/0.05)²), u = 0.3, p = 0.6 (Mach 0.3). κ0 = 2.3510 (nl), 2.3510 (kconst), 1.9738 (klin). h = 1.1313e-5, $\lambda_{\max}$ = 1.9968e5.
- **Time steps.** M = 16, 8, 4, 2 (Δt = 1.810e-4, 9.05e-5, 4.53e-5, 2.26e-5). $|x|_{\max}$ = 36.1, 18.1, 9.0, 4.5.
- **Simulation time.** Window 160 h = 1.810e-3 after the 100 h developed start. Steps 9 / 19 / 39 / 79; the start history is exact (no starter).
- **Error.** At the common end time against RK4 h/32. The reference's own error (vs h/16) is 3.3e-15. Scheme order (tight solve).
- **Cost.** Raw f and laptop wall (load not recorded).
- **Results.**

| variant | M=16 | M=8 | M=4 | M=2 | orders 8→16 / 4→8 / 2→4 | f (16/8/4/2) |
|---|---|---|---|---|---|---|
| nl (κ0T³) | 2.2441e-9 | 1.6878e-10 | 1.3148e-11 | 2.2540e-12 | 3.73 / 3.68 / 2.54 | 703 / 1239 / 1967 / 2687 |
| kconst | 1.8569e-9 | 1.3945e-10 | 9.5660e-12 | 6.3037e-13 | 3.74 / 3.87 / 3.92 | 587 / 1051 / 1663 / 2939 |
| klin | 1.0113e-10 | 7.6316e-12 | 5.2606e-13 | 4.0029e-14 | 3.73 / 3.86 / 3.72 | 351 / 609 / 1093 / 2091 |

- **Verdict.** The 3D pattern (the order falls at small Δt) reappears in 1D with κ0T³ and vanishes with constant κ. The M² term is the κ(T) nonlinearity carried in N. It is not the Prothero–Robinson stiff tail and not the solve.

### O2-11 1D: where L is frozen (extrapolated / oracle)
- **Goal.** A 1D check of hypothesis (d).
- **What it does.** As O2-10 "nl", with L built at $1.5u_n-0.5u_{n-1}$ (xmid), $2u_n-u_{n-1}$ (xend), $u_{\rm ref}(t_n+\Delta t/2)$ (rmid, oracle) or $u_{\rm ref}(t_{n+1})$ (rend, oracle).
- **Case, steps, time, error.** As O2-10.
- **Results.**

| L at | M=16 | M=8 | M=4 | M=2 | orders |
|---|---|---|---|---|---|
| $u_n$ | 2.2441e-9 | 1.6878e-10 | 1.3148e-11 | 2.2540e-12 | 3.73 / 3.68 / 2.54 |
| xmid | 2.2571e-9 | 1.6925e-10 | 1.3167e-11 | 2.2545e-12 | 3.74 / 3.68 / 2.55 |
| xend | 2.2702e-9 | 1.6973e-10 | 1.3186e-11 | 2.2553e-12 | 3.74 / 3.69 / 2.55 |
| rmid | 2.2560e-9 | 1.6923e-10 | 1.3167e-11 | 2.2548e-12 | 3.74 / 3.68 / 2.55 |
| rend | 2.2674e-9 | 1.6967e-10 | 1.3185e-11 | 2.2552e-12 | 3.74 / 3.69 / 2.55 |

- **Verdict.** No effect (≤ 1.2 %). This matches the argument that the fourth time derivative of the remainder $\tfrac12H''[\delta u,\delta u]$ contains $8H''[u',u''']+6H''[u'',u'']$, which do not depend on the linearisation point.

### O2-12 1D per-wavenumber order split  [`o2_1d_spec.py`]
- **Goal.** Is the loss in stiff or in non-stiff modes?
- **What it does.** Fourier-splits the end errors of O2-10 "nl" (saved with `--save`) into bands of $x_k=\Delta t|\lambda_k|$.
- **Results (M = 2 → 4).** $x_k<0.1$: 6 modes, order 2.35, **87 %** of $|e(2)|^2$. [0.1, 0.5): order 3.23, 13 %. [0.5, 1): 3.48. [1, 2): 3.59. At 4→8 and 8→16 every band with weight has order 3.4–3.8.
- **Verdict.** The small-Δt loss sits in the NON-stiff modes, which is the opposite of stiff order reduction.

### O2-13 1D heated pulse (where the κ(T) term is hidden)
- **Goal.** Test whether the term shows on a case with a larger 4th-order error.
- **What it does.** As O2-10 on the heated pulse: ρ = 1, u = 0, p = 0.6(1 + 0.5 exp(−(d/0.05)²)). h = 1.2020e-5, $\lambda_{\max}$ = 1.8793e5, $|x|_{\max}$ = 36.1 … 4.5. κ0 = 0.7071 (nl) and 0.6595 (kconst). Reference self-error 1.0e-13 (nl) and 1.2e-13 (kconst).
- **Results.**

| variant | M=16 | M=8 | M=4 | M=2 | orders 8→16 / 4→8 / 2→4 |
|---|---|---|---|---|---|
| nl | 8.3714e-7 | 6.2250e-8 | 4.1609e-9 | 2.2586e-10 | 3.75 / 3.90 / 4.20 |
| kconst | 8.9664e-7 | 6.7672e-8 | 4.6616e-9 | 3.0619e-10 | 3.73 / 3.86 / 3.93 |

- **Verdict.** The κ(T) term lies below a 4th-order error about 100× larger, so the pulse shows order ≈ 4.

### O2-14 1D quartic step with $\dot N_n$ added ("h5")  [`o2_h5.py`]
- **Goal.** Remove the M² term by giving the step more N data.
- **What it does.** Replaces the cubic Hermite interpolant through $N_{n-1}, N_n, N_{n+1}, \Delta t\dot N_{n+1}$ by the quartic one that also passes through $\Delta t\dot N_n$. Exact φ-weights, dense.
- **Equations.** $u_{n+1}-\Delta tW_1N(u)-\Delta t^2W_d\dot N(u)=e^Xu_n+\Delta tW_nN_n+\Delta tW_mN_{n-1}+\Delta t^2W_{dn}\dot N_n$, $W=\sum_{k=0}^4c_kk!\varphi_{k+1}(X)$, with c from the quartic basis on rows p(−1), p(0), p′(0), p(1), p′(1). In the test $\dot N_n=[f(u_n+\varepsilon f_n)-f_n]/\varepsilon-Lf_n$ costs 1 extra f; in production it would reuse the stored slope product, i.e. one L application. Machine check: exact on quartic N to 2e-14.
- **Case, steps, time, error.** As O2-10 / O2-13. FD constant ε_c ∈ {1e-6, 1e-7 (production), 1e-8}.
- **Results (entropy wave, nl).**

| ε_c | M=16 | M=8 | M=4 | M=2 | orders 8→16 / 4→8 / 2→4 | ratio cubic/quartic |
|---|---|---|---|---|---|---|
| cubic (production, 1e-7) | 2.2441e-9 | 1.6878e-10 | 1.3148e-11 | 2.2540e-12 | 3.73 / 3.68 / 2.54 | 1 |
| h5, 1e-7 | 8.8957e-11 | 5.2878e-12 | 1.5816e-12 | 7.6631e-13 | 4.07 / 1.74 / 1.05 | 25 / 32 / 8.3 / 2.9 |
| h5, 1e-8 | 8.6633e-11 | 3.4366e-12 | 2.3599e-13 | 8.4566e-14 | 4.66 / 3.86 / 1.48 | 26 / 49 / 56 / 27 |
| h5, 1e-6 | 1.2484e-10 | 3.2447e-11 | 1.5423e-11 | 7.6457e-12 | 1.94 / 1.07 / 1.01 | — |

Entropy wave, kconst + h5 (1e-7): 7.5997e-11 / 2.9484e-12 / 1.3366e-13 / 4.8107e-14. Heated pulse nl + h5 (1e-8): 3.8016e-8 / 1.4719e-9 / 4.7563e-11 / 3.1290e-12, orders 4.69 / 4.95 / 3.93, ratios 22 / 42 / 87 / 72.
- **Cost.** f per ladder about as for the cubic (e.g. 618 / 1090 / 2126 / 3640 at 1e-8). Heated pulse h5 at M = 16/8: 10680 / 14596 f, which is anomalous, cause not recorded.
- **Verdict and later corrections.** In 1D the quartic is 22–87× more accurate (ε 1e-8). Below M = 4 it reaches the 1D FD-noise floor (~5e-14 … 1e-13), which is ∝ ε, so $\dot N$ wants ε ~1e-8 or a central product. Estimated equal-error step gain $(26\ldots56)^{1/4}$ = 2.3–2.7×. Superseded for production by the stability findings (O2-15, O2-16).

### O2-15 Scalar stability preview: cubic vs quartic  [`o2_h5_stab.py`]
- **Goal.** Is the quartic step stable?
- **What it does.** Scalar model $u'=(\lambda_L+\lambda_N)u$, converged step, exact weights. Computes the root modulus ρ of the recurrence.
- **Equations.** cubic: $[1-W_1z_N-W_dz_N(z_L+z_N)]u_1=[e^{z_L}+W_nz_N]u_0+W_mz_Nu_{-1}$. quartic: add $W_{dn}z_N(z_L+z_N)$ to the $u_0$ coefficient. ρ = max|root|.
- **Grid.** $z_L\in\{0\}\cup-[10^{-2},2000]$ (60 log points); $z_N=iy$ or $-y$, y ∈ [0, 3].
- **Results** (`results/O2_1d/h5_stab.json` + findings item 7). The cubic has ρ ≤ 1 for every $z_L$ up to $|z_N|$ = 3 on both axes; ρ($z_L$ = 0) = 0.999547 at $|z_N|$ = 1. The quartic is stable on the negative real axis to 3, but on the imaginary axis only to 0.03 at tolerance 1e-12. The excess is only at $z_L\approx0$: ρ − 1 = 6e-6 (|z_N| = 0.5), 3.7e-4 (1), 1.7e-2 (2). At $z_L=-10$, ρ = 0.042 at |z_N| = 1.
- **Verdict.** The quartic gives up the cubic's slight acoustic dissipation on undamped modes.

### O2-16 θ-blend stability map  [scalar, laptop]
- **Goal.** Find a stable blend $W=\theta W_{\rm quartic}+(1-\theta)W_{\rm cubic}$ (cubic exactness, hence 4th order, is kept).
- **What it does.** Same scalar model. $z_L\in\{0\}\cup-[10^{-3},2000]$; $z_N$ on rays 90°…180° with $|z_N|\in[0.01,1000]$.
- **Results.** max ρ = 1.000 for θ ≤ 0.7; 1.19 (θ 0.8); 1.45 (0.9); 1.59 (0.95); 1.75 (θ = 1, at $z_N$ = 1000i, $z_L$ = 0; negative real axis 1.73).
- **Verdict and later corrections.** The full quartic is unstable where undamped acoustic modes live (a blocker). θ = 0.7 is stable on the map. **The script that produced this map is not in `code/`** (`o2_h5_stab.py` covers only $|z_N|\le3$ at θ ∈ {0, 1}); the numbers are from LOG and findings item 13 only.

### O2-17 1D θ = 0.7 blend accuracy
- **Goal.** Accuracy of the stable blend.
- **What it does.** As O2-14 with env `O2_H5_THETA=0.7`, ε_c = 1e-8.
- **Results.**

| case | M=16 | M=8 | M=4 | M=2 | orders 8→16 / 4→8 / 2→4 | ratio vs cubic |
|---|---|---|---|---|---|---|
| entropy wave | 6.0746e-10 | 4.7302e-11 | 3.3120e-12 | 2.2212e-13 | 3.68 / 3.84 / 3.90 | 3.7 / 3.6 / 4.0 / 10 |
| heated pulse | 2.2780e-7 | 1.7814e-8 | 1.2492e-9 | 8.2775e-11 | 3.68 / 3.83 / 3.92 | 3.7 / 3.5 / 3.3 / 2.7 |

All recomputed and matching. Equal-error step gain $3.5^{1/4}$ = 1.37×. Wall (laptop): 42–615 s per rung.
- **Verdict.** The cubic's drop to 2.54 is gone. Production would need a rational form and the option-B ρ map (lane O1). The 3D check is O2-19.

### O2-18 3D quartic θ = 1 (exact weights by Krylov)  [group S6]
- **Goal.** A 3D check of the quartic's accuracy.
- **What it does.** Taylor–Green 128³, developed start, converged solve, quartic exact weights by Krylov (`o2_krylov5.py`; laptop machine check vs dense: worst 6.7e-11, PASS). Comparator: the exact cubic in the same setting.
- **Time steps.** M = 5, 10, 20.
- **Simulation time.** 100 → 400 h.
- **Error.** Scheme norm at 400 h vs E17 h/4.
- **Cost.** Not in the laptop records.
- **Results.** 7.194e-12 / 3.629e-11 / 1.746e-10 at 5 / 10 / 20×, against the exact cubic 9.022e-11 (10×) and 1.209e-9 (20×). Ratios 2.49 and 6.92. Orders 2.33 (5→10) and 2.27 (10→20).
- **Verdict and later corrections.** The quartic is more accurate but shows only order ~2.3 (a small-Δt floor, likely the FD slope products as in 1D). Recorded as an order finding only, because θ = 1 is unstable. This group was meant to be emptied before it ran. The emptying was not deployed because ORCD was down, so the cells ran during the outage.

### O2-19 3D θ = 0.7 blend  [group S7]
- Queued on chain A (Taylor–Green 128³, developed start, converged solve, M = 10/20/5; comparator exact cubic 9.022e-11 / 1.209e-9). **No result on the laptop.**

### O2-20 GCRO kept-space drift / false-convergence instrument, with carry / reset / continue arms  [group SD]
- **Goal.** Test E28's 1D lead: recycled Krylov directions drift ($AU\neq C$), and GCRO then claims convergence while the true residual is larger.
- **What it does.** A path-neutral instrument: after every solve it logs $|AU_i-C_i|/|C_i|$ for ≤ 12 kept vectors plus one random combination, and the true linear residual $|b-A\delta|/|b|$ beside GCRO's estimate. Diagnostic f calls go on their own counter and their time is excluded. A false claim = status "converged" with true > 1.5τ. Arms, one change each: **carry** (production), **reset** (kept space emptied at every solve), **contin** (on a false claim, continue the solve from the true residual, ≤ 3 restarts, counted f).
- **Equations.** GCRO(10) with kept space (U, C = AU). The rest as B.0.
- **Case and grid / time steps / time.**

| cell | weights | Δt | window, steps |
|---|---|---|---|
| Taylor–Green 128³ 20× | pe_run | 2.04e-3 | $t_0$ → 400 h, start + 19 |
| Taylor–Green 128³ 10× | pe_run | 1.02e-3 | start + 39 |
| weak heater 128³ 300× | running / pe_run | 6.929e-3 | $t_0$ → 2700 h, start + 8 |
| strong heater 128³ 1000× | running / pe_run | 2.802e-3 | $t_0$ → 9000 h planned, start + 8 planned |

- **Error.** Scheme norm at the window end vs the h/4 reference.
- **Cost / Results** (`O2_tables.md` instrumented table; f includes the start).

| cell | arm | passes | f | wall s | false claims | worst true/τ | drift by pass 1/2/3/4/5+ | floor fails | error |
|---|---|---|---|---|---|---|---|---|---|
| TG 20× | carry | 57 | 665 | 55 | 0/57 | 0.98 | 2.5e-5, 6.0e-5, 6.0e-5 | 0 | 1.777e-9 |
| | reset | 57 | 671 | 53 | 0/57 | 0.94 | 2.5e-5, 2.6e-5, 2.4e-5 | 0 | 1.601e-9 |
| | contin | 57 | 779 | 61 | 0/57 | 0.98 | as carry | 0 | 1.777e-9 |
| TG 10× | carry | 117 | 987 | 79 | 0/117 | 1.00 | 5.7e-6, 6.7e-6, 8.3e-6 | 0 | 1.422e-10 |
| | reset | 117 | 993 | 77 | 0/117 | 0.97 | 5.7e-6, 5.5e-6, 6.9e-6 | 0 | 1.473e-10 |
| | contin | 117 | 1221 | 92 | 0/117 | 1.00 | as carry | 0 | 1.422e-10 |
| weak 300× (running) | carry | 35 | 1156 | 67 | 1/35 | 2.70 | 3.5e-5, 4.7e-3, 4.7e-3, 8.2e-3, 2.8e-2 | 0 | 3.351e-4 |
| | reset | 36 | 1191 | 67 | 2/36 | 2.01 | 3.8e-5 … 8.9e-2 | 0 | 3.348e-4 |
| | contin | 36 | 1221 | 76 | 1/36 | 1.74 | 3.1e-5 … 7.8e-2 | 0 | 3.350e-4 |
| weak 300× (pe_run) | carry (+fdacc2) | 32 | 1161 | 69 | 1/32 | 1.73 | 3.6e-5 … 5.1e-2 | 0 | 3.357e-4 |
| strong 1000× (running) | carry / reset / contin | 2 each | 3016 / 3018 / 3018 | 88–89 | 0 | ≤ 1.00 | 1.7e-3, 1.6e-2 (reset 2.7e-3) | 1 (step 2) | — |
| strong 1000× (pe_run) | carry (+fdacc2) | 2 | 3016 | 88 | 0 | 0.62 | 1.7e-3, 7.3e-3 | 1 | — |

TG 10→20 orders: carry 3.64, reset 3.44. Recomputed: log₂(1.601e-9/1.473e-10) = 3.44.
- **Verdict.** Drift is real on the heaters (up to 0.2 by passes 3–7) and harmless on Taylor–Green (≤ 6e-5). False claims occur only on heater passes ≥ 4–5, 1–3 per run. Reset and continue change no pass count, no floor outcome and no error beyond solve noise, and cost more (reset +6 … +35 f, continue +114 … +234 f). The strong-heater 1000 h failure is a nonlinear chord stall with honest linear solves (true 9.29e-3 / 2.99e-2 vs claimed 9.29e-3 / 2.93e-2). Findings item 5: no fix needed. The weak-heater pass counts were later traced to a limiter cycle (O2-31).

### O2-21 FD-product accuracy along recycled vs random directions  [fdacc, fdacc2]
- **Goal.** Are FD chord products worse along recycled directions (E28 1D: 3.4e-4 recycled vs 3.5e-7 random)?
- **What it does.** For ≤ 4 kept directions and 2 random ones (in the solve's scaled space) it computes the one-sided product $Jv=(f(u_n+ev)-f_n)/e$, $e=\varepsilon_c(1+\|u_n\|)/\|v\|$, and central products, against a 4th-order central reference $(-f(+2e)+8f(+e)-8f(-e)+f(-2e))/(12e)$. **fdacc** used reference ε 1e-5 (self-check 1e-4). **fdacc2** uses ε_c = 1e-7 (self-check at 1e-6). The median over passes is reported.
- **Cells.** As O2-20 (strong 1000×, weak 300×, TG 10×/20×).
- **Results (fdacc2).**

| cell | one-sided kept / random | central kept / random |
|---|---|---|
| strong 1000× (running) | 6.8e-6 / 7.0e-6 | 6.8e-9 / 4.0e-9 |
| weak 300× (running) | 1.4e-6 / 5.4e-6 | 4.8e-10 / 5.5e-8 |
| TG 20× | 1.3e-6 / 4.1e-7 | 5.4e-9 / 3.2e-10 |
| TG 10× | 8.7e-7 / 4.1e-7 | 4.8e-9 / 3.2e-10 |

ε/10 makes the one-sided error 10× smaller (truncation-limited). Strong-heater kept range 1.7e-6 … 1.4e-5.
- **Verdict and later corrections.** There is no recycled-direction pathology in 3D. **fdacc (ε 1e-5 reference) is VOID**: its reference disagreed with itself by 0.5 … 3.8, and random directions showed 4.5e-3 for every product type (incident "FD-product accuracy reference was itself inaccurate"). Only fdacc2 numbers stand.

### O2-22 Tight 1e-10 solve with and without kept-space reset
- **Goal.** Does a tight solve, with or without reset, converge where production floors?
- **What it does.** Accept only at $\|G\|\le10^{-10}\|G_0\|$ (`S0_tight_diag`), $\tau_{in}$ = 1e-8, pass cap 30. One cell also resets the kept space.
- **Cells.** TG 128³ 20× (pe_run), ± reset. Strong heater 1000× (running) + reset.
- **Results.** TG 20×: cap hit at step 1 both ways (30 passes; 901 / 903 f; 94 / 79 s). Updates at round-off 9.3e-14 from pass 5; residual FD floor 4.67e-10‖G0‖; 30/30 claims "false" with worst true/τ = 1234 (no reset) and 148 (reset), measured against τ_in = 1e-8. Strong 1000×: cap hit at step 2 (30 passes, 3487 f, 191 s). Updates 1.5e-4, 1.7e-5, 1.7e-7, 2.6e-9, 1.1e-10, 6e-12, 6.5e-13 (converged); true ‖G‖/‖G0‖ per pass 3.54e-3, 4.69e-3, 9.37e-5, 2.07e-5, 1.02e-6, 3.1e-7.
- **Verdict.** Reset does not help; the floor is FD noise. The strong-heater step converges if allowed to continue. The production failure there is a premature stall verdict (O2-23).

### O2-23 Strong heater 1000 h step-2 trajectory and the τ_in arms  [TI cells]
- **Goal.** Is the strong-heater 1000 h failure a loose inner tolerance?
- **What it does.** Gate configuration (pe_run, production 6c, band, deterministic). One change: $\tau_{in}$ 3e-2 → 3e-3 or 3e-4.
- **Case / steps.** Strong heater 128³; M = 1000 (Δt = 2.802e-3) and 450 (1.261e-3).
- **Simulation time.** $t_0$ → 9000 h (1000×: start + 8 planned; 450×: start + 19).
- **Error.** Scheme norm at the last checkpoint.
- **Cost / Results** (steps only, start excluded; the start is 3003 f / 160 s at 1000×, 1353 f / 72 s at 450×).

| M | τ_in | status | true ‖G‖/‖G0‖ per pass (step 2) | step f | step wall s | error |
|---|---|---|---|---|---|---|
| 1000 | 3e-2 (gate) | FAIL step 2 (floor 2.0e-2) | 2.16e-2, 2.03e-2 | 13 | 3 | 4.971e-5 (at 2000 h) |
| 1000 | 3e-3 | FAIL step 2 (floor 6.1e-3) | —, 6.1e-3 | 24 | 6 | 4.983e-5 |
| 1000 | 3e-4 | FAIL step 2 (floor 3.84e-3) | 3.84e-3, 5.06e-3 | 26 | 7 | 4.981e-5 |
| 450 | 3e-2 (gate) | ok 19/19 | — | 227 | 40 | 7.052e-5 |
| 450 | 3e-3 | ok | — | 271 | 51 | 7.052e-5 |
| 450 | 3e-4 | ok | — | 348 | 73 | 7.051e-5 |

- **Verdict.** τ_in alone does not cure the failure and costs +19 … +53 % step f at 450 h. One non-monotone pass (‖G‖ up ~30 %) trips the floor rule (findings item 8).

### O2-24 stall2 stop rule, one change against the gate cell  [ST cells]
- **Goal.** Rescue steps that have one non-monotone pass.
- **What it does.** **stall2** registers the floor only after TWO consecutive passes without a 10 % decrease ($\|G_k\|\ge0.9\|G_{k-1}\|$). Deferred passes are logged. Everything else is unchanged (`o2_cg.make_stall2`; the base rule sees ∞ on a deferred pass).
- **Cells and steps.** strong heater 1000× (2.802e-3) and 450× (1.261e-3); weak heater 400× (9.239e-3); TG 128³ 20× (2.04e-3), 120× (1.224e-2), 150× (1.530e-2).
- **Simulation time.** Windows per B.0 with the RK3 start. TG 120×: start + 2 steps to 360 h. TG 150×: start + 1 step to 300 h. Weak heater 400×: start + 5 steps (6 intervals = 2400 h by the ⌊K/M⌋ rule).
- **Error.** Scheme norm at the last checkpoint.
- **Cost / Results** (step f and wall; total = + start, see O2-30).

| cell | gate rule | stall2 | deferred | heat-CG its |
|---|---|---|---|---|
| strong 1000× | FAIL step 2 (floor 2.0e-2) | ok 8/8, 35 passes, 231 f, 55 s, 1.433e-4 at 9000 h | 5 | 46265 |
| strong 450× | ok 19/19, 51 passes, 227 f, 40 s, 7.052e-5 | identical (227 f, 39 s) | 0 | 25204 |
| weak 400× | FAIL step 2 (floor) | ok 5/5, 23 passes, 229 f, 50 s, 4.140e-4 | 4 | 30698 |
| TG 20× | ok 57 passes, 602 f, 67 s, 1.777e-9 | identical | 0 | 16727 |
| TG 120× | ok 4 passes, 488 f, 73 s, 6.915e-7 | identical (74 s) | 0 | 29634 |
| TG 150× | FAIL step 2 (pass 3) | FAIL step 2 (pass 4), 810 f, 117 s, last checkpoint 1.185e-6 | 2 | 47711 |

- **Verdict and later corrections.** stall2 rescues both heater cells and is bit-identical where no stall occurs. **Correction (findings item 12):** the f / wall in items 8–10 were scheme steps only. With the start: strong 1000× 3234 f / 215 s; weak 400× 1432 f / 114 s. Item 9 states the weak-heater error "at 2000 h", but the 400× cell ends at 2400 h by the gate's ⌊K/M⌋M rule. This cannot be checked on the laptop (see Discrepancies).

### O2-25 stall2 follow-ups: heater and hot-bump ceilings
- **Goal.** How far does stall2 raise the step ceiling?
- **What it does.** The gate cell with stall2 (no guard) at larger M.
- **Cells.** strong heater 1500× (4.203e-3), 2250× (6.305e-3), 3000× (8.406e-3); weak heater 540× (1.247e-2), 900× (2.079e-2); hot bump 200× (6.461e-6, |x|max 452), 1000× (3.2305e-5, 2258), 3000× (9.69e-5, 6774).
- **Simulation time / steps.** Strong: 9000 h, start + 5 / 3 / 2 planned. Weak: 2700 h, start + 4 / 2 planned. Hot bump: start + 30 steps, $T=31M\Delta t_{\rm cond}$ (2.003e-4 / 1.0015e-3 / 3.004e-3).
- **Error.** Scheme norm at the last checkpoint.
- **Results** (`O2_cost_split.md`; start / steps / total).

| cell | status | start f | step f | total f | start / step / total wall s | error |
|---|---|---|---|---|---|---|
| strong 1500× | ok 5/5 | 4503 | 178 | 4681 | 242 / 50 / 292 | 2.164e-4 |
| strong 2250× | FAIL step 2 | 6753 | 37 | 6790 | 363 / 10 / 373 | last checkpoint 1.456e-4 |
| strong 3000× | FAIL step 2 | 9003 | 26 | 9029 | 484 / 6 / 490 | last checkpoint 2.526e-4 |
| weak 540× | ok 4/4 | 1623 | 313 | 1936 | 87 / 81 / 168 | 5.624e-4 |
| weak 900× | FAIL step 2 | 2703 | 254 | 2957 | 144 / 72 / 217 | last checkpoint 7.991e-4 |
| hot 200× | ok 30/30 | 603 | 324 | 927 | 4 / 9 / 13 | 1.698e-5 |
| hot 1000× | FAIL step 2 (pass cap) | 3003 | 51 | 3054 | 19 / 2 / 21 | — |
| hot 3000× | FAIL step 2 | 9003 | 79 | 9082 | 56 / 4 / 61 | — |

- **Verdict.** New heater ceilings: strong ≥ 1500 h and weak ≥ 540 h. The hot bump is unchanged (it fails as the gate does).

### O2-26 Determinism replicas (stall2, deterministic XLA ops)
- **What it does.** Reruns two stall2 cells ("stall2r2").
- **Results.** strong 1000×: 3003 + 231 = 3234 f, 1.433e-4 (wall 217 s vs 215 s). weak 400×: 1203 + 229 = 1432 f, 4.140e-4 (116 s vs 114 s). The results are bit-identical; only wall differs (+1 %).

### O2-27 Heat-CG tolerance arms in the gate configuration  (τ_cg 1e-3 → 1e-5 or 1e-7)
- **Goal.** Does a tighter heat-preconditioner CG change robustness or cost?
- **What it does.** One change: $\tau_{CG}$ of the 6c factor solves.
- **Cells / steps.** TG 128³ 20×, 120×; weak heater 20× (4.619e-4), 400×; hot bump 200×, 1000×.
- **Results** (start + steps = total f; wall start + steps = total).

| cell | τ_cg | status | f | wall s | error |
|---|---|---|---|---|---|
| TG 20× | gate 1e-3 | ok | 63 + 602 = 665 | 3 + 67 = 71 | 1.777e-9 |
| TG 20× | 1e-5 / 1e-7 | ok | 63 + 600 = 663 | 3 + 73 / 81 | 1.638e-9 |
| TG 120× | gate | ok | 363 + 488 = 851 | 19 + 74 | 6.915e-7 |
| TG 120× | 1e-5 / 1e-7 | ok | 363 + 428 / 430 | 19 + 79 / 93 | 6.942e-7 |
| weak 400× | gate | FAIL step 2 | 1203 + 19 | 64 + 4 | — |
| weak 400× | 1e-5 / 1e-7 | ok 5/5 | 1203 + 121 / 119 = 1324 / 1322 | 64 + 27 / 31 | 4.185e-4 / 4.179e-4 |
| weak 20× | 1e-5 / 1e-7 | FAIL step 19 (as the gate) | 63 + 141 | 3 + 19 / 20 | — |
| hot 200× | gate | ok | 603 + 324 = 927 | 4 + 8 | 1.698e-5 |
| hot 200× | 1e-5 / 1e-7 | ok | 603 + 309 = 912 | 4 + 8 | 1.688e-5 |
| hot 1000× | 1e-5 / 1e-7 | FAIL step 2 (as the gate) | 3003 + 35 / 33 | 19 + 1 | — |

- **Verdict.** τ_cg 1e-5 rescues the weak heater at 400 h with about half the step f of stall2 (121 vs 229). On Taylor–Green it costs step wall (+7 … +26 %). A per-family test on the provisional base was queued; it is not on the laptop. Lane C1 tested 1e-4 and 1e-5 on the ts1 heater base (C1-11, C1-12, C1-15).

### O2-28 Conditional reset  [group SD2]
- **What it does.** Resets the kept space only after a pass with $\|G_k\|>0.9\|G_{k-1}\|$ (firings counted), on the four SD cells.
- **Result.** It never fired, because the floor rule ends the step first. The results equal carry within nondeterminism (LOG 13:30). **Numbers not recorded** in any laptop file.

### O2-29 Cost at equal error: stall2 cells vs the corrected split  [analysis, `o1_cost_equal.py`]
- **Goal.** Do the larger accepted steps make the heaters competitive?
- **What it does.** Builds our cost-vs-error curve from completed cells. Log-log interpolation in error, no extrapolation. Our cost is read at the comparator's error (and the split's cost at ours). Three accountings: (a) as run (RK3 start + steps); (b) steps only (start excluded; the error still carries the start's accuracy); (c) start amortised over 10 windows (steps + start/10). The hot bump is compared per cell at equal time instead. Inputs: the gate cells plus the stall2 cells ("GATE_ST").
- **Results** (selected rows; ratio = ours ÷ split in f / wall).

| case, comparator | comparator f / wall | (a) | (b) | (c) |
|---|---|---|---|---|
| strong, split 20× (1.63e-6) | 1350 / 80.5 | 4.53 / 9.09 | 4.50 / 9.07 | 4.50 / 9.07 |
| strong, split 90× (9.64e-6) | 300 / 25.1 | 4.25 / 6.01 | 3.53 / 5.54 | 3.60 / 5.59 |
| strong, split 450× (1.50e-4) | 60 / 8.9 | 56.1 / 25.1 | 3.74 / 6.13 | 9.02 / 8.04 |
| strong, our 1500× (2.16e-4) vs split at that error (48 / 7.8) | — | 97.0 / 37.5 | 3.69 / 6.48 | 13.0 / 9.59 |
| weak, split 100× (6.08e-5) | 81 / 7.9 | 7.36 / 8.40 | 5.27 / 7.25 | 5.49 / 7.36 |
| weak, split 300× (2.78e-4) | 27 / 3.9 | 37.8 / 22.2 | 9.19 / 11.6 | 12.2 / 12.7 |
| weak, split own max (4.98e-4) | 18 / 2.9 | 95.1 / 50.4 | 16.4 / 24.5 | 24.3 / 27.1 |
| hot bump 200× (equal time; split error 1.7e-4 vs ours 1.7e-5) | 93 / 1.5 | — | 3.48 / 6.01 | — |

Ratios recomputed from the tabled f (e.g. 6111/1350 = 4.53; 248/27 = 9.19) and matching to rounding.
- **Verdict.** stall2 raises the ceilings, but at equal error the heaters stay 2.4–16× the split in f with the start excluded (full GATE_ST tables). With the start included they are 37–97× at large steps. The RK3 start dominates (lane C1).

### O2-30 Cost split of every O2 one-change cell
- `O2_cost_split.md` lists start / steps / total f and wall for all 40 gate-configuration cells (stall2, stall2r2, τ_in, τ_cg, gate). Its values are quoted in O2-23 … O2-27. Accounting: start = $3M$ f (3 per RK3 substep), measured. It is a correction table (findings item 12), not a new run.

### O2-31 Weak-heater Newton floor: limiter 2-cycle replays  [o2_STALL, job 25475617]
- **Goal.** What sets the floor at weak heater 20× step 122 and 10× step 198?
- **What it does.** SAVE marches the cell (running weights, E26 arm g, band, deterministic) and stores the full history before the failing step. REP replays that step alone, one change per arm: base; nofloor (the floor never registers, cap 15); ε × 10; ε × 0.1; kept-space reset; $\tau_{in}$ 3e-2 → 3e-4. Instruments at every pass: true ‖G‖, $d_k$, contraction, GCRO claimed vs true. At every iterate: positivity-limiter masks (count, newly limited, released) and HLLC selection-code changes per face.
- **Case / steps.** weak heater 128³; 20× (Δt = 4.619e-4, step 122, t = $t_0$ + 123·20 h) and 10× (2.310e-4, step 198).
- **Simulation time.** One step per replay. SAVE marches: 121 steps (20×) and 197 steps (10×) before the failure.
- **Error.** No state error. Solver diagnostics only.
- **Cost.** Base replay: 7 f (+3 diagnostic), 2.5–2.8 s. nofloor: 33–34 f (+16), 4.7–4.9 s.
- **Results.**

| replay | ‖G0‖ | true ‖G‖/‖G0‖ per pass | $d_k$ | limited faces per iterate | GCRO claimed = true |
|---|---|---|---|---|---|
| 20× base | 5.40e-5 | 2.05e-2, 2.05e-2 → FAIL floor | 5.50e-6, 1.10e-6 | 14328 → 14376 (+48) | yes (7.3e-4, 4.7e-3) |
| 20× nofloor | — | 2.05e-2 every pass, contraction 1.000 | 1.10e-6 every pass | 14328 ↔ 14376, the same 48 faces each pass | yes |
| 20× ε×10 / ε×0.1 / reset / τ_in 3e-4 | — | identical | identical | identical toggle | yes (τ_in: 4.8e-5 / 7.1e-5) |
| 10× base | 2.00e-6 | 0.435, 0.434 → FAIL | 1.58e-6, 8.70e-7 | 14520 → 14472 (−48) | yes |
| 10× nofloor | — | 0.434 every pass | 8.68e-7 every pass | 14520 ↔ 14472 | yes |

The pressure mask fires 0 times. HLLC codes change in thousands of faces with no pattern matching ‖G‖.
- **Verdict.** A period-2 positivity-limiter cycle: the same 48 faces switch between first-order and full reconstruction at alternate iterates. The floor equals the residual jump of that switch, and no solver setting goes below it. This is a base-solver robustness issue, independent of the weights (findings item 11).

### O2-32 stall2g: the divergence guard on the critical steps
- **What it does.** **stall2g** = stall2 plus a guard: fail at once (`FAIL_divergence_guard`) if $\|G_k\|>10\|G_0\|$ or the residual is non-finite. Replays: weak heater 20× step 19 (pe_run), and steps 122 / 198.
- **Results** (LOG 13:44; WEEKEND_ORDERS 13:43). Step 19: the guard fails the step cleanly at pass 1 (‖G‖ = 138‖G0‖), where O1's "floor2" had gone non-finite. Steps 122 / 198 fail as before, with one extra pass. In all stall2 cells the guard would never fire (max ‖G_k‖/‖G0‖ = 0.92), so stall2g = stall2 bitwise there.
- **Verdict.** stall2g was ADOPTED into the provisional base on 2026-10-10 at 13:43 EDT (reversible, for Sanaa).

### O2-33 stall2g on the provisional base (pe_pfloor + T-form 6c): bit-identity check
- **What it does.** stall2g against the GATE_TP base cells.
- **Results.** TG 20×: 1.5978521425e-9 (602 step f). TG 120×: 6.9381845590e-7 (430 f). Strong heater 450×: 7.0517899070e-5 (209 f). All are bit-identical to the base's own cells, with 0 deferred stalls (findings item 14a). The ceiling cells on the base (strong 1000/1500/2250 h, weak 400/540/675/900 h, hot 1000/3000, TG 150/200×, replicas) were queued; **no result on the laptop**.

### O2-34 Limiter freeze candidate "s2gfz", replay of weak heater 20× step 122
- **What it does.** stall2g plus a freeze: when a pass stalls AND its iterate changed the limiter mask, ONE mask (the union of the two states) is applied to every f call for the rest of the step. Diagnostic arm, flag off by default.
- **Results** (findings item 14b). ‖G‖/‖G0‖ goes 2.05e-2 → 2.05e-2 → 5.45e-4 → 5.42e-4. E1 accepts at pass 4 (last update 6.6e-10), where the base rule failed at pass 2. The 48 faces stay limited from pass 3. At the accepted state the true f differs from the frozen f by 0.57 % (relative norm).
- **Verdict.** The cycle breaks, but the accepted state solves a step with 48 extra limited faces. Full marches (20× and 10×, comparator stall2g) were queued; **no result on the laptop**. Decision for Sanaa.

---

## B.2 Lane C1 (cost)

### C1-1 Cost decomposition of the gate cells  [analysis, `c1_decomp.py`]
- **Goal.** Where do our f and wall go on the heat-dominated cells?
- **What it does.** Splits the fetched gate entries (pe_run + T form) into start and per-step parts: f per step = residual base f + slope f + chord products. It agrees with O1's `GATE_cost_decomposition.md` digit for digit.
- **Equations.** One true residual = 1 f(u) + 1 f(u + εf) (the FD slope). The pass-0 slope is extrapolated (item 5). One chord product = 1 f on heaters and the hot bump (the second product of the Ṅ term is lagged, item 3) and 2 f on Taylor–Green. Predictor, right side and preconditioner build cost 0 f.
- **Cases / steps.** strong heater 90× and 450×; weak heater 90× and 300×; hot bump 500× and 1000×.
- **Error.** None (cost only).
- **Results.**

| cell | steps | f total | start f (share) | f/step = base + slope + chord | inner its/pass | wall total s | start wall (share) | wall/step s |
|---|---|---|---|---|---|---|---|---|
| strong 90× | 99 | 977 | 273 (28 %) | 7.1 = 3.0 + 2.0 + 2.0 | 1.00 | 106.8 | 14.6 (14 %) | 0.93 |
| strong 450× | 19 | 1566 | 1353 (86 %) | 11.2 = 3.7 + 2.8 + 4.7 | 1.71 | 107.8 | 72.1 (67 %) | 1.88 |
| weak 90× | 29 | 528 | 273 (52 %) | 8.8 = 3.3 + 2.4 + 3.1 | 1.31 | 50.6 | 14.7 (29 %) | 1.24 |
| weak 300× | 8 | 1067 | 903 (85 %) | 20.5 = 5.4 + 4.5 + 10.6 | 2.43 | 76.6 | 48.2 (63 %) | 3.56 |
| hot 500× | 30 | 1849 | 1503 (81 %) | 11.5 = 4.1 + 3.1 + 4.4 | 1.42 | 18.4 | 9.4 (51 %) | 0.30 |
| hot 1000× (pe_run, fails) | 1 | 3051 | 3003 (98 %) | — | 2.6 | 20.5 | 18.8 (92 %) | — |
| hot 1000× (pe_pfloor) | 30 | ≈3369 | 3003 (89 %) | 12.2 = 4.1 + 3.1 + 5.0 | 1.63 | ≈31 | 18.9 | 0.41 |

Shares recomputed: 273/977 = 28 %, 1353/1566 = 86 %, 1503/1849 = 81 %, 3003/3051 = 98 %. Unit times on the L40S: $t_f$ = 61.5 ms (128³) and 7.1 ms (64³).
- **Verdict.** The RK3 start (3M f) is 81–98 % of our f on the large-step heater and hot-bump cells. The step floor is 7 f (2 passes, since E1 needs a contraction; 3 true residuals minus the extrapolated pass-0 slope; 1 chord product per pass). Candidates ruled out with numbers: analytic heat JVP (heat = 1.6 % of f), chord reuse (0 f), one-pass acceptance (the guard blocks it at ≥ 50 h: G1/G0 ≤ 1e-3 in only 0–5 % of steps there).

### C1-2 Wall per scheme step by kind of work  [analysis]
- **What it does.** wall = $n_f t_f$ + exact-L ($t_{Lx}$ = 2.33 ms = 0.038 f) + frozen-κ L ($t_{L\kappa}$ = 0.46 ms = 0.0075 f) + Krylov linear algebra + other.
- **Results** (pe_run, T form; s per step and share).

| cell | wall/step | f | exact L | frozen-κ L | Krylov | other |
|---|---|---|---|---|---|---|
| strong 90× | 0.931 | 0.438 (47 %) | 0.118 (13 %) | 0.149 (16 %) | 0.017 (2 %) | 0.210 (23 %) |
| strong 450× | 1.876 | 0.688 (37 %) | 0.196 (10 %) | 0.587 (31 %) | 0.051 (3 %) | 0.354 (19 %) |
| weak 90× | 1.238 | 0.541 (44 %) | 0.153 (12 %) | 0.238 (19 %) | 0.030 (2 %) | 0.276 (22 %) |
| weak 300× | 3.555 | 1.265 (36 %) | 0.380 (11 %) | 1.050 (30 %) | 0.207 (6 %) | 0.653 (18 %) |
| hot 500× | 0.299 | 0.082 (27 %) | 0.027 (9 %) | 0.059 (20 %) | 0.025 (9 %) | 0.106 (35 %) |
| TG 20× | 3.655 | 1.933 (53 %) | 0.409 (11 %) | 0.556 (15 %) | 0.208 (6 %) | 0.548 (15 %) |

Row sums check (strong 90×: 0.932). The split's whole step at strong 90× costs 0.25 s (3.7× less wall per step, 2.4× fewer f).
- **Verdict.** The heat block (exact L + heat CG + most of "other") is 45–60 % of our heater step wall. Target "≤ 1× split at equal error" is not reachable with the ruled stop rule; this is a decision point.

### C1-3 Cheap starter ts1, pe_pfloor + T form (heaters)  [results/C1_pf_ts1 vs GATE_TP]
- **Goal.** Remove the 3M-f RK3 start.
- **What it does.** History at $t_0$ from $u_0$ alone: $u_{-1}=u_0-\Delta tf_0$, $f_{-1}=f_0-\Delta tJf_0$. Then $N_{-1}=N_0-\Delta t\dot N_0$ exactly for any L (the stiff terms cancel). Cost 2 f. The defect is $\Delta t^2\ddot N/2$ in $N_{-1}$, which gives a local $O(\Delta t^3)$ error in ONE step. The scheme starts at $t_0$, so there is one more scheme step and the same window end.
- **Cases / steps.** strong heater 90× (2.522e-4), 450× (1.261e-3), 1000×; weak heater 90× (2.079e-3), 300× (6.929e-3).
- **Simulation time.** strong to 9000 h (100 / 20 / 9 steps); weak to 2700 h (30 / 9 steps); no start interval.
- **Error.** Scheme norm at the window end vs the h/4 reference. The first-step error is also shown.
- **Results** (start + steps = total).

| cell | arm f | arm wall s | arm error (first step) | RK3-start f | RK3-start wall | RK3-start error | f / wall ratio |
|---|---|---|---|---|---|---|---|
| strong 450× | 2 + 214 = 216 | 0.1 + 51.0 = 51.1 | 7.20e-5 (1.39e-5) | 1353 + 209 = 1562 | 72.2 + 49.9 = 122.1 | 7.05e-5 | 0.138 / 0.419 |
| strong 90× | 2 + 711 = 713 | 110.7 | 1.42e-5 (4.9e-7) | 977 | 124.6 | 1.42e-5 | 0.730 / 0.888 |
| strong 1000× | 2 + 10 = 12 | 2.8 | FAIL step 1 (floor) | 3013 | 162.7 | FAIL step 2 | — |
| weak 300× | 2 + 170 = 172 | 40.8 | 3.45e-4 (1.31e-4) | 1049 | 82.0 | 3.37e-4 | 0.164 / 0.498 |
| weak 90× | 2 + 265 = 267 | 45.0 | 1.01e-4 (1.4e-5) | 524 | 57.0 | 1.00e-4 | 0.510 / 0.790 |

End-error change +2.1 / 0 / +2.4 / +0.7 %. Equal error vs the split (start included, `o1_cost_equal`): strong 2.98 / 5.11 (90×) and 2.34 / 4.37 (450×); weak 4.76 / 7.20 (90×) and 7.40 / 11.64 (300×).
- **Verdict.** ADOPTED for heaters (2026-10-10 14:17). The ceiling is unchanged without stall2g.

### C1-4 Starter ts1, pe_run + T form (heaters)  [results/C1_ts1 vs GATE_T]
- **What it does.** As C1-3 on the pe_run base.
- **Results.**

| cell | arm f | arm wall | arm error | RK3-start f / wall / error |
|---|---|---|---|---|
| strong 1000× | 2 + 162 = 164 | 33.8 | **ok 9/9**, 1.51e-4 | 3013 / 161.7 / FAIL step 2 |
| strong 450× | 2 + 226 = 228 | 38.1 | 7.20e-5 | 1566 / 107.8 / 7.05e-5 |
| strong 90× | 2 + 716 = 718 | 93.6 | 1.42e-5 | 977 / 106.8 / 1.42e-5 |
| weak 300× | 2 + 179 = 181 | 30.8 | 3.45e-4 | 1067 / 76.6 / 3.37e-4 |
| weak 90× | 2 + 267 = 269 | 36.6 | 1.01e-4 | 528 / 50.6 / 1.01e-4 |
| hot 500× / 1000× | 76 / 154 | 4.6 / 12.9 | FAIL step 1 (floor 0.317 err / **non-finite**) | 1849 ok / 3051 FAIL |

Equal error vs the split (start included): strong 3.00 / 4.32 (90×), 2.47 / 3.26 (450×), 2.75 / 3.84 (1000×); weak 4.80 / 5.86 (90×), 7.79 / 8.80 (300×).
- **Verdict.** The heater family = pe_run + ts1 + T form (adopted). pe_run's heat block is ~25 % cheaper in wall than pe_pfloor's at the same error (450×: 38.1 vs 51.1 s).

### C1-5 Starter ts2 (ts1 + one redo of the first step)  [C1_pf_ts2]
- **Equations.** After the ts1 step gives $u_1^*$, $f_1^*$, $Jf_1^*$: $u_{-1}=u_0-\Delta tf_0+\tfrac{\Delta t}2(f_1^*-f_0)$ and $f_{-1}=f_0-\Delta tJf_0+\tfrac{\Delta t}2(Jf_1^*-Jf_0)$, so $N_{-1}=N_0-\Delta t\dot N_0+\tfrac{\Delta t}2(\dot N_1^*-\dot N_0)$. Local $O(\Delta t^4)$ once.
- **Results.** strong 450×: 14 + 222 = 236 f, 2.7 + 53.6 = 56.3 s, error 7.20e-5 (= ts1). Hot bump 500 / 1000×: `failed_start` (the discarded first step failed; 73 / 123 f).
- **Verdict.** No gain over ts1 on heaters. The pe_run ts2 folder was skipped.

### C1-6 Hot-bump starters ts1 / ts0 / tsl (start layer at $t_0$ = 0)
- **What it does.** ts0: $u_{-1}=u_0$, $f_{-1}=f_0$ ($N_{-1}=N_0$). tsl: ts1 with the slope limited, $N_{-1}=N_0-\theta\Delta t\dot N_0$, $\theta=\min(1,0.5\|f_0\|/\|\Delta tJf_0\|)$. pe_pfloor + T form, arm ii5g.
- **Steps / time.** Hot bump 500× (1.6152e-5) and 1000× (3.2305e-5), 31 steps planned.
- **Results.** All fail at step 1 by the floor rule. G0 = 2090.26 (500×) and 65044.3 (1000×), identical for the three histories, against 0.069 for the gate's step from the RK3 state. $\|\Delta tJf_0\|/\|f_0\|$ = 33 (500×) and 66 (1000×); tsl θ = 0 and 0.0076. Errors after the failed step: ts1 0.074 / 0.267, ts0 0.062 / 0.191, tsl 0.601 / 0.172. tsl on strong 450×: 216 f / 50.9 s, 7.20e-5 (= ts1).
- **Verdict.** The failure is the first Newton solve from $u_0$ across the start layer, not the history.

### C1-7 Ramp starter tsr (hot bump)  [C1_pf_tsr vs GATE_TP]
- **What it does.** Steps of the scheme's own form at sizes $h_r, h_r, 2h_r, \dots, \Delta t/2$ over the first interval ($K=\lceil\log_2(M/h_{\rm ramp})\rceil$, $h_r=\Delta t/2^K$, $h_{\rm ramp}$ = 8 units). Step 1 uses the ts1 history at size $h_r$; each later ramp step has $N_{n-1}=N(t_0)$ exactly. The gate march then continues from $t_0+\Delta t$ with history $(u_0,f_0)$.
- **Steps / time.** M = 200, 500, 1000; K = 5 / 6 / 7; 30 scheme steps; $T=31M\Delta t_{\rm cond}$.
- **Error.** Scheme norm at the cell end; equal TIME vs the split cell of the same M.
- **Results.**

| M | tsr f (start + steps) | tsr wall | tsr error | RK3-start f / wall / error | ours ÷ split f / wall | split error ÷ ours |
|---|---|---|---|---|---|---|
| 200 | 89 + 314 = 403 | 10.4 | 1.69e-5 (+15 %) | 915 / 12.4 / 1.47e-5 | 4.33 / 6.81 | 10.0 |
| 500 | 117 + 338 = 455 | 12.9 | 3.59e-5 (+21 %) | 1833 / 18.7 / 2.98e-5 | 4.89 / 8.15 | 8.2 |
| 1000 | 154 + 365 = 519 | 16.7 | 5.78e-5 (+28 %) | 3368 / 31.2 / 4.53e-5 | 5.58 / 10.06 | 7.3 |

The first ramp step has G0 8e-4 (against 2090 at full Δt). Start-layer error after the first interval: 1.9e-4 / 3.3e-4 / 4.8e-4.
- **Verdict and corrections.** ADOPTED for the hot-bump family (14:56). The first 500× attempt recorded a KeyError 'Jfn' (incident 14:20); it was fixed, the entry quarantined and the cell rerun.

### C1-8 Ramp with $h_{\rm ramp}$ = 2  [C1_pf_tsr2]
- **Results.** 500×: 141 + 335 = 476 f, 13.2 s, 3.58e-5 (+20 %). 1000×: 174 + 364 = 538 f, 16.7 s, 5.75e-5 (+27 %). That is 21 / 19 more f than $h_{\rm ramp}$ = 8.
- **Verdict.** The start penalty is not the first ramp step; $h_{\rm ramp}$ = 8 stays.

### C1-9 Taylor–Green order check of the starters (ts1, ts2, tsr)  [C1_pf_tgv_*]
- **Goal.** Do the starters keep order 4 on a smooth case?
- **Case / steps.** TG 128³, pe_pfloor + T form; M = 10, 20, 40, 80 (Δt 1.02e-3 … 8.16e-3; $|x|_{\max}\approx$ 10 … 80; acoustic CFL 0.18 … 1.44).
- **Simulation time.** $t_0$ → 400 h. Starters: 40 / 20 / 10 / 5 scheme steps. RK3 start: start + 39 / 19 / 9 / 4.
- **Error.** Scheme norm at 400 h vs E17 h/4. Production orders from 20→40 and 40→80.
- **Results.**

| starter | 10× | 20× | 40× | 80× | slopes 20→40 / 40→80 | f at 10/20/40/80 | wall s |
|---|---|---|---|---|---|---|---|
| RK3 start (GATE_TP) | 1.30e-10 | 1.60e-9 | 4.26e-8 | 2.54e-7 | 4.73 / 2.58 | 1037 / 665 / 611 / 577 | 123.5 / 83.3 / 80.2 / 73.4 |
| ts1 | 4.82e-10 | 3.75e-9 | 5.16e-8 | 3.67e-7 | 3.78 / 2.83 | 1030 / 634 / 532 / 418 | 123.5 / 83.4 / 80.6 / 74.4 |
| ts2 | 1.67e-10 | 1.74e-9 | 3.16e-8 | 2.85e-7 | 4.18 / 3.17 | 1054 / 664 / 590 / 494 | 126.5 / 87.2 / 89.4 / 87.7 |
| tsr | 1.33e-10 | 1.61e-9 | 4.27e-8 | 2.58e-7 | 4.73 / 2.60 | 1050 / 672 / 590 / 476 | 125.9 / 87.0 / 86.1 / 77.6 |

All slopes recomputed and matching. They are production orders that move within the solve-error noise of these cells.
- **Verdict.** ts1 shows its one-step $O(\Delta t^3)$ defect (3.7× at 10×). tsr is order-safe (equal to the RK3 start within 1–2 %). On Taylor–Green no starter saves wall at ≤ 80× (RK3 f cost 0.054 s each against ~0.13 s per scheme f). Not proposed for Taylor–Green below 120×.

### C1-10 Heat-CG tolerance 1e-3 → 1e-2  [C1_pf_ts1_cg2 vs C1_pf_ts1]
- **Results.** strong 450×: 216 → 372 f, 51.1 → 98.3 s, inner its 87 → 231, error 7.19e-5. strong 90×: 713 → 1001 f, 110.7 → 146.2 s. weak 300×: 172 → 287 f, 40.8 → 69.3 s. Errors unchanged.
- **Verdict.** REJECTED. The weaker block multiplies the inner iterations. The first job was preempted after 3 steps (incident 14:05) and rerun on mit_normal.

### C1-11 Heat-CG tolerance 1e-3 → 1e-4 on ts1 (gate stop rule)  [C1_pf_ts1_cg4 vs C1_ts1; pe_run]
- **Results.** strong 450×: 203 f / 34.5 s vs 228 / 38.1 (−11.0 % f, −9.4 % wall), error 7.20e-5. weak 300×: 155 / 27.9 vs 181 / 30.8 (−14.4 %, −9.4 %). strong 90×: 713 / 97.9 vs 718 / 93.6 (+4.6 % wall). weak 90×: 270 / 39.2 vs 269 / 36.6 (+7.1 % wall). **strong 1000× FAILS at step 1** (floor), while the 1e-3 cell completes.
- **Verdict.** MIXED, not adopted. Rerun on the stall2g base (C1-14).

### C1-12 Heat-CG tolerance 1e-5 on ts1  [C1_ts1_cg5 vs C1_ts1]
- **Results.** strong 450×: 201 f / 37.1 s vs 228 / 38.1 (−12 % f, −3 % wall). 90×: 715 / 102.2 vs 718 / 93.6 (+9 % wall). weak 300×: 171 / 33.6 vs 181 / 30.8 (+9 % wall). weak 90×: 268 / 40.9 vs 269 / 36.6 (+12 % wall). Errors unchanged.
- **Verdict.** No; 1e-3 stays.

### C1-13 Heat block without the 6c Richardson correction  [C1_pf_ts1_norich vs C1_ts1]
- **Results.** strong 450×: FAILS at step 8 (non-finite) after 775 f / 158 s. strong 90×: 1775 / 225.3 vs 718 / 93.6. weak 300×: 800 / 155.4 vs 181 / 30.8. weak 90×: 496 / 62.8 vs 269 / 36.6. Errors where completed: unchanged.
- **Verdict.** REJECTED. The f ratio is 1.8–4.4×; the block's accuracy is what keeps the inner iterations at ~1 per pass.

### C1-14 Adopted heater base measured whole: pe_run + ts1 + T form + stall2g + band  [C1_hb]
- **Cases / steps.** strong 90×, 450×, 1000×, 1500× (4.203e-3); weak 90×, 300×, 540× (1.247e-2).
- **Results.**

| cell | f | wall s | error at end | deferred stalls |
|---|---|---|---|---|
| strong 90× | 2 + 716 = 718 | 95.3 | 1.42e-5 | 0 |
| strong 450× | 2 + 226 = 228 | 38.5 | 7.20e-5 | 0 |
| strong 1000× | 2 + 162 = 164 | 34.2 | 1.51e-4 | 0 |
| strong 1500× | 2 + 134 = 136 (6 steps) | 33.9 | 2.35e-4 | 2 |
| weak 90× | 2 + 272 = 274 | 38.0 | 1.01e-4 | 1 |
| weak 300× | 2 + 182 = 184 | 31.5 | 3.45e-4 | 2 |
| weak 540× | 2 + 180 = 182 (5 steps) | 36.9 | 6.0e-4 | 3 |

The cells are bit-identical to C1_ts1 where no stall occurs; wall is within 1–4 %. Equal error vs the split (start included): strong 3.00 / 4.40 (90×), 2.47 / 3.29 (450×), 2.75 / 3.87 (1000×), 2.96 / 4.48 (1500×); weak 4.89 / 6.08 (90×), 7.92 / 8.99 (300×). 540× is outside the split curve.
- **Verdict.** New ceilings: strong ≥ 1500 h and weak ≥ 540 h. Larger steps do not help at equal error (the split's error slope is 1.7 against our 1.0 at large steps).

### C1-15 Heat-CG 1e-4 on the adopted base  [C1_hb_cg4 vs C1_hb] — **[UNREPORTED]**
- **Goal.** Repeat C1-11 with stall2g (one change: τ_cg 1e-3 → 1e-4).
- **What it does / case.** As C1-14. Job 25518542, node3205, finished 2026-10-10 16:13 EDT. The 90× cells were not in the ladder.
- **Results** (from `results/C1_hb_cg4/entries`; ratio = arm ÷ C1_hb).

| cell | arm f | arm wall s | arm error | base f / wall / error | f ratio | wall ratio | deferred |
|---|---|---|---|---|---|---|---|
| strong 450× | 2 + 201 = 203 | 34.9 | 7.2018e-5 | 228 / 38.5 / 7.2003e-5 | 0.890 | 0.906 | 0 |
| strong 1000× | 2 + 131 = 133 | 27.5 | 1.5173e-4 | 164 / 34.2 / 1.5138e-4 | 0.811 | 0.804 | 2 |
| strong 1500× | 2 + 108 = 110 | 28.0 | 2.3605e-4 | 136 / 33.9 / 2.3522e-4 | 0.809 | 0.826 | 3 |
| weak 300× | 2 + 179 = 181 | 32.8 | 3.4561e-4 | 184 / 31.5 / 3.4548e-4 | 0.984 | 1.041 | 4 |
| weak 540× | 2 + 198 = 200 | 42.9 | 5.9917e-4 | 182 / 36.9 / 5.9987e-4 | 1.099 | 1.163 | 8 |

- **Verdict (new).** With stall2g, 1e-4 no longer fails the strong heater at 1000 h. It saves 10–19 % f and wall on the strong heater at end errors within +0.4 %. On the weak heater it is neutral to worse (540×: +10 % f, +16 % wall, 8 deferred stalls). This is mixed per family. It has not been adopted, and nobody has ruled on it.

### C1-16 Profile of one heater step (cProfile)  [C1_prof]
- **What it does.** pe_pfloor + ts1, strong heater 90×, 6 steps under cProfile (job 25508676).
- **Results** (LOG 14:06, report §7). 84 heat-preconditioner factor solves in 7 steps (12 per step, 3 per application) carry ~3 s of host-blocking time, the largest non-compile item. Compile time is 18 s, warm-up only. One step = 1.09 s: heat block 0.37 s (2 applications × 0.185 s), two true residuals 0.31 s, G0 0.10 s, chord + Horner 0.17 s.

### C1-17 FFT-preconditioned heat CG: numpy model and hot-bump GPU smoke  [C1_hot_fft vs C1_pf_tsr] — GPU cell **[UNREPORTED]**
- **What it does.** Heat-block factor COCG with $M^{-1}=W_h^{-1}A^{-1}W_h^{-1}$. A is the constant-coefficient operator at the mean face κ / mean D, diagonal in Fourier space. $W_h=\sqrt{{\rm diag}\,S/{\rm diag}\,A}$. Same tolerance 1e-3, same factors, same Richardson correction (`c1_gate.heat_pc_install`). Numpy symbol check 1.5e-15.
- **Numpy model** (32³/64³, κ = 0.216 T³ with a hot spot ×3 / ×9, tol 1e-3): Jacobi 14–69 its → FFT 4–21 its at stiff settings, equal at mild ones.
- **GPU (hot bump 500×, tsr, pe_pfloor + T form; job 25520711, node4505).** 115 + 328 = **443 f**, 3.8 + 9.6 = **13.4 s**, error **3.5921e-5**, against the baseline's 455 f, 12.9 s, 3.5939e-5. CG its real + complex 4168 + 11085 = 15253 against 6285 + 16343 = 22628 (−33 %).
- **Verdict (new).** CG iterations fall by a third, f falls 2.6 %, and wall RISES 3.9 % on this small 64³ case. The heater and Taylor–Green arms (C1_hb_fft, C1_tgv_fft) have only a config on the laptop and no entries.

### C1-18 S0 relative clause 1e-6 → 1e-7 on Taylor–Green P3 64³  [C1_tgvm_s07 vs E30 OURS] — comparison **[UNREPORTED]**
- **Goal.** Smooth cases at small M are solve-limited. Does a tighter S0 clause lower the error?
- **What it does.** One change: S0 accepts at $\|G\|\le10^{-7}\|G_0\|$ (patched on the original E15 rule; the clause label in the records stays "S0_rel1e-6"). pe_pfloor + T form, RK3 start, gate rule otherwise.
- **Case / steps.** Taylor–Green P3 64³, h = 2.7306e-4; M = 1, 2, 5, 10.
- **Simulation time.** $t_0$ = 0.300147 → 400 h (T = 0.409369); start + 399 / 199 / 79 / 39 steps.
- **Error.** Scheme norm vs E30's RK3 h/4 reference at 400 h.
- **Results** (job 25519608, node3600).

| M | s07 f | s07 wall | s07 error at 400 h | E30 OURS f / wall / error | clauses s07 / OURS |
|---|---|---|---|---|---|
| 1 | 6 + 5586 = 5592 | 103.5 | 2.0345e-11 | 5592 / 98.9 / 2.0345e-11 | S0 399 / S0 399 |
| 2 | 9 + 2786 = 2795 | 51.7 | 1.9839e-10 | 2795 / 50.5 / 1.9839e-10 | S0 199 / S0 199 |
| 5 | 18 + 1816 = 1834 | 36.4 | 2.1255e-10 | 1658 / 32.1 / 2.1273e-10 | E1 79 / E1 57 + S0 22 |
| 10 | 33 + 1080 = 1113 | 24.2 | 3.4296e-9 | 1113 / 22.9 / 3.4296e-9 | E1 39 / E1 39 |

- **Verdict (new).** No effect at 1×, 2× and 10×: the results are bit-identical, because the accepted iterates already sat below 1e-7‖G0‖. At 5× it costs +10.6 % f and +13 % wall for a −0.09 % error change. The lever does nothing on this case. `C1_starter_tables.md` lists this folder with "baseline not run" and an "error at window end" of 3.05e-9 at 10×; that value is the error at **310 h**, not 400 h (see Discrepancies). The companion arms (E1 factor 0.1 → 0.03 on P3 64³; both levers on TG 128³) have configs only and no entries.

### C1-19 One-pass acceptance diagnostic  [C1_ts1_op2]
- **What it does.** Stop-rule DIAGNOSTIC: accept after pass 1 if $\|G_1\|\le10^{-2}\|G_0\|$.
- **Result.** The first attempt was VOID: a context OOM on preemptable node4402 (incident 15:10); the entry was quarantined. The rerun on mit_normal (25519378) has no entry on the laptop.

---

## B.3 Queued or run with no result on the laptop (ORCD down since 2026-10-12 10:59 EDT)
- O2: freeze full marches, weak heater 20× / 10×, s2gfz vs stall2g (jobs 25520735/36); R1's blast 64³ 1× through `o2_e30.py` (25520737); provisional-base stall2g ceilings, strong 1000/1500/2250 h, weak 400/540/675/900 h, hot 1000/3000 (25520738–46); long Taylor–Green reference TR (1600 h, 25520747) and TL 300/400/600/800× (25520748–51); θ = 0.7 blend in 3D (S7); Taylor–Green 64³ resolution (S64); oracle Lref1; heat-CG 1e-5 per family on the base; SD2 numbers.
- C1: C1_ts1_op2 rerun; C1_hb_fft; C1_tgv_fft; C1_tgv_s07; C1_tgv_e1f03; C1_tgvm_e1f03.

## B.4 Count
53 test subsections: 34 for O2 (O2-19 has no data) and 19 for C1. B.3 lists the queued items that have no result.

---

## Discrepancies

1. **TGV P3 64³ "window end" error mislabelled (C1_starter_tables.md).** `c1_tables.py` sets end = 31·M for any case missing from its K map. So the 10× "error at window end 3.05e-09" is the error at 310 h. The entry gives **3.430e-9 at 400 h**. The 1×/2×/5× rows show "—" for the same reason. The baseline is printed "not run", although the E30 OURS cells exist (C1-18). This is the same class as the incident "orders computed from errors at different end times".
2. **C1_cost_decomposition.md §1** says "85–99 % of our f (and 50–99 % of our wall)". Its own table gives 81–98 % of f and 51–92 % of wall on the large-step cells. LOG 13:35 says 81–98 %.
3. **LOG 02:13 heat-CG line** says "Taylor–Green 20×: 600 f vs 665, wall 73 s vs 55 s". This compares steps-only f (600) with total f (665), and a step wall with another cell's wall. On one accounting it is 600 vs 602 step f and 73 vs 67 s step wall, which is the LOG 13:30 version.
4. **O2_lane_report §3 / findings item 12** give "3.5–9× the split in f (start excluded)". That is the range of the five rows chosen. The full GATE_ST tables give accounting-(b) ratios of **2.43–16.4** (16.43 = weak heater vs the split's own max; 2.43 = strong 450× at our error).
5. **Weak heater 400× stall2 error "at 2000 h"** (findings items 9 and 10). With the RK3 start and 5 steps, the cell ends at ⌊2700/400⌋·400 = 2400 h. Either the quoted time is wrong or 2000 h is the last reference checkpoint. The entry is on ORCD only; not checked.
6. **C1_pf_tsr2:** LOG says "21 / 20 f more" than h_ramp 8; the tables give 476 − 455 = 21 and 538 − 519 = **19**.
7. **norich:** LOG says "any cheaper-but-weaker block loses 2–5×"; the measured f ratios are 1.84–4.42 (weak 90×: 1.84).
8. **Hot-bump starters:** LOG 14:06 says "ts1, ts0, tsl all FAIL step 1 by the floor rule". That holds for pe_pfloor. The pe_run ts1 1000× cell (C1_ts1) failed with clause **non-finite**, not the floor.
9. **θ-blend stability map (O2-16):** the map's numbers are not reproducible from `code/`. `o2_h5_stab.py` covers only θ ∈ {0, 1} and |z_N| ≤ 3.
10. **1D heated pulse h5 f counts:** 10680 / 14596 f at M = 16 / 8 (θ = 0.7: 10578 / 20480), against ≤ 4036 at M = 4 / 2 and about 600–1100 for the entropy wave. The cause is not recorded.
11. **Corrections already applied (listed for completeness):** item 9/10 costs were steps-only (item 12); fdacc ε 1e-5 reference void (fdacc2 stands); stamps of items 2–6 replaced by commit times; Lref1 / S64 entries void (no GPU); C1_ts1_op2 void (OOM); C1_pf_tsr 500× KeyError entry quarantined. Every quoted order and ratio was recomputed from the tabled errors and f. All match to rounding except items 1–7 above.

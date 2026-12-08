# Part C: the laptop 1D acoustic-factor study (E28, forms F1 / F2 / F3)

Scope: every test of `experiments/E28_acoustic_factor_F123` (streams T0, T1, T2, T3, T4, T6, T7, T8, T9 and the
coordinator's checks). T5, the 16³ copy, was never run; its 3D work went to lane A1 (E29, Part D).
Laptop only (Intel Core Ultra 7 255U, 12 cores / 14 logical, 16 GB, Windows 11), numpy/scipy, float64 / complex128,
no positivity clipping anywhere.

Sources, all read for this part: `spec/E28_spec.md` (with amendments 1 and 2), `spec/COMMON_RULES.md`, `spec/BRIEF_*.md`
(T0_T6, T1, T2_T3, T4, T7, T8, T9_phase2), `report/T0.md` … `report/T9_phase2.md`, `report/T6_cost_128.md`,
`report/E28_final_status.md`, `LOG.md` (797 lines), `results/T*/` tables and JSON, the code in `code/`,
`experiments/E11_overnight_autonomy/report/ALL_RUNS_TABLE.md` rows E28-T0 … E28-T9, and
`docs/INCIDENT_LOG.md` (repo root of qg-closure), entry "2026-10-09/10 [E28 acoustic factor, laptop]".

Number of tests described below: **58** (subsections C.1.1 … C.10.3).

---

## C.0 Definitions used throughout Part C (read once)

### C.0.1 Gas, grid and heat model

- Domain: periodic [0, 1); N = 128 cells, Δx = 1/128 for every real-state test. Exceptions are stated per test:
  constant-coefficient symbols (no grid, Δx symbolic), dense checks at N = 64, algebra checks at N = 64 / 128 / 256.
- Gas of the E13 1D mirror: γ = 5/3, R = 0.6, so c_v = R/(γ−1) = 0.9.
- Flux f: **linear** reconstruction weights (the optimal WENO weights d = 1/10, 6/10, 3/10, i.e. upwind-5) inside
  the characteristic-primitive reconstruction, HLLC flux, plus heat conduction on the energy row
  (`e28_precond.f_lin` = E13 `euler1dh.f_full(..., recon=linear5_left)`).
- Heat: conductivity κ = κ₀ T³. The heat operator acts on the temperature T = (E − m²/(2ρ))/(ρ c_v), with a
  4th-order face gradient and a central-4 face κ (E13 `HeatJac`). Its symbol (T0) is
  $G(\theta) = -\tfrac{\sin(\theta/2)}{6}\,(27\sin(\theta/2) - \sin(3\theta/2))$: diagonal −27/12, grid-scale value −14/3.
- **Heat ratio** of a real state = h_ac / h_heat, with
  $h_{ac} = 0.9\,\Delta x/\max(c+|u|)$ and $h_{heat} = 0.9\cdot 2.51/|\lambda_{heat}|_{max}$; κ₀ is set so that the
  ratio is exactly 0, 30 or 1000 (`_kap0_for_ratio`: κ₀ = 0.9·2.51·ratio/(h_ac λ₁), λ₁ = |λ_heat|max at κ₀ = 1).
- **Symbol heat parameter** (T0, T7, T8 symbols only): $r_h = |\lambda_{heat}|_{max}\,\Delta x / c$ (E18's
  definition). This is a different normalisation from the heat ratio (see Discrepancies, item D12).

### C.0.2 Step sizes, CFL, M and heat stiffness

- **Acoustic CFL** = Δt · max(c + |u|) / Δx, the maximum taken at U0 (COMMON_RULES 7).
- **h_RK3** in E28 = min(h_ac, h_heat), i.e. SSP-RK3 at **CFL 0.9** on the acoustic limit and 0.9·2.51/|λ_heat|max
  on the heat limit (E13 `problems.steps`). This is not the shared CFL-0.5 definition of the coordinator's SPEC.
- **M = Δt / h_RK3**. With the definitions above: M = CFL/0.9 = 1.11·CFL without heat, 33.3·CFL at heat 30,
  1111·CFL at heat 1000.
- **Heat stiffness** $|x|_{max} = \Delta t\,|\lambda_{heat}|_{max} = 2.51 \times \text{ratio} \times \text{CFL}$, i.e.
  75.3·CFL at heat 30 and 2510·CFL at heat 1000 (derived from the definitions; it matches the values tabled in
  `results/T8/T8_heatblock_reconcile.md`: 75.3 / 150.6 / 301.2 / 602.4 at CFL 1 / 2 / 4 / 8).

### C.0.3 The 1D states (from `e28_precond.build_state`, values from `results/T2/T2_tables.md`)

Wave: $\rho = 1 + a\cos kx$, $m = \rho u$ with $u = \mathrm{Mach} + a c_0\cos kx$, $p = 0.6 + a c_0^2\cos kx$, a = 1e-2,
c₀ = 1, k = 2π·4 (32 cells per wavelength, 4 wavelengths). Spot: $\rho = 1 + 0.2\exp(-(d/0.05)^2)$, d = periodic
distance to x = 0.5, p = 0.6, u = Mach (uniform). Sod (T2/T3 only): ρ = 1, p = 1 on [0.25, 0.75), ρ = 0.125, p = 0.1
elsewhere, u = 0 (a periodic double shock tube).

| state | Mach | heat ratio | κ₀ | max(c+\|u\|) | h_RK3 | Δt at CFL 1 |
|---|---|---|---|---|---|---|
| wave at rest, no heat | 0 | 0 | 0 | 1.0132 | 6.9394e-3 | 7.710e-3 |
| wave at rest, heat 30 | 0 | 30 | 0.1146 | 1.0132 | 2.3131e-4 | 7.710e-3 |
| wave at rest, heat 1000 | 0 | 1000 | 3.818 | 1.0132 | 6.9394e-6 | 7.710e-3 |
| density spot at rest, heat 30 | 0 | 30 | 0.1135 | 1.0000 | 2.3437e-4 | 7.812e-3 |
| wave in Mach-0.3 flow, no heat | 0.3 | 0 | 0 | 1.3132 | 5.3542e-3 | 5.949e-3 |
| wave in Mach-0.3 flow, heat 30 | 0.3 | 30 | 0.1485 | 1.3132 | 1.7847e-4 | 5.949e-3 |
| wave in Mach-0.7 flow, no heat | 0.7 | 0 | 0 | 1.7132 | 4.1041e-3 | 4.560e-3 |
| wave in Mach-0.7 flow, heat 30 | 0.7 | 30 | 0.1937 | 1.7132 | 1.3680e-4 | 4.560e-3 |
| moving spot (u = 0.3), heat 30 | 0.3 | 30 | 0.1475 | 1.3000 | 1.8029e-4 | 6.010e-3 |
| Sod, no heat | 0 | 0 | 0 | 1.2910 | 5.4464e-3 | 6.052e-3 |
| Sod, heat 30 | 0 | 30 | 0.007729 | 1.2910 | 1.8155e-4 | 6.052e-3 |

Δt at any other CFL = CFL × (the last column). Other states, used only where stated: the E13 "heater" (temperature
contrast 500; T4 tasks 2–3), six random / rough / real states (T6, T7 algebra), a pure 1 % velocity ripple with
uniform ρ and p (T7/T8 dense probes), and a variable velocity u = Mach·c·sin 2πx with mean 0 (T9).

### C.0.4 The implicit-slope step as coded (`e28_precond.F8w / Lhs8w / A8w`)

With X = Δt L (L = exact heat Jacobian at uₙ), N(u) = f(u) − L u, and Ṅ(u) = J(u) f(u) − L f(u) (the J f product by a
forward difference with ε = 1e-7 (1 + ‖u‖)/‖f(u)‖), the step solves G(u) = 0 with

$$E(X)\,u - \Delta t\,EW_{n+1}(X)\,N(u) - \Delta t^2\,EW_d(X)\,\dot N(u) \;=\; P(X)\,u_n + \Delta t\,EW_n(X)\,N_n + \Delta t\,EW_{n-1}(X)\,N_{n-1},$$

every polynomial applied by Horner in X with the weight set's ascending coefficients. The linearised form (T9 linear
scheme, K = Δt(J − L)) is $[E - EW_{n+1}K - EW_d K(X+K)]\,u_{n+1} = [P + EW_n K]\,u_n + EW_{n-1}K\,u_{n-1}$.

- **Weight set "option B"** (default, from E8): E(x) = (1 − γx)⁵ with γ = 0.2780538411364523;
  EW_{n+1} = (0.604167, −0.627454, 0.226916, −0.018450, 0.001662); EW_d = (−0.125, 0.115450, −0.032928, 0.001662);
  EW_n = (0.416667, −0.279279, 0.020292); EW_{n−1} = (−0.020833, 0.016464, −0.002537);
  P = (1, −0.390269, −0.117130, 0.029697, 0.011438) (ascending powers of x).
- **Weight set "pe_pfloor"** (T9 only; E27 `results/O1/sets/pe_pfloor.json`): E has five distinct poles
  1.1128 ± 5.1393i, 4.1570, 3.4495 ± 2.5054i; EW_{n+1}(0) = 29/48 and EW_d(0) = −1/8 are unchanged.
  "pe_run" (T9 addendum only) is another E27 set.
- **Inner-operator factor** μ(z) = 1 − a₁z + a₂z², a₁ = EW_{n+1}(0) = 29/48, a₂ = −EW_d(0) = 1/8;
  roots (the shifts) r₁,₂ = 2.416667 ± 1.469599 i, the same for both sets.
- **Chord** (production "A8"): A v = Σ_k X^k [E_k v − Δt W1_k (Jv − Lv) − Δt² Wd_k (J(Jv) − L(Jv))], with J v by a
  forward difference of the linear-weight f at uₙ, ε = 1e-7 (1 + ‖uₙ‖)/‖v‖ (FD "products").
- **Start**: u₋₁ = U0; u₀ = SSP-RK3 over Δt in ⌈Δt/(h_RK3/2)⌉ substeps (3 f per substep). Same start for every arm.
- **Predictor**: exact-L SBDF2 on the energy row: b = (2/3)(2uₙ − ½uₙ₋₁ + Δt(2Nₙ − Nₙ₋₁)); the energy row solved with
  (I − (2/3)Δt L_EE) by FGMRES(10) to 1e-3 with a heat-CG conditioner.
- **Outer iteration** (`Step28.run`): passes k = 1 … 10; each pass one GCRO(10) solve A δ = G_k to τ_in (3e-2 at rest,
  3e-3 in flow and for Sod), inner cap 100; kept space (U, C), A U = C, carried across the step's passes ("carry");
  reuse item 2 off.
- **Stop rule "guarded E1"** (E18 `E1Rule1D` + E25 guard): with d_k = ‖δ_k‖, ρ_k = d_k/d_{k−1},
  ŝ = ρ_k d_k/(1 − ρ_k) if ρ_k < 0.9:
  - E1: accept if ŝ ≤ 0.1·e_est **and** ‖G_k‖ ≤ 1e-3‖G₀‖ (the guard; a refusal is counted otherwise);
  - accept if ‖G_k‖ ≤ 1e-6‖G₀‖;
  - floor: at the first pass with ‖G_k‖ ≥ 0.9‖G_{k−1}‖, floor = min over passes of ‖G‖; if floor ≤ 1e-3‖G₀‖, accept
    once ‖G_k‖ ≤ 10·floor ("10 × floor clause"); if floor > 1e-3‖G₀‖, the step FAILS ("floor").
  - **stall2g** (T9 option `s2g`, from E27 lane O2): the floor is registered only after TWO consecutive passes without
    a 10 % decrease; fail at once if ‖G_k‖ > 10‖G₀‖ or non-finite ("divergence guard").
  - **E25 floor band** (T8 option): if the step would fail with 1e-3 < floor ≤ 2e-3‖G₀‖, one rescue pass at τ_in/10.
- **GCRO true-residual check**: at every convergence claim compute ‖b − Aδ‖/‖b‖ (one extra A product). Modes:
  "restart" (continue from the true residual if it exceeds τ; the E28 rule from 2026-10-09 23:53 until 15:32 on
  10-10), "monitor" (log it, count claims above 1.5 τ, no restart; default since 2026-10-10 15:32), "off".
  This was the main thread's standing rule, not a ruling by Sanaa (LOG correction 2026-10-10 02:48).
- **Scaled variables**: every Krylov solve runs on the production norm's per-field weights w (Krylov vector = δ·w).

### C.0.5 The preconditioners (the object under test)

- **H** (heat-only, production "κ′ 6c"): one factor per pole of E (option B: five factors (I − γΔt L)). Each factor:
  energy-row Jacobi-CG on $D_{cv}y - g\,L_k y = r_E$ (frozen κ, D_cv = ρc_v) to tolerance τ_cg (1e-3 production),
  then ONE Richardson correction with the exact L: corr = r − (z − gLz), z_E += D_cv·CG(corr_E). ρ and m pass through.
  At κ₀ = 0, H = I.
- **Acoustic operator** $L_{ac}x = -D_6(\hat A x)$ with D6 the central 6th-order derivative (symbol i s6(θ)/Δx,
  $s_6 = (45\sin\theta - 9\sin 2\theta + \sin 3\theta)/30$) and the heat-consistent matrix
  $$\hat A_0 = \begin{pmatrix}0&1&0\\ w\,c_T^2 & 0 & (1-w)(\gamma-1)\\ 0 & (1-w)h + w e & 0\end{pmatrix},\quad c_T^2 = p/\rho,\; e = \tfrac{p}{(\gamma-1)\rho},\; h = \tfrac{\gamma p}{(\gamma-1)\rho},$$
  blend $w = s/(1+s)$, $s = \Delta t\,|\mathrm{diag}\,L_{EE}|$ (the stencil diagonal; symbol s = Δt κ (27/12)/(Δx²ρc_v)).
  Coefficients α = w c_T², β = (1 − w)(γ − 1), η = (1 − w)h + w e. B = Δt L_ac.
- **F1** ("product at rest"): $M = E(X)\,\mu(B_1)$, applied as $M^{-1}r = \mu(B_1)^{-1}[H^{-1}r]$, B₁ with Â₀ at rest.
- **F2** ("Doppler-aware product"): the same with $\hat A = T(u)^{-1}(\hat A_0 + uI)\,T(u)$,
  $T(u)(\delta\rho, m, \delta E) = (\delta\rho,\; m - u\,\delta\rho,\; \delta E - u\,m + \tfrac{u^2}{2}\delta\rho)$.
  F2 = F1 at u = 0 and F2 = the Euler flux Jacobian at w = 0 (self test 2e-16).
- **F3(k)** ("coupled"): k inner GMRES iterations (x₀ = 0, scaled variables, right-preconditioned by F1 or F2) on
  $$A_{lin} = E(X) - EW_{n+1}(X)\,B - EW_d(X)\,B\,(X + B).$$
  Spec arm after amendment 1 ("F3ad"): B **adiabatic** (w = 0) inside A_lin only; the base keeps its heat-consistent B.
  The heat-consistent-B F3 ("F3k") is a secondary arm. F3 is a variable preconditioner, so the outer GCRO is flexible.
- **ALIN / ALINad**: A_lin⁻¹ applied exactly by a dense LU (heat-consistent / adiabatic B). Verification ceiling only.
- **μ⁻¹ by complex shifts.** Two-solve form (every table written before 2026-10-10 14:46):
  $\mu(B)^{-1}q = [(B - r_1)^{-1}q - (B - r_2)^{-1}q]/(a_2(r_1 - r_2))$.
  One-solve form (Sanaa's ruling, library default from 14:46 on 10-10): for real B and real q,
  $\mu(B)^{-1}q = \mathrm{Im}[(B - r_1)^{-1}q]/(a_2\,\mathrm{Im}\,r_1) = (8/\mathrm{Im}\,r_1)\,\mathrm{Im}[(B - r_1)^{-1}q]$.
- **Shifted solve, F1 (at rest)**: eliminated to one complex scalar equation on m:
  $S\,m = -p_m/r + (\Delta t/r^2)\,D(\alpha p_\rho + \beta p_E)$, $S = I - g^2 D(\alpha D + \beta D\eta)$, g = Δt/r;
  back-substitution δρ = −(p_ρ + ΔtDm)/r, δE = −(p_E + ΔtD(ηm))/r. Scalar solver Jacobi-COCG to τ_S.
- **Shifted solve, F2**: δρ is slaved to m; the energy row is an advection-shift equation P δE = …,
  P = rI + Δt D((1+β)u ·); the reduced operator on m is a Schur complement with ONE nested scalar P⁻¹ per S matvec
  (1D: banded LU). Scalar GMRES to τ_S (T6's GMRES with unitary complex Givens rotations).
- **Candidate (a)** (T7): $L_{ac}^{(a)}x = -D_6(\hat A x) + \tfrac{1}{60\Delta x}\delta^6(|\hat A|\,x)$, symbol
  $-(i s_6/\Delta x)\hat A - (d_6/\Delta x)|\hat A|$, $d_6 = \tfrac{2}{15}(1-\cos\theta)^3$, |Â| the Roe matrix of Â
  itself. At w = 0 with the boost, (a) is exactly the linear-weight J (3.7e-15). "F2(a)" = μ(B_a)⁻¹H⁻¹;
  "F3adA-k2-F2(a)" (= "P" in T8) = F3, k = 2, with (a) at w = 0 in A_lin and F2(a) as base.
- **TH** (T8, temperature-form heat block): each factor (I − gL)⁻¹ inverted by the exact block-triangular inverse in
  temperature variables: ρ and m pass, $\delta E = M_{EE}^{-1}(r_E - e_T) + e_T$,
  $e_T = u\,\delta m - \tfrac12 |u|^2\delta\rho + c_v T\,\delta\rho$ (as written in report/T8). E-row CG 1e-3.
  "P+TH" = P with TH in place of 6c.

### C.0.6 Error norm, reference, costs, flags

- **Error** (every march): rel_err (E13/E18) =
  $\sqrt{\tfrac13\sum_{q\in\{\rho,m,E\}} \frac{\sum_i |u_{q,i} - u^{ref}_{q,i}|^2}{\sum_i |u^{ref}_{q,i} - \overline{u^{ref}_q}|^2}}$
  over all 128 cells, at the cell's end time T = 31Δt (checkpoints after steps 10 / 20 / 30 stored).
- **Reference**: SSP-RK3 at hb = min(h_RK3/4, Δt at CFL 1/32), run in lockstep with 2hb; self-estimate
  e_ref = ‖u(2hb) − u(hb)‖/7. It uses the primitive linear reconstruction (equal to the characteristic one when the
  weights are linear; agreement 1e-15 … 7e-12 of max|f|); never costed. hb and e_ref per state are in
  `results/T2/T2_tables.md` (e.g. heat 30 states: hb = 0.2451 h_RK3, 134 912 base steps; e_ref at T(CFL 32) from
  2.6e-8 to 6.5e-5, see D8).
- **"Stable"** = 30 steps accepted under guarded E1, no capped inner solve, and err ≤ 0.1 (E18 criterion).
  "Largest guarded step" = largest CFL with all 30 steps accepted (capped passes allowed).
- **Costs**: raw f = evaluations of the linear-weight f, including the RK3 start in our cells (start = 3⌈Δt/(h_RK3/2)⌉ f).
  Heat-CG matvecs, complex shifted solves, scalar S matvecs, A_lin matvecs and L x products are counted separately.
  w_S = wall(one complex scalar S matvec)/wall(one f). t_f = wall of one production f at 128³ (T6 cost page).
  Walls are perf_counter seconds, single thread.
- **Wall flags**: every wall measured after about 15:30 on 2026-10-09 is **loaded** (shared laptop, about 93 % CPU,
  later RAM-starved); every wall of a cell active 2026-10-10 04:03–13:04 is **void** (laptop asleep).
  No quiet-window re-timing was ever possible (final status).

---

## C.1 Stream T0: symbol reconciliation

### C.1.1 The surviving symbol table (min Re eig of the preconditioned chord)

**Goal.** One definition set and one table of how well each form preconditions the chord, replacing Sanaa's and
E18's conflicting tables.

**What it does.** Constant-coefficient 1D Fourier symbols of M⁻¹A (3×3 per wavenumber). No time stepping; Δt enters
only through CFL. Number per cell = min over θ ∈ (0, π] (1024 points) of min Re eig(M⁻¹A); also max |eig| and
spread = max|eig|/min|eig|. Negative = indefinite (GCRO stalls), near 0 = slow.

**Equations.** $J(\theta) = -(i s_6/\Delta x)\,A(u) - (d_6/\Delta x)\,|A(u)|$ (linear-weight upwind-5 + HLLC linearised
at a uniform state; A(u) = Euler flux Jacobian at the local u, |A| = R|Λ|R⁻¹ Roe matrix). Chord
$A = E(X) - \Delta t W_1(X)J - \Delta t^2 W_d(X)J(J+L)$. Forms: heat-only M = E(X); F1 M = E(X)μ(B₁); F2 M = E(X)μ(B₂);
F3-exact M = A_lin with adiabatic B at rest ("F3/F1") or boosted ("F3/F2"). Heat symbol on T with ρ- and
m-columns (energy row = κG/Δx² [u²/(2ρc_v) − T/ρ, −u/(ρc_v), 1/(ρc_v)]).

**Case and grid.** Uniform background ρ = 1, p = 0.6 (T = 1, c = 1), u = Mach·c; Mach {0, 0.3, 0.7} × r_h {0, 30, 1000}.
No grid (symbol); κ from r_h via |λ_heat|max = κ(14/3)/(Δx²ρc_v).

**Time steps.** CFL (c+|u|) ∈ {0.5, 1, 2, 3, 4, 6, 8, 12, 16}. Heat stiffness in the symbol: x = Δt|λ| = CFL·r_h·c/(c+|u|).
M × h_RK3: not defined (no state). A c-alone CFL table is given separately (labelled).

**Simulation time.** None (no march).

**Error.** None; the quantity is an eigenvalue bound. Consistency: FD columns of the real f vs analytic J: 3.7e-8 at
Mach 0 / 0.3 / 0.7; analytic heat symbol vs the code's dense heat Jacobian: 1e-15.

**Cost.** 4 min wall (whole T0, loaded status not stated).

**Results** (cell = heat-only / F1 / F2 / F3/F1 / F3/F2; full table incl. CFL 3 and 6 in `results/T0/T0_tables.md`):

| Mach | r_h | CFL 1 | CFL 4 | CFL 8 | CFL 12 | CFL 16 |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.81/1.00/1.00/1.00/1.00 | −3.20/1.00/1.00/1.00/1.00 | −17.0/0.92/0.92/0.92/0.92 | −40.5/0.00/0.00/0.00/0.00 | −73.6/−1.63/−1.63/−1.63/−1.63 |
| 0 | 30 | 0.86/0.91/0.91/0.96/0.96 | −2.26/0.57/0.57/0.84/0.84 | −13.2/0.42/0.42/0.76/0.76 | −32.0/0.35/0.35/0.37/0.37 | −58.5/−0.78/−0.78/−0.90/−0.90 |
| 0.3 | 0 | 0.81/0.96/1.00/0.96/1.00 | −3.20/0.60/1.00/0.60/1.00 | −17.0/−0.17/0.92/−0.17/0.92 | −40.5/−2.03/0.00/−2.03/0.00 | −73.6/−4.80/−1.63/−4.80/−1.63 |
| 0.3 | 30 | 0.86/0.83/0.97/0.99/1.00 | −2.31/0.10/0.69/0.81/0.97 | −13.5/0.02/0.23/0.60/0.94 | −32.6/0.01/−0.01/0.40/0.38 | −59.7/−0.83/−1.08/−0.02/−0.85 |
| 0.3 | 1000 | 0.86/0.17/0.95/0.98/0.98 | −2.29/0.00/0.67/0.81/0.94 | −13.5/0.00/0.19/0.58/0.91 | −32.6/0.00/−0.02/0.38/0.38 | −59.7/0.00/−1.05/−0.04/−0.85 |
| 0.7 | 0 | 0.81/0.87/1.00/0.87/1.00 | −3.20/0.06/1.00/0.06/1.00 | −17.0/−3.19/0.92/−3.19/0.92 | −40.5/−9.78/0.00/−9.78/0.00 | −73.6/−19.3/−1.63/−19.3/−1.63 |
| 0.7 | 30 | 0.85/0.81/0.95/0.97/1.00 | −2.41/0.12/0.14/0.54/0.98 | −13.8/0.02/−0.39/−0.21/0.95 | −33.1/−2.69/−1.20/−0.56/0.38 | −60.5/−8.33/−2.43/−1.01/−0.84 |

Example spreads at Mach 0.3, r_h 30, CFL 8: F1 1327, F2 29, F3/F2 14. At-rest cap of F1 (CFL 6/8/10/12/14/16):
r_h 0: 1.00/0.92/0.55/0.00/−0.73/−1.63; r_h ≥ 30: 0.48/0.42/0.38/0.35/−0.03/−0.78. Minimum at θ ≈ 0.92–0.95π.

**Verdict and later corrections.** At rest F1 = F2 exactly; in flow F1 is wrong-footed by Doppler; F3/F2 is the only
form ≥ 0.90 to CFL 8 in every class; every form turns negative between CFL 12 and 16 (grid-scale dissipation
mismatch, confirmed by C.2.3 and fixed without heat by T7). Identities hold: at r_h = 0, F1 = F3/F1 and F2 = F3/F2;
at Mach 0, F1 = F2. Replaces Sanaa's tables 1–2 (spec/E18_spec.md) and E18 tables 1.1–1.2. No later withdrawal.

### C.1.2 Ladder of single definition swaps (Sanaa's Mach-0.3 table vs E18's)

**Goal.** Explain line by line why Sanaa's table 2 (heat-consistent product at r_h 30: 0.95 / 0.85 / 0.56 / 0.44 at
CFL 1/2/4/8) and E18's (0.72 / 0.28 / 0.05 / 0.01) disagree.

**What it does.** Reproduces E18's set digit for digit, then applies one definition swap at a time and cumulatively:
(a) γ = 1.4; (b) CFL with c alone; (c) heat Jacobian linearised at u = 0 (δT = δE/(ρc_v) − Tδρ/ρ, no kinetic terms);
(d) w from the grid-scale heat eigenvalue (s × 56/27); (e) heat 1.69× stiffer (fitted, not identified);
(f) A_lin with the adiabatic B.

**Equations.** As C.1.1, with the swapped definitions.

**Case and grid.** Uniform background, Mach 0.3 (table 2) and Mach 0 (table 1); r_h 0 / 30 / 1000.

**Time steps.** CFL 1 / 2 / 4 / 8 (Sanaa's columns).

**Simulation time.** None.

**Error.** Target: reproduce every one of Sanaa's digits to ±0.01.

**Cost.** Part of T0's 4 min.

**Results** (heat-consistent product, r_h 30):

| CFL | E18 (c alone) | + (c) | + (a) | + (d) | + (e) | Sanaa | E28 F1 (code defs) | E28 F2 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.72 | 0.94 | 0.95 | 0.94 | 0.95 | 0.95 | 0.83 | 0.97 |
| 2 | 0.28 | 0.82 | 0.87 | 0.85 | 0.85 | 0.85 | 0.45 | 0.89 |
| 4 | 0.05 | 0.53 | 0.57 | 0.57 | 0.56 | 0.56 | 0.10 | 0.69 |
| 8 | 0.01 | 0.36 | 0.41 | 0.45 | 0.44 | 0.44 | 0.02 | 0.23 |

Swap (c) alone moves +0.22 / +0.54 / +0.48 / +0.35 (recomputed: 0.94−0.72, 0.82−0.28, 0.53−0.05, 0.36−0.01, all
agree). Other lines: table-2 heat-only reproduced by (b)+(c)+(a) to the last digit; r_h = 0 columns need only (b)
(E18 U3); exact linear chord needs (b)+(c)+(a)+(f) (0.97/0.88/0.61/0.40, every digit); table-1 heat-only needs (a)
alone (E18 U1); adiabatic product needs (a)+(e) (−3.17 vs Sanaa −3.16 at CFL 4).

**Verdict and later corrections.** Almost the whole gap is ONE definition: the heat Jacobian at rest vs the code's
(which conducts T, a Galilean invariant). Factor (e) = 1.69 is unidentified; it only affects the near-singular
adiabatic-product column. E18 U1, U2, U3 resolved. No later withdrawal.

### C.1.3 Which B inside F3 (adiabatic vs heat-consistent)

**Goal.** Decide the acoustic operator inside A_lin.

**What it does.** Symbol min Re of F3/F2 with B adiabatic (w = 0) vs heat-consistent, r_h 30.

**Equations.** A_lin with B = Δt·(central-6 Euler Jacobian) is the exact chord minus the upwind dissipation; heat
already enters through X, so the heat-consistent B counts heat twice.

**Case and grid.** Uniform background, Mach 0 / 0.3 / 0.7, r_h 30 (`results/T0/T0_f3_B_choice.json`).

**Time steps.** CFL 1 / 2 / 4 / 8 / 12.

**Simulation time.** None. **Error.** None. **Cost.** Part of T0.

**Results.**

| Mach | adiabatic B | heat-consistent B |
|---|---|---|
| 0 | 0.96 / 0.91 / 0.84 / 0.76 / 0.37 | 0.96 / 0.91 / 0.83 / 0.58 / 0.53 |
| 0.3 | 1.00 / 0.99 / 0.97 / 0.94 / 0.38 | 0.98 / 0.94 / 0.78 / 0.54 / 0.47 |
| 0.7 | 1.00 / 1.00 / 0.98 / 0.95 / 0.38 | 0.98 / 0.91 / 0.85 / 0.50 / −0.07 |

**Verdict and later corrections.** Adiabatic B better through CFL 8 in every class (exception: CFL 12 at rest).
Flagged as a ruling item; Sanaa ruled it the spec F3 arm (amendment 1). T1 later found that with k = 2 inner steps
the adiabatic-B F3 is WORSE than the heat-consistent one at rest with heat (C.3.3), because the k-step approximation,
not the target operator, decides there.

### C.1.4 Dense check of the symbol on real 1D states

**Goal.** Confirm the symbol describes the real (non-uniform) operator.

**What it does.** Dense 3N × 3N eigenvalues of M⁻¹A, with dense J = FD columns of the real linear-weight f, dense
heat = E13 HeatJac, B from `t6_f2_elim` with cellwise w; 160 cells (every form).

**Equations.** Same forms as C.1.1, assembled densely.

**Case and grid.** N = 64. Uniform gas at rest, and a 1e-2 smooth wave at Mach 0, 0.3, 0.7; r_h 0 and 30.

**Time steps.** CFL 1 / 4 / 8 / 16.

**Simulation time.** None. **Cost.** Part of T0.

**Error.** |dense − symbol| per cell; pass threshold 0.015.

**Results.** Uniform state: dense = symbol on the 64 bins in every cell. Overall 152 of 160 cells within 0.015; the
8 exceptions: two heat-only cells at CFL 16 (−71.64 vs −71.62); F1 on the wave at rest, r_h 30: dense 0.56 / 0.32 /
−1.17 vs symbol 0.57 / 0.42 / −0.54 at CFL 4 / 8 / 16 (the wave's own |u| ≤ 0.01 flow, which F1 ignores); F2 at
CFL 16, r_h 30, at rest / Mach 0.3 / Mach 0.7: −0.44 / −1.05 / −2.47 vs −0.54 / −0.98 / −2.39. Also: the exact dense
operator on a smooth 1e-2 wave at rest, r_h 0, CFL 4 has zero negative eigenvalues (min Re 1.00), so E18's single
negative eigenvalue (−19.9 at CFL 3.6) comes from E18's FD-probed WENO chord, not from the linear operator
(confirmed by the coordinator's dense check, C.3.4).

**Verdict and later corrections.** Symbol confirmed; sign and verdicts unchanged in every exception. The F2 heated
low-CFL-16 defect was later traced (T7/T8) to the boost under a velocity gradient with stiff heat (C.8.2).

---

## C.2 Stream T6: algebra checks (no runs)

### C.2.1 F2 elimination verified against dense

**Goal.** Derive and verify the shifted solve (B − rI)x = q for the Doppler-aware F2, as input to T1/T2/T4/T7.

**What it does.** Compares the direct elimination (Schur complement on m with one nested P⁻¹) and the scalar GMRES
route with a dense 3N × 3N complex solve; also the one-solve μ⁻¹ against the two-solve form.

**Equations.** Structure in C.0.5 (δρ slaved to m; P = rI + ΔtD((1+β)u ·), |symbol P| ≥ Re r = 2.42 for constant u;
at u = 0 it reduces to E18's S = I − g²D(αD + βDη)).

**Case and grid.** 288 cells: N 64 / 128 / 256; F1 and F2; w heat-consistent (r_h 30) or 0; six states (random smooth
at rest, random smooth Mach 0.7, random rough Mach 0.3, E13 spot, smooth wave in Mach-0.3 flow, E13 heater).

**Time steps.** CFL (c+|u|) 0.5 / 2 / 8 / 16 (LOG; report says 0.5–16).

**Simulation time.** None.

**Error.** Relative forward difference vs the dense solve; pass ≤ 1e-12.

**Cost.** 88 s wall.

**Results.** Direct elimination worst 5.5e-15; scalar S residual 1.3e-15; GMRES(30) at 1e-13 vs dense 2.5e-13;
μ⁻¹ by partial fractions vs dense μ(B) solve 2.4e-14; one-solve vs two-solve 8.7e-17.

**Verdict and later corrections.** PASS. Side fix: E18's complex Givens rotation (c = H_jj/r without conjugation) is
not unitary; T6's `_gmres` uses G = [[c̄, s̄], [−s, c]]. E18's complex-GMRES iteration counts are void (found
independently by T4, C.4.2). The one-solve form was adopted by Sanaa (amendment 2).

### C.2.2 Partial fractions to 1e-14 (dense and scalar)

**Goal.** Verify that μ⁻¹ by the two shifted solves equals μ(B)⁻¹ to 1e-14.

**What it does.** Dense matrices vs a 40-digit (mpmath) inverse of μ(B); scalar μ⁻¹ by partial fractions vs the
40-digit value over complex regions.

**Equations.** $1/\mu(z) = [1/(z - r_1) - 1/(z - r_2)]/(a_2(r_1 - r_2))$; one-solve form as C.0.5.

**Case and grid.** Dense 3N = 48 and 96; F1 and F2; 24 cells. Scalar regions listed below.

**Time steps.** CFL 0.5 / 4 / 16.

**Simulation time.** None. **Cost.** Not recorded separately.

**Error.** Max relative difference vs the 40-digit reference (dense: matrix norm).

**Results.** Dense: partial fractions 2.4e-15, one-solve 2.4e-15, direct float solve of μ(B) 5.0e-15. Scalar: strip
|Re z| ≤ 1, |Im z| ≤ 60 (spectrum of B to CFL 16) 8.2e-15; |z| ≤ 5: 3.8e-15; |z| ≤ 50: 1.0e-14 (borderline);
|z| ≤ 1000: 1.4e-13; distance 1e-6 from the roots: 1.4e-10 (direct float 1/μ: 3.9e-10). At N = 128 (no exact
reference) partial fractions vs direct float differ up to 1e-13: the float reference's own error
(fwd/(ε cond) ≤ 5; partial-fraction backward error ≤ 7.9e-16).

**Verdict and later corrections.** PASS on the relevant region; growth beyond |z| ≈ 50 is cancellation
∝ ε|z|/|r₁ − r₂|. The N = 128 apparent contradiction was reconciled (LOG 17:05).

### C.2.3 ∇_D symbol check (D6 vs the flux derivative in J)

**Goal.** Locate the mismatch between L_ac's derivative and J.

**What it does.** Applies D6 to Fourier modes; splits FD columns of the real J into dispersive and dissipative parts.

**Equations.** D6 symbol i s6/Δx; J = −(i s6/Δx)A − (d6/Δx)|A|. Per acoustic mode at rest, r_h 0:
$M^{-1}A = \mu(b - d_6\,\mathrm{CFL})/\mu(b)$, b = −i s6·CFL.

**Case and grid.** Real f columns (N not recorded in the report); symbols.

**Time steps.** CFL 8 / 10 / 12 / 14 / 16 for the reproduction.

**Simulation time.** None. **Cost.** Not recorded.

**Error.** D6 symbol to 1.8e-14; J dispersive part 1e-10; J dissipative part 8e-8; L_ac(F2, w = 0) = J's dispersive
part to 1e-10.

**Results.** Modified wavenumber 1 % error at θ = 0.35π; max s6 = 1.586 at 0.62π; s6(π) = 0. The scalar formula
reproduces T0's F1 column exactly: 0.92 / 0.55 / 0.00 / −0.73 / −1.63 at CFL 8–16, minimum at θ = 0.86–0.95π.

**Verdict and later corrections.** The only L_ac-vs-J mismatch is the upwind dissipation; it caps every form near
CFL 12. Basis of T7.

### C.2.4 One-page 128³ cost estimate

**Goal.** Cost of F1 / F2 / F3 per production step at 128³ for E20's spec (no runs).

**What it does.** Combines measured unit costs and iteration counts with stated assumptions.

**Equations.** μ⁻¹ cost = Σ_shifts (n_S + 3.5)·w_S; cost/step ≈ n_pass[(n_in + 1)c_A + n_in c_M], c_A ≈ 2.75 t_f.

**Case and grid.** 128³ estimate; inputs from 1D T4 states (snapshot 16:10), E10 6c at 128³ on ORCD (1.5–2.2 t_f per
vector), E18 §3 COCG column.

**Time steps.** CFL 1 / 4 / 8 / 16 columns.

**Simulation time.** None. **Error.** None.

**Cost.** Unit t_f; inputs: w_S = 0.04 (bracket 0.025–0.10), rhs + back-substitution 3.5 S, one B v ≈ 1 S (assumed),
X v 0.10–0.20 t_f (assumed), F2 3D reduced matvec ≈ 9 S (placeholder).

**Results.**

| form | CFL 1 | CFL 4 | CFL 8 | CFL 16 |
|---|---|---|---|---|
| heat-only 6c | 1.5–2.2 | 1.5–2.2 | 1.5–2.2 | 1.5–2.2 |
| μ⁻¹ part of F1 at rest (two-solve) | 0.36 | 0.44 | 0.76 | 0.92 |
| F1 total | 1.9–2.6 | 1.9–2.8 | 2.3–3.3 | 2.4–4.2 |
| F2 total (placeholder 9 S) | 3.9–4.6 | 6.8–7.5 | 13.3–14.0 | 21.2–21.9 |
| F3(k), base F1 | k × 3.2–5.1 | k × 3.2–5.3 | k × 3.6–5.8 | k × 3.7–6.7 |

Recomputed: μ⁻¹ part of F1 at rest = 2 × (n_S + 3.5) × 0.04 with n_S = 1 / 2 / 6 / 8 gives 0.36 / 0.44 / 0.76 / 0.92
(agree). Illustration at CFL 8: 3 × (11 × 2.75 + 10 × 2.8) = 174.75 ≈ 175 t_f (agrees). Memory: GCRO(10) ≈ 2.6 GB;
extra F1 ≈ 0.3 GB, F2 ≈ 1.5 GB, F3 ≈ 1 GB.

**Verdict and later corrections.** F1 ≈ 1.2–2.3× heat-only (≈ 1.1–1.65× with one-solve). F2 in 3D was not derived;
its rows are the least certain. Superseded in part by T4's final per-μ⁻¹ costs (C.4.4) and by T9's portable F2(a)
route (C.9.4); the one-solve ruling halves every μ⁻¹ entry.

---

## C.3 Stream T1: the inner solve alone on real 1D states (and the shared library)

Common to C.3.2–C.3.6: one step, no march. u₋₁ = U0, u₀ = RK3 start (C.0.4), predictor u^P = exact-L SBDF2, G₀ =
first residual at u^P. The chord is frozen at uₙ (FD products, c = 1e-7). One GCRO(10) solve of A δ = G₀ from an
EMPTY kept space (= production pass 1), kept space appended within the solve, flexible, reuse item 2 off.

### C.3.1 Library self-test (`t1_selftest.py`)

**Goal.** Check the shared library (`e28_precond.py`) against production algebra before other streams use it.

**What it does.** Compares the WeightSet step algebra with production `e8_formulas`, μ⁻¹ with a dense μ(B)⁻¹, the FD
chord with the dense linear-weight chord, matrix-free A_lin with dense, and the heat block with dense E(X)⁻¹.

**Equations.** C.0.4–C.0.5.

**Case and grid.** 3 states (names not recorded in the LOG), N = 128, option B (`results/T1/selftest.json`).

**Time steps.** Not recorded in the LOG entry (a heat CFL 4 is mentioned for the Lhs8 check).

**Simulation time.** None. **Cost.** Not recorded.

**Error.** Max relative differences.

**Results.** A8 2e-16, F8 0, Lhs8 3e-13 (E built by polypow vs E8's stored coefficients; 1e-16 coefficient
differences amplified by |X|⁵); μ⁻¹ (two shifts + partial fractions) vs dense 3e-16 … 1.5e-15 for heat-consistent /
adiabatic / isothermal and for Doppler (F2-direct); COCG(1e-10) vs LU 1e-11; FD chord vs dense 2–5e-7; matrix-free
A_lin vs dense 5e-16; GCRO true residual meets tol. Heat block H (6c, CG 1e-3) vs dense E(X)⁻¹: 8e-3 (inexact by
design: frozen-κ CG + one Richardson correction).

**Verdict and later corrections.** PASS ("T1 LIB READY"). The 8e-3 heat-block inexactness is the defect T8 later
fixed with the temperature form (C.8.3).

### C.3.2 Positivity of the start and predictor states (`t1_positivity.py`)

**Goal.** Rule out non-physical (negative p or T) start states as a cause of solver failures.

**What it does.** Evaluates uₙ and u^P on every (state, CFL) cell and checks that G₀ is finite.

**Equations.** p = (γ−1)(E − m²/2ρ), T = p/(ρR).

**Case and grid.** The 9 T1 states (C.0.3 without Sod), N = 128.

**Time steps.** CFL 0.5 … 16 (81 cells); Δt/h_RK3 up to 1.8e4 (heat 1000).

**Simulation time.** One RK3 start interval (Δt) plus the predictor.

**Error.** None. **Cost.** Not recorded.

**Results.** min p(u^P) = 0.47, min T(u^P) = 0.88; G₀ finite in all 81 cells; no clipping anywhere.

**Verdict and later corrections.** PASS. (The non-finite G₀ found by T4 belongs to the E13 heater, which is not a T1
state; see C.4.2.)

### C.3.3 Isolated inner-solve sweep (`t1_sweep.py`)

**Goal.** Iterations vs CFL per form; the spec pass rule: flat to CFL 8 at rest, to CFL 4 against Mach-0.3 flow;
M⁻¹ cost ≤ 2× heat-only (F1/F2), ≤ 4× (F3).

**What it does.** One GCRO(10) solve per (state, form, CFL); records iterations, status, Ritz / harmonic Ritz values,
the true residual, counters and walls.

**Equations.** Forms of C.0.5: H; F1; F2; F3ad-k{1,2,3}-F1/F2 (spec F3); F3k{1,2,3}-F1/F2 (heat-consistent B,
secondary); controls F1-ad (w = 0), F1-iso (w = 1), F1-rev (μ⁻¹ first), F2-ad/iso; diagnostics -exH (heat CG
1e-10), -S3 (τ_S 1e-3), -exS (exact scalar solve); ceilings ALIN / ALINad. Scalar solves: COCG (F1), T6 GMRES (F2),
τ_S = 1e-6 (headline, after the reconciliation below). Pass rule as coded: every cell up to C_lim converges within
cap 100 and max its ≤ max(2·its(CFL 1), its(CFL 1) + 4).

**Case and grid.** 9 states × up to 27 forms (reduced sets on heat 1000) × 9 CFL; 2817 plain cells; N = 128.

**Time steps.** CFL ∈ {0.5, 1, 2, 3, 4, 6, 8, 12, 16}: M = 1.11·CFL (no heat), 33.3·CFL (heat 30), 1110·CFL
(heat 1000); Δt from C.0.3; heat |x|max = 75.3·CFL (heat 30), 2510·CFL (heat 1000).

**Simulation time.** One step (T = Δt) after the RK3 start interval; no march.

**Error.** None (iteration counts). Linear tolerance: 'prod' column τ_in (3e-2 rest, 3e-3 flow), cap 100; 'fix'
column 1e-3, cap 400.

**Cost.** Counted cost of one M⁻¹ application in f units with 1D unit weights measured per process (`unit_costs`),
ratio to H at the same cell; per-cell walls loaded. Heat-1000 cells took 100–180 s each.

**Results** (prod column; '*' = re-solved with the true-residual check, C.3.5):

| state | form | CFL 0.5 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| wave rest, no heat | every acoustic form | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| | H | 2 | 2 | 2 | 3 | 4 | 6 | 16 | 68 | 70 |
| wave rest, heat 30 | H | 2 | 2 | 3 | 38 | 42 | 24 | 34 | 30 | 45 |
| | F1 / F1-exH | 2/2 | 1/1 | 2/2 | 31/4 | 56/5 | 45/8 | 61/15 | 61/18 | 70/48 |
| | F2 / F2-exH | 2/2 | 1/1 | 2/2 | 14/4 | 49/3 | 34/6 | 47/12 | 55/22 | 68/37 |
| | F3ad-k2-F2 / -exH | 1/1 | 1/1 | 2/2 | 7/3 | 40/5 | 40/16 | 64/29 | 66/33 | 72/43 |
| | F3k2-F2 (secondary) | 1 | 1 | 1 | 12 | 34 | 11 | 34 | 50 | 68 |
| | ALIN | 1 | 1 | 1 | 3 | 1 | 2 | 5 | 8 | 10 |
| spot rest, heat 30 | F2 / F2-exH | 2/2 | 2/2 | 2/2 | 5/3 | 15/11 | 48/18 | 70/27 | 78/36 | >100*/>100* |
| | F3ad-k2-F2 / -exH | 1/1 | 1/1 | 2/1 | 3/3 | 27/8 | 61/27 | 66/34 | 73/46 | >100*/>100* |
| | ALIN / ALINad | 2/1 | 2/1 | 1/2 | 1/2 | 5/3 | 5/1 | 7/1 | 12/1 | 18/4 |
| wave rest, heat 1000 | F2 / F2-exH | 2/1 | 5/2 | 57/5 | >100*/28 | >100*/>100* | >100* | >100* | – | – |
| wave Mach 0.3, heat 30 | H | 3 | 4 | 11 | 40 | 71 | 77 | 72 | – | – |
| | F2 / F2-exH | 3/2 | 3/3 | 6/6 | 11/10 | 19/16 | 81/29 | 85/42 | – | – |
| | F3ad-k2-F2 / -exH | 2/1 | 3/2 | 4/4 | 8/6 | 12/11 | 66/34 | 82/57 | – | – |
| | ALIN / ALINad | 2/1 | 2/2 | 4/3 | 6/4 | 6/5 | 12/10 | 21/15 | – | – |
| moving spot, heat 30 | F2 / F3ad-k2-F2 | 3/1 | 4/3 | 7/4 | 12/8 | 21/12 | 86/71 | – | – | – |

Unheated flow: F2 and the F2-based F3 take 1 iteration at every CFL to 16 (Mach 0.3 and 0.7); F1 at Mach 0.3:
2 2 2 3 3 4 5 12 >100. Mach-0.7 heated wave CFL 0.5–4: H 3 4 11 37 67; F2 3 4 9 20 72; F3ad-k2-F2 2 3 5 9 20.
M⁻¹ cost ratio to H (counted, 1D weights): F1 1.3–1.9×, F2 1.4–1.9× (2.4× on the Mach-0.7 heated wave),
F3ad-k1 1.6–2.6×, F3ad-k2 2.9–5.1×, F3ad-k3 4.9–7.6×; with T4's 3D w_S = 0.04: F1 1.00–1.07×, F2 1.01–1.19×,
F3ad-k2 2.16–2.66×, k3 3.24–4.05×.

**Verdict and later corrections.**
- PASS for heat-free states (F1, F2, every F3; F1 fails in flow from CFL 8–12). FAIL for every heated state: at rest
  the production heat-CG tolerance binds first (F1 31 → 4 at CFL 3 with heat CG 1e-10), then the product structure;
  Mach 0.3 with heat: best portable form F3ad-k2-F2 (2 3 4 8 12 to CFL 4) fails only the strict "×2" rule.
- Scalar-tolerance reconciliation (LOG, T1 "RECONCILED"): at τ_S = 1e-3, F1 on the Mach-0.7 heated wave at CFL 2 took
  59 outer iterations vs 16 with exact scalar solves, although μ⁻¹ differed by only 2e-4 (median). A variable
  preconditioner whose error sits within a factor 3–6 of τ_in injects noise; τ_S = 1e-6 reproduces the exact counts.
  Headline switched to τ_S = 1e-6; the ~280 run-1 cells (τ_S 1e-3) are archived in `results/T1/run1_tauS1e-3/`.
- Spec F3 (adiabatic B in A_lin) with k = 2 is WORSE than the secondary heat-consistent-B F3 at rest with heat
  (wave heat 30, CFL 4: 40 vs 34; spot CFL 4: 27 vs 8); equal or better in the moving heated cases.
- False convergences: C.3.5. The 'fix'-column re-solves were stopped for time (every sampled one hit the 400 cap);
  remaining false 'fix' counts are marked '!'.

### C.3.4 Dense cross-check of the counts (`t1_dense.py`) and of E18's negative eigenvalue

**Goal.** An independent check on the counts and on E18's "negative eigenvalue at CFL 3.6".

**What it does.** Builds dense A M⁻¹ with EXACT inner solves (heat CG 1e-10, exact scalar), both from the FD chord and
from the dense Jacobian; dense eigenvalues; GCRO counts on the dense matrices.

**Equations.** As C.3.3. A dense M built by unit vectors at heat CG 1e-3 is not a linear operator (min Re −245), so
dense matrices are built with exact inner solves only.

**Case and grid.** N = 128; 7 of 9 states at CFL 1 / 4 / 8 / 16 (Mach-0.3 heated states finished 2026-10-10 00:53);
Mach-0.7 heated and heat-1000 dense checks NOT run. Coordinator check: smooth wave at rest, r_h 0, CFL 3.6 and 4.0.

**Time steps.** CFL 1 / 4 / 8 / 16 (coordinator: 3.6, 4.0).

**Simulation time.** None. **Cost.** Not recorded.

**Error.** Dense vs symbol eigenvalues; dense GCRO count vs sweep count.

**Results.** FD chord and dense Jacobian identical to 3 digits. Wave at rest heat 30, CFL 2: heat-only 0.33 (symbol
0.30), F1 0.74 (0.77), A_lin 0.90 (0.91); CFL 8: heat-only −12.8 (−13.2), A_lin 0.55 (0.58), F1 0.18 (symbol 0.42).
Counts equal the sweep's exact-heat counts (spot heat 30 CFL 4: F1 11/11, H 34/34; CFL 8: F2 27/27; Mach 0.3 no heat
CFL 8: H 75/75). Extremes (min Re / max|λ|), no heat at rest: F1 1.00/5.8 (CFL 4), 0.93/15 (CFL 8), −1.37/47
(CFL 16, 20 grid-scale negative modes the smooth G₀ does not excite). Coordinator check: F1 min Re 1.00 at CFL 3.6 and
4.0, no negative eigenvalue; heat-only (identity at r_h 0) −2.26 at CFL 3.6, reproducing E18's H6c −2.26.

**Verdict and later corrections.** Counts confirmed; E18's outlier is an artifact of its FD-probed chord. Sweep Ritz
values come from inexact inner solves and are not eigenvalues; the dense values are the verified extremes.

### C.3.5 True-residual re-solves of falsely converged cells

**Goal.** Check GCRO's convergence claims (a contradiction found in T1's own data).

**What it does.** Compares GCRO's exit estimate (recurrence r − V H̄ y with kept-space deflation) with the true residual
‖G − Aδ‖/‖G‖; re-solves every falsely converged prod cell with the true check in restart mode (column 'prodT').

**Equations.** True check, restart mode (C.0.4).

**Case and grid.** All 2817 converged cells; re-solves on the heated states.

**Time steps.** As C.3.3.

**Simulation time.** None. **Cost.** One extra A product per claim.

**Error.** True relative residual vs τ.

**Results.** 508 of 2817 converged cells had true residual > τ; 359 > 1.5×; 274 > 3×; worst 1e8× (heat 1000, CFL 16).
333 of the 359 had ≥ 4 restart cycles; no heat-free cell affected; affected: heated at rest CFL ≥ 3, Mach 0.3 / 0.7
CFL ≥ 6, heat 1000 from CFL 1. Most re-solves became cap hits (spot heat 30 CFL 12: F1-exH 41 → >100, true 13τ;
H-exH 55 → cap, true 39τ).

**Verdict and later corrections.** The original numbers in those cells were false convergences, not counts (marked
'*'). Mechanism (T1 / T3): the kept space loses A U = C on stiff heated chords. Main thread made the true check ON by
default (restart), later monitor-only (C.10.2).

### C.3.6 Wall benchmarks of one M⁻¹ (`t1_walltime.py` v1, `t1_walltime2.py` v2)

**Goal.** Measured (not counted) M⁻¹ cost relative to H.

**What it does.** v1: each form timed in its own window. v2: every form and f inside the SAME round, shuffled order,
11 rounds, median of per-round ratios to H.

**Equations.** ratio = wall(one M⁻¹ application)/wall(one H application).

**Case and grid.** 6 heated states × CFL 1 / 4 / 8; 15 forms (v2).

**Time steps.** CFL 1 / 4 / 8.

**Simulation time.** None. **Error.** None.

**Cost / Results.** v2 (loaded, interleaved): F1 median 1.32 (range 0.83–1.67), F2 1.59 (1.12–2.38), F3ad-k1-F2
1.68, F3ad-k2-F2 3.52 (2.07–4.96), F3ad-k3-F2 5.25 (3.41–7.45), F3k2 2.8–3.3. Heat CG 1e-10 makes the heat block
1.8–4.8× dearer (H-exH/H); F1-exH/H-exH 1.14×, F2-exH/H-exH 1.26×.

**Verdict and later corrections.** v1 SUPERSEDED (impossible ratios, F1 = H + μ⁻¹ measured at 0.3–0.6× H, load drift
between windows; file kept, `walltime__optionB.json`). A first v2 run started under load was stopped by PID (21164,
"worthless") and rerun. All v2 figures are loaded; the quiet-window confirmation never happened.

---

## C.4 Stream T4: cost model of the complex-shifted solves

### C.4.1 w_S: one scalar shifted-solve matvec over one f

**Goal.** The counted-cost weight w_S for the 128³ estimate.

**What it does.** Times one complex scalar S matvec and one f, single thread (OMP/OPENBLAS/MKL = 1, XLA intra-op 1);
first back-to-back medians, then interleaved (f and S alternated pair by pair, median of pairwise ratios, [p10, p90]).

**Equations.** w_S = t_S/t_f.

**Case and grid.** 1D N = 128 and 256 (F1 momentum S with 3 D6, against the WENO5-Z f); 3D 16³ numpy toy (declared
toy: LF-split WENO5-Z + heat; pressure-form S with 9 D6; 3D elimination verified to 9e-16 on a dense 6³ problem);
3D JIT S vs the REAL JAX-Fluids residual (U1 clone 0.2.1, limiters on) at 16³ and 32³ (f = 18.8 ms / 70.7 ms).

**Time steps.** CFL 8 (operator coefficients).

**Simulation time.** None. **Error.** None.

**Cost / Results.**

| grid | f | w_S interleaved [p10, p90] | back-to-back |
|---|---|---|---|
| 1D N = 128 | WENO5-Z + HLLC + heat, numpy | 0.356 [0.32, 0.40] | 0.26–0.44 |
| 1D N = 256 | same | 0.331 [0.29, 0.37] | 0.33–0.40 |
| 3D 16³ | numpy toy | 0.110 [0.07, 0.18] | 0.072 / 0.099 |
| 3D 16³ | real JAX-Fluids, jit | 0.031 [0.021, 0.064] | 0.025 |
| 3D 32³ | real JAX-Fluids, jit | 0.045 [0.015, 0.069] | 0.041 |

Companion weights (JIT vs JAX-Fluids 32³): real-shift surrogate matvec 0.033; rhs + back-substitution of one shifted
solve 0.115 (≈ 3 S); one FFT conditioner apply 0.032.

**Verdict and later corrections.** Recommended w_S ≈ 0.04–0.05 (bracket 0.03–0.11). The 1D ratios are Python-overhead
bound (S costs the same at N = 128 and 256), not flop ratios. F2's nested P⁻¹ is NOT in w_S (3D cost open).
Correction in the LOG: the back-to-back runs finished at 15:21 / 15:24 / 15:27 (file times), not 13:50–14:45 as first
written; they ran beside other streams and count as loaded. The quiet-window re-timing (`t4_quiet.py`) never ran.

### C.4.2 Iterations per shift vs CFL and blend weight

**Goal.** How the scalar iteration count grows with CFL and blend weight w; whether r₁ and r₂ behave alike.

**What it does.** One shifted solve (B − rI)x = q by T6's elimination; scalar S solved to 1e-3 (also 1e-6 at w = hc)
by GMRES(30)+Jacobi or COCG+Jacobi; right sides G₀ and random.

**Equations.** S of C.0.5 (F1) and the F2 Schur complement.

**Case and grid.** 6 real 1D states, N = 128: heated wave at rest, E13 heater (T contrast 500), heated spot at rest,
moving spot Mach 0.3, heated waves at Mach 0.3 and 0.7; uₙ = T1 start pair; w ∈ {0, 0.25, 0.5, 0.75, 0.97, 1, hc};
F1 on all states, F2 on the moving ones. 2656 rows.

**Time steps.** CFL (c+|u|) 0.5 … 16; Δt/h_RK3 per row in the JSON (heater: 2566 at CFL 0.5).

**Simulation time.** None. **Error.** None (scalar tolerance 1e-3).

**Cost.** Counts primary; walls loaded.

**Results** (w = hc, GMRES+Jacobi, G₀ [random]):

| state | form | CFL 0.5 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| heated wave at rest | F1 | 1 [2] | 1 [3] | 2 [4] | 2 [8] | 5 [14] | 7 [25] |
| heated spot at rest | F1 | 2 [2] | 2 [3] | 3 [4] | 6 [8] | 13 [14] | 24 [23] |
| heater | F1 | 2 [2] | 2* [2] | 3* [3] | 4* [4] | 7* [7] | 11* [10] |
| moving spot | F2 | 2 [3] | 3 [4] | 4 [6] | 7 [10] | 16 [17] | 27 [27] |
| wave Mach 0.3 | F2 | 2 [3] | 2 [4] | 3 [6] | 5 [10] | 9 [17] | 14 [27] |
| wave Mach 0.7 | F2 | 2 [4] | 2 [5] | 4 [8] | 6 [15] | 12 [26] | 18 [46] |

(* substitute right side H⁻¹(Δt f(uₙ)): the heater's G₀ is non-finite at CFL ≥ 1; predictor p_min −9.7e-5, T_min
−3.4e-2 at CFL 1; −4.8e-4, −0.15 at CFL 2.) r₁ and r₂ = conj r₁ give identical counts in all 2656 rows.

**Verdict and later corrections.** Growth ≈ linear in CFL (1.5–3 × CFL for random right sides). w matters little for
F1 (w = 0 worst by 10–30 %); for F2 at Mach 0.7, w near 1 doubles the count. COCG fails on F2 (advective Schur
complement) unless FFT-conditioned. CONTRADICTION with E18 (reconciled): E18 mu_shift1d's GMRES column (2001-iteration
caps, residual 1e19) is an artifact of a non-unitary complex Givens rotation; same cell: E18 54 / 2001 / 533 vs
T6-GMRES 10 / 19 / 38 at CFL 4 / 8 / 16. The 88 heater 'G0' rows at CFL ≥ 1 are shown 'nf' and superseded by 'dtf'
rows.

### C.4.3 Conditioners for the shifted scalar solve

**Goal.** The cheapest conditioner per μ⁻¹ application.

**What it does.** Same solves as C.4.2 at w = hc, tol 1e-3, with: none / Jacobi / FFT (circulant inverse at the
cell-mean coefficients) / real-shift surrogate S(|r|) (exact LU = reference, or real Krylov to 0.1).

**Equations.** Counted f per μ⁻¹ = S·w_S + (FFT applies)·w_fft + 2·w_rb (two-solve form), w_S 0.041, w_fft 0.032,
w_rb 0.115 (JIT vs JAX-Fluids 32³).

**Case and grid.** As C.4.2.

**Time steps.** CFL 0.5 … 16.

**Simulation time.** None. **Error.** None.

**Results.**

| conditioner | per-shift its, CFL 0.5 → 16 | worst counted f per μ⁻¹ |
|---|---|---|
| none / Jacobi | 7–28 (G₀), 19–46 (random) | 0.9 (wave) – 2.6 (spot F2) |
| FFT at mean coefficients | 1–4, flat (spot F2 3–4; heater 6–16) | 0.44–0.88 |
| real-shift surrogate, exact LU | 2–6, flat | 0.5–0.8 |
| real-shift surrogate, real Krylov to 0.1 | 3–6, flat | 1.6–8.5 |

**Verdict and later corrections.** FFT cheapest everywhere except the 500× heater (no gain there). No breakdown with
FFT; COCG without FFT on F2 caps or breaks down from CFL 1–2. Walls loaded. Self-report: T4 deleted its own smoke file
`results/T4/cond_smoke.jsonl` (one cell: moving spot CFL 8, all conditioners) twice around 15:35 on 10-09; the full
sweep `cond_a.jsonl` reproduces it (INCIDENT_LOG addendum).

### C.4.4 τ_ac ladder: the loosest shifted-solve tolerance that keeps the outer counts

**Goal.** Cheapest (τ_ac, conditioner) whose OUTER GCRO counts match the exact-μ⁻¹ counts.

**What it does.** T1 harness (linear-weight chord, GCRO(10), τ_in 3e-2 rest / 3e-3 flow, cap 100), μ⁻¹ with inner
tolerance τ_ac ∈ {1e-1, 1e-2, 1e-3, 1e-6, exact} × {GMRES none / FFT / real-shift Krylov; COCG Jacobi / FFT (F1)}
(τ_ac 3e-2 and GMRES+Jacobi dropped for wall budget). Criterion: outer its ≤ max(ref + 1, 1.1·ref) and status ok.

**Equations.** As C.4.3; two-solve μ⁻¹ throughout; the one-solve column is DERIVED by halving (not run).

**Case and grid.** T1's 9 states × 9 CFL; F1 on all, F2 on the moving states; HEADLINE with heat CG 1e-10 (one change
from production; see the verdict).

**Time steps.** CFL 0.5 … 16 (T1 ladder).

**Simulation time.** None (one inner solve).

**Error.** Outer count vs exact-μ⁻¹ count (exact references match T1's exS counts on 9 of 9 shared cells).

**Cost.** S per μ⁻¹ and counted f per μ⁻¹ as C.4.3.

**Results** (final, after the Mach-0.7 true-check re-solve finished 13:41 on 10-10):

| form | setting | τ_ac | kept (ref < 50) | S per μ⁻¹ mean (max) | counted f per μ⁻¹, two-solve | one-solve (derived) |
|---|---|---|---|---|---|---|
| F1 | COCG + FFT | 1e-1 | 54/54 (66/68 overall) | 2.0 (2) | 0.44 | 0.22 |
| F1 | GMRES + FFT | 1e-1 | 54/54 | 4.0 (4) | 0.46 | 0.23 |
| F1 | GMRES none (T1 default) | 1e-3 | 38/54 | 11.2 (39) | 0.69 (1.8) | 0.35 |
| F2 | GMRES + FFT | 1e-3 | 36/36 (capped refs excluded; max excess +1) | 5.65 (7.9) | 0.58 (0.74) | 0.29 (0.37) |
| F2 | GMRES + FFT | 1e-2 / 1e-1 | 31/36, 29/36 | 4–6 | 0.4–0.5 | 0.2–0.25 |
| F2 | GMRES none | 1e-3 | 24/37 | 14.1 (36) | 0.81 (1.7) | 0.41 |
| F2 | GMRES none | 1e-6 | 34/37 | 31.9 (125) | 1.5 (5.4) | 0.75 |

**Verdict and later corrections.** Cheapest: F1 = COCG+FFT at τ_ac 1e-1; F2 = GMRES+FFT at τ_ac 1e-3 (unchanged by the
13:45 update; worst misses of the looser F2 settings: Mach-0.7 wave CFL 4, 40 vs 28; moving spot CFL 6, 70 vs 44).
CONTRADICTION (reconciled): with the production heat block (CG 1e-3) H is nonlinear, so even a 1e-6 perturbation of
μ⁻¹ moved the count (wave rest h30 CFL 3: exact 18, FFT 1e-6 37; with heat CG 1e-10: 4 / 4); the 1340 production-H
rows are kept as a secondary table read only as "H noise dominates". False convergences: 193 of 2108 'ok' rows (23 of
123 cells) had true residual > 1.5τ, some exact references among them; those cells were re-solved with true_check and
replace the old rows; in some cells only the exact reference and the FFT arms were re-solved (wall budget), so
kept/total covers fewer cells for the other arms. Cells whose exact reference hits the cap are excluded. The T4 chain
was paused by the coordinator 03:16–13:12 on 10-10 (RAM priority to E29); in-progress cells lost, finished ones kept.

---

## C.5 Stream T2: 1D marches (our step vs RK3 vs the corrected split, same f)

Common protocol for C.5.2–C.5.4 and for every march of T3, T7, T8 and T9: a cell = (state, arm, CFL); u(−1) = U0 at
t = 0; u(0) = one RK3 start over Δt (substeps ≤ h_RK3/2, identical for every arm); then 30 steps of the implicit-slope
step; end time T = 31Δt; checkpoints after steps 10 / 20 / 30. Guarded E1, caps 10 passes / 100 inner, GCRO(10) carry,
production τ_in. Error = rel_err at T vs the RK3 reference (C.0.6). μ⁻¹ two-solve in every T2/T3/T7/T8 table. Per-cell
wall budget 1500 s ("wall cap" = load artifact, not a stability result).

### C.5.1 References and comparators on the same f (`t2_comparators.py`, `t2_comp.py`)

**Goal.** The reference solution and the two comparators (RK3, corrected split) for cost at equal error.

**What it does.**
- Reference: RK3 at hb = min(h_RK3/4, Δt at CFL 1/32), in lockstep with 2hb; e_ref = ‖u(2hb) − u(hb)‖/7.
- RK3: SSP-RK3 at its own step h_RK3 (landing exactly on each cell end time), and at every ladder Δt (31 steps).
- Corrected split (ported to 1D from E19 arm ii / E23 / E26 = ALL_RUNS rows 226–230; no 1D version existed): Strang —
  conduction over Δt/2, RK3 on f − f_heat over Δt, conduction over Δt/2; conduction = L-stable SDIRK2
  (γ = 1 − 1/√2) on the internal energy, κ and the Jacobi diagonal recomputed at every stage, ≤ 3 fixed-point updates
  to 1e-10, Jacobi-CG 1e-10. Run at ladder Δt up to its acoustic maximum CFL 0.9 (cells above recorded not_run, as in
  E26), and at its own maximum (CFL 0.9 recomputed every step).

**Equations.** SSP-RK3: u₁ = u + Δt f(u); u₂ = ¾u + ¼(u₁ + Δt f(u₁)); u⁺ = ⅓u + ⅔(u₂ + Δt f(u₂)).

**Case and grid.** All 11 states of C.0.3, N = 128.

**Time steps.** Reference hb (T2_tables headers): no-heat states hb = 0.0347 h_RK3 (31 744 base steps); heat-30 states
0.2451 h_RK3 (134 912 steps); heat 1000 0.2498 h_RK3 (4 412 416 steps). Comparators at h_RK3 and the ladder Δt.

**Simulation time.** 0 → every cell end time T = 31Δt (every checkpoint time is an integer multiple of the CFL-0.25
step, so one reference run per state serves every cell); up to T = 7.65 (CFL 32, wave at rest).

**Error.** e_ref at T(CFL 32): 2.81e-5 (wave rest h0), 4.91e-6 (wave rest h30), 1.70e-9 (h1000), 6.98e-9 (spot rest),
2.51e-5 (Mach 0.3 h0), 4.70e-8 (Mach 0.3 h30), 2.09e-5 (Mach 0.7 h0), 2.60e-8 (Mach 0.7 h30), 9.50e-9 (moving spot),
1.18e-5 (Sod h0), 6.54e-5 (Sod h30). Tables flag 'ref-lim' when e_ref > 0.1·err.

**Cost.** RK3-own f per unit time = 3/h_RK3 to 4 digits (independent count check; e.g. 12 973 for the heated wave at
rest = 3/2.3131e-4). Split cost = flow-only f with heat-CG matvecs listed separately. The heat-1000 reference
(≈ 4.4e6 base steps) ran 15:32 (10-09) → 03:04 (10-10) on about a quarter core.

**Results / checks.** With κ₀ = 0 the split equals RK3 to 3 digits at every checkpoint. Split order on the heated spot:
errors 1.97e-2 → 5.12e-3 → 1.29e-3 as Δt halves twice; recomputed p = ln(1.97e-2/5.12e-3)/ln 2 = 1.94 and
ln(5.12e-3/1.29e-3)/ln 2 = 1.99 (scheme order with tight solves, CG 1e-10; the step pair and end time are not stated
in the LOG). On Sod, RK3 at CFL 0.9 is non-finite at t = 0.005 (step 1); CFL 0.25 / 0.5 run (errors 2.5e-3 / 1.1e-2).
The split at its own max step is non-finite at step 1 on Sod.

**Verdict and later corrections.** A restricted heat-1000 reference (CFL ≤ 4 end times, files `*_cfl4.*`) served
until the full one finished; the T2 tables were rebuilt at 13:15 on 10-10: unchanged within 4e-5 relative (RK3
432 315 vs 432 331 f/T). The stream's first two files (`comp/wave_rest_h0.json`, `ref/ref_wave_rest_h0.npz`, from a
version whose RK3-own step was wrongly capped at CFL 0.25) were DELETED minutes after writing and regenerated by the
corrected code (INCIDENT_LOG). Five losses of background jobs (exit 0xC000070A at 15:46, 16:00, 17:57, 18:17 and about
22:00 on 10-09) were rerun from resumable files; loss (2) was T1's name-based kill `taskkill /F /IM python.exe`
(INCIDENT_LOG). The stream's attempt to stop the slow full heat-1000 reference was refused by the permission system.

### C.5.2 Main march ladder: 11 states × 5 arms × 8 CFL (`t2_march.py`)

**Goal.** Cost at target error (our arms vs RK3 vs split) and the largest guarded step per (state, arm).

**What it does.** Marches every cell with arms H, F1, F2, spec F3ad-k2 with F1 base ("F3ad-F1") and with F2 base
("F3ad-F2"). Deferred and NEVER run (machine load): controls w = 0 / w = 1 / reversed order, heat-consistent-B F3,
k = 1 / 3, F2 with w = 0 / 1 (`results/T2/logs/defer.txt`). F3 with k = 1 equals its base exactly (GCRO is
scale-invariant; smoke: F2 and F3k1-F2 both 73.5 f/step, 7.9 inner per pass).

**Equations.** C.0.4–C.0.5; τ_S = 1e-3 (library default) in these production cells; no true check.

**Case and grid.** The 9 wave/spot states of C.0.3 (Sod in C.5.3), N = 128, Δx = 1/128.

**Time steps.** CFL ∈ {0.25, 0.5, 1, 2, 4, 8, 16, 32}; M = 0.28 … 35.6 (no heat), 8.33 … 1067 (heat 30),
278 … 35 556 (heat 1000); Δt = CFL × Δt(CFL 1) of C.0.3 (e.g. heated Mach-0.3 wave: 1.487e-3 … 0.1904).
Heat |x|max = 75.3·CFL (heat 30), 2510·CFL (heat 1000).

**Simulation time.** 0 → T = 31Δt (RK3 start interval Δt + 30 steps); T from 0.035 (Mach 0.7, CFL 0.25) to 7.65
(wave at rest, CFL 32).

**Error.** rel_err at T vs the RK3 reference (all 128 cells, 3 fields). No order is quoted from this ladder.

**Cost.** Raw f per unit simulated time (f/T), RK3 start included in our cells; split = flow-only f; heat-CG matvecs
excluded for both (listed separately in T2_tables). Walls loaded. Cost at target = cheapest stable cell meeting the
target, each cell at its own end time (horizons differ; a same-horizon variant is in T2_tables).

**Results — cost at target error** (raw f/T; every ours/RK3 ratio recomputed from the tabled f/T agrees to 0.01):

| state | target | ours best (arm, CFL): f/T | H | RK3 | split | ours/RK3 |
|---|---|---|---|---|---|---|
| wave rest, no heat | 1e-2 / 1e-3 / 1e-4 / 1e-5 | F1 CFL 2: 828 / F1 CFL 1: 1305 / 1305 / F1 CFL 0.5: 2586 | 2728 / 2728 / 2728 / 3590 | 389 / 519 / 1556 / 1556 | 482 / 519 / 1556 / 1556 | 2.13 / 2.52 / 0.84 / 1.66 |
| wave rest, heat 30 | 1e-2 / 1e-3 / 1e-4–1e-5 | F3ad-F2 CFL 2: 2734 / F1 CFL 1: 3707 / F3ad-F1 CFL 0.5: 4644 | 5865 / 5865 / 7840 | 12973 | 519 / 1556 / none | 0.21 / 0.29 / 0.36 |
| wave rest, heat 1000 | 1e-2 / 1e-3 | F3ad-F1 CFL 1: 32147 / F3ad-F2 CFL 0.25: 37402 | 44598 / none | 432331 | 1556 / none | 0.07 / 0.09 |
| spot rest, heat 30 | 1e-2 … 1e-4 | F3ad-F2 CFL 0.5: 5128 | 6053 / 7441 | 12804 | 430 / 1536 / none | 0.40 |
| wave Mach 0.3, no heat | 1e-2 / 1e-3–1e-4 / 1e-5 | F2 CFL 2: 1090 / F2 CFL 1: 1692 / F2 CFL 0.5: 3351 | 3340 / 3340 / 4761 | 504 / 672–2017 / 2017 | 606 / 672–2017 / 2017 | 2.16 / 2.52–0.84 / 1.66 |
| wave Mach 0.3, heat 30 | 1e-2–1e-3 / 1e-4 / 1e-5 | F3ad-F2 CFL 2: 3484 / CFL 1: 4067 / CFL 0.5: 5650 | 8318 / 8318 / 8383 | 16814 | 636–2017 / none | 0.21 / 0.24 / 0.34 |
| wave Mach 0.7, no heat | 1e-2 / 1e-3–1e-4 | F2 CFL 2: 1443 / F2 CFL 1: 2207 | 4273 | 658 / 877–2632 | 791 / 877–2632 | 2.19 / 2.52–0.84 |
| wave Mach 0.7, heat 30 | 1e-2–1e-3 / 1e-4 / 1e-5 | F3ad-F2 CFL 2: 5755 / CFL 1: 6876 / CFL 0.5: 7824 | 10795 | 21936 | 806 / 957 / none | 0.26 / 0.31 / 0.36 |
| moving spot, heat 30 | 1e-2–1e-3 / 1e-4 / 1e-5 | F3ad-F2 CFL 1: 4037 / F3ad-F1 CFL 0.5: 6087 / CFL 0.25: 10177 | 7246 / 10467 / 16017 | 16644 | 666 / 1997 / none | 0.24 / 0.37 / 0.61 |

**Results — largest guarded step / largest stable step; first failing CFL and mechanism:**

| state | H | F1 | F2 | F3ad-F1 | F3ad-F2 |
|---|---|---|---|---|---|
| wave rest, no heat | 4/4; 8 floor | 16/4; 32 non-finite | 16/4; 32 floor | 16/4; 32 floor | 16/4; 32 floor |
| wave rest, heat 30 | 1/1; 2 floor | 2/2; 4 floor | 2/2; 4 floor | 0.5/0.5; 1 floor | 2/2 (fails at 1) |
| wave rest, heat 1000 | 0.25; 0.5 floor (step 18) | none; 0.25 floor (step 26) | 0.25; 0.5 floor | 1/1; 2 floor | 0.25; 0.5 floor (step 26) |
| spot rest, heat 30 | 1/1; 2 floor | 2/2 (fails at 1) | 2/2 (fails at 1) | 0.5; 1 floor | 2/2 (fails at 1) |
| wave Mach 0.3, no heat | 8/4; 16 floor | 16/4; 32 wall cap | 32/4 | 32/4 | 32/4 |
| wave Mach 0.3, heat 30 | 2/2; 4 floor | 2/2; 4 floor | 2/2; 4 floor | 2/2; 4 floor | 2/2; 4 floor |
| wave Mach 0.7, no heat | 8/4; 16 pass cap | 8/4; 16 wall cap | 32/4 | 16/4; 32 wall cap | 32/4 |
| wave Mach 0.7, heat 30 | 2/2; 4 floor | 1/1; 2 floor | 1/1; 2 floor | 2/2; 4 floor | 2/2; 4 floor |
| moving spot, heat 30 | 1/1; 2 floor | 1/1; 2 floor | 2/2; 4 floor | 1/1; 2 floor (step 22) | 2/2; 4 floor |

Accuracy at fixed Δt (wave at rest, no heat, every arm): err 2.22e-7 / 1.59e-6 / 5.5e-5 / 2.41e-3 / 9.1e-2 at CFL
0.25 / 0.5 / 1 / 2 / 4; 0.92–1.0 from CFL 8 (the 32-cells-per-wavelength wave is wiped out in 30 steps).
Raw f per step at CFL 2: unheated wave at rest F1/F2 12.6 vs H 73.1; heated Mach-0.3 wave F3ad-F2 29 vs H 114,
F1 161.5.

**Verdict and later corrections.** Heated states: 0.07–0.4× RK3's raw f; the split is cheapest for targets ≥ 1e-3 but
never reaches 1e-4 (its error at its own max step 4e-3 … 9e-3). Unheated: RK3 2–2.5× cheaper at loose targets, ours
0.84× at 1e-4 (RK3 must drop to CFL 0.25; at CFL 0.25 ours 2.2e-7 vs RK3 6.3e-6). Doppler-aware forms are cheapest in
every moving state; F1 is no better than H in a moving heated gas. Consistency check: arms agree to 1–6 % in error
wherever several complete, except where steps were accepted by the 10 × floor clause (heat 1000 CFL 0.25 H: 15 of 30
steps at G/G0 ≤ 1.06e-3, error 1.6e-3 = 5.6× the others; Mach-0.7 heated CFL 1 F1: 2 floor acceptances, 1.9× H's
error). "Fails at 1, stable at 2" = non-monotone ladder (E18 U4). Walls loaded; the T2/T3 queue was paused by the
coordinator 03:16–13:12 on 10-10 (finished cells kept).

### C.5.3 Sod no-harm check (T3 deliverable)

**Goal.** Show F1 / F2 / F3 do no harm against H on a shock problem.

**What it does.** The C.5.2 march with the five arms on the periodic double Sod tube, heat 0 and 30.

**Equations.** As C.5.2; τ_in = 3e-3 (declared flow case); linear weights, no limiter, no clipping.

**Case and grid.** Sod (C.0.3), N = 128; κ₀ = 0 or 0.007729 (heat 30).

**Time steps.** CFL 0.25 … 32 (Δt = 1.513e-3 … 0.1936; M = 0.28 … 35.6 without heat, 8.33 … 1067 with heat 30).

**Simulation time.** 0 → 31Δt (0.047 at CFL 0.25, 0.094 at CFL 0.5).

**Error.** rel_err at T vs the RK3 reference (e_ref 1.18e-5 / 6.54e-5 at T(CFL 32)).

**Cost.** Raw f per step and per unit time.

**Results.** No heat: identical stops for all five arms (stable to CFL 0.5, floor at CFL 1 step 5, non-finite
PREDICTOR from CFL 2); identical errors 7.13e-4 (CFL 0.25) and 2.22e-3 (CFL 0.5); f/step 21.6–22.2 vs H 26.1
(CFL 0.25), 32.6–36.0 vs 42.8 (CFL 0.5). Cost at 1e-2: F2 CFL 0.5 10 501 f/T vs RK3 1983 (ratio 5.30); at 1e-3 only
F2 CFL 0.25 (13 945 f/T). Heat 30: every arm fails at CFL 0.25 by the floor rule, at step 5 (H), 6 (F1),
7 (F3ad-F1), 9 (F2), 19 (F3ad-F2).

**Verdict and later corrections.** No harm. The binding limits on Sod are the SBDF2 predictor and the floor rule.

### C.5.4 Tight scalar tolerance + true check, and the exact-heat arms (queue `jobs_z.txt`)

**Goal.** Effect on the marches of τ_S = 1e-6 with the GCRO true check (restart mode); effect of an exact heat block
inside H and F3ad-F1 with kept-space reset.

**What it does.** Arms F1S6, F2S6, F3adk2F1S6, F3adk2F2S6 (τ_S 1e-6 + true check, kept space carried) and Hcg10,
F3adk2F1cg10 (heat CG 1e-10, true check; Hcg10 carry and reset, F3adk2F1cg10 reset), against the production arms.

**Equations.** As C.5.2 with the named changes.

**Case and grid.** Heated wave and spot at rest, heated waves at Mach 0.3 / 0.7, moving spot (heat 30), heat 1000
(Hcg10 only), unheated Mach-0.3 wave (control); N = 128.

**Time steps.** S6 arms: CFL 1 / 2 / 4 / 8 (control to 16); cg10 arms: CFL 0.25 … 32.

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs the RK3 reference.

**Cost.** Raw f per step; S matvecs; walls loaded.

**Results** (f/step; "X" = failed at step 1 by floor unless stated; `results/T3/T3_tables.md`, rebuilt 14:46 on 10-10):

| state | arm | CFL 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| wave rest h30 | F3adk2F2S6 vs production F3ad-F2 | X / X | 34.3 vs 30 | X / X | X / X |
| | F1S6 / F2S6 | 28.3 / 27.8 | 37.6 / 39.9 | X / X | X / X |
| | F3adk2F1cg10 (reset + check) | X | 35.5 | **64.7, err 3.44e-2** | X |
| spot rest h30 | F3adk2F2S6 | X | 41.2 | X | X |
| wave Mach 0.3 h30 | F3adk2F2S6 vs production | 22.1 vs 18 | 30.3 vs 29 | **66.4 (completes) vs X** | X |
| | F1S6 vs production F1 | 49.1 vs 37.3 | 170.2 vs 161.5 | X | X |
| | F2S6 | 30.8 | 36.3 | X (step 3) | X |
| wave Mach 0.7 h30 | F3adk2F2S6 vs production | 25.6 vs 26 | 31.9 vs 41 | X | X |
| | F1S6 vs production F1 | 58.6 vs 60.4 | non-finite at step 19 vs floor at step 3 | X (step 2) | X |
| moving spot h30 | F3adk2F2S6 vs production | 22.4 vs 18 | 52.0 vs 45 | X | X |
| wave Mach 0.3, no heat | F3adk2F2S6 vs production | 14.0 vs 10 | 17.0 vs 13 | 29.1 vs 25 | 62.8 vs 59 |

Hcg10 completes CFL ≤ 1 on every heat-30 state (and CFL 2 on the Mach-0.7 wave), fails from CFL 2 elsewhere; on heat
1000 it fails at every CFL (step 2 at CFL 0.25). Errors of completing S6 cells equal the production errors to 2–3
digits. The true check found exactly 1 false convergence in the 24 F3adk2F2S6 cells (wave Mach 0.7 h30, CFL 2).

**Verdict and later corrections.** τ_S 1e-6 does not lower raw f in the marches (equal or 10–40 % higher; S matvecs
≈ 2×, e.g. 12 040 vs 7502 at wave Mach 0.3 CFL 2) and gains one rung on one state (heated Mach-0.3 wave, CFL 4).
The production runs' convergence claims hold. report/T2.md and report/T3.md (written 01:32 on 10-10) call the F1S6 /
F2S6 / F3adk2F1S6 / Hcg10 / F3adk2F1cg10 arms "queued"; they finished at 14:43 and their results above are not
discussed in any report (Discrepancies D4, D5). Stale lock files of the paused queue were moved to
`results/T2/logs/quarantine/`.

---

## C.6 Stream T3: what binds next

All T3 diagnostics: first step of a cell, same start as the marches (C.5 protocol), option B, two-solve μ⁻¹; every
variant is ONE change from the production step (GCRO(10) carry, FD chord products and FD slope with c = 1e-7, heat
factor by frozen-κ CG 1e-3 + one Richardson correction, τ_S 1e-3, guarded E1, caps 10 / 100).

### C.6.1 Classification of every early stop

**Goal.** Name the mechanism of every failed step of the T2 ladder.

**What it does.** Reads the G/G0 history, inner iterations and e_est of every failed or capped step
(`results/T3/T3_stops.md`).

**Equations.** Stop clauses of C.0.4.

**Case and grid.** 11 states × 5 arms × 8 CFL (C.5.2, C.5.3).

**Time steps.** As C.5.2. **Simulation time.** As C.5.2 (up to the failing step).

**Error.** None (classification). **Cost.** None (post-processing).

**Results.**

| class | where | typical numbers |
|---|---|---|
| floor: residual GREW after pass 1 | every heated state at CFL ≥ 4 (heat 30) / ≥ 1 (heat 1000), every arm | G/G0 after pass 1 = 0.68 (wave rest CFL 4), 2.3 (CFL 8), 27–94 (spot rest CFL 4–8); inner solve converged in 34–85 its |
| floor: stall | heated states at the first failing CFL; heat 1000 at CFL 0.25–0.5 after 5–26 steps; Sod CFL 1 step 5; Sod + heat CFL 0.25 | wave rest h30 H CFL 2: 3.3e-2, 1.8e-2, 2.4e-2; heat 1000 H CFL 0.5 step 18: 3.2e-2 … 1.5e-3 |
| inner cap + floor / pass cap | unheated waves with H (= no preconditioning) at CFL 8–16 | 100-its passes; Mach 0.7 H CFL 16 pass cap |
| non-finite predictor | Sod (heat 0 and 30) at CFL ≥ 2, every arm | G₀ non-finite before any pass |
| non-finite iterate | wave rest h0 F1 CFL 32 step 8; spot rest H CFL 32 step 1; Sod + heat CFL 1 step 1 | |
| cell wall cap (load) | unheated Mach 0.3 / 0.7, F1 / F3ad-F1, CFL 16–32, steps 23–27 | not a numerical failure |
| accuracy, not stability | unheated waves CFL 8–32, every arm | err 0.92–1.0 |
| guard refusals | contributing, never decisive alone | 1–28 per cell, mostly moving heated states |

**Verdict and later corrections.** Heated failures are floor failures of the outer iteration, not preconditioner
breakdowns. Accuracy side effect of the 10 × floor clause recorded (C.5.2 verdict).

### C.6.2 Exact chord solves vs exact Newton; FD vs complex-step slope (`t3_chord_diag.py`)

**Goal.** Is the frozen chord model, or the slope floor, the limiter?

**What it does.** Replaces the inner GCRO by exact dense solves of (i) the production FD chord and (ii) the exact
Jacobian (exact Newton); compares the floor reached with the FD slope and with a complex-step slope (stable tangent,
additive to 1e-14, the 1D analogue of U1's custom JVP).

**Equations.** Outer iteration u_{k+1} = u_k + A⁻¹G(u_k) (chord) or J_G(u_k)⁻¹G(u_k) (Newton); complex-step slope
Ṅ via Im f(u + ih f)/h.

**Case and grid.** Heated wave at rest (heat 30, 1000), heated waves at Mach 0.3 / 0.7, spots (rest and moving),
N = 128 (`results/T3/chord_diag_*.json`).

**Time steps.** Wave rest h30 CFL 1/2/4/8; Mach 0.3 h30 CFL 1/2/4; Mach 0.7 h30 CFL 2/4/8; h1000 CFL 0.5/1/2;
spots CFL 2 and 4.

**Simulation time.** First step only (start interval Δt + one step).

**Error.** Final ‖G‖/‖G₀‖ of the outer iteration (nonlinear residual), not a solution error.

**Cost.** Not recorded (dense solves, diagnostic).

**Results.** Waves: exact chord solves converge to 1e-6 … 2e-5 G₀ at every CFL tested (wave rest h30 CFL 1/2/4/8:
7e-7 / 9e-7 / 2e-5 / 8e-6; Mach 0.3 h30: 3e-6 / 1e-6 / 3e-6; Mach 0.7 h30: 1e-6 / 5e-6 / 1e-5; h1000: 2e-6 / 3e-6 /
4e-6). Spots: the frozen chord stalls at CFL 4 (spot rest 4e-2 vs Newton 2e-6; moving spot 7e-3 vs 3e-7; at CFL 2:
2e-4 vs 2e-7). FD chord vs dense linear-weight chord: 2–3e-6. Exact-Newton floor: FD slope 1e-7 … 2e-5 G₀,
complex-step slope 1e-10 … 5e-7 G₀ (both ≪ 1e-3).

**Verdict and later corrections.** The chord model is fine on waves and binds on density spots at CFL 4; the slope
floor never binds. Confirmed and refined by T9 (C.9.7: the linearisation POINT binds).

### C.6.3 March with the complex-step slope (one change, `--slope cs`)

**Goal.** Confirm in the march that the FD slope is not the limiter.

**What it does.** Arm H marched with the complex-step slope in G at the failing CFLs.

**Equations.** As C.6.2.

**Case and grid.** 12 cells: wave rest h30 CFL 2, 4; spot rest CFL 2; waves Mach 0.3 / 0.7 h30 CFL 4; heat 1000 CFL
0.25, 0.5, 1; plus completing cells; N = 128.

**Time steps.** As listed (M from C.5.2). **Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs the RK3 reference (completing cells).

**Cost.** Raw f per step.

**Results.** Every FD-failing cell fails identically (same step, same mechanism); completing cells still complete with
f/step within 3 %. Heat 1000 slightly worse: CFL 0.25 fails at step 25 (FD completes), CFL 0.5 pass cap at step 15
(FD: floor at step 18).

**Verdict and later corrections.** The slope is not the next limiter in any state.

### C.6.4 Chord products by complex step (one change)

**Goal.** Is the FD accuracy of the matrix-free chord products the limiter?

**What it does.** Replaces the FD chord products by complex-step products (exact to round-off, additive to 1e-14).

**Equations.** J v = Im f(uₙ + ih v)/h.

**Case and grid.** Heated wave at rest, H, N = 128.

**Time steps.** CFL 2 and 4. **Simulation time.** First step.

**Error.** G/G0 per pass.

**Results.** CFL 2 carry: 3.3e-2, 1.8e-2, 2.4e-2, 0.12, 0.64, 2.8 (identical in character to FD); reset converges to
8.7e-6.

**Verdict and later corrections.** The FD accuracy of the chord products is not the limiter. This withdrew T3's 21:45
reading "FD chord inaccurate on the recycled directions", whose dense reference (central FD, ε 1e-6) was itself
approximate (C.6.5).

### C.6.5 Kept-space recycling diagnostic (`t3_inner_diag.py`, `t3_kept_fd_err.py`)

**Goal.** Why does the residual grow after pass 1 on heated chords?

**What it does.** Runs the outer passes as in production while logging the true linear residual and the drift
‖A U − C‖/‖C‖ of the kept pairs; variants: carry (production), reset (kept space emptied at every solve), recompute
(C = A U rebuilt and re-orthonormalised every solve), and carry at τ 1e-6. Also measures FD-product accuracy on the
recycled U directions vs random directions.

**Equations.** GCRO kept space: U = (Z − U_old B)R⁻¹, A U = C, C orthonormal.

**Case and grid.** Heated wave at rest (heat 30), H, N = 128; scaled chord condition 1.1e10 (2.6e2 on the unheated
Mach-0.3 wave).

**Time steps.** CFL 2 (M = 66.7, Δt = 1.542e-2).

**Simulation time.** First step, 6 passes.

**Error.** G/G0 per pass; true linear residual per pass.

**Cost.** Raw f over 6 passes.

**Results.**

| variant (τ_in 3e-2) | G/G0 per pass | true linear residual per pass | ‖AU − C‖/‖C‖ | f (6 passes) |
|---|---|---|---|---|
| carry | 3.3e-2, 1.8e-2, 2.4e-2, 0.11, 0.32, 1.1 | 2.3e-2, 2.0e-2, 1.6e-2, 2.9e-2, 2.6e-2, 2.8e-2 | 2.4e-5 → 1.4e-2 | 72 |
| reset | 3.3e-2, 1.5e-2, 3.5e-3, 4.1e-4, 5.3e-5, 4.9e-6 | 2.3e-2 … 2.9e-2 | ≤ 2.8e-4 | 126 |
| recompute | 3.3e-2, 1.8e-2, 2.4e-2, 0.11, 0.34, 1.3 | 1.6e-2 … 2.8e-2 | removed at every solve start | 220 |
| carry, τ 1e-6 | 9.6e-4, 2.7e-4, 4.8e-4, 3.5e-2, 2.2, 90 | 1.6e-5, 4.4e-2, 1.8, 72 (estimate ≤ 1e-6) | 0.67 → 4.7e4 | – |

FD products on recycled directions: 3.4e-4 median / 4.4e-3 max vs 3.5e-7 on random directions (reading later
withdrawn, see verdict).

**Verdict and later corrections.** Final reading: the recycled subspace itself (the chord's ill-conditioned subspace)
projects every new right side so that the linear tolerance is met while the nonlinear residual grows; a fresh Krylov
space per pass does not. The A U − C drift matters only at tight tolerance (τ 1e-6: true 72 vs estimate 1e-6).
Two earlier readings were withdrawn in the LOG: (1) 21:25 "the drift causes the stall" (recompute removes the drift
and still diverges); (2) 21:45 "FD chord inaccurate on recycled directions" (C.6.4). Superseded diagnostic files in
`results/T3/superseded/` (`inner_diag_wave_rest_h30__H.json`, `.v2`, `.v3`).

### C.6.6 Carry / reset / recompute in 30-step marches

**Goal.** Does emptying the kept space move the march limit?

**What it does.** C.5 protocol with the kept-space variant as the one change.

**Equations.** As C.6.5.

**Case and grid.** Heated wave rest, spot rest, waves Mach 0.3 / 0.7, moving spot (heat 30) with H and spec F3ad-F1;
heat 1000 with H; unheated Mach-0.3 wave (control); N = 128.

**Time steps.** CFL 0.25 … 32 (main cells CFL 1, 2, 4; M = 33.3 / 66.7 / 133.3 at heat 30).

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs the RK3 reference.

**Cost.** Raw f per step (loaded walls in T3_tables).

**Results** ("X" = failed at step 1; f/step carry / reset / recompute):

| state, arm | CFL 1 | CFL 2 | CFL 4 | f/step CFL 1 / 2 |
|---|---|---|---|---|
| wave rest h30, H | ok/ok/ok | X / ok / X | X/X/X | 40, 37, 81 / –, 86, – |
| spot rest h30, H | ok/ok/ok | X / ok / X | X/X/X | 42, 32, 93 / –, 128, – |
| wave Mach 0.3 h30, H | ok/ok/ok | ok/ok/ok | X/X/X | 44, 43, 76 / 114, 105, 209 |
| wave Mach 0.7 h30, H | ok/ok/ok | ok/ok/ok | X/X/X | 48, 44, 84 / 111, 108, 164 |
| moving spot h30, H | ok/ok/ok | X / ok / X | X/X/X | 38, 37, 57 / –, 208, – |
| spot rest h30, F3ad-F1 | X/X/X | X / ok / X | X/X/X | |
| moving spot h30, F3ad-F1 | ok/ok/ok | X (step 22) / ok / pending | X/X | 23, 24, 32 / –, 180, – |
| wave rest h1000, H | X/X/X (CFL 0.5: steps 17 / 28 / 2) | X | X | |
| wave Mach 0.3 no heat, H (control) | ok | ok | ok | CFL 4: 279 / 463 / 450 |

Wave rest h30, F3ad-F1: carry, reset and recompute all fail at CFL 1–32 (T3_tables).

**Verdict and later corrections.** Reset moves the H cap one rung (CFL 1 → 2) on three heated states; recompute never
helps and costs 1.5–2×; on the well-conditioned unheated chord carry is better (279 vs 463 f/step). Recommendation:
conditional recycling (reset when a pass does not reduce G). Confirmed by T8 (C.8.6: reset rescues P at CFL 8).

### C.6.7 Exact heat factor inside H (one change, heat CG 1e-3 → 1e-10)

**Goal.** Is the inexact heat block a limiter?

**What it does.** The C.6.5 pass history with the heat CG inside H at 1e-10.

**Equations.** H of C.0.5 with τ_cg = 1e-10.

**Case and grid.** Heated wave at rest (heat 30), H, N = 128.

**Time steps.** CFL 2 and 4 (M 66.7 / 133.3; |x|max 151 / 301).

**Simulation time.** First step.

**Error.** G/G0 per pass.

**Results.** CFL 2: carry 2.1e-2, 1.7e-2, 2.3e-3, 2.5e-3, 4.8e-3 (no blow-up); reset 1.8e-5 after 6 passes. CFL 4: the
first pass contracts (0.049 in 5 inner its, against 0.68 in 42 at CG 1e-3), later passes still grow (carry 0.17, 1.4,
15; reset 0.096, 0.19, 1.4).

**Verdict and later corrections.** On heated states the outer iteration is limited by the inexact inner solve on a
chord of scaled condition ~1e10 (recycling and the inexact heat factor both feed it); above CFL 2 a remainder was left
unexplained (open in T3; T9 later named the stop rule and the frozen chord at CFL 8, C.9.9). The march arms Hcg10 and
F3adk2F1cg10 are in C.5.4.

### C.6.8 τ_S reconciliation (`t3_tauS_diag.py`): T1's 16 → 59 vs T2's "no raw-f saving"

**Goal.** STOP-and-reconcile: T1 found τ_S 1e-3 inflates outer counts 3.7×; T2's S6 marches found no raw-f saving.

**What it does.** At T2's exact settings (same start, predictor, chord, GCRO(10) carry, τ_in 3e-3), the isolated first
inner solve (true check on) and the full guarded step, τ_S 1e-3 vs 1e-6.

**Equations.** As C.5.2.

**Case and grid.** Heated Mach-0.7 wave CFL 2 with F1 (T1's cell); heated Mach-0.3 wave CFL 2 with spec F3ad-F2
(T2's S6 headline cell); N = 128.

**Time steps.** CFL 2 (M 66.7; Δt 9.120e-3 and 1.190e-2).

**Simulation time.** First step.

**Error.** True relative linear residual; G/G0.

**Cost.** Passes, inner its, raw f, S matvecs of the step.

**Results.**

| cell (arm) | τ_S | first solve at τ_in 3e-3: its (true rel.) | at 1e-3 | full step: passes, inner its, raw f, S matvecs, stop |
|---|---|---|---|---|
| Mach 0.7 h30 CFL 2 (F1) | 1e-3 | 59 (2.7e-3) | 300, cap (true 1.4e5) | 4, [59, 17, 3, 8], 185, 348, floor clause |
| | 1e-6 | 16 (2.5e-3) | 28 (9.5e-4) | 3, [16, 40, 17], 155, 626, E1 |
| Mach 0.3 h30 CFL 2 (F3ad-F2) | 1e-3 | 5 (1.9e-3) | 6 | 2, [5, 6], 29, 226, E1 |
| | 1e-6 | 4 (1.8e-3) | 5 | 3, [4, 5, 5], 37, 572, E1 (one guard refusal at G/G0 1.4e-3) |

Recomputed: 59/16 = 3.7× fewer inner its; 155/185 = 0.84 (16 % fewer f).

**Verdict and later corrections.** Both results hold; they concern different preconditioners (slow F1 in a moving
heated gas vs fast F3ad-F2). At τ 1e-6 no inner solve converges with either τ_S (300 cap, true residual 1e6 … 1e12).
The report predicted that "the queued F1S6 marches will show [the saving] over 30 steps"; the finished marches
(C.5.4) do NOT: F1S6 on the heated Mach-0.3 wave at CFL 2 costs 170.2 vs 161.5 f/step, and on the Mach-0.7 wave at
CFL 2 it fails at step 19 (non-finite) (D4).

---

## C.7 Stream T7: dissipation-matched L_ac (going beyond CFL 12)

Task (amendment 1, item 2): an L_ac whose derivative carries the dissipation that J has, one change at a time.
Candidates (each a single change to the derivative inside L_ac): **base** central-6; **(a)** upwind-5 flux-split
derivative with the operator's own Roe matrix |Â| (C.0.5); **(b)** central-6 + J's own Euler dissipation −(d6/Δx)|A_Euler|;
**(c)** central-6 + scalar Rusanov term −(d6/Δx)ρ_s I (ρ_s = spectral radius of Â; sub-variant cJ with J's c + |u|).
F3 always uses the adiabatic B (ruling 1).

### C.7.1 Symbol table of the candidates

**Goal.** min Re eig(M⁻¹A) for every candidate beside the T0 baseline, to CFL 32.

**What it does.** T0's symbol machinery and definition set with the candidate B swapped in.

**Equations.** C.1.1 with $L_{ac} = -(i s_6/\Delta x)\hat A - (d_6/\Delta x)D_{cand}$, D_cand = |Â| (a), |A_Euler| (b),
ρ_s I (c), 0 (base).

**Case and grid.** Uniform background; Mach {0, 0.3, 0.7} × r_h {0, 30, 1000}; forms F1, F2, F3ad/F1, F3ad/F2.

**Time steps.** CFL {0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}.

**Simulation time.** None. **Error.** None; the base reproduces T0's table to 0.0 in every cell; (a) at w = 0 with the
boost equals J (3.7e-15).

**Cost.** 4 min wall.

**Results** (cell = base / a / b / c; full grid `results/T7/T7_symbols.md`):

| form | Mach | r_h | CFL 8 | CFL 12 | CFL 16 | CFL 32 |
|---|---|---|---|---|---|---|
| F2 | 0 | 0 | 0.92 / 1.00 / 1.00 / 0.07 | 0.00 / 1.00 / 1.00 / 0.03 | −1.63 / 1.00 / 1.00 / 0.02 | −15.3 / 1.00 / 1.00 / 0.01 |
| F2 (= F1 at rest) | 0 | 30 | 0.42 / 0.49 / −55.8 / 0.07 | 0.35 / 0.32 / −132 / 0.04 | −0.78 / 0.09 / −239 / 0.02 | −11.8 / −1.03 / −976 / 0.01 |
| F2 | 0.3 | 30 | 0.23 / 0.20 / −6.20 / 0.08 | −0.01 / 0.03 / −11.2 / 0.04 | −1.08 / −0.02 / −15.3 / 0.01 | −11.7 / −0.04 / −25.9 / −0.04 |
| F2 | 0.7 | 30 | −0.39 / −0.30 / −3.33 / −0.22 | −1.20 / −1.10 / −6.40 / −0.66 | −2.43 / −2.26 / −9.12 / −1.26 | −11.4 / −4.63 / −16.5 / −3.63 |
| F3ad/F2 | any | any | base 0.90–0.95 / (a) 1.00 / (b) 1.00 / (c) 0.14–0.39 | base 0.00–0.39 / 1.00 / 1.00 | base −0.83 … −1.63 / 1.00 / 1.00 | base −11.3 … −15.3 / 1.00 / 1.00 |
| F1 | 0.3 | 0 | −0.17 / −0.16 / −0.16 / −0.02 | −2.03 / −2.04 / −2.04 / −0.90 | −4.80 / −4.81 / −4.81 / −2.06 | −24.7 / −24.7 / −24.7 / −8.79 |

F2(a) heated at rest, CFL 24: −0.36 (minimum exactly at θ = π).

**Verdict and later corrections.** (a) removes the grid-scale failure everywhere; F2(a) = 1.00 at every Mach and CFL
to 32 without heat; F3ad/F2(a) = 1.00 everywhere is an IDENTITY (with B = Δt J, A_lin equals the linear chord), not a
finding. (b) catastrophic with heat; (c) positive but tends to 0 (entropy mode over-damped). Chosen: (a). Correction
by T8 (C.8.1): T7's attribution of the heated θ = π minimum to the c_e-vs-c speed in the dissipation was wrong
(matching the speed makes it worse).

### C.7.2 Dense check of the candidates

**Goal.** Confirm the candidate symbols on real non-uniform states.

**What it does.** T0's dense protocol (C.1.4) with the candidate B: dense 3N × 3N eigenvalues of M⁻¹A, dense J = FD
columns of the real linear-weight f.

**Equations.** As C.7.1, assembled densely.

**Case and grid.** N = 64; uniform gas at rest and a smooth 1e-2 wave at Mach 0, 0.3, 0.7; r_h 0 and 30; plus two
one-change probes (wave with u = 0; pure 1 % velocity ripple with uniform ρ, p).

**Time steps.** CFL 1 / 4 / 8 / 16 / 24 / 32.

**Simulation time.** None. **Cost.** Not recorded.

**Error.** Dense vs symbol min Re; analytic (a) at w = 0 vs Δt·(real linear-weight J): 2.6e-3 … 3.1e-3 relative on the
1 % waves, 2.9e-8 at the uniform state.

**Results.** Uniform: dense = symbol; (a) has 0 negative eigenvalues to CFL 32 without heat (baseline 8–16 from
CFL 16). F3ad/F2(a): dense 0.93–1.00, 0 negative eigenvalues, every CFL to 32, every state and heat level (baseline:
4–16 negative from CFL 16, e.g. Mach 0.7 r_h 30 CFL 32 −10.7). F3ad/F1(a) in flow still negative (Mach 0.3 r_h 0 CFL 8:
−0.13; missing Doppler). Products F1(a)/F2(a): dense = symbol within 0.05 except F2 on the HEATED wave at rest:
CFL 16 / 24 / 32 dense −0.61 / −3.69 / −6.97 vs symbol 0.11 / −0.35 / −0.85 (baseline F2 −0.44 / −4.88 / −28.7 vs
−0.69 / −4.95 / −11.4). Probes: u = 0 wave gives F2 = F1 = symbol ((a) 0.14 at CFL 16); the velocity ripple
reproduces the defect ((a) −0.69 / −7.86 at CFL 16 / 32).

**Verdict and later corrections.** The symbol's identity survives on real states. The heated F2 defect was first read
as "boost under a sign-changing small velocity"; T8 refined it (C.8.2): it scales with the ripple amplitude and appears
without any sign change (a velocity-gradient effect of the boosted product under stiff heat).

### C.7.3 Elimination structure, partial fractions, backward error (`t7_ops.py`, `t7_elim_check.py`, `t7_backerr.py`)

**Goal.** Does μ⁻¹ by the two complex shifts still reduce to one scalar equation per shift with candidate (a)?

**What it does.** Derives the elimination; verifies it, the F2(a) sparse LU and the partial-fraction identity against
dense; reconciles a dense-reference contradiction by backward error.

**Equations.** F1(a) at rest: |Â₀| = Â₀²/c_e cellwise (6.7e-15), so rows 0 and 2 involve only π = αρ + βE:
$R\pi = -(\alpha q_0 + \beta q_2) - \Delta t(\alpha Dm + \beta D(\eta m))$, $R = rI - \Delta t[\alpha Q(\cdot/c_e) + \beta Q(\eta\cdot/c_e)]$,
Q = δ⁶/(60Δx); momentum row $S m = -rm - \Delta t D\pi(m) + \Delta t Q(c_e m) = q_1 + \Delta t D\pi(q)$ (one nested R⁻¹
per S); back-substitution ρ = (−q₀ − ΔtDm + ΔtQ(π/c_e))/r, E = (−q₂ − ΔtD(ηm) + ΔtQ(ηπ/c_e))/r. R: symbol
r + Δt c_e d6/Δx, |R| ≥ |r| = 2.83, condition ≤ 1 + 1.07 CFL/|r| (≈ 13 at CFL 32). F2(a): |Â| a full 3×3; constant
coefficient subsonic: |Â₀ + u| = |u| + (u/c_e)Â₀ + ((c_e − |u|)/c_e²)Â₀² (one nested K⁻¹); variable-velocity
version NOT derived here (1D uses an exact sparse LU, "direct").

**Case and grid.** 240 cells: T6's six states, N 64 / 128, F1 / F2, w heat-consistent and adiabatic.

**Time steps.** CFL 0.5 … 32.

**Simulation time.** None. **Cost.** Not recorded.

**Error / Results.** Sparse (a) B symbol vs t7_symbols 3.7e-16; F1(a) elimination vs dense 5.6e-15 (pass ≤ 1e-12);
F1(a) scalar GMRES (1e-13) vs dense 3.0e-13; F2(a) LU vs dense 1.5e-14; partial-fraction identity 7.6e-15 on a
[−40, 40]² complex grid and 5.6e-15 on every eigenvalue of B (target 1e-14); μ⁻¹ normwise backward error on μ(B)
2.1e-16 (all cells).

**Verdict and later corrections.** PASS. CONTRADICTION (reconciled): μ⁻¹ vs a dense LAPACK solve of μ(B) differed by
3.1e-10 on a cond-6 μ(B) (Mach-0.3 wave CFL 2, N 128) while both shifted solves matched dense to 1.5e-14; backward
errors: partial fractions 4e-16, dense reference 4e-10, so the reference was inaccurate; pass restated on backward
error. The variable-u F2(a) elimination stayed open until T9's portable route (C.9.4).

### C.7.4 Extra cost per shifted solve, F1(a) vs central F1

**Goal.** State the extra cost per μ⁻¹ application of candidate (a).

**What it does.** Measures w_S, R⁻¹ and rhs + back-substitution walls relative to f, and scalar GMRES iterations to 1e-6
without / with the FFT conditioner, shift r₁.

**Equations.** As C.7.3.

**Case and grid.** N = 128: heated wave at rest and spot at rest (heat 30).

**Time steps.** CFL 1 / 8 / 16 / 32.

**Simulation time.** None. **Error.** None.

**Cost / Results** (1D numpy walls, overhead-bound, scatter ≈ 30 % on the shared machine):

| state | w_S (a) | w_S central | R⁻¹/f | rhs+back (a)/f | rhs+back central/f | scalar its none/FFT, (a) | central |
|---|---|---|---|---|---|---|---|
| wave rest h30, CFL 1/8/16/32 | 0.33/0.30/0.45/0.56 | 0.21/0.20/0.36/0.39 | 0.01–0.02 | 0.55–1.09 | 0.28–0.54 | 6/2, 25/3, 46/3, 81/3 | 5/2, 27/3, 53/3, 98/3 |
| spot rest h30, CFL 1/8/16/32 | 0.73/0.74/0.69/0.76 | 0.50/0.51/0.54/0.53 | 0.02 | 1.3–3.0 | 0.70–0.76 | 6/3, 26/5, 45/5, 80/5 | 5/3, 28/5, 52/5, 101/5 |

**Verdict and later corrections.** One S matvec of F1(a) ≈ 1.4–1.6× the central S; rhs + back ≈ 2×; with FFT the scalar
solve takes the same 2–5 iterations per shift, flat to CFL 32; the acoustic part of M⁻¹ ≈ 1.5–2× central. Walls loaded.

### C.7.5 Inner-solve sweep on real states, 'prod' and white-noise columns (`t7_sweep.py`) and its true-check re-check

**Goal.** T1-style iteration counts to CFL 32 for (a) vs baseline; pass rule: counts flat beyond CFL 12.

**What it does.** T1 harness (one GCRO(10) solve from an empty kept space, FD chord). Two columns: 'prod' (right side
G₀, production τ_in, cap 100) and 'rnd' (white-noise right side, τ 1e-3, cap 400; the smooth G₀ puts almost nothing at
grid scale). Forms: F1, F2 (τ_S 1e-6), F1(a) (scalar GMRES + FFT, 1e-6), F2(a) (sparse LU), F3ad-k2-F2,
F3adA-k2-F2 ((a) in A_lin only), F3adA-k2-F2(a) ((a) in A_lin and base). Re-check (`t7_recheck.py`): every heated
inner-solve row and the unheated baselines re-run with the true check in restart mode.

**Equations.** C.0.5.

**Case and grid.** T1's 9 states, N = 128 (reduced form sets on heated states after the 17:25 re-plan; heated 'rnd'
limited to CFL ≤ 8 after 18:55; spot Mach 0.3 and heat-1000 'rnd' dropped at 22:00).

**Time steps.** CFL {0.5, 1, 2, 4, 8, 12, 16, 24, 32}; M in the tables (heat 30: 33.3·CFL).

**Simulation time.** One step. **Error.** None (counts); true residual stored per cell.

**Cost.** Counts; walls loaded.

**Results** (unheated, 'rnd' column):

| state | forms | CFL 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| wave rest | F1 / F1(a) | 26 / 4 | 50 / 4 | 55 / 5 | 58 / 6 | 62 / 7 | 65 / 8 |
| wave rest | F2 / F2(a) | 26 / 2 | 47 / 2 | 49 / 2 | 51 / 2 | 54 / 3 | 56 / 3 |
| wave rest | F3ad-k2-F2 / F3adA-k2-F2 / F3adA-k2-F2(a) | 26/14/2 | 47/45/2 | 49/66/2 | 51/63/2 | 54/67/3 | 55/71/3 |
| wave Mach 0.3 | F2 / F2(a) | 20 / 2 | 39 / 2 | 50 / 2 | 60 / 2 | 67 / 2 | 71 / 2 |
| wave Mach 0.7 | F2 / F2(a) | 20 / 2 | 36 / 2 | 46 / 2 | 53 / 2 | 64 / 2 | 69 / 2 |
| wave Mach 0.7 | F1 / F1(a) | 56 / 70 | 200 / 159 | 254 / 179 | 277 / 180 | 303 / 176 | 310 / 171 |

'prod' column, unheated: 1 iteration everywhere for the acoustic forms; heat-only H 68–100 (capped) from CFL 12.
Heated (production heat CG 1e-3): every form incl. H rises to 60–100 ('prod') from CFL 4–8.

**Verdict and later corrections.** Unheated: F2(a) and F3adA-k2-F2(a) flat at 2–3 iterations to CFL 32 (PASS); (a) in
A_lin alone is worse than baseline (the central base preconditions A badly). ERRATUM (LOG [T8] 21:45 and 23:56):
173 of the 882 cells claiming "ok" had true residual > 1.5τ (spot rest 41, Mach 0.7 h30 38, Mach 0.3 h30 37, wave rest
h30 29, h1000 19, unheated wave rest 9; worst 4e9 τ). Unheated: the chosen arm is unaffected (F2(a) CFL 32 'rnd' = 3,
0 restarts); several baseline cells were optimistic (F2 CFL 32 'rnd' is 400-capped, not 56), so the gain is larger.
**Heated 'rnd' column WITHDRAWN entirely**: with the true check every form caps at 400 from CFL 0.5–2 and the true
residual diverges (1e7 … 1e133 or nan); the sentence "F2(a) 136 / 162 vs 400" is withdrawn. Heated 'prod': the
re-check reproduces the counts to the digit in most cells; exceptions Mach-0.3 CFL ≥ 12 (several become capped) and
wave rest CFL 4 (F2(a) 69 → >100). Re-check files `results/T7/recheck_*__optionB.json` (originals kept).

### C.7.6 Exact heat block probe (`t7_exh_probe.py`)

**Goal.** Separate the inexact heat block from the acoustic factor beyond CFL 4.

**What it does.** The C.7.5 harness with heat CG 1e-10 instead of 1e-3 (one change).

**Equations.** As C.7.5.

**Case and grid.** Heated wave at rest and heated Mach-0.3 wave (heat 30), N = 128; 64 cells.

**Time steps.** CFL 4 / 8 / 16 / 32 (M 133 … 1067).

**Simulation time.** One step. **Error.** None (counts). **Cost.** Walls loaded (per cell, in the JSON).

**Results** ('prod' / 'rnd'):

| state | form | CFL 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| wave rest h30 | H | 5 / >400 | 25 / >400 | 47 / >400 | 36 / >400 |
| | F2 | 3 / 54 | 12 / 116 | 37 / 179 | 45 / 192 |
| | F2(a) | 9 / 37 | 15 / 71 | 54 / 120 | 55 / 140 |
| | F3adA-k2-F2(a) | 7 / 41 | 21 / 165 | 63 / 196 | 57 / 185 |
| wave Mach 0.3 h30 | F2 | 16 / 62 | 42 / 139 | 79 / >400 | 74 / >400 |
| | F2(a) | 8 / 40 | 19 / 120 | 95 / >400 | 95 / 185 |
| | F3adA-k2-F2(a) | 5 / 25 | 10 / 116 | 93 / >400 | 91 / >400 |

**Verdict and later corrections.** With exact heat, (a) halves the counts at CFL 4–8; counts NOT flat beyond CFL 12
with heat (54–95 at CFL 16–32): the heated product limit, not dissipation. This probe stored no true residual (the JSON
has none), so its heated 'rnd' entries belong to the class withdrawn by the erratum, although the erratum does not
name this table (D9).

### C.7.7 M⁻¹ cost relative to H on the heated cells

**Goal.** The T1 cost bound (≤ 2× H for products, ≤ 4× for F3).

**What it does.** Ratio of measured M⁻¹ wall to H wall in the same cell, median over the 51 heated 'prod' cells.

**Equations.** ratio = wall(M⁻¹)/wall(H), same cell.

**Case and grid / Time steps / Simulation time.** As C.7.5 (heated 'prod' cells).

**Error.** None.

**Cost / Results** (median, interquartile range; loaded): F1 1.74 (1.38–2.07); F1(a) 1.48 (1.23–1.87); F2 2.53
(1.62–3.66); F2(a) 1.10 (0.97–1.31; sparse LU, not the 3D route); F3ad-k2-F2 4.81 (3.49–8.02); F3adA-k2-F2(a) 2.42
(1.96–2.97).

**Verdict and later corrections.** Every (a) form within the bounds; baseline F2 and F3 fail them. Declared bundled
change: F1(a) uses GMRES+FFT while the F1 baseline uses Jacobi-COCG (ablation: central F1 with FFT-GMRES takes the same
2–5 its at ≈ 0.65× the S wall).

### C.7.8 Marches with candidate (a) (`t7_march.py`, T2 protocol)

**Goal.** Cost, stability and accuracy together for the best candidate, ladder to CFL 32.

**What it does.** T2's driver (imported read-only) with the T7 arms; baselines at τ_S 1e-6.

**Equations.** C.0.4–C.0.5; arms F2, F3ad-k2-F2, F2(a), F3adA-k2-F2(a).

**Case and grid.** Unheated wave at rest (M = 1.11·CFL), heated Mach-0.3 wave and heated wave at rest
(M = 33.3·CFL), N = 128.

**Time steps.** CFL 2 / 4 / 8 / 16 / 32 (heated: M 66.7 / 133 / 267 / 533 / 1067; Δt from C.0.3).

**Simulation time.** 0 → 31Δt (RK3 start + 30 steps).

**Error.** rel_err at T vs T2's RK3 reference (C.5.1).

**Cost.** Raw f per step.

**Results** (status, err, f/step):

| state | arm | CFL 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| wave rest, no heat | F2 | 2.4e-3, 12.8 | 9.1e-2, 25.1 | 0.93, 72.7 | 1.00, 96.0 | FAIL step 8 floor |
| | F3ad-k2-F2 | 2.4e-3, 12.8 | 9.1e-2, 24.4 | 0.93, 72.0 | 1.00, 96.0 | FAIL step 7 floor |
| | F2(a) | 2.4e-3, 10.0 | 9.1e-2, 10.0 | 0.93, 10.0 | 1.00, 11.0 | 1.00, 11.0 |
| | F3adA-k2-F2(a) | 2.4e-3, 10.0 | 9.1e-2, 10.0 | 0.93, 10.0 | 1.00, 11.0 | 1.00, 11.0 |
| wave Mach 0.3, heat 30 | F2 | 9.9e-4, 32.3 | FAIL step 3 | FAIL step 1 | FAIL | FAIL |
| | F3ad-k2-F2 | 9.8e-4, 26.2 | 9.0e-3, 61.8 | FAIL step 1 | FAIL | FAIL |
| | F2(a) | 9.9e-4, 25.9 | 9.0e-3, 50.4 | FAIL step 1 | FAIL | FAIL |
| | F3adA-k2-F2(a) | 9.9e-4, 18.0 | 9.0e-3, 27.7 | FAIL step 1 | FAIL | FAIL |
| wave rest, heat 30 | F2 | 2.7e-3, 32.8 | FAIL step 1 | FAIL | FAIL | FAIL |
| | F3ad-k2-F2 | 2.8e-3, 27.8 (fails at CFL 1) | FAIL | FAIL | FAIL | FAIL |
| | F2(a) | 2.8e-3, 23.0 | FAIL step 1 | FAIL | FAIL | FAIL |
| | F3adA-k2-F2(a) | 2.7e-3, 14.1 | 3.5e-2, 32.4 | FAIL step 1 | FAIL | FAIL |

Recomputed ratios: unheated CFL 4, 24.4/10.0 = 2.44 and 25.1/10.0 = 2.51 (report 2.4–2.5×); heated Mach 0.3 CFL 4,
61.8/27.7 = 2.23 (report 2.2×); heated Mach 0.3 CFL 2, 26.2/18.0 = 1.46 vs the baseline spec F3 (report says 1.8×;
1.8× is the ratio to F2, 32.3/18.0 = 1.79) (D1).

**Verdict and later corrections.** Chosen: (a) used as F3adA-k2-F2(a). Unheated: guarded march accepted to CFL 32 at
10–11 f/step (2 passes, 1 inner it per pass); accuracy, not the solver, ends the useful range (err 0.09 at CFL 4, ≥ 0.93
from CFL 8). Heated: raises the guarded step on the heated wave at rest from 2 to 4; every arm fails at CFL 8 at step 1
by the floor rule. Pass/fail: no heat PASS; heat 30 / 1000 FAIL (heat-acoustic product + heat block). Walls loaded.

---

## C.8 Stream T8: heated-failure fixes (one change each from P = F3adA-k2-F2(a))

Common: true check on (restart) for inner solves, τ_S 1e-6, option B, two-solve μ⁻¹, 30-step T2-protocol marches,
walls loaded and VOID for any cell active 04:03–13:04 on 10-10. The T8 helper stalled at about 04:00 (watchdog); its
queue continued; the coordinator wrote report/T8 at 13:09 from the finished files.

### C.8.1 Adiabatic sound speed in (a)'s dissipation (item 1, `t8_symbols.py`)

**Goal.** Make the dissipation's sound speed consistent with J (adiabatic c instead of the heat-consistent c_e).

**What it does.** Symbol table (T7 format) of (a) vs "ac": |Â|_c = R diag(|u + (λ − u)c/c_e|) R⁻¹ (Â's eigenvectors
kept; at rest |Â₀|_c = (c/c_e²)Â₀²); central part unchanged. Then dense ripple probe and inner solves as confirmation.

**Equations.** As above; check ac = a at w = 0: 7.1e-15.

**Case and grid.** Uniform background, Mach {0, 0.3, 0.7} × r_h {0, 30, 1000}; F1, F2, F3/F2.

**Time steps.** CFL 1 / 4 / 8 / 12 / 16 / 24 / 32.

**Simulation time.** None. **Error.** None. **Cost.** Not recorded.

**Results** (F1 = F2 at rest, r_h 30, (a) / ac): CFL 8 0.49 / 0.39; CFL 12 0.32 / 0.15; CFL 16 0.09 / −0.08; CFL 32
−1.03 / −1.80. Mach 0.3 unchanged; Mach 0.7 slightly less negative (−4.63 → −4.33 at 32); F3/F2 1.00 throughout.
Dense ripple CFL 16: −0.94 vs −0.69. Inner solves on the heated wave at rest: 64–73 iterations at CFL 4–32.

**Verdict and later corrections.** Rejected. Corrects T7 §1 (C.7.1 verdict).

### C.8.2 Dense ripple probe: boost variants and amplitude scan (item 3, `t8_dense_probe.py`)

**Goal.** Fix F2's defect under a variable small velocity.

**What it does.** Dense min Re eig of M⁻¹A (number of negative eigenvalues in brackets) for F2(a), F2(a)-absu (boost with
|u|), F2(a)-off_sc (boost off in cells whose ±3 neighbourhood contains a sign change of u), F2(a)-ac, F1(a); plus a
ripple-amplitude scan.

**Equations.** C.0.5 with the named boost change.

**Case and grid.** N = 64, r_h 30: pure 1 % velocity ripple (uniform ρ, p), the wave at rest, the Mach-0.3 wave.

**Time steps.** CFL 8 / 16 / 32.

**Simulation time.** None. **Error.** Dense vs symbol F2(a). **Cost.** Not recorded.

**Results.**

| state | CFL | symbol F2(a) | F2(a) | absu | off_sc | ac | F1(a) |
|---|---|---|---|---|---|---|---|
| ripple | 8 | 0.50 | 0.37 (0) | 0.11 (0) | 0.40 (0) | 0.24 (0) | 0.25 (0) |
| ripple | 16 | 0.10 | −0.69 (8) | −0.45 (4) | −0.47 (8) | −0.94 (12) | 0.03 (0) |
| ripple | 32 | −0.92 | −7.86 (20) | −9.79 (24) | −5.10 (20) | −6.77 (20) | −0.91 (4) |
| wave rest | 16 | 0.11 | −0.61 (8) | −0.41 (4) | −0.51 (8) | −0.59 (12) | 0.03 (0) |
| wave Mach 0.3 | 16 | −0.02 | −0.02 (16) | −0.02 (16) | −0.02 (16) | −0.02 (16) | −0.78 (12) |

Amplitude scan at CFL 32: ripple 1e-2 / 1e-3 / 1e-4 gives −7.86 / −1.83 / −1.06 (symbol −1.03); a mean flow of 0.05
with no sign change gives −1.63.

**Verdict and later corrections.** absu worse (rejected); off_sc marginal, stays negative from CFL 16 (not adopted;
inner solves on the wave at rest 45–70). The defect is a velocity-gradient effect of the boosted heat-consistent product
under stiff heat, not a sign-change effect; F3ad-exact is immune. Refines T7 §2.

### C.8.3 Heat-block defect measure (`t8_heatblock.py`)

**Goal.** Is the 3D lane's heat-block coupling defect present in the 1D heat block, and does the temperature form fix it?

**What it does.** Residual measure ‖E(X)Hv − v‖/‖v‖, E(X) by Horner on the exact heat Jacobian, scaled variables,
fixed-seed noise v in ρ / m / E / all fields; H = production 6c or temperature form, CG 1e-3 or 1e-10.

**Equations.** 6c and TH of C.0.5.

**Case and grid.** Heated wave at rest, heated Mach-0.3 wave, spot at rest, moving spot (heat 30), N = 128.

**Time steps.** CFL 2 / 4 / 8 (x_heat 151 / 301 / 602).

**Simulation time.** None.

**Error.** The residual measure above (relative, Euclidean on the scaled vector).

**Cost.** Not recorded.

**Results** (wave at rest, 6c CG 1e-3 / 6c CG 1e-10 / TH CG 1e-3 / TH CG 1e-10):

| CFL | ρ noise | m noise | E noise | all fields |
|---|---|---|---|---|
| 2 | 3.6e4 / 8.1e3 / 0.68 / 1.0e-4 | 2.4 / 0.51 / 2.8e-5 / 8.0e-9 | 0.38 / 8.7e-5 / 0.38 / 8.7e-5 | 1.7e4 / 2.9e3 / 0.23 / 6.0e-5 |
| 4 | 1.0e6 / 1.6e5 / 11 / 6.2e-4 | 71 / 13 / 3.2e-4 / 3.7e-8 | 9.6 / 4.5e-4 / 9.6 / 4.5e-4 | 4.0e5 / 7.1e4 / 4.4 / 2.9e-4 |
| 8 | 2.4e7 / 4.8e6 / 220 / 8.5e-3 | 1.7e3 / 330 / 7.5e-3 / 3.2e-7 | 220 / 5.7e-3 / 220 / 5.7e-3 | 1.6e7 / 2.0e6 / 84 / 3.4e-3 |

Spots at CFL 8, TH CG 1e-10, all fields: 0.68 (rest), 0.60 (moving). One factor (I − gL) at CFL 2, ρ-only: forward error
7.6e-3 (6c, CG 1e-10) vs 8.5e-7 (TH).

**Verdict and later corrections.** Defect present in 1D: 6c's single Richardson correction is spent on the e_T
coupling. At CG 1e-3 the E-row tolerance dominates both forms (E-only noise identical). Basis of arm TH.

### C.8.4 1D vs 3D defect magnitude reconciliation (`t8_heatblock_reconcile.py`)

**Goal.** Explain why the 1D residual defect (up to 1e7) is far larger than the 3D lane's (~4).

**What it does.** Same measure as C.8.3 over a CFL ladder, in two norms (production weighted, and raw state-scaled), plus
the forward error against the dense exact E(X)⁻¹ and cond E(X).

**Equations.** Residual defect = ‖E(X)Hv − v‖/‖v‖; forward error = ‖Hv − E(X)⁻¹v‖/‖E(X)⁻¹v‖.

**Case and grid.** Heated wave at rest, heat 30, N = 128.

**Time steps.** CFL 0.05 / 0.1 / 0.25 / 0.5 / 1 / 2 / 4 / 8 (x_max 3.8 / 7.5 / 18.8 / 37.6 / 75.3 / 150.6 / 301.2 /
602.4).

**Simulation time.** None. **Cost.** Not recorded.

**Error / Results.** All-field residual defect of 6c (weighted): 2.2e-3 / 2.0e-2 / 0.65 / 12 / 230 / 4.1e3 / 1.0e5 /
3.1e6; forward error of 6c flat at 2e-4 … 7e-4 at every CFL; TH forward error 2e-7 … 1.4e-6; cond E(X) 64 → 2.5e11
(≈ x⁴). The two norms agree within 30 %.

**Verdict and later corrections.** Not a contradiction: stiffness enters the residual measure through ‖E(X)‖; the 3D
value (≈ 4 ρ, 1.8 all) sits where 1D has x_max ≈ 20–40. The structural defect (forward 5e-4 vs 5e-7) is the same in 1D
and 3D. LOG timestamps "01:40" were written at about 01:45 (clock note).

### C.8.5 Inner-solve ledger (true check on; `t8_sweep.py`)

**Goal.** Inner-solve effect of each single change from P.

**What it does.** T1 harness ('prod' right side G₀, true check restart, τ_S 1e-6) for the ledger arms.

**Equations.** C.0.5 with: ac (C.8.1), cg5 / cg7 / cg10 (heat CG 1e-5 / 1e-7 / 1e-10 in the base), absu / offsc
(C.8.2), k3 / k4, adbase (base F2(a) also adiabatic), TH, TH-H (heat-only H with TH), Hprod.

**Case and grid.** Heated wave at rest and heated Mach-0.3 wave; spots at rest and Mach 0.3 (heat 30), N = 128.

**Time steps.** CFL 2 / 4 / 8 / 16 / 32 (heat 30: M = 66.7 … 1067).

**Simulation time.** One step. **Error.** None (counts). **Cost.** Counts; walls loaded.

**Results.** Mach 0.3 at CFL 4 / 8: cg5 / cg7 / cg10 5 / 10 each; k3 4 / 13; k4 3 / 9; adbase 87 / 58; TH at CFL 2 /
4 / 8: 3 / 5 / 11. Spots CFL 4: TH 6 (moving; P 9), 7 (rest; P 16). Wave at rest: TH 2 / 9 / cap at CFL 2 / 4 / 8;
cg7 and cg10 diverge where cg5 takes 9; ac 64–73 at CFL 4–32; offsc 45–70; adbase 59–72; k3 14–72, k4 diverges;
TH-H 5 / 25 vs Hprod 42 / 34 at CFL 4 / 8.

**Verdict and later corrections.** True-checked isolated solves on the heated wave at rest are erratic (P runs to the
400 cap with diverging true residuals at CFL 4–32 while its march completes CFL 4); reading (a hypothesis): the
restart from the true residual on a non-additive FD chord of scaled condition ~1e10 diverges. Consequence: on that state
arms are ranked by marches. The 26 T8 cells computed before the true check was turned on were moved to
`results/T8/superseded_no_truecheck/`. T8's own heated prod rows show false convergences ('!') in the tight-heat-CG arms
at CFL ≥ 8 (LOG 23:56).

### C.8.6 March ledger (`t8_march.py`), including the E25 floor-band rescue and kept-space reset

**Goal.** Which single change lets the guarded march pass the heated failures; the arm to carry into 3D.

**What it does.** T2 protocol marches of P and each one-change arm; band = E25 rescue pass at τ_in/10 when
1e-3 < floor ≤ 2e-3‖G₀‖ (mirrored from E25 `e25_guard.py`, read-only); reset = kept space emptied at the start of every
pass.

**Equations.** C.0.4–C.0.5 with the named change.

**Case and grid.** Heated Mach-0.3 wave and heated wave at rest (heat 30); spots at rest and Mach 0.3 at CFL 4; N = 128.

**Time steps.** CFL 2 / 4 / 8 / 16 = M 66.7 / 133.3 / 266.7 / 533 × h_RK3; Mach-0.3 wave Δt = 0.0119 / 0.0238 /
0.0476 / 0.0952; wave at rest Δt = 0.0154 / 0.0308 / 0.0617 / 0.1234.

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs the RK3 reference at Δt_RK3/4 (C.5.1).

**Cost.** Raw f per step; L x products and scalar matvecs; walls VOID/loaded.

**Results** (f/step, err; "X1" = fails at step 1, floor):

| state | arm | CFL 2 | CFL 4 | CFL 8 | CFL 16 |
|---|---|---|---|---|---|
| Mach 0.3 h30 | H (production) | 114.1, 9.9e-4 | X1 | X1 | – |
| | P | 18.0, 9.86e-4 | 27.7, 8.97e-3 | X1 | X1 |
| | P + band | 18.0 | 27.7 | X1 (band fires, rescue fails: G/G0 3.0e-3) | X1 |
| | P + reset | 18.0 | 29.0 | 271, 0.219 | X1 |
| | **P + TH** | **18.0, 9.86e-4** | **23.2, 8.97e-3** | **55.6, 0.219** | (queued, not reported) |
| | P + TH + reset | 18.0 | 24.5 | 60.5, 0.219 | – |
| | P + cg5 / P + cg7 | 17.8 / 17.8 | 22.6 / 23.0 | 58.3 / 56.8, 0.219 | X1 / X1 |
| | P + cg7 + reset | 18.0 | 23.9 | 59.4, 0.219 | X1 |
| | P + k3 / P + k4 | 14.0 / 14.0 | 22.6 / 18.6 | X1 / X at step 2 | X1 |
| | P + adbase | X1 | X1 | X1 | X1 |
| | P + reset + band | 18.0 | 29.0 | 271, 0.219 | X1 |
| | H + TH | X1 | X1 | X1 | – |
| wave rest h30 | H (production) | X1 | X1 | X1 | – |
| | P | 14.1, 2.70e-3 | 32.4, 3.45e-2 | X1 | X1 |
| | P + band / reset / reset + band | 14.1 / 14.7 / 14.7 | 32.4 / 30.6 / 30.6 | X1 | X1 |
| | P + cg5 / P + cg7 | 14.2 / 14.9 | 28.2 / 30.6 | X1 | X1 |
| | P + k4 | 10.4 | 17.2 | X1 | X1 |
| | **P + TH** | **14.6, 2.69e-3** | **28.9, 3.43e-2** | X1 | – |
| | P + TH + reset | 14.2 | 27.9 | X1 | – |
| spot rest h30, CFL 4 | H / P / P+TH / H+TH | – | all X1; f/step 95 / 37 / 19 / 91 | – | – |
| spot Mach 0.3 h30, CFL 4 | H / P / P+TH / H+TH | – | H, H+TH X1; P, P+TH fail at step 27 (floor) | – | – |

Heated Mach-0.3 CFL 4: L x products per step 313 (P+TH) vs 496 (P); scalar matvecs 3246 vs 3649; cg5 4218 scalar heat
matvecs vs P's 3649. Recomputed: 313/496 = 0.63 (37 % fewer, as reported); CFL 4 f 23.2 vs 27.7 (16 % fewer), CFL 2 equal
(0 %). P+TH vs RK3 on the same f (Mach 0.3, CFL 2): 18.0/0.0119 = 1.5e3 f per unit time (start excluded) vs RK3 16 814
→ ≈ 0.09×.

**Verdict and later corrections.** Arm to carry into 3D: **P+TH**. The band does not rescue (only the Mach-0.3 CFL-8
step-1 failure was inside the band; every other floor > 2e-3 G₀); the reset rescues P at CFL 8 (271 f/step); TH alone
completes CFL 8 at 55.6 f/step. TH does not fix the heated wave at rest at CFL 8 or the density spots at CFL 4 (T3's
frozen-chord stall). Accuracy at CFL 8 is 0.22 (stable, not accurate). VOID/WITHDRAWN: the cg5 CFL-8 cell ("wall cap
after step 12", 2707 s/step counting the sleep) and the P+reset+band CFL-8 cell (wall cap after step 27 at 01:40, load)
were moved to `results/T8/march_optionB/quarantine/*__pre_sleep_void.json` and rerun (58.3 and 271 f/step above); the
earlier wall figures "0.70 s vs 5.14 s per step" are withdrawn. The report's "matches P's error to 4 digits" is not
supported at rest (2.70e-3 vs 2.69e-3; 3.45e-2 vs 3.43e-2) (D10). The report also states the item-2 wall question is
undecidable under load.

---

## C.9 Stream T9 (phase 2): 1D support for the 3D lane A1, on pe_pfloor

Common: weights **pe_pfloor** (C.0.4) unless stated; heat ratio 30; marches T2 protocol (RK3 start + 30 steps,
T = 31Δt, error vs RK3 at Δt_RK3/4); f-calls primary, walls loaded and 1D-overhead bound. Arm names (code/t9_lib.py):
TH = P+TH; modifiers 1s (one-solve μ⁻¹), tc (true check, restart), s2g (stall2g), chpred / ch1 / chk (chord
re-linearised at the predictor / once at the pass-1 iterate / at every residual evaluation starting at u^P, with the
kept space emptied whenever the chord changes; f reused from G, so no extra f), fftN (portable F2(a) shifted solve to
1e-N), fft0 (the mean-state inverse alone), ubar / wbar (base boost velocity / blend weight replaced by its spatial
mean), reset, band, tauX, cgX, exch (exact dense chord solves, diagnostic). B9 = TH+1s+tc; B9s = B9+s2g.

### C.9.1 Complex heat poles on every heat-block path (`t9_heatverify.py`)

**Goal.** Verify that every heat-block path handles the complex factors (I − (Δt/p_j)L) of pe_pfloor.

**What it does.** Compares, against dense exact solves: the product of factors vs E(X); one TH factor and the whole TH
block with an exact E-row solve; the E-row COCG vs a dense solve; a Hermitian (conjugated) CG as invalid control; the
imaginary part left by conjugate pairs on a real vector; the as-used forward error of TH and 6c (CG 1e-3).

**Equations.** ∏_j (I − g_j X) = E(X), g_j = Δt/p_j; COCG = CG recurrence with non-conjugated rᵀz.

**Case and grid.** 5 heated states (waves at rest and Mach 0.3, both spots, heat-1000 wave at rest), N = 128;
pe_pfloor and option B side by side; fixed-seed noise in the step's scaled variables.

**Time steps.** CFL 2 / 4 / 8.

**Simulation time.** None. **Cost.** TH uses 20–35 % more E-row CG matvecs than 6c (e.g. 230 vs 188 at CFL 2), the same
in both sets.

**Error.** Relative forward differences; ‖Im‖/‖Re‖ for conjugate pairs.

**Results.**

| check | worst (pe_pfloor) |
|---|---|
| ∏(I − g_jX) = E(X) | 3.6e-16 |
| one TH factor (exact E-row) vs dense (I − gL)⁻¹ | 1.9e-14 |
| whole TH block vs dense factor sequence | 4.6e-14 |
| E-row COCG at 1e-14 vs dense | 3.9e-14 (77–194 its, within 5 % of option B) |
| Hermitian CG (invalid control) | error 1–12, 3000 its |
| conjugate pair on a real vector, exact solves | ‖Im‖/‖Re‖ 2e-16 |
| same with TH, CG 1e-3 | 1e-7 … 3e-6 (dropped by np.real) |
| whole block as used, TH | waves 1–2.6e-7, spots 4e-6 … 1.5e-5 (option B 2.3e-7 … 1.9e-5) |
| whole block as used, 6c | 9e-4 … 7e-3 (option B 9e-3 … 2.3e-2; cond E(X) 3.5× smaller with pe_pfloor) |

**Verdict and later corrections.** Nothing in the heat-block code had to change; the E-row CG is already COCG. Counting
note: 6c applies L to real and imaginary parts separately (2 Lx per complex factor). CONTRADICTION (reconciled): the
5-factor product first disagreed with a dense LU of E(X) by up to 1.0 at heat 1000 because cond E(X) = 5e15 … 3e22
there (1e8 … 1e12 at heat 30); the reference became the dense factor sequence; the first run is in
`results/T9/quarantine/T9_heatverify__denseEref.*`.

### C.9.2 P+TH ported to pe_pfloor (task 1)

**Goal.** Repeat T8's P+TH cells on pe_pfloor; differences against option B in f/step, error, stops.

**What it does.** Arms TH (exactly T8's settings: two-solve, check off — one change = the weights), TH+tc, TH+1s.

**Equations.** C.0.4–C.0.5 with the pe_pfloor E (complex heat factors).

**Case and grid.** Heated Mach-0.3 wave and heated wave at rest, N = 128.

**Time steps.** Mach 0.3: CFL 2 / 4 / 8 = M 66.7 / 133 / 267, Δt 0.0119 / 0.0238 / 0.0476. Rest: CFL 2 / 4 = Δt 0.0154 /
0.0308.

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs RK3 at Δt_RK3/4.

**Cost.** Raw f per step; shifted solves.

**Results** (f/step, err):

| cell | option B P+TH (T8) | pe TH | pe TH+tc | pe TH+1s |
|---|---|---|---|---|
| Mach 0.3, CFL 2 | 18.0, 9.86e-4 | 17.9, 7.49e-4 | 21.9, same | 17.9, same |
| Mach 0.3, CFL 4 | 23.2, 8.97e-3 | 22.8, 2.23e-2 | 26.8 | 22.9 |
| Mach 0.3, CFL 8 | 55.6, 0.219 | 57.8, 0.472 | 63.5 | 57.2 |
| rest, CFL 2 | 14.6, 2.69e-3 | 15.0, 6.21e-4 | 19.5 | 14.8 |
| rest, CFL 4 | 28.9, 3.43e-2 | 27.8, 1.95e-2 | 33.2 | 26.4 |

**Verdict and later corrections.** All cells complete, as with option B. The true check costs 4–6 f/step and changes no
error; one-solve halves the shifted solves (356 vs 712) with errors equal to 3 digits. pe_pfloor is 2.5× / 2.2× LESS
accurate on the heated Mach-0.3 wave at CFL 4 / 8 (recomputed 2.23e-2/8.97e-3 = 2.49, 0.472/0.219 = 2.16) and more
accurate at CFL 2 and at rest. Rows TH and TH+tc are TWO-solve; every later T9 arm carries 1s.

### C.9.3 The step's linear scheme from dense matrices (`t9_linscheme.py`)

**Goal.** Independent check that the weight-set accuracy differences of C.9.2 are a property of the weights, not of the
solver.

**What it does.** Linearises about the uniform background of a wave state (f(Ū) = 0); runs the exact linear scheme
(C.0.4, K = Δt(J − L)) with dense J (central-FD columns) and dense L: u₀ = wave perturbation, u₁ = expm(ΔtJ)u₀ (exact
start), then 30 steps; plus the Fourier analysis at the wave's mode (6×6 two-step companion, 3 principal roots vs
exp(Δt eig Ĵ)).

**Equations.** $[E - EW_{n+1}K - EW_d K(X+K)]u_{n+1} = [P + EW_n K]u_n + EW_{n-1}Ku_{n-1}$.

**Case and grid.** Heated Mach-0.3 wave, heated wave at rest, unheated Mach-0.3 wave; N = 128; both weight sets.

**Time steps.** CFL 2 / 4 / 8 (M 67 / 133 / 267 heated; 2 / 4 / 9 unheated).

**Simulation time.** 0 → T = 31Δt (exact start interval + 30 steps).

**Error.** Against expm(TJ)u₀ at T, with the march's norm (E13 rel_err on Ū + u).

**Cost.** Not recorded.

**Results.**

| state | CFL | pe_pfloor | option B | heat mode Δtλ, amp ratio pe / B |
|---|---|---|---|---|
| wave Mach 0.3 h30 | 2 / 4 / 8 | 6.38e-4 / 1.615e-2 / 0.466 | 7.60e-4 / 7.63e-3 / 0.2045 | −1.21 / −2.42 / −4.84: 0.999/1.000, 0.954/1.021, 2.08/1.46 |
| wave rest h30 | 2 / 4 / 8 | 4.78e-4 / 1.29e-2 / 0.424 | 2.21e-3 / 3.30e-2 / 0.222 | −1.19 / −2.38 / −4.76 |
| wave Mach 0.3 h0 | 2 / 4 / 8 | 1.286e-3 / 3.94e-2 / 0.910 | identical | – |

**Verdict and later corrections.** Matches the marches within 15–35 % (e.g. 6.38e-4 vs 7.49e-4) and is identical
without heat (x = 0, same μ): the differences belong to the weight set on the heat-coupled mode at the wave scale
(Δtλ = −1.2 … −4.8). Also predicts err 0.42 at heated rest CFL 8 (march 0.43, C.9.9).

### C.9.4 Portable F2(a) shifted solve with variable velocity (`t9_f2a_portable.py`)

**Goal.** Replace the 1D sparse LU of (B_a − rI) by a 3D-portable route (open item of T6/T7); verify to 1e-12 and cost it.

**What it does.** GMRES(30) on the full 3N system (B_a − r₁I)x = q, right-conditioned by the EXACT inverse of
the same operator at the mean state (block-circulant: one 3×3 solve per Fourier mode in 1D, 5×5 in 3D, between one
forward and one inverse FFT).

**Equations.** Conditioner $C^{-1} = \mathcal F^{-1}\,\mathrm{blockdiag}_k[(\hat B_a(\bar U, k) - r_1 I)^{-1}]\,\mathcal F$.

**Case and grid.** Near-uniform states (waves at rest / Mach 0.3 / 0.7, spots, heat 30), new variable-velocity states
u = Mach·c·sin 2πx (Mach 0.3, 0.7; heat 0 and 30); N = 128; 50 cells.

**Time steps.** CFL 1 / 4 / 8 / 16 / 32.

**Simulation time.** None.

**Error.** GMRES at 1e-13 vs a dense solve: 3e-15 … 1.2e-13 (pass 1e-12). One-solve vs two-solve 5e-17 … 7e-17;
backward error on μ(B) 1e-17.

**Cost.** Iterations per shifted solve = B_a matvecs = conditioner applications (1D walls 0.05 f and 0.07 f each).

**Results** (iterations at tol 1e-3):

| state | CFL 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| waves rest / Mach 0.3 / 0.7, heat 30 | 2 | 2 | 2 | 2–3 | 2–3 |
| spot rest / moving spot | 2 | 2 | 3–4 | 3–5 | 3–6 |
| variable u, Mach 0.3 | 4 | 6–7 | 10 | 16 | 15–16 |
| variable u, Mach 0.7 | 5 | 12–13 | 24–26 | 40–51 | 43–48 |
| no conditioner (scale) | 11–13 | 32–42 | 63–82 | 119–162 | 210–320 |

**Verdict and later corrections.** Exact; nearly flat on near-uniform states; NOT flat under sign-changing variable
velocity (the conditioner alone has error 0.1–1.2 there). A cheaper variable-velocity conditioner was not built (open).

### C.9.5 The portable F2(a) solve inside F3 (inner solves, `t9_inner.py`)

**Goal.** Does the portable route keep the sparse-LU outer counts inside F3?

**What it does.** T1 harness, true check on, production τ_in; arms TH+1s with LU, fft3, fft6, fft0; also ubar / wbar.

**Equations.** As C.9.4 inside F3adA-k2-F2(a) + TH.

**Case and grid.** Heated Mach-0.3 wave, heated wave at rest, spots, variable-u Mach 0.3 / 0.7 heat 30; N = 128.

**Time steps.** CFL 4 / 8 / 16 (spots 8 / 16).

**Simulation time.** One step. **Error.** None (counts). **Cost.** Counts.

**Results** (GCRO iterations; cap = 100):

| state | CFL | LU | fft3 | fft6 | fft0 |
|---|---|---|---|---|---|
| wave Mach 0.3 | 4 / 8 / 16 | 5 / 11 / cap | 5 / 10 / cap | 5 / 11 / cap | 9 / 27 / cap |
| wave at rest | 4 / 8 / 16 | 7 / cap / cap | 7 / cap / cap | 7 / cap / cap | 2 / 10 / 30 |
| spot at rest | 8 / 16 | 14 / cap | 19 / 54 | 13 / 42 | cap / cap |
| moving spot | 8 | 43 | 29 | 34 | cap |
| variable u Mach 0.3 | 4 / 8 / 16 | 20 / cap / cap | 24 / 74 / 78 | 31 / cap / cap | 58 / cap / cap |
| variable u Mach 0.7 | 4 / 8 | 81 / cap | 78 / cap | 78 / cap | 71 / cap |

ubar on the wave at rest: 9 / 36 at CFL 8 / 16 instead of capping; ubar hurts in variable flow (velsin Mach 0.3 CFL 4:
56 vs 20); wbar does not help.

**Verdict and later corrections.** The 1e-3 portable solve keeps or beats the LU counts in every heated cell; the
mean-state base wins at rest because of the boost (T7/T8's ±0.01 velocity-ripple defect); ubar not adopted.

### C.9.6 k / τ trade-off (task 2b, marches)

**Goal.** Total f per step and stops against k (inner GMRES iterations on A_lin) and inner τ.

**What it does.** B9 = TH+1s+tc with k = 1 / 2 / 3 and τ_in production / looser / tighter.

**Equations.** F3(k) of C.0.5.

**Case and grid.** Heated Mach-0.3 wave, heated wave at rest; N = 128.

**Time steps.** Mach 0.3 CFL 2 / 4 / 8 (Δt 0.0119 / 0.0238 / 0.0476); rest CFL 2 / 4 (Δt 0.0154 / 0.0308).

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs RK3 Δt_RK3/4 (equal across k to 3 digits).

**Cost.** Raw f per step; Lx, E-row CG matvecs, shifted solves, A_lin products.

**Results** (f/step):

| cell | k = 1 | k = 2 | k = 3 |
|---|---|---|---|
| Mach 0.3, CFL 2 / 4 / 8, τ 3e-3 (production) | 29.4 / 42.6 / fails | 21.9 / 26.9 / 61.7 | 18.0 / 22.0 / 48.4 |
| same, τ 1e-2 | 26.0 / 41.1 / fails step 30 | 18.0 / 24.7 / 61.5 | 18.0 / 22.0 / 46.1 |
| same, τ 1e-3 | 31.5 / 47.8 / fails | 22.0 / 30.1 / non-finite | 18.0 / 25.7 / non-finite |
| rest, CFL 2 / 4, τ 3e-2 (production) | 25.4 / 38.0 | 19.2 / fails step 22 | 17.4 / 22.4 |
| rest, τ 1e-1 | 31.7 / 41.0 | 22.4 / 33.0 | 16.0 / 24.0 |

Mach 0.3 CFL 8, k = 3 vs k = 2 per step: Lx 876 vs 867, E-row CG matvecs 12 205 vs 11 388, shifted solves + A_lin
products 53.6 vs 49.3. Recomputed: 48.4/61.7 = 0.78 (21 % fewer f, as reported).

**Verdict and later corrections.** k = 3 is cheapest and most robust; tighter τ (1e-3) is never cheaper and less
robust. The k = 2 rest CFL-4 failure at step 22 is the true-check restart divergence (C.9.11, item "check off").

### C.9.7 Dense linearisation diagnostic (`t9_chord_dense.py`)

**Goal.** Which linearisation binds on the heated rest wave at CFL 8 and on density spots at CFL 4?

**What it does.** Exact dense solves from the predictor with the chord at uₙ (production), at the predictor, refreshed
once, refreshed at every iterate, and exact Newton; G/G0 per iteration.

**Equations.** u_{k+1} = u_k + A(u_*)⁻¹G(u_k) with u_* = uₙ / u^P / u₁ / u_k; Newton with the exact Jacobian of G.

**Case and grid.** Heated wave at rest CFL 8; spot at rest CFL 4; moving spot CFL 4; N = 128 (pe_pfloor).

**Time steps.** CFL 8 (M 267, Δt 0.0617) and CFL 4 (M 133).

**Simulation time.** First step.

**Error.** ‖G‖/‖G₀‖ per iteration (nonlinear residual). Dense chord vs matrix-free production chord: 3.5e-7.

**Results.**

| cell | chord at uₙ | at predictor | refreshed once | refreshed every iterate | exact Newton |
|---|---|---|---|---|---|
| wave rest, CFL 8 | 1.4e-2, 2.4e-3, 1.4e-4, 1.5e-5 | 3.2e-3, 6.1e-4, 4.7e-5 | 1.4e-2, 2.9e-4, 6.2e-6 | 3.2e-3, 4.8e-5, 8.0e-6 | 8.2e-2, 1.8e-4, 6.9e-6 |
| spot rest, CFL 4 | 1.7, 1.1, 0.48 … 7.9e-3 (8 its) | 0.56, 0.48, 0.29 … 1.2e-4 | 1.7, 0.88, 0.12, 6.7e-3, 2.1e-4 | 0.56, 6.2e-2, 6.2e-5, 2.6e-6 | 0.68, 0.17, 3.1e-5 |
| moving spot, CFL 4 | 0.13, 8.7e-2 … 1.9e-3 | 4.5e-2 … 3.6e-5 | … 7.0e-7 | 4.5e-2, 3.0e-3, 3.0e-6 | 6.5e-2, 9.7e-3, 1.9e-6 |

Chord at uₙ, spot at rest, 6 iterations: 4.6e-2 (T3 had 4e-2 under option B).

**Verdict and later corrections.** A chord refreshed at every iterate converges like exact Newton: the frozen
linearisation POINT binds on spots, not the omitted f″f term. Refines T3 (C.6.2).

### C.9.8 Exact-chord reconciliation (`t9_reconcile_exch.py`)

**Goal.** STOP-and-reconcile: the march with exact chord solves (exch) gave G/G0 3.6e-2, 3.3e-2 → floor failure, while
C.9.7's exact chord iteration gave 1.4e-2, 2.4e-3, ….

**What it does.** Compares the two "exact" chord matrices (DenseGCRO's FD products in scaled variables vs
t9_chord_dense's central-FD Jacobian) and continues the march's iteration past the stop.

**Equations.** As C.9.7.

**Case and grid.** Heated wave at rest, CFL 8, N = 128 (`results/T9/reconcile_exch.json`).

**Time steps.** CFL 8 (Δt 0.0617). **Simulation time.** First step.

**Error.** Matrix difference 3.0e-6; cond(chord) = 3.67e12 in scaled variables.

**Results.** Dense unscaled: 1.40e-2, 2.36e-3, 1.41e-4, 1.54e-5, 9.57e-6; scaled FD chord: 3.55e-2, 3.27e-2,
4.36e-4, 7.67e-5, 9.49e-6. The guarded step reproduces the scaled sequence bit for bit and stops at pass 2 because
3.27e-2 ≥ 0.9 × 3.55e-2 (floor registered after ONE pass without a 10 % decrease), one pass before G drops 75×.

**Verdict and later corrections.** Both iterations converge; the old rule's one-pass floor detection fails a converging
iteration on a chord of condition ~1e12. Motivated the stall2g test (C.9.9).

### C.9.9 Task 3: the heated wave at rest at CFL 8, one change each

**Goal.** Name the binding piece of the P+TH failure at step 1.

**What it does.** Marches with one change from B9 / B9s, under the old stop rule and under stall2g.

**Equations.** C.0.4 (old rule and stall2g) with the named change.

**Case and grid.** Heated wave at rest, N = 128.

**Time steps.** CFL 8 = M 267, Δt 0.0617.

**Simulation time.** 0 → 31Δt (when completing).

**Error.** rel_err at T vs RK3 Δt_RK3/4; linear-scheme prediction 0.42 (C.9.3).

**Cost.** Raw f per step (exch f counts include the dense build; not a cost).

**Results.**

| arm | old stop rule | stall2g |
|---|---|---|
| B9 / B9s | fails step 1 (pass 1 at the inner cap, G 1.7) | fails step 1 (divergence guard) |
| exact dense chord solves | fails step 1 (G 3.6e-2, 3.3e-2 → floor) | completes 30 steps, err 0.429 |
| chord refresh every pass (chk) | fails step 1 (floor) | completes, 113.5 f/step, err 0.428 |
| fft0 / ubar / wbar | fail (floor) | fail (guard) |
| kept reset / E25 band / heat CG 1e-7 | fail (floor) | reset fails (floor) |
| k = 3 / k = 1 | fail (floor) | k3 fails (pass cap) |
| k3 + chk (LU) | – | completes, 39.3 f/step, err 0.429 |
| check off (B9s minus tc) | – | fails step 1 (floor) |

**Verdict and later corrections.** Two pieces bind: the one-pass floor detection of the old rule (stall2g removes it)
and the frozen chord (chk fixes it). Defect (fixed, logged): the first version of chk refreshed only from pass 2; its
three runs (wave at rest CFL 8; spot at rest CFL 2 / 4; moving spot CFL 4) are in `results/T9/quarantine/*__chk_v1_*`
and were requeued.

### C.9.10 Task 4: the density-spot frozen-chord stall

**Goal.** Fix the spot stall (T3: exact chord solves stall at 4e-2 / 7e-3 G₀) one change at a time.

**What it does.** Marches from B9s with chpred, ch1, chk, and the recommended bundle.

**Equations.** As C.9.7 in the march.

**Case and grid.** Spot at rest and moving spot (heat 30), N = 128.

**Time steps.** Spot at rest CFL 2 / 4 (Δt 1.562e-2 / 3.125e-2; M 66.7 / 133); moving spot CFL 4 (Δt 2.404e-2) and
CFL 8 (bundle).

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs RK3 Δt_RK3/4.

**Cost.** Raw f per step.

**Results.**

| arm | spot at rest, CFL 2 / 4 | moving spot, CFL 4 |
|---|---|---|
| B9s | 30.9 / fails step 1 (floor, pass 6) | 70.6, err 0.116 (option-B P+TH failed at step 27) |
| chpred | 26.4 / fails (pass cap) | 62.2 |
| ch1 | 25.7 / 74.4, err 0.121 | 55.0 |
| chk | 24.2 / 93.0, err 0.121 | 52.7 |
| k3 + chk + fft6 (bundle) | 20.6 / 37.8 | 43.9 (CFL 8: 200 f/step, err 0.45, with fft3) |

Without stall2g, chk still fails the spot at rest at step 9. chk is neutral on the uniform-flow wave (Mach 0.3 CFL 2 /
4 / 8: 22.0 / 28.8 / 59.6 vs 21.9 / 26.9 / 61.7).

**Verdict and later corrections.** Chord refresh + stall2g rescues the spots; both pieces needed. Accuracy at CFL 4 on
spots 0.12 (stable, not accurate).

### C.9.11 Recommended arm and its declared bundle ablation

**Goal.** The arm to recommend to A1, with the single-change ablation of the bundle.

**What it does.** Marches the bundle "k3 + chk + fft6 on B9s" and its partial bundles; also the true-check control.

**Equations.** B9s = P+TH + 1s + tc + s2g; bundle = k = 3, chord refresh every pass, portable F2(a) at 1e-6.

**Case and grid.** Heated Mach-0.3 wave, heated wave at rest, spot at rest, moving spot (heat 30), N = 128.

**Time steps.** CFL 2 / 4 / 8 = M 67 / 133 / 267 (Mach-0.3 Δt 0.0119 / 0.0238 / 0.0476; rest 0.0154 / 0.0308 /
0.0617); CFL 16 on the Mach-0.3 wave.

**Simulation time.** 0 → 31Δt.

**Error.** rel_err at T vs RK3 Δt_RK3/4; equal across arms to 3 digits: Mach 0.3 7.5e-4 / 2.2e-2 / 0.47; rest
6.2e-4 / 1.95e-2 / 0.43; spots 7.5e-3 / 0.12 / 0.12.

**Cost.** Raw f per step; heat, shifted-solve and A_lin counts within ±15 % of B9s where both complete; the portable
solve adds 3–5 B_a matvecs + conditioner applications per shifted solve.

**Results** (f/step):

| cell | B9s | recommended (k3 + chk + fft6 on B9s) | option-B P+TH (T8) |
|---|---|---|---|
| wave Mach 0.3, CFL 2 / 4 / 8 | 21.9 / 26.9 / 61.7 | 18.0 / 23.4 / 46.5 | 18.0 / 23.2 / 55.6 |
| wave at rest, CFL 2 / 4 / 8 | 19.2 / fails step 22 (true-check restart) / fails step 1 | 17.4 / 18.9 / 49.2 | 14.6 / 28.9 / fails step 1 |
| spot at rest, CFL 2 / 4 | 30.9 / fails step 1 | 20.6 / 37.8 | – / fails step 1 |
| moving spot, CFL 4 | 70.6 | 43.9 | fails step 27 |

Ablation (heated wave at rest, CFL 8): k3 + chk (LU) 39.3; chk + fft3 (k2) 127.1; k3 + chk + fft3 fails step 1
(guard); k3 + chk + fft6 49.2. True-check control: on the heated wave at rest CFL 4 the restart diverged at step 22
(100 inner its, G/G0 0.53); the same arm with the check off completes (26.4 f/step, same error). CFL 16 on the heated
waves: no arm passes (divergence guard at step 1); the bundle completes the Mach-0.3 wave at CFL 16 at 659 f/step
with err 1.17 (useless).

**Verdict and later corrections.** Recommendation to A1 (DECLARED BUNDLE of three changes): P+TH + one-solve + stall2g
+ k = 3 + chord refresh every pass + portable F2(a) at 1e-6; cheapest or close on every cell tested and holds every rung
any arm reached. With the portable solve at 1e-3 the bundle loses the heated-rest CFL-8 rung. The true check should be
a monitor, not a restart (adopted, C.10.2). Consistency: stall2g is bit-identical where no stall occurs (21.9 / 26.9 /
61.7 with and without); one-solve vs two-solve identical to 7e-17 per application, end errors on the cond-1e12 rest
chord drift to 1.946e-2 vs 1.951e-2.

---

## C.10 Coordinator checks (E28 library switches and the weight-set comparison)

### C.10.1 One-solve μ⁻¹ switch check

**Goal.** Make the one-solve μ⁻¹ the E28 library default (Sanaa's ruling) only after checking it.

**What it does.** Applies μ⁻¹ by one complex shifted solve and by the two-solve partial fractions on the same vectors.

**Equations.** $\mu(B)^{-1}q = \mathrm{Im}[(B - r_1)^{-1}q]/(a_2\,\mathrm{Im}\,r_1)$ vs the two-solve form (C.0.5).

**Case and grid.** 6 cells: spot at rest CFL 4, wave Mach 0.3 CFL 2, wave Mach 0.7 CFL 8; F1 and F2; option B and
pe_pfloor; N = 128.

**Time steps.** CFL 2 / 4 / 8. **Simulation time.** None. **Cost.** Half the shifted solves (by construction).

**Error.** Relative difference one-solve vs two-solve.

**Results.** ≤ 6.7e-17 in every cell (consistent with T6 8.7e-17, T9 5e-17 … 7e-17 and E29 P1's 2.1e-16 over 270
cells on E28's states, ALL_RUNS row 240).

**Verdict and later corrections.** Switched at 14:46 on 10-10 (E28_MU_MODE=two restores the old form). Every table
produced before that line is two-solve.

### C.10.2 True-residual check in monitor mode: smoke test

**Goal.** Switch the GCRO true check from restart to monitor-only (main-thread decision, 15:32 on 10-10).

**What it does.** One inner solve with the three modes (monitor / restart / off).

**Equations.** C.0.4 (true check modes).

**Case and grid.** Heated Mach-0.3 wave, F2, N = 128.

**Time steps.** CFL 4 (Δt 0.0238). **Simulation time.** One step. **Cost.** One extra A product per claim.

**Error.** True residual vs GCRO's estimate.

**Results.** The three modes agree: 18 iterations; true residual 2.34e-3 vs GCRO's 2.31e-3.

**Verdict and later corrections.** Reason for the switch: lane O2 found the restart harmless and useless on the 3D GPU
production cells, and T9 showed it can diverge in 1D (C.9.11). The check was the main thread's standing rule, never
Sanaa's ruling (attribution corrected in the LOG at 02:48 and annotated in spec/report).

### C.10.3 Three weight sets on T9's recommended arm (weight-set comparison)

**Goal.** Compare option B, pe_pfloor and pe_run on the same arm and state (input to E27's weight choice).

**What it does.** Marches T9's recommended arm (k = 3, one-solve, stall2g, chord refresh every pass, portable F2(a) at
1e-6), true check in monitor mode, with each weight set.

**Equations.** C.0.4 with each set's E and EW polynomials (μ identical for all three).

**Case and grid.** Heated Mach-0.3 wave (heat 30), N = 128.

**Time steps.** CFL 2 / 4 / 8 = M 66.7 / 133.3 / 266.7; Δt 0.0119 / 0.0238 / 0.0476.

**Simulation time.** 0 → 31Δt (RK3 start + 30 steps).

**Error.** rel_err at T vs RK3 at Δt_RK3/4.

**Cost.** Raw f per step (3 processes, loaded).

**Results** (f/step, err):

| CFL | option B | pe_pfloor | pe_run |
|---|---|---|---|
| 2 | 18.0, 9.86e-4 | 18.0, 7.49e-4 | 18.0, 7.42e-4 |
| 4 | 23.3, 8.99e-3 | 23.4, 2.23e-2 | 23.2, 2.23e-2 |
| 8 | 45.4, 0.219 | 45.5, 0.472 | 45.8, 0.474 |

Recomputed: pe_pfloor/option B errors 0.76 / 2.48 / 2.16 at CFL 2 / 4 / 8 (report ×0.76 / ×2.5 / ×2.2).

**Verdict and later corrections.** Cost equal within 1 %; pe_* more accurate at CFL 2, 2.2–2.5× less accurate at CFL
4–8; agrees with the linear-scheme check (C.9.3), so a property of the weights. Raw files
`results/T9/march_{optionB,pe_pfloor,pe_run}/wave_m03_h30__TH-k3+1s+s2g+chk+fft6.json`.

---

## C.11 Index of withdrawn, void, superseded and regenerated items

| item | where | status |
|---|---|---|
| GCRO false convergences in T1 (508 of 2817 cells > τ; 359 > 1.5τ) | C.3.5 | counts replaced by true-checked re-solves ('*'); 'fix' column re-solves stopped ('!') |
| T1 run-1 cells at τ_S 1e-3 (~280) | C.3.3 | archived `results/T1/run1_tauS1e-3/`, replaced by τ_S 1e-6 headline |
| T1 wall benchmark v1; first v2 started under load | C.3.6 | superseded (impossible ratios) / stopped as worthless; v2 interleaved kept, loaded |
| T4 τ_ac false convergences (193 rows, 23 cells) | C.4.4 | re-solved with true check; old rows kept, replaced in the headline |
| T4 production-heat-block ladder (1340 rows) | C.4.4 | demoted to a secondary table ("H noise dominates") |
| E18 complex-GMRES iteration counts | C.2.1, C.4.2 | void (non-unitary Givens rotation) |
| E18 single negative eigenvalue at CFL 3.6 | C.1.4, C.3.4 | artifact of E18's FD-probed chord |
| T7 false convergences (173 of 882 cells) | C.7.5 | re-checked (`recheck_*`); unheated baseline counts were optimistic |
| T7 heated white-noise ('rnd') column, incl. "F2(a) 136/162 vs 400" | C.7.5 | WITHDRAWN entirely (erratum) |
| T7 §1 attribution of the heated θ = π minimum to c_e vs c | C.7.1, C.8.1 | corrected by T8 (wrong) |
| T7 §2 "sign-changing velocity" reading | C.7.2, C.8.2 | refined by T8 (velocity-gradient effect) |
| T3 readings "drift causes the stall" (21:25) and "FD chord inaccurate on recycled directions" (21:45) | C.6.4, C.6.5 | withdrawn (22:48) |
| T8 cells before the true check (26) | C.8.5 | moved to `results/T8/superseded_no_truecheck/` |
| T8 cg5 CFL 8 and P+reset+band CFL 8 marches | C.8.6 | VOID (laptop sleep / load), quarantined, rerun |
| T8 wall figures 0.70 s vs 5.14 s per step | C.8.6 | withdrawn |
| every wall second after ~15:30 on 10-09 | all | loaded; 04:03–13:04 on 10-10 void (sleep); no quiet window ever |
| T9 heat-verify dense-LU-of-E(X) reference | C.9.1 | quarantined (`T9_heatverify__denseEref.*`) |
| T9 chk v1 runs (3 cells) | C.9.9 | quarantined, requeued with the fixed option |
| T2 `comp/wave_rest_h0.json`, `ref/ref_wave_rest_h0.npz`; T4 `cond_smoke.jsonl` | C.5.1, C.4.3 | DELETED by their streams and regenerated (INCIDENT_LOG; never-delete rule broken) |
| T3 inner-diag v1–v3, T7 smoke1, T2 stale locks | C.6.5, C.7.5, C.5.4 | moved to `superseded/` or `quarantine/` |
| attribution of the true-check rule to Sanaa (spec amendment 2, 23:53 LOG line) | C.10.2 | corrected (main thread's rule) |
| T7 / T8 LOG stamps "21:40", "22:00" (written ~21:20), "01:40" (written ~01:45) | LOG | clock notes; content unchanged |
| controls w = 0 / w = 1 / reversed order; heat-consistent-B F3, k = 1/3 marches; T5 16³ copy | C.5.2 | never run (deferred / not spent) |

---

## Discrepancies (found while recomputing; not corrected in the source files)

- **D1.** report/T7 §5: "1.8× cheaper [than the baseline spec F3] at CFL 2" on the heated Mach-0.3 wave. Tabled
  f/step 26.2 (F3ad-k2-F2) vs 18.0 gives 1.46×; 1.8× is the ratio to F2 (32.3/18.0 = 1.79).
- **D2.** ALL_RUNS row E28-T7: "unheated PASS (2–3 its to CFL 32, cost 2.42× H)". 2.42 is the median M⁻¹/H over the 51
  HEATED 'prod' cells (C.7.7), not an unheated figure.
- **D3.** ALL_RUNS rows E28-T2/T3 ("background … still running") and E28-T4 ("done except Mach-0.7 true-check block") are
  stale: the LOG records the T2 queue finished at 14:43 and the T4 chain at 13:41 on 10-10, tables regenerated.
- **D4.** report/T3 (τ_S reconciliation) predicts the queued F1S6 marches "will show" a 30-step raw-f saving. The
  finished marches do not: heated Mach-0.3 CFL 2 F1S6 170.2 vs production F1 161.5 f/step; heated Mach-0.7 CFL 2
  F1S6 non-finite at step 19 (production F1: floor at step 3). Not reported anywhere.
- **D5.** report/T2 and report/T3 call Hcg10, F3adk2F1cg10, F1S6, F2S6, F3adk2F1S6 "queued / not finished"; their results
  are in `results/T3/T3_tables.md` (rebuilt 14:46). F3adk2F1cg10 (heat CG 1e-10 + kept reset + true check) completes the
  heated wave at rest at CFL 4 (64.7 f/step, err 3.44e-2), a rung none of the five T2 arms reached; it is not discussed.
- **D6.** report/E28_final_status lists "the laptop sleep" among the incidents "see the LOG and docs/INCIDENT_LOG.md",
  but docs/INCIDENT_LOG.md has no E28 entry for the sleep / void walls (only the E27 O1 entry mentions the laptop
  asleep since ~04:00).
- **D7.** report/T2 still quotes the restricted heat-1000 reference (RK3 432 331 f/T) and "the full-ladder heat-1000
  reference is still going"; the LOG (13:15, 10-10) rebuilt the tables with the full reference (432 315, within 4e-5).
- **D8.** report/T2: "e_ref is at most 2.8e-5 at T = 7.6 on the unheated wave, and at most 1e-8 elsewhere". The table
  headers give e_ref at T(CFL 32) = 4.91e-6 (wave rest h30), 2.51e-5 (Mach 0.3 h0), 2.09e-5 (Mach 0.7 h0), 1.18e-5
  (Sod h0), 6.54e-5 (Sod h30, above 2.8e-5), 4.70e-8 (Mach 0.3 h30), 2.60e-8 (Mach 0.7 h30).
- **D9.** report/T7 erratum withdraws the heated white-noise sweep column, but the exact-heat probe table (C.7.6) also
  has heated white-noise entries computed without a true check (`T7_exh_probe.json` stores no true residual); the
  erratum does not name them.
- **D10.** report/T8 (top): P+TH "matches P's error to 4 digits" at CFL 2 and 4; the tabled errors at rest differ in the
  3rd digit (2.70e-3 vs 2.69e-3; 3.45e-2 vs 3.43e-2); on the Mach-0.3 wave they agree to the 3 digits printed.
- **D11.** report/T1 gives the counted F3ad-k2 cost ratio as "3.2–5.1×" (pass/fail section) and "2.9–5.1×" (cost
  section) for the same quantity.
- **D12.** Two heat normalisations share the name "heat 30": the symbol's r_h = |λ_heat|max Δx/c (T0, T7, T8 symbols)
  and the states' heat ratio = h_ac/h_heat = |λ_heat|max Δx/(2.51·max(c+|u|)) (code `_kap0_for_ratio`). A heat-30 state
  is r_h ≈ 76 at rest. Reports compare dense heat-30 cells with r_h-30 symbols without stating this; the effect is
  small where the r_h 30 and 1000 columns agree (≤ 0.02 at CFL ≤ 8 at rest in C.1.1), but it is not stated.
- **D13.** E28's h_RK3 uses CFL 0.9 on the acoustic limit (and 0.9·2.51 on the heat limit), not the SPEC's CFL-0.5
  definition; every M = Δt/h_RK3 in Part C is therefore 1.8× smaller than an M computed with a CFL-0.5 h_RK3 on an
  acoustically limited state.
- **D14.** ALL_RUNS row E28-T1 quotes "359/2817 cells" as the false-convergence count; 359 is the count above 1.5τ, the
  count above τ is 508 (C.3.5).

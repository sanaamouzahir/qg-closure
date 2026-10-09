# E7b: slope at the converged u_{n+1}, no top rung — three CPU checks

Laptop CPU, numpy / sympy / mpmath (50-digit weight fits). No commits, no data deleted.
Code: `code/e7b_weights.py` (check 1), `code/e7b_core.py` (scalar model), `code/e7b_run.py` (checks 2, 3, addendum),
`code/e7b_supp.py` and `code/e7b_rhp_poles.py` (follow-ups). Results: `results/*.json`, `results/*.csv`, `results/figs/*.png`.

## 0. Definitions

- Step size dt = 1 in the scalar model. z_L = dt·λ_L (heat eigenvalue, real, ≤ 0). z_N = dt·λ_N (flow eigenvalue, complex).
- Test problem: u' = λ_L u + λ_N u. Then N(u) = z_N u. The slope is Ṅ(u) = (J − L) f(u) = z_N (z_L + z_N) u. The FD product is exact for linear f.
- ψ_m(x) = ∫₀¹ e^{θx} θ^m/m! dθ, so ψ_m(0) = 1/(m+1)!. x = dt·L.
- Exact weights:
  - W_{n+1} = ψ0 − 7/2 ψ2 + 9/2 ψ3
  - W_n = 4ψ2 − 6ψ3
  - W_{n−1} = −1/2 ψ2 + 3/2 ψ3
  - W_d = −ψ1 + 3ψ2 − 3ψ3
  - W_4 = ψ4 + 1/6 ψ2 − 3/4 ψ3
- E(x) = (1 − γx)^5 with γ = 0.278053841136452… This is the root of [x^5](E e^x) = 0. P(x) is the degree-4 Taylor polynomial of E·e^x.
- Bounded weights: W = (EW)(x)/E(x), with the polynomial numerators of E6b's `e6_weights.json`.
- **Checked scheme**, chord loop converged:
  [E − (EW_{n+1}) z_N − (EW_d) z_N (z_L+z_N)] u_{n+1} = [P + (EW_n) z_N] u_n + (EW_{n−1}) z_N u_{n−1}.
  For the exact-weight row: E → 1, P/E → e^{z_L}, and each W is the exact ψ-weight.
- **Running version** = the E6b step, J9 configurations (a)/(b):
  - SBDF2 heat-implicit predictor;
  - slope Ṅ and top rung N̂⁽⁴⁾ evaluated at u^P;
  - top-rung weight (7/1440)/E;
  - computed by E6b's production function `e6b_cpu.step`, imported and not re-implemented.
  
  The E6 baseline (AB2 predictor, polynomial top-rung weight) appears in places for reference.
- **Amplification:** the step gives u_{n+1} = a u_n + b u_{n−1}. ρ = max|ξ| over the roots of ξ² − aξ − b. Stable means ρ ≤ 1 + 10⁻⁶.
- **Window along a ray** z_N = r e^{iθ}: the largest r such that ρ ≤ 1 + 10⁻⁶ on all of [0, r].
  - Flow axis: θ = 180°.
  - Imaginary axis: θ = 90°.
  - Sector: the minimum of the window over θ ∈ [90°, 180°] in 1° steps.
  - Ray grid up to r = 100.
- **Inner-operator eigenvalue** with the heat-only preconditioner M = E:
  - today: μ = 1 − W_{n+1}(z_L) z_N;
  - checked scheme: μ = 1 − W_{n+1}(z_L) z_N − W_d(z_L) z_N (z_L + z_N).
- **Measured spectra** (population for every "measured" number):
  - Source: E6b's W3b gate entry, fetched read-only from ORCD (`/orcd/pool/005/sanaamz/E6b/results/entries/W3b.json` → `results/inputs/E6b_W3b_entry_from_ORCD.json`, sha256 3bfd54ac…).
  - Per case, grid and multiple: the extreme heat eigenvalue z_L and the 10 largest Ritz values z_N,j of the flow Jacobian J_E. These come from the E2/E4 Arnoldi entries; Taylor-Green 128³ comes from E6b's own SPEC entry. 30× = 1.5 × 20×.
  - Mode family, as in the E6b gate: {(s² z_L, s z_N,j) : j = 1..10, s on 200 points in [0.005, 1]}.
- **Cost (neutral statement):** this scheme costs 2 f evaluations per outer pass and 2 FD products per A·v.
- **Order (consequence of "no top rung", stated neutrally):**
  - With the top rung removed, the step keeps the Hermite-cubic quadrature error (7/1440) dt⁵ N⁽⁴⁾ per step. That is a local error O(dt⁵), so global order 4.
  - With the data N_{n+1}, Ṅ_{n+1}, N_n, N_{n−1} (cubic Hermite), no re-derivation of the other weights can remove this error.
  - So the other weights were not re-derived.

## 1. Consistency checks, done before any verdict

| check | result |
|---|---|
| x = 0 values of the weights (exact rationals, from ψ_m(0)) | 29/48, 5/12, −1/48, −1/8, 7/1440 — all exact |
| running W_d numerator, re-derived (sympy, 40 digits) vs E6b `e6_weights.json` | max difference 1.6×10⁻³¹ |
| E6b window map (tolerance 10⁻⁹), reproduced with the imported step | identical at all 5 z_L, for E6b's step and for the E6 baseline (0.054/2.981, 2.104/4.244, 10.24/14.88, >40/>40, >40/>40) |
| E6b measured-spectra ρ (18 case/grid/multiple × 2 steps) | reproduced, worst relative difference 0 |
| "ρ ≈ 18 at z_L = −22" with today's W_d in the checked scheme | reproduced, but as a sampled value next to a pole (see below) |
| RK3 windows (own polynomial) | 2.513 (dissipation), 1.732 = √3 (advection) |

**The ρ ≈ 18 point.**
- At z_L = −22: W_{n+1} = 0.03888 and W_d (today) = +0.004681.
- The inner coefficient 1 − W_{n+1} z_N − W_d z_N (z_L+z_N) crosses zero at z_N = −9.293. This matches the spec's "≲ −10".
- At that crossing ρ is unbounded. The maximum on a 10⁻³ grid is 3440.
- ρ = 18.4 at z_N = −9.25, and ρ = 2.7 / 3.7 / 1.07 at −9, −9.5, −10.
- The flow-axis window ends at z_N = −8.48.
- "18" is therefore one sample near the pole, not a plateau.
- Separately, E6b's heater 128³ 20× entry has ρ = 18.12. That number belongs to the E6 baseline step, a different scheme.

## 2. Check 1 — refit of W_d

> **Superseded in part by Section 7 (user correction, 2026-10-05).** The order condition used below holds W_{n+1}, W_n and W_{n−1} fixed, which is too strict. Under the joint conditions, degree-3 and lower W_d exist, and option B satisfies them. The numbers below are kept as computed.

**Order condition.**
- Changing the slope numerator by δ(x) adds dt²·δ(dt L)·Ṅ to the step.
- To keep the running step's local error budget, δ = O(x⁴) is required.
- So the coefficients c0..c3 of today's numerator are fixed.
- These coefficients are not the Taylor coefficients of E·W_d(exact), whose x², x³ terms are −0.0322101 and +0.0013717. The reason: the Hermite substitution truncates every part of N̂⁽²⁾ and N̂⁽³⁾ consistently.

**Today's numerator** (degree 3):
(EW_d)(x) = −0.125 + 0.1154503173769493697489080323661636993 x − 0.0329278835700942343607471218998323442 x² − 0.0097756232272652865467653983830959496 x³.
Its only negative real root is x = −5.7897. Beyond that root W_d > 0. This confirms the spec's "≈ −5.7".

**Degree 3 cannot work under the order condition.** All four coefficients are fixed, and c3 < 0 makes the numerator positive as x → −∞.

**Degree 4 (the minimal degree) works.**
- (EW_d) = c0 + c1x + c2x² + c3x³ + c4x⁴ is negative on all x < 0 if and only if c4 < c4_crit = −5.22348777×10⁻⁴. The binding point is x = −10.553.
- Choice of c4: the minimiser of max|W_d − W_d^exact| over x ∈ [−100, 0] is −1.18167×10⁻³ (max error 0.00921), rounded to c4 = −59/50000.
- Sympy `real_roots` confirms no root on x < 0.

**Refit A numerator (exact coefficients):**
(EW_d)_A(x) = −1/8 + 0.1154503173769493697489080323661636993179 x − 0.03292788357009423436074712189983234421709 x² − 0.009775623227265286546765398383095949569963 x³ − (59/50000) x⁴.
- c0 = −1/8 exactly.
- c1..c3 are today's coefficients, polynomials in γ, printed to 40 digits in `results/e7b_weights.json`.

**Option B** (reported because the top rung is gone):
- Degree 3, with c0..c2 as today and c3 := γ⁵ = 0.001662051569491930205732415938109226026.
- It is negative on all x < 0, and W_d ~ −1/x² like the exact weight. Refit A instead decays like 1/x.
- It breaks the x³ condition. The change δ3 = 0.01144 adds a local error 0.01144 dt⁵ L³Ṅ. That is the same order dt⁵ as the error already accepted by dropping the top rung, so the step stays order 4.

**W_d values against exact:**

| x | exact W_d | refit A | option B | today (running) |
|---|---|---|---|---|
| 0 | −0.125 | −0.125 | −0.125 | −0.125 |
| −2 | −0.05404 | −0.04694 | −0.05490 | −0.04487 |
| −5 | −0.02090 | −0.01334 | −0.02221 | −0.003890 |
| −10 | −0.007300 | −0.008542 | −0.008073 | **+0.006738** |
| −22 | −0.001797 | −0.01046 | −0.001988 | **+0.004681** |
| −50 | −3.765×10⁻⁴ | −0.008491 | −4.027×10⁻⁴ | **+0.001542** |
| −100 | −9.70×10⁻⁵ | −0.005474 | −1.010×10⁻⁴ | +4.76×10⁻⁴ |
| −1000 | −9.97×10⁻⁷ | −6.92×10⁻⁴ | −1.002×10⁻⁶ | +5.76×10⁻⁶ |

**Exact W_d is negative** on 4001 log-spaced points in [−10⁴, −10⁻⁴]. At x = −10⁴, W_d·x² = −0.9997. The user's claim holds.

## 3. Check 2 — stability maps and measured spectra

**Windows** (ray grid to |z_N| = 100, tolerance 10⁻⁶; `results/check2_windows.csv`):

| z_L | refit A (flow / imag / sector) | option B | exact weights | today's W_d, slope implicit | running version (E6b) |
|---|---|---|---|---|---|
| 0 | >100 / >100 / >100 | >100 / >100 / >100 | >100 / >100 / >100 | >100 / >100 / >100 | 2.98 / 0.17 / 0.17 |
| −0.5 | all >100 | all >100 | all >100 | all >100 | 3.64 / 1.71 / 1.71 |
| −1 | all >100 | all >100 | all >100 | all >100 | 4.24 / 2.10 / 2.10 |
| −2 | all >100 | all >100 | all >100 | all >100 | 5.32 / 2.78 / 2.78 |
| −5 | all >100 | all >100 | all >100 | all >100 | 8.31 / 5.50 / 5.41 |
| −11 | all >100 | all >100 | all >100 | **11.69** / >100 / 11.69 | 14.88 / 10.23 / 10.04 |
| −22 | all >100 | all >100 | all >100 | **8.47** / >100 / 8.47 | 27.9 / 14.72 / 14.41 |
| −50 | all >100 | all >100 | all >100 | **11.77** / >100 / 11.77 | 62.05 / 26.6 / 25.3 |
| −100 | all >100 | all >100 | all >100 | **19.84** / >100 / 19.84 | >100 / 48.4 / 45.1 |

- Over the whole map, z_L ∈ [−100, 0] in steps of 1 plus −0.5, −5.5, −11 and −22, and θ ∈ [90°, 180°]:
  - refit A, option B and exact: every cell is stable to |z_N| = 100;
  - today's W_d with an implicit slope: 95.8% of cells, smallest window 8.46;
  - running version: 1.2% of cells, smallest window 0.17.
- Figures: `figs/check2_stable_radius_maps.png` (log10 window over z_L × direction; columns: refit A, option B, exact, today's W_d, running). `figs/check2_rho_zN_plane_<scheme>.png` shows log10 ρ in the upper-left z_N quadrant, with panels left to right at z_L = 0, −5, −22, −100 and the black contour ρ = 1 + 10⁻⁶.

**User claims on the exact-weight row, verified:**

| claim | result |
|---|---|
| z_L = 0: ρ ≤ 1 in every direction of z_N | **True** in the closed left half-plane: max ρ = 1.000000 over \|z_N\| ≤ 1000. In the right half-plane ρ reaches 581, as the true solution also grows there. Refit A and option B are identical at z_L = 0. |
| max ρ ≤ 0.95 over z_N ∈ [−50, 0] at every z_L down to −100, imaginary axis included | **True for z_L ≤ −0.06; false for z_L closer to 0.** At z_N = 0, ρ = e^{z_L}, so the claim cannot hold where e^{z_L} > 0.95 (fails at z_L = 0, −0.01, −0.05). Over z_L ∈ [−100, −1]: max ρ = 0.368 on the real segment and 0.482 on the imaginary segment [−50i, 50i]. Refit A: 0.368 / 0.490. Option B: 0.368 / 0.489. |

**Measured spectra** (worst ρ over the mode family; `results/check2_measured_spectra.csv`):

| case, grid, multiple | z_L | max\|z_N\| | exact solution max\|e^z\| | refit A | option B | exact | today's W_d, implicit | running (E6b) | E6 baseline |
|---|---|---|---|---|---|---|---|---|---|
| Taylor-Green 64³ 10× | −11.35 | 1.78 | 1.026 | 1.026 | 1.026 | 1.026 | 1.026 | 1.026 | 51.0 |
| Taylor-Green 64³ 20× | −22.71 | 3.55 | 1.052 | 1.052 | 1.052 | 1.052 | 1.052 | 1.052 | 840 |
| Taylor-Green 64³ 30× | −34.06 | 5.33 | 1.079 | **68.2** | 1.079 | 1.079 | 1.079 | 1.079 | 3674 |
| Taylor-Green 128³ 10/20/30× | −11.2/−22.5/−33.7 | ≤1.45 | ≤0.999 | 0.9993/0.9987/0.998 | same | same | same | same | 10.6/179/784 |
| heater 64³ 10/20/30× | −10.4/−20.8/−31.2 | ≤0.34 | ≤1.000 | 0.9996/0.9992/0.9988 | same | same | same | same | 1.53/31.6/142 |
| heater 128³ 10/20/30× | −10.9/−21.8/−32.7 | ≤0.17 | ≤1.000 | 0.9997/0.9993/0.999 | same | same | same | same | 1.00/18.1/80.7 |
| blast 64³ 10× | −10.13 | 3.62 | 0.996 | 0.9963 | 0.9963 | 0.9963 | 0.9963 | 0.9963 | 97.5 |
| blast 64³ 20× | −20.27 | 7.24 | 0.993 | 0.9926 | 0.9926 | 0.9926 | 0.9926 | 0.9926 | 1727 |
| blast 64³ 30× | −30.40 | 10.86 | 0.989 | 0.989 | 0.989 | 0.989 | **46.1** | 0.989 | 7777 |
| blast 128³ 10/20/30× | −11.2/−22.3/−33.5 | ≤4.65 | ≤0.998 | 0.9981/0.9963/0.9945 | same | same | same | same | 40.7/678/2978 |

- Taylor-Green 64³ has physically growing Ritz values: Re z_N up to +3.2 at 30×. For this case "ρ = exact |e^z|" is the correct answer, and every ρ above 1 in that row except refit A's 68 matches the true growth.
- **Refit A, Taylor-Green 64³ 30×:**
  - The worst mode is Ritz j = 7 at s = 0.975: z_L = −32.38, z_N = +3.117 (real).
  - The inner coefficient there is μ = 0.0017, so the mode sits next to a pole. A fine s grid gives ρ up to 3.4×10⁴.
- **The pole is structural for degree 4.** The first pole on the positive real z_N axis is the smallest p > 0 with 1 − W_{n+1} p − W_d p (z_L + p) = 0 (`results/e7b_rhp_poles.json`):

  | z_L | refit A | option B | exact | today's W_d, implicit | today's step (pole at 1/W_{n+1}) |
  |---|---|---|---|---|---|
  | −11 | none | none | none | 12.0 | 11.3 |
  | −22 | 4.51 | none | none | 23.0 | 22.2 |
  | −50 | 2.37 | none | none | 51.0 | 50.1 |
  | −100 | 1.83 | none | none | 101.0 | 100.0 |

  - Every admissible degree-4 c4 has such a pole at z_L = −50 and −100: 7.0 / 4.6 at c4 → c4_crit, and closer to 0 for larger |c4|.
  - Reason: W_d ~ 1/x makes |W_d z_L| tend to a constant.
  - With |c4| ≤ 10⁻³ the Taylor-Green 30× mode is missed (ρ = 1.0785). With −59/50000 and −2×10⁻³ it is hit.
- **Today's W_d with an implicit slope, blast 64³ 30×:** the worst mode is z_L = −22.23, z_N = −9.285 (s = 0.855), with μ = 0.0026. This is the same flow-axis pole as in the ρ ≈ 18 check.

## 4. Check 3 — inner operator, heat-only preconditioner

μ is evaluated over the mode family, with conjugate pairs included. GMRES(10) iterations are for a diagonal (normal) model with a random right-hand side, τ = 10⁻², cap 100. That gives a lower bound, because the real operator is non-normal.

| case | today 1 − W_{n+1} z_N: Re range; \|μ\| range | refit A | option B | exact | today's W_d, implicit | GMRES(10) today / A / B / exact / today's W_d |
|---|---|---|---|---|---|---|
| Taylor-Green 64³ 10× | [0.855, 1.24]; same | [0.821, 1.34] | [0.810, 1.37] | [0.804, 1.38] | [0.824, 1.33] | 3/3/3/3/3 |
| Taylor-Green 64³ 20× | [0.794, 1.34] | [0.458, 2.11] | [0.739, 1.54] | [0.730, 1.55] | [0.712, 1.48] | 3/5/3/3/3 |
| Taylor-Green 128³ 10× | [1, 1.07]; Im ±0.054 | [1, 1.09]; ±0.071 | [1, 1.09]; ±0.076 | [1, 1.10]; ±0.078 | [0.997, 1.09]; ±0.070 | 2/2/2/2/2 |
| Taylor-Green 128³ 20× | [1, 1.09]; ±0.077 | [1, 1.27]; ±0.22 | [1, 1.13]; ±0.11 | [1, 1.14]; ±0.11 | [0.933, 1.12]; ±0.099 | 2/3/2/2/2 |
| blast 64³ 10× | [1, 1.52]; ±0.36 | [1, 1.79]; ±0.49 | [1, 1.87]; ±0.54 | [1, 1.89]; ±0.55 | [0.962, 1.78]; ±0.49 | 3/4/4/4/4 |
| blast 64³ 20× | [1, 1.74]; ±0.50 | [1, 3.37]; ±1.40 | [1, 2.32]; ±0.78 | [1, 2.34]; ±0.80 | [0.292, 2.17]; ±0.71 | 4/8/5/5/7 |
| blast 128³ 10× | [1, 1.21]; ±0.17 | [1, 1.29]; ±0.23 | [1, 1.32]; ±0.24 | [1, 1.33]; ±0.25 | [0.979, 1.29]; ±0.22 | 3/3/3/3/3 |
| blast 128³ 20× | [1, 1.30]; ±0.24 | [1, 1.94]; ±0.71 | [1, 1.47]; ±0.35 | [1, 1.48]; ±0.36 | [0.756, 1.42]; ±0.32 | 3/5/3/3/3 |

- On the coupled mode family, all spectra stay in the right half-plane: min Re μ ≥ 0.29, and \|μ\| ≥ 0.29.
- **Decoupled flow modes** (z_L = 0, each Ritz z_N scaled by s; `results/e7b_supp.json`):
  - The checked scheme leaves the half-plane only for blast 64³ 20×: Re μ ∈ [−0.97, 11.9], angular span 203°, GMRES(10) 48 iterations against today's 13.
  - All other cases keep their half-plane. Blast 64³ 10× and 128³ 20× have spans of 139–141°, with 13 iterations against 7.
  - Today's operator is singular on Taylor-Green 64³ 20× (μ = 1 − 0.604·2.14 < 0 on a growing real mode).

## 5. Coordinator addendum (z_L = 0)

**(a) Running version** (slope and top rung at u^P):

| quantity | claimed | running (E6b, SBDF2, const top rung) | E6 baseline (AB2, polynomial top rung) |
|---|---|---|---|
| dissipation-axis window | 2.8 (RK3 2.51) | 2.981 | 2.792 |
| advection-axis window | 0.18 (RK3 √3 = 1.73) | 0.172 (tol 10⁻⁶); 0.054 (tol 10⁻⁹) | 0.175; 0.055 |
| ρ at \|z_N\| = 1, 1.5, 2, 3, 5, 10, 20, 50 | 1.024, 1.23, 1.74, 4.1, 33, 1e3, 3e4, 3e6 | 1.039, 1.332, 1.920, 3.667, 9.59, 45.7, 287, 4100 | 1.033, 1.315, 1.942, 3.872, 10.5, 51.2, 323, 4612 |

- The windows agree (2.8 ↔ 2.79 for the E6 baseline, 0.18 ↔ 0.17).
- **The imaginary-axis ρ list is not reproduced.**
  - At z_L = 0 the top-rung weight is the same for both top-rung variants, so the predictor is the only difference between them.
  - The first three claimed values match a variant with an AB2 predictor, slope at u^P and **no** top rung: 1.023, 1.234, 1.750. That variant gives 3.34, 8.37, 31.7, 125, 777 further out.
  - No configuration tested gives 33 / 10³ / 3×10⁴ / 3×10⁶.

**(b) Checked scheme.** At z_L = 0 all W_d variants coincide, because W_d(0) = −1/8.

Dissipation axis (z_N = −x):

| x | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 | 1 | 1.5 | 2 | 3 | 5 | 10 | 20 | 50 | 100 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ρ | 0.95123 | 0.90484 | 0.81873 | 0.74083 | 0.60663 | 0.49703 | 0.40788 | 0.36992 | 0.2328 | 0.1586 | 0.1617 | 0.2184 | 0.2123 | 0.1580 | 0.0910 | 0.0583 | 0.0146 |
| e^{−x} | 0.95123 | 0.90484 | 0.81873 | 0.74082 | 0.60653 | 0.49659 | 0.40657 | 0.36788 | 0.2231 | 0.1353 | 0.0498 | 0.0067 | 4.5e-5 | 2e-9 | ~0 | ~0 | 0 |

- The claim ρ ≤ 0.37 for \|z_N\| ≥ 1 is **confirmed**: max 0.36992, at x = 1, scanned to 10⁴.
- The claim "0.15–0.2 for strongly damped modes" is approximately right: ρ = 0.16–0.22 for x ∈ [2, 20], peaking at 0.218 near x = 5, then falling to 0.09 at 50 and 0.015 at 1000.
- For x ≥ 3 the dominant root is the parasitic one. The principal root is 0.098 at x = 3 and 0.050 at x = 10.
- For \|z_N\| < 1, ρ tracks e^{−x} to within 0.1% at x ≤ 0.5 and within 0.6% at x = 0.9.

Advection axis (z_N = iy):

| y | 0.5 | 1 | 1.5 | 2 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| claimed ρ | 1.000 | 1.000 | 0.995 | 0.979 | 0.894 | 0.67 | 0.37 | 0.19 | 0.09 |
| computed ρ | 0.999993 | 0.99955 | 0.99525 | 0.97894 | 0.89433 | 0.6666 | 0.3677 | 0.1950 | 0.0911 |
| phase error per step (rad), principal root | −0.00015 | −0.0044 | −0.029 | −0.098 | −0.424 | — | — | — | — |

- The claimed ρ values and phase errors (0, 0.004, 0.03, 0.10, 0.42) are **confirmed**. The phase lags (negative sign).
- At y = 5 and 20 the dominant root is parasitic: the principal |ξ| is 0.042 at both. So the phase is not meaningful there.

**(c) Inner operator on the advection axis.** μ = 1 − W_{n+1}(0)·iy − W_d(0)·(iy)² = 1 − y²/8 − i(29/48)y.

| y | 1 | 2 | 3 | 5 | 10 | 20 | 35 |
|---|---|---|---|---|---|---|---|
| Re μ | 0.875 | 0.500 | −0.125 | −2.125 | −11.5 | −49.0 | −152.1 |
| Im μ | −0.604 | −1.208 | −1.813 | −3.021 | −6.042 | −12.08 | −21.15 |
| \|μ\| | 1.063 | 1.308 | 1.817 | 3.693 | 12.99 | 50.47 | 153.6 |

- Re μ = 0 at y = √8 = 2.828, confirmed. Beyond that point the spectrum (with conjugates) wraps around the origin: angular span 188° at y_max = 3, 250° at 5, 305° at 10.
- \|μ\| ≥ 1 everywhere, so the operator is never singular. But GMRES has no half-plane bound once the spectrum encloses the origin's angular neighbourhood.
- Normal-model GMRES (eigenvalues spread uniformly over y ∈ [−y_max, y_max], τ = 10⁻²):

  | y_max | 3 | 5 | 10 | 20 | 35 |
  |---|---|---|---|---|---|
  | checked, GMRES(10), cap 100 | 19 | 87 | not converged (residual 0.65 at 100) | not converged (0.53) | not converged (0.40) |
  | checked, full GMRES, cap 400 | 18 | 74 | not converged | not converged | not converged |
  | today 1 − i(29/48)y, GMRES(10) | 10 | 15 | 29 | 54 | 89 |

- **Expectation:**
  - With the heat-only preconditioner, GMRES can be expected to converge to 10⁻² only while flow modes stay below |z_N| ≈ 3–5 on the advection axis, taking about 20–90 iterations.
  - For |z_N| ≳ 10 it should not be expected to converge within the production cap of 100. Today's operator needs 30–90 iterations there.
  - These are lower bounds, because the real operator is non-normal.
  - On the measured coupled families the spectrum stayed in the half-plane (Section 4). On the decoupled blast 64³ 20× modes (|Im z_N| ≤ 4.9) it did not, at 48 iterations.

**(d) Accumulated amplitude |u_N| and phase error over N steps, z_L = 0, z_N = iy.** Start is u_{−1} = e^{−iy}, u_0 = 1, and the error is measured against e^{iNy}.

| y | N | checked scheme \|u_N\| | checked, N·phase error (rad) | running \|u_N\| | running N·phase error | E6 baseline \|u_N\| |
|---|---|---|---|---|---|---|
| 1 | 10 | 0.9955 | −0.044 | 1.462 | +0.42 | 1.385 |
| 1 | 50 | 0.9776 | −0.221 | 6.84 | +2.09 | 5.14 |
| 1 | 100 | 0.9557 | −0.442 | 47.0 | +4.19 | 26.5 |
| 1.5 | 10 | 0.9540 | −0.290 | 17.2 | +0.66 | 14.9 |
| 1.5 | 50 | 0.7886 | −1.452 | 1.65×10⁶ | +3.30 | 8.5×10⁵ |
| 1.5 | 100 | 0.6215 | −2.905 | 2.80×10¹² | +6.60 | 7.4×10¹¹ |
| 2 | 10 | 0.8109 | −0.984 | 730 | −1.25 | 786 |
| 2 | 50 | 0.3461 | −4.92 | 1.57×10¹⁴ | −6.23 | 2.7×10¹⁴ |
| 2 | 100 | 0.1194 | −9.84 | 2.29×10²⁸ | −12.5 | 7.0×10²⁸ |

- The phase column is N × the principal-root phase error, unwrapped. `results/e7b_results.json` also gives the wrapped phase of the iterate.

## 6. Contradictions and flags

1. **Refit A, the strict order condition at degree 4, is not a clean fix.**
   - It is negative on the whole negative axis and stable to |z_N| = 100 in every left-half-plane direction for z_L ∈ [−100, 0].
   - But W_d ~ 1/x puts a pole on the positive real z_N axis for z_L ≲ −20. The measured Taylor-Green 64³ 30× spectrum hits that pole (ρ = 68, against true growth 1.079).
   - Every admissible degree-4 c4 has such poles at z_L = −50 and −100. Only |c4| ≤ ~10⁻³ misses this particular spectrum.
   - Option B (degree 3, c3 = γ⁵) has no such pole and matches the exact W_d within 11.3% on x in [-1000, 0] (worst at x = -14.7). It trades the x³ order condition for an O(dt⁵) error, which is the same order as the error accepted by dropping the top rung.
2. **The claimed running-version imaginary-axis list is not reproduced** beyond |z_N| = 1.5 by any variant tested (Section 5a).
3. **"ρ ≈ 18 at z_L = −22"** is a sampled value next to a pole of the step, not a plateau (Section 1).
4. **The exact-weight claim "max ρ ≤ 0.95 at every z_L down to −100"** fails for −0.05 ≤ z_L ≤ 0, trivially: ρ(z_N = 0) = e^{z_L}. It holds for z_L ≤ −0.06.
5. **Lessons applied.**
   - L001: the population is stated for each measured number.
   - L003: the consistency table above.
   - L008: the re-derived weights are compared with the stored json; the E6b numbers are compared with the stored ORCD entry.
   - L011: the running step is imported from production code.
   - L016: every reported scalar is asserted finite.
   - No lesson was violated by the task as specified.
   - Risk flag (L001-type): the "measured" ρ use E6b's mode-family model. Modes where heat and flow do not act together are covered only by the decoupled rows.

## 7. Part 2 (user correction): joint order conditions and a refit with every numerator free

Code: `code/e7b_joint.py` (conditions and fits) and `code/e7b_joint_run.py` (checks).
Results: `results/e7b_joint_weights.json`, `results/e7b_joint_results.json`, `results/check2j_*.csv`, `results/figs/check2j_*.png`, `results/figs/check1j_weights_vs_exact.png`.
Sections 1–6 are kept unchanged.

### 7.1 Joint order conditions (slope at u_{n+1}, no top rung, P and E unchanged)

**Derivation.**
- Write the step with numerators n1, nn, nm, nd, where nX = E·W_X and x = dt·L:
  E u_{n+1} − P u_n = dt [n1 N_{n+1} + nn N_n + nm N_{n−1}] + dt² nd Ṅ_{n+1}.
- Insert the exact solution, and expand N_{n+1−j} = Σ_m (−j dt)^m/m! N⁽ᵐ⁾_{n+1}.
- The exact step has the coefficient dt^{m+1} (−1)^m ψ_m(x) E on N⁽ᵐ⁾.
- Matching the coefficient of dt^{m+1} N⁽ᵐ⁾ gives the residuals R_m(x).
- Local error O(dt⁵) requires R_m = O(x^{4−m}), so every leftover term is dt^{m+1}(dt L)^{4−m} N⁽ᵐ⁾ = O(dt⁵).

The conditions:

| m | condition |
|---|---|
| 0 | n1 + nn + nm − E ψ0 = O(x⁴) |
| 1 | −nn − 2 nm + nd + E ψ1 = O(x³) |
| 2 | (nn + 4 nm)/2 − E ψ2 = O(x²) |
| 3 | (−nn − 8 nm)/6 + E ψ3 = O(x) |
| u_n term | P − E eˣ = O(x⁵) |

**Freedom left.**
- These are 10 linear conditions on 4 × 5 coefficients (degree ≤ 4 each), which leaves 10 free parameters: nm1, nn2..nn4, nm2..nm4, nd3, nd4 and n1's x⁴ coefficient.
- nd0 = −1/8 is forced.
- Only nd0 is forced. The x¹ and x² coefficients of nd can be moved by compensating nn and nm (and n1 through m = 0).

**Uniform-in-x (stiff) order.** Order uniform in x would need R_m ≡ 0. Its unique solution is the exact ψ-weight set, so no rational set can have it. The conditions above are the classical ones, with every weight bounded on x ≤ 0 (numerator degree ≤ 4 over denominator degree 5). The leftover terms carry L^{4−m} N⁽ᵐ⁾, which is the usual caveat when N is spatially rough.

**Running weight set (consistency check).**
- The residual orders are [5, 4, 3, 2] for m = 0..3: every condition holds with one order to spare, as expected for the order-5 design.
- The first non-zero residual coefficients are 5.3e-4 (x⁵), 5.3e-4 (x⁴), −5.19e-3 (x³) and −2.39e-4 (x²).
- P − E eˣ = O(x⁶).
- The user's observation is confirmed: the [x²] coefficient of E·W_{n+1} is 0.225840 exact against 0.226916 running, and the [x², x³] coefficients of E·W_d are −0.032210 / +0.001372 exact against −0.032928 / −0.009776 running. They agree only through x¹.
- So part 1's "δ must be O(x⁴)" was too strict, and so was "degree 3 is impossible". Option B of part 1 (W_d's x³ coefficient set to γ⁵, everything else as today) satisfies the joint order-4 conditions exactly, with residual orders [5, 3, 3, 2].

### 7.2 Refit with all numerators free

**Constraints.**
- The joint conditions above.
- W_d < 0 on all x < 0.
- No growing-mode pole: no p > 0 with 1 − W_{n+1}(z_L) p − W_d(z_L) p (z_L + p) = 0, for any z_L ∈ [−100, 0] (scanned in 0.001 steps).

**Pole criterion.** With a = −W_d > 0 and b = W_{n+1} + W_d z_L, the coefficient is D(p) = a p² − b p + 1. A positive pole exists if and only if b > 0 and b² ≥ 4a.

**Fit method.** Least squares of all four weights to the exact ones over x ∈ [−100, 0] (relative weighting) in the 10 free parameters. W_d's degree is imposed, and optionally n1's x⁴ coefficient is fixed at κγ⁵.

**Results:**

| candidate | W_d degree | joint conditions | W_d < 0 | growing-mode pole on [−100, 0] | max \|ΔW_{n+1}\| | max rel. ΔW_d |
|---|---|---|---|---|---|---|
| degree 0, any κ tried (1, 0.5, 0) | 0 | yes | yes | yes, from z_L ≈ −0.63 | 0.057 | 1.00 |
| degree 1, κ = 1 (free fit) | 1 | yes | yes | yes, z_L ≤ −4.2 | 0.016 | 0.99 |
| **J1: degree 1, κ = 0** | **1** | yes | yes | **none** | 0.034 | 0.99 |
| degree 2, today's other numerators | 2 | yes | yes | yes, z_L ≤ −30.7 | 0.016 | 0.82 |
| J2: degree 2, κ = 0.5 | 2 | yes | yes | none | 0.021 | 0.71 |
| **B: degree 3, nd3 = γ⁵, others = today** | **3** | yes ([5, 3, 3, 2]) | yes | **none** (also none down to z_L = −10⁴) | 0.016 (= today) | **0.113** |
| degree 3 / 4 free fit, κ = 1 | 3 / 4 | yes | yes | yes, z_L ≤ −45 / −41 | 0.009 | 0.25 / 0.34 |

- **Lowest degree that works: degree 1 (J1).** It needs W_{n+1}'s x⁴ coefficient set to 0, so W_{n+1} ~ 1/x² instead of the exact 1/|x|.
  - J1 numerators (degree ≤ 4; full 40-digit strings in `e7b_joint_weights.json`, candidate `LS_deg1_W1tail0.0`):
    - EW_d = −1/8 + 0.16887037229599769810 x
    - EW_{n+1} = 29/48 − 0.70758439414493889 x + 0.19110081294257407 x² − 0.02166846262056081 x³
    - EW_n = 5/12 − 0.17243872586284569 x + 0.05899464888770945 x² + 0.0033596558506070527 x³ + 4.044028011957398e-5 x⁴
    - EW_{n−1} = −1/48 − 0.010246085674477047 x − 0.005424012297392993 x² − 1.407439198863136e-4 x³ − 5.423984763668e-7 x⁴
- **Degree 0:** no feasible set was found in the least-squares family. A pole appears at z_L ≈ −0.63 for every κ tried. This is not a proof of impossibility.
- **A degree-3 W_d exists: B.**
  - EW_d = −1/8 + 0.1154503173769493697489080323661636993179 x − 0.03292788357009423436074712189983234421709 x² + γ⁵ x³, with γ⁵ = 0.001662051569491930205732415938109226026.
  - Every other numerator is unchanged.
  - It is the closest to the exact weights of all candidates.

### 7.3 Item (4): the large-|z_L| tail, reconciled with the growing-mode pole

**The user's statement holds.** For |z_N| ≪ |z_L|, the implicit slope term is −W_d z_N (z_L + z_N) ≈ −(W_d z_L) z_N, so the step coefficient is D ≈ 1 − (W_{n+1} + W_d z_L) z_N.
- With a degree-4 numerator (c4 < 0), W_d z_L → |c4|/γ⁵.
- For refit A, |c4|/γ⁵ = 0.70997. W_d z_L is 0.230, 0.425, 0.547, 0.692, 0.708 at z_L = −22, −50, −100, −10³, −10⁴.
- On decaying flow modes z_N = −|z_N| this gives D ≈ 1 + 0.71|z_N|: bounded and stabilising. At z_N = −1, D = 1.28 / 1.45 / 1.56 / 1.69 / 1.71.

**The same term causes the pole.** On growing modes z_N = +p it gives D ≈ 1 − 0.71 p, which vanishes at p ≈ 1/(W_{n+1} + W_d z_L) = 3.7 / 2.3 / 1.8 / 1.44 / 1.41. These match the exact first poles 4.51 / 2.37 / 1.83 in part 1.
- Both statements are true. The stabilising effect concerns the left-half-plane flow modes, and the pole concerns the right-half-plane (physically growing) flow modes sitting on heat-stiff modes.

**Why W_{n+1}'s own 1/x tail is harmless.** It gives an effective weight → 1/|z_L|, so its pole is at p ≈ |z_L|, where z_L + z_N ≥ 0 and the mode truly grows.

**For B and the exact weights.** W_d z_L ~ 1/|z_L| (0.044 / 0.020 / 0.010 / 0.001 for B, 0.040 / 0.019 / 0.0097 / 0.001 exact). The p² term keeps b² < 4a, so there is no real pole: the maximum discriminant on [−100, 0] is −2.3e-5 for B and −4.8e-8 for exact, both approaching 0⁻ as |z_L| grows.

### 7.4 Item (3): tables for the new refits

**W_d** (J1 = lowest degree; J2 = degree 2; B = degree 3 = option B):

| x | exact | J1 | J2 | B | today |
|---|---|---|---|---|---|
| 0 | −0.125 | −0.125 | −0.125 | −0.125 | −0.125 |
| −2 | −0.05404 | −0.05072 | −0.05971 | −0.05490 | −0.04487 |
| −5 | −0.02090 | −0.01242 | −0.02575 | −0.02221 | −0.00389 |
| −10 | −0.00730 | −0.00235 | −0.00864 | −0.00807 | +0.00674 |
| −22 | −0.001797 | −0.000210 | −0.00160 | −0.001988 | +0.004681 |
| −50 | −3.76e-4 | −1.2e-5 | −1.96e-4 | −4.03e-4 | +1.54e-3 |

**W_{n+1}** (J1 and J2 change it; B does not):

| x | −2 | −5 | −10 | −22 | −50 |
|---|---|---|---|---|---|
| exact | 0.3311 | 0.1794 | 0.0970 | 0.0451 | 0.0200 |
| J1 | 0.3241 | 0.1490 | 0.0627 | 0.0186 | 0.0044 |
| J2 | 0.3268 | 0.1634 | 0.0758 | 0.0288 | 0.0111 |
| B = today | 0.3223 | 0.1635 | 0.0837 | 0.0389 | 0.0181 |

**Windows** (dissipation axis / advection axis / sector, ray grid to |z_N| = 100, tolerance 1e-6):
- J1, J2, B: > 100 / > 100 / > 100 at every z_L from 0 to −100. All map cells are stable.
- Running version (E6b step): unchanged from Section 3, e.g. 2.98 / 0.17 / 0.17 at z_L = 0 and 27.9 / 14.7 / 14.4 at −22.

**Measured-spectrum ρ** (all 18 case/grid/multiple cells; `check2j_measured_spectra.csv`):
- J1, J2 and B equal the exact |e^z| in every cell, to ≤ 8e-8 relative.
- Taylor-Green 64³ 10/20/30× gives 1.0255 / 1.0517 / 1.0785 (true growth). Every other cell is ≤ 1.
- Refit A's 68 on Taylor-Green 64³ 30× is gone.

**Inner-operator eigenvalue, heat-only preconditioner** (Re μ range; Im range; GMRES(10) iterations in the normal model):

| case | J1 | J2 | B | today 1 − W_{n+1} z_N |
|---|---|---|---|---|
| Taylor-Green 64³ 10× | [0.82, 1.35]; 0; 3 | [0.80, 1.39]; 0; 3 | [0.81, 1.37]; 0; 3 | [0.855, 1.24]; 3 |
| Taylor-Green 64³ 20× | [0.75, 1.51]; 0; 3 | [0.73, 1.58]; 0; 3 | [0.74, 1.54]; 0; 3 | [0.794, 1.34]; 3 |
| Taylor-Green 128³ 10× | [1, 1.09]; ±0.072; 2 | [1, 1.10]; ±0.080; 2 | [1, 1.09]; ±0.076; 2 | [1, 1.07]; ±0.054; 2 |
| Taylor-Green 128³ 20× | [1, 1.13]; ±0.10; 2 | [1, 1.14]; ±0.11; 2 | [1, 1.13]; ±0.11; 2 | [1, 1.09]; ±0.077; 2 |
| blast 64³ 10× | [1, 1.82]; ±0.50; 4 | [1, 1.94]; ±0.57; 4 | [1, 1.87]; ±0.54; 4 | [1, 1.52]; ±0.36; 3 |
| blast 64³ 20× | [1, 2.23]; ±0.74; 5 | [1, 2.43]; ±0.84; 6 | [1, 2.32]; ±0.78; 5 | [1, 1.74]; ±0.50; 4 |
| blast 128³ 10× | [1, 1.30]; ±0.23; 3 | [1, 1.34]; ±0.26; 3 | [1, 1.32]; ±0.24; 3 | [1, 1.21]; ±0.17; 3 |
| blast 128³ 20× | [1, 1.44]; ±0.33; 3 | [1, 1.50]; ±0.37; 3 | [1, 1.47]; ±0.35; 3 | [1, 1.30]; ±0.24; 3 |

- All spectra stay in the right half-plane, with \|μ\| ≥ 0.72.
- The z_L = 0 advection-axis results (Section 5) are identical for every candidate, because all weights coincide at x = 0.

### 7.5 Item (5): quadratic-factor flow preconditioner

**Construction.**
- At z_L = 0: 1 − (29/48) z + z²/8 = (1/8)(z − a)(z − ā) = (1 − z/a)(1 − z/ā), with a = 4[29/48 + i√(1/2 − (29/48)²)] = 2.41667 + 1.46960 i and |a|² = 8.
- The preconditioner is M = M_heat × Π_d (I − dt B_d/a)(I − dt B_d/ā).
- The eigenvalue per mode is μ(z_L, z) / Π_d q(z_d), with q(w) = (1 − w/a)(1 − w/ā) and z = Σ_d z_d. μ here is already normalised by E, i.e. by M_heat.
- Idealised: B_d is exact, and a mode is split equally over k directions.

**Advection axis, z_L = 0:**

| y | 1 | 2 | 3 | 5 | 10 | 20 | 35 |
|---|---|---|---|---|---|---|---|
| k = 1 (one direction) | 1 | 1 | 1 | 1 | 1 | 1 | 1 (exact factorisation) |
| k = 2: Re / Im / \|·\| | 1.033 / 0.000 / 1.033 | 1.156 / 0.035 / 1.157 | 1.340 / 0.218 / 1.358 | 1.243 / 0.985 / 1.586 | −0.132 / 0.943 / 0.952 | −0.224 / 0.199 / 0.299 | −0.094 / 0.041 / 0.102 |
| k = 3: Re / Im / \|·\| | 1.043 / 0.000 / 1.043 | 1.208 / 0.037 / 1.208 | 1.489 / 0.261 / 1.511 | 1.484 / 1.538 / 2.137 | −1.310 / 0.741 / 1.506 | −0.079 / −0.210 / 0.225 | 0.013 / −0.026 / 0.029 |

GMRES(10), τ = 1e-2, eigenvalues spread uniformly over y ∈ [−y_max, y_max]:

| y_max | 3 | 5 | 10 | 20 | 35 |
|---|---|---|---|---|---|
| k = 1 | 1 | 1 | 1 | 1 | 1 |
| k = 2 | 3 | 5 | 22 | not converged | not converged |
| k = 3 | 3 | 6 | not converged | not converged | not converged |
| heat only (Section 5c) | 19 | 87 | not converged | not converged | not converged |

- When the flow is split over directions, the factored product overshoots by y ≈ 10: the eigenvalue goes into Re < 0 and \|·\| → 0.03–0.3.

**Measured spectra, z_L ≠ 0** (mode family, conjugates included; the Ritz values carry no direction, so k = 1 and k = 3 are shown):

| case | B, k = 1: Re range; GMRES(10) | B, k = 3 | J1, k = 1 | B, heat only |
|---|---|---|---|---|
| Taylor-Green 64³ 10× | [0.52, 1.71]; 4 | [0.47, 1.66]; 4 | [0.46, 1.87]; 5 | 3 |
| Taylor-Green 64³ 20× | [0.28, 2.99]; 8 | [0.19, 3.31]; 10 | [0.23, 3.41]; 9 | 3 |
| Taylor-Green 128³ 10× | [0.81, 1]; 2 | [0.81, 1]; 2 | [0.78, 1]; 3 | 2 |
| Taylor-Green 128³ 20× | [0.64, 1]; 4 | [0.61, 1]; 4 | [0.60, 1]; 4 | 2 |
| blast 64³ 10× | [0.35, 1]; 7 | [0.24, 1]; 9 | [0.28, 1]; 8 | 4 |
| blast 64³ 20× | [0.05, 1], min \|·\| 0.15; 19 | [−0.20, 1.01], min \|·\| 0.055; not converged | [−0.016, 1], min \|·\| 0.10; 33 | 5 |
| blast 128³ 10× | [0.56, 1]; 4 | [0.51, 1]; 4 | [0.50, 1]; 5 | 3 |
| blast 128³ 20× | [0.27, 1]; 9 | [0.21, 1]; 12 | [0.19, 1]; 11 | 3 |

- On the coupled heat-plus-flow families the flow factor is **worse than heat-only** in every case.
- The reason: when z_L ≠ 0, W_{n+1}(z_L) and W_d(z_L) are much smaller than their x = 0 values, so μ is already close to 1. The z_L = 0 factor q(z) then over-corrects, and the eigenvalues are pushed toward 0.
- The factor only helps on flow modes that do not carry heat stiffness (z_L ≈ 0) and are aligned with one direction.

### 7.6 Flags (part 2)

1. **Correction accepted.** Under the joint conditions, part 1's per-numerator condition was too strict and "degree 3 impossible" was wrong. Option B (part 1) is a valid joint-order-4 refit.
2. **Lowest W_d degree that meets every constraint: 1 (J1).** It achieves this by giving W_{n+1} a 1/x² tail. Its weights are the furthest from exact among the feasible sets: W_{n+1}(−22) = 0.019 against 0.045. B (degree 3) changes only W_d and is closest to the exact weights.
   - All of J1, J2 and B give identical windows (> 100 everywhere) and identical measured-spectrum ρ.
   - Choosing between them is an accuracy question, which this scalar study does not settle.
3. **The quadratic-factor flow preconditioner does not help on the measured coupled spectra.** It is exact only for single-direction flow modes at z_L = 0. Split modes at y ≳ 10 lose the half-plane, and coupled modes at z_L ≠ 0 are worse than heat-only (blast 64³ 20×: 19 iterations / not converged against 5).
4. **No contradiction among the numbers.**
   - B reproduces option B through two code paths (assert).
   - The running set's residual orders [5, 4, 3, 2] are as designed.
   - Refit A's pole estimate from item (4) (1.80 at z_L = −100) agrees with the exact first pole 1.83.

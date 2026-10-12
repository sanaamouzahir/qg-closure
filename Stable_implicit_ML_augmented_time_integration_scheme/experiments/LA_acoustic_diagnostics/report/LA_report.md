# L-A1 / L-A5 — Acoustic diagnostics: where the product preconditioner fails, mode by mode

Spec: `spec/LA_spec.md` (version 2, 2026-10-12 17:00). Laptop, CPU, float64, no clipping. Full tables are in
`results/A5/tables_A5.md`, the cells in `results/A5/cells/*.json`, the plots in `results/A5/plots/`.

## Part L-A5 — the 1D mirror with dense truth (complete)

### What was computed

Every state uses N = 128, so the dense operators are 3N × 3N = 384 × 384. The chord is
$A=E(X)-EW_{n+1}(X)K-EW_d(X)K(X+K)$, with $X=\Delta t L$ (the exact heat Jacobian) and $K=\Delta t(J-L)$. The Jacobian
$J$ of the linear-weight $f$ comes from 4th-order central differences; on uniform states it is circulant to 3e-16.

Preconditioners compared:

| label | $M^{-1}$ | role |
|---|---|---|
| $M_H$ | $E(X)^{-1}$ (the exact temperature-form heat block) | heat-only base |
| $M_P$ | $\mu_0(B_P)^{-1}E(X)^{-1}$, with $B_P$ the heat-consistent at-rest operator (E28 F1 'hc' = E29 'c6') | the product |
| $M_F$ | $\mathcal F^{-1}\hat A(\bar U,k)^{-1}\mathcal F$, with $\hat A$ the exact symbol of the code's own $J$, $L$ at the mean state | per-mode exact inverse |
| $M_F^{\rm Roe}$ | the same, built from the appendix's analytic Roe symbol | one change from $M_F$ |
| $M_{P2}$ | $B_P$ replaced by E28 T6 'F2': the same operator boosted to the local velocity | diagnostic, one change from $M_P$ |
| $M_{FH}$ | $\mathcal F^{-1}[\hat A^{-1}\hat E]\mathcal F\,E(X)^{-1}$: the exact variable-coefficient heat block first, then a per-mode factor | diagnostic, one change from $M_F$ |

For each one: the eigenvalues of $M^{-1}A$ (min Re, max |λ|, min |λ|, count of Re < 0); the band of every eigenvector;
and the GCRO(10) count. The bands follow spec v2: $|B_k|=\Delta t(c+|u|)_{\max}|k|$, with |k| the exact grid wavenumber.
The GCRO count uses the production first residual G0 and a white right side, with tau_in of the state, cap 100, and
the true residual monitored and enforced. Weights: pe_pfloor throughout; pe_run as a check on five states (same picture,
counts within ±5).

States:
- E28's heated wave at rest and heated Mach-0.3 wave (heat ratio 30).
- New waves with the stiffness ratio $|x_k|/|B_k|=5$ at CFL 2, at rest and at Mach 0.3.
- Uniform moving gas, heated (the exactness control).
- The wave without heat, at rest and moving.
- Degradation, one change each on both κ levels: κ varying 2×, 5× and 27× across the domain, and a velocity ripple of
  0.1 and 0.35 c. The two ripples together are a declared combination.

### Consistency and exactness controls (all pass)

- **Weights.** pe_run gives $W_{n+1}(-1,-6,-10)=0.436, 0.155, 0.098$ and $W_d(-10)=-0.0078$, as the spec quotes.
- **Symbol code.** Code symbol vs appendix symbol:
  - dispersive part 4e-11;
  - heat row 4e-16;
  - dissipative part 4.3e-5, the HLLC vs Roe |A| difference.

  The rank-one identity holds to 4e-16. $\hat M_X=\hat A$ gives eigenvalues 1 to ≤ 2e-14 in every cell (spec v2 code check).
- **Uniform state, per-mode inverse.**
  - ONE GCRO iteration in every cell (16 cells: 2 κ levels × CFL 1/2/4/8 × 2 weight sets).
  - $|M_F^{-1}A-I|_{\max}$ = 2e-13 (CFL 1) up to 2e-7 (CFL 8, heat ratio 30). In every cell it is ≤ eps·cond($\hat A$),
    and cond($\hat A$) = 1e4 to 5e10 because $E(x)\sim|x|^5$. So the 1e-12 target is met wherever round-off allows it,
    and the excess is round-off amplification, not algebra.
- **Library note.** Asked for a tolerance below eps·cond, the E28 GCRO port overflows instead of stagnating. No count
  uses such a tolerance.

### Main table (pe_pfloor; GCRO count G0 / white; "–" = no G0 on the uniform state)

| state | CFL | $M_H$ | $M_P$ | $M_{P2}$ | $M_F$ | $M_{FH}$ | $M_P$ max abs λ, its band |
|---|---|---|---|---|---|---|---|
| wave at rest, heat 30 | 2 / 4 / 8 | 3/42, 17/100, 25/100 | 2/16, 5/46, 15/96 | 2/14, 4/37, 12/73 | 1/5, 1/7, 2/8 | 2/7, 2/11, 5/19 | 2.8, 5.8, 15 at [4,6)–[8,∞) |
| wave at rest, ratio 5 | 2 / 4 / 8 | 6/31, 21/100, 99/100 | 3/10, 6/31, 15/68 | 3/10, 5/27, 13/60 | 1/4, 1/4, 1/5 | 1/4, 2/6, 2/9 | 2.8, 5.8, 15 at [8,∞) |
| Mach 0.3 wave, heat 30 | 2 / 4 / 8 | 6/57, 36/100, 59/100 | **18/84, 50/100, 59/100** | 6/20, 16/47, 37/100 | 2/6, 2/8, 3/10 | 3/8, 4/13, 9/29 | **6.7, 34, 127** at [4,6) / [8,∞) |
| Mach 0.3 wave, ratio 5 | 2 / 4 / 8 | 9/41, 55/100, 100/100 | 8/40, 46/100, 79/100 | 4/14, 15/37, 40/86 | 2/4, 2/5, 2/6 | 2/4, 3/6, 4/11 | 3.5, 12, 42 at [4,6) / [8,∞) |
| uniform Mach 0.3, heat 30 | 2 / 4 / 8 | –/58, –/100, –/100 | –/84, –/100, –/100 | –/20, –/46, –/99 | –/1 ×3 | –/1 ×3 | 6.9, 35, 129 at [8,∞) |
| Mach 0.3 wave, no heat | 2 / 4 / 8 | 4/34, 6/100, 75/100 | 2/10, 3/24, 5/66 | 1/7, 1/16, 1/35 | 1/2, 2/2, 2/3 | = $M_F$ | 2.8, 5.8, 15; 20 Re<0 at CFL 8 |
| wave at rest, no heat | 2 / 4 / 8 | 2/36, 4/100, 14/100 | 1/8, 1/17, 1/39 | = $M_P$ | 1/2, 1/3, 1/3 | = $M_F$ | min Re ≥ 0.93 |

Degradation of the per-mode inverse (ratio-5 κ; white count $M_F$ vs $M_H$, CFL 4 / 8):

| change | $M_F$ white | $M_H$ white | $M_F$ G0 | $M_H$ G0 | $M_F$ spectrum (CFL 8) |
|---|---|---|---|---|---|
| none (wave at rest) | 4 / 5 | 100 / 100 | 1 / 1 | 21 / 99 | min Re 0.95, max abs 1.06 |
| κ 2× | 64 / 76 | 100 / 100 | 8 / 8 | 27 / 64 | min Re 0.05, max abs 20 |
| κ 5× | 100 / 100 | 100 / 100 | 9 / 17 | 9 / 50 | min Re 0.002, max abs 543 |
| κ 27× | 100 / 100 | 100 / 100 | 10 / 4 | 8 / 23 | min Re 3e-5, max abs 9.7e4 |
| u 0.10 c | 11 / 14 | 100 / 100 | 4 / 4 | 59 / 100 | min Re 0.69, max abs 1.4 |
| u 0.35 c | 30 / 50 | 100 / 100 | 9 / 18 | 46 / 100 | min Re 0.26, max abs 2.3 |
| κ 27× and u 0.35 c | 100 / 100 | 77 / 100 | 19 / 35 | 19 / 41 | min Re 8e-5, max abs 8e4 |

On the heat-30 κ level the picture is the same, worse for velocity: u 0.35 c gives $M_F$ white 76 / 100 and G0
29 / 46, against $M_H$ 100 / 100 and 32 / 68. $M_{FH}$, the heat-first per-mode variant, does not rescue the
κ-variation cells: at 27× and CFL 4–8 its max abs λ is 143–3.6e3 and it has Re < 0 eigenvalues. Plots:
`degradation_r5.png`, `degradation_h30.png`.

### Measured critical bands against the formula

- **Where the product loses to heat-only**, its worst eigenvalues (the 10 smallest-Re and 10 largest-|λ|
  eigenvectors) live in:
  - band [2,3) at CFL 1;
  - band [4,6) at CFL 2;
  - band [8,∞) at CFL 4 and 8, every time.

  The product loses to heat-only on the Mach-0.3 heat-30 wave (CFL 1–4), the uniform moving gas (CFL 1–2), the velocity
  ripples, and κ 27× / 5× at CFL 8. The formula's [2,4) is matched (within one band) only at CFL ≤ 2. At CFL 4–8 the
  failing modes are the stiffest acoustic modes, |B| ≥ 8, not |B| ≈ 2–3. Plots: `bandspec_<state>_pe_pfloor.png`
  (grey = the predicted bands).
- **The mechanism is not the weight mismatch W(x_k) vs W(0).**
  - At rest the product beats heat-only at every CFL and every stiffness. The ratio-5 wave and the heat-30 wave (ratio
    15.7 at CFL 2, so 3× stiffer than the target) both win by 2.5–7× in GCRO count. This holds although $W_{n+1}(x_k)$
    is 0.04–0.2 at the critical modes, against 0.60. The weights act only along the temperature direction (x̂ is rank
    one), and the heat-consistent $B_P$ already slaves the acoustics to it.
  - The product's outliers (|λ| 12–130, min Re down to 0.004) need **heat and flow together**. Remove the heat at the
    same Mach number and they vanish. Remove the flow at the same heat and they vanish.
  - Boosting $B_P$ to the local velocity (Galilean-consistent heat slaving, E28 F2; one change) removes them. Uniform
    moving gas at CFL 4: max |λ| 34.7 → 5.2, white count 100 → 46. On the 0.35 c ripple at CFL 4: 56 → 20 (G0).
  - The at-rest $B_P$ ignores the kinetic terms of the temperature functional:
    $\delta T\propto\delta E-u\,\delta m+(\tfrac12u^2-c_vT)\delta\rho$.
- **Heat-only onset** (the base's own indefiniteness). The first Re λ_H < 0 appears at:
  - |B| = 2.95–3.14 without heat (2√2 = 2.83, +4–11 %);
  - |B| = 3.3–3.5 on the heated states;
  - |B| = 3.5–5.5 with κ variation (central-6 symbol 3.2–3.5).

  So the onset follows the μ root, shifted up by the upwind dissipation and by heat. $M_H$ caps (100) in every cell from
  CFL 4 on.

### One-line verdicts (L-A5)

- **Heated wave at rest (heat 30 / ratio 5):** the product works. It always beats heat-only (white 46 vs 100 at CFL 4)
  and has no Re < 0. Claim not confirmed.
- **Heated Mach-0.3 wave (heat 30):** the product is worse than heat-only at CFL 1–4. Its outliers sit at
  |B| ∈ [4,6) and [8,∞), not [2,4). The cause is the at-rest $B_P$ under flow; the boosted $B_P$ fixes it.
- **Ratio-5 Mach-0.3 wave:** the product equals heat-only (cap) at CFL 4–8. Same bands and same fix: $M_{P2}$ gives
  37 / 86 against 100 / 100.
- **Uniform moving gas (control):** the per-mode inverse is exact (1 iteration). The product fails there too, which
  confirms the flow × heat mechanism on a constant-coefficient operator.
- **No heat:** the product is fine at rest. Moving, it is fine to CFL 4 and shows Doppler Re < 0 at CFL 8, which the
  boost fixes.
- **Per-mode inverse (reading rule):**
  - **Velocity variation: passes.** At 0.35 c, $M_F$ stays below $M_H$ at CFL 4–8 in G0 and white counts on both κ
    levels.
  - **27× κ variation: fails.** Its spectrum is destroyed (max abs λ ~1e5); white counts cap like heat-only; G0 counts
    are mixed (below $M_H$ at CFL 8, equal at CFL 4).
  - A mean-state inverse cannot follow $E(X)\sim|x|^5$, which varies up to 27⁵ across the domain. A Richardson
    correction (L-A3) would have to recover a spectrum spread over five decades. $M_{FH}$ shows that putting the exact
    variable heat block first is not enough either.

### Premises flagged for the coordinator (not contradictions among my own numbers)

1. **The ratio "≈ 5 at CFL 2" for 128³ is not what the discrete mean-coefficient computation gives.** Both 3D copies
   give 8.1 (16³ κ×8) and 8.25 (32³ κ×4) at CFL 2. κ/Δx is the same for 128³ κ0 = 0.05, 32³ κ0 = 0.2 and 16³ κ0 = 0.4,
   so the 128³ value computed the same way is also ≈ 8. So the copies match 128³ within 2 %, κ0 was NOT adjusted, and
   the "≈ 5" is the continuous formula's estimate. The 1D states bracket the real value: ratio 5 and 15.7.
2. **The developed Taylor–Green states at t0 = 1.20 have κ varying only 1.10× across the domain** (T 0.948–0.980), not
   27×. Their velocity reaches 0.35 c. On TGV the relevant 1D regime is therefore "κ ~1× and u 0.35 c", where the
   per-mode inverse works. The 27× case is the heaters'.

### L-A1 sweep decision (from L-A5)

Full depth as prescribed by spec v2: 60 vectors on 16³, 100 on 32³, with the 60 → 100 convergence check. No reduced
sweep, for two reasons:
- The product's large-|λ| outliers are isolated and converge early.
- The quantities to locate also include the heat-only indefinite cluster. In 1D that is 62–172 eigenvalues with
  Re < 0, interior and dense, and they need the depth.

Arms: $M_H$ and $M_P$ (spec), the per-mode inverse $M_X$ (optional third arm), and, from L-A5, the boosted product
$M_{P2}$ as one declared diagnostic arm.

### Ledger of variants tried (L-A5)

1. Dense $M_H$, $M_P$, $M_F$ (code symbol) and $M_F^{\rm Roe}$: the spec arms.
2. GCRO right sides: G0 and white. A white right side was added because G0 on the uniform state is round-off on k = 0
   only, and on the waves G0 concentrates in low bands.
3. $M_{FH}$ (added after the first 2× κ cell): heat block first, then the per-mode factor.
4. $M_{P2}$ (added after the mode probe): $B_P$ boosted to the local velocity.
5. Extra states: the ratio-5 Mach-0.3 wave and the two no-heat waves (to separate Doppler from heat), plus the
   degradation set on both κ levels.
6. Band definition: the v1 index bands were replaced by the spec v2 |B| bands; the cells were rerun. The v1-band cells
   are kept in `results/A5/cells_v1band/`.
7. Mode probe on the uniform moving gas (`results/A5/modeprobe.json`): heat removed, and plain advection added to
   $B_P$. Neither removes the outliers; only the Galilean boost does.

## Part L-A1 — 3D Taylor–Green copies (states built; Arnoldi pending L1)

| copy | κ0 | t0 | $\Delta t_{\rm RK3}$ | acoustic CFL of $\Delta t_{\rm RK3}$ | $|x|_{\max}$ at CFL 1/2/3/4 (power) | $|x_k|/|B_k|$ at CFL 2 (axis / diagonal) | κ ratio | max |u|/c |
|---|---|---|---|---|---|---|---|---|
| 16³ | 0.4 | 1.200373 | 7.2554e-4 | 0.01519 | 71 / 142 / 213 / 283 | 8.14 / 8.16 | 1.10 | 0.34 |
| 32³ | 0.2 | 1.200038 | 3.8534e-4 | 0.01631 | 68 / 137 / 205 / 273 | 8.25 / 8.25 | 1.11 | 0.35 |

The 16³ rebuild reproduces E29's cached D16 state bitwise (max relative difference 0). $\Delta t_{\rm RK3}$ and the
acoustic CFL match ledger D16. $|x|_{\max}$ is 4 % above D16's 68/133/199/271: here 40 power iterations, there 20.
Caveat on record: scaling κ changes the developed field; the match is of the stiffness ratio.

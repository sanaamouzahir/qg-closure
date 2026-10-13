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

## Part L-A1: 3D Taylor–Green copies (complete; run side as amended by L-A2 §1)

Full tables: `results/A1/tables_A1.md` (symbol side per band and CFL with the H1/H2 marks; run side per arm and cell).
Cells: `results/A1/arnoldi/*.json`. Symbols: `results/A1/symbols_N{16,32}_*.json`. Plots: `results/A1/plots/ritz_N{16,32}.png`.

### States

| copy | κ0 | t0 | $\Delta t_{\rm RK3}$ | acoustic CFL of $\Delta t_{\rm RK3}$ | $|x|_{\max}$ at CFL 1/2/3/4 (power) | $|x_k|/|B_k|$ at CFL 2 (axis / diagonal) | κ ratio | max |u|/c |
|---|---|---|---|---|---|---|---|---|
| 16³ | 0.4 | 1.200373 | 7.2554e-4 | 0.01519 | 71 / 142 / 213 / 283 | 8.14 / 8.16 | 1.10 | 0.34 |
| 32³ | 0.2 | 1.200038 | 3.8534e-4 | 0.01631 | 68 / 137 / 205 / 273 | 8.25 / 8.25 | 1.11 | 0.35 |

- The 16³ rebuild equals E29's cached D16 state bitwise.
- κ0 was not adjusted. The ratio matches 128³ by κ0/Δx = 6.4 on every grid; the spec's ≈5 is the continuous estimate.
- Caveat on record: scaling κ changes the developed field; the match is of the stiffness ratio.

### Arms and checks

| arm | preconditioner |
|---|---|
| H | heat-only block, temperature form (E29 'HT') |
| P | product, at-rest heat-consistent $B_P$ (E29 'c6') |
| P2 | boosted product: E29 bp='f2k', the E28 F2 boost plus the candidate-(a) dissipation (E29's only boosted operator) |
| X | per-mode exact inverse at the volume-mean state |

- Inner solves exact (heat CG and shifted solves to 1e-10), Arnoldi from $G^0$ in scaled variables, A from exact JVPs.
- GCRO counts: one production isolated solve (FD chord, heat CG 1e-3, shifted 1e-6, $\tau_{in}$ 3e-3, cap 100, true
  residual recorded).
- One-change variants (zero velocity, ripple) take Δt from the base state. An earlier zero-velocity run with its own
  Δt is quarantined; incident logged.
- **Symbol code check:** eig($\hat M_X^{-1}\hat A$) = 1 to ≤ 9e-15 in every band and CFL, on both grids.
- **3D exactness on a uniform state with uniform flow** (u = 0.3, CFL 2): $|M_X^{-1}Av-v|/|v|$ = 9e-12 (16³) and 1e-11
  (32³), against eps·cond = 3e-9.
- FD chord vs exact-JVP chord on $G^0$: 1.8e-7.

### Run side (pe_pfloor; GCRO count, with min Re / max |λ| of the Ritz values)

| copy | CFL | H | P | P2 | X |
|---|---|---|---|---|---|
| 16³ | 1 | 15 (0.26 / 2.4) | 18 (0.18 / 2.5) | 10 (0.19 / 1.9) | **10** (0.54 / 1.6) |
| 16³ | 2 | 49 (−0.27 / 4.6) | cap (0.10 / 9.0) | cap (−1.47 / 5.9) | **19** (−0.30 / 1.4) |
| 16³ | 3 | cap (−2.1 / 7.8) | cap (0.09 / 20) | cap (−4.3 / 12) | **41** (−1.1 / 1.5) |
| 16³ | 4 | cap (−4.8 / 12) | cap (−0.07 / 34) | cap (−6.9 / 19) | cap (−3.8 / 3.8; true residual 9e-3) |
| 32³ | 1 | 14 (0.26 / 2.4) | 17 (0.17 / 2.6) | **8** (0.18 / 1.5) | 10 (0.42 / 1.4) |
| 32³ | 2 | 69 (−0.44 / 4.6) | cap (0.07 / 10) | 71 (−0.31 / 3.7) | **23** (−0.45 / 1.4) |
| 32³ | 3 | cap (−2.6 / 7.7) | cap (0.13 / 24) | cap (−2.6 / 7.6) | cap (−2.1 / 2.1; true 2e-2) |
| 32³ | 4 | cap (−5.6 / 12) | cap (0.16 / 40) | cap (−5.1 / 13) | cap (−5.8 / 5.8; true 0.33) |

pe_run check (16³, CFL 2 / 4): H 32 / cap, P 54 / cap. The product still loses to heat-only, with the same bands.

Band of the 20 extreme Ritz vectors: at CFL 1 they sit in [3,4)–[4,6); at CFL 2 the smallest Re are in [6,8) and the
largest |λ| in [8,∞); at CFL 3–4 all twenty are in [8,∞), for every arm and on both copies.

**Convergence (32³).** The 1 % rule is NOT met at 100 vectors. Following the spec, 140 vectors were run; the rule is
mostly still not met at 140, and this is stated here as the spec requires. Measure: the largest relative distance of
the 20 extremes to the nearest Ritz value of the smaller basis.
- Between 100 and 140: H 1.1–4.8 %, P2 0.6–2.8 %, X 0–2.1 %.
- P 38–89 %: its large-|λ| outliers keep moving.
- min Re, max |λ| (3 digits) and the band locations are the same at 60, 100 and 140 vectors. The band verdicts stand;
  the P outlier magnitudes are lower bounds.

### H1 / H2 table (16³; bands of the product's bad Ritz values against each prediction)

| CFL | H1 predicts | H2 predicts (s6 peak, axis → diagonal) | P measured: smallest Re / largest |λ| | P at zero velocity (same Δt) | 0.35 c ripple on a uniform gas | P2 (boost) |
|---|---|---|---|---|---|---|
| 1 | [2,3),[3,4) | [1,2)–[3,4) | [3,4),[4,6) / [4,6); P 18 vs H 15 | – | – | fine (10) |
| 2 | [2,3),[3,4) | [3,4)–[6,8) | **[6,8) / [8,∞)**; max |λ| 9.0, cap vs H 49 | max |λ| 4.9, **24 vs H 37** | max |λ| 8.6, cap | min Re −1.47, cap |
| 4 | [2,3),[3,4) | [6,8),[8,∞) | **[8,∞) / [8,∞)**; max |λ| 34 | max |λ| 13, cap (H cap) | max |λ| 31 | min Re −6.9 |

Ripple probe (P2 at the uniform mean state plus a Taylor–Green-shaped velocity ripple, same Δt):

| amplitude / c | 1e-3 | 1e-2 | 0.1 | 0.35 |
|---|---|---|---|---|
| CFL 2: min Re, count of Re < 0, GCRO | 0.23, 0, 2 | 0.23, 0, 3 | 0.15, 0, 7 | **−0.78, 15, cap** |
| CFL 4: min Re, count of Re < 0, GCRO | 0.13, 0, 2 | 0.13, 0, 7 | **−2.0, 22, cap** | **−5.3, 22, cap** |

The amplitude-0 control cannot be run from $G^0$: the uniform resting gas is steady, so $G^0 = 0$.

### Reading (L-A1, as amended)

- **H1 (heat-weight mismatch): not confirmed in 3D.**
  - The product's bad Ritz values never sit in [2,4) at CFL ≥ 2.
  - At zero velocity the product beats heat-only at CFL 2 (24 vs 37).
  - In the symbol, which is at rest because TGV's mean velocity is zero, the product has no Re < 0. Its min Re in
    [2,4) is ≥ 0.84, although $|x_k|/|B_k|$ is 2.6–8.5 there.
- **H2 (velocity / Doppler): confirmed in location and cause, but the fix fails.**
  - Location: the bad values sit at the s6-peak bands (CFL 2: [6,8) and [8,∞), within one band of [3,4)–[6,8);
    CFL 3–4: [8,∞)).
  - Cause: they halve when the velocity is zeroed (9.0 → 4.9; cap → 24). A pure 0.35 c Taylor–Green-shaped ripple on a
    uniform gas reproduces the full TGV spectra (8.6 / 31 against 9.0 / 34).
  - The fix: the boost removes the large-|λ| outliers (9.0 → 5.9) but brings the gradient defect E28 saw in 1D. The
    defect appears between 0.1 c and 0.35 c at CFL 2 and between 1e-2 c and 0.1 c at CFL 4, and TGV sits at 0.35 c.
    **H2's fix is not a fix on Taylor–Green.**
  - Per L-A2 §3: the amplitude is recorded and the boosted-product line stops. The one exception: on 32³ at CFL 2,
    P2 ties heat-only (71 vs 69).
- **Residual at rest.** At CFL 4 the zero-velocity product still caps, with max |λ| 13 in [8,∞). This is the at-rest
  product's high-|B| limit (1D at CFL 8: 15), not H1.
- **The heat-only base's own indefiniteness** (symbol) starts at |B| = 4.4–5.1 in the spec's |B| (with (c+|u|)_max).
  That is 3.3–3.8 in mean-c̄ units, and 4.4–4.8 in the central-6 symbol. It does NOT start at 2√2 = 2.83: dissipation
  and heat move the μ root up, as in 1D (3.3–3.5). The negative set grows from [4,8) at CFL 2 to all of |B| ≥ 4.4 at
  CFL 4. This is the base's inner-cap mechanism (cap from CFL 3).
- **The per-mode inverse X (feeds L-A2)** is the best arm wherever any arm converges:
  - GCRO 10 / 19 / 41 at CFL 1–3 on 16³ (heat-only 15 / 49 / cap);
  - GCRO 10 / 23 at CFL 1–2 on 32³ (heat-only 14 / 69).

  Its spectrum stays bounded (max |λ| ≤ 5.8, min |λ| ≥ 0.48) but has a Re < 0 cluster in [8,∞): the variable velocity
  is absent from the mean state. It caps at CFL 3 (32³) and CFL 4, with the smallest true residual of the arms.

## Part L-A2 — follow-on (spec `spec/LA2_spec.md` v1.1; complete)

Full tables: `results/A2/tables_A2.md`. Cells: `results/A2/march/*.json`. Logs: `results/A2/logs/`. RK3 references at
$\Delta t_{\rm RK3}/4$: `results/A2/ref/` (kept as reference states).

### §0 Clean-up

Done before launch; the lists and the disk/RAM figures are in the clean-up ledgers below. Nothing that §0 says to keep
was deleted. The L-A5 eigen dumps were stripped earlier, under the first policy; the report tables cite the retained
statistics, and the plots were rendered from the dumps before the strip.

### §1 Amendments to L-A1

Applied before the Arnoldi runs; results are in Part L-A1 (H1/H2 table, ripple probe, zero-velocity copy).

### §2 Marches: the per-mode inverse (X) and the L-A3 hybrid (X3) against heat-only (H) and the product (P)

Protocol:
- Laptop CPU, deterministic, float64.
- Common end time: 24 CFL-1 intervals.
- Start: E31 §4.2 ramp (no RK3 start).
- Step: E29 Step29 with FD chord, $\tau_{in}$ 3e-3, caps 10 passes / 100 inner.
- Stop: E1 + E25 guard, band off, stall2g.
- Error: against RK3 at $\Delta t_{\rm RK3}/4$.
- κ range of the states: 1.10× (16³), 1.11× (32³), so the κ guard of §2 (< 3×) holds.

| copy | arm | counted M⁻¹ cost (f) | CFL 1 | CFL 2 | CFL 3 | CFL 4 | CFL 6 | CFL 8 |
|---|---|---|---|---|---|---|---|---|
| 16³ | H | 6.0 | ok, 13 inner, 2977 f | fail step 2 | fail step 2 | fail ramp | fail ramp | fail ramp |
| 16³ | P | 6.6 | ok, 13, 2777 f | ok, 75 (17 caps), 10363 f | fail step 2 | fail step 2 | fail ramp | fail ramp |
| 16³ | X | 0.20 | ok, 7, **1787 f** | **ok, 12, 1935 f** | fail step 2 (pass cap) | fail step 2 | fail ramp | fail ramp |
| 16³ | X3 | 2.4 | ok, 4, 2099 f | ok, 7, 2285 f | fail step 2 (pass cap) | fail step 2 | fail ramp | fail ramp |
| 32³ | H | 10.1 | ok, 14, 2577 f | ok, 62, 5797 f | fail step 2 | fail step 2 | fail ramp | fail ramp |
| 32³ | P | 10.2 | ok, 17, 2539 f | ok, 100 (44 caps), 9177 f | fail step 2 | fail step 2 | fail ramp | fail ramp |
| 32³ | X | 0.42 | ok, 9, **1497 f** | **ok, 22, 2043 f** | fail step 2 | fail step 2 | fail ramp | fail ramp |
| 32³ | X3 | 2.85 | ok, 5, 1613 f | ok, 13, 2391 f | fail step 2 | fail step 2 | fail ramp | fail ramp |

(Inner = median inner iterations per pass over the scheme steps; f = raw f calls including the start.)

- End errors agree across arms at each completed cell: 16³ 3.17e-4 (CFL 1) and 4.07e-3 (CFL 2); 32³ 2.91–2.97e-5
  (CFL 1) and 3.82–3.84e-4 (CFL 2). Their ratio is 12.8–12.9× for a doubling of the step, i.e. order 3.7, coherent on
  both copies.
- **Counted cost of one M⁻¹** (f-equivalents: median of 11 interleaved rounds, [min, max]):
  - X: 0.20 [0.16, 0.32] at 16³ and 0.42 [0.34, 0.55] at 32³. The spec estimated 0.3 f at 32³.
  - H: 6.0 [4.8, 8.3] and 10.1 [8.4, 11.0].
  - P: 6.6 [4.9, 11.2] and 10.2 [8.5, 13.2].
  - X3: 2X + one chord product (2 f by the f-count law) = 2.4 and 2.85. Its measured wall is 6.0 / 5.2 f, because the
    chord's exact-L Horner applies are not counted as f.
- **Reading rule:**
  - X keeps every rung that heat-only reaches, and gains CFL 2 on 16³ where heat-only fails.
  - It costs 0.03–0.04× heat-only per application, and 0.33–0.35× heat-only's total f where both complete
    (32³ CFL 2: 2043 vs 5797).
  - It is NOT flat to CFL 4: the inner count ratio at CFL 2 is 1.7× (16³) and 2.4× (32³), and every arm fails at
    CFL 3.
  - So neither X nor X3 is a 3D candidate under §2's rule as written. X3 halves X's inner iterations but not its f.
- **Why CFL 3 fails:**
  - 16³, X and X3: the linear solves converge (inner 9–74), but the frozen-chord outer passes contract only about 2×
    per pass, and |G| reaches 7e-3 (X) and 1.2e-3 (X3) at the 10-pass cap. The ceiling there is the chord's nonlinear
    contraction, no longer the preconditioner.
  - 32³: X and X3 hit the inner cap and |G| floors at 0.11 (X) and 0.034 (X3). This is the linear limit that L-A1's
    Arnoldi showed: a Re < 0 cluster at |B| ≥ 8, from the velocity the mean state does not contain.

### §3 The boosted product

The L-A1 ripple probe found the gradient defect at Taylor–Green amplitudes. It appears between 0.1 c and 0.35 c at
CFL 2 and between 0.01 c and 0.1 c at CFL 4; Taylor–Green's local Mach number is 0.35. As §3 prescribes, the amplitude
is recorded and this line stops: the boosted product was not marched.

### §4 One-change controls

| control | result |
|---|---|
| Zero-velocity copy of 16³ κ×8 (same Δt), product vs heat-only Arnoldi | CFL 2: P 24 vs H 37 GCRO, P max abs λ 4.9 (9.0 with velocity). CFL 4: both cap. This is the H1/H2 discriminator, see L-A1. |
| Per-mode inverse with the weights at $x=0$ (X0), 16³ | CFL 2: GCRO **50** (X 19, H 49), min Re 0.013. CFL 4: cap, 8 Re < 0, min Re −1.47 (X: cap, true residual 9e-3). |
| Heat-only, inner cap 400, 32³ CFL 3 (one isolated solve) | **converges in 261 iterations** (true residual 3.0e-3 = tol): the base's ceiling there is slow convergence, not stagnation. |

The X0 row is the one positive trace of H1 in this study. The per-mode inverse's gain over heat-only at CFL 2 comes
almost entirely from the mode-dependent weights $W(x_k)$: with the weights frozen at $x=0$ the gain vanishes (50 vs
49). The product's failure, by contrast, is not a weight effect (L-A1).

### §5 128³ proposal

Not justified. No arm halves heat-only's inner iterations at CFL 2–4 on 32³, because every arm fails at CFL 3–4. What
X does show is narrower: at CFL 2 on 32³ it uses 2.8× fewer inner iterations per pass than heat-only (22 vs 62) and
2.8× fewer f (2043 vs 5797). That is recorded as a partial result, not as a proposal.

### One-line verdicts (L-A2)

- **Per-mode mean-state inverse:** the best preconditioner up to CFL 2 (at 0.03–0.04× heat-only's cost per
  application), but no ceiling gain past CFL 2. At CFL 3 it is stopped by the frozen chord (16³) or by the velocity
  the mean state lacks (32³).
- **L-A3 hybrid:** halves X's inner iterations, costs more f; same ceiling.
- **Boosted product:** stopped (gradient defect at Taylor–Green amplitude).
- **Heat-only at CFL 3, 32³:** converges with 261 iterations; the cap of 100 is what fails, not the method.

## Clean-up ledger (L-A2 §0 rule; list written BEFORE any deletion)

Free disk / RAM before: C: 728 GB free of 952 GB; RAM 1.2 GB free of 15.5 GB (L1 and this study running).

Already done (17:55, under the coordinator's earlier relay): the per-eigenvalue dumps ('eig': every eigenvalue of
every preconditioned operator; 'per_mode': per-mode symbol eigenvalues) were stripped from the 100 L-A5 cells in
`results/A5/cells/`. The stats, band tables, extremes and GCRO records that the report tables cite are kept. The
band-located plots were rendered from those dumps before the strip and are kept, but they cannot be re-rendered
without rerunning the cells.

To be deleted now:
1. `results/A5/cells_v1band/`: 100 JSON, 17 MB. These are L-A5 cells banded by the superseded spec-v1 |k| bands. No
   table references them; their spectra and GCRO numbers are identical to the v2 cells.
2. `results/A1/states/TGV_16_ks8_t1.2.npz`: 165 kB. It duplicates E29's `results/states/TGV_16_ks8_t1.2.npz`
   (bitwise identical, max relative difference 0). E29's copy stays as the one copy; L-A1 reads it read-only.
3. `results/A1/jxf_scratch/`: an empty scratch directory.

Kept: the 32³ κ×4 state (the only copy), both state info JSONs, every log, every cell referenced by a table, the code,
the specs and the quarantined spec v1.

### L-A1 clean-up (list written before deleting)

Free disk / RAM before: C: 723 GB free; RAM 3.0 GB free.

To delete:
1. `quarantine/A1_zerovel_dtvariant/`: 2 JSON. These are the zero-velocity cells run with their own Δt (superseded
   by the same-Δt cells; not referenced by any table).
2. `results/A1/jxf_scratch/`: an empty JAX-Fluids scratch directory.

Kept:
- every Arnoldi cell (m = 60, 100 and 140; all are in tables_A1.md) and both symbol files;
- the 32³ κ×4 state (the only copy; the 16³ state is read from E29's single copy);
- all logs, the code, and the specs with their quarantined superseded versions.

No intermediate Arnoldi bases were ever written to disk; they were held in memory and discarded.
Free disk / RAM after: C: 723 GB free (2 small JSON removed); RAM 3.0 GB free.

---

## Clean-up 2026-10-13 (freeze lifted by Sanaa)

Inventory of experiments/LA_acoustic_diagnostics/: 15 MB total, 265 tracked files. Only 2 arrays remain (results/A1/states/TGV_32_ks4_t1.2.npz 1.31 MB and results/A2/ref/TGV_32_ks4_1.7668920614.npz 1.31 MB), both reference states and kept. All other files are result JSONs, tables, plots referenced by the report, code, specs, quarantine specs (tracked).
Deletion list: EMPTY. Bulk was already removed in the earlier ledgers (L-A5 eigen dumps, L-A1/L-A2 clean-ups). Bytes deleted: 0. Free disk C: 722G before and after; free RAM 2.52 GB before and after.

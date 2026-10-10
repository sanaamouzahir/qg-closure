# E29 sections 2 onward — DRAFT (written by lane A1, 2026-10-09; Sanaa's text ended after section 1)

**Status: DRAFT. Sanaa may overrule any line.** It follows E29 section 0–1, E28 T1–T7 and the conventions of E26/E27:
Δt written M × Δt_RK3 (value) and as acoustic CFL (c_max + |u|_max)Δt/Δx; errors against RK3 at Δt_RK3/4 on the same f;
numbers in tables; one change per run, each in the ledger (LOG.md); failures are results; nothing posted; the base is never
edited by this study (it adds one object, the acoustic part of the preconditioner).

## 2. The object under test, as built (code/e29_ops.py, code/e29_step.py)

- **M⁻¹r** = k GMRES iterations on A_lin from a zero start, right-preconditioned (flexible, Z stored) by
  P⁻¹ = μ(B_P)⁻¹ M_heat⁻¹, heat factors first. The inner least squares uses the production norm weights.
- **A_lin** = E(x) − EW_{n+1}(x)B − EW_d(x)B(x + B); x = ΔtL (the exact heat JVP of the step); B = ΔtL_lin;
  L_lin = L_conv + L_visc frozen at u_n:
  - L_conv v = Σ_d [−D6_d(A_d v) + δ⁶_d(|A_d| v)/(60Δx)]. A_d is the Euler flux Jacobian of the cell state. |A_d| is the
    Roe matrix, applied as the quadratic in A_d that interpolates |λ| at u_d − c, u_d, u_d + c.
  - L_visc v = the JVP of the production viscous residual (CENTRAL4).
  - Check: on a uniform flowing state, ΔtL_lin = the linear part of ΔtJ to 5e-16 (JVP of the real f).
- **B_P** = ΔtL_ac. It is heat-consistent and at rest, with a 6th-order central ∇_D:
  - w = s/(1 + s), s = Δt|diag L_EE| (the frozen-κ production heat stencil);
  - α = w p/ρ, β = (1 − w)(γ − 1), η = (1 − w)h + w p/((γ − 1)ρ).
- **μ(B_P)⁻¹ by ONE complex solve** (ruled; verified in P1): μ(B_P)⁻¹r = Im[(B_P − a)⁻¹r]/(a₂ Im a).
  - (B_P − a)x = q is reduced to one complex scalar Helmholtz equation in π = αδρ + βδE:
    π − g²Σ_d[α D_d D_d π + β D_d(η D_d π)] = rhs, with g = Δt/a.
  - It is solved by COCG to τ_ac, conditioned by the FFT inverse at the mean coefficients, with a counted GMRES fallback.
- **Parameters**, never hard-coded:
  - E, P, W_k: a WeightSet (E28 e28_weights.py; env E28_WEIGHTS = the O1 lane's JSON).
  - μ(z) = 1 − W_{n+1}(0)z − W_d(0)z², with roots a, ā taken from the set.
  - k, τ_ac, the μ mode, the w mode (heat-consistent or adiabatic).

## 3. Choices this study makes before the ladder (laptop, then confirmed on one 128³ cell per family)

### 3.1 k (inner GMRES iterations on A_lin)

- Ladder k ∈ {1, 2, 3, 5}. k = 1 is the plain product μ(B_P)⁻¹M_heat⁻¹, since GCRO is scale-invariant.
- Run it on two cells per family: acoustic CFL 4 and 16 (Taylor–Green, weak heater).
- Chosen k = argmin over k of (measured wall s per step) among the k that keep outer passes ≤ the heat-only count at
  CFL 1.
- Tie-break: fewer raw f per step.
- Expectation from E28 T6 (break-even): k = 2 pays only if it cuts the outer inner-iteration count by about 3×.

### 3.2 τ_ac (COCG tolerance of the shifted scalar solve)

- Ladder τ_ac ∈ {1e-2, 1e-4, 1e-6, 1e-8} on the same cells.
- Default 1e-6, because E28 T1 showed that τ_ac must sit well below τ_in (1e-3 gave noisy outer counts and 1e-6
  reproduced the exact counts).
- Chosen τ_ac = the largest value whose outer counts equal the 1e-8 counts within ±1 on both cells.
- Measured with the production heat block (CG 1e-3).
- Caveat: that block is a nonlinear operator, so counts can scatter by ±3 for reasons unrelated to τ_ac (E28 T4,
  E29 P1). Every τ_ac comparison therefore also runs once with heat CG 1e-10 to separate the two effects.

### 3.3 Controls (one run each, then dropped)

- Reversed order (μ⁻¹ before the heat block).
- Adiabatic B_P (w = 0).
- k = 1 (product only).

## 4. The Δt ladder

- **Acoustic CFL ladder:** {1, 2, 4, 8, 12, 16, 24, 32}, plus the base heat-only arm at {0.5, 1, 2, 3} (its ceiling
  is ≈ 2).
- **Conversion to M:** M = CFL / CFL(Δt_RK3), where CFL(Δt_RK3) = (c + |u|)_max Δt_RK3/Δx at the case's start state.
  Both M and CFL are written in every row.
- **Indicative conversions** (to be recomputed from the stored states before submission):

| case | Δt_RK3 | CFL(Δt_RK3) | M at CFL 1 / 8 / 32 |
|---|---|---|---|
| Taylor–Green 128³ | 1.020e-4 | ≈ 0.018 | ≈ 55 / 440 / 1750 |
| Taylor–Green 64³ | 4.080e-4 | ≈ 0.036 | ≈ 28 / 220 / 880 |
| weak heater 128³ | 2.310e-5 | from the state | |
| strong heater 128³ | 2.802e-6 | from the state | |
| hot bump 64³ | 3.230e-8 (Δt_cond) | from the state | |

- **Upper bound:** the ladder stops at the case's own reliability ceiling. That is the largest Δt at which the
  heat-only scheme stays accurate, or the order ladder breaks (E27's ceilings: strong heater 450 h, weak heater 400 h,
  Taylor–Green 150 h). On the heaters, acoustic CFL 1 may already lie above those ceilings. In that case the acoustic
  factor is tested at the cells where the heat-only solve fails for acoustic reasons; the T1-type diagnosis classifies
  the failure.
- **Window:** 1 RK3 start interval (⌈M⌉ RK3 substeps, production convention) + 20 scheme steps.
  - End times (21Δt) nest on the doubling ladder, and CFL 12 and 24 add multiples of the CFL-4 step. One RK3 Δt_RK3/4
    reference per case, checkpointed at every cell end time, serves every cell.
  - Reference cost is the binding item for Taylor–Green 128³ at CFL 32 (end time ≈ 3.7). The proposal is to cap
    Taylor–Green 128³ at CFL 16 and read CFL 24/32 on 64³.

## 5. Per-case cells (scope of section 0; all with linear weights)

| case | Δx | arms |
|---|---|---|
| Taylor–Green 128³ | 1/128 | H at CFL 0.5/1/2/3; AC(k, τ_ac) at CFL 1–16 |
| Taylor–Green 64³ | 1/64 | H at CFL 0.5/1/2/3; AC at CFL 1–32 |
| weak heater 128³ | 1/128 | H; AC at CFL 1–16, up to the heat ceiling |
| strong heater 128³ | 1/128 | as weak heater |
| hot bump 64³ | 1/64 | H; AC (start from u_n, arm ii5g) |

- Answer checks use the deterministic-reduction mode at two cells per case: the heat-only ceiling, and the largest AC
  cell that passes.
- Answer check (user ruling 2026-10-06): ‖u_AC − u_base‖ ≤ 0.1 × the base's one-step error, lockstep from the same
  state, base = the heat-only arm with a tight solve (τ_in 1e-10) at the same Δt.

## 6. Pass criteria (per cell; a cell passes only if all hold)

1. **No failed guarded step** in the window. The stop clauses are E1 + guard ≤ 1e-3|G0|, 1e-6, the floor at 10×floor,
   and the band rescue. A FAIL_floor, cap_hit or nonfinite step fails the cell. An inner-cap pass is recorded and
   counted.
2. **Outer passes per step** ≤ 1.5 × the heat-only count at CFL 1 on the same case (median over the window), and
   **inner iterations per pass** flat: max ≤ 2 × its CFL-1 value up to the claimed ceiling.
3. **Error vs RK3 Δt_RK3/4** at the window end ≤ the target error of the case's cost-at-target-error table. Order kept:
   on consecutive ladder cells, err(2Δt)/err(Δt) ≥ 2^3.5 while the solve converges (or the E27 gate's order ladder
   reproduced where the cells overlap). The reference self-error is printed next to the smallest scheme error.
4. **Cost** (raw f per step and wall s per step, both measured) per unit simulated time is lower than the heat-only
   arm at its own ceiling, at equal or smaller error.

The **acoustic ceiling** of the case is the largest CFL that passes 1–3. The verdict line is cost at target error
against RK3 Δt_RK3 and the corrected split (E26 definitions, linear weights).

## 7. Cost accounting (every row)

- **Raw f:**
  - residuals: 2 per true G;
  - chord FD products: 2 per inner GMRES iteration;
  - start interval (3 per RK3 substep + 3), reported separately.
- **L applications** (exact heat JVP): in the chord, in G, and in A_lin, each listed separately.
- **L_lin applications:** conv + visc, counted.
- **Scalar S matvecs** of the shifted solve, FFT applies, COCG breakdowns.
- **Heat CG matvecs.**
- **Wall seconds** per component (perf_counter around synchronised device calls): predictor, G, chord products, heat
  block, μ⁻¹, A_lin, GCRO orthogonalisation.
- The t_f-normalised wall uses the same-run median f wall.
- RK3 cost = 3 f per Δt_RK3 step. The corrected split is as in E26.
- Per-step and per-unit-simulated-time totals are reported. Nothing is formula-counted when a measurement exists.

## 8. Determinism (answer checks and validation runs)

- XLA_FLAGS += `--xla_gpu_deterministic_ops=true` (plus `--xla_gpu_exclude_nondeterministic_ops=true` if the
  installed XLA accepts it; recorded).
- Validation: the same cell twice gives bitwise equal G0 and an equal stop history. Two runs of one cell per case are
  recorded.
- Production speed runs may leave the flag off. The study measures the flag's wall overhead once per case and reports
  it.

## 9. Gate and order of work

1. Laptop (now): P1 one-vs-two (done), operator unit tests (done), L_lin check (done), small-grid ladders
   (16³/32³ Taylor–Green and heater states advanced to the production restart times; κ also scaled by 128/N as a
   second arm, so that the heat/acoustic stiffness ratio matches 128³).
2. Cluster only after E27 GATE_STATUS = PASS (or a main-thread instruction):
   - smoke (one 64³ cell, H vs AC);
   - k / τ_ac confirmation at 128³;
   - the ladder per section 5;
   - answer checks per section 8.

## 10. Items needing Sanaa's ruling (collected)

- **R1. Heaters' item 3.**
  - The production heater configuration uses items (1, 3, 5). Item 3 drops the Δt²EW_d(J − L)J v term from the chord,
    which makes the heat-preconditioned inner factor μ₁(z) = 1 − (29/48)z (indefinite only through Im z, never
    through Re z²).
  - The spec's A, and μ(B_P), carry the W_d term.
  - Options: (a) the heater cells run with item 3 OFF, so that A and μ are as specified (E29 laptop default);
    (b) keep item 3 and use μ₁(B_P)⁻¹ = (I − (29/48)B_P)⁻¹, which is one real shifted solve.
  - Recommendation: (a) for the study, then (b) as a costed alternative.
- **R2. Floor band.** It lives in E25's e25_guard.py only; E26/E27 import e26_guard.py without it. E29 uses
  e25_guard (band ON, as ruled). The gated base must say which guard module it signs off.
- **R3. Route-2 weights (complex poles).** The 3D heat block has only real repeated-pole factors (e8_scheme.MHeat /
  e10_lev6). If O1 adopts Route 2, a 3D complex-shifted 6c heat block is needed. It is the same COCG kernel, which
  already accepts complex input (e6_core.Kernels.cg), plus a Re/Im split in the exact-L correction. That is base work,
  not E29 work.
- **R4. Taylor–Green 128³ reference cost** at CFL 24/32 (section 4): cap at CFL 16 on 128³ and read 24/32 on 64³?
- **R5. Determinism flag** in production speed runs (section 8).

# E27 (Sanaa's "E21") — order-4 recovery with linear weights: Part A outcome, Part B status

Tables: report/A3_tables.md (1D, every arm), report/A4_tables.md (3D). Log: LOG.md. Spec: spec/E27_spec.md.

## Part A outcome

The result does not sit cleanly in one row of the outcome table.

- **3D, the definitive check (Taylor–Green 128³, Δx = 1/128, linear weights, adopted configuration):** we tested exact φ-weights applied by Krylov. At 10× h_RK3 = 1.020e-3 the error at 400 h is 1.58e-10, against 2.75e-9 with the running weights. At 20× = 2.040e-3 it is 1.60e-9, against 1.48e-8. That is 17× and 9.3× smaller. The order from 10× to 20× goes from 2.43 to 3.34. An isolating arm used the running weights in the same unmultiplied Krylov form with the same solver path. It reproduced the running weights to 3 digits (2.748e-9 and 1.482e-8). So the gain comes from the weights, not from the form or the solver.
- **The exact weights still do not reach 3.8 (3.34).**
- **1D (entropy wave and heated pulse, N = 128, |x|max 2 to 600):** exact and running weights give the same errors, within 20 %, at every rung, with both the adopted and the tight solve. Pair orders fall from about 3.6 to about 1.4 as |x| grows, for both weight sets.
  - Freezing κ, or making the heat operator fully linear, lowers the errors and raises the order at small |x|.
  - At |x| = 150 the order is still about 1.8 to 1.9 for both sets.
  - This matches the scalar Prothero–Robinson model: even exact weights show a stiff-regime slope of 2 at fixed λ. Their error constant, though, is about Δt⁴/x², orders of magnitude below the running weights.
- **Reconciling 1D and 3D (still a hypothesis):** in 3D most of the gain comes in the first scheme steps (at 20×, after one step: 4.6e-9 running vs 9.6e-10 exact). After that the exact-weight error decays (10×: 4.3e-10 at 20 h, 1.6e-10 at 400 h). The 1D cases start from smooth analytic data. A stiff component in the 3D start state, which P/E damps only about 10× per step, would explain the difference. This is not proven.

Reading against the table:
- In 3D the weights are the main part of the floor (first row, partly).
- A remaining loss common to both weight sets (3.34 < 3.8 in 3D, falling order in 1D) belongs to the second and third rows. That covers the heat nonlinearity over the step with L frozen, and the stiff-regime order of the Hermite step itself.
- The E26 diagnostic, which uses the running weights: an FD ε ×10 gives an identical error. The tight 1e-10 solve fails at the first step at every M, because the FD floor sits above it. So neither the solve nor the FD slope is the 3D floor.

## Part B status (laptop)

- **Route 1 (repeated pole):** cannot reach 1e-3. The best joint sup error over x ∈ [−2000, 0] is 0.143, 0.091 and 0.070 for numerator degrees 4223, 4333 and 4443. P/E alone is at least 1.9e-2 for every γ, because the order condition fixes P.
- **Route 2 (2 complex pole pairs + 1 real pole):**
  - The P/E floor is 1.47e-4.
  - The joint sup error is 4.2e-3, 1.9e-3 and 1.24e-3 for degrees 4223, 4333 and 4443.
  - Every candidate keeps the x→0 values 29/48, 5/12, −1/48, −1/8 (so μ is unchanged).
  - Every candidate is stable on the option-B ρ-map extended to z_L = −2000 (max ρ = 1).
  - The Hermite interpolant is unchanged, so the e_est constant 7/1440 is unchanged.
- **The per-weight minimax objective does not carry over to step accuracy.** On the scalar Prothero–Robinson model the 4443 candidate is no better than the running weights at |x| ≥ 34, and it is worse at |x| = 2 (3.4e-6 vs 1.9e-8). Matching each weight to a relative 1e-3 is not what makes the exact weights accurate. What matters is the combination: the joint moment residuals R_m(x)/E, all four of which are identically zero for the exact set.
- **The B3 pass criterion cannot be met.** It asks for order ≥ 3.8 in the 1D ladder up to |x| = 600. Even the exact weights fail it in 1D.

## Stopped before B4 / Part C: rulings needed

1. **Pass criterion.** 1D cannot tell weight sets apart. A candidate can only be judged in 3D, for example the A4 cell with the candidate applied through the same Krylov rational-function path, compared against the exact and running arms.
2. **Design objective.** Minimise the joint moment residuals R_m/E (step defect) uniformly in x, instead of each weight's relative error.
3. **The remaining loss** (exact weights at 3.34): a Part B′-type study. The draft is spec/E27_PartBprime_spec_DRAFT.md.
4. **Part C** (GPU) needs a chosen set. Sanaa's 2026-10-09 Part C additions are recorded in the spec addendum: the hot-bump cell set, the floor tolerance band and BAND_VALIDATION_TODO.

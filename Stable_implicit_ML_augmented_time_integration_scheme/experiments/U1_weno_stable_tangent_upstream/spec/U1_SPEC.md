# U1: WENO5-Z stable tangent — checks before contributing it upstream, then the issue draft

A separate task from E6; it must not delay E6.

Conventions:
- double precision unless a step says otherwise;
- numbers only;
- failures are results.

**Do not post anything publicly.** Do not open the issue, open a pull request, push a branch or comment on their repository. The deliverable is a report plus a draft issue text, for Sanaa's approval.

## 0. Background (what we found, for reference)

- **Symptom (E2).**
  - A GMRES solve with the full Jacobian reported a residual of 10⁻¹³, while the recomputed residual was 10⁻⁴ to 10⁻³.
  - The JVP of f was not linear in its direction. The additivity error ‖J(v+w) − Jv − Jw‖/‖Jv + Jw‖ was 1.4×10⁻² on the heater and 7.7×10⁻³ on the early blast.
- **Location.**
  - Only the WENO5-Z reconstruction (linearity error 1.6×10⁻²).
  - In flat cells: 20–23% of cells on the heater, 6% on the early blast.
- **Mechanism.**
  - In a flat stencil, β_k ≈ 10⁻²⁸, so dω_k ≈ 10¹³.
  - The stock derivative forms Σ dω_k p_k: three terms of about 10¹³ that cancel to order 1. This is catastrophic cancellation.
  - The leftover is rounding noise and is not linear in the direction.
- **Fix (our wrapper's custom JVP rule).**
  - Write û = p₁ + ω₀(p₀ − p₁) + ω₂(p₂ − p₁), using Σω = 1.
  - Then dû = Σ ω_k dp_k + dω₀(p₀ − p₁) + dω₂(p₂ − p₁).
  - The two differences are formed directly from the cells:
    - p₀ − p₁ = (u₀ − 3u₁ + 3u₂ − u₃)/3;
    - p₂ − p₁ = (u₁ − 3u₂ + 3u₃ − u₄)/6.
  - The primal is unchanged.
- **Our validation.**
  - Linearity: 3×10⁻¹⁴ on the heater, 2×10⁻¹⁵ on the blast, 4×10⁻¹⁶ on turbulence.
  - Agreement with the stock derivative off the defect: 10⁻¹⁶–10⁻¹¹.
  - Worst-cell error against 60-digit arithmetic: from 0.05–0.36 down to 5×10⁻⁶–3.5×10⁻².
- **Caveat.**
  - In perfectly flat stencils the WENO-Z derivative is intrinsically ill-conditioned: algebraically equal forms differ by 2×10⁻¹⁰–3.8×10⁻² per cell.
  - The fix restores linearity, not exactness.

## 1. Check upstream first (stop and report if a fix already exists)

1.1 In the JAX-Fluids GitHub repository (tumaer/JAXFLUIDS), record:
- the latest release;
- the current commit of the default branch;
- the commit we are pinned to;
- whether any other active branch touches reconstruction.

1.2 On the current default branch, search the reconstruction code for:
- any custom derivative rule (`custom_jvp`, `custom_vjp`);
- any reformulation of the weighted sum (for example a form p₁ + ω₀(p₀−p₁) + …);
- any change to ε or to the WENO-Z weight formula since our pinned commit.

Record the diff of their WENO5-Z class between our commit and the current one.

1.3 Search their open and closed issues and pull requests, and their discussions if enabled. Search terms: WENO derivative, JVP, gradient, NaN in gradient, differentiability, custom_jvp, linearity, implicit, Newton, adjoint.
- Record every related item: title, number, state and a one-line summary.

1.4 Read their contribution guidelines, issue templates, license, code style and test layout. Record what an issue and a pull request must contain.

1.5 **Decision point:**
- If the current default branch already fixes the defect, stop here and report.
- Otherwise continue on the **current default branch**, not our pinned commit.

## 2. Reproduce on their current code

2.1 **Standalone reproducer** (pure JAX, no JAX-Fluids import), one face:
- cells u = 0.4 + (2.0, −2.6, 0.4, −0.6, −0.5)×10⁻¹⁴;
- the WENO5-Z face value written as in their class (same ε, same τ, same d);
- random unit directions v and w with a fixed seed.

Report:
- the stock JVP, the stable JVP, and a 60-digit reference (mpmath);
- the additivity error J(v+w) − Jv − Jw;
- the homogeneity error J(3v) − 3Jv.

Expected: stock about 4×10⁻⁴ and 6×10⁻³; stable about 10⁻¹⁶.

2.2 **Same test through their own WENO5-Z class** (unpatched), on:
- a 1D line with a flat region next to a smooth bump;
- one 3D state of ours (the heater at 64³).

Report the additivity error and the fraction of faces affected.

2.3 **Show the solver-level consequence** with their code alone: one GMRES solve with I − γΔt J on the heater at 64³.
- Report GMRES's own residual estimate against the recomputed residual, with the stock rule and with the stable rule.

## 3. Port the rule into their class (local branch only)

3.1 Implement the stable tangent as a custom JVP rule on their WENO5-Z class itself. Keep the primal code path untouched. Keep the patch minimal and in their code style.

3.2 Write the tangent with linear operations only, so that JAX can transpose it for reverse mode. The sign(β₀ − β₂) factor from τ = |β₀ − β₂| enters as a fixed coefficient, which is still linear in the tangent.

## 4. Checks on the patched class

| # | check | pass |
|---|---|---|
| C1 | primal bitwise identical to stock, with and without jit, on the 1D line and the 3D state | identical bits |
| C2 | forward linearity: additivity and homogeneity on 1D and 3D, random directions (10 seeds) | ≤ 10⁻¹³ relative |
| C3 | agreement with the stock JVP on smooth, non-flat stencils | ≤ 10⁻¹³ relative |
| C4 | against 60-digit arithmetic on the reproducer face and on the 50 worst faces of the 3D state | report errors, stock and stable |
| C5 | central finite difference [f(u+εv) − f(u−εv)]/(2ε), ε ∈ {10⁻⁴, 10⁻⁵, 10⁻⁶} × max|u|/max|v|, on smooth regions | consistent to O(ε²) |
| C6 | reverse mode: `jax.vjp` and `jax.grad` run; dot-product test ⟨w, Jv⟩ = ⟨Jᵀw, v⟩ on 1D and 3D (10 seeds) | ≤ 10⁻¹³ relative |
| C7 | `jit`, `vmap`, and second-order use (`jax.jvp` of `jax.jvp`, `jax.hessian` on a scalar of the 1D line): runs, and report whether the result is finite | runs; report |
| C8 | single precision: C1, C2 and C6 in float32 (ε = 10⁻³⁰ is representable) | report |
| C9 | cost: fresh JVP and VJP time with stock vs stable rule, 64³ and 128³, warm-up excluded, 10 repeats | report ratio |
| C10 | their own test suite with the patch | all tests that pass on the unpatched branch still pass |
| C11 | one full-solver run of one of their example cases, patched vs unpatched, to the same end time | bitwise-identical output |

## 5. Scope: other reconstructions

5.1 List every reconstruction in their current code that normalises weights to sum to 1: WENO-JS (3, 5, 7, 9), the WENO-Z variants, TENO, WENO-CU6, and any others.

5.2 For each one, run the standalone flat-stencil test of Section 2.1, adapted to its stencil and weight formula. Report the stock additivity error. Do **not** write fixes for them; only report which are affected.

5.3 Also report whether reconstruction in characteristic variables (their option, if present) changes the picture. The eigenvector projection is linear, so the expected answer is no.

## 6. Optional (report if done; not required for the issue)

- **The remaining cancellation.** dω_k = (dα_k − ω_k dS)/S still contains a big − big. Measure its contribution to the 10⁻⁴ residual error in the reproducer, and test whether an alternative form reduces it. Report only.

## 7. The issue draft (prepare it; do not post)

Follow their issue template if one exists. Otherwise use the structure below.

- **Title:** short and factual, e.g. "WENO5-Z JVP is not linear in flat regions (catastrophic cancellation in the weight derivatives)".
- **Summary** (3 lines): what fails, where, and the impact. Impact: implicit solvers and Newton–Krylov, adjoints and jax.grad, and training through the solver all receive a Jacobian product that is not linear in v.
- **Environment:** JAX-Fluids commit and release, JAX and jaxlib versions, precision.
- **Minimal reproducer:** the standalone script from 2.1, a few lines with no dependencies beyond JAX and mpmath, plus its printed output.
- **Observed vs expected:** the additivity and homogeneity numbers (stock vs 10⁻¹⁶), and the GMRES estimated-vs-true residual from 2.3.
- **Root cause:** the mechanism in four lines (flat stencil, then β ≈ δ², then dω ≈ 1/δ, then Σ dω_k p_k cancels terms of size 10¹³).
- **Proposed fix:** the three formulas of Section 0, with the note that the primal is untouched and only the derivative is reordered.
- **Evidence:** the C1–C11 table (pass or fail with numbers), the C9 cost ratio, and the Section 5 list of affected reconstructions.
- **Caveat** stated plainly: in flat stencils the WENO-Z derivative is intrinsically ill-conditioned; the fix restores linearity, not exactness.
- **Offer:** a pull request with the rule on their WENO5-Z class plus unit tests (linearity, primal bitwise, dot-product test); other reconstructions in follow-ups if they want them.

Keep the tone neutral and factual: no claims about their code beyond the measured numbers.

## 8. Report to Sanaa

1. **Upstream status:** the Section 1 findings, including any existing related issue or fix, and the decision at 1.5.
2. **Reproduction:** the Section 2 numbers.
3. **Checks:** the C1–C11 table.
4. **Scope:** the Section 5 table, if done.
5. **Optional:** the Section 6 result, if done.
6. **The draft issue text,** ready to paste.
7. **The local branch:** its name and its diff summary, kept local and not pushed.
8. Every deviation from these instructions, and why.

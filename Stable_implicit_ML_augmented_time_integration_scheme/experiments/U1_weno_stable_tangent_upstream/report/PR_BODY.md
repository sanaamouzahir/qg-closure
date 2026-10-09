## Problem

In near-flat stencils, `jax.jvp` of the WENO5-Z cell-face value (`WENO5Z.reconstruct_xi`) is not linear in the tangent. Details and environment are in #32.

Reproducer (one face, double precision, eps = 1e-30): u = 0.4 + (2.0, −2.6, 0.4, −0.6, −0.5)·1e-14, with v and w random unit directions (seed 0).

| | J(v) | additivity \|J(v+w) − Jv − Jw\| / \|Jv + Jw\| |
|---|---|---|
| stock | 0.498046875 (a multiple of 2⁻¹⁰) | 5.1e-3 |
| this PR | 0.49784112425497573 | 7.3e-17 |
| 60-digit reference (same formula, same float inputs) | 0.4976282586028054633 | — |

Consequence for Newton–Krylov / implicit stepping: GMRES(30) on A = I − (3/8) h J, where J is the full RHS Jacobian (64³, HLLC, CHAR-PRIMITIVE), with a random right-hand side and tol 1e-12:

| h | rule | GMRES estimate at first stop | recomputed true residual |
|---|---|---|---|
| 1 × dt_CFL | stock | 1.1e-13 | 8.8e-5 (never converges) |
| 1 × dt_CFL | this PR | 1.1e-13 | 1.1e-13 (converged, 11 iterations) |
| 20 × dt_CFL | stock | 7.7e-11 | 1.8e-3 (never converges) |
| 20 × dt_CFL | this PR | 7.7e-11 | 7.7e-11 (6.9e-13 after 37 iterations) |

## Root cause

1. In a near-flat stencil the cell values differ by δ (here ~1e-14 relative), so β_k ~ δ² (still ≫ ε = 1e-30).
2. Then dω_k ~ 1/δ: |dω_k| reaches 1e10 to 6e13.
3. The stock tangent Σ_k (dω_k p_k + ω_k dp_k) adds terms of that size whose sum is O(1), because Σ_k dω_k = 0.
4. Rounding of those products (~1e13 × 1e-16) leaves an O(1e-3 to 1) error that depends on the rounding, so the result is not linear in v. This is not a NaN in double precision; in single precision the stock JVP is NaN on flat stencils.

A second cancellation of the same kind sits in the weight tangent itself: dω_k = (dα_k − ω_k Σ_j dα_j)/A with ω_k → 1. This happens for a flat stencil next to a jump, where α_k ~ 1/δ² and dα_k ~ 1/δ³.

## Fix

A `jax.custom_jvp` on the cell-face value. The primal is the unchanged stock formula; only the tangent is rewritten.

- Using Σ ω_k = 1: dû = dω₀ (p₀ − p₁) + dω₂ (p₂ − p₁) + Σ_k ω_k dp_k.
- The differences are formed directly from the cell values:
  - p₀ − p₁ = (u₀ − 3u₁ + 3u₂ − u₃)/3;
  - p₂ − p₁ = (u₁ − 3u₂ + 3u₃ − u₄)/6.
- The weight tangent uses 1 − ω_k = Σ_{j≠k} ω_j:
  dω_k = ((Σ_{j≠k} ω_j) dα_k − ω_k Σ_{j≠k} dα_j) / A, for k = 0, 2.
- dβ_k, dτ = sign(β₀ − β₂)(dβ₀ − dβ₂) and dα_k are written linearly in the tangent, so JAX transposes the rule and `jax.vjp` / `jax.grad` work.

## Evidence (double precision unless stated)

| check | result |
|---|---|
| primal vs stock | bitwise identical: 1D and 3D, eager and jit; full RHS (jit); 4 reconstruction-variable settings |
| linearity (additivity, homogeneity), 10 seeds | 1D ≤ 3e-16; 3D class and full RHS ≤ 3e-14 |
| step line (1.0 / 0.125 with 1e-14 noise in the flat parts), dot-product defect \|⟨w,Jv⟩ − ⟨Jᵀw,v⟩\| / (‖w‖‖Jv‖) | stock 6e-3; first version of the rule (only the p-difference rewrite, as described in #32) 2.7e-5 to 4.2e-5; this PR 4.7e-17 |
| step line, additivity | stock 7.9e-2; first version up to 5.4e-4; this PR 2.6e-16 |
| step line, jacfwd vs jacrev (max abs entry difference) | stock 0.34; first version 2.9e-3; this PR 7.8e-16 |
| against a 60-digit reference on smooth stencils | this PR 2–4e-15 (stock 3.3–4.6e-13) |
| dot-product test, flat and smooth lines | ≤ 7e-17 (stock: 0.26 in 1D, 0.18 in 3D on flat data) |
| Hessian symmetry (flat line) | 3e-15 (stock 0.30) |
| central finite differences, smooth line and direction | O(ε²) convergence |
| float32 | primal identical; the stock JVP is NaN on flat stencils, the rule's JVP is finite |
| cost (NVIDIA L40S, 64³ / 128³) | JVP time 0.84 / 0.87 × stock; VJP 0.96 / 0.98; primal 1.00 |

The 3D, full-RHS, GMRES, 60-digit, Hessian, float32 and cost numbers were measured with the first version of the rule. On smooth data the two versions agree to ≤ 3e-18, and the primal is the same code. The 1D, step-line and reproducer numbers are for this PR.

## Tests added

`tests/stencils/test_weno5z_jvp.py` (pytest, x64, self-contained; 14 tests). It checks:

- the primal is bitwise equal to a frozen copy of the stock reconstruction (eager and jit; flat, smooth and step lines);
- additivity and homogeneity ≤ 1e-13 on flat, smooth and step lines, over 10 seeds;
- the JVP matches the stock JVP to ≤ 1e-12 on a smooth sine;
- central finite differences converge as O(ε²) on a smooth line and direction;
- the dot-product test ⟨w, Jv⟩ = ⟨Jᵀw, v⟩ holds on flat, smooth and step lines;
- the JVP and gradient have no NaN or inf on flat, smooth and step lines.

The repository's `.gitignore` excludes `tests/`; the file was added with `git add -f`. Move or rename it as you prefer.

## Backward compatibility

- The primal is bitwise identical.
- Six examples were run to their end times, patched vs unpatched: Sod, shock–density interaction, Woodward, modified Sod, two-phase Sod (1D) and TGV 32³. All solution datasets are bitwise identical; only the `wall_clock/*` timing records differ.
- No API change apart from the new internal `WENO5Z.weno5z` method.
- Debug output (`omega`) is unchanged.

## Caveats and follow-ups

- In flat stencils the WENO-Z derivative itself is ill-conditioned. The rule restores linearity (and so transposability), not exactness. Most of its remaining error comes from forming second differences such as u₀ − 2u₁ + u₂ at the |u| scale. Forming them from first differences brings the rule to ~2e-15 of exact arithmetic; I can add that refinement if you want it.
- The same cancellation affects other reconstructions (stock additivity 3e-2 to 0.66 on a near-flat line): WENO3-Z, WENO3-Z-ADAP, WENO3-N, WENO3-FP, WENO3-NN-OPT1/2, WENO5-Z-ADAP, WENO6-CU, WENO6-CU-ADAP and WENO6-CUM1. These can follow in separate PRs.

Fixes #32

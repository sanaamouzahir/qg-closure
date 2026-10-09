## Summary

In near-flat stencils, the forward-mode derivative (JVP) of `WENO5Z.reconstruct_xi` is not linear in the tangent direction. Measured: J(v+w) differs from Jv + Jw by 0.2-26 % at a single face. In a 3D heater state, 2.1 % of the faces are affected.
Impact: every user that needs a Jacobian product of the solver RHS gets one that is not linear in v. This covers implicit time stepping and Newton-Krylov, adjoints and `jax.grad`, and training through the solver. Example: GMRES on I - γΔt J reports a residual of 1e-13 while the recomputed residual is 9e-5 to 2e-3.

## Environment

- JAX-Fluids: main at 819edcd2f496e1719d1f7db751d06b9fd9a1f3cc (latest release tag JAX-Fluids-v0.2.1).
- JAX: jax 0.11.2, jaxlib 0.11.2 (CPU on Windows/Python 3.12; CUDA 13 plugin 0.11.2 on NVIDIA L40S).
- Precision: double (`jax_enable_x64 = True`, spatial stencil eps = 1e-30). Single precision is reported separately below.

## Minimal reproducer

This script needs only JAX and mpmath. The face function is copied from `WENO5Z.reconstruct_xi` and `WENO5Base`.

```python
import numpy as np, jax, jax.numpy as jnp, mpmath as mp
jax.config.update("jax_enable_x64", True)

# One WENO5-Z face, written as in jaxfluids WENO5Z.reconstruct_xi (eps = 1e-30, d = (0.1, 0.6, 0.3))
D, EPS = (1/10, 6/10, 3/10), 1e-30
CR = ((1/3, -7/6, 11/6), (-1/6, 5/6, 1/3), (1/3, 5/6, -1/6))

def face(u, abs_=jnp.abs):
    u0, u1, u2, u3, u4 = (u[i] for i in range(5))
    b0 = 13/12*(u0 - 2*u1 + u2)**2 + 1/4*(u0 - 4*u1 + 3*u2)**2
    b1 = 13/12*(u1 - 2*u2 + u3)**2 + 1/4*(u1 - u3)**2
    b2 = 13/12*(u2 - 2*u3 + u4)**2 + 1/4*(3*u2 - 4*u3 + u4)**2
    tau = abs_(b0 - b2)
    a = [D[k]*(1 + tau/(b + EPS)) for k, b in enumerate((b0, b1, b2))]
    s = 1/(a[0] + a[1] + a[2])
    p = (CR[0][0]*u0 + CR[0][1]*u1 + CR[0][2]*u2, CR[1][0]*u1 + CR[1][1]*u2 + CR[1][2]*u3,
         CR[2][0]*u2 + CR[2][1]*u3 + CR[2][2]*u4)
    return a[0]*s*p[0] + a[1]*s*p[1] + a[2]*s*p[2]

u = jnp.asarray(0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5])*1e-14)   # a nearly flat stencil
rng = np.random.default_rng(0)
v, w = (jnp.asarray(x/np.linalg.norm(x)) for x in rng.standard_normal((2, 5)))
J = lambda t: float(jax.jvp(face, (u,), (t,))[1])
print("J(v) =", J(v), " J(w) =", J(w), " J(v+w) =", J(v + w), " J(3v) =", J(3*v))
print("additivity  |J(v+w)-Jv-Jw|/|Jv+Jw| =", abs(J(v + w) - J(v) - J(w))/abs(J(v) + J(w)))
print("homogeneity |J(3v)-3Jv|/|3Jv|      =", abs(J(3*v) - 3*J(v))/abs(3*J(v)))

# reference: derivative of the same formula at the same float inputs, 60 digits (central difference in mpmath)
mp.mp.dps = 60
uf = [mp.mpf(float(x)) for x in u]
def face_mp(t, vv):
    return face([uf[i] + t*mp.mpf(float(vv[i])) for i in range(5)], abs_=abs)
h = mp.mpf("1e-40")
print("60-digit J(v) =", mp.nstr((face_mp(h, v) - face_mp(-h, v))/(2*h), 17))
```

Output:

```
J(v) = 0.498046875  J(w) = 0.2626953125  J(v+w) = 0.7646484375  J(3v) = 1.4931640625
additivity  |J(v+w)-Jv-Jw|/|Jv+Jw| = 0.005134788189987163
homogeneity |J(3v)-3Jv|/|3Jv|      = 0.00065359477124183
60-digit J(v) = 0.49762825860280546
```

The stock values are multiples of 2^-10, and J(v) differs from the reference by 8.4e-4 (relative). With the proposed rule, J(v) = 0.49784112425497573 and the additivity error is 1.5e-16.

## Observed vs expected

| quantity | stock JVP | expected (and with the proposed rule) |
|---|---|---|
| additivity, the face above, 10 random direction pairs | 2.1e-3 to 2.6e-1 | 1e-16 (measured with the rule: ≤ 1.0e-14) |
| homogeneity J(3v) vs 3Jv, same | 0 to 3.9e-2 | 1e-16 (measured with the rule: ≤ 1.0e-15) |
| additivity of the `WENO5Z` class on a 3D state (64³, primitive variables, 10 seeds) | 1.4e-2 (2.1 % of faces affected) | ≤ 3.0e-14 with the rule |
| additivity of the full RHS (`space_solver.compute_rhs`, HLLC, CHAR-PRIMITIVE, 64³) | 9.7e-3 to 9.9e-3 | 2.4e-14 to 2.8e-14 with the rule |

GMRES(30) on A = I - (3/8) h J with the full RHS Jacobian, a random right-hand side and tol 1e-12. The 3D state is 64³.

| h | rule | GMRES estimate at its first stop | recomputed residual there | final (300 iterations) |
|---|---|---|---|---|
| 1 × dt_CFL | stock | 1.1e-13 | 8.8e-5 | 8.6e-5 (never converges) |
| 1 × dt_CFL | proposed | 1.1e-13 | 1.1e-13 | converged in 11 iterations |
| 20 × dt_CFL | stock | 7.7e-11 | 1.8e-3 | 1.8e-3 (never converges) |
| 20 × dt_CFL | proposed | 7.7e-11 | 7.7e-11 | 6.9e-13 after 37 iterations |

`jax.scipy.sparse.linalg.gmres` behaves the same on this operator: the true residual is 8.8e-5 and 1.8e-3 with the stock rule, against 2.9e-14 and 9.2e-13 with the proposed rule.

## Root cause

1. In a flat stencil the cell values differ by δ ≈ 1e-14 relative to the field value.
2. Then β_k ≈ δ² ≈ 1e-27, still well above eps = 1e-30 (β ≫ eps), so α_k ≈ d_k τ/β_k with τ = O(δ²) and dβ_k = O(δ).
3. So dω_k ≈ 1/δ: |dω_k| reaches 1e10 to 6e13 here. (This is not a NaN in double precision; in single precision the stock JVP gives NaN, see C8.)
4. The tangent Σ_k (dω_k p_k + ω_k dp_k) adds three terms of size 1e13 whose sum is O(1), because Σ dω_k = 0. Rounding of the three products, about 1e13 × 1e-16, is O(1e-3 to 1). It depends on the rounding of each evaluation, so the result is not linear in v. Negation is exact, J(-v) = -Jv, and repeated evaluation is bitwise reproducible.

## Proposed fix

The fix is a `jax.custom_jvp` rule on the WENO5-Z cell-face value. The primal is not touched; only the derivative is reordered. Use Σ ω_k = 1:

- û = p₁ + ω₀ (p₀ − p₁) + ω₂ (p₂ − p₁);
- dû = Σ_k ω_k dp_k + dω₀ (p₀ − p₁) + dω₂ (p₂ − p₁);
- form the two differences directly from the cells, with no large-minus-large step:
  - p₀ − p₁ = (u₀ − 3u₁ + 3u₂ − u₃)/3;
  - p₂ − p₁ = (u₁ − 3u₂ + 3u₃ − u₄)/6.

These identities hold exactly for `WENO5Base._cr`, checked with sympy. For j = 1 the class uses the mirrored stencil, and the local formulas are the same. In the rule, dβ_k, dτ = sign(β₀ − β₂)(dβ₀ − dβ₂) and dα_k are written linearly in the tangent. JAX can therefore transpose the rule, and `jax.vjp` and `jax.grad` work. The patch is 97 added and 5 removed lines in `weno5_z.py`.

## Evidence (patched class; local branch, double precision unless stated)

| # | check | result |
|---|---|---|
| C1 | primal bitwise vs stock | identical: 1D and 3D, eager and jit; full RHS (jit) identical; 4 reconstruction-variable settings identical |
| C2 | linearity, 10 seeds | 1D ≤ 2.2e-16; 3D ≤ 3.1e-14; full RHS ≤ 3.4e-14 |
| C3 | agreement with stock on smooth stencils | 2.5e-13 to 5.3e-13. Against a 60-digit reference the patched rule is 1.7e-15 to 3.5e-15 and the stock rule 3.3e-13 to 4.6e-13: the gap is the stock rule's own rounding |
| C4 | vs 60-digit reference | reproducer face: stock 3.5e-4 to 6.3e-2, patched 2.2e-5 to 2.2e-3. 50 worst 3D faces, error / max|Jv|: stock 0.13, patched 1.2e-2 |
| C5 | central finite differences (smooth direction) | 1.2e-9, 1.2e-11 at ε factors 1e-3, 1e-4 (O(ε²)); then the round-off floor (9e-12, 1e-10 at 1e-5, 1e-6) |
| C6 | reverse mode, ⟨w,Jv⟩ = ⟨Jᵀw,v⟩ | relative to ‖w‖‖Jv‖: ≤ 5.6e-17 (1D, 3D). Relative to ⟨w,Jv⟩: ≤ 1.2e-13. Stock: 0.26 (1D), 0.18 (3D) |
| C7 | jit, vmap, jvp∘jvp, hessian | all run and are finite. vmap vs loop JVP: patched 0.0, stock 1.6e-2. Hessian symmetry: patched 3.3e-15, stock 0.30 |
| C8 | float32 | primal identical. Stock JVP is NaN in flat stencils. Patched JVP is finite; its linearity is 1e-7 (1D) and 4e-3 (3D). Second order (hessian) is NaN for both rules on the flat line |
| C9 | cost (L40S, warm-up excluded, 10 repeats) | JVP time patched/stock 0.84 (64³), 0.87 (128³); VJP 0.96, 0.98; primal 1.00 |
| C10 | test suite | the repository has no tests (pytest collects 0) |
| C11 | examples to end time, patched vs unpatched | Sod, shock-density, Woodward, modified Sod, two-phase Sod (1D) and TGV 32³: all solution datasets bitwise identical; only the wall_clock/* timing records differ |

Other reconstructions, on a near-flat 1D line, stock code, additivity of the JVP:

- Affected, 3e-2 to 0.66: WENO3-Z, WENO3-Z-ADAP, WENO3-N, WENO3-FP, WENO3-NN-OPT1, WENO3-NN-OPT2, WENO5-Z-ADAP, WENO6-CU, WENO6-CU-ADAP, WENO6-CUM1.
- Small: WENO7-JS (2e-12) and WENO9-JS (6e-11).
- Not affected, about 1e-16: WENO1, WENO3-JS, WENO5-JS (and their ADAP variants), WENO6-CUM2, all TENO variants and all MUSCL limiters.
- Characteristic variables: the defect appears in all four reconstruction-variable settings. On the 3D state, CHAR-PRIMITIVE and CHAR-CONSERVATIVE give 2.3e-2, and PRIMITIVE and CONSERVATIVE give 5e-5. The rule fixes all four (≤ 7e-14).

## Caveat

In flat stencils the WENO-Z derivative itself is ill-conditioned. Two algebraically equal float forms of the same formula have exact derivatives that differ by 1e-5 to 2e-3 per face here. The rule restores linearity (and transposability), not exactness. Most of the rule's remaining error comes from computing u₀ − 2u₁ + u₂ at the |u| scale. If the second differences are formed from first differences instead, the rule matches exact arithmetic to 2e-15. I can include that refinement if you want it.

## Pull request

I am opening a pull request with the rule on `WENO5Z` and unit tests (primal bitwise, linearity, dot-product test). The other affected reconstructions can follow in separate PRs if you want them.

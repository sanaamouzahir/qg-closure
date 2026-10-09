# E2 finding: the stock JVP of the convective residual is not linear in the tangent (WENO5-Z cancellation)

Diagnosis 2026-09-25 (sub-agent 3; CPU jobs at 64^3; outputs in this folder: maps_*.json, stages_*.json,
jaxpr_*.json/.txt, remedy_*_cpu.json, modules_H1.json; code: code/diag_tangent.py, code/diag_linearity.py).
Coordinator decision 2026-09-26: the stable-tangent JVP is the default for every Jacobian-based measurement;
the stock rows stay as the comparison variant (jvp_rule = stock_jvp).

## Symptom
First seen as M6 am4 random-RHS GMRES (dev job 23959660, H1_64): Givens estimate 1e-13, true residual
8.7e-5 .. 1.8e-3. Direct check (diag job 23961685): for sets A, E, C the JVP J v (jax.jvp and jax.linearize
identical, rel 0.0) violates linearity.

add = ||J(v1+v2) - Jv1 - Jv2|| / (||Jv1|| + ||Jv2||);  hom(a) = ||J(a v)/a - Jv|| / ||Jv||

| state | sets | add (random v) | hom, a in 1e-6..1e2 | hom along f(u)/||f(u)|| |
|---|---|---|---|---|
| H1_64 | A, E (limiters on/off identical) | 1.4e-2 | 2.0e-2 | 4e-15 .. 1.6e-14 |
| H1_64 | C | 6.2e-3 | 8.7e-3 | 4e-15 |
| B1_64 | A, E, C | 7.7e-3 | 1.0e-2 .. 1.1e-2 | 1.2e-15 .. 2.1e-15 |
| T1_64 (no limiters) | A, E, C | 1.2e-12 .. 1.3e-12 | 1.7e-12 .. 2.3e-12 | 2e-14 .. 4e-14 |
| H1_64, B1_64 | G, V | 1.3e-16 .. 1.7e-16 | 1.9e-16 .. 2.5e-16 | - |

J(-v) = -Jv exactly; repeated evaluation bitwise; defect independent of a.
Defect cells (|defect| > 1e-6 max): H1 52,830 (limiters on) / 59,020 (off) = 20-23% of cells, radius from the
box centre 0.489 / 0.543 / 0.592 (min/median/max); B1 15,781 (6%), r = 0.185 / 0.243 / 0.290.
Stencil flatness there (median neighbour difference / field max): H1 rho 3e-12, E 1.7e-13; B1 rho 2e-14,
E 1e-15; elsewhere (H1) rho 6.7e-3.  v restricted to the defect region D (core dilated by 4) vs the rest:
H1 A 1.5e-2 vs 2.7e-11; B1 A 1.3e-2 vs 2.6e-16.

## Localization (each stage's own JVP, fed the true tangents; additivity defect, H1 A limiters on)
| stage | add |
|---|---|
| conservatives -> primitives | 6e-17 |
| halo update | 4e-17 |
| characteristic transform | 1.5e-16 |
| **WENO5-Z reconstruction** | **1.64e-2** (B1 9.5e-3; T1 1.1e-11) |
| characteristics -> physical | 1.2e-16 |
| interpolation limiter | 3.6e-17 |
| HLLC + Einfeldt signal speeds | 2.1e-16 |
| NASA flux limiter | 3.7e-17 |

JAX-Fluids 819edcd (read-only clone diag/jaxfluids_819edcd): no custom_jvp / custom_vjp / stop_gradient on the
flux path; jaxpr of jax.jvp(f) (set A): 0 custom calls, 0 cond, 0 while.  Tangent-dependency walk of the
linearized jaxpr: no product of two tangents, no tangent denominator, no predicate on a tangent, no nonlinear
primitive on a tangent.  E1's jet patches (e1_ad) are not loaded in the E2 process.
WENO5-Z form: beta_k (Jiang-Shu), tau = |beta_0 - beta_2|, alpha_k = d_k (1 + tau/(beta_k + eps)),
eps = 1e-30 (double precision), omega_k = alpha_k / sum alpha.

## Exact-arithmetic evidence (top-6 defect cells per state; fractions.Fraction evaluation of the same float
formula at the same inputs)
- stencil spread 1e-15 .. 3e-11 on values ~0.4; beta_k in [0, 1e-21], comparable to eps;
- max |d omega_k| 3e9 .. 1.9e14 against output tangents 0.1 .. 3.6 (ratio 2e10 .. 4.8e14; T1 3e3 .. 8e5);
- exact arithmetic: additivity defect 0; float64 stock formula: 2e-2 .. 0.56; error vs exact 2e-2 .. 0.36.
Mechanism: the stock tangent forms sum_k d omega_k p_k with sum_k d omega_k = 0 exactly; |d omega| ~ 1e14
times p ~ 0.4 leaves an O(1) rounding residue that depends on the rounding of each evaluation, hence the
additivity/homogeneity failures with exact oddness and bitwise repeats.

## Remedy adopted: stable-tangent WENO5-Z (code/e2_weno_tangent.py; flag build_residual(stable_tangent=True))
jax.custom_jvp on the residual's own WENO5Z instance (JAX-Fluids not modified); the primal calls the original
method unchanged; the tangent uses d omega_k = (d alpha_k - omega_k dS)/S and
dout = d omega_0 (p_0 - p_1) + d omega_2 (p_2 - p_1) + sum_k omega_k dp_k with p_0 - p_1 = (u_0 - u_3)/3 - (u_1 - u_2),
p_2 - p_1 = (u_1 - u_4)/6 - (u_2 - u_3)/2 taken from the stencil.
Diagnosis numbers (CPU): primal bitwise equal in all 10 set x limiter configurations; linearity H1 add 3.1e-14 (A)
/ 1.4e-14 (C), hom 4e-14 .. 5e-14; B1 add 1.7e-15; T1 3.6e-16.  Stable vs stock: outside D 2.8e-16 .. 5.3e-11
(random v), along f(u) 1.6e-15 .. 3.3e-14 everywhere, inside D 1.9e-2 .. 2.4e-2 (the stock error).
Per defect cell vs exact: stock 5e-2 .. 0.36 -> stable 5e-6 .. 3.5e-2.
Production gate: M0 pre-flight (code/m_stable.py; results/checks.json).

Alternatives measured: central FD J v (random v) 0.41 .. 0.63 rel-l2 vs the stable JVP at c = 1e-4 .. 1e-10
(FD additivity 0.11); along f(u) 1.6e-9 .. 5.4e-8.  Complex step not applicable (abs, sign, max, min, select_n in
the primal; float64 fixed by JAX-Fluids).

## Residual floor (caveat)
In near-flat stencils the derivative itself is determined only to 2e-10 .. 3.8e-2 per cell: the exact
derivatives of two algebraically equal float forms of WENO-Z differ by that much there (float coefficients
1/3, 7/6, ... do not sum exactly; rounding of the primal intermediates adds more).  The stable form fixes the
linearity of the JVP; it does not remove this intrinsic ill-definition of WENO-Z's derivative at flat states.

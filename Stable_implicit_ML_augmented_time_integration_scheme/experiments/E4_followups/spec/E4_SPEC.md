# E4: follow-up launches after the E2 / E3 / P3 weekend

User spec, 2026-09-28, verbatim. Coordinator decisions are in COORDINATOR_DECISIONS.md next to this file and override where they conflict.

Instructions for the agent team. Self-contained; read all of it before starting. Same conventions as E2 (`claude/E2_cost_inventory_instructions.md`): double precision everywhere, the same JAX-Fluids version and commit as E2, JAX-Fluids unmodified, one warm-up call then 10 timed calls, results written to disk as soon as measured, resumable driver, failures recorded as results, numbers only in the report. Reuse the E2 wrapper, states, stable tangent, GMRES and Arnoldi code. Same hardware for every timing as in E2.

Run the launches in the order L1 → L3 → L2 → L4 → L5 → L6 → L7, all unattended; report at the end, with an interim report after L3.

---

## Why (read this first)

E2 gave every building block. Assembling them for the heater state H1 at 128³ gives, per unit simulated time and relative to the explicit RK3 baseline: IMEX-RK4 about 2–6×, AM4 about 1–5×, and the sanaa_scheme (our scheme) about 13–80×. Nobody beats RK3 there. Two mechanisms are responsible, and each is a solver property, not a scheme property:

1. **The T4 operator is ill-conditioned.** Our solve matrix has T4(−hL) = I − hL + (hL)²/2 − (hL)³/6 + (hL)⁴/24 as its main block, with L the heat Jacobian. The eigenvalues of a polynomial in L are the polynomial of the eigenvalues of L (spectral mapping), and L's spectrum runs from 0 to −|λ_max|, so the condition number of T4(−hL) is about T4 evaluated at |z_L| = h|λ_max|: 3 at h = h_RK3, 87 at 5 h_RK3, 11,800 at 20 h_RK3. That is why E2 measured 10 / 57 / 1510 GMRES iterations at ×1 / ×5 / ×20, against 5 / 10 / 20 for the IMEX-RK4 stage operator I − ¼hL, whose condition number is only 1 + |z_L|/4.

   **The fix to measure (L1)**: T4(−hL) factorizes exactly into four first-order factors. Let x₁..x₄ be the roots of p(x) = 1 + x + x²/2 + x³/6 + x⁴/24 (equivalently x⁴ + 4x³ + 12x² + 24x + 24 = 0; sum of roots −4, product 24). Then p(x) = (1/24)Π(x − xᵢ), and since Π(−xᵢ) = 24,

   T4(−hL) = p(−hL) = Π_{i=1..4} (I − γᵢ hL), with γᵢ = −1/xᵢ.

   Numerically x = −0.27056 ± 2.50478i and −1.72944 ± 0.88897i, so γ = 0.04263 ± 0.39463i and 0.45737 ± 0.23510i (two conjugate pairs; check: the product of the four factors reproduces T4(−z) at z = 1.1, 5.49, 21.97 to round-off). Each factor I − γᵢhL is an IMEX-type shifted operator with condition number |1 + γᵢ|z_L|| ≤ 1 + 0.51|z_L|: at |z_L| = 22 that is 8.9 and 12.2, i.e. the same range as the IMEX-RK4 (6.5) and SBDF4 (11.6) operators, which E2 solved in 20–30 iterations. So T4⁻¹ should cost about four such solves (roughly 80–140 iterations of the heat operator) instead of 1,510.

2. **Our solve matrix applies the full convective Jacobian in every Krylov iteration** (one JVP of f = 125 ms = 2.9 t_f, against 2.4 ms for the heat JVP), because the linearized N sits inside the matrix. The number of iterations k on the actual matrix has never been measured; E2 only bracketed it with T4 alone and with the AM4/BDF4 full-Jacobian operators. **L3 measures k**, unpreconditioned and with the L1 factorization as a preconditioner.

3. **The comparators' conduction solves are overhead-bound**: the operator costs 2.4 ms but each GMRES(30) iteration costs 11–21 ms, of which 10.7 ms is orthogonalization (E2 M8). **L2 measures cheaper Krylov iterations.**

4. **The heater state has stiffness ratio 1073**, so the convective part of the spectrum is negligible there (z_N = 0.019 at 20 h_RK3). The cases where the convective part matters are those with ratio about 2–10 (E2's B2, and the low-ratio outputs of the P3 cases), and E2 has no counts on the P3 states. **L4 adds them.** L5 then assembles cost per unit time from data for every state, L6 records the norms needed for our scheme's accuracy limit, and L7 bridges E2 (heater Q10) and E3 (heater Q1).

---

## L1. T4 by four shifted solves

- **States and steps**: H1, H2, B1, B2 at 64³ and 128³; h = h_RK3 × {1, 2, 5, 10, 20}; RHS b = h·f(u) and a random unit vector, as in E2 M5.
- **What**: solve T4(−hJ_G)x = b as four successive solves, x = Π (I − γᵢhJ_G)⁻¹ b in the order γ₁, γ̄₁, γ₂, γ̄₂, each with GMRES(30) to relative residual 1e-12, complex arithmetic (J_G is real; the vectors are complex). Optional second variant: solve the conjugate pair as one real system of doubled size and report if it is faster.
- **Record per solve**: iterations for each factor, total J_G applications, wall time, peak memory, and the **true residual of the final x against T4(−hJ_G)x = b**, recomputed with the Horner form. Also the E2 direct-T4 count for the same row, copied for comparison.
- **Check first**: on one 64³ state, apply the four factors in sequence to a random vector (products, not solves) and compare with the Horner T4 product: relative difference must be at round-off.

## L2. Cheaper Krylov iterations on the conduction operators

- **Operators**: E2's (a) I − ¼hJ_G, (b) 25/12·I − hJ_G, and the four L1 factors.
- **States and steps**: H1 and B2 at 128³; h_RK3 × {5, 20}; RHS b = h·f(u).
- **Solvers**: GMRES with restart 5 and 10 (E2 used 30); BiCGStab; for each, tolerance 1e-8 and 1e-12.
- **Record**: iterations, matrix-vector products, wall time per solve and per matvec, true final residual, peak memory.
- **Why**: at 128³ the per-iteration overhead (10.7 ms at restart 30) is four times the operator; the comparators' cost per unit time is set by this, not by the physics.

## L3. GMRES on our solve matrix (top rung omitted)

- **The matrix**: A₀ v = T4(−hL) v − D (𝒥 v), with L = J_G (heat Jacobian at the state), 𝒥 = J_E (the stable-tangent Jacobian of convective + viscous terms, i.e. of f minus the heat term), and

  D = h [ (3/8) I − (5/18) hL + (13/144) (hL)² − (1/24) (hL)³ ].

  Derivation: D = h[I − ½dR₂ + (1/6)dR₃ − (1/24)dR₄] with dR₂ = (11/6)I + hL, dR₃ = 2I + (11/6)hL + (hL)², dR₄ = I + 2hL + (11/6)(hL)² + (hL)³, which are the level-(n+1) coefficients of the finite-difference rungs (weights 1, 11/6, 2, 1 for orders 0–3) times the Taylor factors 1/2, 1/6, 1/24. At L = 0 this gives A₀ = I − (3/8)h𝒥, the AM4 operator, as it must. The order of operations is: apply 𝒥 to v once, then the cubic in hL to the result; apply T4 to v by Horner. One iteration costs 1 JVP of J_E and 7 JVPs of J_G. The top rung's contribution to the matrix is omitted here (it needs the learned remainder).
- **States and steps**: H1 and B2 first (both grids), then H2, B1, then the L4 states; h_RK3 × {1, 2, 5, 10, 20}; RHS b = h·f(u) and random.
- **(i) Unpreconditioned**: GMRES(30) to 1e-12, cap 3000 iterations or 30 minutes.
- **(ii) Right-preconditioned**: A₀ M⁻¹ y = b with M = T4(−hL) applied through the four L1 solves at inner tolerance 1e-10; report outer iterations, total inner iterations, total J_G and J_E applications, wall, true residual of x = M⁻¹y. Also with inner tolerance 1e-6.
- **Record**: as in E2 M5/M6. The outer count of (ii) is the k of the cost model.
- **Check**: on one 64³ state with h→0 (h = 1e-3 h_RK3), A₀ ≈ I: GMRES must converge in 1–2 iterations; and at L = 0 (set the heat term to zero) the counts must reproduce E2's AM4 rows.

## L4. E2 counts on the P3 states

- **States**: TGV_k2, KH_k2, SLABp_k2, BLOBc_k1, at 64³ and 128³, each at two outputs: the output with the smallest stiffness ratio for t > 0, and the output with the largest max Mach. Record the E2 state table quantities (t, dx, h_RK3, rates, ratio, max Mach) for each.
- **Measurements**: E2's M4 (eigenvalues; z_L and z_N at the five step multiples), M5 (a, b, c), M6, and L1 and L3 above. Timings M1/M2 are not needed (same code paths as E2).
- **Why**: these are the candidate cases; only where the ratio is small does z_N reach values where the schemes' stability regions differ.

## L5. Cost per unit simulated time, assembled from data

- **CPU only.** From the E2 tables (and L1–L4 as they complete), for every state, grid and step multiple, assemble the wall time per unit simulated time of: RK3 (measured M9); SBDF4 (1 f(E) + 1 solve (b)); IMEX-RK4 (6 f(E) + 5 Newton stage solves as measured in M7, or its GMRES count × per-iteration cost where M7 is absent); AM4 and BDF4 (Newton iterations from M7 × M6 solve cost + 1 f per Newton iteration); sanaa_scheme (2 t_f + 1 JVP of f + 20 heat JVPs + predictor solve (b) + k iterations at [1 JVP of f + 7 heat JVPs + GMRES overhead], with k from L3(ii) when available, else the direct-T4 count as a lower bound; the learned remainder not costed).
- Write every formula and every input number next to each result; mark which inputs are measured and which are bounds. Report the ratio to RK3.
- **Why**: an assembly from data, independent of any hand calculation, is what goes to the advisor.

## L6. Norms for the accuracy limit of our scheme (E3 add-on)

- At E3's ladder times, for the heat-limited cases and populations E3 reports, record in E3's own norm: ‖u⁽⁵⁾‖, ‖u⁽⁴⁾‖, ‖L u⁽⁴⁾‖, ‖u⁽⁵⁾ − L u⁽⁴⁾‖ and ‖L⁵ u‖, with L = J_G at that state and u⁽ᵏ⁾ the AD time derivatives E3 already computes.
- **Why**: E3 gives accurate steps for BDF4 and AM4 from their error constants times ‖u⁽⁵⁾‖. Our scheme's leading error is a combination of the quantities above (its AM4 part is −19/720 h⁵ times the part of u⁽⁵⁾ that the top rung does not cancel, plus the truncation of the exponential at fourth order, which is an L⁵u term). With the norms recorded, the accurate step of our scheme can be computed the same way, without a new ladder.

## L7. Bridge between the two heater lanes

- E2 measured costs on Q10 (ratio 1073 at 128³); E3 measured accurate steps on Q1 (ratio 419). Run E2's M4, M5 (a, b, c), M6 and L1, L3 on Q1 at 64³ and 128³ at t = 0.6 and t = 1.1, so that L5 can be assembled for Q1 as well.

---

## Recording and report

- One results table per launch with the E2 column conventions, plus the new columns named above; statuses `ok`, `OOM`, `not_converged`, `wall_limit`.
- Report: (i) per state, the L1 factor counts next to the direct-T4 counts; (ii) L2 wall per solve by method; (iii) L3 outer/inner counts, (i) vs (ii); (iv) L4 state table and counts; (v) the L5 table with formulas; (vi) L6 norms; (vii) L7; (viii) every check; (ix) every deviation from these instructions and why. Numbers only; the assessment is done afterwards.

## What not to do

- No float32; no compilation in timed values; no modification of JAX-Fluids; no change to reconstruction, Riemann solver or limiter settings; no preconditioner other than the one specified in L3(ii); do not skip an entry silently.

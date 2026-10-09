# E5: cost of every part of the ML-free scheme, under every solver configuration

User spec, 2026-10-01, verbatim (sections 1-9). Section 10 was empty in the user's paste; its content below is a
coordinator addition (marked). Coordinator decisions in COORDINATOR_DECISIONS.md next to this file override where
they conflict.

Instructions for the agent team. Self-contained; read all of it before starting. Same conventions as E2 and E4: double precision everywhere, the same JAX-Fluids version and commit as E2, JAX-Fluids unmodified, every Jacobian applied as a fresh `jax.jvp` (E2 showed the stored linearisation is slower), one warm-up call then 10 timed calls, `block_until_ready` on every timed call, `t_f` measured in the same job as every cost it normalises, results written to disk as soon as measured, resumable driver, failures recorded as results, numbers only in the report. Reuse the E2 wrapper, the stable WENO tangent, the saved states, the Krylov and Arnoldi code, and the Part-B temperature-only (energy-row) heat operator.

Run everything unattended. Report at the end, with an interim report after Section 6.

---

## 1. Why

The scheme below is the ML-free reference of our time integrator: every operator exact, no learned part. Before any learned component is added, we want the cheapest possible configuration of everything else: predictor, residual evaluation, matrix–vector product, preconditioner, inner solver, outer solver, tolerances. Each of these has several options, and their costs interact (a better preconditioner costs more per iteration but needs fewer iterations). This study measures all of them on the same states, in the same jobs, in the same unit, so that the configuration can be chosen from data.

Unit of every cost: `t_f` = one evaluation of the full residual f on the same state, grid and limiter setting, measured in the same job.

## 2. The scheme (ML-free reference)

### 2.1 Split and notation

- u: the five conservative fields. f(u): the JAX-Fluids residual (all terms). G(u): the heat-conduction term alone.
- L := J_G(u_n), the Jacobian of G at the newest stored state, applied as a JVP of G at u_n. L is re-evaluated at every step; it is fixed only within a step.
- N(u) := f(u) − L u. N′(u)[v] := f′(u)[v] − L v (one full JVP of f plus one heat JVP).
- Stored at the start of a step: u_n, u_{n−1}, u_{n−2} and f_n, f_{n−1}, f_{n−2} with f_{n−i} = f(u_{n−i}). Step Δt.
- T₅(x) := 1 + x + x²/2 + x³/6 + x⁴/24 + x⁵/120 (the exponential truncated at fifth order).

### 2.2 Predictor and rungs

- Predictor: u^P = 3u_n − 3u_{n−1} + u_{n−2}. Then f^P = f(u^P).
- Rungs (finite differences at the new level, newest level u^P):
  - û⁽¹⁾ = [ (11/6)u^P − 3u_n + (3/2)u_{n−1} − (1/3)u_{n−2} ] / Δt
  - û⁽²⁾ = [ 2u^P − 5u_n + 4u_{n−1} − u_{n−2} ] / Δt²
  - û⁽⁴⁾ = [ f^P − 3f_n + 3f_{n−1} − f_{n−2} ] / Δt³  (the u-part of the third difference vanishes for this predictor)
- Top rung, ML-free: N̂⁽⁴⁾ = N′(u^P)[û⁽⁴⁾] + R, with R = 0 in every cost entry (Section 7.5 measures R exactly on a subset, for accuracy only).

### 2.3 The equation of one step

Unknown δ = u_{n+1} − u^P. One linear system A δ = r, then u_{n+1} = u^P + δ, then f(u_{n+1}) is evaluated and stored.

Matrix (applied to any vector v; g = N′(u^P)[v]):

A v = [ I − ΔtL + (Δt²/2)L² − (Δt³/6)L³ + (Δt⁴/24)L⁴ − (Δt⁵/120)L⁵ ] v
      − Δt [ (3/8)I − (97/360)ΔtL + (77/720)Δt²L² − (19/720)Δt³L³ + (1/120)Δt⁴L⁴ ] g

Right side:

r = u_n
  − [ I − ΔtL + (Δt²/2)L² − (Δt³/6)L³ + (Δt⁴/24)L⁴ − (Δt⁵/120)L⁵ ] u^P
  + Δt [ (3/8)I − (97/360)ΔtL + (77/720)Δt²L² − (19/720)Δt³L³ + (1/120)Δt⁴L⁴ ] N^P
  + Δt [ (19/24)I − (19/60)ΔtL + (1/12)Δt²L² − (1/40)Δt³L³ ] N_n
  + Δt [ −(5/24)I + (13/120)ΔtL − (7/240)Δt²L² + (1/80)Δt³L³ ] N_{n−1}
  + Δt [ (1/24)I − (1/45)ΔtL + (1/180)Δt²L² − (1/360)Δt³L³ ] N_{n−2}
  + Δt⁵ [ −(19/720)I + (1/288)ΔtL − (1/96)Δt²L² ] N̂⁽⁴⁾

with N^P = f^P − L u^P and N_{n−i} = f_{n−i} − L u_{n−i}.

Where the coefficients come from: backward Taylor expansion of u(t_n) about t_{n+1} through Δt⁵, the ladder u⁽ᵏ⁾ = L u⁽ᵏ⁻¹⁾ + N⁽ᵏ⁻¹⁾, the four-level backward-difference weights (1, 11/6, 2, 1 at the newest level), and the slot corrections (1/4, 11/12, 3/2)·N̂⁽⁴⁾ of the three finite differences. All coefficients were verified symbolically; Section 7.1 re-verifies them numerically.

### 2.4 Horner forms (the forms to implement)

Right side, 4 applications of L (N = f − Lu substituted; the L⁵ terms cancel):

r = w₀ + ΔtL ( w₁ + ΔtL ( w₂ + ΔtL ( w₃ + ΔtL w₄ ) ) )

- w₀ = −2u_n + 3u_{n−1} − u_{n−2} + Δt[ (3/8)f^P + (19/24)f_n − (5/24)f_{n−1} + (1/24)f_{n−2} ] − (19/720)Δt⁵ N̂⁽⁴⁾
- w₁ = (13/12)u_n − (5/3)u_{n−1} + (7/12)u_{n−2} − Δt[ (97/360)f^P + (19/60)f_n − (13/120)f_{n−1} + (1/45)f_{n−2} ] + (1/288)Δt⁵ N̂⁽⁴⁾
- w₂ = −(3/8)u_n + (7/12)u_{n−1} − (5/24)u_{n−2} + Δt[ (77/720)f^P + (1/12)f_n − (7/240)f_{n−1} + (1/180)f_{n−2} ] − (1/96)Δt⁵ N̂⁽⁴⁾
- w₃ = (23/240)u_n − (3/20)u_{n−1} + (13/240)u_{n−2} − Δt[ (19/720)f^P + (1/40)f_n − (1/80)f_{n−1} + (1/360)f_{n−2} ]
- w₄ = −(1/48)u_n + (1/30)u_{n−1} − (1/80)u_{n−2} + (1/120)Δt f^P

Matrix–vector product, 5 applications of L and one N′ (g = N′(u^P)[v] = f′(u^P)[v] − Lv):

A v = a₀ + ΔtL ( a₁ + ΔtL ( a₂ + ΔtL ( a₃ + ΔtL ( a₄ + ΔtL a₅ ) ) ) )

- a₀ = v − (3/8)Δt g,  a₁ = −v + (97/360)Δt g,  a₂ = v/2 − (77/720)Δt g,
- a₃ = −v/6 + (19/720)Δt g,  a₄ = v/24 − (1/120)Δt g,  a₅ = −v/120.

(In the ML-free reference g costs one full JVP plus one heat JVP; since L is exact here, the alternative grouping A v = [I − (5/8)ΔtL + (83/360)Δt²L² − (43/720)Δt³L³ + (11/720)Δt⁴L⁴] v − Δt[(3/8)I − (97/360)ΔtL + (77/720)Δt²L² − (19/720)Δt³L³ + (1/120)Δt⁴L⁴] f′(u^P)[v] needs 4 applications of L. Time both, Section 6.1.)

### 2.5 Preconditioners (candidates, all right preconditioners: solve A M⁻¹ y = r, then δ = M⁻¹ y)

The stiff block of A is T₅(−ΔtL), whose eigenvalues run from 1 to T₅(|z_L|) (≈ 5·10⁴ at 20× the explicit step). Every candidate approximates this block by a product of first- or second-order factors in L, each applied by an inner solve.

- M0: none.
- M1: exact factorisation into five first-order factors, M = Π_{i=1..5} (I − γ_i ΔtL), with γ_i = −1/x_i and x_i the roots of T₅: γ₁ = 0.45859, γ_{2,3} = 0.29507 ± 0.30301 i, γ_{4,5} = −0.02436 ± 0.31779 i. Complex arithmetic on the vectors; L is real. Order of application: γ₁ first, then the pairs. Check: the product of the five factors applied to a random vector must equal T₅(−ΔtL) applied by Horner, to round-off.
- M2: three real factors (the conjugate pairs merged): M = (I − 0.45859 ΔtL)(I − 0.59013 ΔtL + 0.17888 Δt²L²)(I + 0.04872 ΔtL − 0.10158 Δt²L²). Same check as M1.
- M3: one real factor repeated five times, M = (I − γ ΔtL)⁵, γ = 0.357 (chosen so that T₅(z)/(1+γz)⁵ stays within [0.48, 1.01] for 0 ≤ z ≤ 22). Sweep γ ∈ {0.30, 0.357, 0.40, 0.46}.
- M4: as M3, but each factor inverse replaced by a fixed Chebyshev polynomial in L of degree d ∈ {8, 16, 32} (no inner Krylov loop; the spectrum of (I − γΔtL) on heat modes lies in [1, 1 + γ|z_L|], with |z_L| from E2's M4).
- M5: one factor only, M = I − ΔtL (diagnostic: shows why five factors are needed).
- M6: Jacobi, M = diag(A) estimated by probing (diagnostic).

Inner solves (M1–M3, M5): each factor system (I − cΔtL) z = b, or the quadratic for M2, is solved on the energy row only: the mass and momentum components of z equal those of b because L acts only on the energy equation; the energy component solves

[ I − cΔt ∂_E G_E ] z_E = b_E + cΔt ( L[b_ρ, b_ρv, 0] )_E

with the Part-B temperature-only operator (unknown: the energy increment at fixed density and momentum). Solvers for it: CG (with and without Part B's diagonal preconditioner), GMRES(10), BiCGStab; for the complex factors of M1 use complex-symmetric CG (COCG) or GMRES in complex arithmetic — record which. Check: the energy-row solve and a five-field solve of the same factor must agree to round-off (Section 7.2).

### 2.6 Outer solver

Flexible GMRES (FGMRES) with restart m ∈ {10, 20, 30}; also plain GMRES(30) with inner tolerance 10⁻¹⁰ (to confirm FGMRES is not needed when the preconditioner is applied exactly), and BiCGStab. Stopping on the recomputed true residual ‖r − A δ‖/‖r‖, never on the solver's internal estimate (the Krylov study found JAX's incremental GMRES mis-estimates it).

## 3. Conventions and checks (mandatory, as in E2)

- Double precision; same commit; JAX-Fluids unmodified; limiters as in each lane.
- Timing: warm-up excluded; 10 timed calls; mean, standard deviation, minimum stored; `block_until_ready`.
- `t_f`, `t_L` (five-field heat JVP), `t_J` (full JVP), the energy-row operator application and the vector operations are re-measured in every job that produces a cost, and the cost is reported in `t_f` of that job.
- Every solve records the recomputed true residual; status `ok` only if it reached the requested tolerance.
- Failures (OOM, non-convergence, non-finite) are results with a status; never stop the run for one entry.

## 4. States, steps, histories

- States (the Part-B set plus turbulence), both grids 64³ and 128³ where they exist: strong heater (E2's H1, heater Q10 at t = 1.1), E3 heater (Q1 at t ≈ 0.6), baseline blast (B2 at t = 0.5), shear layer (KH), turbulence (T1; sound-limited, the case where the N′ block matters).
- Steps: Δt = h_RK3 × {1, 5, 10, 20}, with h_RK3 the JAX-Fluids step at that output; record z_L and z_N from E2's eigenvalues for each.
- History: the scheme needs three consecutive levels Δt apart. Build them by marching JAX-Fluids' own RK3 forward from the saved state: with m = Δt/h_RK3, take u_{n−2} := the saved state, u_{n−1} := after m RK3 steps, u_n := after 2m RK3 steps, and the reference for the step, u_ref := after 3m RK3 steps. Store f at each of the three levels. (RK3 at h_RK3 is far below the spatial error on these cases, E3.)
- Right side: the actual r of Section 2.4 built from that history, with R = 0.

## 5. Unit costs (U1–U6), every state and grid, every step multiple where the quantity depends on Δt

- U1: t_f; t_f of the explicit part; t_f of the heat term.
- U2: t_L (five-field heat JVP), t_J (full JVP, stable tangent), one application of the energy-row heat operator (Part B), one application of the energy-row diagonal preconditioner.
- U3: vector operations at both grids: axpy, dot, norm, 4-term and 7-term combinations; the predictor; all rungs together.
- U4: the right side r by Horner (Section 2.4) and, separately, term by term as written in Section 2.3 (12 applications of L): wall time of each and the norm of their difference (must be at round-off; this is also the check on the coefficients, Section 7.1).
- U5: one matrix–vector product A v: Horner with 5 applications of L and one N′; the 4-application grouping of Section 2.4; and term by term. Wall time and differences.
- U6: one application of M⁻¹ for each candidate M0–M6 at each inner tolerance of Section 6.2 (wall time, inner iterations per factor, energy-row operator applications), plus the product check of Section 2.5 for M1 and M2.

## 6. Solver configuration matrix (C1–C5)

For every state, grid and step multiple, solve the actual step system A δ = r and record everything in Section 8.

- C1 (preconditioner): M0, M1, M2, M3 (γ sweep), M4 (d sweep), M5, M6, with inner solver CG + diagonal preconditioner on the energy row at inner tolerance 10⁻⁶, outer FGMRES(20) to outer tolerance 10⁻⁸.
- C2 (inner solver and tolerance), with the best two preconditioners of C1 per state: inner solver ∈ {CG, CG + diagonal, GMRES(10), BiCGStab} × inner tolerance ∈ {10⁻², 10⁻³, 10⁻⁴, 10⁻⁶, 10⁻¹⁰} × warm start of each factor solve from the previous outer iteration's solution {on, off}.
- C3 (outer solver and tolerance), with the best inner setting of C2: outer ∈ {FGMRES(10), FGMRES(20), FGMRES(30), GMRES(30) with inner 10⁻¹⁰, BiCGStab} × outer tolerance ∈ {10⁻⁴, 10⁻⁶, 10⁻⁸, 10⁻¹⁰, 10⁻¹²}.
- C4 (diagnostic lower bound): the same as C3's best, with the N′ term removed from A (matrix = T₅(−ΔtL) only, right side unchanged). This is not a scheme candidate; it isolates the cost of the heat block from the cost of the N′ coupling, and gives the minimum k any preconditioner of the heat block can reach.
- C5 (predictor variants), with C3's best solver: u^P ∈ {3-level extrapolation (the reference), 4-level extrapolation 4u_n − 6u_{n−1} + 4u_{n−2} − u_{n−3} (needs a fourth level: march one more block of m RK3 steps), SBDF4 predictor (25/12·I − ΔtL) u^P = 4u_n − 3u_{n−1} + (4/3)u_{n−2} − (1/4)u_{n−3} + Δt[4N_n − 6N_{n−1} + 4N_{n−2} − N_{n−3}], solved by CG on the energy row to 10⁻⁸}. For the 4-level and SBDF4 variants the rung û⁽³⁾ = (u^P − 3u_n + 3u_{n−1} − u_{n−2})/Δt³ no longer vanishes; include it (û⁽⁴⁾ = L û⁽³⁾ + N⁽³⁾_FD with N⁽³⁾_FD = (N^P − 3N_n + 3N_{n−1} − N_{n−2})/Δt³, one extra heat JVP), and expect the right-side Horner degree to stay 4. Record the predictor error ‖u^P − u_ref‖, the outer iteration count and the step error.

## 7. Scheme-level checks and accuracy (S1–S5)

- S1 (coefficients): on one 64³ state at 1×, the three evaluations of r (Horner, 4-application grouping where applicable, term by term) agree to 10⁻¹²; the same for A v; and at Δt → 0 (10⁻³ h_RK3) the step reduces to u_{n+1} ≈ u^P with ‖δ‖/‖u‖ at round-off.
- S2 (energy-row reduction): for one factor (I − cΔtL) z = b, the energy-row solve and the five-field solve agree to round-off; mass and momentum components of z equal those of b exactly.
- S3 (preconditioner products): M1 and M2 applied as products reproduce T₅(−ΔtL) by Horner to round-off on random vectors at 1×, 5×, 20×.
- S4 (step error): for every configuration of Section 6, ‖u_{n+1} − u_ref‖ (absolute RMS per field and relative to ‖u_ref‖), next to the solve's true residual, so that the outer tolerance can be set from the step error (the tolerance study found solve error ≤ 0.15 × tolerance; record the same constant here).
- S5 (remainder): on the E3 heater and the blast at 64³, 5× and 20×, compute R exactly by nested AD (E1 machinery; R = 3N″(u^P)[û⁽²⁾,û⁽²⁾] + 6N‴(u^P)[û⁽¹⁾,û⁽¹⁾,û⁽²⁾] + N⁗(u^P)[û⁽¹⁾,û⁽¹⁾,û⁽¹⁾,û⁽¹⁾]) and record its wall time and the step error with R exact against R = 0. This is the accuracy value and the cost of the part that the learned component will replace; it is not part of any cost line of Section 6.

## 8. Recording

One row per (configuration, state, grid, step multiple, repeat), with:

`state, grid, h_mult, z_L, z_N, predictor, precond, gamma_or_degree, inner_solver, inner_tol, warm_start, outer_solver, restart, outer_tol, k_outer, inner_iters_per_factor, n_f, n_heat_jvp, n_energy_row_ops, n_full_jvp, n_vector_ops, t_predictor, t_rhs, t_toprung, t_Minv_total, t_Av_total, t_bookkeeping, t_step, t_f_job, t_step_over_tf, true_residual, step_error_abs_E, step_error_rel, predictor_error, peak_mem_GB, status`

Also keep the per-iteration residual histories (outer and inner) in a JSON next to the CSV, and the environment file (versions, commit, dates).

## 9. Report

Numbers only; the assessment is done afterwards. Plain-English names for states and methods.

1. Unit-cost table per state and grid (U1–U3), in ms and in t_f.
2. Evaluation-form table (U4, U5): time of each form of r and of A v, and the agreement between forms.
3. Preconditioner table per state, grid and step (C1): for each M, outer iterations k, total inner iterations, time per M⁻¹ application, time per step in t_f, status.
4. Inner-solver table (C2) and outer-solver table (C3), same columns.
5. The diagnostic bound (C4) next to the corresponding C3 rows.
6. Predictor table (C5): predictor error, k, step error, time per step.
7. Accuracy table (S4): step error against outer tolerance for every configuration; the measured solve-error constant.
8. Remainder table (S5): cost and step-error change.
9. For every state, grid and step: the cheapest configuration whose step error is within a factor 1.1 of the best step error at that step, with its full cost breakdown by phase (predictor, right side, top rung, M⁻¹, A v, bookkeeping) in t_f, and its cost per unit simulated time against RK3 (t_step / m against one RK3 step in t_f).
10. Every check of Section 7, every entry that did not finish, every deviation from these instructions and why.

## 10. What not to do

(Empty in the user's paste. Coordinator addition, carried over from E4's list:)

- No float32.
- No compilation inside timed values.
- No modification of JAX-Fluids.
- No change to reconstruction, Riemann solver or limiter settings.
- No preconditioner beyond those specified (the Picard "-P" family of COORDINATOR_DECISIONS D3 is the one sanctioned addition).
- No entry skipped silently.

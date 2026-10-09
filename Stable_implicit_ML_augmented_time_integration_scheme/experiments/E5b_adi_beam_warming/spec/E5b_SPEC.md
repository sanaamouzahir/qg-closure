# E5b: ADI × Beam–Warming preconditioner, 20× step, all target cases

Amendment to E5 (`claude/E5_scheme_cost_study_instructions.md`). Same conventions: double precision, same JAX-Fluids commit, JAX-Fluids unmodified, fresh JVPs, warm-up excluded, 10 timed calls, `t_f` of the same job, true residual recomputed, failures recorded as results, resumable, numbers only. The scheme (E5 Section 2.1–2.4: predictor, rungs, top rung with R = 0, right side r and matrix product A·v by Horner) is unchanged.

Run unattended. Interim report after Section 4 on the first two cases.

## 1. Scope changes to E5

- Cases from now on: **clouds** (BLOBc_k1, shock into cold clouds), **Taylor–Green with conduction** (TGV_k2), **Kelvin–Helmholtz shear layer** (KH_k2, and E5's KH state), **blast waves** (E2's B1 at t = 0.02 and B2 at t = 0.5), **heaters** (H1 = heater Q10 at t = 1.1; Q1 = E3 heater at t ≈ 0.6). For each P3 case use the two outputs defined in E4-L4 (smallest stiffness ratio for t > 0; largest max Mach). Grids 64³ and 128³.
- **Drop turbulence (T1)** from all remaining stages; keep its recorded rows, marked out of scope.
- **Drop the Jacobi preconditioner (M6)** from C2 onward.
- Step: **Δt = 20 × h_RK3** first for every case; then 10×; 5× and 1× only after everything at 20× and 10× is done.
- All domains are periodic boxes: every line solve below is **cyclic**.

## 2. Build the new preconditioner M7 = ADI-heat × Beam–Warming-flow

Notation: L = J_G(u_n) (heat Jacobian), split by direction L = L_x + L_y + L_z, where L_d contains only the contributions of the face fluxes normal to direction d (the conduction term has no cross-derivative terms for scalar κ). A_d: Jacobian of a first-order upwind flux in direction d (convection + pressure), evaluated at u^P.

M7 = [ Π_{d=x,y,z} (I − (3/8) Δt A_d) ] · [ Π_{i=1..5} Π_{d=x,y,z} (I − γ_i Δt L_d) ]

Application of M7⁻¹ to a five-field vector v (in this order):
1. Heat part, energy row only: for each of the five heat factors, three cyclic line sweeps (x, y, z) solving (I − γ Δt L_d) z = b along every grid line. Variants for the five γ_i:
   - M7a: one real γ = 0.357 repeated five times (E5's M3 factor);
   - M7b: the three real factors of E5's M2 (each second-order factor split by direction the same way);
   - M7c: a single heat factor γ = 0.357 (one set of three sweeps; diagnostic).
2. Flow part, all five fields: three cyclic block-tridiagonal line sweeps (5×5 blocks) solving (I − (3/8)Δt A_d) z = b.
   - Flux for A_d: first-order Rusanov (local Lax–Friedrichs) as the default; first-order HLLC as a second variant (matches the code's Riemann solver).
3. Also run M7-heat-only (step 1 alone, no flow part) and M7-flow-only (step 2 alone), to separate the contributions.

Line systems:
- Heat lines: build the exact 1D operator of L_d along each line from the code's 4th-order conduction stencil (pentadiagonal, cyclic) — variant H4; and a 2nd-order stencil version (tridiagonal, cyclic) — variant H2.
- Factorize every line system once per step (batched banded LU, cyclic via Sherman–Morrison or a periodic banded solver); reuse the factors for every application in the step.
- Rebuild frequency: every step (default); also test rebuilding every 5 and every 20 steps along a short marched sequence (Section 5).

Checks before timing (all must pass, report each):
- P1: on one 64³ state, the directional pieces add up: L_x v + L_y v + L_z v = L v (five-field heat JVP) to round-off.
- P2: each line solve satisfies its own system to round-off (residual of (I − cΔt L_d) z − b).
- P3: the product of the three heat sweeps applied to a vector equals (I − cΔtL_x)(I − cΔtL_y)(I − cΔtL_z) applied as products, to round-off; report also ‖(product) − (I − cΔtL)‖ applied to a random vector, relative (the ADI splitting error), at 5×, 10×, 20×.
- P4: A_d of the first-order flux matches a finite-difference derivative of that flux to 10⁻⁷.

## 3. Unit costs (at every case and grid)

- Building the heat line coefficients; building the flow blocks A_d; factorizing all lines.
- One application of: heat part (per factor, per variant H4/H2), flow part (per flux variant), full M7⁻¹ (each of M7a, M7b, M7c).
- Re-measure t_f, five-field heat JVP, full JVP in the same job.

## 4. Step solves at 20× (then 10×)

For every case, grid, and the configurations below, solve the actual step system A δ = r (E5 Section 2.3) with right preconditioning, outer FGMRES, true-residual stopping:
- Preconditioners: M7a, M7b, M7c, M7-heat-only, M7-flow-only, each × {H4, H2} × {Rusanov, HLLC}; plus E5's best heat-only preconditioner (M2 or M3 with energy-row CG) as the reference.
- Outer: FGMRES restart {10, 20}; outer tolerance {10⁻⁴, 10⁻⁶, 10⁻⁸}.
- Record: outer iterations k, true residual, step error ‖u_{n+1} − u_ref‖ (E5 Section 4 history and reference), and the time split: predictor + f(u^P); top rung; r; preconditioner build; k × (M7⁻¹ + A·v + bookkeeping); final M7⁻¹; f(u_{n+1}). All in t_f of the same job.

## 5. Short marched sequence (rebuild frequency)

On H1, B2 and KH_k2 at 64³ and 20×: march 40 steps of the scheme with the best M7 configuration of Section 4, rebuilding the preconditioner every 1, 5, 20 steps. Record per step: k, time, step error against RK3 marched to the same times.

## 6. Report

Numbers only, plain-English case names.
1. Checks P1–P4.
2. Unit-cost table (Section 3).
3. Per case and grid at 20× (then 10×): k, step error and total cost per step in t_f for every preconditioner, with the time split; and the cost per unit simulated time against RK3 (cost per step / 20 against one RK3 step).
4. Rebuild-frequency table (Section 5).
5. Every unconverged entry, every deviation from these instructions and why.

## 7. What not to do

- No learned component; R = 0 throughout.
- No change to JAX-Fluids, its stencils, Riemann solver or limiters (the first-order flux is used only inside the preconditioner).
- No stopping on a solver's internal residual estimate.
- No conclusions in the report.

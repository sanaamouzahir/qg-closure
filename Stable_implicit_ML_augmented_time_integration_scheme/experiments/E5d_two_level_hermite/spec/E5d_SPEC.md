# E5d: new reference scheme (two stored levels, Hermite rungs, single real implicit factor)

Amendment to E5, E5b, E5c. From now on, this scheme replaces E5 Section 2 as the reference for every remaining run of E5b and E5c. Keep the previous scheme (E5 Section 2) as one comparison column at 20× on each case. All conventions of E5 are unchanged (double precision, same commit, JAX-Fluids unmodified, fresh JVPs, true residuals, t_f of the same job, failures recorded, numbers only).

## 1. What changed and why

1. **Two stored levels instead of three.** The oldest level u_{n−2}, f_{n−2} is no longer used. The predictor and the rungs use the two stored levels plus derivative information at the new level (Hermite instead of plain backward differences). Reason: fewer stored levels means fewer parasitic roots of the scheme (one instead of two).
2. **The implicit heat operator is one real factor repeated, (I − γΔtL)⁵, instead of T₅(−ΔtL).** It comes from the approximation e^x ≈ P(x)/(1 − γx)⁵ with a single real pole (restricted-denominator approximation, Nørsett 1974). With γ = 0.278053841136 and deg P = 4 it is accurate to order 5 (R(x) − eˣ = 5.3·10⁻⁴ x⁶ + …), |R(x)| ≤ 1 for all x ≤ 0, and R(x) → 0 as x → −∞ (stiff heat modes are damped). Each factor has condition 1 + γ|z_L| (2.5 at 5×, 7.1 at 20×), and the preconditioner for the heat block is now exact.

## 2. Notation

- Stored at the start of a step: u_n, u_{n−1}; f_n = f(u_n), f_{n−1} = f(u_{n−1}).
- L := J_G(u_n) (heat Jacobian at u_n), applied as fresh heat JVPs. N(u) := f(u) − Lu; N_n = f_n − Lu_n; N_{n−1} = f_{n−1} − Lu_{n−1}.
- γ = 0.278053841136.
- P(x) = 1 − 0.390269205682 x − 0.117129819975 x² + 0.0296970736031 x³ + 0.0114376747968 x⁴.
- (1 − γx)⁵ = Σ_{k=0..5} e_k x^k with e_k = C(5,k)(−γ)^k.
- Q(x) = 29/48 − (47/120)x + (11/80)x² − (1/24)x³ + (1/120)x⁴.
- (PQ)(x) = Σ_{k=0..8} q_k x^k with q = (0.604166666667, −0.627454311766, 0.219589505991, −0.0315108543226, 0.00376810801871, 0.00123175744329, −0.000640779615365, −0.000229094169839, 9.53139566396e-5).

## 3. One step

1. **Predictor** (Adams–Bashforth 2 on u′ = f): u^P = u_n + Δt( (3/2) f_n − (1/2) f_{n−1} ).
2. **New-level value**: f^P = f(u^P); N^P = f^P − L u^P.
3. **Slope of N at the new level**: g := f′(u^P)[f^P] (one full JVP); Ṅ = g − L f^P.
4. **Hermite rungs of N** (cubic through N^P, slope Ṅ at t_{n+1}, N_n, N_{n−1}):
   - N⁽²⁾_H = ( −(7/2)N^P + 4N_n − (1/2)N_{n−1} ) / Δt² + 3Ṅ/Δt
   - N⁽³⁾_H = ( −(9/2)N^P + 6N_n − (3/2)N_{n−1} ) / Δt³ + 3Ṅ/Δt²
   - errors: N⁽²⁾_H − N⁽²⁾ = −(1/6)Δt² N⁽⁴⁾ + …, N⁽³⁾_H − N⁽³⁾ = −(3/4)Δt N⁽⁴⁾ + …
5. **Rungs of u by the ladder**: û⁽¹⁾ = f^P; û⁽²⁾ = L f^P + Ṅ; û⁽³⁾ = L û⁽²⁾ + N⁽²⁾_H; û⁽⁴⁾ = L û⁽³⁾ + N⁽³⁾_H.
6. **Top rung** (ML-free: R = 0): N̂⁽⁴⁾ = f′(u^P)[û⁽⁴⁾] − L û⁽⁴⁾. Compute the two full JVPs g and f′(u^P)[û⁽⁴⁾] in one batched call where possible (û⁽⁴⁾ depends on g, so if batching is not possible, record both separately).
7. **Explicit part S** (one Horner pass in ΔtL, degree 4):
   S = Δt Q(ΔtL) N^P
     + Δt[ (5/12)I − (7/60)ΔtL + (1/30)Δt²L² ] N_n
     + Δt[ −(1/48)I + (1/120)ΔtL − (1/240)Δt²L² ] N_{n−1}
     + Δt²[ −(1/8)I + (1/15)ΔtL − (1/60)Δt²L² + (1/120)Δt³L³ ] Ṅ
     + Δt⁵[ (7/1440)I − (1/1440)ΔtL + (1/720)Δt²L² ] N̂⁽⁴⁾
   (derivation: backward Taylor of u to Δt⁵ with the ladder, the Hermite rungs of step 4 and their slot corrections N⁽²⁾ ≈ N⁽²⁾_H + (1/6)Δt²N̂⁽⁴⁾, N⁽³⁾ ≈ N⁽³⁾_H + (3/4)Δt N̂⁽⁴⁾; check at L = 0: u_{n+1} = u_n + Δt[(29/48)N_{n+1} + (5/12)N_n − (1/48)N_{n−1}] − (1/8)Δt²Ṅ_{n+1} + (7/1440)Δt⁵N⁽⁴⁾).
8. **Right side**: b = u_n + S; r = P(ΔtL) b − (I − γΔtL)⁵ u^P, as one Horner pass of degree 5 on the combinations p_k b − e_k u^P (p_k the coefficients of P, p_5 = 0).
9. **Solve** A δ = r with
   A v = (I − γΔtL)⁵ v − Δt P(ΔtL) Q(ΔtL) h,  h = f′(u^P)[v] − L v,
   applied as one Horner pass of degree 8 on a_k = e_k v − Δt q_k h (e_k = 0 for k > 5): 8 heat JVPs + 1 full JVP + 1 heat JVP (for h) per product.
   Preconditioner: M = (I − γΔtL)⁵ (exact heat block) — variants:
   - M8a: each factor by directional line solves (ADI as in E5b, cyclic, H4 and H2 stencils), times the Beam–Warming flow factor Π_d (I − c Δt A_d) with c = q_0 = 29/48 (Rusanov and HLLC).
   - M8b: same without the flow factor.
   - M8c: each factor by energy-row CG at inner tolerance 10⁻³ (E5 Section 2.5 reduction), with and without the flow factor.
   Outer: FGMRES restart 10 and 20; stopping rule of E5c (η·e_est with e_est = ‖Δt⁵[(7/1440)I − (1/1440)ΔtL + (1/720)Δt²L²] N̂⁽⁴⁾‖ after multiplication by P(ΔtL) — record both with and without the P factor); δ = Z y (E5c Change A).
10. **Update**: u_{n+1} = u^P + δ; f_{n+1} = f(u_{n+1}) (always evaluated); drop level n−1.

## 4. Checks (before any timing)

- C1: at L = 0 (heat term switched off) the step reduces to the two-step formula of step 7's check; verify on one 64³ state to round-off.
- C2: the Hermite rungs reproduce N⁽²⁾ and N⁽³⁾ of a test function N(t) = polynomial of degree ≤ 3 exactly, and show the error constants −1/6 and −3/4 on a degree-4 test function.
- C3: P(x)/(1 − γx)⁵ − eˣ = O(x⁶) numerically on scalars x ∈ {0.01, 0.02, 0.04}; and |P(x)/(1 − γx)⁵| ≤ 1 on x ∈ [−10⁴, 0].
- C4: r and A v by Horner agree with term-by-term evaluation to round-off (normalised by ‖u_n‖, as in E5's corrected S1).
- C5: Δt → 0 (10⁻³ h_RK3): δ at round-off.
- C6: the step error against the RK3-marched reference (E5 Section 4; the history now needs two levels only) decreases at order 4 or better over Δt = h_RK3 × {1, 2, 4} on one heater and one blast state at 64³.

## 5. Runs

- Cases, grids and step order as in E5b (clouds, TGV, KH, blasts, heaters; 20× first, then 10×; 64³ and 128³).
- Configurations: M8a, M8b, M8c × FGMRES restart {10, 20} × η ∈ {0.01, 0.1, 1}; plus the previous scheme with its best E5b configuration as the comparison column.
- Marched check (E5b Section 5 and E5c Section 2.4): H1, B2, KH_k2 at 64³ and 20×, 40 steps, with the best configuration.
- Record everything of E5 Section 8 plus: e_est, the batched-JVP time, and the number of heat JVPs actually applied per step.

## 6. Report

Numbers only: checks C1–C6; per case, grid, step: k, step error, cost per step in t_f with the full split (predictor + f^P; slope JVP; top rung; S; r; preconditioner build; k × (M⁻¹ + A·v + bookkeeping); f(u_{n+1})) and cost per unit simulated time against RK3; the comparison column; the marched check; every deviation.

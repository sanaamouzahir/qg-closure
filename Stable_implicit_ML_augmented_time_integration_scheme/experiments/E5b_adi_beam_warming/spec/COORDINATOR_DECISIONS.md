# E5b coordinator decisions (2026-10-02). These override E5b_SPEC.md where they conflict; each must be cited in the report.

B1. Order mismatch. The spec defines M7 = [Π_d (I − ⅜Δt A_d)]·[Π_i Π_d (I − γ_iΔt L_d)] = F·H, but lists the application as heat first, then flow, which realizes (H·F)⁻¹. Primary: implement the definition, M7⁻¹v = H⁻¹(F⁻¹v), i.e. flow sweeps first, then heat. Variant 'M7-HF' (heat first, as listed) on the first two cases only, to measure whether the order matters. Record both.

B2. A_d is the Jacobian, with respect to u at u^P, of the direction-d first-order RESIDUAL contribution −(F̂_{i+1/2} − F̂_{i−1/2})/Δx (convection + pressure), not of the flux itself; it is block-tridiagonal and cyclic along each d-line. P4 compares A_d·v against a central finite difference of that residual contribution.

B3. Rusanov: use the standard frozen-spectral-radius Jacobian (the local max wave speed held fixed at u^P); P4 is checked against the finite difference with the wave speed frozen as well. HLLC first-order: the AD Jacobian; P4 uses a per-cell tolerance that excludes cells where a wave-speed switch changes inside the finite-difference stencil (count them and report the count).

B4. M7b uses E5's CORRECTED M2 factors (E5 deviation 1: the second quadratic is I + 0.04872ΔtL + 0.10158Δt²L²). Each quadratic factor is split by direction as (I − aΔtL_d + bΔt²L_d²), which gives a 9-diagonal cyclic system for H4 and a 5-diagonal one for H2; the cross terms L_dL_e are dropped by construction, and P3 measures that error.

B5. Deduplicate: M7-heat-only does not depend on the flux variant, and M7-flow-only does not depend on the heat stencil; run each once per applicable axis.

B6. Heat lines on the energy row with the ρc_v·T-scaled unknown (E5 D4); density and momentum pass through, as in E5 §2.5. The heat line operator is the exact directional Newton Jacobian (P1 checks the sum against the five-field heat JVP).

B7. Ordering with the running E5 campaign (same GPU cap, same supervisor): finish E5 C1 at 20× (E5b needs E5's best heat-only reference from it), then E5b checks P1–P4, unit costs, and 20× step solves on the first two cases → interim report; then the rest of E5b at 20×, then E5b at 10×; then E5's C2–C5 at 20×, with E5's C2 candidate set extended to include the best M7 configuration; then 10×; then 5×/1× of both.

B8. Scope per the E5b spec §1: P3 cases use BOTH E4-L4 outputs (smallest stiffness ratio for t > 0 and largest max Mach) for BLOBc, TGV and KH. This extends E5 D11, which used only the 'r' output; it applies to E5's remaining stages too. TGV 128³ is subject to E5's VSTEP verification. B1, B2, H1, Q1a as in D11. T1 out; M6 out from C2 onward.

B9. Section 5 marching is the first multi-step use of the scheme: record any blow-up or non-finite state as a result, with the step at which it occurred; add a finiteness guard each step.

B10. Infrastructure and rules as in E5 D7 (L40S, chains, WSL socket, sha-checked LF deploys, POOL, no deletes, no commits, INCIDENT_LOG, lessons.yaml, stop on permission refusal).

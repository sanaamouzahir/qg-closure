# E6 coordinator decisions (2026-10-02) — override E6_SPEC.md where they conflict; cite each in the report

H1. True time derivatives of N for T3 (rungs and top rung). A 7-point centred difference of N(u_ref) at spacing Δt_RK3 amplifies round-off by about Δt_RK3^−k (k = 3 or 4; with Δt_RK3 ~ 1e-5, N⁽⁴⁾ would be round-off dominated). Primary truth: E3's nested-AD time derivatives (experiments/E3_step_size_resolution/code/e3_ad.py) of u_ref at t_{n+1}, giving N⁽²⁾, N⁽³⁾, N⁽⁴⁾ exactly. Secondary: the 7-point FD at spacing 4·Δt_RK3, with a round-off estimate ε_mach·‖N‖/h^k recorded next to it. On the blast (shock), AD through the limiters and WENO switches is not meaningful: record the count of switch cells and flag those rows as non-smooth.

H2. References. W2 uses RK3 at Δt_RK3/8, Richardson-corrected with p = 3 (as in E3 and E5d E3); otherwise it measures RK3's own error. Every step error in T1/T3 also records the RK3 reference's own error estimate (RK3 at h vs h/2 over the same span).

H3. W1 criterion is relative to ‖u_n‖ with a round-off floor of 10·ε_mach·Σ‖terms of F‖, as learned in E5 deviation 18 (cancellation in F).

H4. W3, added: reported, NOT part of the gate. Scalar linear stability of the new step on u′ = λ_L u + λ_N u (z_L real ≤ 0; z_N complex). Ingredients: the new weights, Ṅ^P from its formula, N̂⁽⁴⁾ with R = 0, the chord iteration converged. Show the stability regions in the z_N plane at z_L ∈ {0, −5.5, −11, −22}, with each case's (z_L, z_N) at 10×, 20× and 30× marked (from E2/E4/E5 eigenvalue data; power iteration where missing). Reason: E5d C7 found that the explicit parts alone (N_n, N_{n−1}, Ṅ^P) left a small stable window even at z_L = 0. The blast B2 (heat/acoustic ratio 2–3) at 10–30× has z_N of several units, so its stability may not depend on the weights fix. CPU only, runs with the gate.

H5. M_heat energy-row solves follow the spec literally: each factor (I − γΔtL_κ) is ONE linear CG solve with the frozen-κ operator L_κ (κ frozen at u_n; L_κ is linear within the step, so there is nothing to iterate — no Picard loop; "Picard" in older KB/E5 code names only labels this operator), the other rows pass through, no ρ/m coupling term. Record this, because M_heat is then an approximate inverse of E(ΔtL) for the exact L; FGMRES absorbs the difference. With T6's frozen-κ L it is exact up to the CG tolerance.

H6. The spec's "Section 4, P-diagnostics" does not exist. Read it as the §6 physical checks plus a dedicated blast-at-64³ step-1 diagnostic: record finiteness and the min ρ, p, T (with location) after each phase (u^P, f^P, Ṅ^P, rungs, top rung, F, G(u⁰), each δ) at 10×, 20× and 30×.

H7. Norms. The FD step ε and ε_v use the 2-norm over all cells with the five fields stacked. G, e_est and every reported error use the spec's §2.9 normalised RMS. Record both where useful.

H8. Approved infrastructure fixes, each validated and logged in docs/INCIDENT_LOG.md: (a) create the missing results/histories folder under the POOL symlink; (b) the status whitelist accepts every status the code emits (solve_failed, cap_hit, not_converged, nonfinite, …); (c) out-of-memory at 128³: a memory plan (FGMRES restart 10; V and Z on device only as needed; line-factor storage measured), checked by one 128³ smoke run per case before production; (d) reports and STATUS refreshed at the end of every group, not only at job end.

H9. Execution. E6 lives in experiments/E6_scheme_ml_free/ with its own plan, chains, keeper and STATUS.md. E6 supersedes the paused E5d/E5e/E5f production: E5's PAUSE_D19 file stays in place permanently, so E5 never resumes. Gate first (W0 and W1 gate; W2 and W3 reported). If the gate fails, record which check failed and queue nothing else. If it passes, queue T1 → T2 → T3 → T4 → T5 → T6 (T6 runs W0/W1 for its L first), detached and laptop-independent, with automatic planning, nothing blocking, results written as measured.

H10. Infrastructure and rules as in E5 D7 (L40S, chains with afterany, keeper with a POOL lock, WSL socket, sha-checked LF atomic deploys, POOL storage, no deletes, agents do not commit, INCIDENT_LOG, lessons.yaml, stop on any permission refusal).

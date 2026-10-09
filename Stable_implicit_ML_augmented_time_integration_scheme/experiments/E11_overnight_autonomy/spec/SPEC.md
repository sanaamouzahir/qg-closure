# E11: Overnight tests under the user's autonomy grant (2026-10-06 night)

The user is away until 2026-10-07 and granted full autonomy: "run every additional test based on the above results … cost, stability, bigger dt, show something we don't have".

The user's sequence still binds: stability first, then the cheap variant, then the fair comparison, then sound in L. Nothing here replaces the running jobs, which stay untouched:
- E8: decide2 and strong90;
- E9: Part A, the O arm and the floored arm, and Part E on the laptop;
- E10: A+B, lever 1, lever 3, and rerun step C.

"New scheme" = the implicit-slope scheme in the E8 production configuration: L = the exact heat Jacobian only, option-B weights, no top rung, exact-L predictor at τ_P = 1e-3, A frozen at u_n with two FD products, heat-only preconditioner, FGMRES(10), τ_in = 1e-3, S0 stop. Slope = FD (c = 1e-7) unless stated.

Rules:
- ORCD only via `wsl ssh orcdw`. Probe once; never retry a failed login.
- No JAX on the login node.
- Deploys are sha-checked and atomic, with LF endings and PROVENANCE.
- Submit one detached, self-resubmitting chain per track.
- No commits, delete nothing, no positivity clipping.
- Plain-English report with no case IDs, in report/E11_<track>.md.

---

## Track S: order of accuracy on a SMOOTH real problem

**Why.** RK3 itself is order ≈ 2 on the weak heater, because f is non-smooth in time (WENO-Z switching in flat regions; the limiters are inactive). So no method can show its order there. We still lack a real-code demonstration that the new scheme is 4th order.

**S1. Taylor–Green 128³ with κ₀/100.** This is non-stiff: max|ΔtL| at M = 8 should be ≈ 0.09. Report it.
- Δt = M·h_RK3 (the original case's h_RK3), M = 1, 2, 4, 8, end time t₀ + 64h.
- Runs:
  - RK3 alone, against Kahan RK3 at h/16;
  - the new scheme with the FD slope;
  - the new scheme with the exact (JVP) slope.

  The two new-scheme runs use the 1e-9 stop (cap 50), against the Richardson reference (h/8 vs h/4, Kahan) and also the h/16 reference.
- Also the one-step errors at each M from one state.
- Report slopes. Expected, if f is smooth here: RK3 ≈ 3, new scheme ≈ 4 (exact slope), with the FD slope possibly floored at small M.

**S2. The linear-weight reconstruction.** JAX-Fluids has a file upwind5.py with no registry entry. If it can be registered IN MEMORY (a wrapper or registry insertion at runtime, no solver file edited) as the cell-face reconstruction, rerun the weak-heater κ₀/100 order test with it:
- RK3 alone;
- the new scheme with the exact slope and the 1e-9 stop.

If the order comes back to about 3 for RK3 and about 4 for the new scheme, the WENO-Z weight switching is confirmed as the cause. If it cannot be done without editing solver files, report why and skip.

## Track D: how big a Δt the new scheme can take on the heat-dominated cases

**Why.** The heat axis is stable to z_L = −227 on the conduction bump, and the heaters are stable to 40×. The solver cap on the weak heater 128³ sits near M ≈ 2.8/0.0058 ≈ 480, and on the strong heater near 2.8/0.00093 ≈ 3000. Push toward those limits to find where accuracy, positivity or the solver gives out. This also tests the user's "run at bigger dt".

**D1. Weak heater 128³:** M = 60, 100, 200, 400. Run 30 steps each, or fewer so that each run's simulated time stays ≤ 1.5× the 200-step 20× march.

**D2. Strong heater 128³:** M = 200, 500, 1000, 2000, 30 steps each. Cap the simulated time the same way.

**D3. Hot conduction bump** (the E8b Addendum 2 state: background T = 0.3926, p = 6e-4, 64³): M = 200, 500, 1000, 3000, 30 steps each.

**Each run, the new scheme with the S0 stop:**
- error against the accumulated RK3 march at h_RK3, and the one-step error at step 1;
- passes, inner iterations, capped / stalled steps;
- min ρ, p, T and the first non-finite cell with its stage;
- cost per step in t_f against 3M (where t_f = one f evaluation);
- z_L and the largest |z_N| at that M.

**Report:** for each case, the largest M with all steps finite and converged, and error against M. Also the cost per unit simulated time against RK3.

---

## Follow-up rule for the coordinator

When any running job reports, the coordinator may launch follow-ups in the same spirit:
- if the deciding runs confirm the earlier scheme's growth: run the new scheme at larger M on those cases, up to the solver cap;
- if Part E finds a working sound-in-L option: run the 1D prototype, then the GPU pilot.

Each follow-up is recorded here as an addendum with its reason.

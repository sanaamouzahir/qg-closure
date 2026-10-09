# E6b coordinator decisions (override the spec where they conflict; cite in the report)

J1. Section 5 is truncated after "additionally, at every step:". COORDINATOR STAND-IN until the user completes it: record at every step, in addition to E6 §6: ‖u^P‖/‖u_n‖; ‖u^P − u_ref(t_{n+1})‖; min ρ, p, T of u^P with locations and the fraction of negative cells; whether f(u^P) is finite; the predictor CG iterations and final relative residual; the AB2 predictor computed from the same history, for comparison only (not used); and e_est with the new W_4.

J2. Gate scheduling. W3b and W0b are scalar and CPU-only: run them immediately (laptop or CPU Slurm job). W1b, W2b and P0 need a GPU: run them on ORCD's preemptable GPU partition, or on an L40S slot only when E6 does not hold both. Never cancel, requeue or slow E6 jobs.

J3. Production order. E6 keeps running untouched. E6b sections 4–5 start when E6's plan is exhausted (either the same chains extended with E6b's plan after E6's last group, or E6b chains with an afterany dependency on E6's final jobs). Order within E6b: S1 → T1 → A1 → T2 → T3 → P1 → T4 → T5 → T6. Detached, laptop- and agent-independent, with the same proof as E6 (a job boundary crossed with no agent).

J4. W3b(b) needs measured spectra for every case, multiple and grid. Where E2/E4/E6 have none (e.g. TGV 128³), compute them with the E2 M4 Arnoldi/power code (eigenvalues of L or L_κ, extreme Ritz values of J_E) as part of the gate. A case with missing spectra cannot pass silently: it is computed or the gate fails with the reason.

J5. P0 pass threshold (the spec gives none numerically): for SBDF2, ‖u^P‖/‖u_ref(t_{n+1})‖ ≤ 1.1 at every multiple and grid, and the ratio must not increase monotonically from 10× to 30× by more than 10%. Report the AB2 values next to it.

J6. The predictor uses L_κ as the linear 5-field operator L_κ v = [0, 0, 0, 0, K_κ(v_E/(ρ_n c_v))] (the E6 T6 frozen-L definition, E6 deviation 13), so that N̄ = f − L_κ u is an exact identity split. The ρ/m rows pass through, as in M_heat.

J7. W2b uses the same refined reference as E6 H2 (RK3 at Δt_RK3/8, Richardson p = 3) and reports the stall level next to the orders, because E6 W2 stalled at a round-off floor.

J8. Infrastructure and rules as in E6 H10 (= E5 D7). Supersede moves go into separate entries/ and histories/ folders with mv -n (the E6 incident rule).

J9. (2026-10-05, user ruling, relayed by the coordinator) Override the E6b gate FAIL (W3b(b) Taylor-Green 64^3 rho
    1.026/1.052/1.079 on a physically growing mode; P0 shocked blast 64^3 |u^P|/|u_ref| 1.035/1.291/1.652) for this
    subset only; the other E6b sections 4-5 stay unplanned.  Scheme = newest version: bounded weights, SBDF2
    heat-implicit predictor (L_kappa, energy-row Jacobi-CG, tau_P = 1e-6), constant top-rung weight (7/1440)/E; all
    else the E6 baseline (chord loop, true-f residual, FD products eps = 1e-7, FGMRES(10) tau_in = 1e-2, inner cap 100,
    M = M_heat(frozen-kappa CG, tau_CG = 1e-3) x M_flow(Rusanov lines, c = 29/48), delta = Z y, stop at
    min(0.1 e_est, 0.1 |G(u0)|) with >= 1 solve, outer cap 10, e_est = |dt^5 (7/1440) N4|).  Two L configurations, both
    in full: (a) L = exact heat Jacobian in step, A and G (frozen-kappa only in M_heat and the predictor);
    (b) L := L_kappa everywhere (E6 T6 definition).  Runs per configuration: R1 = 10-step marches, Taylor-Green
    (TGVr), heater t ~ 0.6 (Q1a), shocked blast t = 0.5 (B2), 64^3 and 128^3, 10x/20x/30x (blast 64^3 rows flagged
    'expected to fail on positivity', run anyway); R2 = 50-step marches at 20x on all three at 64^3 + 30x on the heater
    at 64^3; R3 = E6 T2 isolated costs incl. the predictor solve, with the sum check, on every R1 cell.  Per step: E6 §6
    + J1.  Order: SMK (128^3 memory smoke) -> R1 20x (all cases, both configs, both grids) -> R2 -> rest of R1 -> R3.
    Detached and agent-independent on ORCD as E6 (keeper, automatic planning, STATUS/report per group, boundary proof).
    J9 addition (user, 2026-10-05): isolate the predictor.  (c) = the E6 baseline EXACTLY (bounded weights incl. the OLD
    top-rung weight (EW_4)(dt L)/E, old e_est = |dt^5 (EW_4)(dt L) N4|, exact heat-Jacobian L, all E6 tolerances) with
    ONLY the predictor replaced by SBDF2 (L_kappa, Jacobi-CG, tau_P = 1e-6): on all R1 cells, R2 and R3.  (d) = (c)
    with L := L_kappa everywhere, only on the E6 T6 cells (64^3, 20x, three cases, 10 steps).  Order: SMK -> (c) R1 20x
    -> (c) R2 -> (d) -> (a),(b) R1 20x -> (a),(b) R2 -> rest of R1 (a, b, c) -> R3 (a, b, c).
    J9 addition 2 (user, 2026-10-05): second outer stopping rule S2 = 'rel1e-2': stop at the first k (>= 1 solve) with
    |G(u^{k+1})| <= 1e-2 |G(u^0)| (spec-2.9 norm), outer cap 10, all else unchanged; e_est still computed and recorded.
    Applied to (c), (d), (a), (b) on the same cells (R1, R2, R3; d on its T6 cells only, no R3).  Rows labelled
    stop_rule = 'eest' (min(0.1 e_est, 0.1 |G0|)) or 'rel1e-2' (cfg stop = rule | rel1e-2).  Order: SMK -> (c)-eest
    R1 20x + R2 -> (c)-rel1e-2 R1 20x + R2 -> (d) both rules -> (a),(b) both rules R1 20x + R2 -> remaining R1 -> R3.
    J9 addition 3 / final priority (user, 2026-10-05): ADD (e) = the E6 baseline exactly (bounded weights, old W_4, AB2
    predictor, exact heat-Jacobian L) and (f) = (e) with L := L_kappa, both under stop rule 'rel1e-2' ONLY (their e_est
    versions are E6 T1/T2/T6): (e) on R1, R2, R3; (f) on the E6 T6 cells (64^3, 20x, 10 steps) plus their R3 costs.
    (d) also gets R3 costs on its T6 cells.  PRIORITY, encoded in e6b_paths.plan(): TIER 1 = SBDF2-predictor configs
    (c), (d), (a), (b) with stop_rule 'eest'; TIER 2 = 'rel1e-2' for (c), (d), (a), (b), (e), (f).  Within a tier:
    R1 20x cells and R2 first, then the other R1 cells, then R3.  Tier 2 is planned only when every tier-1 entry is
    recorded (failures, nonfinite and driver-recorded crashes count as done).  The 128^3 memory smoke (J9SMK) precedes
    both tiers.
    J9 addition 4 (user, 2026-10-05): tier 2's stopping rule becomes 'rel2e-2' = stop at the first k (>= 1 solve) with
    |G(u^{k+1})| <= 2e-2 |G(u^0)|; it replaces 'rel1e-2' everywhere in tier 2 (configs c, d, a, b, e, f; same cells);
    tau_in stays 1e-2; nothing else changes.  Any rel1e-2 entry already recorded is kept, labelled superseded by J9-4,
    and not re-run (none existed when this was deployed: tier 2 had not started).
    J9 addition 5 (user, 2026-10-05): heat-only preconditioner arm.  Every J9 configuration (tier 1: a, b, c, d under
    'eest'; tier 2: a, b, c, d, e, f under 'rel2e-2') gets a twin with M = M_heat only ((1 - gamma dt L_kappa)^5, five
    energy-row Jacobi-CG solves, tau_CG = 1e-3, no flow factor); all else identical (inner cap 100, tau_in = 1e-2, same
    cells).  Rows labelled prec = 'heat' or 'heat x flow'.  Tiers kept; each twin is planned right after its heat x flow
    counterpart at the same priority level.

J10. (user, 2026-10-05) PAUSE the rest of the J9 queue (tier-1 remainder and all of tier 2).  Mechanism (as E5 D19):
     results/PAUSE_J10 exists -> e6b_paths.plan() emits no J9 group and counts none as blocked, so every chain and the
     keeper see no work and exit; running groups finish and record.  Unrun J9 groups are reported as paused_J10 (not
     failures) by e6b_paths.paused_j10() and in STATUS.md.  No other code change; no diagnosis or fix yet.

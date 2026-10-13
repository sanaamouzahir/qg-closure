# E31 Stage 0 — K family (shocked cloud, blast), both reconstruction arms — lane K

Spec: `spec/E31_spec.md` v2.2 (18:55) with rulings 1–11 (`spec/E31_rulings.md`); ORDERS v2 + Amendments 1–3. Generated sections below come from result entries only (`code/K/k_report.py`, `code/K/k_tables.py`); this head is written by lane K.

**Status: INTERIM.** WENO5-Z arm complete (references, comparators, ours). Linear arm: references and comparators complete; ours complete for cloud 1, 2, 5, 10×; cloud 20–100×, every blast cell, the converged-solve cells and the one-step cells of the linear arm are queued (chain e31_Kr on mit_preemptable, pending on Priority since 01:01 UTC after one preemption).

## Setting
- Cases: shocked cloud, largest Mach (state BLOBcm, t0 = 0.150037, Δt_RK3 = 1.4733e-4) and blast (state B2, t0 = 0.502068, Δt_RK3 = 4.3337e-3); 64³, Δx = 1/64; window 400 Δt_RK3; float64, no clipping, positivity limiters on, deterministic GPU reductions on every run (comparators included); L40S.
- Ours: Table 1, K settings (chord rebuilt every pass, 2 f per Krylov vector, τ_in 3e-3, guard c = 1e-2), pe_pfloor, interim ramp start, SBDF2 predictor in the ramp (ruling 9), e_est as coded (rulings 10–11); shared runner `code/e31_run.py`.
- Comparators: RK3 (counted f), corrected split (Strang, SDIRK2 conduction with κ re-evaluated per stage, CG 1e-10, RK3 flow substeps at acoustic CFL 0.9) — E26 code imported read-only through `code/K/k_comp.py`.

## How WENO5-Z is selected (finding)
The lane states' own JAX-Fluids setup is WENO5-Z (`WENO5Z`, α_k = d_k(1 + τ5/(β_k + ε)), exponent 1, ε = 1e-30). E26/E30 replaced it in memory by linear upwind-5 for every context (`e26_gpu._imports` → `LinState`), so every E30 K-family row was linear-weight. The switch used in E31 (`k_comp.weno5z_switch()`): restore `e6_state.State` to the stock class after `_imports`; each entry asserts the live stencil class, ε = 1e-30, limiters on, and f(u0) = stored lane f to 1e-12 (WENO5-Z arm) or the E26 linear checks (linear arm), and records `reconstruction`. Tables key on the stored field, never on the case key (E30 used the same keys for linear rows).

## Checks
- **References and oracle states:** RK3 h/4 to 400 per arm, states at every integer multiple of Δt_RK3 (h4_000000…h4_000400: 401/401 files in all four folders) → t0 and t0 + MΔt_RK3 for every rung, and t_s ± M.
- **Reference check per arm (at T):** cloud WENO5-Z p = 0.91 (e_ref 9.8e-9; p varies 0.9–1.6 along the window: RK3 runs below third order with WENO5-Z); cloud linear p = 3.00 (e_ref 2.9e-10); blast WENO5-Z p = 2.47 (e_ref 1.2e-7; h/8: p8 = 1.74, e(h/4) ≈ 1.8e-7, consistent within 1.5×); blast linear p = 0.17, h/8: p8 = 0.29 → **reference not converged, blast linear is robustness-only** (spec §3).
- **Identity with E30 (same f):** the linear-arm comparators reproduce E30's linear rows to the printed digits (cloud RK3 h 1.8297e-8, h/2 2.0341e-9, split 1× 6.667e-7; blast RK3 1.0761e-4).
- **f-count law:** held on every step and ramp step of every completed or failed cell (per-cell "f-law held/checked" column; the failed-step exceptions are the steps that stopped on non-finite).
- **+lim cells (blast WENO5-Z, 1/2/5/10×):** ‖G‖ per pass identical to the production cell on every step (path-neutral instrumentation; frozen-mode self-test bitwise).
- **§4.3(b) ramp-cell re-check:** no K cell flagged (first vs second Δt step: inner per pass and ‖G1‖/‖G0‖ within the thresholds; e_est windows uniform by construction, ruling 11).
- **§4.3 identity with the weekend cells:** not applicable — the weekend K cells (E30) used linear weights, the floor band and the RK3 start, all three differing from Table 1.

## Findings
1. **Ours with WENO5-Z completes no window on either case.** Every production rung fails before T: cloud 1× at step 32, 2× at step 4, 5× at step 41, 10× at step 23 (pass cap), 20× at step 7 (all `FAIL_floor_gt_1e-3`, Newton floor 1e-2 to 1.5e-1 ‖G0‖ above the K guard c = 1e-2), 50× non-finite at step 2, 75×/100× non-finite in the ramp; blast 1× at step 201, 2× and 5× at step 50 (floor), 10× non-finite at step 2, 20× non-finite in the ramp. The converged-solve cells fail at their first steps (cap 50). The same cells with linear weights complete (cloud 1–10× so far, E1 on every step, ‖G‖/‖G0‖ ≈ 1e-6 at acceptance). Recorded as a reconstruction finding (spec §1): the FD-chord Newton iteration on the WENO5-Z f stalls at a floor of order 1e-2 ‖G0‖, oscillating between two levels (cloud 10×: 0.0148 / 0.0105 for ten passes).
2. **Limiter log (blast WENO5-Z):** zero positivity-limiter flips (newly limited or released faces) on every Newton iterate of every step, failing steps included. The faces whose HLLC wave-speed / branch codes change between iterates number 6e3–1.4e5 per iterate and axis on the failing steps. So the floor is not a positivity-limiter cycle; it comes from non-smooth switching in the flux (WENO5-Z weights and the HLLC branch / wave-speed selection), which the FD chord cannot follow.
3. **RK3 ceilings:** cloud 2.5× (3× non-finite; at 2.5× the error jumps by 3–4 orders, 3.6e-4 WENO5-Z / 7.6e-4 linear, still below the 10 |u_ref| clause) in both arms; blast ≥ 3× (ladder ends at 3, lower bound) in both arms. Acoustic CFL at those ceilings 0.059 (cloud) and 0.33 (blast): heat-limited.
4. **Split ceilings:** set by its acoustic CFL 0.9: cloud ladder 20× (own largest step mean 36.4 Δt_RK3), blast 5× (own mean 10.5 Δt_RK3); second order in both arms (pair orders 2.0–2.2; blast WENO5-Z 3.0/2.3).
5. **Cloud linear, ours vs comparators (interim):** pair orders 1.92 (1→2, reference-limited at 1×), 2.64 (2→5), 3.81 (5→10). At the split's 1× error (6.7e-7) ours needs 761 f vs the split's 1200 (1234 with f_heat); RK3 at 1× (1.8e-8, 1200 f) is cheaper than ours at that error (1927 f by interpolation).
6. **One-step cells (WENO5-Z, from t_s = t0 + 100 Δt_RK3, oracle history):** ours completes the single step at every rung where the march fails (cloud 1–20×, blast 1–10×); its one-step error exceeds RK3's (M substeps) from 2× on (blast 5×: 1.9e-4 vs 9.8e-7) — consistent with acceptance at ‖G‖ ≤ 1e-2 ‖G0‖ on the K guard.

## Deviations and declared choices
- Non-divisor rungs (RK3 1.5×, 3×; split 75×): floor(400/M) steps, error at floor(400/M)·M (lanes S/DS/R); those cells are listed but not used in curves or pair orders at T.
- RK3 bisection rung (cloud 2.5×, both arms) per the admissible-Δt rule (bracket 2→3 > 1.25). Ours: no bisection on the WENO5-Z arm (the lowest rung fails; ceiling below 1×). Split: its ceiling is its own acoustic limit, measured by the own-largest-step run.
- Limiter log is per Newton iterate (each true residual), not per f call: E27's `o2_stall` instruments, which the runner exposes as `+lim`.
- Split cost reported as f, f_heat and f + r·f_heat with the measured r = t(f_heat)/t(f) (spec §3); the E26 f-equivalent including CG applications is shown beside it.
- TIGHT cells withdrawn (ruling 8); converged-solve cells `+conv` at 2, 5, 10 in both arms.

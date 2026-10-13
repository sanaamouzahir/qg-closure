# E31 Stage 0 — K family (shocked cloud, blast), both reconstruction arms — lane K

Spec: `spec/E31_spec.md` v2.2 (18:55), with rulings 1–11 in `spec/E31_rulings.md`, ORDERS v2 and Amendments 1–3. Lane K wrote this head. The sections after it are generated from result entries only, by `code/K/k_report.py` and `code/K/k_tables.py`. Each section covers one (case, reconstruction) pair and includes ladders, reference check, Tables A, B and C, and the one-step cells.

**Status: complete.** Recorded: 188 Stage-0 cells (incl. the bisection rung) — references, RK3 and split ladders, one-step comparators, and ours (production, converged solve, one-step, limiter log), on both arms. Cloud-linear bisection rung 62× (between 50× ok and 75× failed): completed, 5/5 steps at Δt after a 4-step ramp, E1 on every step, acoustic CFL 1.46 (job 25708114, mit_normal_gpu).

## Setting
- **Cases.** Both on a 64³ grid, Δx = 1/64, window 400 Δt_RK3.
  - Shocked cloud at its largest Mach: state BLOBcm, t0 = 0.150037, Δt_RK3 = 1.4733e-4.
  - Blast: state B2, t0 = 0.502068, Δt_RK3 = 4.3337e-3.
- **Run conditions.** float64, no clipping, positivity limiters on, deterministic GPU reductions on every run (comparators included), L40S.
- **Ours.** Table 1 with the K settings: chord rebuilt every pass, 2 f per Krylov vector, τ_in 3e-3, guard c = 1e-2, pe_pfloor. Interim ramp start, SBDF2 predictor inside the ramp (ruling 9), e_est as coded (rulings 10–11). Run with the shared runner `code/e31_run.py`.
- **Comparators.** E26 code imported read-only through `code/K/k_comp.py`:
  - RK3 with counted f;
  - the corrected split: Strang, SDIRK2 conduction with κ re-evaluated per stage, CG to 1e-10, RK3 flow substeps at acoustic CFL 0.9.

## How WENO5-Z is selected (finding)
- The lane states' own JAX-Fluids setup is WENO5-Z: `WENO5Z`, α_k = d_k(1 + τ5/(β_k + ε)), exponent 1, ε = 1e-30.
- E26 and E30 replaced it in memory by linear upwind-5 in every context (`e26_gpu._imports` → `LinState`). So every E30 K-family row is a linear-weight row.
- E31 selects it with `k_comp.weno5z_switch()`, which restores `e6_state.State` to the stock class after `_imports`.
- Every entry asserts its live stencil:
  - WENO5-Z arm: class WENO5Z, ε = 1e-30, limiters on, and f(u0) equals the stored lane f to 1e-12;
  - linear arm: the E26 linear checks.
- Every entry records `reconstruction`. Tables key on that stored field, never on the case key, because E30 used the same keys for its linear rows.
- **Import fix (2026-10-13).** Lane DS reported that importing `k_comp.py` rebound `e26_gpu.checkpoints`, output paths and log at import time; 7 of their split cells raised KeyError and were rerun. The binding now sits in `setup_driver()`, which only lane K's own CLI calls. Importing the module is read-only (checked). No recorded number depends on the old behaviour. Logged in LOG.md and docs/INCIDENT_LOG.md.

## Checks
- **References and oracle states.** RK3 at h/4 to 400 on each arm. States saved at every integer multiple of Δt_RK3: h4_000000 to h4_000400, 401 of 401 files in all four folders. This covers t0 and t0 + MΔt_RK3 for every rung, and t_s ± M.
- **Reference check per arm, at T:**

  | case, arm | p = log2(R−1) | e_ref | note |
  |---|---|---|---|
  | cloud, WENO5-Z | 0.91 | 9.8e-9 | p is 0.9–1.6 along the window: RK3 runs below third order with WENO5-Z on this case |
  | cloud, linear | 3.00 | 2.9e-10 | |
  | blast, WENO5-Z | 2.47 | 1.2e-7 | against h/8: p8 = 1.74, e(h/4) ≈ 1.8e-7, consistent with e_ref within 1.5× |
  | blast, linear | 0.17 | — | against h/8: p8 = 0.29. Reference not converged, so this arm is robustness-only (spec §3) |

- **Identity with E30 (same f).** The linear-arm comparators reproduce E30's linear rows to the printed digits: cloud RK3 at h 1.8297e-8, at h/2 2.0341e-9, split 1× 6.667e-7; blast RK3 1.0761e-4.
- **f-count law.** Held on every step and ramp step of every cell. The only exceptions are steps that stopped on a non-finite state.
- **Totals.** For every cell, total f equals start f plus step f (runner `f_start_check`). Split totals equal the sum of their rows (asserted in `k_tables.py`).
- **Monotone in M.** Our linear-cloud errors are monotone in M: 1.25e-9, 4.74e-9, 5.32e-8, 7.47e-7, 1.11e-5, 3.67e-4. So are RK3's and the split's on every arm.
- **Converged solve vs production (cloud linear, 2, 5, 10×).** End errors agree to ≤ 0.07 %, e.g. 7.4707e-7 vs 7.4651e-7 at 10×. The converged cells take 2–2.6× the f. So the production solve error is negligible here, and production order equals scheme order.
- **`+lim` cells (blast, both arms, 1–20×).** ‖G‖ per pass is identical to the production cell on every step. The instrumentation does not change the path, and the frozen-mode self-test is bitwise.
- **§4.3(b) ramp-cell re-check (addendum, from the step logs; full table in the section after Findings).** 27 production cells read (both arms, every rung), 0 flagged: the largest consecutive e_est ratio over the first eight Δt steps is 4.8 (blast linear 2×); first vs second Δt step, inner per pass and ‖G1‖/‖G0‖ stay within the 2× and 10× thresholds in every cell with two or more Δt steps. The e_est windows are uniform by construction (ruling 11).
- **§4.3 identity with the weekend cells.** Not applicable. The weekend K cells (E30) used linear weights, the floor band and the RK3 start, and all three differ from Table 1.

## Findings
1. **Ours completes windows only on cloud linear.**
   - Cloud linear completes 1–50× and the bisection rung 62× (5 steps at acoustic CFL 1.46; 50× is 7 steps at CFL 1.18). 75× and 100× fail: non-finite before the solve at step 2, the first step after the ramp. Bisection rung 62× completes (5 steps at Δt; the window ends at t = 372 Δt_RK3, a non-divisor end; error there 8.3e-4). **Ceiling: 62× (Δt = 9.13e-3), bracket 62→75 = 1.21, acoustic CFL 1.46.**
   - Cloud WENO5-Z completes no window:
     - 1× fails at step 32, 2× at step 4, 5× at step 41 and 20× at step 7, all `FAIL_floor_gt_1e-3`: the Newton floor sits at 1e-2 to 1.5e-1 ‖G0‖, above the K guard c = 1e-2;
     - 10× hits the pass cap at step 23, with ‖G‖ oscillating between 0.0148 and 0.0105 ‖G0‖ for ten passes;
     - 50× goes non-finite at step 2; 75× and 100× go non-finite in the ramp.
   - Blast WENO5-Z completes no window: 1× fails at step 201, 2× and 5× at step 50 (all floor), 10× non-finite at step 2, 20× non-finite in the ramp.
   - Blast linear completes no window: 1× fails at step 12, 2× at step 6, 5× at step 31 (all floor), 10× non-finite at step 2, 20× non-finite in the ramp. The blast was already on the known-failure list (§4.4).
   - Converged-solve cells fail at their first steps on both WENO5-Z cases and on blast linear (pass cap 50).
   - **Cloud is a reconstruction finding (§1).** The linear twin completes 1–50× with E1 on every step, accepting at ‖G‖/‖G0‖ ≈ 1e-6. The WENO5-Z cells stall at 1e-2 ‖G0‖.
2. **The limiter log tells the two blast failures apart.**
   - **Linear blast: a positivity-limiter cycle.** On every failing step the same faces toggle each Newton iterate, in lockstep with the stalled residual.
     - 1×, step 12: 48 faces released, re-limited, released; ‖G‖/‖G0‖ = 0.302, 0.304, 0.302.
     - 2×, step 6: 96 / 96 / 48 faces.
     - 5×, step 31: 552 faces, then 48 per iterate.
     - On accepted steps, limiter flips occur only in the first pass and then settle.
     - This is the same mechanism as the weak heater's 10×/20× limiter cycle.
   - **WENO5-Z blast: not a limiter cycle.** There are zero positivity-limiter flips on every iterate of every step, failing steps included; the limiter is not active at all before the non-finite 10× step.
   - **HLLC branch / wave-speed codes do not discriminate.** The number of faces whose codes change between iterates (a cell-centred indicator) is equally large on accepted steps (median 3.7e5) and on failing steps (1.7e4–4.0e5).
   - So the WENO5-Z floor comes from the reconstruction itself — the non-smooth WENO5-Z weights under the FD chord. This is an inference: the weights were not instrumented.
3. **RK3 ceilings.**
   - Cloud: 2.5× on both arms; 3× is non-finite. The bisection rung was run because the 2→3 bracket exceeds 1.25. At 2.5× the error already jumps 3–4 orders (3.6e-4 WENO5-Z, 7.6e-4 linear) while staying below the 10 |u_ref| clause.
   - Blast: at least 3× on both arms. The ladder ends at 3, so this is a lower bound.
   - Acoustic CFL at those ceilings: 0.059 (cloud) and 0.33 (blast). Both cases are heat-limited.
4. **Split ceilings.**
   - Set by its acoustic CFL 0.9. Cloud: ladder 20×, own largest step mean 36.4 Δt_RK3. Blast: ladder 5×, own largest step mean 10.5 Δt_RK3.
   - Second order on cloud, both arms: pair orders 2.0–2.2.
   - Blast WENO5-Z pair orders: 3.0 and 2.3. Blast linear: 1.1 and 3.0, robustness-only.
5. **Cloud linear: our order and cost.**
   - Ours, production pair orders: 1.92 (1→2, reference-limited at 1×), 2.64 (2→5), 3.81 (5→10). The converged solve gives the same orders: 2.64 and 3.81.
   - Ceiling: ours reaches 62× against RK3's 2.5× and the split's 20× ladder (own largest step 36×).
   - Cost at equal error, whole simulation:
     - At the split's 1× error (6.7e-7), ours needs 761 f against the split's 1200 (1234 with f_heat).
     - At the split's 2× error (2.8e-6), ours needs 602 f against 600.
     - At the split's 5× and 10× errors, ours needs ~490 f against 240 and 120.
     - RK3 is cheaper than ours at every RK3 error: at its 1× error (1.8e-8), RK3 takes 1200 f and ours 1927.
   - Our 50× cell (3.7e-4, 496 f) is dominated by our 20× cell (1.1e-5, 484 f).
6. **One-step cells, from t_s = t0 + 100 Δt_RK3 with oracle history.**
   - Cloud linear: ours is below RK3's M-substep error at 1× and 2× (1.9e-10, 4.1e-10, both reference-limited). From 5× on, ours is above RK3 (5.6e-9 vs 2.8e-9 at 5×), and far below the split (2.9e-6 at 5×).
   - On both WENO5-Z cases and on blast linear, our single step completes up to 10–20× (cloud) and 5–10× (blast). Its error exceeds RK3's from 2× on: for example, blast WENO5-Z 5× gives 1.9e-4 vs 9.8e-7. That matches acceptance at ‖G‖ ≤ 1e-2 ‖G0‖, the K guard, on those cases.

## Deviations and declared choices
- **Non-divisor rungs** (RK3 1.5× and 3×, split 75×). These run floor(400/M) steps and take the error at floor(400/M)·M, as lanes S, DS and R do. They are listed, but not used in curves or pair orders at T.
- **Bisection.**
  - RK3: one rung at 2.5× (cloud, both arms).
  - Ours, cloud linear: one rung at 62×. The brackets 50→62 and 62→75 are 1.24 and 1.21.
  - Ours, other arms: no bisection, because the lowest rung fails and the ceiling is below 1×.
  - Split: its ceiling is its own acoustic limit, measured by the own-largest-step run.
- **Limiter log granularity.** It is recorded per Newton iterate (each true residual), not per f call. It uses E27's `o2_stall` instruments, which the runner exposes as `+lim`.
- **Split cost.** Reported as f, f_heat, and f + r·f_heat with the measured r = t(f_heat)/t(f) (spec §3). The E26 f-equivalent including CG applications is shown beside it.
- **Tight cells.** TIGHT cells were withdrawn (ruling 8). Converged-solve cells (`+conv`) ran at 2, 5 and 10× on both arms.
- **Mid-run move to mit_normal_gpu.** The linear-arm runner cells ran on mit_normal_gpu (job 25700674, coordinator order) after the preemptable chain was starved for 5 h. The preemptable jobs were cancelled by ID. Runner claims and skip-if-done keep any entry from running twice.

## §4.3(b) ramp-cell re-check — addendum (Sanaa's Stage-0 sign-off, owed item)

Read from the step logs by `code/K/k_recheck.py`; no rerun. Criteria: (a) e_est of the first four Δt steps against the following four, flag on a jump > 10× between consecutive steps; (b) first Δt step against the second, flag on mean inner iterations per pass > 2× or ‖G1‖/‖G0‖ > 10× worse.

RECHECK_TABLE

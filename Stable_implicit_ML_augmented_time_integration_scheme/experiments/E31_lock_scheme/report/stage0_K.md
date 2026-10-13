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

| cell | arm | status | accepted Δt steps | max consecutive e_est ratio (first 8 Δt steps) | first vs second Δt step: inner/pass; ‖G1‖/‖G0‖ | flags |
|---|---|---|---|---|---|---|
| OURS|B2_64|x10|base+weno5z | WENO5Z | failed_step | 0 | — | fewer than 2 Δt steps | none |
| OURS|B2_64|x10|base | UPWIND5 | failed_step | 0 | — | fewer than 2 Δt steps | none |
| OURS|B2_64|x1|base+weno5z | WENO5Z | failed_step | 199 | 2.06 | 2.5 vs 2.5; 0.00644 vs 0.00744 | none |
| OURS|B2_64|x1|base | UPWIND5 | failed_step | 10 | 3.32 | 3 vs 2.5; 0.000649 vs 0.00234 | none |
| OURS|B2_64|x20|base+weno5z | WENO5Z | failed_start | 0 | — | fewer than 2 Δt steps | none |
| OURS|B2_64|x20|base | UPWIND5 | failed_start | 0 | — | fewer than 2 Δt steps | none |
| OURS|B2_64|x2|base+weno5z | WENO5Z | failed_step | 48 | 1.76 | 3 vs 3; 0.0442 vs 0.044 | none |
| OURS|B2_64|x2|base | UPWIND5 | failed_step | 4 | 4.8 | 2.5 vs 2.67; 0.109 vs 0.163 | none |
| OURS|B2_64|x5|base+weno5z | WENO5Z | failed_step | 48 | 3.35 | 5 vs 5; 0.312 vs 0.331 | none |
| OURS|B2_64|x5|base | UPWIND5 | failed_step | 29 | 2.85 | 4 vs 4.33; 0.0575 vs 0.0909 | none |
| OURS|BLOBcm_64|x100|base+weno5z | WENO5Z | failed_start | 0 | — | fewer than 2 Δt steps | none |
| OURS|BLOBcm_64|x100|base | UPWIND5 | failed_step | 0 | — | fewer than 2 Δt steps | none |
| OURS|BLOBcm_64|x10|base+weno5z | WENO5Z | failed_step | 21 | 1.89 | 4 vs 4; 0.0172 vs 0.0328 | none |
| OURS|BLOBcm_64|x10|base | UPWIND5 | ok | 39 | 1.37 | 3 vs 3; 0.00438 vs 0.00493 | none |
| OURS|BLOBcm_64|x1|base+weno5z | WENO5Z | failed_step | 30 | 2.88 | 2 vs 2; 0.000402 vs 0.000422 | none |
| OURS|BLOBcm_64|x1|base | UPWIND5 | ok | 399 | 2.71 | 2 vs 2; 0.000272 vs 0.000271 | none |
| OURS|BLOBcm_64|x20|base+weno5z | WENO5Z | failed_step | 5 | 2.91 | 5.5 vs 5.67; 0.0425 vs 0.0812 | none |
| OURS|BLOBcm_64|x20|base | UPWIND5 | ok | 19 | 1.53 | 4.5 vs 4; 0.00881 vs 0.0202 | none |
| OURS|BLOBcm_64|x2|base+weno5z | WENO5Z | failed_step | 2 | 3.72 | 2 vs 2.5; 0.00246 vs 0.00594 | none |
| OURS|BLOBcm_64|x2|base | UPWIND5 | ok | 199 | 2.44 | 2 vs 2; 0.00123 vs 0.00123 | none |
| OURS|BLOBcm_64|x50|base+weno5z | WENO5Z | failed_step | 0 | — | fewer than 2 Δt steps | none |
| OURS|BLOBcm_64|x50|base | UPWIND5 | ok | 7 | 1.54 | 13.5 vs 13.5; 0.195 vs 0.155 | none |
| OURS|BLOBcm_64|x5|base+weno5z | WENO5Z | failed_step | 39 | 3.03 | 3 vs 3; 0.00955 vs 0.00614 | none |
| OURS|BLOBcm_64|x5|base | UPWIND5 | ok | 79 | 1.98 | 3 vs 3; 0.00145 vs 0.00152 | none |
| OURS|BLOBcm_64|x62|base | UPWIND5 | ok | 5 | 1.24 | 25.5 vs 24.5; 0.42 vs 0.424 | none |
| OURS|BLOBcm_64|x75|base+weno5z | WENO5Z | failed_start | 0 | — | fewer than 2 Δt steps | none |
| OURS|BLOBcm_64|x75|base | UPWIND5 | failed_step | 0 | — | fewer than 2 Δt steps | none |

27 cells read, 0 flagged.


## shocked cloud, largest Mach, 64^3 — WENO5-Z (Δt_RK3 = 1.4733e-04, Δx = 1/64, window 400 Δt_RK3 = 0.05893)

**Reference check (RK3 h/4, h and h/2 to T):** e(h) = 2.47e-08, e(h/2) = 8.59e-09, R = 2.8726, p = log2(R−1) = 0.905, e_ref = 9.84e-09.

### Ours (Table 1, K settings, interim ramp, pe_pfloor), production ladder

| M | Δt | status | steps at Δt (ramp) | clause ending the ladder / cell | err at T | f start | f total | wall s | n_p | n_K | deferred | heat-CG/M⁻¹ | acoustic CFL | f-law |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.473e-04 | failed_step | 30/399 (2) | FAIL_floor_gt_1e-3 at step 32; last valid t = 31 (err 5.94e-08) | — | 30 | — | — | 63 | 127 | 2 | 17.4 | 0.0235 | 33/33 |
| 2 | 2.947e-04 | failed_step | 2/199 (2) | FAIL_floor_gt_1e-3 at step 4; last valid t = 6 (err 5.45e-08) | — | 30 | — | — | 8 | 20 | 2 | 18 | 0.047 | 5/5 |
| 5 | 7.367e-04 | failed_step | 39/79 (2) | FAIL_floor_gt_1e-3 at step 41; last valid t = 200 (err 2.69e-06) | — | 32 | — | — | 85 | 258 | 2 | 25.8 | 0.118 | 42/42 |
| 10 | 1.473e-03 | failed_step | 21/39 (2) | cap_hit at step 23; last valid t = 220 (err 8.83e-06) | — | 38 | — | — | 53 | 195 | 4 | 34.8 | 0.235 | 24/24 |
| 20 | 2.947e-03 | failed_step | 5/19 (3) | FAIL_floor_gt_1e-3 at step 7; last valid t = 120 (err 3.08e-05) | — | 60 | — | — | 24 | 182 | 3 | 43.4 | 0.47 | 9/9 |
| 50 | 7.367e-03 | failed_step | 0/7 (4) | nonfinite at step 2; last valid t = 50 (err 2.13e-05) | — | 142 | — | — | 2 | 117 | 0 | 57.8 | 1.18 | 4/5 |
| 75 | 1.105e-02 | failed_start | 0/4 (5) | ramp step 5: nonfinite at step None; last valid t = None (err —) | — | 133 | — | — | 0 | 0 | 0 | — | 1.76 | 4/5 |
| 100 | 1.473e-02 | failed_start | 0/3 (5) | ramp step 5: nonfinite at step None; last valid t = None (err —) | — | 381 | — | — | 0 | 0 | 0 | — | 2.35 | 4/5 |

**Converged solve (§4.4, ruling 8: ‖δ_k‖ ≤ 1e-12, or stall at ≤ 1e-9 with ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50):**

| M | status | steps at Δt | clause | err at T |
|---|---|---|---|---|
| 2 | failed_step | 1/199 | cap_hit | — |
| 5 | failed_start | 0/79 | ramp step 2: cap_hit | — |
| 10 | failed_start | 0/39 | ramp step 1: cap_hit | — |

### RK3 ladder (instability = non-finite or err > 10 |u_ref|)

| M | Δt | status | steps | end | err at end | clause | acoustic CFL at t0 | f | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.473e-04 | ok | 400 | 400 | 2.47e-08 (e_ref 9.8e-09, RL) | - | 0.0235 | 1200 | 9.34 |
| 1.25 | 1.842e-04 | ok | 320 | 400 | 4.29e-08 (e_ref 9.8e-09, RL) | - | 0.0294 | 960 | 7.42 |
| 1.5 | 2.210e-04 | ok | 266 | 399 | 6.01e-08 (e_ref 9.8e-09, RL) | - | 0.0353 | 798 | 6.17 |
| 2 | 2.947e-04 | ok | 200 | 400 | 1.13e-07 (e_ref 9.8e-09) | - | 0.047 | 600 | 4.69 |
| 2.5 | 3.683e-04 | ok | 160 | 400 | 0.000362 (e_ref 9.8e-09) | - | 0.0588 | 480 | 3.8 |
| 3 | 4.420e-04 | nonfinite | 133 | 60 | 0.000374 (e_ref 9.8e-09) | non-finite | 0.0706 | 75 | 0.631 |

### Corrected split ladder (Strang; acoustic CFL 0.9 substeps; f_heat beside f)

| M | status | intervals | err at T_M | T_M | f | f_heat | f + r·f_heat | f-equiv incl. CG (E26) | wall s | acoustic CFL at t0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ok | 400 | 4.75e-07 (e_ref 9.8e-09) | 400 | 1200 | 1200 | 1228.1 | 1532 | 21 | 0.0235 |
| 2 | ok | 200 | 1.93e-06 (e_ref 9.8e-09) | 400 | 600 | 600 | 613.81 | 787.9 | 10.9 | 0.047 |
| 5 | ok | 80 | 1.26e-05 (e_ref 9.8e-09) | 400 | 240 | 240 | 245.43 | 343.7 | 4.6 | 0.118 |
| 10 | ok | 40 | 5.47e-05 (e_ref 9.8e-09) | 400 | 120 | 120 | 122.8 | 189.1 | 2.45 | 0.235 |
| 20 | ok | 20 | 0.000275 (e_ref 9.8e-09) | 400 | 60 | 60 | 61.354 | 109.3 | 1.44 | 0.47 |
| 50 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.18 |
| 75 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.76 |
| 100 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 2.35 |

Split at its own largest stable step (acoustic CFL 0.9, recomputed every step): ok, 11 steps, mean Δt = 36.4 Δt_RK3 (max 39.1), err at T 0.001 (e_ref 9.8e-09), f 33, f_heat 33, f + r·f_heat 33.804, wall 0.745 s. Measured r = t(f_heat)/t(f) = 0.0244.

### Table A — largest admissible Δt

| scheme | largest completed rung (M, Δt, steps at Δt) | smallest failed rung (M, clause) | acoustic CFL at the ceiling |
|---|---|---|---|
| ours | none (lowest rung fails) | 1×, FAIL_floor_gt_1e-3 at step 32 | — |
| RK3 | 2.5×, 3.683e-04, 160 | 3×, nonfinite | 0.0588 |
| split | 20×, 2.947e-03, 20 | 50×, not_run:ladder_step_exceeds_split_max; own largest step completes (mean 36.4 Δt_RK3, CFL 0.9) | 0.47 |

### Table B — order at T (p = ln(e2/e1)/ln(M2/M1))

| scheme | pair | e(M1) | e(M2) | order |
|---|---|---|---|---|
| ours (production) | 1→2 | — | — | — (a cell did not complete) |
| ours (production) | 2→5 | — | — | — (a cell did not complete) |
| ours (production) | 5→10 | — | — | — (a cell did not complete) |
| ours (converged) | 2→5 | — | — | — (a converged cell did not complete) |
| ours (converged) | 5→10 | — | — | — (a converged cell did not complete) |
| split | 1→2 | 4.75e-07 (e_ref 9.8e-09) | 1.93e-06 (e_ref 9.8e-09) | 2.02 |
| split | 2→5 | 1.93e-06 (e_ref 9.8e-09) | 1.26e-05 (e_ref 9.8e-09) | 2.04 |
| split | 5→10 | 1.26e-05 (e_ref 9.8e-09) | 5.47e-05 (e_ref 9.8e-09) | 2.12 |
| RK3 | h/2→h | 8.59e-09 (e_ref 9.8e-09, RL) | 2.47e-08 (e_ref 9.8e-09, RL) | 1.52 |
| RK3 | h→2h | 2.47e-08 (e_ref 9.8e-09, RL) | 1.13e-07 (e_ref 9.8e-09) | 2.20 |

### Table C — cost and error (whole simulation t0 → T, start included)

**C1/C2 — our curve at each comparator cell** (our f and wall at its error; our error at its f and wall):

| comparator cell | its err | its f / wall (f_heat, f + r·f_heat) | ours f at its err | ours wall at its err | our err at its f | our err at its wall |
|---|---|---|---|---|---|---|
| RK3 1× | 2.47e-08 (e_ref 9.8e-09, RL) | 1200 / 9.34 | outside the curve: comparator error 2.47e-08, cost 1200 | outside the curve: comparator error 2.47e-08, cost 1200 | outside the curve: comparator error 2.47e-08, cost 1200 | outside the curve: comparator error 2.47e-08, cost 1200 |
| RK3 1.25× | 4.29e-08 (e_ref 9.8e-09, RL) | 960 / 7.42 | outside the curve: comparator error 4.29e-08, cost 960 | outside the curve: comparator error 4.29e-08, cost 960 | outside the curve: comparator error 4.29e-08, cost 960 | outside the curve: comparator error 4.29e-08, cost 960 |
| RK3 2× | 1.13e-07 (e_ref 9.8e-09) | 600 / 4.69 | outside the curve: comparator error 1.13e-07, cost 600 | outside the curve: comparator error 1.13e-07, cost 600 | outside the curve: comparator error 1.13e-07, cost 600 | outside the curve: comparator error 1.13e-07, cost 600 |
| RK3 2.5× | 0.000362 (e_ref 9.8e-09) | 480 / 3.8 | outside the curve: comparator error 0.000362, cost 480 | outside the curve: comparator error 0.000362, cost 480 | outside the curve: comparator error 0.000362, cost 480 | outside the curve: comparator error 0.000362, cost 480 |
| split 1× | 4.75e-07 (e_ref 9.8e-09) | 1200 / 21 (1200, 1228) | outside the curve: comparator error 4.75e-07, cost 1200 | outside the curve: comparator error 4.75e-07, cost 1200 | outside the curve: comparator error 4.75e-07, cost 1200 | outside the curve: comparator error 4.75e-07, cost 1200 |
| split 2× | 1.93e-06 (e_ref 9.8e-09) | 600 / 10.9 (600, 613.8) | outside the curve: comparator error 1.93e-06, cost 600 | outside the curve: comparator error 1.93e-06, cost 600 | outside the curve: comparator error 1.93e-06, cost 600 | outside the curve: comparator error 1.93e-06, cost 600 |
| split 5× | 1.26e-05 (e_ref 9.8e-09) | 240 / 4.6 (240, 245.4) | outside the curve: comparator error 1.26e-05, cost 240 | outside the curve: comparator error 1.26e-05, cost 240 | outside the curve: comparator error 1.26e-05, cost 240 | outside the curve: comparator error 1.26e-05, cost 240 |
| split 10× | 5.47e-05 (e_ref 9.8e-09) | 120 / 2.45 (120, 122.8) | outside the curve: comparator error 5.47e-05, cost 120 | outside the curve: comparator error 5.47e-05, cost 120 | outside the curve: comparator error 5.47e-05, cost 120 | outside the curve: comparator error 5.47e-05, cost 120 |
| split 20× | 0.000275 (e_ref 9.8e-09) | 60 / 1.44 (60, 61.35) | outside the curve: comparator error 0.000275, cost 60 | outside the curve: comparator error 0.000275, cost 60 | outside the curve: comparator error 0.000275, cost 60 | outside the curve: comparator error 0.000275, cost 60 |
| split own× | 0.001 (e_ref 9.8e-09) | 33 / 0.745 (33, 33.8) | outside the curve: comparator error 0.001, cost 33 | outside the curve: comparator error 0.001, cost 33 | outside the curve: comparator error 0.001, cost 33 | outside the curve: comparator error 0.001, cost 33 |

(Our curve is empty: no production cell of this arm completed the window with ≥ 5 steps.)

**C1/C2 — comparator curves at each of our cells:**

| our cell | our err | our f / wall | RK3 f at it | split f at it | RK3 err at our f | split err at our f |
|---|---|---|---|---|---|---|

**C3 — same Δt.** End error at T (RK3 at M = 1 only) and the one-step error from t_s = t0 + 100 Δt_RK3 (oracle history from the reference states; measured against RK3 h/4 at t_s + Δt):

| M | ours at T | split at T | RK3 at T | ours one-step | split one-step (1 Strang step) | RK3 one-step (M substeps) |
|---|---|---|---|---|---|---|
| 1 | — | 4.75e-07 (e_ref 9.8e-09) | 2.47e-08 (e_ref 9.8e-09, RL) | 1.95e-08 (e_ref 9.8e-09, RL) | 6e-08 (e_ref 9.8e-09, RL) | 1.89e-08 (e_ref 9.8e-09, RL) |
| 2 | — | 1.93e-06 (e_ref 9.8e-09) |  | 4.78e-08 (e_ref 9.8e-09, RL) | 3.98e-07 (e_ref 9.8e-09) | 2.23e-08 (e_ref 9.8e-09, RL) |
| 5 | — | 1.26e-05 (e_ref 9.8e-09) |  | 5.15e-07 (e_ref 9.8e-09) | 4.79e-06 (e_ref 9.8e-09) | 2.14e-08 (e_ref 9.8e-09, RL) |
| 10 | — | 5.47e-05 (e_ref 9.8e-09) |  | 2.41e-06 (e_ref 9.8e-09) | 2.68e-05 (e_ref 9.8e-09) | 2.26e-08 (e_ref 9.8e-09, RL) |
| 20 | — | 0.000275 (e_ref 9.8e-09) |  | 1.75e-05 (e_ref 9.8e-09) | 0.000131 (e_ref 9.8e-09) | 2.33e-08 (e_ref 9.8e-09, RL) |
| 50 | — | — |  | failed_step | not_run:step_exceeds_split_max | 3.18e-08 (e_ref 9.8e-09, RL) |
| 75 | — | — |  | failed_step | not_run:step_exceeds_split_max | 3.17e-08 (e_ref 9.8e-09, RL) |
| 100 | — | — |  | failed_step | not_run:step_exceeds_split_max | 3.72e-08 (e_ref 9.8e-09, RL) |

## blast 64^3 — WENO5-Z (Δt_RK3 = 4.3337e-03, Δx = 1/64, window 400 Δt_RK3 = 1.733)

**Reference check (RK3 h/4, h and h/2 to T):** e(h) = 3.61e-06, e(h/2) = 5.51e-07, R = 6.5475, p = log2(R−1) = 2.472, e_ref = 1.21e-07.
 Against RK3 h/8 at T: e8(h) 3.64e-06, e8(h/2) 5.6e-07, e8(h/4) 1.29e-07, R8 4.339, p8 1.740, e(h/4) estimate 1.84e-07.

### Ours (Table 1, K settings, interim ramp, pe_pfloor), production ladder

| M | Δt | status | steps at Δt (ramp) | clause ending the ladder / cell | err at T | f start | f total | wall s | n_p | n_K | deferred | heat-CG/M⁻¹ | acoustic CFL | f-law |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.334e-03 | failed_step | 199/399 (2) | FAIL_floor_gt_1e-3 at step 201; last valid t = 200 (err 6e-06) | — | 34 | — | — | 411 | 965 | 4 | 12.4 | 0.111 | 202/202 |
| 2 | 8.667e-03 | failed_step | 48/199 (2) | FAIL_floor_gt_1e-3 at step 50; last valid t = 98 (err 2.8e-05) | — | 34 | — | — | 100 | 300 | 1 | 14.8 | 0.223 | 51/51 |
| 5 | 2.167e-02 | failed_step | 48/79 (2) | FAIL_floor_gt_1e-3 at step 50; last valid t = 245 (err 0.000319) | — | 54 | — | — | 162 | 771 | 6 | 13.5 | 0.557 | 51/51 |
| 10 | 4.334e-02 | failed_step | 0/39 (2) | nonfinite_before_solve at step 2; last valid t = 10 (err 0.000583) | — | 80 | — | — | 0 | 0 | 0 | — | 1.11 | 2/3 |
| 20 | 8.667e-02 | failed_start | 0/19 (3) | ramp step 3: nonfinite_before_solve at step None; last valid t = None (err —) | — | 81 | — | — | 0 | 0 | 0 | — | 2.23 | 2/3 |

**Converged solve (§4.4, ruling 8: ‖δ_k‖ ≤ 1e-12, or stall at ≤ 1e-9 with ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50):**

| M | status | steps at Δt | clause | err at T |
|---|---|---|---|---|
| 2 | failed_step | 1/199 | cap_hit | — |
| 5 | failed_start | 0/79 | ramp step 2: cap_hit | — |
| 10 | failed_start | 0/39 | ramp step 1: cap_hit | — |

### RK3 ladder (instability = non-finite or err > 10 |u_ref|)

| M | Δt | status | steps | end | err at end | clause | acoustic CFL at t0 | f | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.334e-03 | ok | 400 | 400 | 3.61e-06 (e_ref 1.2e-07) | - | 0.111 | 1200 | 9.64 |
| 1.25 | 5.417e-03 | ok | 320 | 400 | 7.15e-06 (e_ref 1.2e-07) | - | 0.139 | 960 | 7.69 |
| 1.5 | 6.501e-03 | ok | 266 | 399 | 1.29e-05 (e_ref 1.2e-07) | - | 0.167 | 798 | 6.4 |
| 2 | 8.667e-03 | ok | 200 | 400 | 2.96e-05 (e_ref 1.2e-07) | - | 0.223 | 600 | 4.85 |
| 3 | 1.300e-02 | ok | 133 | 399 | 9.41e-05 (e_ref 1.2e-07) | - | 0.334 | 399 | 3.24 |

### Corrected split ladder (Strang; acoustic CFL 0.9 substeps; f_heat beside f)

| M | status | intervals | err at T_M | T_M | f | f_heat | f + r·f_heat | f-equiv incl. CG (E26) | wall s | acoustic CFL at t0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ok | 400 | 3.59e-06 (e_ref 1.2e-07) | 400 | 1200 | 1200 | 1228.1 | 1446 | 19.2 | 0.111 |
| 2 | ok | 200 | 2.96e-05 (e_ref 1.2e-07) | 400 | 600 | 600 | 614.53 | 734.8 | 9.91 | 0.223 |
| 5 | ok | 80 | 0.000242 (e_ref 1.2e-07) | 400 | 240 | 240 | 245.35 | 306.8 | 4.27 | 0.557 |
| 10 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.11 |
| 20 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 2.23 |

Split at its own largest stable step (acoustic CFL 0.9, recomputed every step): ok, 38 steps, mean Δt = 10.5 Δt_RK3 (max 12.9), err at T 0.00596 (e_ref 1.2e-07), f 114, f_heat 114, f + r·f_heat 116.48, wall 1.99 s. Measured r = t(f_heat)/t(f) = 0.0217.

### Table A — largest admissible Δt

| scheme | largest completed rung (M, Δt, steps at Δt) | smallest failed rung (M, clause) | acoustic CFL at the ceiling |
|---|---|---|---|
| ours | none (lowest rung fails) | 1×, FAIL_floor_gt_1e-3 at step 201 | — |
| RK3 | 3×, 1.300e-02, 133 | — (lower bound: ladder ends at 3) | 0.334 |
| split | 5×, 2.167e-02, 80 | 10×, not_run:ladder_step_exceeds_split_max; own largest step completes (mean 10.5 Δt_RK3, CFL 0.9) | 0.557 |

### Table B — order at T (p = ln(e2/e1)/ln(M2/M1))

| scheme | pair | e(M1) | e(M2) | order |
|---|---|---|---|---|
| ours (production) | 1→2 | — | — | — (a cell did not complete) |
| ours (production) | 2→5 | — | — | — (a cell did not complete) |
| ours (production) | 5→10 | — | — | — (a cell did not complete) |
| ours (converged) | 2→5 | — | — | — (a converged cell did not complete) |
| ours (converged) | 5→10 | — | — | — (a converged cell did not complete) |
| split | 1→2 | 3.59e-06 (e_ref 1.2e-07) | 2.96e-05 (e_ref 1.2e-07) | 3.04 |
| split | 2→5 | 2.96e-05 (e_ref 1.2e-07) | 0.000242 (e_ref 1.2e-07) | 2.29 |
| RK3 | h/2→h | 5.51e-07 (e_ref 1.2e-07, RL) | 3.61e-06 (e_ref 1.2e-07) | 2.71 |
| RK3 | h→2h | 3.61e-06 (e_ref 1.2e-07) | 2.96e-05 (e_ref 1.2e-07) | 3.04 |

### Table C — cost and error (whole simulation t0 → T, start included)

**C1/C2 — our curve at each comparator cell** (our f and wall at its error; our error at its f and wall):

| comparator cell | its err | its f / wall (f_heat, f + r·f_heat) | ours f at its err | ours wall at its err | our err at its f | our err at its wall |
|---|---|---|---|---|---|---|
| RK3 1× | 3.61e-06 (e_ref 1.2e-07) | 1200 / 9.64 | outside the curve: comparator error 3.61e-06, cost 1200 | outside the curve: comparator error 3.61e-06, cost 1200 | outside the curve: comparator error 3.61e-06, cost 1200 | outside the curve: comparator error 3.61e-06, cost 1200 |
| RK3 1.25× | 7.15e-06 (e_ref 1.2e-07) | 960 / 7.69 | outside the curve: comparator error 7.15e-06, cost 960 | outside the curve: comparator error 7.15e-06, cost 960 | outside the curve: comparator error 7.15e-06, cost 960 | outside the curve: comparator error 7.15e-06, cost 960 |
| RK3 2× | 2.96e-05 (e_ref 1.2e-07) | 600 / 4.85 | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 |
| split 1× | 3.59e-06 (e_ref 1.2e-07) | 1200 / 19.2 (1200, 1228) | outside the curve: comparator error 3.59e-06, cost 1200 | outside the curve: comparator error 3.59e-06, cost 1200 | outside the curve: comparator error 3.59e-06, cost 1200 | outside the curve: comparator error 3.59e-06, cost 1200 |
| split 2× | 2.96e-05 (e_ref 1.2e-07) | 600 / 9.91 (600, 614.5) | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 | outside the curve: comparator error 2.96e-05, cost 600 |
| split 5× | 0.000242 (e_ref 1.2e-07) | 240 / 4.27 (240, 245.3) | outside the curve: comparator error 0.000242, cost 240 | outside the curve: comparator error 0.000242, cost 240 | outside the curve: comparator error 0.000242, cost 240 | outside the curve: comparator error 0.000242, cost 240 |
| split own× | 0.00596 (e_ref 1.2e-07) | 114 / 1.99 (114, 116.5) | outside the curve: comparator error 0.00596, cost 114 | outside the curve: comparator error 0.00596, cost 114 | outside the curve: comparator error 0.00596, cost 114 | outside the curve: comparator error 0.00596, cost 114 |

(Our curve is empty: no production cell of this arm completed the window with ≥ 5 steps.)

**C1/C2 — comparator curves at each of our cells:**

| our cell | our err | our f / wall | RK3 f at it | split f at it | RK3 err at our f | split err at our f |
|---|---|---|---|---|---|---|

**C3 — same Δt.** End error at T (RK3 at M = 1 only) and the one-step error from t_s = t0 + 100 Δt_RK3 (oracle history from the reference states; measured against RK3 h/4 at t_s + Δt):

| M | ours at T | split at T | RK3 at T | ours one-step | split one-step (1 Strang step) | RK3 one-step (M substeps) |
|---|---|---|---|---|---|---|
| 1 | — | 3.59e-06 (e_ref 1.2e-07) | 3.61e-06 (e_ref 1.2e-07) | 9.81e-07 (e_ref 1.2e-07, RL) | 4.05e-07 (e_ref 1.2e-07, RL) | 4.05e-07 (e_ref 1.2e-07, RL) |
| 2 | — | 2.96e-05 (e_ref 1.2e-07) |  | 6.95e-06 (e_ref 1.2e-07) | 3.66e-06 (e_ref 1.2e-07) | 5.68e-07 (e_ref 1.2e-07, RL) |
| 5 | — | 0.000242 (e_ref 1.2e-07) |  | 0.000185 (e_ref 1.2e-07) | 0.000126 (e_ref 1.2e-07) | 9.82e-07 (e_ref 1.2e-07, RL) |
| 10 | — | — |  | 0.00127 (e_ref 1.2e-07) | not_run:step_exceeds_split_max | 1.49e-06 (e_ref 1.2e-07) |
| 20 | — | — |  | failed_step | not_run:step_exceeds_split_max | 2e-06 (e_ref 1.2e-07) |

## shocked cloud, largest Mach, 64^3 — linear upwind-5 (Δt_RK3 = 1.4733e-04, Δx = 1/64, window 400 Δt_RK3 = 0.05893)

**Reference check (RK3 h/4, h and h/2 to T):** e(h) = 1.83e-08, e(h/2) = 2.03e-09, R = 8.9951, p = log2(R−1) = 2.999, e_ref = 2.91e-10.

### Ours (Table 1, K settings, interim ramp, pe_pfloor), production ladder

| M | Δt | status | steps at Δt (ramp) | clause ending the ladder / cell | err at T | f start | f total | wall s | n_p | n_K | deferred | heat-CG/M⁻¹ | acoustic CFL | f-law |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.473e-04 | ok | 399/399 (2) | - | 1.25e-09 (e_ref 2.9e-10, RL) | 30 | 5616 | 99.1 | 798 | 1596 | 0 | 16.8 | 0.0235 | 401/401 |
| 2 | 2.947e-04 | ok | 199/199 (2) | - | 4.74e-09 (e_ref 2.9e-10) | 30 | 2816 | 50.2 | 398 | 796 | 0 | 18 | 0.047 | 201/201 |
| 5 | 7.367e-04 | ok | 79/79 (2) | - | 5.32e-08 (e_ref 2.9e-10) | 30 | 1428 | 27.6 | 158 | 462 | 0 | 25.3 | 0.118 | 81/81 |
| 10 | 1.473e-03 | ok | 39/39 (2) | - | 7.47e-07 (e_ref 2.9e-10) | 38 | 740 | 15 | 78 | 234 | 0 | 36.8 | 0.235 | 41/41 |
| 20 | 2.947e-03 | ok | 19/19 (3) | - | 1.11e-05 (e_ref 2.9e-10) | 56 | 484 | 10.5 | 38 | 157 | 0 | 49.5 | 0.47 | 22/22 |
| 50 | 7.367e-03 | ok | 7/7 (4) | - | 0.000367 (e_ref 2.9e-10) | 86 | 496 | 12.7 | 14 | 184 | 0 | 68.5 | 1.18 | 11/11 |
| 62 | 9.135e-03 | ok | 5/5 (4) | completed; non-divisor end t = 372 Δt_RK3 (err there 0.000826, not at T) | — | 94 | 594 | 16.3 | 10 | 235 | 0 | 71.3 | 1.46 | 9/9 |
| 75 | 1.105e-02 | failed_step | 0/4 (5) | nonfinite_before_solve at step 2; last valid t = 75 (err 3.3e-05) | — | 120 | — | — | 0 | 0 | 0 | — | 1.76 | 5/6 |
| 100 | 1.473e-02 | failed_step | 0/3 (5) | nonfinite_before_solve at step 2; last valid t = 100 (err 0.000122) | — | 146 | — | — | 0 | 0 | 0 | — | 2.35 | 5/6 |

**Converged solve (§4.4, ruling 8: ‖δ_k‖ ≤ 1e-12, or stall at ≤ 1e-9 with ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50):**

| M | status | steps at Δt | clause | err at T |
|---|---|---|---|---|
| 2 | ok | 199/199 | - | 4.74e-09 (e_ref 2.9e-10) |
| 5 | ok | 79/79 | - | 5.32e-08 (e_ref 2.9e-10) |
| 10 | ok | 39/39 | - | 7.47e-07 (e_ref 2.9e-10) |

### RK3 ladder (instability = non-finite or err > 10 |u_ref|)

| M | Δt | status | steps | end | err at end | clause | acoustic CFL at t0 | f | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.473e-04 | ok | 400 | 400 | 1.83e-08 (e_ref 2.9e-10) | - | 0.0235 | 1200 | 7.71 |
| 1.25 | 1.842e-04 | ok | 320 | 400 | 3.6e-08 (e_ref 2.9e-10) | - | 0.0294 | 960 | 6.15 |
| 1.5 | 2.210e-04 | ok | 266 | 399 | 6.24e-08 (e_ref 2.9e-10) | - | 0.0353 | 798 | 5.08 |
| 2 | 2.947e-04 | ok | 200 | 400 | 1.49e-07 (e_ref 2.9e-10) | - | 0.047 | 600 | 3.88 |
| 2.5 | 3.683e-04 | ok | 160 | 400 | 0.000764 (e_ref 2.9e-10) | - | 0.0588 | 480 | 3.12 |
| 3 | 4.420e-04 | nonfinite | 133 | 60 | 0.00369 (e_ref 2.9e-10) | non-finite | 0.0706 | 75 | 0.535 |

### Corrected split ladder (Strang; acoustic CFL 0.9 substeps; f_heat beside f)

| M | status | intervals | err at T_M | T_M | f | f_heat | f + r·f_heat | f-equiv incl. CG (E26) | wall s | acoustic CFL at t0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ok | 400 | 6.67e-07 (e_ref 2.9e-10) | 400 | 1200 | 1200 | 1234.5 | 1557 | 19.2 | 0.0235 |
| 2 | ok | 200 | 2.77e-06 (e_ref 2.9e-10) | 400 | 600 | 600 | 618.52 | 798.9 | 9.58 | 0.047 |
| 5 | ok | 80 | 1.91e-05 (e_ref 2.9e-10) | 400 | 240 | 240 | 247.08 | 348.8 | 4.1 | 0.118 |
| 10 | ok | 40 | 8.82e-05 (e_ref 2.9e-10) | 400 | 120 | 120 | 123.47 | 192.2 | 2.2 | 0.235 |
| 20 | ok | 20 | 0.000431 (e_ref 2.9e-10) | 400 | 60 | 60 | 61.99 | 110.9 | 1.28 | 0.47 |
| 50 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.18 |
| 75 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.76 |
| 100 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 2.35 |

Split at its own largest stable step (acoustic CFL 0.9, recomputed every step): ok, 11 steps, mean Δt = 36.4 Δt_RK3 (max 38.8), err at T 0.00179 (e_ref 2.9e-10), f 33, f_heat 33, f + r·f_heat 33.954, wall 0.713 s. Measured r = t(f_heat)/t(f) = 0.0289.

### Table A — largest admissible Δt

| scheme | largest completed rung (M, Δt, steps at Δt) | smallest failed rung (M, clause) | acoustic CFL at the ceiling |
|---|---|---|---|
| ours | 62×, 9.135e-03, 5 | 75×, nonfinite_before_solve at step 2 | 1.46 |
| RK3 | 2.5×, 3.683e-04, 160 | 3×, nonfinite | 0.0588 |
| split | 20×, 2.947e-03, 20 | 50×, not_run:ladder_step_exceeds_split_max; own largest step completes (mean 36.4 Δt_RK3, CFL 0.9) | 0.47 |

### Table B — order at T (p = ln(e2/e1)/ln(M2/M1))

| scheme | pair | e(M1) | e(M2) | order |
|---|---|---|---|---|
| ours (production) | 1→2 | 1.25e-09 (e_ref 2.9e-10, RL) | 4.74e-09 (e_ref 2.9e-10) | 1.92 |
| ours (production) | 2→5 | 4.74e-09 (e_ref 2.9e-10) | 5.32e-08 (e_ref 2.9e-10) | 2.64 |
| ours (production) | 5→10 | 5.32e-08 (e_ref 2.9e-10) | 7.47e-07 (e_ref 2.9e-10) | 3.81 |
| ours (converged) | 2→5 | 4.74e-09 (e_ref 2.9e-10) | 5.32e-08 (e_ref 2.9e-10) | 2.64 |
| ours (converged) | 5→10 | 5.32e-08 (e_ref 2.9e-10) | 7.47e-07 (e_ref 2.9e-10) | 3.81 |
| split | 1→2 | 6.67e-07 (e_ref 2.9e-10) | 2.77e-06 (e_ref 2.9e-10) | 2.05 |
| split | 2→5 | 2.77e-06 (e_ref 2.9e-10) | 1.91e-05 (e_ref 2.9e-10) | 2.11 |
| split | 5→10 | 1.91e-05 (e_ref 2.9e-10) | 8.82e-05 (e_ref 2.9e-10) | 2.20 |
| RK3 | h/2→h | 2.03e-09 (e_ref 2.9e-10, RL) | 1.83e-08 (e_ref 2.9e-10) | 3.17 |
| RK3 | h→2h | 1.83e-08 (e_ref 2.9e-10) | 1.49e-07 (e_ref 2.9e-10) | 3.02 |

### Table C — cost and error (whole simulation t0 → T, start included)

**C1/C2 — our curve at each comparator cell** (our f and wall at its error; our error at its f and wall):

| comparator cell | its err | its f / wall (f_heat, f + r·f_heat) | ours f at its err | ours wall at its err | our err at its f | our err at its wall |
|---|---|---|---|---|---|---|
| RK3 1× | 1.83e-08 (e_ref 2.9e-10) | 1200 / 7.71 | 1927 | 35.96 | 1.07e-07 | outside the curve: comparator error 1.83e-08, cost 1200 |
| RK3 1.25× | 3.6e-08 (e_ref 2.9e-10) | 960 / 6.15 | 1594 | 30.44 | 2.62e-07 | outside the curve: comparator error 3.6e-08, cost 960 |
| RK3 2× | 1.49e-07 (e_ref 2.9e-10) | 600 / 3.88 | 1106 | 21.8 | 1.92e-05 | outside the curve: comparator error 1.49e-07, cost 600 |
| RK3 2.5× | 0.000764 (e_ref 2.9e-10) | 480 / 3.12 | outside the curve: comparator error 0.000764, cost 480 | outside the curve: comparator error 0.000764, cost 480 | outside the curve: comparator error 0.000764, cost 480 | outside the curve: comparator error 0.000764, cost 480 |
| split 1× | 6.67e-07 (e_ref 2.9e-10) | 1200 / 19.2 (1200, 1234) | 761.1 | 15.39 | 1.07e-07 | 2.57e-07 |
| split 2× | 2.77e-06 (e_ref 2.9e-10) | 600 / 9.58 (600, 618.5) | 602.2 | 12.61 | 1.92e-05 | outside the curve: comparator error 2.77e-06, cost 600 |
| split 5× | 1.91e-05 (e_ref 2.9e-10) | 240 / 4.1 (240, 247.1) | 485.9 | 10.8 | outside the curve: comparator error 1.91e-05, cost 240 | outside the curve: comparator error 1.91e-05, cost 240 |
| split 10× | 8.82e-05 (e_ref 2.9e-10) | 120 / 2.2 (120, 123.5) | 491.1 | 11.74 | outside the curve: comparator error 8.82e-05, cost 120 | outside the curve: comparator error 8.82e-05, cost 120 |
| split 20× | 0.000431 (e_ref 2.9e-10) | 60 / 1.28 (60, 61.99) | outside the curve: comparator error 0.000431, cost 60 | outside the curve: comparator error 0.000431, cost 60 | outside the curve: comparator error 0.000431, cost 60 | outside the curve: comparator error 0.000431, cost 60 |
| split own× | 0.00179 (e_ref 2.9e-10) | 33 / 0.713 (33, 33.95) | outside the curve: comparator error 0.00179, cost 33 | outside the curve: comparator error 0.00179, cost 33 | outside the curve: comparator error 0.00179, cost 33 | outside the curve: comparator error 0.00179, cost 33 |

**C1/C2 — comparator curves at each of our cells:**

| our cell | our err | our f / wall | RK3 f at it | split f at it | RK3 err at our f | split err at our f |
|---|---|---|---|---|---|---|
| 1× | 1.25e-09 (e_ref 2.9e-10, RL) | 5616 / 99.1 | outside | outside | outside | outside |
| 2× | 4.74e-09 (e_ref 2.9e-10) | 2816 / 50.2 | outside | outside | outside | outside |
| 5× | 5.32e-08 (e_ref 2.9e-10) | 1428 / 27.6 | 843.3 | outside | outside | outside |
| 10× | 7.47e-07 (e_ref 2.9e-10) | 740 / 15 | 575.2 | 1136 | 7.89e-08 | 1.8e-06 |
| 20× | 1.11e-05 (e_ref 2.9e-10) | 484 / 10.5 | 536.1 | 310.8 | 0.000556 | 4.35e-06 |
| 50× | 0.000367 (e_ref 2.9e-10) | 496 / 12.7 | 489.3 | 64.4 | 0.000218 | 4.13e-06 |

**C3 — same Δt.** End error at T (RK3 at M = 1 only) and the one-step error from t_s = t0 + 100 Δt_RK3 (oracle history from the reference states; measured against RK3 h/4 at t_s + Δt):

| M | ours at T | split at T | RK3 at T | ours one-step | split one-step (1 Strang step) | RK3 one-step (M substeps) |
|---|---|---|---|---|---|---|
| 1 | 1.25e-09 (e_ref 2.9e-10, RL) | 6.67e-07 (e_ref 2.9e-10) | 1.83e-08 (e_ref 2.9e-10) | 1.87e-10 (e_ref 2.9e-10, RL) | 3.29e-08 (e_ref 2.9e-10) | 8.07e-10 (e_ref 2.9e-10, RL) |
| 2 | 4.74e-09 (e_ref 2.9e-10) | 2.77e-06 (e_ref 2.9e-10) |  | 4.12e-10 (e_ref 2.9e-10, RL) | 2.4e-07 (e_ref 2.9e-10) | 1.46e-09 (e_ref 2.9e-10, RL) |
| 5 | 5.32e-08 (e_ref 2.9e-10) | 1.91e-05 (e_ref 2.9e-10) |  | 5.63e-09 (e_ref 2.9e-10) | 2.94e-06 (e_ref 2.9e-10) | 2.81e-09 (e_ref 2.9e-10, RL) |
| 10 | 7.47e-07 (e_ref 2.9e-10) | 8.82e-05 (e_ref 2.9e-10) |  | 6.78e-08 (e_ref 2.9e-10) | 1.71e-05 (e_ref 2.9e-10) | 4.04e-09 (e_ref 2.9e-10) |
| 20 | 1.11e-05 (e_ref 2.9e-10) | 0.000431 (e_ref 2.9e-10) |  | 2.26e-06 (e_ref 2.9e-10) | 9.01e-05 (e_ref 2.9e-10) | 5.48e-09 (e_ref 2.9e-10) |
| 50 | 0.000367 (e_ref 2.9e-10) | — |  | 0.000177 (e_ref 2.9e-10) | not_run:step_exceeds_split_max | 7.88e-09 (e_ref 2.9e-10) |
| 75 | — | — |  | 0.000827 (e_ref 2.9e-10) | not_run:step_exceeds_split_max | 9.77e-09 (e_ref 2.9e-10) |
| 100 | — | — |  | failed_step | not_run:step_exceeds_split_max | 1.2e-08 (e_ref 2.9e-10) |

## blast 64^3 — linear upwind-5 (Δt_RK3 = 4.3337e-03, Δx = 1/64, window 400 Δt_RK3 = 1.733)

**Reference check (RK3 h/4, h and h/2 to T):** e(h) = 0.000108, e(h/2) = 5.07e-05, R = 2.1217, p = log2(R−1) = 0.166, e_ref = 0.000417 — **p ≤ 0.5: reference not converged, robustness-only**.
 Against RK3 h/8 at T: e8(h) 0.000105, e8(h/2) 4.91e-05, e8(h/4) 2.21e-05, R8 2.221, p8 0.288, e(h/4) estimate 0.000122.

### Ours (Table 1, K settings, interim ramp, pe_pfloor), production ladder

| M | Δt | status | steps at Δt (ramp) | clause ending the ladder / cell | err at T | f start | f total | wall s | n_p | n_K | deferred | heat-CG/M⁻¹ | acoustic CFL | f-law |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.334e-03 | failed_step | 10/399 (2) | FAIL_floor_gt_1e-3 at step 12; last valid t = 11 (err 0.000102) | — | 30 | — | — | 23 | 57 | 1 | 14.2 | 0.111 | 13/13 |
| 2 | 8.667e-03 | failed_step | 4/199 (2) | FAIL_floor_gt_1e-3 at step 6; last valid t = 10 (err 0.000181) | — | 36 | — | — | 13 | 33 | 1 | 13.5 | 0.223 | 7/7 |
| 5 | 2.167e-02 | failed_step | 29/79 (2) | FAIL_floor_gt_1e-3 at step 31; last valid t = 150 (err 0.000895) | — | 38 | — | — | 93 | 346 | 6 | 15.2 | 0.557 | 32/32 |
| 10 | 4.334e-02 | failed_step | 0/39 (2) | nonfinite_before_solve at step 2; last valid t = 10 (err 0.000459) | — | 60 | — | — | 0 | 0 | 0 | — | 1.11 | 2/3 |
| 20 | 8.667e-02 | failed_start | 0/19 (3) | ramp step 3: nonfinite_before_solve at step None; last valid t = None (err —) | — | 61 | — | — | 0 | 0 | 0 | — | 2.23 | 2/3 |

**Converged solve (§4.4, ruling 8: ‖δ_k‖ ≤ 1e-12, or stall at ≤ 1e-9 with ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50):**

| M | status | steps at Δt | clause | err at T |
|---|---|---|---|---|
| 2 | failed_step | 4/199 | cap_hit | — |
| 5 | failed_step | 2/79 | cap_hit | — |
| 10 | failed_step | 0/39 | nonfinite_before_solve | — |

### RK3 ladder (instability = non-finite or err > 10 |u_ref|)

| M | Δt | status | steps | end | err at end | clause | acoustic CFL at t0 | f | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.334e-03 | ok | 400 | 400 | 0.000108 | - | 0.111 | 1200 | 7.67 |
| 1.25 | 5.417e-03 | ok | 320 | 400 | 0.000119 | - | 0.139 | 960 | 6.14 |
| 1.5 | 6.501e-03 | ok | 266 | 399 | 0.000143 | - | 0.167 | 798 | 5.09 |
| 2 | 8.667e-03 | ok | 200 | 400 | 0.000234 | - | 0.223 | 600 | 3.88 |
| 3 | 1.300e-02 | ok | 133 | 399 | 0.0006 | - | 0.334 | 399 | 2.61 |

### Corrected split ladder (Strang; acoustic CFL 0.9 substeps; f_heat beside f)

| M | status | intervals | err at T_M | T_M | f | f_heat | f + r·f_heat | f-equiv incl. CG (E26) | wall s | acoustic CFL at t0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ok | 400 | 0.000108 | 400 | 1200 | 1200 | 1234.9 | 1466 | 16.8 | 0.111 |
| 2 | ok | 200 | 0.000233 | 400 | 600 | 600 | 617.69 | 742.8 | 8.55 | 0.223 |
| 5 | ok | 80 | 0.00355 | 400 | 240 | 240 | 246.88 | 313.8 | 4.07 | 0.557 |
| 10 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 1.11 |
| 20 | not_run:ladder_step_exceeds_split_max | None | — | None | None | None | — | — | — | 2.23 |

Split at its own largest stable step (acoustic CFL 0.9, recomputed every step): ok, 38 steps, mean Δt = 10.5 Δt_RK3 (max 13.1), err at T 0.0254, f 114, f_heat 114, f + r·f_heat 117.62, wall 1.8 s. Measured r = t(f_heat)/t(f) = 0.0318.

### Table A — largest admissible Δt

| scheme | largest completed rung (M, Δt, steps at Δt) | smallest failed rung (M, clause) | acoustic CFL at the ceiling |
|---|---|---|---|
| ours | none (lowest rung fails) | 1×, FAIL_floor_gt_1e-3 at step 12 | — |
| RK3 | 3×, 1.300e-02, 133 | — (lower bound: ladder ends at 3) | 0.334 |
| split | 5×, 2.167e-02, 80 | 10×, not_run:ladder_step_exceeds_split_max; own largest step completes (mean 10.5 Δt_RK3, CFL 0.9) | 0.557 |

### Table B — order at T (p = ln(e2/e1)/ln(M2/M1))

| scheme | pair | e(M1) | e(M2) | order |
|---|---|---|---|---|
| ours (production) | 1→2 | — | — | — (a cell did not complete) |
| ours (production) | 2→5 | — | — | — (a cell did not complete) |
| ours (production) | 5→10 | — | — | — (a cell did not complete) |
| ours (converged) | 2→5 | — | — | — (a converged cell did not complete) |
| ours (converged) | 5→10 | — | — | — (a converged cell did not complete) |
| split | 1→2 | 0.000108 | 0.000233 | 1.11 |
| split | 2→5 | 0.000233 | 0.00355 | 2.97 |
| RK3 | h/2→h | 5.07e-05 | 0.000108 | 1.09 |
| RK3 | h→2h | 0.000108 | 0.000234 | 1.12 |

### Table C — cost and error (whole simulation t0 → T, start included)

Reference not converged (p ≤ 0.5): errors below are robustness-only; the cost-at-error columns are given for completeness, not as an accuracy verdict.

**C1/C2 — our curve at each comparator cell** (our f and wall at its error; our error at its f and wall):

| comparator cell | its err | its f / wall (f_heat, f + r·f_heat) | ours f at its err | ours wall at its err | our err at its f | our err at its wall |
|---|---|---|---|---|---|---|
| RK3 1× | 0.000108 | 1200 / 7.67 | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 |
| RK3 1.25× | 0.000119 | 960 / 6.14 | outside the curve: comparator error 0.000119, cost 960 | outside the curve: comparator error 0.000119, cost 960 | outside the curve: comparator error 0.000119, cost 960 | outside the curve: comparator error 0.000119, cost 960 |
| RK3 2× | 0.000234 | 600 / 3.88 | outside the curve: comparator error 0.000234, cost 600 | outside the curve: comparator error 0.000234, cost 600 | outside the curve: comparator error 0.000234, cost 600 | outside the curve: comparator error 0.000234, cost 600 |
| split 1× | 0.000108 | 1200 / 16.8 (1200, 1235) | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 | outside the curve: comparator error 0.000108, cost 1200 |
| split 2× | 0.000233 | 600 / 8.55 (600, 617.7) | outside the curve: comparator error 0.000233, cost 600 | outside the curve: comparator error 0.000233, cost 600 | outside the curve: comparator error 0.000233, cost 600 | outside the curve: comparator error 0.000233, cost 600 |
| split 5× | 0.00355 | 240 / 4.07 (240, 246.9) | outside the curve: comparator error 0.00355, cost 240 | outside the curve: comparator error 0.00355, cost 240 | outside the curve: comparator error 0.00355, cost 240 | outside the curve: comparator error 0.00355, cost 240 |
| split own× | 0.0254 | 114 / 1.8 (114, 117.6) | outside the curve: comparator error 0.0254, cost 114 | outside the curve: comparator error 0.0254, cost 114 | outside the curve: comparator error 0.0254, cost 114 | outside the curve: comparator error 0.0254, cost 114 |

(Our curve is empty: no production cell of this arm completed the window with ≥ 5 steps.)

**C1/C2 — comparator curves at each of our cells:**

| our cell | our err | our f / wall | RK3 f at it | split f at it | RK3 err at our f | split err at our f |
|---|---|---|---|---|---|---|

**C3 — same Δt.** End error at T (RK3 at M = 1 only) and the one-step error from t_s = t0 + 100 Δt_RK3 (oracle history from the reference states; measured against RK3 h/4 at t_s + Δt):

| M | ours at T | split at T | RK3 at T | ours one-step | split one-step (1 Strang step) | RK3 one-step (M substeps) |
|---|---|---|---|---|---|---|
| 1 | — | 0.000108 | 0.000108 | 2.06e-05 | 5.2e-06 | 5.2e-06 |
| 2 | — | 0.000233 |  | 6.08e-05 | 4.17e-05 | 2.07e-05 |
| 5 | — | 0.00355 |  | 0.000307 | 0.000231 | 3.62e-05 |
| 10 | — | — |  | failed_step | not_run:step_exceeds_split_max | 5.22e-05 |
| 20 | — | — |  | failed_step | not_run:step_exceeds_split_max | 7.03e-05 |

# E31 Stage 0 — the locked scheme on every case (report for Sanaa)

Spec: `spec/E31_spec.md` v2.2 with rulings 1–11 (`spec/E31_rulings.md`). Status 2026-10-13, 12:00 EDT: **Stage 0 complete** — every cell of every lane recorded. Final entries: lane K's cloud-linear 62× and lane DH's 74 H-family comparator cells. Tables regenerate from the entries with `python code/e31_tables.py`.

**Files.** Summary of Tables A, B, C, one row per (case, reconstruction): `report/stage0_summary_tables.md`, reproduced below. Full tables per (case, reconstruction): `report/stage0_tables.md`. Those hold the ladder tables, Table A per scheme, Table B pairs with e_ref beside every error, Table C1/C2/C3 in both directions, the hot bump's equal-time table, and the §4.3(b) re-check. Per-step columns of every cell (§4.4): `report/stage0_steps.md`. Normalized cells: `report/stage0_cells.json`.

**What was run.** Ours = Table 1 exactly: pe_pfloor, 6c in T form, stall2g, no band, the deterministic flag, float64, no clipping. The start is the interim ramp of §4.2. The runner is `code/e31_run.py`.
- **Ours:** 187 Stage-0 production / converged-solve cells. Lanes: R for H, S for S, K for K.
- **Comparators:** 466 cells. RK3 ladder {1, 1.25, 1.5, 2, 3}, the corrected split's ladder plus its own largest step, and the one-step comparators (lanes DH, DS, K). References are RK3 at Δt_RK3/4, with the Δt_RK3/2 check and the h/8 runs where ordered.
- **Arms:** linear upwind-5 on every case, plus WENO5-Z on the cloud, the blast and both Kelvin–Helmholtz states (Amendment 1). No comparison crosses arms; the tables refuse to mix them, and no cell was refused.

---

## Summary tables (generated, `report/stage0_summary_tables.md`)

### Table A — largest admissible Δt (summary)

| case | arm | ours: ceiling M (Δt, steps) | ours: next rung failing (clause) | acoustic CFL at ceiling | ours: lower rungs failing | RK3 ceiling | split ceiling (own max) |
|---|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 2250× (0.0063, 5) | 2600× (step 3: FAIL_floor_gt_1e-3) | 0.699 | — | 3× (lower bound) | 1800× (own max 6750.0× nonfinite) |
| Q1a_128 | linear upwind-5 | 540× (0.0125, 6) | 675× (step 2: cap_hit) | 1.03 | 10×, 20× | 3× (lower bound) | 400× (own max 450.0×) |
| HOT_64 | linear upwind-5 | 2000× (6.46e-05, 30) | 2450× (step 3: cap_hit) | 0.00516 | — | 3× (lower bound) | 9600× (own max 93000.0× nonfinite) |
| TGVL_128 | linear upwind-5 | 200× (0.0204, 5) | 245× (step 2: cap_hit) | 3.56 | — | 2× (2.5× fails) | 40× (own max 50.0×, 50.0×) |
| TGVL_64 | linear upwind-5 | 98× (0.04, 5) | 120× (step 2: cap_hit) | 3.46 | — | 2× (2.5× fails) | 20× (own max 25.0×, 25.0×) |
| TGVm_64 | linear upwind-5 | 122× (0.0333, 8) | 150× (step 8: FAIL_floor_gt_1e-3) | 3.03 | — | 2.5× (3× fails) | 20× (own max 36.4×, 36.4×) |
| KHr_64 | linear upwind-5 | 61× (0.0234, 5) | 100× (step 2: cap_hit) | 3.03 | — | 2× (2.5× fails) | 10× (own max 18.2×) |
| KHr_64 | WENO5-Z | 1× (0.000383, 399) | 1.4× (step 76: cap_hit) | 0.0497 | — | 2× (2.5× fails) | 10× (own max 18.2×) |
| KHm_64 | linear upwind-5 | 173× (0.0195, 5) | 200× (step 2: FAIL_floor_gt_1e-3) | 2.7 | — | 2× (2.5× fails) | 50× (own max 57.1×, 57.1×) |
| KHm_64 | WENO5-Z | 2× (0.000226, 199) | 3.2× (step 16: FAIL_floor_gt_1e-3) | 0.0312 | — | 2× (2.5× fails) | 50× (own max 57.1×, 57.1×) |
| SLABprm_64 | linear upwind-5 | 20× (0.0246, 19) | 32× (step 4: nonfinite) | 0.844 | — | 3× (lower bound) | 20× (own max 22.2×) |
| BLOBcm_64 | linear upwind-5 | 62× (0.00911, 5) | 75× (step 2: nonfinite_before_solve) | 1.47 | — | 2.5× (3× fails) | 20× (own max 36.4×) |
| BLOBcm_64 | WENO5-Z | none ≥ 5 steps | 1× (step 32: FAIL_floor_gt_1e-3) | — | — | 2.5× (3× fails) | 20× (own max 36.4×) |
| B2_64 | linear upwind-5 | none ≥ 5 steps | 1× (step 12: FAIL_floor_gt_1e-3) | — | — | 3× (lower bound) | 5× (own max 10.5×) |
| B2_64 | WENO5-Z | none ≥ 5 steps | 1× (step 201: FAIL_floor_gt_1e-3) | — | — | 3× (lower bound) | 5× (own max 10.5×) |

### Table B — order (summary)

| case | arm | e_ref at T | ours production pair orders | ours converged-solve pair orders | split pair orders | RK3 h/2→h, h→2h |
|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 2.29e-08 (h/8 bar; p -0.44) | 10→20 0.98; 20→50 1.00; 50→90 1.02 | — | 10→20 0.99; 20→50 1.10; 50→90 1.31 | h/2→h 0.79; h→2h 0.93 |
| Q1a_128 | linear upwind-5 | 1.62e-07 (h/8 bar; p -0.13) | 50→90 0.95 | — | 10→20 1.03; 20→50 0.95; 50→90 1.09 | h/2→h 0.93; h→2h 0.93 |
| TGVL_128 | linear upwind-5 | 6.52e-14 (p 2.99) | 2→5 -1.75; 5→10 2.11; 10→20 3.60 | 2→5 2.37; 5→10 2.96 | 2→5 1.83; 5→10 1.96; 10→20 1.94 | h/2→h 3.16; h→2h 3.02 |
| TGVL_64 | linear upwind-5 | 2.8e-12 (p 3.00) | 2→5 2.54; 5→10 2.80; 10→20 3.60 | 2→5 2.49; 5→10 2.88 | 2→5 2.00; 5→10 1.97; 10→20 1.93 | h/2→h 3.17; h→2h 3.03 |
| TGVm_64 | linear upwind-5 | 4.42e-12 (p 3.00) | 1→2 3.24; 2→5 1.35; 5→10 3.34 | 2→5 3.17; 5→10 3.33 | 1→2 2.16; 2→5 2.01; 5→10 2.02 | h/2→h 3.17; h→2h 3.02 |
| KHr_64 | linear upwind-5 | 3.93e-11 (p 2.90) | 1→2 2.17; 2→5 1.79; 5→10 2.21 | 2→5 2.12; 5→10 2.21 | 1→2 2.18; 2→5 2.04; 5→10 2.08 | h/2→h 3.08; h→2h 3.00 |
| KHr_64 | WENO5-Z | 4.49e-09 (h/8 bar; p 0.45) | — | — | 1→2 2.06; 2→5 1.99; 5→10 1.96 | h/2→h 1.24; h→2h 1.62 |
| KHm_64 | linear upwind-5 | 2.99e-10 (p 1.97) | 1→2 2.04; 2→5 1.62; 5→10 1.65 | 2→5 1.62; 5→10 1.65 | 1→2 2.00; 2→5 2.01; 5→10 2.00 | h/2→h 2.30; h→2h 2.71 |
| KHm_64 | WENO5-Z | 1.8e-07 (p 0.83) | 1→2 1.52 | — | 1→2 1.84; 2→5 1.93; 5→10 2.00 | h/2→h 1.47; h→2h 1.42 |
| SLABprm_64 | linear upwind-5 | 3.24e-06 (h/8 bar; p -0.20) | 1→2 1.47; 2→5 1.62; 5→10 0.71 | 2→5 1.62; 5→10 0.71 | 1→2 1.78; 2→5 0.73; 5→10 2.51 | h/2→h 0.90; h→2h 1.79 |
| BLOBcm_64 | linear upwind-5 | 2.91e-10 (p 3.00) | 1→2 1.92; 2→5 2.64; 5→10 3.81 | 2→5 2.64; 5→10 3.81 | 1→2 2.05; 2→5 2.11; 5→10 2.20 | h/2→h 3.17; h→2h 3.02 |
| BLOBcm_64 | WENO5-Z | 9.84e-09 (p 0.91) | — | — | 1→2 2.02; 2→5 2.04; 5→10 2.12 | h/2→h 1.52; h→2h 2.20 |
| B2_64 | linear upwind-5 | 2.21e-05 (h/8 bar; p 0.17) | — | — | 1→2 1.11; 2→5 2.97 | h/2→h 1.09; h→2h 1.12 |
| B2_64 | WENO5-Z | 1.21e-07 (p 2.47) | — | — | 1→2 3.04; 2→5 2.29 | h/2→h 2.71; h→2h 3.04 |

### Table C — cost and error (summary)

| case | arm | ours error at T (best / at ceiling) | RK3 at h: error, f | split at lowest rung: error, f | ours f at the split's error, ratio | C2: ours error at RK3's f / at the split's f | C2: split error at our f (each of our cells: M → split e / ours e) | C3 one-step at the lowest common M: ours / split / RK3 |
|---|---|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 1.58e-06 at 10× / 0.00031 at 2250× | 8.42e-08, 27000 | 10×: 8.24e-07, 2700 | outside the curve | out / 3.66e-06 | 10→out; 20→out; 50→0.22; 90→0.22; 450→0.172; 1000→0.0843; 1500→0.112; 2250→0.0407 | 10×: 1.36e-08 / 7.39e-09 / 1.28e-10 |
| Q1a_128 | linear upwind-5 | 5.75e-05 at 50× / 0.000572 at 540× | 6.36e-07, 8100 | 10×: 6.02e-06, 810 | outside the curve | out / out | 50→0.185; 90→0.16; 300→0.0628; 540→0.0357 | 10×: 3.35e-07 / 4.22e-07 / 4.45e-08 |
| TGVL_128 | linear upwind-5 | 3.08e-11 at 5× / 1.62e-06 at 200× | 4.06e-12, 1200 | 2×: 1.48e-08, 600 | 615, 1.03 | 8.71e-11 / 2.8e-08 | 2→out; 5→out; 10→out; 20→out; 40→0.357; 80→0.0876; 200→out | 2×: 2.21e-12 / 8.44e-10 / 1.2e-13 |
| TGVL_64 | linear upwind-5 | 1.29e-10 at 2× / — at 98× | 1.75e-10, 600 | 2×: 1.78e-07, 300 | 411, 1.37 | 1.51e-08 / out | 2→out; 5→out; 10→out; 20→out; 40→out | 2×: 1.73e-11 / 1.82e-08 / 6.51e-12 |
| TGVm_64 | linear upwind-5 | 2.1e-11 at 1× / — at 122× | 2.79e-10, 1200 | 1×: 8.25e-08, 1200 | 713, 0.59 | 4.67e-09 / 4.67e-09 | 1→out; 2→out; 5→out; 10→13.8; 20→4.32; 50→0.2; 100→out | 1×: 9.64e-14 / 5.24e-10 / 9.25e-13 |
| KHr_64 | linear upwind-5 | 1.54e-09 at 1× / — at 61× | 2.15e-09, 1200 | 1×: 1.26e-07, 1200 | 1227, 1.02 | 1.35e-07 / 1.35e-07 | 1→out; 2→out; 5→out; 10→0.879; 20→0.164; 50→out | 1×: 3.21e-11 / 7.85e-09 / 3.11e-11 |
| KHr_64 | WENO5-Z | 8.4e-08 at 1× / 8.4e-08 at 1× | 2.67e-08, 1200 | 1×: 2.16e-07, 1200 | outside the curve | out / out | 1→out | 1×: 2.78e-09 / 1.15e-08 / 2.55e-10 |
| KHm_64 | linear upwind-5 | 1.08e-08 at 1× / — at 173× | 4.32e-09, 1200 | 1×: 8.94e-07, 1200 | 633, 0.53 | 2.65e-07 / 2.65e-07 | 1→out; 2→out; 5→out; 10→3.44; 20→3.83; 50→0.274; 100→0.0127 | 1×: 9.11e-13 / 2.36e-08 / 5.36e-11 |
| KHm_64 | WENO5-Z | 1.23e-06 at 1× / 3.52e-06 at 2× | 3.85e-07, 1200 | 1×: 7.4e-07, 1200 | outside the curve | out / out | 1→out; 2→out | 1×: 1.49e-09 / 3.32e-08 / 8.62e-10 |
| SLABprm_64 | linear upwind-5 | 4.35e-05 at 1× / 0.000389 at 20× | 1.47e-05, 1200 | 1×: 1.47e-05, 1200 | outside the curve | 0.000614 / 0.000614 | 1→out; 2→out; 5→out; 10→0.0254; 20→0.0869 | 1×: 3.42e-10 / 1.56e-08 / 1.58e-08 |
| BLOBcm_64 | linear upwind-5 | 1.25e-09 at 1× / — at 62× | 1.83e-08, 1200 | 1×: 6.67e-07, 1200 | 761, 0.63 | 1.07e-07 / 1.07e-07 | 1→out; 2→out; 5→out; 10→2.41; 20→0.393; 50→0.0113 | 1×: 1.87e-10 / 3.29e-08 / 8.07e-10 |
| BLOBcm_64 | WENO5-Z | — | 2.47e-08, 1200 | 1×: 4.75e-07, 1200 | outside the curve | out / out | — | 1×: 1.95e-08 / 6e-08 / 1.89e-08 |
| B2_64 | linear upwind-5 | — | 0.000108, 1200 | 1×: 0.000108, 1200 | outside the curve | out / out | — | 1×: 2.06e-05 / 5.2e-06 / 5.2e-06 |
| B2_64 | WENO5-Z | — | 3.61e-06, 1200 | 1×: 3.59e-06, 1200 | outside the curve | out / out | — | 1×: 9.81e-07 / 4.05e-07 / 4.05e-07 |


Notes to Table A:
- The strong-heater ceiling is set by the window: any M above 2250 gives fewer than 5 steps on 13500 h. 2600× and 3000× fail anyway.
- Taylor–Green 128³: the bisection rung 245× runs but gives only 3 steps on 1200 h.
- Shocked cloud, linear: the bisection rung 62× completes (5 steps, acoustic CFL 1.46, error 8.26e-4 at t = 372). Bracket 62→75 = 1.21.
- RK3: no rung of {1, …, 3} fails on the heaters or the slab, so ≥ 3 is a lower bound there (DH: the error jumps at 3×).
- Split on the heaters (DH final): strong 1800× (2250× fails at step 4, finite but p < 0; its own CFL-0.9 step is non-finite); weak 400× (540–900× lie above the acoustic limit at t0; its own step completes, mean 450×); hot bump 9600× (10 800× non-finite; bracket 1.125; its own step is non-finite).
- Wall ratio t(f_heat)/t(f) of the split: 0.0157 / 0.0156 / 0.0279 (strong / weak / hot bump).
- The acoustic CFL of every rung is in the ladder tables. The two Taylor–Green grids reach their ceilings at acoustic CFL ≈ 3.5.

Notes to Table B: pairs follow J1, p = ln(e2/e1)/ln(M2/M1), at the common end time. For the heaters (no M = 1) the lowest available pairs are reported. The hot bump's pairs are at the largest common time (full tables). Where p ≤ 0.5 there is no formal e_ref and the h/8 bar is printed (strong heater 2.29e-8 at 9000 and 2.86e-8 at 13500; weak heater 1.62e-7 at 2700 and 1.91e-7 at 4050). The heaters are first order for every method (front band), and the order verdict is drawn from S and K.

Notes to Table C:
- Interpolation runs only between adjacent rungs of each ladder, log-log, never extrapolated.
- Cost along a ladder is not monotone in M near a ceiling. Where a value is bracketed twice, the cheapest cost (C1) or the smallest error (C2) is taken.
- "out" = outside the curve; the full tables print the comparator's error and cost there.
- In C2, "M → split e / ours e" is the split's error at our cell's f, divided by our error: below 1, the split is more accurate at equal cost.

**Hot bump** (each cell ends at its own 31 M Δt_cond; equal-time comparison per cell; e_ref from DH's check at that time, p = 3.05 at early times):

| M | ours: error, f | split same M: error, f | RK3 at h: error, f | ours ÷ split f / wall |
|---|---|---|---|---|
| 50 | 3.74e-6, 358 | 6.39e-5, 93 | 6.06e-10, 4650 | 3.85 / 5.40 |
| 100 | 8.36e-6, 377 | 1.05e-4, 93 | 2.81e-10, 9300 | 4.05 / 5.28 |
| 200 | 1.69e-5, 403 | 1.70e-4, 93 | 1.36e-10, 18600 | 4.33 / 5.61 |
| 500 | 3.59e-5, 455 | 2.94e-4, 93 | 5.25e-11, 46500 | 4.89 / 6.92 |
| 1000 | 5.78e-5, 519 | 4.24e-4, 93 | 2.66e-11, 93000 | 5.58 / 8.91 |
| 2000 | 8.65e-5, 585 | 5.79e-4, 93 | 1.53e-11, 186000 | 6.29 / 10.89 |

The split at the same Δt is 7–17× less accurate than ours and costs 4–6× less f. RK3 at h is 4–6 orders more accurate, at 13–318× our f.

---

## Reading (numbers only; verdicts are Sanaa's)

1. **Ceilings.**
   - Ours reaches 61–200× on the smooth linear cases, at acoustic CFL 2.7–3.6. That is 30–100× RK3's ceiling, 3.5–6× the split's ladder ceiling and 3.0–4.0× its own largest step.
   - Heaters: strong heater 2250× (window-limited), weak heater 540×, hot bump 2000×. These are 1.25×, 1.35× and 0.21× the split's ceiling (split: 1800×, 400×, 9600×).
   - The shock family is the exception. Ours holds 62× on the linear cloud but has **no admissible rung** on the WENO5-Z cloud or on the blast in either arm: each 1× cell fails late in its window on the floor clause.
2. **WENO5-Z is a reconstruction finding, not a runner fault.** It lowers our ceiling sharply against the linear twin on the same settings:
   - KHr 61× → 1×, KHm 173× → 2×, cloud 62× → none;
   - KHr 10× fails at its first ramp step (floor clause, 0.047·‖G0‖), reproduced bitwise in a fresh process.

   RK3 and the split are not affected the same way (their ceilings are unchanged between arms).
3. **Order.**
   - The converged-solve orders on the S/K linear cases are 2.4–3.8, not 4.
   - Lane S fitted Taylor–Green 128³: an O(Δt²) term (A·M², A = 4.6e-13 at 400 h) dominates up to ≈ 7×. It is neither reference-limited (errors ≥ 29·e_ref) nor solve-limited (every step accepted at ‖δ‖ ≤ 1e-12).
   - Production orders at small M are solve-floored (Taylor–Green 128³ 2→5 = −1.75).
   - Kelvin–Helmholtz largest Mach sits at 1.6 in both solves; its RK3 reference has p = 1.97.
   - Whether the O(Δt²) term is a one-time start defect is a Stage-1 question (oracle-start cells).
4. **Cost at equal error.**
   - Against the split's most accurate cell, ours costs 0.53–1.37× its f on the smooth and cloud linear cases. The split is 1–2 orders less accurate at equal Δt.
   - RK3 at h, at its own error, has an equal-error point on our curve on four cases: Taylor–Green 64³, P3, KHr linear and the linear cloud. There ours costs 3.07 / 2.03 / 4.05 / 1.61× its f and 8.95 / 5.83 / 11.29 / 4.67× its wall.
   - On every other case RK3 at h lies outside our curve, i.e. it is more accurate than every cell of ours.
   - On the heaters, the split's errors lie outside our curve as well, so no equal-error number exists.
5. **Error at equal cost (C2).** At the f of each of our cells, the split's interpolated error divided by ours:
   - **Above 1 (ours more accurate)** on P3 10/20× (13.8 / 4.3), KHm 10/20× (3.4 / 3.8) and the linear cloud 10× (2.4).
   - **Below 1 (split more accurate)** on the heaters (0.04–0.22 over every rung), Taylor–Green 128³ 40/80× (0.36 / 0.09), KHr 10/20× (0.88 / 0.16), the cloud 20/50× (0.39 / 0.01) and the slab.
   - At RK3-at-h's f (1200 on 64³), our interpolated error is 4.7e-9 (P3), 1.35e-7 (KHr), 2.65e-7 (KHm) and 1.07e-7 (cloud), against RK3's 2.8e-10 / 2.2e-9 / 4.3e-9 / 1.8e-8.

---

## Checks

- **f-count law (spec §2):** held on 11 384 of 11 396 recorded steps and ramp steps (187 cells). The 12 exceptions are all failed steps that stopped early.
- **Totals:** f and wall = start + steps in every cell (asserted).
- **Identity (§4.3):** hot bump 200/500/1000× are bitwise identical to the weekend `C1_pf_tsr` cells on every ramp step and step (36/37/38 compared). Taylor–Green 128³ 120× matches its weekend cell on passes over all nine steps (lane S).
- **Reset audit (ruling 7, §4.3(a)):** code reading, quantity by quantity, plus fresh-process bitwise replay of 27 steps in 5 cells: no Δt-dependent state survives a change of step size. The reset routine writes one log line at every change of size.
- **§4.3(b) re-check (from the logs, no reruns):** 15 of 187 Stage-0 cells are flagged, with reasons:
  - hot bump 500/1000/2000/2450×: the t0 = 0 start layer; e_est decays monotonically by 5–17× per step;
  - slab (6 cells): known plane-scale limiter flips;
  - Taylor–Green 64³ 5× (2 cells): e_est drops 11× from step 3 to 4;
  - KHr WENO5-Z 2× under the converged solve: pass cap.

  No reset is missing, so nothing was rerun. Per-step numbers are in `stage0_steps.md`.
- **Deferred passes (Amendment 2):** 1695 in the steps and 71 in the ramp steps, over all cells. Per cell and per step in the ladder and step tables.
- **Reference checks:** p = log2(R − 1) is printed with every table. Where p ≤ 0.5 (strong and weak heater, slab, blast linear, KHr WENO5-Z) no formal e_ref is printed: the h/8 bar (|u(h/4) − u(h/8)| at T) stands beside the errors instead.

## Deviations from Table 1 and declared interpretations

- **J1** pair orders for non-doubling rungs, and the lowest available pairs where there is no M = 1.
- **J2** references rerun when not qualifying.
- **J3** one-step history from the reference states.
- **Ruling 8:** Table B's scheme orders use the converged solve; the former tight-target cells are quarantined in `results/<lane>/quarantine/tight_superseded_20261012/` (kept, not used).
- **Rulings 9–11:** SBDF2 stays inside the ramp; e_est stays as coded, including the Taylor node on the first ramp step.
- **Windows:** floor(window/M) intervals; for non-divisor rungs the error is at floor(window/M)·M (stated in the ladder tables).
- **Extended-window cells** also save the base-window end state, which is scored as the base-window error.
- **Scored afterwards:** heater and hot-bump errors from saved end states (`e31_rescore.py`, the same scheme norm, checked bitwise against in-run errors).
- **None.** No element of Table 1 was changed in any Stage-0 cell.

## Known failures (spec §4.4)

- **Weak heater:** 10× fails at step 198 (floor 0.53·‖G0‖) and 20× at step 19 (divergence guard, ‖G1‖ = 453·‖G0‖), the limiter cycle.
- **Blast:** no admissible rung in either arm.
- **Shocked cloud WENO5-Z:** no admissible rung.
- **Slab:** robustness only, reference not converged; plane-scale limiter flips.
- **Taylor–Green sustained ceiling:** 200× on 1200 h.

## Questions for Sanaa (also in LOG.md)

1. The O(Δt²) term in the converged-solve orders on the smooth cases (Taylor–Green 128³ A·M² up to ≈ 7×): to be separated into start defect and per-step source by Stage 1's oracle cells.
2. WENO5-Z collapses our ceiling on the KH and cloud states while RK3 and the split keep theirs: a reconstruction finding for the scheme's Newton solve (floor/pass-cap clauses).
3. The Hermite-start e_est (provisional Stage-1 measurement). The candidate uses the first-step fallback with the Taylor node, per the spec text; ŝ/e_est at acceptance was 2.7e-3 / 1.4e-3 / 1.1e-4 at 10/20/40×. Solving step 1 to convergence instead (`+hermconv`, Taylor–Green 128³) changes the end error at 400 h by +1.2e-4 / −1.6e-2 / −1.6e-4 relative: 2.835e-10 → 2.836e-10, 2.476e-9 → 2.437e-9, 4.367e-8 → 4.366e-8. The early acceptance costs at most 1.6 % of the end error.
4. The strong-heater one-step errors 1.36e-8 / 2.05e-7 / 3.55e-7 / 1.62e-6 at 10/20/50/90× do not follow a power law (local orders 3.91, 0.60, 2.59). The converged-solve twins give the same errors to 4 digits: ratio 1.0000 / 1.0000 / 1.0000 / 0.9998, updates converged to ‖δ‖ ≈ 2–7e-14 in 4–6 passes. **So it is not a solve floor.**
   - RK3, run with M substeps from the same reference state (lane DH), shows the same flattening between 20× and 50×: 1.28e-10 / 3.29e-9 / 3.63e-9 / 8.76e-9 at 10/20/50/90×, local orders 4.7, 0.1, 1.5.
   - The split's one-step errors do not flatten: 7.4e-9 / 6.5e-8 / 7.3e-7 / 3.4e-6, orders 3.1, 2.6, 2.6.
   - So the irregularity is shared by RK3 and ours from the same states (t_s − M … t_s + M across the heater front). It is not a property of our solve.
   - Whether it reflects the reference itself at these short times cannot be decided from the window-end bar (reference check p = −0.44 at 9000, h/8 bar 2.29e-8): that bar is an accumulated error at 9000, not an error at t_s ± M.

**Stop.** Tables A, B, C to Sanaa. Provisional Stage-1/2 pre-runs, labelled "provisional - Stage 0 not yet signed off", are not part of this report.

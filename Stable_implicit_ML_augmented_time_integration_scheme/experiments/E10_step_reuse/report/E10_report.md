# Reusing what the step already computes: report

**Status (2026-10-06, 20:05 EDT).**
- The matrix is complete (chain job 25090311, 18:57–19:55 EDT, plus its queued successor 25090494). The gate passed, and all 5 cells are recorded.
- The rerun of every new-scheme test with the best reuse combination was released after the matrix. It runs as job 25093103 (one detached self-resubmitting chain, `results/rerun_best`; see "Rerun stage" below).
- The slope is a finite difference (c = 1e-7) everywhere.
- Answer check: by user ruling (2026-10-06), the ERROR-RELATIVE check decides: ‖u − u_baseline‖ ≤ 0.1 × the baseline's one-step error, from the same state. The spec's check and the correction-relative check are shown next to it.

## Verdict
1. **Answers.** Every reuse combination passes the deciding check on every step of both heater cells and on Taylor–Green. The largest difference is 0.04 (heater) and 0.097 (Taylor–Green) of the one-step error.
   - **One failure:** items 1+2+4b on the shocked blast. At step 2 its answer is 1.30 one-step errors away from the baseline's.
   - At that step its true residual converged to the same level as the baseline's (‖G‖/‖G⁰‖ = 5.5e-7). Every other step of that run is below 3e-5.
   - So two points satisfy the stop rule while lying about 3e-6 apart. A likely cause is the blast's limiter switching making G flat in some directions. This is a hypothesis; it was not tested.
2. **f per step.**
   - Item 3 (one FD product per vector) gives most of the saving. On the heaters, items 1+2+3+5 cut f per step from 43.6 to 25.2 at 20× (−42%), and from 54.6 to 30.3 at 30× (−45%).
   - Over 50 steps at 20×, it cuts from 45.8 to 24.9.
3. **Wall time.** It improves much less than f, because item 2 adds passes and Krylov vectors, and each vector costs a 5-solve CG preconditioner.
   - Weak heater 20×: 70.8 → 61.0 t_f per step (−14%). RK3 needs 60.
   - Weak heater 30×: 90.9 → 74.4 (−18%, all items with 4b), against RK3's 90.
   - 50 steps at 20×: 74.8 → 60.4 (−19%).
   - Taylor–Green 64³ M = 2: no wall gain. Best is item 1 alone, 75.9 vs 76.7. Items 1+2+3+5 reach 81.7.
   - Blast 64³ M = 1: best reuse is item 1 alone, 78.9 vs 85.8. Items 1+2+3+5 are worse (113.7), with 7.7 passes. The one-tight-pass run with error-based stop (production arm S2) is cheapest there, at 62.1.
4. **Item 1 alone** always saves f (6–10 per step), and never changes passes.
5. **Item 2 alone** costs MORE than item 1 on every cell. The linear passes only continue the linear solve. The nonlinear (chord) remainder is seen only when a true residual is taken, so passes go up: 3 → 4.5–5.1 on the heaters, 3 → 5 on Taylor–Green, 4.6 → 6.6 on the blast.
6. **Recycling (4a) never pays.** Its refresh (2k or k f) costs more than it saves at every k. **Warm start (4b)** cuts ‖G⁰‖ by about 20–30% on the blast, but saves no work.
7. **Item 5** removes 0.9 f per step, and changes the mean passes by −0.3 to +1.1. With item 3 it lowers the wall time on the heaters and on Taylor–Green, but not on the blast (113.7 vs 92.7).
8. **Kept-space cap.** The cap (59 pairs at 128³) was hit in 8 of 530 variant-steps, all with recycling at k = 10 or 20 on the 30× heater cell. The vectors beyond the cap were used in that pass but not kept.

## Gate (weak heater 128³, 20×, one step): PASS
| check | value | threshold |
|---|---|---|
| item 1 relation A z_j = (V H̄ + C B) e_j (fresh FD products; storage check only, lesson L008) | 9.7e-17 | 1e-12: pass |
| item 1 additivity ‖A(Zy) − (AZ)y‖/‖(AZ)y‖: actual y; 3 random y | 1.8e-5; 3.5e-5, 1.2e-4, 3.6e-4 | reported |
| item 1 one-step answer: ÷‖u‖ (spec) / ÷ correction | 9.0e-14 / 1.1e-8 | 10 τ_stop = 6.6e-7: pass |
| item 2 identity, pass 1 (mismatch / its round-off floor) | 3.2e-11 / 2.5e-11 | 1e-10: pass (the floor clause was not needed) |
| item 2 chord defect, pass 1: N part, Ṅ part (÷ ‖G^k‖) | 8.8e-4, 8.2e-4 | reported |
| item 5 ‖G⁰_extrap − G⁰_true‖/‖G⁰_true‖ | 4.0e-3 | reported |
| z_L extreme (Arnoldi on Δt L) | −21.9 | – |
| item 3 ρ_lag predicted: spec formula; scalar model at z_L = 0; at z_L = −21.9 | 1.6e-3; 1.8e-3; 5.1e-3 | – |
| measured per-pass contraction: baseline; item 1; items 1+3 | 1.7e-3, 1.7e-3, 2.3e-2; 1.7e-3, 1.8e-3, 2.3e-2; 4.6e-3, 2.3e-2, 6.1e-3 | – |

The identity mismatch at later passes rises to 2e-8 and then 1e-5 relative. It stays within about 1.5× its round-off floor, because ‖G^k‖ is then 1e-4 to 1e-6 of ‖G⁰‖. The absolute mismatch is constant.

## Per-cell gate numbers (step 1 of each cell; item-1 run; first restart cycle)
| cell | relation max | additivity, actual y / max of 4 | item-1 chord defect, median / max | baseline per-pass contraction (median) | items 1+2 chord-step contraction | items 1+2+3 chord-step contraction | ρ_lag predicted: spec ; scalar z_L = 0 ; scalar z_L = ext (z_L) |
|---|---|---|---|---|---|---|---|
| weak heater 128³, 20× | 9.8e-17 | 1.8e-5 / 3.6e-4 | 1.7e-3 / 3.8e-2 | 1.9e-3 | 1.8e-3 | 4.5e-3 | 1.6e-3 ; 1.8e-3 ; 5.1e-3 (−21.9) |
| weak heater 128³, 30× | 1.0e-16 | 1.1e-5 / 4.5e-4 | 3.6e-3 / 1.0 | 3.7e-3 | 3.7e-3 | 1.3e-2 | 3.4e-3 ; 4.2e-3 ; 5.3e-3 (−32.8) |
| Taylor–Green 64³, M = 2 | 8.3e-17 | 5.3e-7 / 1.8e-5 | 4.8e-3 / 1.3e-2 | 4.8e-3 | 4.8e-3 | 6.1e-3 | FD route 5.1e-3 ; 6.6e-3 ; 2.5e-2. AD route 1.3e-2 ; 2.0e-2 ; 4.2e-2 (−2.31) |
| shocked blast 64³, M = 1 | 8.0e-17 | 6.5e-8 / 1.6e-6 | 3.4e-2 / 1.4e-1 | 3.4e-2 | 3.4e-2 | 3.4e-2 | 1.3e-2 ; 2.1e-2 ; 3.5e-2 (−1.07) |

**Reading the contraction table.**
- The baseline's per-pass contraction equals the item-1 chord defect on every cell. So the pass count is set by how far the frozen A is from the true Jacobian, not by τ_in.
- The lag's extra contraction is the items 1+2+3 value minus the items 1+2 value:
  - heater 20×: +2.7e-3, inside the predicted range of 1.6–5.1e-3;
  - heater 30×: +9.6e-3, about 2× above the highest prediction of 5.3e-3;
  - Taylor–Green: +1.3e-3, below every prediction (5e-3 to 4e-2);
  - blast: not measurable, because the chord defect (3.4e-2) dominates.

**Additivity.**
- On the blast and on Taylor–Green it is 1e-6 to 2e-5, far below E8's 0.12–0.15 on the blast.
- E8 used white-noise directions. Here the directions are the preconditioned Krylov vectors, which are smooth and avoid the flat-stencil WENO switching.
- So the coordinator's concern that non-additivity could erase the item-1/2 savings on the blast does not materialise for the vectors the solver actually uses.

## Variant × cell (means over each cell's steps; the three answer checks side by side; full 27-column table in report/E10_tables.md)

Item key: 1 = keep the Krylov space across passes; 2 = linear residual between true residuals; 3 = one FD product per vector (lagged slope Jacobian); 4a = recycling with k vectors; 4b = warm start from the last correction; 5 = extrapolated pass-0 slope. "diff" = ‖u_variant − u_baseline‖ at each step, both from the same state.

### Weak heater 128³, 20×, 10 steps (RK3 = 60 t_f/step)

Baseline one-step error (step 1) 2.15e-08; τ_stop at step 1 6.9e-08; t_f = 44.13 ms.

| reuse items | f/step (base / slope / product 1 / product 2 / refresh) | t_f per step (wall) | passes mean / max | new Krylov vectors / step | max diff ÷ B one-step error (≤ 0.1, DECIDES) | max diff ÷ ‖u‖ (≤ 10 τ, spec) | max diff ÷ correction (≤ 10 τ) | max err / err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 43.6 (4.0 / 4.0 / 17.8 / 17.8 / 0.0) | 70.8 | 3.0 / 3 | 14.7 | – | – | – | – |
| 1 | 37.2 (4.0 / 4.0 / 14.6 / 14.6 / 0.0) | 69.6 | 3.0 / 3 | 14.6 | 1.1e-05 pass | 1.4e-12 pass | 1.6e-07 pass | 1.00000 |
| 1+2 | 50.2 (4.0 / 4.0 / 21.1 / 21.1 / 0.0) | 96.3 | 4.5 / 5 | 21.1 | 2.7e-05 pass | 3.4e-12 pass | 3.9e-07 pass | 1.00000 |
| 1+2+5 | 56.7 (4.0 / 3.1 / 24.8 / 24.8 / 0.0) | 112.4 | 4.9 / 5 | 24.8 | 0.00057 pass | 7e-11 pass | 8.2e-06 **FAIL** | 1.00002 |
| 1+2+3 | 27.2 (4.0 / 4.0 / 19.2 / 0.0 / 0.0) | 65.7 | 4.6 / 5 | 19.2 | 0.0001 pass | 1.2e-11 pass | 1.5e-06 **FAIL** | 1.00000 |
| 1+2+3+5 | 25.2 (4.0 / 3.1 / 18.1 / 0.0 / 0.0) | 61.0 | 4.6 / 5 | 18.1 | 0.00054 pass | 6.7e-11 pass | 7.8e-06 **FAIL** | 1.00002 |
| 1+2+4a (k=5) | 58.8 (4.0 / 4.0 / 20.9 / 20.9 / 9.0) | 112.1 | 4.3 / 5 | 20.9 | 0.0001 pass | 1.3e-11 pass | 1.5e-06 **FAIL** | 1.00000 |
| 1+2+4a (k=10) | 69.2 (4.0 / 4.0 / 21.4 / 21.4 / 18.4) | 133.1 | 4.1 / 5 | 21.4 | 2.2e-05 pass | 2.7e-12 pass | 3.2e-07 pass | 1.00000 |
| 1+2+4a (k=20) | 100.4 (4.0 / 4.0 / 28.0 / 28.0 / 36.4) | 208.6 | 4.3 / 5 | 28.0 | 0.00014 pass | 1.7e-11 pass | 2e-06 **FAIL** | 1.00000 |
| 1+2+4b | 50.8 (4.1 / 4.1 / 21.3 / 21.3 / 0.0) | 96.2 | 4.7 / 5 | 21.3 | 0.00027 pass | 3.3e-11 pass | 3.8e-06 **FAIL** | 1.00000 |
| 1+2+3+4a (k=5)+5 | 30.1 (4.0 / 3.1 / 18.5 / 0.0 / 4.5) | 74.2 | 4.5 / 5 | 18.5 | 0.0005 pass | 6.2e-11 pass | 7.3e-06 **FAIL** | 1.00002 |
| 1+2+3+4a (k=10)+5 | 35.9 (4.0 / 3.1 / 19.8 / 0.0 / 9.0) | 91.4 | 4.7 / 5 | 19.8 | 0.00045 pass | 5.6e-11 pass | 6.5e-06 **FAIL** | 1.00002 |
| 1+2+3+4a (k=20)+5 | 47.5 (4.4 / 3.5 / 21.8 / 0.0 / 17.8) | 127.3 | 5.1 / 10 | 21.8 | 0.04 pass | 5e-09 pass | 0.00059 **FAIL** | 1.00019 |
| 1+2+3+4b+5 | 26.7 (4.3 / 3.4 / 19.0 / 0.0 / 0.0) | 64.0 | 5.2 / 6 | 19.0 | 0.00031 pass | 3.9e-11 pass | 4.5e-06 **FAIL** | 1.00001 |
| one tight pass, S2 stop | 52.8 (3.0 / 3.0 / 23.4 / 23.4 / 0.0) | 86.6 | 2.0 / 2 | 19.5 | 0.0044 pass | 5.4e-10 pass | 6.3e-05 **FAIL** | 1.00001 |

### Weak heater 128³, 30×, 10 steps (RK3 = 90 t_f/step)

Baseline one-step error (step 1) 1.25e-07; τ_stop at step 1 8.13e-08; t_f = 44.14 ms.

| reuse items | f/step (base / slope / product 1 / product 2 / refresh) | t_f per step (wall) | passes mean / max | new Krylov vectors / step | max diff ÷ B one-step error (≤ 0.1, DECIDES) | max diff ÷ ‖u‖ (≤ 10 τ, spec) | max diff ÷ correction (≤ 10 τ) | max err / err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 54.6 (4.1 / 4.1 / 23.2 / 23.2 / 0.0) | 90.9 | 3.1 / 4 | 20.0 | – | – | – | – |
| 1 | 48.2 (4.1 / 4.1 / 20.0 / 20.0 / 0.0) | 94.9 | 3.1 / 4 | 20.0 | 1.8e-05 pass | 1.3e-11 pass | 7e-07 pass | 1.00000 |
| 1+2 | 74.0 (4.1 / 4.1 / 32.9 / 32.9 / 0.0) | 156.6 | 5.1 / 6 | 32.9 | 1.2e-05 pass | 9e-12 pass | 5e-07 pass | 1.00000 |
| 1+2+5 | 79.1 (4.1 / 3.2 / 35.9 / 35.9 / 0.0) | 171.4 | 4.8 / 5 | 35.9 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+3 | 39.6 (4.9 / 4.9 / 29.8 / 0.0 / 0.0) | 108.3 | 5.9 / 6 | 29.8 | 5.4e-05 pass | 3.9e-11 pass | 2.2e-06 **FAIL** | 1.00000 |
| 1+2+3+5 | 30.3 (4.2 / 3.3 / 22.8 / 0.0 / 0.0) | 79.3 | 4.8 / 6 | 22.8 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+4a (k=5) | 90.2 (4.2 / 4.2 / 36.4 / 36.4 / 9.0) | 195.2 | 5.1 / 6 | 36.4 | 0.0001 pass | 7.5e-11 pass | 4.2e-06 **FAIL** | 1.00000 |
| 1+2+4a (k=10) | 107.4 (4.2 / 4.2 / 40.2 / 40.2 / 18.6) | 239.5 | 5.2 / 6 | 40.2 | 0.00015 pass | 1.1e-10 pass | 6.3e-06 **FAIL** | 1.00000 |
| 1+2+4a (k=20) | 139.2 (4.8 / 4.8 / 46.6 / 46.6 / 36.4) | 307.1 | 5.7 / 7 | 46.6 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+4b | 68.0 (4.0 / 4.0 / 30.0 / 30.0 / 0.0) | 138.4 | 4.9 / 5 | 30.0 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+3+4a (k=5)+5 | 35.8 (4.2 / 3.3 / 23.8 / 0.0 / 4.5) | 95.4 | 4.7 / 6 | 23.8 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+3+4a (k=10)+5 | 43.4 (4.4 / 3.5 / 26.4 / 0.0 / 9.1) | 120.5 | 4.8 / 6 | 26.4 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+3+4a (k=20)+5 | 57.7 (4.6 / 3.7 / 31.2 / 0.0 / 18.2) | 174.1 | 5.2 / 6 | 31.2 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| 1+2+3+4b+5 | 29.3 (4.2 / 3.3 / 21.8 / 0.0 / 0.0) | 74.4 | 5.0 / 6 | 21.8 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |
| one tight pass, S2 stop | 76.4 (3.5 / 3.5 / 34.7 / 34.7 / 0.0) | 128.1 | 2.5 / 3 | 29.9 | 0.015 pass | 1.1e-08 pass | 0.00058 **FAIL** | 1.00002 |

**Note on the 30× cell.** Many variants share the same maxima (0.015 / 1.1e-8 / 5.8e-4). All of them come from step 8.
- There the BASELINE stopped on the stop rule's 10×-floor clause at ‖G‖/‖G⁰‖ = 7.6e-6, a stall above the 1e-6 target but not flagged as stalled (the floor is below 1e-4 ‖G⁰‖).
- Items 1 and 1+2 stalled the same way and match the baseline to 1e-5.
- The others converged further, so they differ from the baseline's looser answer by 0.015 one-step errors.
- On every other step the largest value is 8e-4. The same stall explains the item-1 chord-defect maximum of 1.0.

### Taylor–Green 64³, M = 2, 10 steps (RK3 = 6 t_f/step)

Baseline one-step error (step 1) 2.33e-10; τ_stop at step 1 2.31e-07; t_f = 6.00 ms.

| reuse items | f/step (base / slope / product 1 / product 2 / refresh) | t_f per step (wall) | passes mean / max | new Krylov vectors / step | max diff ÷ B one-step error (≤ 0.1, DECIDES) | max diff ÷ ‖u‖ (≤ 10 τ, spec) | max diff ÷ correction (≤ 10 τ) | max err / err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 40.0 (4.0 / 4.0 / 16.0 / 16.0 / 0.0) | 76.7 | 3.0 / 3 | 13.0 | – | – | – | – |
| 1 | 34.0 (4.0 / 4.0 / 13.0 / 13.0 / 0.0) | 75.9 | 3.0 / 3 | 13.0 | 0.0029 pass | 1.1e-12 pass | 9e-09 pass | 1.00013 |
| 1+2 | 52.0 (4.0 / 4.0 / 22.0 / 22.0 / 0.0) | 125.2 | 5.0 / 5 | 22.0 | 0.005 pass | 1.8e-12 pass | 1.5e-08 pass | 1.00137 |
| 1+2+5 | 49.7 (4.0 / 3.1 / 21.3 / 21.3 / 0.0) | 120.2 | 5.0 / 5 | 21.3 | 0.035 pass | 1.3e-11 pass | 1.1e-07 pass | 1.00321 |
| 1+2+3 | 27.0 (4.0 / 4.0 / 19.0 / 0.0 / 0.0) | 86.9 | 5.0 / 5 | 19.0 | 0.063 pass | 2.3e-11 pass | 1.9e-07 pass | 1.00238 |
| 1+2+3+5 | 25.2 (4.0 / 3.1 / 18.1 / 0.0 / 0.0) | 81.7 | 4.7 / 5 | 18.1 | 0.065 pass | 2.4e-11 pass | 2e-07 pass | 1.00233 |
| 1+2+4a (k=5) | 59.6 (4.0 / 4.0 / 20.8 / 20.8 / 10.0) | 139.6 | 5.0 / 5 | 20.8 | 0.0087 pass | 3.2e-12 pass | 2.6e-08 pass | 1.00198 |
| 1+2+4a (k=10) | 66.2 (4.0 / 4.0 / 20.0 / 20.0 / 18.2) | 152.9 | 4.9 / 5 | 20.0 | 0.047 pass | 1.7e-11 pass | 1.4e-07 pass | 1.00112 |
| 1+2+4a (k=20) | 85.4 (4.0 / 4.0 / 20.4 / 20.4 / 36.6) | 200.0 | 4.9 / 5 | 20.4 | 0.097 pass | 3.5e-11 pass | 2.9e-07 pass | 1.00235 |
| 1+2+4b | 45.4 (4.1 / 4.1 / 18.6 / 18.6 / 0.0) | 106.2 | 4.2 / 5 | 18.6 | 0.065 pass | 2.4e-11 pass | 2e-07 pass | 1.00082 |
| one tight pass, S2 stop | 83.4 (4.6 / 4.6 / 37.1 / 37.1 / 0.0) | 164.6 | 3.6 / 4 | 30.8 | 0.084 pass | 3.1e-11 pass | 2.5e-07 pass | 1.00003 |

### Shocked blast 64³, M = 1, 10 steps (RK3 = 3 t_f/step)

Baseline one-step error (step 1) 2.27e-06; τ_stop at step 1 6.5e-07; t_f = 6.33 ms.

| reuse items | f/step (base / slope / product 1 / product 2 / refresh) | t_f per step (wall) | passes mean / max | new Krylov vectors / step | max diff ÷ B one-step error (≤ 0.1, DECIDES) | max diff ÷ ‖u‖ (≤ 10 τ, spec) | max diff ÷ correction (≤ 10 τ) | max err / err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 48.0 (5.6 / 5.6 / 18.4 / 18.4 / 0.0) | 85.8 | 4.6 / 5 | 13.8 | – | – | – | – |
| 1 | 38.0 (5.6 / 5.6 / 13.4 / 13.4 / 0.0) | 78.9 | 4.6 / 5 | 13.4 | 4.5e-07 pass | 5.8e-12 pass | 1.3e-08 pass | 1.00000 |
| 1+2 | 54.0 (5.6 / 5.6 / 21.4 / 21.4 / 0.0) | 121.6 | 6.6 / 7 | 21.4 | 8.4e-07 pass | 1.1e-11 pass | 2.4e-08 pass | 1.00000 |
| 1+2+5 | 61.7 (6.0 / 5.1 / 25.3 / 25.3 / 0.0) | 143.8 | 7.7 / 9 | 25.3 | 3.1e-05 pass | 3.9e-10 pass | 8.6e-07 pass | 1.00000 |
| 1+2+3 | 31.5 (5.6 / 5.6 / 20.3 / 0.0 / 0.0) | 92.7 | 6.6 / 7 | 20.3 | 4e-06 pass | 5.1e-11 pass | 1.1e-07 pass | 1.00000 |
| 1+2+3+5 | 35.8 (6.0 / 5.1 / 24.7 / 0.0 / 0.0) | 113.7 | 7.7 / 8 | 24.7 | 3.1e-05 pass | 3.9e-10 pass | 8.6e-07 pass | 1.00000 |
| 1+2+4a (k=5) | 70.4 (5.6 / 5.6 / 24.6 / 24.6 / 10.0) | 162.8 | 6.6 / 7 | 24.6 | 9.4e-07 pass | 1.2e-11 pass | 2.7e-08 pass | 1.00000 |
| 1+2+4a (k=10) | 79.8 (5.6 / 5.6 / 25.0 / 25.0 / 18.6) | 185.8 | 6.6 / 7 | 25.0 | 9.2e-07 pass | 1.2e-11 pass | 2.7e-08 pass | 1.00000 |
| 1+2+4a (k=20) | 98.2 (5.6 / 5.6 / 25.2 / 25.2 / 36.6) | 231.7 | 6.7 / 8 | 25.2 | 9.3e-07 pass | 1.2e-11 pass | 2.7e-08 pass | 1.00000 |
| 1+2+4b | 50.6 (5.3 / 5.3 / 20.0 / 20.0 / 0.0) | 112.9 | 6.4 / 9 | 20.0 | 1.3 **FAIL** | 1.6e-05 **FAIL** | 0.036 **FAIL** | 1.00000 |
| one tight pass, S2 stop | 32.8 (3.2 / 3.2 / 13.2 / 13.2 / 0.0) | 62.1 | 2.2 / 3 | 11.0 | 0.029 pass | 3.8e-07 pass | 0.0009 **FAIL** | 1.00143 |

### Weak heater 128³, 20×, 50 steps: baseline + best by the spec check (RK3 = 60 t_f/step)

Baseline one-step error (step 1) 2.15e-08; τ_stop at step 1 6.42e-08; t_f = 44.12 ms.

| reuse items | f/step (base / slope / product 1 / product 2 / refresh) | t_f per step (wall) | passes mean / max | new Krylov vectors / step | max diff ÷ B one-step error (≤ 0.1, DECIDES) | max diff ÷ ‖u‖ (≤ 10 τ, spec) | max diff ÷ correction (≤ 10 τ) | max err / err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 45.8 (4.0 / 4.0 / 18.9 / 18.9 / 0.0) | 74.8 | 3.0 / 4 | 15.7 | – | – | – | – |
| 1+2+3+5 | 24.9 (4.0 / 3.0 / 17.8 / 0.0 / 0.0) | 60.4 | 4.7 / 5 | 17.8 | 0.0082 pass | 1e-09 pass | 0.00011 **FAIL** | 1.00002 |


## f floor of the all-items variant
| cell | variant | f/step | n_tot (new vectors/step) | 4 + 2 n_tot | 4 + n_tot | refresh f | baseline f/step | RK3 (3M) |
|---|---|---|---|---|---|---|---|---|
| heater 20× | 1+2+3+4b+5 | 26.7 | 19.0 | 42.0 | 23.0 | 0 | 43.6 | 60 |
| heater 20× | 1+2+3+4a (k=5)+5 | 30.1 | 18.5 | 41.0 | 22.5 | 4.5 | 43.6 | 60 |
| heater 30× | 1+2+3+4b+5 | 29.3 | 21.8 | 47.6 | 25.8 | 0 | 54.6 | 90 |
| heater 30× | 1+2+3+4a (k=5)+5 | 35.8 | 23.8 | 51.6 | 27.8 | 4.5 | 54.6 | 90 |
| heater 20×, 50 steps | 1+2+3+5 | 24.9 | 17.8 | 39.7 | 21.8 | 0 | 45.8 | 60 |

- My reading of the spec's arithmetic: two true residuals of 2 f each, plus 2 f (or, with item 3, 1 f) per new Krylov vector.
- The all-items variant sits 3–4 f above 4 + n_tot. That gap is the extra true residuals after acceptances that failed, minus item 5's 1 f.
- At 20× its f is below RK3's 60 f. Its wall time per step (61–64 t_f) is not, because everything other than f costs about 35–40 t_f per step: preconditioner CG solves, L applications and orthogonalisation.

## Item 6 (measure only): would accepting on ‖G̃‖ + the previous pass's remainder change acceptance?
- Weak heater: 3–44% of acceptance checks would decide differently. Cheap-accepts/true-rejects, the dangerous kind, occur 0–9 times per 30–39 checks.
- Taylor–Green: 0–10%, except items 1+2+4b at 52%.
- Blast: 36–47%, split evenly between the two kinds.
- The ratio of true to cheap has a median of 1.00, but its range is 1e-3 to 9e2.
- So the cheap quantity is not a safe acceptance test, and the last slope evaluation should stay. The full table is in report/E10_tables.md, section 4.

## Best combination under each check (weak heater 20×, 10 steps; lowest mean counted cost; reuse variants only)
| check | winner | mean cost (t_f counted) |
|---|---|---|
| spec (÷‖u‖ ≤ 10 τ), used by the chain | 1+2+3+5 | 43.4 |
| correction-relative (÷ correction ≤ 10 τ) | 1 (item 1 alone) | 53.3 |
| error-relative (≤ 0.1 one-step error), DECIDES | 1+2+3+5 | 43.4 |

The spec winner and the error-relative winner coincide. So the chain's 50-step run is the error-relative winner's run, and no extra 50-step entry was queued (code/e10_extra.py was deployed and not used). If the user prefers the correction-relative check, rerun with item 1 alone: `sbatch --export=ALL,E10_VARIANT=V1 e10_extra.slurm`.

The 50-step run: items 1+2+3+5 pass the deciding check at all 50 steps (max 8.2e-3). Error ratio to the baseline: 1.00000. f per step 24.9 vs 45.8; wall 60.4 vs 74.8 t_f; passes 4.7 vs 3.0; no capped or stalled step.

## Rerun stage (user request 2026-10-06, conditional)

**Superseded:** job 25093103 was held and cancelled before it started (Addendum 1, step 0). It wrote no entries. The rerun is now step C below, into results/rerun_best2.
- **Condition met:** the gate passed, and every combination passes the error-relative check at every step of both heater cells.
- **Chosen:** items 1+2+3+4b+5, by fewest t_f per step averaged over the two heater cells: 69.2 (64.0 at 20×, 74.4 at 30×).
  - The runner-up, items 1+2+3+5, averages 70.2 (61.0 / 79.3). The margin of 1.4% is inside wall-time noise. On counted cost the order is the same (48.0 vs 49.2).
  - **Flag:** warm start (4b) is the item that failed the deciding check once on the blast (above), and blast cells are in the rerun. The rerun logs the error-relative check at step 1 and at the final step of every cell, so a repeat would show.
- **Job 25093103** (`e10r_chain`, 26 entries).
  - E8's own march driver and order test are run unchanged, with only the step swapped. So the start states, references, per-step records and E4 log are E8's.
  - The plain production step is run as a shadow from the rerun's own history at step 1 and at the final step, which gives the error-relative check.
  - Tables: code/e10r_tables.py → report/E10_rerun_tables.md, with the plain entries read from E8's results (march, strong90, decide, order).

<!-- ADDENDA-BEGIN -->
## Addendum 1 and 2: preconditioner, double start, cost levers (2026-10-06/07)

Slope = FD (c = 1e-7). Every comparison is lockstep: the first (reference) arm marches, and every arm starts each step from its history. Answer check (user ruling 2026-10-06): ‖u_arm − u_ref‖ ≤ 0.1 × the reference arm's step-1 one-step error, against RK3 at Δt/⌈M⌉ from the same u_n. t_f = wall time per step ÷ t_f. Per-vector costs: products (including their L) and CG are timed directly; orthogonalisation is the solve time minus those two; the L figure is an estimate (count × measured t_L).

### A. Heat-preconditioner arms (per-case reuse: items 1+2+3+5 on the heaters, item 1 on Taylor–Green; τ_in 1e-3; job 25095054)

**Weak heater 128³, 20×** (reference one-step error 2.15e-08)

| arm | t_f/step | passes | new vectors/step | CG its/step (per factor) | per vector t_f: products / CG / orthogonalisation / L | capped | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|
| CG to 1e-3 (production) | 62.9 | 4.8 | 18.6 | 775 (8.3) | 1.52 / 0.68 / 0.59 / 0.41 | 0 | reference | – |
| CG to 1e-2 | 95.7 | 4.6 | 29.2 | 817 (5.6) | 1.52 / 0.53 / 0.84 / 0.38 | 0 | 3.2e-05 | pass |
| CG to 1e-1 | 460.4 | 5.2 | 143.7 | 1893 (2.7) | 1.52 / 0.36 / 1.33 / 0.33 | 1 | 0.00062 | pass |
| 1 CG iteration | 2757.3 | 10.0 | 1000.0 | 5000 (1.0) | 1.52 / 0.27 / 0.96 / 0.32 | 10 | 7.6 | **FAIL** |
| 2 CG iterations | 1088.9 | 6.0 | 368.3 | 3683 (2.0) | 1.52 / 0.32 / 1.13 / 0.32 | 3 | 2.7 | **FAIL** |
| 3 CG iterations | 226.9 | 5.0 | 64.7 | 970 (3.0) | 1.52 / 0.38 / 1.43 / 0.34 | 0 | 3.1e-05 | pass |

**Strong heater 128³, 20×** (reference one-step error 2.91e-10)

| arm | t_f/step | passes | new vectors/step | CG its/step (per factor) | per vector t_f: products / CG / orthogonalisation / L | capped | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|
| CG to 1e-3 (production) | 30.2 | 3.1 | 8.4 | 351 (8.4) | 1.54 / 0.70 / 0.33 / 0.50 | 0 | reference | – |
| CG to 1e-2 | 48.7 | 3.1 | 15.4 | 432 (5.6) | 1.54 / 0.54 / 0.50 / 0.42 | 0 | 0.027 | pass |
| CG to 1e-1 | 254.2 | 3.2 | 76.9 | 1063 (2.8) | 1.54 / 0.38 / 1.31 / 0.35 | 1 | 0.12 | **FAIL** |
| 1 CG iteration | 2802.9 | 10.0 | 1000.0 | 5000 (1.0) | 1.54 / 0.27 / 0.98 / 0.32 | 10 | 1.1e+02 | **FAIL** |
| 2 CG iterations | 695.4 | 3.7 | 225.4 | 2254 (2.0) | 1.55 / 0.33 / 1.20 / 0.33 | 1 | 0.34 | **FAIL** |
| 3 CG iterations | 139.2 | 3.1 | 41.7 | 626 (3.0) | 1.54 / 0.39 / 1.18 / 0.36 | 0 | 0.039 | pass |

**Taylor–Green 64³, M = 2** (reference one-step error 2.33e-10)

| arm | t_f/step | passes | new vectors/step | CG its/step (per factor) | per vector t_f: products / CG / orthogonalisation / L | capped | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|
| CG to 1e-3 (production) | 73.8 | 3.0 | 13.0 | 248 (3.8) | 2.58 / 1.49 / 0.65 / 0.54 | 0 | reference | – |
| CG to 1e-2 | 77.6 | 3.0 | 13.9 | 186 (2.7) | 2.58 / 1.42 / 0.67 / 0.53 | 0 | 0.0044 | pass |
| CG to 1e-1 | 82.7 | 3.0 | 15.1 | 127 (1.7) | 2.57 / 1.36 / 0.71 / 0.52 | 0 | 0.0058 | pass |
| 1 CG iteration | 192.1 | 3.0 | 34.0 | 170 (1.0) | 2.58 / 1.33 / 1.37 / 0.45 | 0 | 0.0066 | pass |
| 2 CG iterations | 77.6 | 3.0 | 14.0 | 140 (2.0) | 2.58 / 1.38 / 0.68 / 0.53 | 0 | 0.0056 | pass |
| 3 CG iterations | 73.3 | 3.0 | 13.0 | 195 (3.0) | 2.58 / 1.44 / 0.64 / 0.54 | 0 | 0.0012 | pass |

Chosen: CG to 1e-3 (unchanged). Only 1e-3, 1e-2 and 3 iterations pass on all three cells, and 1e-3 is the cheapest on both heaters. A cheaper factor solve saves 0.3–0.5 t_f per vector but multiplies the vector count by 1.6× to 54×. (Superseded by Lever 6, below.)

### B. Blast double-start check (stored blast 64³ state, M = 1, one production step; job 25095054)

Verdict: **PINNED**: largest pairwise spread 0.00022 of the one-step error at the tight stop, 2.5e-07 at 1e-9.

| stop | start | passes | ‖G‖/‖G⁰‖ | ‖G‖ (scheme norm) | f | limiter cells |
|---|---|---|---|---|---|---|
| tight (S0) | heat-implicit predictor | 4 | 6.50e-07 | 5.91e-11 | 42 | 0 |
| tight (S0) | explicit AB2 extrapolation | 4 | 6.31e-07 | 5.19e-11 | 42 | 0 |
| tight (S0) | u_n | 4 | 1.17e-07 | 5.63e-10 | 42 | 0 |
| 1e-9 (50-pass cap) | heat-implicit predictor | 7 | 9.94e-10 | 9.04e-14 | 74 | 0 |
| 1e-9 (50-pass cap) | explicit AB2 extrapolation | 50 | 1.12e-09 | 9.17e-14 | 590 | 0 |
| 1e-9 (50-pass cap) | u_n | 6 | 1.24e-10 | 5.95e-13 | 62 | 0 |

| stop | pair | spread ÷ one-step error (2.27e-06) | cells differing (> 1% of max) | region (cell indices) |
|---|---|---|---|---|
| S0 | heat-implicit predictor vs explicit AB2 extrapolation | 4.45e-06 | 5008 | [14, 14, 14] to [49, 49, 49] |
| S0 | heat-implicit predictor vs u_n | 2.22e-04 | 6904 | [14, 14, 14] to [49, 49, 49] |
| S0 | explicit AB2 extrapolation vs u_n | 2.24e-04 | 6760 | [14, 14, 14] to [49, 49, 49] |
| 1e-9 | heat-implicit predictor vs explicit AB2 extrapolation | 3.67e-08 | 27932 | [8, 8, 9] to [55, 55, 54] |
| 1e-9 | heat-implicit predictor vs u_n | 2.48e-07 | 11978 | [14, 14, 14] to [49, 49, 49] |
| 1e-9 | explicit AB2 extrapolation vs u_n | 2.51e-07 | 11792 | [15, 15, 15] to [48, 48, 48] |

The positivity limiter acted in 0 cells of every answer, measured as cells where f with and without the limiter differ. I can't separate "inactive at this state" from "detection missed it" with this run. The AB2 start at the 1e-9 stop hit the 50-pass cap at 1.12e-9.

### Lever 1. Inner tolerance τ_in (CG to 1e-3; job 25095343)

**Weak heater 128³, 20×, items 1+2+3+5** (reference one-step error 2.15e-08)

| τ_in | t_f/step | passes | new vectors/step | f/step | median contraction | median chord defect | chord defect + τ_in | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 60.5 | 4.6 | 17.9 | 25.0 | 8.98e-03 | 4.39e-03 | 5.39e-03 | reference | – |
| 0.003 | 59.3 | 5.0 | 17.5 | 24.6 | 1.12e-02 | 4.49e-03 | 7.49e-03 | 3.63e-05 | pass |
| 0.01 | 57.5 | 6.1 | 16.8 | 24.1 | 5.66e-02 | 4.09e-03 | 1.41e-02 | 0.00011 | pass |
| 0.03 | 52.1 | 6.8 | 15.0 | 22.3 | 1.32e-01 | 4.34e-03 | 3.43e-02 | 0.000128 | pass |

**Taylor–Green 64³, M = 2, item 1** (reference one-step error 2.33e-10)

| τ_in | t_f/step | passes | new vectors/step | f/step | median contraction | median chord defect | chord defect + τ_in | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 73.9 | 3.0 | 13.0 | 34.0 | 4.79e-03 | 4.75e-03 | 5.75e-03 | reference | – |
| 0.003 | 63.8 | 3.0 | 11.0 | 30.0 | 4.63e-03 | 4.55e-03 | 7.55e-03 | 0.00562 | pass |
| 0.01 | 49.3 | 3.0 | 8.0 | 24.0 | 7.88e-03 | 1.95e-03 | 1.20e-02 | 0.103 | **FAIL** |
| 0.03 | 58.9 | 4.0 | 9.4 | 28.8 | 9.48e-03 | 1.62e-03 | 3.16e-02 | 0.082 | pass |

Chosen: τ_in = 3e-2 on the heaters (−14%). τ_in = 3e-3 on Taylor–Green, and on the blast by extension (untested there): the safe pass. On Taylor–Green, 1e-2 fails narrowly (0.103) while 3e-2 passes (0.082), so the check is noisy at that edge. No capped steps.

### Lever 3. Cheaper chord-matrix products: no result yet

- **Job 25095344** failed on all three cells: the float32 trace of the JAX-Fluids residual raised an int32/int64 index clash.
- **The rerun, job 25113617,** failed the same way. The failed trace had run through the production residual object and polluted it, so every later double-precision f failed. See docs/INCIDENT_LOG.md (two entries).
- **3b (single precision)** is deferred (coordinator, 2026-10-07). It is now disabled in code, with a guard that refuses a float32 trace through the production residual.
- **3a (frozen WENO weights)** has not run yet. Job 25166674 (stage L3s, frozen-weight arm only) is queued.

### Lever 3T. FD-product linearity and the Taylor–Green 128³ M = 20 stall: no result yet

Job 25106436 failed with the same pollution (no data). Job 25166676 (ids L3T2) is queued. The blast-at-M = 5 entry recorded "not_run: condition" automatically, because the Taylor–Green entry had failed.

### Lever 6. Exact heat Jacobian in the preconditioner (plain scheme, no reuse; job 25098241)

**Strong heater 128³, 90×** (reference one-step error 6.22e-09)

| arm | t_f/step (change) | passes | inner its per pass, mean / max | f/step | preconditioner t_f per step / per vector | chord products t_f/step | exact-L applications | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|---|
| production (L_κ CG factors) | 342.0 | 3.0 | 26.1 / 69 | 182.4 | 82.1 / 1.05 | 236.9 | 0 | reference | – |
| 6a: exact L, FGMRES to 1e-2 | 71.1 (-79%) | 3.0 | 2.6 / 4 | 29.6 | 28.5 / 3.65 | 29.4 | 104 | 0.0397 | pass |
| 6b: exact L, FGMRES to 1e-1 | 425.5 (+24%) | 3.0 | 24.2 / 69 | 170.2 | 182.7 / 2.51 | 220.4 | 727 | 0.0278 | pass |
| 6c: one exact-L Richardson correction | 52.7 (-85%) | 3.0 | 2.1 / 3 | 26.8 | 14.1 / 2.20 | 25.6 | 32 | 0.041 | pass |

**Weak heater 128³, 20×** (reference one-step error 2.15e-08)

| arm | t_f/step (change) | passes | inner its per pass, mean / max | f/step | preconditioner t_f per step / per vector | chord products t_f/step | exact-L applications | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|---|
| production (L_κ CG factors) | 71.9 | 3.0 | 4.9 / 7 | 43.8 | 10.3 / 0.70 | 48.0 | 0 | reference | – |
| 6a: exact L, FGMRES to 1e-2 | 74.7 (+4%) | 3.0 | 3.4 / 6 | 34.8 | 25.6 / 2.57 | 36.1 | 120 | 3.24e-05 | pass |
| 6b: exact L, FGMRES to 1e-1 | 92.6 (+29%) | 3.0 | 4.9 / 6 | 43.6 | 31.2 / 2.12 | 47.8 | 147 | 1.04e-06 | pass |
| 6c: one exact-L Richardson correction | 47.8 (-33%) | 3.0 | 2.1 / 3 | 26.8 | 9.9 / 1.54 | 25.3 | 32 | 3.24e-05 | pass |

**Weak heater 128³, 40×** (reference one-step error 2.09e-07)

| arm | t_f/step (change) | passes | inner its per pass, mean / max | f/step | preconditioner t_f per step / per vector | chord products t_f/step | exact-L applications | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|---|---|
| production (L_κ CG factors) | 107.6 | 3.0 | 8.1 / 10 | 62.4 | 20.0 / 0.82 | 72.5 | 0 | reference | – |
| 6a: exact L, FGMRES to 1e-2 | 126.5 (+18%) | 3.0 | 6.9 / 10 | 55.6 | 48.2 / 2.33 | 63.7 | 215 | 1.36e-05 | pass |
| 6b: exact L, FGMRES to 1e-1 | 142.2 (+32%) | 3.0 | 8.1 / 10 | 62.4 | 54.3 / 2.24 | 72.7 | 242 | 2.55e-06 | pass |
| 6c: one exact-L Richardson correction | 56.2 (-48%) | 3.0 | 2.7 / 3 | 30.0 | 13.9 / 1.73 | 29.4 | 40 | 3.23e-05 | pass |

**Candidate: 6c.** It passes everywhere, and cuts t_f per step by 85% at 90× (81% against E8's own steps 1–10), 33% at 20× and 48% at 40×.
- **Mechanism:** the production M omits the κ′ part of the heat Jacobian. One exact-L correction per factor cuts inner iterations from 26 to 2 per pass at 90×.
- **Base-cost check:** the base's step errors match E8 strong90 to 4 digits at every step. The cost gap (342 vs E8's 275 over steps 1–10) is run-to-run scatter in the production FGMRES inner-iteration counts at the last pass (e.g. step 1: 47 vs 69), not a counting difference. On the weak heater at 20×, my base equals E8's steps 1–10 exactly (71.9).
- **Repeated answer ratio:** the repeated 3.2e-5 is coincidental: 3.2375e-5, 3.2401e-5 and 3.2291e-5, the 20× pair both from step 5.

### Lever 6 on Taylor–Green 128³ at M = 20 (deciding-run start; plain scheme; base marches; job 25119647)

Base one-step error at step 1: 2.25e-07.

| step | arm | stop clause | inner its per pass | ‖G‖/‖G⁰‖ | t_f/step | f | answer ratio |
|---|---|---|---|---|---|---|---|
| 1 | production (L_κ CG factors) | 10 × floor | [16, 55, 63, 100, 100] | 1.41e-05 | 1289.7 | 750 | – |
| 1 | 6c: one exact-L Richardson correction | 10 × floor | [3, 7, 12, 12, 16, 12, 22] | 1.79e-05 | 475.0 | 238 | 1.01 |
| 2 | production (L_κ CG factors) | 1e-6 | [16, 48, 69, 79, 100] | 5.31e-07 | 1207.9 | 700 | – |
| 2 | 6c: one exact-L Richardson correction | 1e-6 | [3, 7, 7, 9, 28, 12] | 9.34e-07 | 374.3 | 186 | 0.0484 |
| 3 | production (L_κ CG factors) | 10 × floor | [18, 48, 100, 100] | 2.71e-04 | 1032.8 | 596 | – |
| 3 | 6c: one exact-L Richardson correction | 1e-6 | [4, 11, 19, 11, 9, 13, 9] | 6.31e-07 | 432.6 | 218 | 3.21 |
| 4 | production (L_κ CG factors) | 10 × floor | [16, 48, 38, 100, 100] | 1.45e-05 | 1174.5 | 678 | – |
| 4 | 6c: one exact-L Richardson correction | 1e-6 | [4, 7, 6, 11, 11, 6, 9] | 3.90e-07 | 316.4 | 160 | 1.14 |
| 5 | production (L_κ CG factors) | 10 × floor | [16, 39, 66, 100, 100] | 1.51e-05 | 1245.0 | 720 | – |
| 5 | 6c: one exact-L Richardson correction | 1e-6 | [4, 7, 12, 15, 12, 11, 11, 11, 11, 11] | 8.11e-07 | 592.4 | 294 | 3.39 |

Summary:
- **Production:** 4 of 5 steps stop on the 10 × floor clause, with 9 inner-cap hits, 4.8 passes and 1190 t_f per step.
- **6c:** 4 of 5 steps stop by the 1e-6 clause, with 0 inner-cap hits, about 10 inner iterations per pass, 7.4 passes and 438 t_f per step (−63%).
- **Answer ratios** look large (up to 3.4) only because the production answers are unconverged (floor stops at 1.4e-5 to 2.7e-4). At step 2, where both met the 1e-6 clause, the ratio is 0.048, a pass.
- **Reading:** a large part of the Taylor–Green inner-cap problem is the missing κ′ term, not only WENO non-smoothness. 3T (queued) will separate the WENO part.

### Step C status

- Configuration, in `results/rerun_best2/CONFIG.json`:
  - per-case reuse: items 1+2+3+5 on the heaters, item 1 on Taylor–Green and the blast;
  - preconditioner 6c;
  - τ_in 3e-2 on the heaters, 3e-3 on Taylor–Green and the blast;
  - chord product unchanged (Lever 3 has no result);
  - blast included at S0 (Block B pinned).
- Confirmation-only job 25166673: this combination against the production baseline, on the weak heater 20× and Taylor–Green 64³ M = 2, 10 steps each. It does NOT start the rerun. The rerun (`e10r2_chain.slurm`) is deployed but held until the confirmation is reviewed.

<!-- ADDENDA-END -->

## Laptop toy results (8³ toy, CPU jax, 3 steps; f = real scalar heat term + artificial advection)
**Gate checks on the toy:**

| check | Δt = 20 h | Δt = 2 h | threshold |
|---|---|---|---|
| item 1 relation, max over random columns | 9.6e-17 | 1.3e-16 | 1e-12 |
| item 1 additivity of the stored relation (actual y + 3 random y, max) | 3.3e-10 | 1.4e-8 | reported |
| item 1 one-step answer |u − u_B|/|u_B| | 7.5e-15 | 5.8e-15 | 10 τ_stop = 1.6e-7 / 1.0e-8 |
| item 2 identity at pass 1 / its round-off floor | 2.4e-12 / 1.3e-10 | 6.0e-13 / 4.2e-11 | 1e-10 |
| item 2 chord defect at pass 1 (N part, Ṅ part, over |G^k|) | 1.1e-5, 2.3e-6 | 1.2e-6, 2.7e-7 | reported |
| item 5 |G⁰_extrap − G⁰_true|/|G⁰_true| | 4.4e-3 | 1.5e-6 | reported |
| gate | pass | pass | |

**Answer check over 3 steps, every variant.**
- "Spec check": |u − u_B|/|u_B| ≤ 10 τ_stop at every step.
- "Consistent check": |u − u_B|/|u_B − u^P| ≤ 10 τ_stop.

| variant | Δt = 20 h: f/step | spec check | consistent check | max err/err_B | Δt = 2 h: f/step | spec check | consistent check | max err/err_B |
|---|---|---|---|---|---|---|---|---|
| baseline | 18.0 | – | – | – | 18.0 | – | – | – |
| item 1 | 14.0 | pass | pass | 1.00 | 14.0 | pass | pass | 1.00 |
| items 1+2 | 17.3 | pass | pass | 1.00 | 12.0 | pass | FAIL | 10.09 |
| items 1+2+5 | 15.3 | pass | FAIL | 1.02 | 15.3 | pass | FAIL | 10.09 |
| items 1+2+3 | 11.7 | pass | pass | 1.00 | 8.0 | pass | FAIL | 9.24 |
| items 1+2+3+5 | 10.3 | pass | FAIL | 1.02 | 10.0 | pass | FAIL | 9.24 |
| items 1+2+4a, k = 5 / 10 / 20 | 21.3 / 23.3 / 23.3 | pass | pass | 1.00 | 15.3 (each) | pass | FAIL | 10.09 |
| items 1+2+4b | 17.3 | pass | pass | 1.00 | 16.0 | pass | FAIL | 10.09 |
| all items, 4a k = 5 / 10 / 20 | 13.3 (each) | pass | FAIL | ≤ 1.03 | 11.0 / 11.3 / 11.3 | pass | FAIL | 9.24 |
| all items, 4b | 14.3 | pass | pass | 1.00 | 9.3 | pass | FAIL | 9.24 |
| one tight pass, error-based stop | 20.0 | pass | pass | 1.00 | 20.7 | pass | pass | 1.00 |

**Finding on the toy, flagged before any GPU number exists.**
- The spec's answer check divides the answer difference by |u|. Its tolerance τ_stop is a residual ratio, while the correction a step makes is only |u − u^P| ≈ 1e-4 |u|. So the check is lenient by a factor of about |u|/|u − u^P|.
- At Δt = 2 h, every item-2 variant passes it, yet the toy step error is 10 times the baseline's. These variants stop just under the S0 target, ‖G‖ ≤ 1e-6 ‖G⁰‖.
- The baseline overshoots that target by about 1000 times, because each of its passes contracts ‖G‖ by about 1e-4. Item 2 instead stops the linear solve at the target and accepts the first true residual below it.
- The cause is not a bookkeeping error: the final true residuals are within the stop rule. It is a property of the stop rule combined with item 2.
- The GPU tables carry both checks, and the error ratio.

Files: `results/toy/e10_toy_M20.json`, `results/toy/e10_toy_M2.json` and the generated tables `results/toy/e10_toy_tables_M{20,2}.md`.

## Deviations and notes (every one declared)
0. **USER RULING, 2026-10-06: the error-relative check decides pass or fail.**
   - The check is ‖u_variant − u_baseline‖ ≤ 0.1 × the baseline's one-step error against the reference, on the same cell from the same state.
   - The spec's check (÷ |u|, ≤ 10 τ_stop) and the correction-relative check (÷ |u − u^P|, ≤ 10 τ_stop) are reported next to it for information.
   - The one-step error used is the baseline's step-1 error on each cell. The RK3 reference is accumulated from the start state, so only step 1 is a true one-step error from the same state.
   - The ruling arrived after the chain had started. The chain therefore still picks the 50-step best combination by the spec's check.
   - If the error-relative winner on the 20× 10-step cell differs from that pick, a separate detached job runs its 50-step entry (entry X|Q1a_128|x20|n50|<variant>, from the new files code/e10_extra.py and e10_extra.slurm). That job uses exactly the chain's cell code; the chain's own files were not changed.
1. **Slope.** The slope is FD (c = 1e-7). Coordinator note 1.
2. **Lockstep.** Variants start every step from the baseline's state, so their trajectories are not independent marches.
   - The stored FD quotients (item 5) and the last correction (item 4b) come from the variant's own previous step. That step's answer differs from the baseline's by at most the answer difference.
3. **Item-1 solver.**
   - GCRO keeps every cycle, with no truncation, up to a memory budget of 10 GB: about 59 pairs at 128³. If the budget is hit, later cycles are not kept, and this is flagged.
   - The cycle-end residual is formed from stored products. So item 1 also removes the production solver's 2 f per cycle end.
   - With non-additive FD products, this residual can differ from a fresh one by the additivity defect. Acceptance always uses the true residual.
4. **Item-1 checks.**
   - The relation check is a tautology (lesson L008), because it recomputes the same deterministic product. It is kept as a storage check.
   - The additivity check was added: actual y plus 3 random y, on the first cycle of pass 1, at the gate and at step 1 of every cell. Coordinator note 3.
5. **Item-2 target.**
   - The linear-stop target is the current S0 threshold, max(1e-6 ‖G⁰‖, 10 × floor). The floor is registered only from true residuals.
   - Each pass's inner tolerance τ_in is relative to that pass's right side.
6. **Item-2 identity gate.**
   - The mismatch is measured at pass 1, relative to ‖G^k‖, against 1e-10.
   - The gate also passes if the mismatch is below its own round-off floor, 10 eps (‖F‖ + ‖Lhs(u^k)‖ + ‖Lhs(u^{k+1})‖)/‖G^k‖. This is so a round-off-limited miss cannot stop the chain. Both numbers are recorded.
   - The identity holds by construction, so it checks bookkeeping only (coordinator note 4).
7. **Chord defect.**
   - In every reuse variant it is logged per pass as the combined remainder, ‖G(u^{k+1}) − [G(u^k) − Aδ]‖/‖G(u^k)‖. Where item 2 skips the true residual, a diagnostic one is used; it is not counted.
   - The two separate remainders (the N part and the Ṅ part) are computed at the gate only, because they need J z and J J z stored per vector.
   - The defect is not logged for the baseline: its production solver does not expose Aδ from stored products.
8. **Item 3, ρ_lag.**
   - Predicted both ways (coordinator note 2), with |z_N| = the E8 gate Arnoldi values × M. The z_L extreme is measured at run time, by a 40-vector Arnoldi on Δt L at the cell's first u_n.
   - For item-2 variants, the measured contraction is the ratio of successive counted true residuals (one per chord step).
   - The gate also runs items 1+3 without item 2, for a clean per-pass comparison at fixed τ_in.
9. **Item 4a.**
   - Harmonic Ritz vectors are taken from the step's whole kept space. A complex pair enters as real and imaginary parts, so k may become k + 1.
   - Recycle vectors are kept on the host between steps; the transfer is outside the timers.
   - The refresh is counted as its own f category: 2k f, or k with item 3.
10. **Item 4b.**
    - The variant is the shifted predictor, which costs no f.
    - The two reductions the spec asks for are diagnostics: 4 f, not counted.
    - The S0 rule is unchanged and stays relative to the shifted G⁰, which is smaller. So the absolute target is tighter.
11. **Item 5.**
    - The FD quotient q is stored, not Ṅ (coordinator note 5).
    - It is not applied at step 1 of a march, because there is no q_{n−1} yet. At the gate, q_{n−1} is formed by one diagnostic FD at u_{n−1}.
    - The S0 rule is relative to the extrapolated G⁰.
12. **Item 6.** The cheap quantity uses the previous pass's remainder, taken from a diagnostic true residual. Production would not have that residual at every pass.
13. **All-items variant.**
    - On the heaters it is run with every item-4 choice (4a with k = 5, 10, 20, and 4b). The reported "all items" result is the best of them.
    - The best combination for the 50-step run is chosen automatically: the lowest mean counted cost among the reuse variants that pass the spec answer check at all 10 steps of the 20× cell.
14. **One tight pass, error-based stop.**
    - This is the production step with arm S2 (stop when ‖G‖ ≤ max(0.1 e_est2, floor)) and τ_in = 1e-5.
    - It is not forced to stop after one pass. If S2 has not fired after pass 1, it continues, and the passes are reported.
15. **Answer check.**
    - The spec check is applied as written. Since the user ruling (deviation 0), it is reported for information only.
    - The consistent check |u − u_B|/|u_B − u^P| ≤ 10 τ_stop and the error ratio are reported next to it (see the toy finding).
16. **Step-error check.** |err − err_B| ≤ 10 τ_stop ‖u_B‖. It follows from the answer check by the triangle inequality.
17. **Counting.**
    - Baseline L counts exclude the 2 diagnostic L calls in production (1 for the arm-S2 run).
    - Baseline orthogonalisation counts are derived from iterations and cycles, assuming full restart cycles.
    - Diagnostic f is counted separately and never in n_f.
18. **Warm-up.** One untimed warm-up step per variant at each cell start, discarded.
19. **Timers.**
    - About 15 variants run in turn on one GPU.
    - Each has its own timers, which cover the scheme work only and are synced at each boundary. Diagnostics are outside the timers.
20. **Spec not deployed.** The coordinator's spec file has CR line endings, so it stays on the laptop. Only code is deployed (sha-checked, LF, atomic; see code/PROVENANCE.txt).
21. **Another agent's edit.** On the laptop and on ORCD, e8_paths.py now contains another agent's fair-control entry list, added at 18:29 EDT. The only names E10 uses, the base configuration and cfg(), are unchanged.
22. **Blast failure.** The items 1+2+4b failure on the blast (step 2, 1.30 one-step errors) is recorded as a failure, not tuned around (spec "Don'ts"). Its cause, two stop-rule-satisfying points about 3e-6 apart, is a hypothesis.
23. **Rerun choice.** The rerun stage's best combination was chosen by the coordinator's rule: fewest t_f per step, averaged over the two heater cells, among combinations passing the deciding check. The margin over the runner-up is 1.4%, which is within wall-time noise.
24. **All-items variants.** They ran on the heaters only (spec), so the warm-start blast failure was seen only in items 1+2+4b. The rerun's blast cells will be the first test of the all-items variant with 4b on the blast.

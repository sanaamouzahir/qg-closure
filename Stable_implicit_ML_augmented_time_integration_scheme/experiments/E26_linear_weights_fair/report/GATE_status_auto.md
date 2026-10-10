# E26 comparator status for the gate (written by the E26 sync agent, 2026-10-09 ~22:05 EDT)

Source: ORCD /orcd/pool/005/sanaamz/E26/results (FINAL_DONE 19:35 EDT, end job 25450427, tables report/E26_tables.md,
0 automatic STOP items), synced to results/ here. Our scheme's production cells are PAUSED (order-4 recovery first), so
this file covers only the gate item "cost-at-target-error tables vs RK3 and the corrected split": the two comparator
curves exist on every case and are ready for the new weights. It is NOT the gate verdict (that is
experiments/E27_order4_recovery/GATE_STATUS.md, owned by the order lane).

Everything on one right-hand side f: linear reconstruction weights (1/10, 6/10, 3/10), HLLC, positivity limiters on,
float64. Error = per-field RMS / max|u_ref|, RMS over the 5 fields, every cell, vs RK3 at h_RK3/4 on the same f.
Cost = measured raw full-f calls and wall seconds (L40S). Corrected split = Strang: conduction Δt/2 by SDIRK2 (κ
re-evaluated every stage) – RK3 on f − f_heat (acoustic CFL 0.9 substeps) – conduction Δt/2.

| case | comparator | Δt (M × h_RK3; absolute) | error at window end | raw f | wall s | note |
|---|---|---|---|---|---|---|
| weak heater 128³ (h = 2.3097e-5, 2700 h) | RK3 | 1 × h; 2.31e-5 | 6.36e-7 | 8100 | 232.3 | |
| | split, most accurate | 10 × h; 2.31e-4 | 6.02e-6 | 810 | 45.9 | split order ≈ 1.06 |
| | split, own largest | ≈ 471 × h (acoustic CFL 0.9); 1.09e-2 | 4.98e-4 | 18 | 2.9 | completes |
| strong heater 128³ (h = 2.8021e-6, 9000 h) | RK3 | 1 × h; 2.80e-6 | 8.42e-8 | 27000 | 773.1 | |
| | split, most accurate | 10 × h; 2.80e-5 | 8.24e-7 | 2700 | 147.8 | split order ≈ 1.3 (1.0 → 1.7) |
| | split, largest completed | 1000 × h; 2.80e-3 | 5.75e-4 | 27 | 5.5 | |
| | split, own largest | 2898 × h; 8.12e-3 | — | — | — | NON-FINITE (see below) |
| Taylor–Green 128³ (h = 1.0200e-4, 400 h) | RK3 | 1 × h; 1.02e-4 | 4.06e-12 | 1200 | 34.1 | |
| | split, most accurate | 2 × h; 2.04e-4 | 1.48e-8 | 600 | 27.2 | split order 1.93 |
| | split, own largest | ≈ 50.6 × h; 5.16e-3 | 6.79e-6 | 24 | 1.5 | completes; 80 h and above not run (above split max) |
| Taylor–Green 64³ (h = 4.0802e-4, 200 h) | RK3 | 1 × h; 4.08e-4 | 1.75e-10 | 600 | 2.1 | |
| | split, most accurate | 1 × h; 4.08e-4 | 4.53e-8 | 600 | 6.0 | split order 1.98 |
| | split, own largest | ≈ 25.5 × h; 1.04e-2 | 2.52e-5 | 24 | 0.3 | completes |
| hot bump 64³ (Δt_cond = 3.2305e-8; equal time 31 M Δt_cond) | RK3 at T = 93000 Δt_cond | 1 × Δt_cond; 3.23e-8 | 1.45e-11 | 279000 | 965.0 | |
| | split at the same T | 3000 × Δt_cond; 9.69e-5 | 6.82e-4 | 93 | 1.7 | split order 1.84 → 1.42 (median 1.64) |
| | split, own largest | one step of 93000 Δt_cond (window cap); 3.00e-3 | — | — | — | NON-FINITE (see below) |

Consistency check (laptop, from the synced entry files): every split ladder slope recomputed from its error pair
equals the table value; raw f = 3 × substeps in every split cell and 3 × steps in every RK3 run; every cell carries raw
f and wall s, and the per-interval wall sums equal the totals. No contradiction among the numbers. Two labelling defects
(numbers right, words wrong) are listed in LOG.md.

Own-largest-step failures (replay job 25457845): the split's conduction SDIRK2 sub-solve (≤ 3 fixed-point κ updates,
not converged) produces negative temperatures; the explicit RK3 part stays positive at the same Δt.

Investigations: see LOG.md entries of 2026-10-09 evening (own-largest-step failures; tight-tolerance Taylor–Green arm).

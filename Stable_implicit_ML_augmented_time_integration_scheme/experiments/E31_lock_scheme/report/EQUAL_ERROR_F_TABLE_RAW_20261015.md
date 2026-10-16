# Equal-error f table, RAW f ratios (f counts only, no wall time)

**raw f counts residual evaluations only; exact tangents (JVPs) are not counted; heat solves are not in f for any scheme.**

Generated 2026-10-15 by a throwaway script reading E31 result entries through `code/e31_tables.py` (collect(), interp(), e36_cells_cum); same method, error metric, references and cells as `EQUAL_ERROR_F_TABLE_20261015.md`. Numbers only, no verdicts. Ratios are RAW: ours raw f / RK3 f and ours raw f / split f. The FD-eq column is kept for reference only and is not used in any ratio.

**Regenerated 2026-10-15 ~23:00 EDT (L009 follow-up to the Stage-1 table-selection fix).** The cell filter now also excludes the cheap-win arms (+e1f1 / +e1f03 / +fftpc), via the fixed `stage1_base_of` in `code/e31_tables.py`. Those arms were in the "ours" pool at the same M as the ramp cells, but the per-M selection had kept the ramp cell every time. So no table number and no rung value changes. The only change from the defect is the failed-rung footnote for Taylor-Green P3 64^3 at the largest Mach: "150x, 150x, 150x, 200x" becomes "200x". The three 150x entries were cheap-win cells; the ramp 150x cell completed. One change is unrelated to the defect. Results that arrived after 19:40 add an RK3 cell for the strong heater 64^3, so that case moves from the "no cell" list to its own "No table" section. The hand checks below still hold unchanged.

Schemes per case and reconstruction: ours = E36 exact-product cells (production solve, ramp start, completed, >= 5 steps); RK3 = explicit RK3 at M >= 1 times h; split = heat-split comparator (incl. own-largest-step cell). Error = E31 end-of-window error at T against the case reference. Interpolation: log-log between adjacent completed rungs, no extrapolation, finite values only (E31 `interp`: smallest f if several adjacent pairs bracket). Where all three cover a common error range: 3 targets at 10/50/90% of the log range (fewer if narrow). Where RK3 and split cover disjoint ranges: targets in the overlap of ours with each comparator (25/75% of the log overlap), labelled in the first column; the other comparator reads n/a.

## strong heater 128^3 (H1_128, grid 128) — linear upwind-5, window T = 9000

Reference check: e_ref 2.29e-08, p -0.445, status NOT converged (p <= 0.5). Errors below 10 e_ref are reference-limited.

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 2.67e-06 | 1581 | 3692 | 11644 | 861 | 0.136 | 1.836 |
| 2.21e-05 | 229 | 569 | 10419 | 184 | 0.022 | 1.243 |
| 0.000183 | 60 | 208 | 9323 | 53 | 0.006 | 1.134 |

Common range used: 1.58e-06 to 0.00031.

Rung lists (M; error at T; f):
- ours raw: 10x; 1.58e-06; 2704; 20x; 3.11e-06; 1357; 50x; 7.79e-06; 551; 90x; 1.42e-05; 316; 450x; 7.07e-05; 99; 1000x; 0.000145; 73; 1500x; 0.00022; 52; 2250x; 0.00031; 55
- ours FD-eq: 10x; 1.58e-06; 6312; 20x; 3.11e-06; 3170; 50x; 7.79e-06; 1291; 90x; 1.42e-05; 745; 450x; 7.07e-05; 282; 1000x; 0.000145; 237; 1500x; 0.00022; 187; 2250x; 0.00031; 247
- ours FD variant: 10x; 1.58e-06; 6313; 20x; 3.11e-06; 3170; 50x; 7.79e-06; 1291; 90x; 1.42e-05; 747; 450x; 7.08e-05; 262; 1000x; 0.000144; 262; 1500x; 0.000221; 173; 2250x; 0.00031; 256
- RK3: 1x; 8.42e-08; 27000; 1.25x; 9.63e-08; 21600; 1.5x; 1.23e-07; 18000; 2x; 1.61e-07; 13500; 3x; 0.000358; 9000
- split: 10x; 8.24e-07; 2700; 20x; 1.63e-06; 1350; 50x; 4.46e-06; 540; 90x; 9.64e-06; 300; 450x; 0.00015; 60; 1000x; 0.000575; 27; 1500x; 0.00109; 18; 1800x; 0.00145; 15

Failed (not completed) rungs, excluded: ours exact: 3000x; split: 2250x.

## weak heater 128^3 (Q1a_128, grid 128) — WENO5-Z, window T = 2700

Reference check: e_ref 3.07e-11, p 1.34, status converged. Errors below 10 e_ref are reference-limited.

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 3.35e-07 | 334 | 891 | 3364 | 621 | 0.099 | 0.537 |
| 2.8e-06 | 146 | 415 | 3158 | 215 | 0.046 | 0.681 |
| 2.34e-05 | 86 | 324 | 2965 | 75 | 0.029 | 1.145 |

Common range used: 1.97e-07 to 3.98e-05.

Note: no completed FD-variant cells for this reconstruction (that column is n/a).

Rung lists (M; error at T; f):
- ours raw: 10x; 6.28e-08; 854; 20x; 2.13e-07; 412; 50x; 1.38e-06; 173; 90x; 4.47e-06; 131; 300x; 3.98e-05; 75
- ours FD-eq: 10x; 6.28e-08; 2022; 20x; 2.13e-07; 1099; 50x; 1.38e-06; 463; 90x; 4.47e-06; 386; 300x; 3.98e-05; 306
- ours FD variant: none
- RK3: 1x; 1.67e-10; 8100; 1.25x; 2.5e-10; 6480; 1.5x; 3.64e-10; 5400; 2x; 6.39e-10; 4050; 3x; 0.000553; 2700
- split: 10x; 1.97e-07; 810; 20x; 7.87e-07; 405; 50x; 4.92e-06; 162; 90x; 1.6e-05; 90; 300x; 0.000199; 27

Failed (not completed) rungs, excluded: ours exact: 400x, 540x, 675x, 900x.

## Taylor-Green 128^3 (TGVL_128, grid 128) — linear upwind-5, window T = 400

Reference check: e_ref 6.52e-14, p 2.99, status converged. Errors below 10 e_ref are reference-limited.

No error range is bracketed by all three schemes (largest common minimum 1.48e-08 >= smallest common maximum 3.3e-11). Targets are therefore placed in each comparator's overlap with ours (25% / 75% of the log overlap); the scheme that does not bracket a target reads n/a (outside range).

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 3.19e-11 (ours-vs-RK3 overlap) | 318 | 1648 | 607 | n/a (outside range) | 0.524 | n/a |
| 4.78e-08 (ours-vs-split overlap) | 57 | 582 | n/a (outside range) | 316 | n/a | 0.180 |
| 5e-07 (ours-vs-split overlap) | 31 | 750 | n/a (outside range) | 93 | n/a | 0.333 |

Rung lists (M; error at T; f):
- ours raw: 2x; 1.53e-10; 604; 5x; 3.08e-11; 323; 10x; 1.33e-10; 165; 20x; 1.61e-09; 89; 40x; 4.27e-08; 59; 80x; 2.58e-07; 33; 200x; 1.62e-06; 28
- ours FD-eq: 2x; 1.53e-10; 2816; 5x; 3.08e-11; 1666; 10x; 1.33e-10; 1050; 20x; 1.61e-09; 672; 40x; 4.27e-08; 590; 80x; 2.58e-07; 476; 200x; 1.62e-06; 1676
- ours FD variant: 2x; 1.53e-10; 2816; 5x; 3.08e-11; 1666; 10x; 1.33e-10; 1050; 20x; 1.61e-09; 672; 40x; 4.27e-08; 590; 80x; 2.58e-07; 476; 200x; 1.62e-06; 1676
- RK3: 1x; 4.06e-12; 1200; 1.25x; 8e-12; 960; 2x; 3.3e-11; 600
- split: 2x; 1.48e-08; 600; 5x; 7.89e-08; 240; 10x; 3.08e-07; 120; 20x; 1.18e-06; 60; 40x; 4.46e-06; 30; own-max; 6.79e-06; 24

Failed (not completed) rungs, excluded: ours exact: 245x, 300x; RK3: 2.5x, 3x.

## Taylor-Green 64^3 (TGVL_64, grid 64) — linear upwind-5, window T = 200

Reference check: e_ref 2.8e-12, p 3, status converged. Errors below 10 e_ref are reference-limited.

No error range is bracketed by all three schemes (largest common minimum 1.78e-07 >= smallest common maximum 1.43e-09). Targets are therefore placed in each comparator's overlap with ours (25% / 75% of the log overlap); the scheme that does not bracket a target reads n/a (outside range).

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 5e-10 (ours-vs-RK3 overlap) | 238 | 1371 | 424 | n/a (outside range) | 0.560 | n/a |
| 4.92e-07 (ours-vs-split overlap) | 32 | 414 | n/a (outside range) | 181 | n/a | 0.175 |

Rung lists (M; error at T; f):
- ours raw: 2x; 1.29e-10; 403; 5x; 1.32e-09; 163; 10x; 9.18e-09; 83; 20x; 1.11e-07; 40; 40x; 1.36e-06; 27
- ours FD-eq: 2x; 1.29e-10; 2010; 5x; 1.32e-09; 1044; 10x; 9.18e-09; 660; 20x; 1.11e-07; 410; 40x; 1.36e-06; 416
- ours FD variant: 2x; 1.29e-10; 2010; 5x; 1.32e-09; 1044; 10x; 9.18e-09; 660; 20x; 1.11e-07; 410; 40x; 1.36e-06; 416
- RK3: 1x; 1.75e-10; 600; 1.25x; 3.45e-10; 480; 2x; 1.43e-09; 300
- split: 2x; 1.78e-07; 300; 5x; 1.11e-06; 120; 10x; 4.37e-06; 60; 20x; 1.66e-05; 30; own-max; 2.52e-05; 24

Failed (not completed) rungs, excluded: ours exact: 120x; RK3: 2.5x, 3x.

## Taylor-Green P3 64^3, largest Mach (TGVm_64, grid 64) — linear upwind-5, window T = 400

Reference check: e_ref 4.42e-12, p 3, status converged. Errors below 10 e_ref are reference-limited.

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 1.45e-07 | 71 | 692 | 560 | 924 | 0.127 | 0.077 |
| 1.39e-06 | 46 | 609 | 540 | 311 | 0.085 | 0.147 |
| 1.33e-05 | 33 | 1187 | 520 | 101 | 0.064 | 0.329 |

Common range used: 8.25e-08 to 2.34e-05.

Rung lists (M; error at T; f):
- ours raw: 1x; 2.09e-11; 1204; 2x; 1.98e-10; 604; 5x; 6.83e-10; 292; 10x; 6.92e-09; 162; 20x; 5.6e-08; 86; 50x; 1.91e-06; 43; 100x; 2.34e-05; 31
- ours FD-eq: 1x; 2.09e-11; 5612; 2x; 1.98e-10; 2816; 5x; 6.83e-10; 1662; 10x; 6.92e-09; 1122; 20x; 5.6e-08; 730; 50x; 1.91e-06; 598; 100x; 2.34e-05; 1448
- ours FD variant: 1x; 2.1e-11; 5612; 2x; 1.99e-10; 2816; 5x; 6.82e-10; 1670; 10x; 6.91e-09; 1122; 20x; 5.6e-08; 730; 50x; 1.92e-06; 590; 100x; 2.35e-05; 1486
- RK3: 1x; 2.79e-10; 1200; 1.25x; 5.49e-10; 960; 2x; 2.26e-09; 600; 2.5x; 0.00187; 480
- split: 1x; 8.25e-08; 1200; 2x; 3.69e-07; 600; 5x; 2.33e-06; 240; 10x; 9.45e-06; 120; 20x; 3.88e-05; 60; own-max; 0.000135; 33

Failed (not completed) rungs, excluded: ours exact: 200x; RK3: 3x.

## Kelvin-Helmholtz 64^3, lowest stiffness (KHr_64, grid 64) — linear upwind-5, window T = 400

Reference check: e_ref 3.93e-11, p 2.9, status converged. Errors below 10 e_ref are reference-limited.

No error range is bracketed by all three schemes (largest common minimum 1.26e-07 >= smallest common maximum 1.72e-08). Targets are therefore placed in each comparator's overlap with ours (25% / 75% of the log overlap); the scheme that does not bracket a target reads n/a (outside range).

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 6.08e-09 (ours-vs-RK3 overlap) | 645 | 3106 | 848 | n/a (outside range) | 0.761 | n/a |
| 4.76e-07 (ours-vs-split overlap) | 89 | 1042 | n/a (outside range) | 651 | n/a | 0.137 |
| 6.81e-06 (ours-vs-split overlap) | 51 | 1886 | n/a (outside range) | 178 | n/a | 0.285 |

Rung lists (M; error at T; f):
- ours raw: 1x; 1.54e-09; 1204; 2x; 6.93e-09; 608; 5x; 3.57e-08; 268; 10x; 1.66e-07; 124; 20x; 1.21e-06; 67; 50x; 2.58e-05; 41
- ours FD-eq: 1x; 1.54e-09; 5616; 2x; 6.93e-09; 2936; 5x; 3.57e-08; 1848; 10x; 1.66e-07; 1122; 20x; 1.21e-06; 976; 50x; 2.58e-05; 3134
- ours FD variant: 1x; 1.54e-09; 5616; 2x; 6.92e-09; 2936; 5x; 3.57e-08; 1848; 10x; 1.66e-07; 1122; 20x; 1.21e-06; 974; 50x; 2.58e-05; 3132
- RK3: 1x; 2.15e-09; 1200; 1.25x; 4.19e-09; 960; 2x; 1.72e-08; 600
- split: 1x; 1.26e-07; 1200; 2x; 5.69e-07; 600; 5x; 3.68e-06; 240; 10x; 1.55e-05; 120; own-max; 5.42e-05; 66

Failed (not completed) rungs, excluded: ours exact: 100x; RK3: 2.5x, 3x.

## Kelvin-Helmholtz 64^3, largest Mach (KHm_64, grid 64) — linear upwind-5, window T = 400

Reference check: e_ref 2.99e-10, p 1.97, status converged. Errors below 10 e_ref are reference-limited.

No error range is bracketed by all three schemes (largest common minimum 8.94e-07 >= smallest common maximum 2.83e-08). Targets are therefore placed in each comparator's overlap with ours (25% / 75% of the log overlap); the scheme that does not bracket a target reads n/a (outside range).

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 1.75e-08 (ours-vs-RK3 overlap) | 952 | 4442 | 716 | n/a (outside range) | 1.331 | n/a |
| 3.99e-06 (ours-vs-split overlap) | 57 | 444 | n/a (outside range) | 568 | n/a | 0.101 |
| 7.93e-05 (ours-vs-split overlap) | 37 | 443 | n/a (outside range) | 128 | n/a | 0.290 |

Rung lists (M; error at T; f):
- ours raw: 1x; 1.08e-08; 1204; 2x; 4.45e-08; 604; 5x; 1.96e-07; 275; 10x; 6.15e-07; 130; 20x; 1.55e-06; 67; 50x; 2.94e-05; 41; 100x; 0.000354; 32
- ours FD-eq: 1x; 1.08e-08; 5616; 2x; 4.45e-08; 2816; 5x; 1.96e-07; 1354; 10x; 6.15e-07; 780; 20x; 1.55e-06; 466; 50x; 2.94e-05; 400; 100x; 0.000354; 518
- ours FD variant: 1x; 1.08e-08; 5616; 2x; 4.45e-08; 2816; 5x; 1.96e-07; 1400; 10x; 6.15e-07; 780; 20x; 1.55e-06; 466; 50x; 2.94e-05; 400; 100x; 0.000354; 536
- RK3: 1x; 4.32e-09; 1200; 1.25x; 7.86e-09; 960; 2x; 2.83e-08; 600
- split: 1x; 8.94e-07; 1200; 2x; 3.58e-06; 600; 5x; 2.25e-05; 240; 10x; 9.02e-05; 120; 20x; 0.000356; 60; 50x; 0.00198; 24; own-max; 0.00248; 21

Failed (not completed) rungs, excluded: ours exact: 200x; RK3: 2.5x, 3x.

## slab with pressure 64^3 (SLABprm_64, grid 64) — WENO5-Z, window T = 400

Reference check: e_ref 1.1e-06, p -1.68, status NOT converged (p <= 0.5). Errors below 10 e_ref are reference-limited.

| target error | ours raw | ours FD-eq | RK3 | split | raw/RK3 | raw/split |
|---|---|---|---|---|---|---|
| 9.35e-06 | 1227 | 5737 | 606 | 610 | 2.025 | 2.011 |

Common range used: 9.15e-06 to 9.56e-06.

Note: no completed FD-variant cells for this reconstruction (that column is n/a).

Rung lists (M; error at T; f):
- ours raw: 1x; 9.15e-06; 1239; 2x; 3.78e-05; 637; 5x; 0.000186; 305
- ours FD-eq: 1x; 9.15e-06; 5792; 2x; 3.78e-05; 3082; 5x; 0.000186; 1554
- ours FD variant: none
- RK3: 1x; 3.37e-06; 1200; 1.25x; 3.36e-06; 960; 2x; 9.56e-06; 600
- split: 1x; 3.36e-06; 1200; 2x; 9.59e-06; 600; 5x; 8.84e-05; 240; 10x; 0.000639; 120; 20x; 0.00215; 60; own-max; 0.00605; 54

Failed (not completed) rungs, excluded: ours exact: 10x, 20x, 32x, 50x.

## shocked cloud 64^3, largest Mach (BLOBcm_64, grid 64) — WENO5-Z, window T = 400

Reference check: e_ref 9.84e-09, p 0.905, status converged. Errors below 10 e_ref are reference-limited.

No table: no completed finite cell at T for: ours.
Rungs available (M, error, f): ours FD-eq []; RK3 [(1.0, '2.47e-08', 1200.0), (1.25, '4.29e-08', 960.0), (2.0, '1.13e-07', 600.0), (2.5, '0.000362', 480.0)]; split [(1.0, '4.75e-07', 1200.0), (2.0, '1.93e-06', 600.0), (5.0, '1.26e-05', 240.0), (10.0, '5.47e-05', 120.0), (20.0, '0.000275', 60.0), (1000000000.0, '0.001', 33.0)]

## blast 64^3 (B2_64, grid 64) — WENO5-Z, window T = 400

Reference check: e_ref 1.21e-07, p 2.47, status converged. Errors below 10 e_ref are reference-limited.

No table: no completed finite cell at T for: ours.
Rungs available (M, error, f): ours FD-eq []; RK3 [(1.0, '3.61e-06', 1200.0), (1.25, '7.15e-06', 960.0), (2.0, '2.96e-05', 600.0)]; split [(1.0, '3.59e-06', 1200.0), (2.0, '2.96e-05', 600.0), (5.0, '0.000242', 240.0), (1000000000.0, '0.00596', 114.0)]

## strong heater 64^3 (DXA grid check, coarse twin of H1_128) (H1_64, grid 64) — linear upwind-5, window T = 2261

Reference check: e_ref 5.19e-08, p -0.877, status NOT converged (p <= 0.5). Errors below 10 e_ref are reference-limited.

No table: no completed finite cell at T for: ours, split.
Rungs available (M, error, f): ours FD-eq []; RK3 [(1.0, '1.52e-07', 6783.0)]; split []

## Cases with exact-product cells but no completed finite cell for any of the three schemes at the window time

- shocked cloud 128^3 at the 64^3 cloud time (CDX grid check) (BLOBcm_128, WENO5-Z)
- Kelvin-Helmholtz 128^3 at the KHr_64 time (DXA grid check) (KHr_128, linear upwind-5)
- hot conduction bump 128^3 (DXA grid check; unit dt_cond_64 / 4) (HOT_128, linear upwind-5)

## Hand check (two values recomputed from the rung lists above)

1. Strong heater 128^3, target 2.21e-05, RK3, rungs 2x (1.61e-07, f 13500) and 3x (0.000358, f 9000): t = ln(2.21e-05/1.61e-07)/ln(0.000358/1.61e-07) = 4.9217/7.7075 = 0.6386; ln f = 9.5105 - 0.6386 x 0.4055 = 9.2515; f = 10419 (table 10419). raw/RK3 = 229/10419 = 0.022 (table 0.022).
2. Kelvin-Helmholtz 64^3 largest Mach, target 1.75e-08, ours raw, rungs 1x (1.08e-08, 1204) and 2x (4.45e-08, 604): t = 0.4824/1.4162 = 0.3406; ln f = 7.0934 - 0.3406 x 0.6898 = 6.8585; f = 952 (table 952). RK3 rungs 1.25x (7.86e-09, 960) and 2x (2.83e-08, 600): t = 0.8004/1.2811 = 0.6248; ln f = 6.8669 - 0.6248 x 0.4700 = 6.5732; f = 716 (table 716). Ratio 952/716 = 1.33 (table 1.331 from unrounded f).

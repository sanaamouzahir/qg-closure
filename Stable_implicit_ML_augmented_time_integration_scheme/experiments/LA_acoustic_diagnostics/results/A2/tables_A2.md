# L-A2 tables (code/a2_tables.py)

## Marches, Taylor–Green 16^3 (kappa x8); window = 24 CFL-1 intervals; cell = status; median inner its per pass (scheme steps; ramp if none); inner-cap hits; clause; end error vs RK3 h/4; raw f

| arm | M^-1 cost (f) | CFL 1 | CFL 2 | CFL 3 | CFL 4 | CFL 6 | CFL 8 |
|---|---|---|---|---|---|---|---|
| H | 6.00 | ok; inner med 13; caps 0; E1; err 3.17e-04; f 2977 | F@j2; inner med 38; caps 0; FAIL_floor_gt_1e-3; err -; f 769 | F@j2; inner med 100; caps 2; FAIL_floor_gt_1e-3; err -; f 939 | F@ramp7; inner med 8; caps 0; FAIL_floor_gt_1e-3; err -; f 769 | F@ramp7; inner med 10; caps 2; FAIL_floor_gt_1e-3; err -; f 939 | F@ramp7; inner med 8; caps 0; FAIL_floor_gt_1e-3; err -; f 769 |
| P | 6.60 | ok; inner med 13; caps 0; E1; err 3.17e-04; f 2777 | ok; inner med 75; caps 17; E1; err 4.07e-03; f 10363 | F@j2; inner med 100; caps 2; FAIL_floor_gt_1e-3; err -; f 1041 | F@j2; inner med 100; caps 7; FAIL_floor_gt_1e-3; err -; f 2053 | F@ramp7; inner med 8; caps 2; FAIL_floor_gt_1e-3; err -; f 1041 | F@ramp8; inner med 11; caps 7; FAIL_floor_gt_1e-3; err -; f 2053 |
| X | 0.20 | ok; inner med 7; caps 0; E1; err 3.17e-04; f 1787 | ok; inner med 12; caps 0; E1; err 4.07e-03; f 1935 | F@j2; inner med 30; caps 0; cap_hit; err -; f 1069 | F@j2; inner med 100; caps 2; FAIL_floor_gt_1e-3; err -; f 853 | F@ramp7; inner med 10; caps 0; cap_hit; err -; f 1069 | F@ramp8; inner med 7; caps 2; FAIL_floor_gt_1e-3; err -; f 853 |
| X3 | 2.40 | ok; inner med 4; caps 0; E1; err 3.17e-04; f 2099 | ok; inner med 7; caps 0; E1; err 4.07e-03; f 2285 | F@j2; inner med 16; caps 0; cap_hit; err -; f 1265 | F@j2; inner med 100; caps 2; FAIL_floor_gt_1e-3; err -; f 1347 | F@ramp7; inner med 6; caps 0; cap_hit; err -; f 1265 | F@ramp8; inner med 5; caps 2; FAIL_floor_gt_1e-3; err -; f 1347 |

Reading rule (spec L-A2 section 2): inner its <= 2 x the CFL-1 count to CFL 4, cost <= 1.5 x heat-only per application, no rung lost.

- H: CFL-1 median inner 13; 2: failed_step, 3: failed_step, 4: failed_ramp
- P: CFL-1 median inner 13; 2: 5.8x, 3: failed_step, 4: failed_step
- X: CFL-1 median inner 7; 2: 1.7x, 3: failed_step, 4: failed_step
- X3: CFL-1 median inner 4; 2: 1.8x, 3: failed_step, 4: failed_step

## Marches, Taylor–Green 32^3 (kappa x4); window = 24 CFL-1 intervals; cell = status; median inner its per pass (scheme steps; ramp if none); inner-cap hits; clause; end error vs RK3 h/4; raw f

| arm | M^-1 cost (f) | CFL 1 | CFL 2 | CFL 3 | CFL 4 | CFL 6 | CFL 8 |
|---|---|---|---|---|---|---|---|
| H | 10.11 | ok; inner med 14; caps 0; E1; err 2.97e-05; f 2577 | ok; inner med 62; caps 0; E1; err 3.82e-04; f 5797 | F@j2; inner med 100; caps 4; FAIL_floor_gt_1e-3; err -; f 1283 | F@j2; inner med 100; caps 2; FAIL_floor_gt_1e-3; err -; f 1287 | F@ramp7; inner med 10; caps 4; FAIL_floor_gt_1e-3; err -; f 1283 | F@ramp7; inner med 14; caps 2; FAIL_floor_gt_1e-3; err -; f 1287 |
| P | 10.16 | ok; inner med 17; caps 0; E1; err 2.93e-05; f 2539 | ok; inner med 100; caps 44; E1; err 3.84e-04; f 9177 | F@j2; inner med 100; caps 7; FAIL_floor_gt_1e-3; err -; f 2055 | F@j2; inner med 100; caps 10; FAIL_floor_gt_1e-3; err -; f 2291 | F@ramp7; inner med 27; caps 7; FAIL_floor_gt_1e-3; err -; f 2055 | F@ramp7; inner med 16; caps 10; FAIL_floor_gt_1e-3; err -; f 2291 |
| X | 0.42 | ok; inner med 9; caps 0; E1; err 2.91e-05; f 1497 | ok; inner med 22; caps 0; E1; err 3.84e-04; f 2043 | F@j2; inner med 100; caps 5; FAIL_floor_gt_1e-3; err -; f 1323 | F@j2; inner med 100; caps 6; FAIL_floor_gt_1e-3; err -; f 1651 | F@ramp7; inner med 8; caps 5; FAIL_floor_gt_1e-3; err -; f 1323 | F@ramp7; inner med 10; caps 6; FAIL_floor_gt_1e-3; err -; f 1651 |
| X3 | 2.85 | ok; inner med 5; caps 0; E1; err 2.91e-05; f 1613 | ok; inner med 13; caps 0; E1; err 3.84e-04; f 2391 | F@j2; inner med 100; caps 6; FAIL_floor_gt_1e-3; err -; f 2769 | F@j2; inner med 100; caps 6; FAIL_floor_gt_1e-3; err -; f 2905 | F@ramp7; inner med 4; caps 6; FAIL_floor_gt_1e-3; err -; f 2769 | F@ramp7; inner med 5; caps 6; FAIL_floor_gt_1e-3; err -; f 2905 |

Reading rule (spec L-A2 section 2): inner its <= 2 x the CFL-1 count to CFL 4, cost <= 1.5 x heat-only per application, no rung lost.

- H: CFL-1 median inner 14; 2: 4.4x, 3: failed_step, 4: failed_step
- P: CFL-1 median inner 17; 2: 5.9x, 3: failed_step, 4: failed_step
- X: CFL-1 median inner 9; 2: 2.4x, 3: failed_step, 4: failed_step
- X3: CFL-1 median inner 5; 2: 2.6x, 3: failed_step, 4: failed_step

Unit walls 16^3 (f-equivalents, median of 11 interleaved, [min, max]): f 1.00 [1.00, 1.00], X 0.20 [0.16, 0.32], H 6.00 [4.83, 8.32], P 6.60 [4.93, 11.17], X3 6.02 [4.83, 7.82], chord 6.14 [4.30, 6.43]

Unit walls 32^3 (f-equivalents, median of 11 interleaved, [min, max]): f 1.00 [1.00, 1.00], X 0.42 [0.34, 0.55], H 10.11 [8.35, 11.04], P 10.16 [8.55, 13.17], X3 5.17 [4.54, 6.52], chord 4.85 [3.95, 5.87]

Control (section 4): heat-only, cap 400, 32^3 CFL 3: its 261, status ok, final rel 3.00e-03, true rel 3.00e-03


# E25 tables: the E1 guard with reuse item 2 off

Built 2026-10-09 16:21 by code/e25_tables.py. Guard (Sanaa ruling 2026-10-09): E1 accepts at pass k only if theta_k < 1 and |G_k| <= c |G0| (c = 1e-3 heaters, hot bump; 1e-2 blasts, provisional). Ruled fail-safe unchanged. Errors: scheme norm, every cell of the box, against the stored reference (heaters and blasts: E12 RK3 at h/4; hot bump: E16 RK3 at dt_cond, E25's own files at 50 / 100 dt_cond). Costs measured: counted f calls (n_f, plus the RK3 start interval and 3 history calls), E15's f-equivalent column, wall seconds on one L40S (start interval + steps, diagnostics excluded).

## 0. Reference checks

| case | status | detail |
|---|---|---|
| weak heater 128^3 | matched | 75 files re-hashed against E15's manifest; missing 0, mismatched 0 |
| strong heater 128^3 | matched | 90 files re-hashed against E15's manifest; missing 0, mismatched 0 |
| blast 128^3 | matched | 62 files re-hashed against E15's manifest; missing 0, mismatched 0 |
| blast 64^3 | matched | 54 files re-hashed against E15's manifest; missing 0, mismatched 0 |
| hot bump 64^3 | ok | own RK3 at dt_cond, points j x 50 and j x 100 (j <= 31); 18 points also in E16's reference: bitwise equal 18, max rel diff 0 |

## 1. Marches: heaters (E1 + guard, items 1+3+5) vs E15 arm c; blasts (E1 + guard c = 1e-2) vs E15 arm b

| case | M x h_RK3 | dt | dx | t0 -> T (steps done / planned) | status | stop clauses | guard refusals | max theta at accept | max G/G0 at accept | error at T (j) | E15 error at T | max abs(err/err_E15 - 1) | steps with other clause or passes | f calls (E25 / E15) | f-equiv (E25 / E15) | wall s (E25 / E15) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weak heater 128^3 | 10 | 2.3097e-04 | 1/128 | 0.6000004 -> 0.6623616 (269 / 269) | ok | E1 269 | 0 | 0.0264 | 7.68e-05 | 6.17e-08 (270) | 6.17e-08 | 0.000205 | 0 of 269 | 2586 / 2586 | 4294 / 4294 | 254 / 248 |
| weak heater 128^3 | 20 | 4.6194e-04 | 1/128 | 0.6000004 -> 0.6623616 (134 / 134) | ok | E1 134 | 0 | 0.0146 | 5.53e-05 | 2.13e-07 (135) | 2.13e-07 | 8.88e-07 | 0 of 134 | 1556 / 1555 | 2782 / 2779 | 161 / 158 |
| weak heater 128^3 | 50 | 1.1548e-03 | 1/128 | 0.6000004 -> 0.6623616 (53 / 53) | ok | E1 53 | 0 | 0.0243 | 0.000197 | 1.35e-06 (54) | 1.35e-06 | 0 | 0 of 53 | 788 / 788 | 1455 / 1455 | 80 / 80 |
| weak heater 128^3 | 90 | 2.0787e-03 | 1/128 | 0.6000004 -> 0.6623616 (29 / 29) | ok | E1 29 | 0 | 0.0593 | 0.000542 | 4.24e-06 (30) | 4.24e-06 | 0.000285 | 0 of 29 | 630 / 629 | 1067 / 1064 | 56 / 55 |
| weak heater 128^3 | 100 | 2.3097e-03 | 1/128 | 0.6000004 -> 0.6623616 (26 / 26) | ok | E1 26 | 0 | 0.0584 | 1.26e-05 | 5.13e-06 (27) | 5.13e-06 | 0.00047 | 0 of 26 | 639 / 638 | 1074 / 1071 | 55 / 55 |
| weak heater 128^3 | 300 | 6.9290e-03 | 1/128 | 0.6000004 -> 0.6623616 (8 / 8) | ok | E1 8 | 0 | 0.271 | 8.52e-05 | 3.83e-05 (9) | 3.83e-05 | 0 | 0 of 8 | 1227 / 1227 | 1813 / 1813 | 93 / 92 |
| strong heater 128^3 | 10 | 2.8021e-05 | 1/128 | 1.1000020 -> 1.1252205 (899 / 899) | ok | S0_rel1e-6 899 | 0 | - | 6e-07 | 5.03e-08 (900) | 5.03e-08 | 0.000386 | 0 of 899 | 6327 / 6327 | 10438 / 10437 | 615 / 615 |
| strong heater 128^3 | 20 | 5.6041e-05 | 1/128 | 1.1000020 -> 1.1252205 (449 / 449) | ok | E1 449 | 0 | 0.00121 | 1.17e-05 | 5.63e-09 (450) | 5.67e-09 | 0.0103 | 0 of 449 | 3207 / 3207 | 5565 / 5565 | 321 / 321 |
| strong heater 128^3 | 50 | 1.4010e-04 | 1/128 | 1.1000020 -> 1.1252205 (179 / 179) | ok | E1 179 | 0 | 0.0253 | 6.41e-05 | 3.04e-08 (180) | 3.05e-08 | 0.0135 | 51 of 179 | 1519 / 1527 | 2711 / 2724 | 151 / 151 |
| strong heater 128^3 | 90 | 2.5219e-04 | 1/128 | 1.1000020 -> 1.1252205 (99 / 99) | ok | E1 99 | 0 | 0.0214 | 2.44e-06 | 9.95e-08 (100) | 9.95e-08 | 0.000103 | 0 of 99 | 1359 / 1363 | 2502 / 2512 | 134 / 134 |
| strong heater 128^3 | 450 | 1.2609e-03 | 1/128 | 1.1000020 -> 1.1252205 (19 / 19) | ok | E1 15, S0_rel1e-6 4 | 0 | 0.0579 | 4.11e-05 | 2.2e-06 (20) | 2.21e-06 | 0.00565 | 3 of 19 | 1630 / 1633 | 2183 / 2201 | 98 / 99 |
| strong heater 128^3 | 1000 | 2.8021e-03 | 1/128 | 1.1000020 -> 1.1252205 (1 / 8) | failed_step | FAIL_floor_gt_1e-3 1 | 0 | - | 0.00103 | 4.28e-06 (2) | 9.84e-06 | 0.000354 | 1 of 1 | 3031 / 3231 | 3113 / 3945 | 127 / 171 |
| blast 128^3 | 1 | 1.0115e-03 | 1/128 | 0.5007576 -> 0.7030483 (199 / 199) | ok | E1 199 | 0 | 0.0057 | 0.000105 | 1.1e-06 (200) | 1.1e-06 | 6.15e-10 | 0 of 199 | 2792 / 2792 | 3960 / 3960 | 217 / 220 |
| blast 128^3 | 2 | 2.0229e-03 | 1/128 | 0.5007576 -> 0.7030483 (99 / 99) | ok | E1 99 | 0 | 0.0269 | 0.00255 | 4.62e-06 (100) | 4.62e-06 | 3.39e-10 | 0 of 99 | 1449 / 1449 | 2090 / 2090 | 113 / 114 |
| blast 64^3 | 1 | 4.3337e-03 | 1/64 | 0.5020681 -> 1.0221106 (119 / 119) | ok | E1 119 | 0 | 0.0348 | 0.00567 | 6.21e-06 (120) | 6.21e-06 | 8.88e-10 | 0 of 119 | 1860 / 1860 | 2651 / 2651 | 31 / 32 |
| blast 64^3 | 2 | 8.6674e-03 | 1/64 | 0.5020681 -> 1.0221106 (49 / 59) | failed_step | E1 48, FAIL_floor_gt_1e-3 1 | 1 | 0.0467 | 0.00959 | 2.86e-05 (50) | 2.75e-05 | 0.000306 | 1 of 49 | 899 / 1071 | 1299 / 1547 | 15 / 19 |

Guard refusals in detail (step j, pass, theta, G/G0, reason, final clause of the step, passes of the step):

- blast 64^3 at 2 h_RK3: step 50 pass 2, theta 0.0173, G/G0 0.0106 (|G| > c |G0|) -> step ended FAIL_floor_gt_1e-3 after 3 passes

## 2. Answer checks (E15 Run D design: 10 lockstep steps against the E14 tight solve; pass = |u - u_tight| <= 0.1 x one-step error)

| case | M x h_RK3 | steps passing (E25 / E15 comparison arm) | ratio min / median / max (E25) | ratio max (E15) | guard refusals | stop clauses (E25) | tight spread max / judgeable |
|---|---|---|---|---|---|---|---|
| weak heater 128^3 | 20 | 10 / 10 | 8.87e-05 / 0.00015 / 0.00209 | 0.00209 | 0 | E1 10 | 0 / yes |
| weak heater 128^3 | 90 | 9 / 9 | 0.00139 / 0.00256 / 0.259 | 0.259 | 0 | E1 10 | 0 / yes |
| strong heater 128^3 | 450 | 8 / 8 | 0.00242 / 0.00818 / 0.488 | 0.381 | 0 | E1 9, S0_rel1e-6 1 | 0 / yes |
| blast 128^3 | 2 | 10 / 10 | 5.8e-05 / 0.00161 / 0.00761 | 0.00761 | 0 | E1 10 | 0 / yes |

## 3. Hot conduction bump 64^3 (dt_cond = 3.2305e-8, 30 steps), E1 + guard c = 1e-3, items 1+3+5

| arm | M x dt_cond | dt | status | steps done / 30 | stop clauses | guard refusals | failed at step | why | passes of the failing step | theta per pass (failing step) | G/G0 per pass (failing step) | first positivity loss | error at last step | f calls | wall s | E16 arm i / E21 arm i5 / E16 arm ii: steps done, clauses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i5g | 50 | 1.6152e-06 | ok | 30 | E1 30 | 5 | - | - | - | - | - | - | 3.36e-06 (j 31) | 504 | 8 | i: -; i5: -; ii: - |
| ii5g | 50 | 1.6152e-06 | ok | 30 | E1 30 | 0 | - | - | - | - | - | - | 3.51e-06 (j 31) | 454 | 7 | i: -; i5: -; ii: - |
| i5g | 100 | 3.2305e-06 | ok | 30 | E1 30 | 8 | - | - | - | - | - | - | 6.96e-06 (j 31) | 646 | 9 | i: -; i5: -; ii: - |
| ii5g | 100 | 3.2305e-06 | ok | 30 | E1 30 | 1 | - | - | - | - | - | - | 7.53e-06 (j 31) | 611 | 8 | i: -; i5: -; ii: - |
| i5g | 200 | 6.4610e-06 | failed_step | 1 | FAIL_floor_gt_1e-3 1 | 0 | 2 | floor over passes > 1e-3 |G0| | 2 | -, 0.951 | 0.51, 0.53 | - | 0.00705 (j 2) | 611 | 3 | i: 30, E1 30; i5: 1, FAIL_floor_gt_1e-3 1; ii: 30, E1 30 |
| ii5g | 200 | 6.4610e-06 | ok | 30 | E1 30 | 2 | - | - | - | - | - | - | 1.49e-05 (j 31) | 917 | 10 | i: 30, E1 30; i5: 1, FAIL_floor_gt_1e-3 1; ii: 30, E1 30 |
| i5g | 500 | 1.6152e-05 | failed_step | 1 | nonfinite 1 | 0 | 2 | nonfinite | 1 | - | nan | p at [32, 32, 32], after pass 1 | - (j None) | 1507 | 7 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 30 |
| ii5g | 500 | 1.6152e-05 | ok | 30 | E1 30 | 7 | - | - | - | - | - | - | 3.15e-05 (j 31) | 1852 | 16 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 30 |
| i5g | 1000 | 3.2305e-05 | failed_step | 1 | nonfinite 1 | 0 | 2 | nonfinite | 1 | - | nan | p at [32, 32, 31], after pass 1 | - (j None) | 3007 | 15 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 25, S0_rel1e-6 5 |
| ii5g | 1000 | 3.2305e-05 | ok | 30 | E1 30 | 12 | - | - | - | - | - | - | 5.17e-05 (j 31) | 3383 | 25 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 25, S0_rel1e-6 5 |
| i5g | 3000 | 9.6914e-05 | failed_step | 1 | nonfinite 1 | 0 | 2 | nonfinite | 1 | - | nan | p at [32, 32, 32], after pass 1 | - (j None) | 9007 | 44 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 30 |
| ii5g | 3000 | 9.6914e-05 | failed_step | 1 | FAIL_floor_gt_1e-3 1 | 1 | 2 | floor over passes > 1e-3 |G0| | 2 | -, 0.0657 | 0.32, 0.32 | - | 0.000832 (j 2) | 9018 | 44 | i: 1, nonfinite 1; i5: 1, nonfinite 1; ii: 30, E1 30 |

Guard refusals on the hot bump (step j, pass, theta, G/G0, reason, final clause, passes):

- i5g at 50 dt_cond: step 2 pass 5, theta 0.199, G/G0 0.00221 (|G| > c |G0|) -> E1 after 6 passes
- i5g at 50 dt_cond: step 3 pass 4, theta 0.117, G/G0 0.00197 (|G| > c |G0|) -> E1 after 5 passes
- i5g at 50 dt_cond: step 4 pass 3, theta 0.0178, G/G0 0.00413 (|G| > c |G0|) -> E1 after 4 passes
- i5g at 50 dt_cond: step 5 pass 3, theta 0.0579, G/G0 0.00221 (|G| > c |G0|) -> E1 after 4 passes
- i5g at 50 dt_cond: step 6 pass 3, theta 0.0497, G/G0 0.00133 (|G| > c |G0|) -> E1 after 4 passes
- i5g at 100 dt_cond: step 2 pass 7, theta 0.114, G/G0 0.00228 (|G| > c |G0|) -> E1 after 8 passes
- i5g at 100 dt_cond: step 3 pass 3, theta 0.0545, G/G0 0.00833 (|G| > c |G0|) -> E1 after 5 passes
- i5g at 100 dt_cond: step 3 pass 4, theta 0.165, G/G0 0.00233 (|G| > c |G0|) -> E1 after 5 passes
- i5g at 100 dt_cond: step 4 pass 3, theta 0.0349, G/G0 0.00546 (|G| > c |G0|) -> E1 after 6 passes
- i5g at 100 dt_cond: step 4 pass 4, theta 0.188, G/G0 0.00123 (|G| > c |G0|) -> E1 after 6 passes
- i5g at 100 dt_cond: step 5 pass 3, theta 0.0205, G/G0 0.00298 (|G| > c |G0|) -> E1 after 4 passes
- i5g at 100 dt_cond: step 6 pass 3, theta 0.0141, G/G0 0.00182 (|G| > c |G0|) -> E1 after 4 passes
- i5g at 100 dt_cond: step 7 pass 3, theta 0.0113, G/G0 0.00115 (|G| > c |G0|) -> E1 after 4 passes
- ii5g at 100 dt_cond: step 2 pass 3, theta 0.0774, G/G0 0.00122 (|G| > c |G0|) -> E1 after 4 passes
- ii5g at 200 dt_cond: step 2 pass 3, theta 0.101, G/G0 0.00333 (|G| > c |G0|) -> E1 after 5 passes
- ii5g at 200 dt_cond: step 2 pass 4, theta 0.186, G/G0 0.00123 (|G| > c |G0|) -> E1 after 5 passes
- ii5g at 500 dt_cond: step 2 pass 3, theta 0.132, G/G0 0.0135 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 500 dt_cond: step 2 pass 4, theta 0.215, G/G0 0.00655 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 500 dt_cond: step 2 pass 5, theta 0.217, G/G0 0.00327 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 500 dt_cond: step 2 pass 6, theta 0.254, G/G0 0.00162 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 500 dt_cond: step 3 pass 3, theta 0.101, G/G0 0.00306 (|G| > c |G0|) -> E1 after 5 passes
- ii5g at 500 dt_cond: step 3 pass 4, theta 0.122, G/G0 0.00126 (|G| > c |G0|) -> E1 after 5 passes
- ii5g at 500 dt_cond: step 4 pass 3, theta 0.0884, G/G0 0.00147 (|G| > c |G0|) -> E1 after 4 passes
- ii5g at 1000 dt_cond: step 2 pass 3, theta 0.154, G/G0 0.0511 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 2 pass 4, theta 0.247, G/G0 0.0272 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 2 pass 5, theta 0.218, G/G0 0.0135 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 2 pass 6, theta 0.288, G/G0 0.00664 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 2 pass 7, theta 0.332, G/G0 0.0033 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 2 pass 8, theta 0.366, G/G0 0.00165 (|G| > c |G0|) -> E1 after 9 passes
- ii5g at 1000 dt_cond: step 3 pass 3, theta 0.0942, G/G0 0.0121 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 1000 dt_cond: step 3 pass 4, theta 0.128, G/G0 0.00637 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 1000 dt_cond: step 3 pass 5, theta 0.171, G/G0 0.00331 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 1000 dt_cond: step 3 pass 6, theta 0.207, G/G0 0.00168 (|G| > c |G0|) -> E1 after 7 passes
- ii5g at 1000 dt_cond: step 4 pass 4, theta 0.138, G/G0 0.0016 (|G| > c |G0|) -> E1 after 5 passes
- ii5g at 1000 dt_cond: step 5 pass 2, theta 0.00475, G/G0 0.00208 (|G| > c |G0|) -> E1 after 3 passes
- ii5g at 3000 dt_cond: step 2 pass 2, theta 0.0657, G/G0 0.322 (|G| > c |G0|) -> FAIL_floor_gt_1e-3 after 2 passes

## 3b. Replicas of the strong heater at 1000 h_RK3 (same configuration, fresh process each; GPU run-to-run non-determinism)

| run | status | steps done / 8 | stop clauses | guard refusals | step-2 G0 | step-2 G/G0 per pass | failed at | error at last checkpoint (j) | f calls | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| E15 arm c (no guard) | ok | 8 | E1 5, S0_rel1e-6 3 | 0 | 226.680910395 | 0.0251, 0.0147, 0.000274, 6.46e-05, 1.34e-05 | - | 9.84e-06 (9) | 3231 | 171 |
| E25 ladder cell | failed_step | 1 | FAIL_floor_gt_1e-3 1 | 0 | 226.680906808 | 0.0206, 0.013, 0.00106, 0.00103 | 2 | 4.28e-06 (2) | 3031 | 127 |
| E25 replica r2 | ok | 8 | E1 7, S0_rel1e-6 1 | 0 | 226.680910395 | 0.0251, 0.0147, 0.000279, 3.48e-05, 3.02e-06 | - | 9.98e-06 (9) | 3197 | 162 |
| E25 replica r3 | failed_step | 1 | FAIL_floor_gt_1e-3 1 | 0 | 226.680906808 | 0.0206, 0.013, 0.00106, 0.00103 | 2 | 4.28e-06 (2) | 3031 | 127 |
| E25 replica r4 | failed_step | 1 | FAIL_floor_gt_1e-3 1 | 0 | 226.680906808 | 0.0206, 0.013, 0.00106, 0.00103 | 2 | 4.28e-06 (2) | 3031 | 127 |

## 4. Items to reconcile (generated)

- NEW|Q1a_128|x10|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.000205) -- STOP and reconcile
- NEW|Q1a_128|x20|g: differs from E15 arm c (0 steps other clause/passes, max err dev 8.88e-07) -- STOP and reconcile
- NEW|Q1a_128|x90|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.000285) -- STOP and reconcile
- NEW|Q1a_128|x100|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.00047) -- STOP and reconcile
- NEW|H1_128|x10|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.000386) -- STOP and reconcile
- NEW|H1_128|x20|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.0103) -- STOP and reconcile
- NEW|H1_128|x50|g: differs from E15 arm c (51 steps other clause/passes, max err dev 0.0135) -- STOP and reconcile
- NEW|H1_128|x90|g: differs from E15 arm c (0 steps other clause/passes, max err dev 0.000103) -- STOP and reconcile
- NEW|H1_128|x450|g: differs from E15 arm c (3 steps other clause/passes, max err dev 0.00565) -- STOP and reconcile
- NEW|H1_128|x1000|g: differs from E15 arm c (1 steps other clause/passes, max err dev 0.000354) -- STOP and reconcile


### d_toy_g.json (stop rule: ruling)

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 25.5, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 1.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999382 [0.99938, 0.99938] | 0.999381 | 8.4 | 89.2 | 10 | 9/1/0/0 | 4.5e-03; 4.6e-03 | - | 2.6e-07 | 1.67e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.999382 [0.99938, 0.99938] | 0.999381 | 7.5 | 87.2 | 10 | 7/2/0/1 | 4.5e-03; 4.6e-03 | - | 2.7e-07 | 1.46e+03 |
| Step9 full residual | ok, 10 steps | 0.999449 [0.99945, 0.99945] | 0.999449 | 9.1 | 89.7 | 10 | 2/3/0/5 | 4.6e-04; 4.6e-04 | 6.5e-05 | 2.5e-07 | 1.83e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.999449 [0.99945, 0.99945] | 0.999449 | 9.4 | 90.9 | 10 | 0/3/0/7 | 4.6e-04; 4.6e-04 | 1.5e-04 | 2.3e-07 | 1.91e+03 |
| Step9 linearised about u^P | ok, 10 steps | 0.99945 [0.99945, 0.99945] | 0.999449 | 2 | 4.8 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.0434 | 6.5e-08 | 58.4 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.99945 [0.99945, 0.99945] | 0.999449 | 2 | 5.1 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.0433 | 6.5e-08 | 60.8 |
| Step9 frozen at u_n | ok, 10 steps | 0.999451 [0.99945, 0.99945] | 0.999449 | 2 | 6.2 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.171 | 1.8e-07 | 64.6 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999451 [0.99945, 0.99945] | 0.999449 | 2 | 6.4 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.171 | 1.9e-07 | 66.2 |

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 50.9, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.0651)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0584; 0.0584 | - | 1.0e-04 | 448 |
| production (no sound in L) + floor | ok, 10 steps | 0.978672 [0.97866, 0.97869] | 0.97867 | 10 | 99.6 | 10 | 0/0/0/10 | 0.0584; 0.0591 | - | 1.2e-06 | 2.21e+03 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.163; 0.163 | n/a (true-G ref not converged) | 0.0124 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.0115; 0.0115 | n/a (true-G ref not converged) | 1.6e-03 | 668 |
| Step9 linearised about u^P | ok, 10 steps | 0.988877 [0.98887, 0.98889] | 0.988875 | 2 | 12.4 | 0 | 10/0/0/0 | 0.0109; 0.0109 | n/a (true-G ref not converged) | 2.9e-06 | 124 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.988878 [0.98888, 0.98888] | 0.988875 | 2 | 11.3 | 0 | 10/0/0/0 | 0.0109; 0.0109 | n/a (true-G ref not converged) | 2.8e-06 | 114 |
| Step9 frozen at u_n | ok, 10 steps | 0.988885 [0.98888, 0.98889] | 0.988875 | 3 | 15.8 | 0 | 10/0/0/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 3.6e-07 | 221 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.988885 [0.98888, 0.98889] | 0.988875 | 3 | 14.7 | 0 | 10/0/0/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 3.6e-07 | 207 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 89.1, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 854)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.332; 0.332 | - | 6.2e-04 | 668 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.331; 0.331 | - | 3.1e-04 | 668 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 4.68; 4.68 | n/a (true-G ref not converged) | 0.518 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 6.61; 6.61 | n/a (true-G ref not converged) | 0.0806 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.48; 0.48 | n/a (true-G ref not converged) | 1.7e-03 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.354; 0.354 | n/a (true-G ref not converged) | 2.3e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 2, 2 steps | 0.886175 [0.88617, 0.88617] | 0.929643 | 2.5 | 82 | 2 | 0/1/1/0 | 0.208; 0.278 | n/a (true-G ref not converged) | 0.015 | 910 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.929646 [0.92964, 0.92965] | 0.929642 | 3 | 50.7 | 0 | 10/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 3.2e-07 | 683 |

**rest_y7**: y = 7, acoustic CFL 17.8, Δt/h_RK3 = 178, |R(iy)| = 0.72867; tight full-G step-1 solve: NOT reached after 5 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.15; 2.15 | - | 0.146 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.05; 2.05 | - | 1.1e-04 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 7.29; 7.29 | n/a (true-G ref not converged) | 5.2e-03 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 4.4; 4.4 | n/a (true-G ref not converged) | 1.3e-03 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.18; 2.18 | n/a (true-G ref not converged) | 3.0e-04 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.07; 2.07 | n/a (true-G ref not converged) | 5.8e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 1.79; 1.79 | n/a (true-G ref not converged) | 8.6e-05 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 8, 8 steps | 0.728632 [0.72863, 0.72864] | 0.728633 | 6.8 | 100 | 8 | 5/0/1/2 | 2; 2 | n/a (true-G ref not converged) | 1.6e-03 | 2.99e+03 |

**cf_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 25.5, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999829 [0.99983, 0.99983] | 0.999829 | 7.8 | 94.1 | 10 | 1/6/0/3 | 1.1e-03; 1.1e-03 | - | 3.2e-07 | 1.65e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.999829 [0.99983, 0.99983] | 0.999829 | 7.6 | 92.9 | 10 | 1/7/0/2 | 1.1e-03; 1.1e-03 | - | 3.0e-07 | 1.58e+03 |
| Step9 full residual | failed_stop_rule at step 2, 2 steps | 0.997964 [0.99796, 0.99796] | 0.997936 | 6 | 90.2 | 2 | 0/0/1/1 | 4.0e-03; 4.0e-03 | 2.1e-05 | 4.2e-07 | 1.21e+03 |
| Step9 full residual + floor | failed_stop_rule at step 3, 3 steps | 0.998841 [0.99796, 0.99972] | 0.998512 | 7.3 | 92.2 | 3 | 0/0/1/2 | 4.0e-03; 4.0e-03 | 8.9e-06 | 2.4e-07 | 1.51e+03 |
| Step9 linearised about u^P | ok, 10 steps | 0.999109 [0.99802, 1] | 0.998828 | 2 | 14 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 4.5e-03 | 1.0e-07 | 136 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.999109 [0.99802, 1] | 0.998828 | 2 | 13.9 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 4.5e-03 | 1.0e-07 | 135 |
| Step9 frozen at u_n | ok, 10 steps | 0.999108 [0.99802, 1] | 0.998828 | 2 | 14.6 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 0.0212 | 1.4e-07 | 138 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999108 [0.99802, 1] | 0.998828 | 2 | 14.3 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 0.0212 | 1.4e-07 | 134 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 50.9, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 509)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 5, 5 steps | 0.996553 [0.99655, 0.99656] | 0.99655 | 8.4 | 100 | 5 | 0/1/1/3 | 0.0163; 0.0167 | - | 1.1e-04 | 1.87e+03 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0162; 0.0162 | - | 4.7e-05 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.529; 0.529 | n/a (true-G ref not converged) | 0.0288 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.493; 0.493 | n/a (true-G ref not converged) | 0.0493 | 224 |
| Step9 linearised about u^P | ok, 10 steps | 0.971889 [0.95291, 0.9895] | 0.96183 | 2 | 79 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 7.1e-06 | 711 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.971889 [0.95291, 0.9895] | 0.96183 | 2 | 82 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 7.1e-06 | 738 |
| Step9 frozen at u_n | ok, 10 steps | 0.971889 [0.9529, 0.9895] | 0.96183 | 3 | 85.1 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 1.8e-07 | 1.14e+03 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.971889 [0.9529, 0.9895] | 0.96183 | 3 | 84.3 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 1.8e-07 | 1.13e+03 |

**cf_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 89.1, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 1.04e+03)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 5 | 100 | 1 | 0/0/1/0 | 0.116; 0.116 | - | 1.3e-03 | 1.11e+03 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.118; 0.118 | - | 9.4e-04 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 11.8; 11.8 | n/a (true-G ref not converged) | 0.564 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 1.98; 1.98 | n/a (true-G ref not converged) | 0.525 | 446 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.854; 0.854 | n/a (true-G ref not converged) | 0.056 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.888; 0.888 | n/a (true-G ref not converged) | 0.0604 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.743; 0.743 | n/a (true-G ref not converged) | 0.362 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.754; 0.754 | n/a (true-G ref not converged) | 0.0344 | 887 |

**drv_M20**: y = 2.36, acoustic CFL 6, Δt/h_RK3 = 60, |R(iy)| = 0.97955; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 485)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.101; 0.101 | - | 6.2e-04 | 668 |
| production (no sound in L) + floor | failed_stop_rule at step 2, 2 steps | 0.96248 [0.96248, 0.96248] | 0.962451 | 7 | 100 | 2 | 0/1/1/0 | 0.101; 0.0983 | - | 4.9e-04 | 1.56e+03 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.309; 0.309 | n/a (true-G ref not converged) | 0.273 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.157; 0.157 | n/a (true-G ref not converged) | 0.0296 | 224 |
| Step9 linearised about u^P | ok, 10 steps | 0.979259 [0.97925, 0.97926] | 0.979253 | 2 | 17.8 | 0 | 10/0/0/0 | 0.0217; 0.0217 | n/a (true-G ref not converged) | 4.3e-06 | 170 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.979259 [0.97925, 0.97926] | 0.979253 | 2 | 14.1 | 0 | 10/0/0/0 | 0.0217; 0.0217 | n/a (true-G ref not converged) | 4.3e-06 | 137 |
| Step9 frozen at u_n | failed_stop_rule at step 9, 9 steps | 0.979262 [0.97926, 0.97927] | 0.979253 | 2.9 | 35.6 | 1 | 8/0/1/0 | 0.0216; 0.0216 | n/a (true-G ref not converged) | 1.9e-04 | 465 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 9, 9 steps | 0.979262 [0.97926, 0.97927] | 0.979253 | 2.9 | 31.3 | 1 | 8/0/1/0 | 0.0216; 0.0216 | n/a (true-G ref not converged) | 9.0e-04 | 412 |

**drv_M60**: y = 7.07, acoustic CFL 18, Δt/h_RK3 = 180, |R(iy)| = 0.72490; tight full-G step-1 solve: NOT reached after 12 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.28; 2.28 | - | 0.54 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 1.85; 1.85 | - | 1.5e-03 | 668 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 20.9; 20.9 | n/a (true-G ref not converged) | 0.0198 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 29.5; 29.5 | n/a (true-G ref not converged) | 0.567 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 3.06; 3.06 | n/a (true-G ref not converged) | 0.0145 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.25; 2.25 | n/a (true-G ref not converged) | 3.7e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.02; 2.02 | n/a (true-G ref not converged) | 0.019 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 1.83; 1.83 | n/a (true-G ref not converged) | 3.6e-05 | 1.33e+03 |


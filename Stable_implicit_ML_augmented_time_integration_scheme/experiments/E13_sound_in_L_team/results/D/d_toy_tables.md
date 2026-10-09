
### d_toy.json (stop rule: ruling)

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 17, |R(iy)| = 0.98916; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 61.6556 [61.656, 61.656] | 0.981733 | 5.5 | 92.9 | 2 | 0/0/1/1 | 1.16e+03; 583 | - | 0.0382 | 1.14e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.978588 [0.97858, 0.9786] | 0.978589 | 9.9 | 92.6 | 10 | 7/0/0/3 | 0.0584; 0.0591 | - | 2.7e-08 | 2.04e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.988783 [0.98877, 0.98879] | 0.988788 | 4.5 | 18 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 1.5e-06 | 4.8e-08 | 197 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.988793 [0.98877, 0.98882] | 0.988788 | 2 | 15.6 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 0.0286 | 7.2e-07 | 152 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.988801 [0.98879, 0.98881] | 0.988788 | 3 | 12.9 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 6.3e-03 | 5.7e-08 | 184 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 29.7, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 6.6e+04)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 0.863413 [0.86341, 0.86341] | 0.843228 | 2.5 | 86 | 2 | 0/1/1/0 | 0.352; 20.9 | - | 0.333 | 480 |
| production (no sound in L) + floor | failed_stop_rule at step 3, 3 steps | 0.836423 [0.83063, 0.84221] | 0.838877 | 4.3 | 97.7 | 3 | 0/2/1/0 | 0.331; 0.327 | - | 7.7e-06 | 942 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 38 | 0 | 0/0/1/0 | 1.54; 1.54 | n/a (true-G ref not converged) | 8.5e-05 | 88 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.328; 0.328 | n/a (true-G ref not converged) | 4.2e-03 | 892 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.92958 [0.92958, 0.92958] | 0.929574 | 3 | 30.1 | 0 | 10/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 9.3e-08 | 410 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 22.1, |R(iy)| = 0.98916; tight full-G step-1 solve: reached 1e-6 after 8 passes (‖G‖/‖G0‖ 5.5e-09)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0161; 0.0161 | - | 3.5e-05 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0162; 0.0162 | - | 2.9e-05 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 3, 3 steps | 0.955375 [0.94249, 0.96827] | 0.949638 | 5.3 | 98.9 | 3 | 2/0/1/0 | 0.0443; 0.0443 | 7.9e-08 | 3.2e-06 | 1.17e+03 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.965178 [0.93266, 0.99299] | 0.958895 | 3.6 | 99.4 | 10 | 9/1/0/0 | 0.0444; 0.0428 | 0.0132 | 1.1e-03 | 1.59e+03 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.964413 [0.93457, 0.99298] | 0.958895 | 3 | 98.9 | 10 | 10/0/0/0 | 0.0443; 0.0428 | 2.7e-03 | 1.5e-07 | 1.31e+03 |

**drv_M20**: y = 2.36, acoustic CFL 6, Δt/h_RK3 = 20, |R(iy)| = 0.97955; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 2.9293 [2.9293, 2.9293] | 0.962371 | 6 | 95.2 | 2 | 0/0/1/1 | 15.5; 9.15 | - | 0.0365 | 1.27e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.955852 [0.95576, 0.95602] | 0.955917 | 7.1 | 96.6 | 10 | 0/8/0/2 | 0.101; 0.101 | - | 1.3e-07 | 1.53e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.979161 [0.97914, 0.97917] | 0.979162 | 5 | 24.5 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 1.8e-07 | 4.5e-08 | 288 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.979166 [0.97915, 0.97918] | 0.979162 | 2 | 21.1 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 0.029 | 5.5e-06 | 201 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.979176 [0.97917, 0.97918] | 0.979162 | 3 | 16.8 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 3.5e-03 | 4.3e-08 | 236 |

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 8.49, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 5 passes (‖G‖/‖G0‖ 9.5e-09)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999332 [0.99933, 0.99933] | 0.999331 | 3.4 | 44.3 | 0 | 10/0/0/0 | 4.5e-03; 4.6e-03 | - | 3.7e-08 | 344 |
| production (no sound in L) + floor | ok, 10 steps | 0.999332 [0.99933, 0.99933] | 0.999331 | 3 | 42.3 | 0 | 10/0/0/0 | 4.5e-03; 4.6e-03 | - | 3.7e-08 | 290 |
| Step9 full residual + floor | ok, 10 steps | 0.999399 [0.99939, 0.9994] | 0.999398 | 3.9 | 10.1 | 0 | 10/0/0/0 | 4.2e-04; 4.2e-04 | 5.0e-06 | 1.1e-07 | 104 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.999398 [0.9994, 0.9994] | 0.999398 | 2 | 6.9 | 0 | 10/0/0/0 | 4.3e-04; 4.2e-04 | 0.0724 | 6.2e-08 | 75.2 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999402 [0.9994, 0.9994] | 0.999398 | 2 | 6.35 | 0 | 10/0/0/0 | 4.3e-04; 4.3e-04 | 0.202 | 9.8e-08 | 65.8 |


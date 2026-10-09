
### d3b_jxf.json (stop rule: ruling)

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 2.83, |R(iy)| = 0.99962; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 1.7e-06)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | wall limit after 4 steps, 4 steps | 0.999377 [0.99938, 0.99938] | 0.999376 | 8 | 88.4 | 4 | 4/0/0/0 | 5.1e-03; 5.1e-03 | - | 2.6e-07 | 1.57e+03 |
| Step9 full residual + floor | wall limit after 5 steps, 5 steps | 0.999445 [0.99944, 0.99944] | 0.999443 | 8.8 | 84.3 | 5 | 0/2/0/3 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 1.8e-07 | 1.69e+03 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.999445 [0.99944, 0.99945] | 0.999444 | 2 | 5.12 | 0 | 8/0/0/0 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 6.1e-08 | 61 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.999446 [0.99944, 0.99945] | 0.999444 | 2 | 6.25 | 0 | 8/0/0/0 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 1.7e-07 | 65 |

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 5.66, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.0122)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.458; 0.458 | - | 5.8e-03 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 6.6e-05 | 446 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.988868 [0.98887, 0.98887] | 0.988865 | 2 | 9.38 | 0 | 8/0/0/0 | 0.0103; 0.0103 | n/a (true-G ref not converged) | 1.4e-06 | 97.5 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.988878 [0.98887, 0.98888] | 0.988865 | 3 | 11.8 | 0 | 8/0/0/0 | 0.0103; 0.0103 | n/a (true-G ref not converged) | 9.8e-08 | 170 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 9.9, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 1 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.4; 0.4 | - | 1.8e-03 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 208; 208 | n/a (true-G ref not converged) | 0.322 | 224 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 5, 5 steps | 0.904767 [0.88786, 0.92167] | 0.929633 | 3 | 88.5 | 3 | 3/1/1/0 | 0.106; 0.113 | n/a (true-G ref not converged) | 0.0317 | 1.18e+03 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.929637 [0.92963, 0.92964] | 0.929632 | 3 | 26.3 | 0 | 8/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 2.5e-07 | 359 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 7.36, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 11 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.0163; 0.0163 | - | 3.5e-05 | 668 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.858; 0.858 | n/a (true-G ref not converged) | 0.0794 | 224 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.973632 [0.9529, 0.98949] | 0.963121 | 2 | 64.6 | 0 | 8/0/0/0 | 0.033; 0.0322 | n/a (true-G ref not converged) | 7.3e-06 | 583 |
| Step9 frozen at u_n + floor | wall limit after 7 steps, 7 steps | 0.971792 [0.95289, 0.98949] | 0.961486 | 3 | 64.1 | 0 | 7/0/0/0 | 0.033; 0.0317 | n/a (true-G ref not converged) | 1.8e-07 | 858 |

**tgv_M20**: y = 6.46, acoustic CFL 16.4, Δt/h_RK3 = 20, |R(iy)| = 0.75903; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.478)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.207; 0.207 | - | 3.1e-05 | 668 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.423; 0.423 | n/a (true-G ref not converged) | 2.8e-07 | 446 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.41; 0.41 | n/a (true-G ref not converged) | 3.0e-06 | 892 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.347; 0.347 | n/a (true-G ref not converged) | 2.1e-06 | 887 |


# Floor-fix job: observed order and floor terms per arm (rows of /home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fd_relstop/run_hff)

p = log(e_i / e_j) / log(dt_i / dt_j) between adjacent completed rungs (rel l2; scheme norm beside). Floor terms per row: fallbacks / steps, accepted leaves (dt / h_RK3: count), sum h^5 of the leaves, stop-error sums (start / pieces / formula, scheme norm), start-level errors (rel l2 at c = M, 2M, 3M or the exact-history levels), start-ramp and fallback halvings, cap / e_ref counters, the effective floor knobs.  Use rel l2 for KH verdicts (the KH scheme norm has its own ~2.5e-7 floor).

## ff_A1__w14ac168d, KHr_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 8 | ok | 1.9e-08 | - | 2.24e-07 | - | 0/250 | 8:247 | 6.71e-11 | 4.88e-12/0/2.08e-07 | 2.35e-09/1.73e-09/1.63e-09 | 0/0 | 0/0 |
| 200 | 10 | ok | 2.77e-08 | 1.68 | 3.23e-07 | 1.64 | 0/200 | 10:197 | 1.63e-10 | 7.88e-12/0/3.39e-07 | 3.81e-09/2.63e-09/2.4e-09 | 0/0 | 0/0 |
| 160 | 12.5 | ok | 4.19e-08 | 1.85 | 5.34e-07 | 2.25 | 0/160 | 12.5:157 | 3.97e-10 | 1.04e-11/0/5.48e-07 | 5.57e-09/3.74e-09/3.29e-09 | 0/0 | 0/0 |
| 130 | 15.38 | ok | 4.33e-08 | 0.16 | 4.71e-07 | -0.60 | 23/130 | 7.692:46 15.38:104 | 7.53e-10 | 1.02e-11/1.03e-08/7.92e-07 | -/-/- | 0/0 | 0/8 |
| 100 | 20 | ok | 3.01e-08 | -1.39 | 3.2e-07 | -1.48 | 86/100 | 10:172 20:11 | 4.34e-10 | 1.48e-11/8.63e-08/3.43e-07 | 8.99e-09/1.26e-08/1.77e-08 | 0/0 | 0/63 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_A1__w14ac168d, TGVL_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 10 | ok | 1.23e-08 | - | 2.01e-08 | - | 0/200 | 10:197 | 2.23e-10 | 6.67e-12/0/2.5e-08 | 6.98e-10/5.09e-10/4.96e-10 | 0/0 | 0/0 |
| 160 | 12.5 | ok | 1.67e-08 | 1.37 | 2.77e-08 | 1.44 | 0/160 | 12.5:157 | 5.42e-10 | 7.69e-12/0/3.27e-08 | 8.99e-10/6.74e-10/6.27e-10 | 0/0 | 0/0 |
| 130 | 15.38 | ok | 2.46e-08 | 1.87 | 4.11e-08 | 1.90 | 0/130 | 15.38:127 | 1.24e-09 | 7.67e-12/0/5.48e-08 | -/-/- | 0/0 | 0/0 |
| 100 | 20 | ok | 4.75e-08 | 2.50 | 7.56e-08 | 2.32 | 0/100 | 20:97 | 3.51e-09 | 1.23e-11/0/1.14e-07 | 1.21e-09/1.36e-09/1.7e-09 | 0/0 | 0/0 |
| 80 | 25 | ok | 1.06e-07 | 3.58 | 1.71e-07 | 3.65 | 0/80 | 25:77 | 8.5e-09 | 1.44e-11/0/1.99e-07 | 1.84e-09/3.52e-09/4.66e-09 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_A1__w14ac168d__T400, KHr_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.08e-09 | - | 8.38e-09 | - | 0/160 | 2.5:157 | 1.27e-13 | 3.51e-12/0/6.88e-09 | 2.69e-10/2.01e-10/1.32e-10 | 0/0 | 0/0 |
| 80 | 5 | ok | 3.99e-09 | 1.89 | 3.31e-08 | 1.98 | 0/80 | 5:77 | 1.99e-12 | 3.84e-12/0/2.78e-08 | 7.2e-10/5.7e-10/5.06e-10 | 0/0 | 0/0 |
| 40 | 10 | ok | 2.12e-08 | 2.41 | 1.38e-07 | 2.06 | 0/40 | 10:37 | 3.07e-11 | 7.88e-12/0/9.67e-08 | 3.81e-09/2.63e-09/2.4e-09 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 4.3e-08 | 3.17 | 2.28e-07 | 2.26 | 0/32 | 12.5:29 | 7.34e-11 | 1.04e-11/0/1.53e-07 | 5.57e-09/3.74e-09/3.29e-09 | 0/0 | 0/0 |
| 20 | 20 | ok | 6.78e-08 | 0.97 | 1.87e-07 | -0.43 | 14/20 | 10:28 20:3 | 1.03e-10 | 1.48e-11/4.43e-08/1.77e-07 | 8.99e-09/1.26e-08/1.77e-08 | 0/0 | 0/8 |
| 16 | 25 | ok | 3.96e-08 | -2.41 | 2.01e-07 | 0.32 | 13/16 | 12.5:26 | 6.58e-11 | 2.08e-11/1.87e-07/0 | 1.72e-08/3.74e-08/4.84e-08 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_A1__w14ac168d__T400, TGVL_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.32e-10 | - | 2.56e-10 | - | 0/160 | 2.5:157 | 1.73e-13 | 2.4e-12/0/9.96e-11 | 8.32e-11/4.76e-11/2.92e-11 | 0/0 | 0/0 |
| 80 | 5 | ok | 4.29e-10 | 1.70 | 8.36e-10 | 1.71 | 0/80 | 5:77 | 2.72e-12 | 3.82e-12/0/7.57e-10 | 1.92e-10/1.36e-10/1.29e-10 | 0/0 | 0/0 |
| 40 | 10 | ok | 1.85e-09 | 2.11 | 3.46e-09 | 2.05 | 0/40 | 10:37 | 4.18e-11 | 6.67e-12/0/2.97e-09 | 6.98e-10/5.09e-10/4.96e-10 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 3.59e-09 | 2.97 | 6.04e-09 | 2.50 | 0/32 | 12.5:29 | 1e-10 | 7.69e-12/0/5.45e-09 | 8.99e-10/6.74e-10/6.27e-10 | 0/0 | 0/0 |
| 20 | 20 | ok | 2.24e-08 | 3.89 | 2.89e-08 | 3.33 | 0/20 | 20:17 | 6.15e-10 | 1.23e-11/0/3.42e-08 | 1.21e-09/1.36e-09/1.7e-09 | 0/0 | 0/0 |
| 16 | 25 | ok | 6.16e-08 | 4.54 | 7.43e-08 | 4.23 | 0/16 | 25:13 | 1.44e-09 | 1.44e-11/0/8.34e-08 | 1.84e-09/3.52e-09/4.66e-09 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_A2__w14ac168d__T400, KHr_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.07e-09 | - | 8.35e-09 | - | 0/160 | 2.5:157 | 1.27e-13 | 3.51e-12/0/7.27e-11 | 2.69e-10/2.01e-10/1.32e-10 | 0/0 | 0/0 |
| 80 | 5 | ok | 3.97e-09 | 1.89 | 3.3e-08 | 1.98 | 0/80 | 5:77 | 1.99e-12 | 3.84e-12/0/2.18e-10 | 7.2e-10/5.7e-10/5.06e-10 | 0/0 | 0/0 |
| 40 | 10 | ok | 2.05e-08 | 2.37 | 1.37e-07 | 2.06 | 0/40 | 10:37 | 3.07e-11 | 7.88e-12/0/1.08e-09 | 3.81e-09/2.63e-09/2.4e-09 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 4.24e-08 | 3.24 | 2.27e-07 | 2.26 | 1/32 | 6.25:2 12.5:28 | 7.1e-11 | 1.04e-11/5.74e-12/1.47e-09 | 5.57e-09/3.74e-09/3.29e-09 | 0/0 | 0/0 |
| 20 | 20 | ok | 1.92e-08 | -1.69 | 1.04e-07 | -1.67 | 17/20 | 10:34 | 2.82e-11 | 1.48e-11/7.05e-10/0 | 8.99e-09/1.26e-08/1.77e-08 | 0/0 | 0/0 |
| 16 | 25 | ok | 4.1e-08 | 3.40 | 2e-07 | 2.95 | 13/16 | 12.5:26 | 6.58e-11 | 2.08e-11/1.81e-09/0 | 1.72e-08/3.74e-08/4.84e-08 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.001

## ff_A2__w14ac168d__T400, TGVL_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.31e-10 | - | 2.55e-10 | - | 0/160 | 2.5:157 | 1.73e-13 | 2.4e-12/0/9.18e-12 | 8.32e-11/4.76e-11/2.92e-11 | 0/0 | 0/0 |
| 80 | 5 | ok | 4.23e-10 | 1.69 | 8.32e-10 | 1.71 | 0/80 | 5:77 | 2.72e-12 | 3.82e-12/0/1.17e-11 | 1.92e-10/1.36e-10/1.29e-10 | 0/0 | 0/0 |
| 40 | 10 | ok | 1.84e-09 | 2.13 | 3.45e-09 | 2.05 | 0/40 | 10:37 | 4.18e-11 | 6.67e-12/0/2.52e-11 | 6.98e-10/5.09e-10/4.96e-10 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 3.59e-09 | 2.99 | 6.04e-09 | 2.51 | 0/32 | 12.5:29 | 1e-10 | 7.69e-12/0/5.65e-11 | 8.99e-10/6.74e-10/6.27e-10 | 0/0 | 0/0 |
| 20 | 20 | ok | 2.22e-08 | 3.88 | 2.87e-08 | 3.32 | 0/20 | 20:17 | 6.15e-10 | 1.23e-11/0/3.49e-10 | 1.21e-09/1.36e-09/1.7e-09 | 0/0 | 0/0 |
| 16 | 25 | ok | 6.16e-08 | 4.57 | 7.43e-08 | 4.26 | 0/16 | 25:13 | 1.44e-09 | 1.44e-11/0/7.96e-10 | 1.84e-09/3.52e-09/4.66e-09 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.001

## ff_A3__w14ac168d__T400, KHr_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.07e-09 | - | 8.35e-09 | - | 0/160 | 2.5:158 | 1.28e-13 | 0/0/7.34e-11 | 0/0/0 | 0/0 | 0/0 |
| 80 | 5 | ok | 3.98e-09 | 1.90 | 3.3e-08 | 1.98 | 0/80 | 5:78 | 2.02e-12 | 0/0/2.35e-10 | 0/0/0 | 0/0 | 0/0 |
| 40 | 10 | ok | 2.07e-08 | 2.38 | 1.37e-07 | 2.06 | 0/40 | 10:38 | 3.15e-11 | 0/0/1.2e-09 | 0/0/0 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 4.4e-08 | 3.38 | 2.28e-07 | 2.28 | 0/32 | 12.5:30 | 7.59e-11 | 0/0/1.79e-09 | 0/0/0 | 0/0 | 0/0 |
| 20 | 20 | ok | 1.86e-08 | -1.84 | 1.03e-07 | -1.69 | 18/20 | 10:36 | 2.98e-11 | 0/7.48e-10/0 | 0/0/0 | 0/0 | 0/0 |
| 16 | 25 | ok | 3.83e-08 | 3.25 | 1.98e-07 | 2.91 | 14/16 | 12.5:28 | 7.08e-11 | 0/3.06e-09/0 | 0/0/0 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact on, start_tol 1e-12, theta 0.001

## ff_A3__w14ac168d__T400, TGVL_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.31e-10 | - | 2.55e-10 | - | 0/160 | 2.5:158 | 1.74e-13 | 0/0/9.44e-12 | 0/0/0 | 0/0 | 0/0 |
| 80 | 5 | ok | 4.23e-10 | 1.69 | 8.3e-10 | 1.70 | 0/80 | 5:78 | 2.76e-12 | 0/0/1.31e-11 | 0/0/0 | 0/0 | 0/0 |
| 40 | 10 | ok | 1.89e-09 | 2.16 | 3.49e-09 | 2.07 | 0/40 | 10:38 | 4.3e-11 | 0/0/3.52e-11 | 0/0/0 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 3.69e-09 | 3.00 | 6.13e-09 | 2.52 | 0/32 | 12.5:30 | 1.04e-10 | 0/0/6.68e-11 | 0/0/0 | 0/0 | 0/0 |
| 20 | 20 | ok | 2.34e-08 | 3.93 | 3e-08 | 3.38 | 0/20 | 20:18 | 6.51e-10 | 0/0/3.64e-10 | 0/0/0 | 0/0 | 0/0 |
| 16 | 25 | ok | 6.6e-08 | 4.65 | 7.93e-08 | 4.36 | 0/16 | 25:14 | 1.55e-09 | 0/0/9.34e-10 | 0/0/0 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact on, start_tol 1e-12, theta 0.001

## ff_B__w14ac168d, KHr_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 8 | ok | 1.93e-08 | - | 2.24e-07 | - | 0/250 | 8:247 | 6.71e-11 | 3.47e-06/0/2.45e-07 | 1.71e-08/1.62e-08/1.62e-08 | 0/0 | 0/0 |
| 200 | 10 | ok | 3.01e-08 | 2.00 | 3.22e-07 | 1.63 | 6/200 | 5:12 10:191 | 1.59e-10 | 6.23e-06/3.24e-09/3.66e-07 | 3.56e-08/3.59e-08/4.09e-08 | 0/0 | 0/2 |
| 160 | 12.5 | ok | 4.19e-08 | 1.49 | 5.31e-07 | 2.25 | 3/160 | 6.25:6 12.5:154 | 3.9e-10 | 1.07e-05/2.59e-09/5.54e-07 | 1.28e-08/4.91e-08/8.47e-08 | 0/0 | 0/1 |
| 130 | 15.38 | ok | 5.09e-08 | 0.93 | 5.62e-07 | 0.27 | 16/130 | 7.692:32 15.38:111 | 8e-10 | 6.04e-06/1.46e-08/8.8e-07 | -/-/- | 0/0 | 0/5 |
| 100 | 20 | ok | 2.73e-08 | -2.37 | 2.78e-07 | -2.69 | 91/100 | 10:182 20:6 | 3.1e-10 | 1.24e-05/1.46e-07/1.76e-07 | 4.11e-08/9.03e-08/1.41e-07 | 0/0 | 0/80 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-09, piece_abs_tol 1e-07, piece_eref capped, piece_floor 1e-09, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-07, theta 0.1

## ff_B__w14ac168d, TGVL_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 10 | ok | 1.23e-08 | - | 2.02e-08 | - | 0/200 | 10:197 | 2.23e-10 | 1.97e-05/0/8.1e-08 | 9.82e-09/7.85e-09/1.39e-08 | 0/0 | 0/0 |
| 160 | 12.5 | ok | 1.68e-08 | 1.38 | 2.78e-08 | 1.43 | 0/160 | 12.5:157 | 5.42e-10 | 3.51e-05/0/9.36e-08 | 1.73e-08/1.81e-08/3.64e-08 | 0/0 | 0/0 |
| 130 | 15.38 | ok | 2.47e-08 | 1.85 | 4.12e-08 | 1.88 | 0/130 | 15.38:127 | 1.24e-09 | 1.16e-05/0/1.13e-07 | -/-/- | 0/0 | 0/0 |
| 100 | 20 | ok | 4.75e-08 | 2.50 | 7.58e-08 | 2.33 | 0/100 | 20:97 | 3.51e-09 | 7.98e-06/0/1.99e-07 | 3.14e-08/6.15e-08/7.8e-08 | 0/0 | 0/0 |
| 80 | 25 | ok | 1.05e-07 | 3.53 | 1.69e-07 | 3.59 | 7/80 | 12.5:14 25:70 | 7.78e-09 | 1.29e-05/8.62e-09/3.18e-07 | 8.09e-08/1.62e-07/1.86e-07 | 0/0 | 0/2 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-09, piece_abs_tol 1e-07, piece_eref capped, piece_floor 1e-09, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-07, theta 0.1

## ff_B__w14ac168d__T400, KHr_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 1.09e-09 | - | 8.38e-09 | - | 0/160 | 2.5:157 | 1.27e-13 | 1.24e-05/0/2.06e-08 | 4.25e-09/6.85e-09/7.41e-09 | 0/0 | 0/0 |
| 80 | 5 | ok | 4.03e-09 | 1.88 | 3.31e-08 | 1.98 | 0/80 | 5:77 | 1.99e-12 | 1.84e-05/0/2.99e-08 | 4.59e-09/5.03e-09/5.53e-09 | 0/0 | 0/0 |
| 40 | 10 | ok | 2.17e-08 | 2.43 | 1.38e-07 | 2.06 | 0/40 | 10:37 | 3.07e-11 | 6.23e-06/0/1.04e-07 | 3.56e-08/3.59e-08/4.09e-08 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 4.26e-08 | 3.03 | 2.28e-07 | 2.25 | 0/32 | 12.5:29 | 7.34e-11 | 1.07e-05/0/1.77e-07 | 1.28e-08/4.91e-08/8.47e-08 | 0/0 | 0/0 |
| 20 | 20 | ok | 5.7e-08 | 0.62 | 1.72e-07 | -0.60 | 15/20 | 10:30 20:2 | 7.79e-11 | 1.24e-05/5.91e-08/1.23e-07 | 4.11e-08/9.03e-08/1.41e-07 | 0/0 | 0/9 |
| 16 | 25 | ok | 3.74e-08 | -1.89 | 2e-07 | 0.68 | 13/16 | 12.5:26 | 6.58e-11 | 8.61e-06/2.17e-07/0 | 7.12e-08/9.82e-08/1.37e-07 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-09, piece_abs_tol 1e-07, piece_eref capped, piece_floor 1e-09, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-07, theta 0.1

## ff_B__w14ac168d__T400, TGVL_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | ok | 2.55e-10 | - | 3.72e-10 | - | 0/160 | 2.5:157 | 1.73e-13 | 2.6e-06/0/1.73e-08 | 1.23e-09/1.85e-09/1.96e-09 | 0/0 | 0/0 |
| 80 | 5 | ok | 8.39e-10 | 1.72 | 1e-09 | 1.43 | 0/80 | 5:77 | 2.72e-12 | 8.29e-06/0/3.34e-08 | 8.59e-09/9.98e-09/9.87e-09 | 0/0 | 0/0 |
| 40 | 10 | ok | 2.33e-09 | 1.47 | 3.85e-09 | 1.94 | 0/40 | 10:37 | 4.18e-11 | 1.97e-05/0/1.74e-08 | 9.82e-09/7.85e-09/1.39e-08 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 4.6e-09 | 3.04 | 6.86e-09 | 2.59 | 0/32 | 12.5:29 | 1e-10 | 3.51e-05/0/1.88e-08 | 1.73e-08/1.81e-08/3.64e-08 | 0/0 | 0/0 |
| 20 | 20 | ok | 2.24e-08 | 3.37 | 2.9e-08 | 3.07 | 0/20 | 20:17 | 6.15e-10 | 7.98e-06/0/4.52e-08 | 3.14e-08/6.15e-08/7.8e-08 | 0/0 | 0/0 |
| 16 | 25 | ok | 6.29e-08 | 4.62 | 7.6e-08 | 4.31 | 0/16 | 25:13 | 1.44e-09 | 1.29e-05/0/1.03e-07 | 8.09e-08/1.62e-07/1.86e-07 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-09, piece_abs_tol 1e-07, piece_eref capped, piece_floor 1e-09, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-07, theta 0.1

## ff_C__w14ac168d, KHr_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 80 | 25 | ok | 3.46e-08 | - | 3.63e-07 | - | 77/80 | 12.5:154 | 3.9e-10 | 4.11e-11/3.73e-07/0 | 9.8e-10/6.73e-10/8.16e-10 | 16/0 | 0/0 |
| 40 | 50 | ok | 3.36e-08 | -0.04 | 3.18e-07 | -0.19 | 37/40 | 12.5:148 | 3.74e-10 | 7.48e-11/4.95e-07/0 | 1.69e-09/1.21e-09/1.05e-09 | 39/74 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_C__w14ac168d, TGVL_64 (window 2000 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 65 | 30.77 | ok | 1.99e-08 | - | 3.35e-08 | - | 62/65 | 15.38:124 | 1.21e-09 | 1.61e-11/4.07e-08/0 | -/-/- | 5/0 | 0/0 |
| 33 | 60.61 | ok | 1.07e-07 | 2.48 | 1.41e-07 | 2.11 | 30/33 | 7.576:2 15.15:63 30.3:28 | 8.66e-09 | 3.04e-11/2.78e-06/0 | -/-/- | 16/33 | 2/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf fd, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.1, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.1

## ff_D__w14ac168d__T400, KHr_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 1 | ok | 1.42e-10 | - | 1.02e-09 | - | 397/400 | 1:397 | 3.29e-15 | 7.64e-13/1.35e-10/0 | 1.92e-10/2.35e-10/2.2e-10 | 0/0 | 0/0 |
| 200 | 2 | ok | 4.65e-10 | 1.71 | 3.58e-09 | 1.81 | 197/200 | 2:197 | 5.23e-14 | 2.72e-12/1.18e-10/0 | 2.48e-10/2.08e-10/1.42e-10 | 0/0 | 0/0 |
| 100 | 4 | ok | 2.07e-09 | 2.16 | 1.61e-08 | 2.17 | 97/100 | 4:97 | 8.24e-13 | 4.21e-12/8.85e-11/0 | 4.42e-10/3.4e-10/2.83e-10 | 0/0 | 0/0 |
| 50 | 8 | ok | 1.01e-08 | 2.28 | 7.27e-08 | 2.18 | 47/50 | 8:47 | 1.28e-11 | 4.88e-12/5.07e-11/0 | 2.35e-09/1.73e-09/1.63e-09 | 0/0 | 0/0 |
| 32 | 12.5 | BROKE: run status failed_run (one-step member piece failed at t 1.6 | - | - | - | - | 1/3 | - | 0 | 1.04e-11/0/0 | 5.57e-09/3.74e-09/3.29e-09 | 0/0 | 0/0 |
| 16 | 25 | BROKE: run status failed_run (one-step member piece failed at t 1.6 | - | - | - | - | 1/3 | - | 0 | 2.08e-11/0/0 | 1.72e-08/3.74e-08/4.84e-08 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.001

## ff_D__w14ac168d__T400, TGVL_64 (window 400 h_RK3)

| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 1 | ok | 1.93e-11 | - | 3.02e-11 | - | 397/400 | 1:397 | 4.49e-15 | 4.18e-12/1.66e-11/0 | 7.47e-11/7.45e-11/5.92e-11 | 0/0 | 0/0 |
| 200 | 2 | ok | 8.05e-11 | 2.06 | 1.34e-10 | 2.15 | 197/200 | 2:197 | 7.13e-14 | 8.74e-13/8.33e-11/0 | 8.08e-11/5.07e-11/2.87e-11 | 0/0 | 0/0 |
| 100 | 4 | ok | 2.37e-10 | 1.56 | 4.4e-10 | 1.72 | 97/100 | 4:97 | 1.12e-12 | 4.05e-12/6.94e-11/0 | 1.24e-10/8.26e-11/7.38e-11 | 0/0 | 0/0 |
| 50 | 8 | ok | 1.03e-09 | 2.12 | 1.83e-09 | 2.06 | 47/50 | 8:47 | 1.74e-11 | 5.01e-12/4.41e-11/0 | 4.92e-10/3.54e-10/3.48e-10 | 0/0 | 0/0 |
| 32 | 12.5 | ok | 3.03e-09 | 2.41 | 4.35e-09 | 1.94 | 29/32 | 12.5:29 | 1e-10 | 7.69e-12/3.71e-11/0 | 8.99e-10/6.74e-10/6.27e-10 | 0/0 | 0/0 |
| 16 | 25 | ok | 3.48e-08 | 3.52 | 4.24e-08 | 3.28 | 13/16 | 25:13 | 1.44e-09 | 1.44e-11/5.28e-11/0 | 1.84e-09/3.52e-09/4.66e-09 | 0/0 | 0/0 |

floor knobs: inexact_cap 1e-06, inexact_eta 0.1, inexact_floor 1e-12, jf exact, jf_est same, newton_tol 1e-12, piece_abs_tol 1e-12, piece_eref capped, piece_floor 1e-12, piece_stop_cap 1e-07, piece_theta 0.001, solve_tol_env 1e-12, start_exact off, start_tol 1e-12, theta 0.001



### H2|TGVr_128|x20 (job 25166741, 2026-10-07T16:06:07Z)

status: ok

**H1 self-check**: capture vs production f 0; fwn at capture point 1.45e-13; weight arrays 6; linearity max {'fwn_additivity': '2.79e-06', 'fwn_homogeneity': '2.79e-06', 'jvp_additivity': '2.60e-16', 'fwn_increment_vs_jvp': '2.79e-06'}; JIT cache (fwn, jvp, capture) before [1, 1, 1] after second state [1, 1, 1] (stable: True); second state: {'capture_state2_vs_production_f_rel': '0', 'fwn_state2_vs_production_f_rel': '1.46e-13', 'weights_differ_between_states_max': '0.323'}

**timings** (t_f = 41.8 ms): {'t_fwn_over_tf': '0.903', 't_jvp_frozen_over_tf': '2.22', 't_capture_over_tf': '1.19', 't_f_production_over_tf': '1.01', 't_jvp_production_stable_over_tf': '2.9'}

| step | arm | stop | passes | inner its per pass | cap hits | final \|G\|/\|G0\| | cost (t_f) | one-step error | Gwn vs prod / err | weight lag / err |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | prod | S0_10x_floor | 5 | [16, 55, 63, 100, 100] | 2 | 1.41e-05 | 1.28e+03 | 2.25e-07 |  |  |
| 1 | Gwn | S0_rel1e-6 | 3 | [10, 30, 15] | 0 | 3.31e-08 | 370 | 2.40e-07 | 1.39 | 1.37 (tight not reached) |
| 1 | tight production G | cap_hit | 20 | [16, 55, 63, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100] | | 1.35e-05 | 6.94e+03 | | | |
| 2 | prod | S0_rel1e-6 | 5 | [16, 48, 69, 89, 100] | 1 | 5.16e-07 | 1.24e+03 | 2.43e-08 |  |  |
| 2 | Gwn | S0_rel1e-6 | 3 | [10, 30, 15] | 0 | 3.15e-08 | 370 | 1.99e-07 | 0.994 |  |
| 3 | prod | S0_10x_floor | 8 | [18, 48, 100, 100, 100, 100, 100, 100] | 6 | 1.55e-05 | 2.53e+03 | 5.92e-07 |  |  |
| 3 | Gwn | S0_rel1e-6 | 3 | [16, 30, 16] | 0 | 2.12e-08 | 417 | 2.35e-07 | 2.49 |  |
| 4 | prod | S0_10x_floor | 5 | [16, 53, 68, 100, 100] | 2 | 2.68e-05 | 1.29e+03 | 7.77e-07 |  |  |
| 4 | Gwn | S0_rel1e-6 | 3 | [16, 29, 16] | 0 | 2.13e-08 | 410 | 2.08e-07 | 3.54 |  |
| 5 | prod | S0_10x_floor | 6 | [20, 100, 100, 100, 100, 100] | 5 | 2.14e-05 | 1.97e+03 | 5.79e-07 |  |  |
| 5 | Gwn | S0_rel1e-6 | 3 | [10, 30, 15] | 0 | 3.75e-08 | 371 | 2.85e-07 | 2.16 |  |
| 6 | prod | S0_10x_floor | 4 | [19, 100, 100, 100] | 3 | 2.71e-04 | 1.22e+03 | 1.98e-06 |  |  |
| 6 | Gwn | S0_rel1e-6 | 3 | [15, 30, 15] | 0 | 3.34e-08 | 405 | 2.82e-07 | 7.11 |  |
| 7 | prod | S0_10x_floor | 6 | [29, 100, 100, 98, 100, 100] | 4 | 5.70e-05 | 2.01e+03 | 8.85e-07 |  |  |
| 7 | Gwn | S0_rel1e-6 | 3 | [18, 23, 16] | 0 | 1.82e-08 | 387 | 2.77e-07 | 3.42 |  |
| 8 | prod | S0_10x_floor | 4 | [19, 66, 100, 100] | 2 | 2.31e-04 | 1.09e+03 | 2.85e-06 |  |  |
| 8 | Gwn | S0_rel1e-6 | 3 | [17, 28, 15] | 0 | 4.26e-08 | 404 | 1.99e-07 | 14.3 |  |
| 9 | prod | S0_10x_floor | 4 | [21, 69, 100, 100] | 2 | 3.14e-04 | 1.11e+03 | 4.19e-06 |  |  |
| 9 | Gwn | S0_rel1e-6 | 3 | [18, 23, 16] | 0 | 2.13e-08 | 387 | 2.30e-07 | 18.3 |  |
| 10 | prod | S0_10x_floor | 4 | [19, 100, 100, 100] | 3 | 2.13e-04 | 1.22e+03 | 1.88e-06 |  |  |
| 10 | Gwn | S0_rel1e-6 | 3 | [18, 17, 18] | 0 | 9.68e-09 | 360 | 3.18e-07 | 6.02 |  |

**summary**: {"prod": {"n_steps": 10, "stops": {"S0_10x_floor": 9, "S0_rel1e-6": 1}, "passes_mean": 5.1, "inner_its_mean": 76.84313725490196, "inner_cap_hits": 30, "passes_total": 51, "G_final_over_G0_median": 4.189948905283558e-05, "t_step_tf_mean": 1494.710017988276, "one_step_err_median": 8.30807541247117e-07}, "Gwn": {"n_steps": 10, "stops": {"S0_rel1e-6": 10}, "passes_mean": 3.0, "inner_its_mean": 19.166666666666668, "inner_cap_hits": 0, "passes_total": 30, "G_final_over_G0_median": 2.641980611555953e-08, "t_step_tf_mean": 388.0198102260772, "one_step_err_median": 2.373027780828078e-07}}

**verdict line**: 1e-6 clause met on 10/10 steps (Gwn) vs 1/10 (production).

### H2|B2_64|x5 (job 25166741, 2026-10-07T16:09:44Z)

status: ok

**timings** (t_f = 6.33 ms): {'t_fwn_over_tf': '0.724', 't_jvp_frozen_over_tf': '1.52', 't_capture_over_tf': '1.15', 't_f_production_over_tf': '1', 't_jvp_production_stable_over_tf': '2.48'}

| step | arm | stop | passes | inner its per pass | cap hits | final \|G\|/\|G0\| | cost (t_f) | one-step error | Gwn vs prod / err | weight lag / err |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | prod | cap_hit | 10 | [7, 7, 7, 7, 7, 8, 7, 8, 8, 9] | 0 | 0.0297 | 373 | 4.82e-04 |  |  |
| 1 | Gwn | S0_rel1e-6 | 8 | [6, 7, 7, 7, 6, 9, 8, 9] | 0 | 3.51e-07 | 351 | 1.59e-03 | 1.04 | 1.06 (tight not reached) |
| 1 | tight production G | cap_hit | 20 | [7, 7, 7, 7, 7, 8, 7, 8, 8, 9, 8, 9, 8, 8, 9, 8, 7, 8, 9, 8] | | 6.85e-03 | 767 | | | |
| 2 | prod | S0_10x_floor | 7 | [7, 8, 8, 7, 8, 7, 8] | 0 | 0.103 | 264 | 6.80e-04 |  |  |
| 2 | Gwn | S0_rel1e-6 | 7 | [5, 9, 8, 10, 9, 9, 9] | 0 | 2.03e-07 | 348 | 1.62e-03 | 1.12 |  |
| 3 | prod | S0_10x_floor | 7 | [7, 8, 8, 8, 8, 8, 8] | 0 | 0.117 | 272 | 7.05e-04 |  |  |
| 3 | Gwn | S0_rel1e-6 | 7 | [6, 8, 9, 8, 9, 9, 8] | 0 | 3.00e-07 | 338 | 1.55e-03 | 1.17 |  |
| 4 | prod | cap_hit | 10 | [7, 8, 7, 8, 7, 6, 7, 6, 7, 6] | 0 | 0.0376 | 343 | 3.56e-04 |  |  |
| 4 | Gwn | S0_rel1e-6 | 6 | [6, 9, 7, 8, 9, 8] | 0 | 7.88e-07 | 280 | 1.44e-03 | 0.99 |  |
| 5 | prod | cap_hit | 10 | [7, 8, 6, 7, 8, 6, 7, 7, 7, 7] | 0 | 0.0216 | 347 | 3.73e-04 |  |  |
| 5 | Gwn | S0_rel1e-6 | 7 | [6, 9, 6, 8, 9, 7, 8] | 0 | 2.19e-07 | 316 | 1.61e-03 | 1.01 |  |

**summary**: {"prod": {"n_steps": 5, "stops": {"S0_10x_floor": 2, "cap_hit": 3}, "passes_mean": 8.8, "inner_its_mean": 7.318181818181818, "inner_cap_hits": 0, "passes_total": 44, "G_final_over_G0_median": 0.03761129347026906, "t_step_tf_mean": 319.47943745192504, "one_step_err_median": 0.00048236310203338454}, "Gwn": {"n_steps": 5, "stops": {"S0_rel1e-6": 5}, "passes_mean": 7.0, "inner_its_mean": 7.857142857142857, "inner_cap_hits": 0, "passes_total": 35, "G_final_over_G0_median": 3.003382427956694e-07, "t_step_tf_mean": 326.6962959420643, "one_step_err_median": 0.0015912427026269558}}

**verdict line**: 1e-6 clause met on 5/5 steps (Gwn) vs 0/5 (production).

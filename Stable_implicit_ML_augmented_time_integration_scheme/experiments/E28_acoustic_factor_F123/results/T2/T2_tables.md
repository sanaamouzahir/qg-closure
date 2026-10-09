# E28 T2 tables (weight set optionB)

Conventions (stated in every table header):
  acoustic CFL = max(c + |u|) dt / dx at U0; M = dt / h_RK3; cell = 1 RK3 start + 30 steps, end time T = 31 dt.
  error = rel_err (E13/E18): sqrt(mean over rho, m, E of |u - uref|^2 / |uref - mean uref|^2), all N = 128 cells,
  vs the RK3 reference (hb <= min(h_RK3/4, dt at CFL 1/32), Richardson e_ref); 'ref-lim' when e_ref > 0.1 err.
  our arm stable = 30 steps accepted (guarded E1) AND no capped inner solve AND err <= 0.1 (E18 criterion).
  'largest guarded step' = largest CFL whose 30 steps were all accepted by the guarded rule (capped passes allowed).
  RK3 / split stable = finite to T and err <= 0.1.
  raw f = linear-weight f evaluations incl. the RK3 start (split: flow-only f = f - f_heat evaluations, listed with
  the heat-CG matvecs separately); wall = perf_counter seconds of the run (laptop, single thread, shared machine).


## wave_rest_h0

smooth right-going sound wave in gas at rest (rho=1, p=0.6, c=1), amplitude 1e-2, 32 cells per wavelength (E18 'wave2'), no heat conduction (kap0 = 0).  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 6.9394e-03 (h_ac 6.9394e-03, h_heat inf).  Reference: hb = 2.4095e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.81e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 462 | 15.2 | 0.3 | 2.60 | 1.5 (2) | 0 | 0 | E1:14,S0_rel1e-6:16 | H |
| H | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.59e-06 |  | 429 | 14.0 | 0.3 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H |
| H | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.54e-05 |  | 652 | 21.4 | 0.4 | 2.67 | 2.6 (5) | 0 | 0 | E1:30 | H |
| H | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 2210 | 73.1 | 12.1 | 2.87 | 11.4 (20) | 0 | 0 | E1:30 | H |
| H | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.15e-02 |  | 8658 | 287.6 | 104.0 | 2.97 | 47.1 (96) | 0 | 3 | E1:30 | H |
| H | 8 | 8.89 | 6.168e-02 | 1.912 | failed at step 3: floor | - |  | 1261 | 401.7 | 20.3 | 4.33 | 45.1 (100) | 2 | 5 | E1:2,FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 17.78 | 1.234e-01 | 3.824 | failed at step 2: floor | - |  | 859 | 374.5 | 10.2 | 4.50 | 40.3 (100) | 1 | 5 | S0_floor_passes:1,FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 523 | 305.0 | 4.9 | 4.00 | 36.8 (74) | 0 | 3 | FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 2.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 |
| F1 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.59e-06 |  | 309 | 10.0 | 5.5 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 |
| F1 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 5.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 |
| F1 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 396 | 12.6 | 9.3 | 2.00 | 1.6 (3) | 0 | 0 | E1:30 | F1 |
| F1 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.06e-02 |  | 854 | 27.5 | 37.4 | 2.13 | 5.0 (11) | 0 | 4 | E1:30 | F1 |
| F1 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2393 | 77.9 | 79.2 | 2.90 | 12.1 (23) | 0 | 27 | E1:30 | F1(S0.001) |
| F1 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3837 | 124.2 | 147.8 | 3.27 | 17.7 (34) | 0 | 26 | E1:30 | F1(S0.001) |
| F1 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 8: non-finite | - |  | 2220 | 250.2 | 88.1 | 3.88 | 31.0 (61) | 0 | 11 | E1:7,nonfinite:1 | F1(S0.001) |
| F3adk2F2 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 2.9 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.58e-06 |  | 309 | 10.0 | 2.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 3.4 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 398 | 12.7 | 5.2 | 2.00 | 1.7 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.08e-02 |  | 778 | 25.0 | 24.4 | 2.00 | 4.7 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2269 | 73.8 | 168.8 | 2.93 | 11.2 (20) | 0 | 28 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3065 | 98.5 | 268.2 | 3.20 | 14.1 (26) | 0 | 28 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 7: floor | - |  | 1243 | 146.4 | 77.5 | 3.71 | 18.4 (44) | 0 | 11 | E1:6,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.060 | 2.92e-04 / 33 / 0.04 | ok, 7.24e-06 / 93 / 0.21 | ok, 7.24e-06 / 93 / 0 / 0.31 | 2.92e-04 / 33 / 0 / 0.10 | 1.42e-08 |
| 0.5 | 0.120 | 6.16e-04 / 63 / 0.07 | ok, 1.17e-04 / 93 / 0.45 | ok, 1.17e-04 / 93 / 0 / 0.28 | 6.16e-04 / 66 / 0 / 0.20 | 2.86e-08 |
| 1 | 0.239 | 1.34e-03 / 120 / 0.12 | ok, 1.95e-03 / 93 / 0.33 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.34e-03 / 126 / 0 / 0.40 | 5.96e-08 |
| 2 | 0.478 | 3.21e-03 / 228 / 0.30 | nonfinite at step 28 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.21e-03 / 237 / 0 / 0.77 | 1.40e-07 |
| 4 | 0.956 | 1.03e-02 / 438 / 0.64 | nonfinite at step 11 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.03e-02 / 447 / 0 / 1.64 | 4.65e-07 |
| 8 | 1.912 | 4.71e-02 / 852 / 1.10 | nonfinite at step 6 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 4.71e-02 / 861 / 0 / 3.63 | 2.63e-06 |
| 16 | 3.824 | 1.69e-01 / 1680 / 2.47 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.69e-01 / 1692 / 0 / 9.23 | 1.28e-05 |
| 32 | 7.649 | 2.82e-01 / 3336 / 8.14 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.84e-01 / 3348 / 0 / 14.62 | 2.81e-05 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|
| 1e-02 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 828 f, 19.5 s (CFL 2, T 0.48, err 2.4e-03) | 833 f, 10.9 s (CFL 2, T 0.48, err 2.4e-03) | 389 f, 1.4 s (CFL 1, T 0.24, err 1.9e-03) | 482 f, 1.6 s (own max, T 0.65, err 5.1e-03) |
| 1e-03 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 24.0 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 14.4 s (CFL 1, T 0.24, err 5.5e-05) | 519 f, 0.6 s (own h, T 0.04, err 2.1e-04) | 519 f, 1.8 s (own max, T 0.04, err 2.1e-04) |
| 1e-04 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 24.0 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 14.4 s (CFL 1, T 0.24, err 5.5e-05) | 1556 f, 3.6 s (CFL 0.25, T 0.06, err 7.2e-06) | 1556 f, 5.2 s (CFL 0.25, T 0.06, err 7.2e-06) |
| 1e-05 | 3590 f, 2.1 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 45.9 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 22.5 s (CFL 0.5, T 0.12, err 1.6e-06) | 1556 f, 3.6 s (CFL 0.25, T 0.06, err 7.2e-06) | 1556 f, 5.2 s (CFL 0.25, T 0.06, err 7.2e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 2, T 0.478, 2.41e-03, 396, 9.3 | 3.21e-03, 228, 0.3 | 3.21e-03, 237, 0.8 | 1.74 | 30.71 |
| 1e-03 | F1, CFL 1, T 0.239, 5.52e-05, 312, 5.7 | 1.34e-03, 120, 0.1 | 1.34e-03, 126, 0.4 | 2.60 | 45.92 |
| 1e-04 | F1, CFL 1, T 0.239, 5.52e-05, 312, 5.7 | 1.34e-03, 120, 0.1 | 1.34e-03, 126, 0.4 | 2.60 | 45.92 |
| 1e-05 | F1, CFL 0.5, T 0.120, 1.59e-06, 309, 5.5 | 6.16e-04, 63, 0.1 | 6.16e-04, 66, 0.2 | 4.90 | 80.28 |

## wave_rest_h30

the same wave at rest with uniform heat conduction, heat ratio h_ac/h_heat = 30 (E13 convention).  N = 128, dx = 1/128, kap0 = 0.1146, heat ratio 30, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 2.3131e-04 (h_ac 6.9394e-03, h_heat 2.3131e-04).  Reference: hb = 5.6695e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 4.91e-06.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.90e-07 |  | 622 | 19.0 | 4.9 | 2.83 | 2.0 (2) | 0 | 0 | E1:26,S0_rel1e-6:4 | H |
| H | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.17e-06 |  | 937 | 27.8 | 38.1 | 3.63 | 2.5 (4) | 0 | 0 | E1:30 | H |
| H | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.04e-04 |  | 1402 | 40.0 | 43.7 | 4.13 | 3.6 (7) | 0 | 0 | E1:30 | H |
| H | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 447 | 43.0 | 5.5 | 3.00 | 5.7 (8) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 956 | 153.0 | 21.4 | 2.00 | 36.5 (42) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1677 | 73.0 | 15.7 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3298 | 95.0 | 29.6 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6477 | 73.0 | 48.3 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.55e-07 |  | 484 | 14.4 | 9.8 | 2.17 | 1.8 (2) | 0 | 0 | E1:2,S0_rel1e-6:28 | F1 |
| F1 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.28e-06 |  | 783 | 22.6 | 16.7 | 3.47 | 2.0 (3) | 0 | 0 | E1:30 | F1 |
| F1 | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.11e-04 |  | 886 | 22.8 | 19.9 | 3.37 | 2.1 (4) | 0 | 0 | E1:30 | F1 |
| F1 | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.68e-03 |  | 1325 | 30.7 | 30.4 | 3.10 | 3.6 (6) | 0 | 0 | E1:30 | F1 |
| F1 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 946 | 143.0 | 9.0 | 2.00 | 34.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1725 | 121.0 | 10.2 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3334 | 131.0 | 18.5 | 1.00 | 63.0 (63) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6531 | 127.0 | 40.2 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F3adk2F1 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.55e-07 |  | 384 | 11.0 | 15.8 | 2.10 | 1.1 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.13e-06 |  | 555 | 15.0 | 30.4 | 2.50 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 218 | 15.0 | 2.2 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 427 | 23.0 | 5.7 | 2.00 | 4.0 (6) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 948 | 145.0 | 26.5 | 2.00 | 34.5 (50) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1731 | 127.0 | 27.5 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3336 | 133.0 | 39.2 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6567 | 163.0 | 69.2 | 2.00 | 39.0 (66) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.060 | 4.80e-09 / 780 / 2.03 | nonfinite at step 6 | ok, 3.77e-04 / 93 / 1136 / 1.07 | 4.52e-03 / 33 / 669 / 0.96 | 7.19e-11 |
| 0.5 | 0.120 | 9.38e-09 / 1557 / 3.63 | nonfinite at step 5 | ok, 1.81e-03 / 93 / 1654 / 0.94 | 5.55e-03 / 63 / 1332 / 1.68 | 1.41e-10 |
| 1 | 0.239 | 1.94e-08 / 3111 / 6.90 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.07e-02 / 120 / 2681 / 2.67 | 2.91e-10 |
| 2 | 0.478 | 4.13e-08 / 6213 / 16.04 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.05e-02 / 228 / 5386 / 4.64 | 6.19e-10 |
| 4 | 0.956 | 9.12e-08 / 12417 / 33.90 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 4.34e-02 / 438 / 10495 / 7.84 | 1.36e-09 |
| 8 | 1.912 | 2.04e-07 / 24819 / 65.96 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.72e-02 / 852 / 19188 / 11.94 | 3.06e-09 |
| 16 | 3.824 | 4.33e-07 / 49623 / 120.29 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.59e-01 / 1671 / 29436 / 17.18 | 9.71e-09 |
| 32 | 7.649 | 5.21e-05 / 99225 / 222.07 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.80e-01 / 3306 / 44978 / 24.97 | 4.91e-06 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F3adk2F1 | RK3 | split |
|---|---|---|---|---|---|
| 1e-02 | 5865 f, 182.9 s (CFL 1, T 0.24, err 1.0e-04) | 2772 f, 63.6 s (CFL 2, T 0.48, err 2.7e-03) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | 519 f, 16.5 s (own max, T 0.04, err 3.9e-03) |
| 1e-03 | 5865 f, 182.9 s (CFL 1, T 0.24, err 1.0e-04) | 3707 f, 83.2 s (CFL 1, T 0.24, err 1.1e-04) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | 1556 f, 17.9 s (CFL 0.25, T 0.06, err 3.8e-04) |
| 1e-04 | 7840 f, 318.9 s (CFL 0.5, T 0.12, err 5.2e-06) | 6552 f, 139.8 s (CFL 0.5, T 0.12, err 5.3e-06) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | none |
| 1e-05 | 7840 f, 318.9 s (CFL 0.5, T 0.12, err 5.2e-06) | 6552 f, 139.8 s (CFL 0.5, T 0.12, err 5.3e-06) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 12974 f, 30.4 s (own h, T 5.18, err 8.8e-07) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 2, T 0.478, 2.68e-03, 1325, 30.4 | 4.13e-08, 6213, 16.0 | 2.05e-02, 228, 4.6 | 0.21 | 1.90 |
| 1e-03 | F1, CFL 1, T 0.239, 1.11e-04, 886, 19.9 | 1.94e-08, 3111, 6.9 | 1.07e-02, 120, 2.7 | 0.28 | 2.88 |
| 1e-04 | F3adk2F1, CFL 0.5, T 0.120, 5.13e-06, 555, 30.4 | 9.38e-09, 1557, 3.6 | 5.55e-03, 63, 1.7 | 0.36 | 8.40 |
| 1e-05 | F3adk2F1, CFL 0.5, T 0.120, 5.13e-06, 555, 30.4 | 9.38e-09, 1557, 3.6 | 5.55e-03, 63, 1.7 | 0.36 | 8.40 |

## wave_rest_h1000

the same wave at rest, heat ratio 1000.  N = 128, dx = 1/128, kap0 = 3.818, heat ratio 1000, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 6.9394e-06 (h_ac 6.9394e-03, h_heat 6.9394e-06).  Reference: pending.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 277.78 | 1.928e-03 | 0.060 | ok | - |  | 2665 | 33.2 | 46.7 | 5.00 | 2.1 (7) | 0 | 0 | E1:14,S0_floor_passes:15,S0_rel1e-6:1 | H |
| H | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 18: floor | - |  | 3883 | 30.3 | 45.6 | 3.22 | 3.4 (7) | 0 | 1 | E1:15,S0_floor_passes:2,FAIL_floor_gt_1e-3:1 | H |
| H | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 6768 | 97.0 | 33.2 | 2.00 | 22.5 (25) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H |
| H | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13434 | 97.0 | 59.8 | 1.00 | 46.0 (46) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26786 | 117.0 | 142.5 | 1.00 | 56.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53463 | 127.0 | 445.4 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: non-finite | - |  | 106874 | 204.0 | 854.6 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H |
| H | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: non-finite | - |  | 213542 | 204.0 | 1548.6 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H |
| F1 | 0.25 | 277.78 | 1.928e-03 | 0.060 | failed at step 26: floor | - |  | 2317 | 24.9 | 57.7 | 4.58 | 1.5 (3) | 0 | 0 | E1:10,S0_floor_passes:15,FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 19: floor | - |  | 3975 | 33.5 | 125.8 | 4.16 | 2.8 (6) | 0 | 0 | E1:16,S0_rel1e-6:2,FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 12: floor | - |  | 7306 | 52.9 | 139.0 | 3.50 | 6.3 (9) | 0 | 9 | E1:11,FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13468 | 131.0 | 107.6 | 2.00 | 31.0 (59) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26804 | 135.0 | 222.6 | 1.00 | 65.0 (65) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53469 | 133.0 | 398.5 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 |
| F1 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: non-finite | - |  | 106874 | 204.0 | 691.5 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1 |
| F1 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: non-finite | - |  | 213542 | 204.0 | 2017.7 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1 |
| F3adk2F2 | 0.25 | 277.78 | 1.928e-03 | 0.060 | ok | - |  | 2235 | 18.8 | 76.6 | 3.43 | 1.4 (3) | 0 | 0 | E1:9,S0_rel1e-6:21 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 26: floor | - |  | 3821 | 18.6 | 124.1 | 3.19 | 1.6 (3) | 0 | 15 | E1:19,S0_floor_passes:6,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 3: floor | - |  | 6784 | 37.7 | 64.8 | 4.33 | 3.1 (6) | 0 | 4 | E1:2,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13442 | 105.0 | 110.0 | 2.00 | 24.5 (29) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26810 | 141.0 | 197.0 | 1.00 | 68.0 (68) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53485 | 149.0 | 364.0 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 106875 | 205.0 | 677.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 213543 | 205.0 | 987.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target |  |
|---|
| 1e-02 |  |
| 1e-03 |  |
| 1e-04 |  |
| 1e-05 |  |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | none | | | | |
| 1e-03 | none | | | | |
| 1e-04 | none | | | | |
| 1e-05 | none | | | | |

## spot_rest_h30

entropy (density) spot rho = 1 + 0.2 exp(-((x-0.5)/0.05)^2), p = 0.6, gas AT REST (u = 0), heat ratio 30 (E13 'spot' with the flow removed).  N = 128, dx = 1/128, kap0 = 0.1135, heat ratio 30, Mach 0, max(c+|u|) = 1.0000, h_RK3 = 2.3437e-04 (h_ac 7.0313e-03, h_heat 2.3437e-04).  Reference: hb = 5.7445e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 6.98e-09.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 658 | 20.2 | 10.4 | 3.20 | 1.8 (3) | 0 | 0 | E1:30 | H |
| H | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.95e-05 |  | 901 | 26.6 | 33.1 | 3.80 | 2.2 (4) | 0 | 0 | E1:30 | H |
| H | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.19e-03 |  | 1466 | 42.1 | 34.3 | 4.07 | 3.9 (6) | 0 | 0 | E1:30 | H |
| H | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 501 | 97.0 | 3.7 | 4.00 | 10.8 (18) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H |
| H | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 898 | 95.0 | 4.5 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1725 | 121.0 | 7.3 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3362 | 159.0 | 14.8 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6544 | 140.0 | 18.7 | 1.00 | 68.0 (68) | 0 | 0 | nonfinite:1 | H |
| F1 | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 516 | 15.4 | 24.0 | 2.63 | 1.5 (2) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 8.00e-05 |  | 643 | 18.0 | 28.5 | 2.93 | 1.7 (3) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 2: floor | - |  | 242 | 19.5 | 3.3 | 2.50 | 2.4 (3) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.37e-02 |  | 1885 | 49.4 | 169.8 | 3.87 | 5.1 (8) | 0 | 28 | E1:30 | F1(S0.001) |
| F1 | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 886 | 83.0 | 33.1 | 1.00 | 39.0 (39) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1765 | 161.0 | 55.7 | 1.00 | 78.0 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3399 | 196.0 | 118.8 | 1.00 | 96.0 (96) | 0 | 0 | nonfinite:1 | F1(S0.001) |
| F1 | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6594 | 190.0 | 155.6 | 1.00 | 93.0 (93) | 0 | 0 | nonfinite:1 | F1(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.061 | 2.89e-08 / 780 / 2.80 | nonfinite at step 4 | ok, 6.95e-04 / 93 / 3050 / 2.98 | 7.51e-03 / 33 / 2045 / 1.89 | 4.30e-10 |
| 0.5 | 0.121 | 4.20e-08 / 1557 / 6.28 | nonfinite at step 3 | ok, 4.28e-03 / 93 / 4342 / 3.73 | 1.21e-02 / 66 / 3753 / 3.38 | 6.29e-10 |
| 1 | 0.242 | 8.35e-08 / 3111 / 12.26 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.39e-02 / 126 / 7060 / 7.08 | 1.25e-09 |
| 2 | 0.484 | 2.54e-07 / 6213 / 25.11 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 5.87e-02 / 237 / 13209 / 14.18 | 3.81e-09 |
| 4 | 0.969 | 6.47e-07 / 12417 / 51.16 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.07e-01 / 453 / 23425 / 23.52 | 9.67e-09 |
| 8 | 1.938 | 6.83e-07 / 24819 / 101.53 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.30e-02 / 870 / 38618 / 38.37 | 1.02e-08 |
| 16 | 3.875 | 1.82e-07 / 49626 / 201.22 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.16e-02 / 1695 / 58298 / 56.83 | 2.74e-09 |
| 32 | 7.750 | 8.03e-08 / 99228 / 381.90 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 4.03e-03 / 3336 / 82254 / 75.76 | 6.98e-09 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | RK3 | split |
|---|---|---|---|---|
| 1e-02 | 6053 f, 141.8 s (CFL 1, T 0.24, err 1.2e-03) | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | 430 f, 9.8 s (own max, T 7.75, err 4.0e-03) |
| 1e-03 | 7441 f, 273.7 s (CFL 0.5, T 0.12, err 7.9e-05) | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | 1536 f, 49.2 s (CFL 0.25, T 0.06, err 6.9e-04) |
| 1e-04 | 7441 f, 273.7 s (CFL 0.5, T 0.12, err 7.9e-05) | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | none |
| 1e-05 | none | none | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 0.5, T 0.121, 8.00e-05, 643, 28.5 | 4.20e-08, 1557, 6.3 | 1.21e-02, 66, 3.4 | 0.41 | 4.54 |
| 1e-03 | F1, CFL 0.5, T 0.121, 8.00e-05, 643, 28.5 | 4.20e-08, 1557, 6.3 | 1.21e-02, 66, 3.4 | 0.41 | 4.54 |
| 1e-04 | F1, CFL 0.5, T 0.121, 8.00e-05, 643, 28.5 | 4.20e-08, 1557, 6.3 | 1.21e-02, 66, 3.4 | 0.41 | 4.54 |
| 1e-05 | none | | | | |

## wave_m03_h0

the smooth wave carried by a uniform Mach-0.3 flow (u = 0.3; E18 'wave2m'), no heat.  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0.3, max(c+|u|) = 1.3132, h_RK3 = 5.3542e-03 (h_ac 5.3542e-03, h_heat inf).  Reference: hb = 1.8591e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.51e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 0.9 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H |
| H | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.51e-06 |  | 439 | 14.4 | 0.7 | 2.00 | 2.1 (3) | 0 | 0 | E1:30 | H |
| H | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 616 | 20.2 | 1.1 | 2.00 | 3.5 (5) | 0 | 0 | E1:30 | H |
| H | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 2292 | 75.8 | 9.4 | 2.00 | 17.4 (31) | 0 | 0 | E1:30 | H |
| H | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 8402 | 279.1 | 39.7 | 2.00 | 68.3 (96) | 0 | 0 | E1:30 | H |
| H | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 18045 | 599.6 | 105.3 | 2.97 | 99.7 (100) | 30 | 21 | E1:30 | H |
| H | 16 | 17.78 | 9.519e-02 | 2.951 | failed at step 2: floor | - |  | 1529 | 709.5 | 8.6 | 3.50 | 100.0 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 35.56 | 1.904e-01 | 5.901 | failed at step 2: floor | - |  | 1637 | 709.5 | 9.0 | 3.50 | 100.0 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 0.8 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 429 | 14.0 | 2.7 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 456 | 14.8 | 11.1 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 626 | 20.3 | 13.2 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 1342 | 43.8 | 65.3 | 2.00 | 9.4 (16) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 3765 | 123.6 | 242.4 | 2.00 | 29.4 (40) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 10453 | 344.8 | 1170.9 | 2.23 | 75.7 (100) | 30 | 7 | E1:30 | F1(S0.001) |
| F1 | 32 | 35.56 | 1.904e-01 | 5.901 | cell wall cap after step 25 | - |  | 11137 | 436.8 | 1541.0 | 3.12 | 68.7 (100) | 25 | 2 | E1:25 | F1(S0.001) |
| F3adk2F1 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 2.2 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 429 | 14.0 | 6.0 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 456 | 14.8 | 7.2 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 628 | 20.4 | 11.4 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.046 | 2.94e-04 / 33 / 0.26 | ok, 7.29e-06 / 93 / 0.39 | ok, 7.29e-06 / 93 / 0 / 0.59 | 2.94e-04 / 33 / 0 / 0.13 | 1.43e-08 |
| 0.5 | 0.092 | 6.18e-04 / 63 / 0.52 | ok, 1.18e-04 / 93 / 0.32 | ok, 1.18e-04 / 93 / 0 / 0.38 | 6.18e-04 / 66 / 0 / 0.24 | 2.87e-08 |
| 1 | 0.184 | 1.33e-03 / 120 / 0.97 | ok, 1.92e-03 / 93 / 0.31 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.33e-03 / 126 / 0 / 0.45 | 5.89e-08 |
| 2 | 0.369 | 2.98e-03 / 228 / 1.82 | nonfinite at step 29 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.98e-03 / 237 / 0 / 0.83 | 1.30e-07 |
| 4 | 0.738 | 8.18e-03 / 438 / 3.23 | nonfinite at step 11 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.18e-03 / 447 / 0 / 1.67 | 3.62e-07 |
| 8 | 1.475 | 3.21e-02 / 852 / 5.09 | nonfinite at step 6 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.21e-02 / 861 / 0 / 3.59 | 1.66e-06 |
| 16 | 2.951 | 1.27e-01 / 1680 / 9.72 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.27e-01 / 1689 / 0 / 8.13 | 8.95e-06 |
| 32 | 5.901 | 2.71e-01 / 3336 / 16.33 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.71e-01 / 3345 / 0 / 15.81 | 2.51e-05 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F3adk2F1 | RK3 | split |
|---|---|---|---|---|---|
| 1e-02 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 1697 f, 35.7 s (CFL 2, T 0.37, err 2.0e-03) | 1703 f, 30.9 s (CFL 2, T 0.37, err 2.0e-03) | 504 f, 1.7 s (CFL 1, T 0.18, err 1.9e-03) | 606 f, 2.3 s (own max, T 0.74, err 8.2e-03) |
| 1e-03 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 60.1 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 39.0 s (CFL 1, T 0.18, err 5.0e-05) | 672 f, 5.3 s (own h, T 0.03, err 2.1e-04) | 672 f, 3.8 s (own max, T 0.03, err 2.1e-04) |
| 1e-04 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 60.1 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 39.0 s (CFL 1, T 0.18, err 5.0e-05) | 2017 f, 8.5 s (CFL 0.25, T 0.05, err 7.3e-06) | 2017 f, 12.9 s (CFL 0.25, T 0.05, err 7.3e-06) |
| 1e-05 | 4761 f, 8.0 s (CFL 0.5, T 0.09, err 1.5e-06) | 4652 f, 28.8 s (CFL 0.5, T 0.09, err 1.5e-06) | 4652 f, 65.1 s (CFL 0.5, T 0.09, err 1.5e-06) | 2017 f, 8.5 s (CFL 0.25, T 0.05, err 7.3e-06) | 2017 f, 12.9 s (CFL 0.25, T 0.05, err 7.3e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 2, T 0.369, 1.99e-03, 626, 13.2 | 2.98e-03, 228, 1.8 | 2.98e-03, 237, 0.8 | 2.75 | 7.23 |
| 1e-03 | F1, CFL 1, T 0.184, 5.02e-05, 456, 11.1 | 1.33e-03, 120, 1.0 | 1.33e-03, 126, 0.5 | 3.80 | 11.43 |
| 1e-04 | F1, CFL 1, T 0.184, 5.02e-05, 456, 11.1 | 1.33e-03, 120, 1.0 | 1.33e-03, 126, 0.5 | 3.80 | 11.43 |
| 1e-05 | F1, CFL 0.5, T 0.092, 1.50e-06, 429, 2.7 | 6.18e-04, 63, 0.5 | 6.18e-04, 66, 0.2 | 6.81 | 5.11 |

## wave_m03_h30

the Mach-0.3 flowing wave with heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1485, heat ratio 30, Mach 0.3, max(c+|u|) = 1.3132, h_RK3 = 1.7847e-04 (h_ac 5.3542e-03, h_heat 1.7847e-04).  Reference: hb = 4.3743e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 4.70e-08.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.73e-07 |  | 612 | 18.6 | 23.0 | 2.57 | 2.2 (3) | 0 | 0 | E1:19,S0_rel1e-6:11 | H |
| H | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.02e-06 |  | 773 | 22.3 | 52.5 | 2.23 | 3.5 (5) | 0 | 0 | E1:30 | H |
| H | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.04e-05 |  | 1534 | 44.4 | 57.7 | 2.90 | 6.3 (10) | 0 | 0 | E1:30 | H |
| H | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.93e-04 |  | 3827 | 114.1 | 148.6 | 2.87 | 18.5 (32) | 0 | 6 | E1:30 | H |
| H | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 970 | 167.0 | 25.7 | 2.00 | 40.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1753 | 149.0 | 21.1 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3400 | 197.0 | 34.6 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 49.7 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 2.04e-07 |  | 484 | 14.4 | 1.7 | 2.03 | 2.0 (3) | 0 | 0 | E1:3,S0_rel1e-6:27 | F1(S0.001) |
| F1 | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.99e-06 |  | 735 | 21.0 | 58.1 | 2.13 | 3.5 (5) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.05e-05 |  | 1322 | 37.3 | 128.8 | 2.10 | 7.4 (11) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 1.01e-03 |  | 5249 | 161.5 | 643.1 | 2.73 | 28.2 (53) | 0 | 0 | E1:29,S0_floor_passes:1 | F1(S0.001) |
| F1 | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1000 | 197.0 | 22.5 | 2.00 | 47.5 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1797 | 193.0 | 25.0 | 2.00 | 46.5 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3382 | 179.0 | 77.6 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 86.4 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.046 | 5.94e-09 / 780 / 1.71 | nonfinite at step 7 | ok, 2.01e-04 / 93 / 1159 / 2.87 | 2.42e-03 / 33 / 652 / 1.39 | 8.91e-11 |
| 0.5 | 0.092 | 1.15e-08 / 1557 / 3.75 | nonfinite at step 5 | ok, 1.21e-03 / 93 / 1572 / 4.30 | 3.81e-03 / 63 / 1285 / 2.61 | 1.72e-10 |
| 1 | 0.184 | 2.50e-08 / 3111 / 6.75 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 6.10e-03 / 120 / 2588 / 5.10 | 3.74e-10 |
| 2 | 0.369 | 4.93e-08 / 6213 / 13.67 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.27e-02 / 228 / 5245 / 9.95 | 7.38e-10 |
| 4 | 0.738 | 1.05e-07 / 12417 / 29.53 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.73e-02 / 438 / 10552 / 16.73 | 1.58e-09 |
| 8 | 1.475 | 2.57e-07 / 24819 / 113.58 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 5.77e-02 / 852 / 20441 / 32.27 | 3.84e-09 |
| 16 | 2.951 | 5.64e-07 / 49623 / 275.00 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.11e-01 / 1674 / 35713 / 58.65 | 8.45e-09 |
| 32 | 5.901 | 1.33e-06 / 99225 / 728.87 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.02e-01 / 3312 / 54056 / 104.08 | 4.70e-08 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | RK3 | split |
|---|---|---|---|---|
| 1e-02 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | 636 f, 28.7 s (own max, T 0.25, err 8.9e-03) |
| 1e-03 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | 2017 f, 62.4 s (CFL 0.25, T 0.05, err 2.0e-04) |
| 1e-04 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | none |
| 1e-05 | 8383 f, 568.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 7971 f, 630.2 s (CFL 0.5, T 0.09, err 3.0e-06) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 1, T 0.184, 6.05e-05, 1322, 128.8 | 2.50e-08, 3111, 6.8 | 6.10e-03, 120, 5.1 | 0.42 | 19.07 |
| 1e-03 | F1, CFL 1, T 0.184, 6.05e-05, 1322, 128.8 | 2.50e-08, 3111, 6.8 | 6.10e-03, 120, 5.1 | 0.42 | 19.07 |
| 1e-04 | F1, CFL 1, T 0.184, 6.05e-05, 1322, 128.8 | 2.50e-08, 3111, 6.8 | 6.10e-03, 120, 5.1 | 0.42 | 19.07 |
| 1e-05 | F1, CFL 0.5, T 0.092, 2.99e-06, 735, 58.1 | 1.15e-08, 1557, 3.8 | 3.81e-03, 63, 2.6 | 0.47 | 15.49 |

## wave_m07_h0

the smooth wave carried by a uniform Mach-0.7 flow (u = 0.7), no heat.  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0.7, max(c+|u|) = 1.7132, h_RK3 = 4.1041e-03 (h_ac 4.1041e-03, h_heat inf).  Reference: hb = 1.4250e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.09e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 426 | 14.0 | 0.4 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H |
| H | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 429 | 14.0 | 0.5 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H |
| H | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.70e-05 |  | 604 | 19.8 | 3.1 | 2.00 | 3.4 (5) | 0 | 0 | E1:30 | H |
| H | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 2224 | 73.6 | 12.0 | 2.00 | 16.9 (31) | 0 | 0 | E1:30 | H |
| H | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 7844 | 260.5 | 66.4 | 2.00 | 63.6 (80) | 0 | 0 | E1:30 | H |
| H | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 14013 | 465.2 | 154.3 | 2.90 | 78.9 (100) | 29 | 25 | E1:30 | H |
| H | 16 | 17.78 | 7.296e-02 | 2.262 | failed at step 2: pass cap | - |  | 2703 | 1296.5 | 29.9 | 6.50 | 98.5 (100) | 2 | 5 | E1:1,cap_hit:1 | H |
| H | 32 | 35.56 | 1.459e-01 | 4.524 | failed at step 2: floor | - |  | 1381 | 581.5 | 12.7 | 3.00 | 95.5 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 426 | 14.0 | 0.5 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 429 | 14.0 | 0.6 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.69e-05 |  | 492 | 16.0 | 4.3 | 2.00 | 2.5 (3) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 868 | 28.4 | 22.0 | 2.00 | 5.6 (10) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 2768 | 91.3 | 108.7 | 2.00 | 21.3 (36) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 9969 | 330.4 | 696.8 | 2.00 | 81.1 (100) | 15 | 0 | E1:30 | F1(S0.001) |
| F1 | 16 | 17.78 | 7.296e-02 | 2.262 | cell wall cap after step 27 | - |  | 15867 | 583.6 | 1509.3 | 3.07 | 93.6 (100) | 27 | 1 | E1:27 | F1(S0.001) |
| F1 | 32 | 35.56 | 1.459e-01 | 4.524 | failed at step 16: floor | - |  | 10263 | 627.8 | 1066.9 | 3.31 | 93.5 (100) | 16 | 4 | E1:15,FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F3adk2F2 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 306 | 10.0 | 3.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 309 | 10.0 | 7.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.70e-05 |  | 312 | 10.0 | 8.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 410 | 13.1 | 13.0 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 792 | 25.4 | 53.5 | 2.00 | 4.8 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 1693 | 54.6 | 135.2 | 2.00 | 12.1 (26) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 16 | 17.78 | 7.296e-02 | 2.262 | ok | 1.00e+00 |  | 2913 | 93.4 | 419.7 | 2.13 | 20.4 (46) | 0 | 4 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.035 | 2.95e-04 / 33 / 0.12 | ok, 7.32e-06 / 93 / 0.26 | ok, 7.32e-06 / 93 / 0 / 0.44 | 2.95e-04 / 33 / 0 / 0.16 | 1.43e-08 |
| 0.5 | 0.071 | 6.20e-04 / 63 / 0.21 | ok, 1.18e-04 / 93 / 0.36 | ok, 1.18e-04 / 93 / 0 / 0.49 | 6.19e-04 / 66 / 0 / 0.27 | 2.88e-08 |
| 1 | 0.141 | 1.32e-03 / 120 / 0.46 | ok, 1.91e-03 / 93 / 0.46 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.32e-03 / 126 / 0 / 0.63 | 5.84e-08 |
| 2 | 0.283 | 2.85e-03 / 228 / 0.80 | nonfinite at step 29 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.85e-03 / 237 / 0 / 1.15 | 1.24e-07 |
| 4 | 0.565 | 7.00e-03 / 438 / 1.69 | nonfinite at step 11 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 7.00e-03 / 447 / 0 / 2.24 | 3.06e-07 |
| 8 | 1.131 | 2.32e-02 / 852 / 3.65 | nonfinite at step 6 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.32e-02 / 861 / 0 / 4.54 | 1.12e-06 |
| 16 | 2.262 | 9.07e-02 / 1680 / 7.81 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 9.07e-02 / 1689 / 0 / 8.35 | 5.83e-06 |
| 32 | 4.524 | 2.40e-01 / 3336 / 15.79 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 2.40e-01 / 3345 / 0 / 17.08 | 2.09e-05 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|
| 1e-02 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3070 f, 77.8 s (CFL 2, T 0.28, err 1.7e-03) | 1450 f, 46.1 s (CFL 2, T 0.28, err 1.7e-03) | 658 f, 3.3 s (CFL 1, T 0.14, err 1.9e-03) | 791 f, 4.0 s (own max, T 0.57, err 7.0e-03) |
| 1e-03 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 30.6 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 58.8 s (CFL 1, T 0.14, err 4.7e-05) | 877 f, 3.7 s (own h, T 0.02, err 2.1e-04) | 877 f, 6.2 s (own max, T 0.02, err 2.1e-04) |
| 1e-04 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 30.6 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 58.8 s (CFL 1, T 0.14, err 4.7e-05) | 2632 f, 7.4 s (CFL 0.25, T 0.04, err 7.3e-06) | 2632 f, 12.4 s (CFL 0.25, T 0.04, err 7.3e-06) |
| 1e-05 | 6069 f, 6.4 s (CFL 0.5, T 0.07, err 1.5e-06) | 6069 f, 7.9 s (CFL 0.5, T 0.07, err 1.5e-06) | 4372 f, 107.0 s (CFL 0.5, T 0.07, err 1.5e-06) | 2632 f, 7.4 s (CFL 0.25, T 0.04, err 7.3e-06) | 2632 f, 12.4 s (CFL 0.25, T 0.04, err 7.3e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2, CFL 2, T 0.283, 1.74e-03, 410, 13.0 | 2.85e-03, 228, 0.8 | 2.85e-03, 237, 1.1 | 1.80 | 16.32 |
| 1e-03 | F3adk2F2, CFL 1, T 0.141, 4.70e-05, 312, 8.3 | 1.32e-03, 120, 0.5 | 1.32e-03, 126, 0.6 | 2.60 | 18.12 |
| 1e-04 | F3adk2F2, CFL 1, T 0.141, 4.70e-05, 312, 8.3 | 1.32e-03, 120, 0.5 | 1.32e-03, 126, 0.6 | 2.60 | 18.12 |
| 1e-05 | F3adk2F2, CFL 0.5, T 0.071, 1.46e-06, 309, 7.6 | 6.20e-04, 63, 0.2 | 6.19e-04, 66, 0.3 | 4.90 | 36.24 |

## wave_m07_h30

the Mach-0.7 flowing wave with heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1937, heat ratio 30, Mach 0.7, max(c+|u|) = 1.7132, h_RK3 = 1.3680e-04 (h_ac 4.1041e-03, h_heat 1.3680e-04).  Reference: hb = 3.3530e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 2.60e-08.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.42e-07 |  | 624 | 19.0 | 16.8 | 2.60 | 2.3 (3) | 0 | 0 | E1:21,S0_rel1e-6:9 | H |
| H | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.13e-06 |  | 763 | 22.0 | 16.8 | 2.07 | 3.8 (5) | 0 | 0 | E1:30 | H |
| H | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.87e-05 |  | 1654 | 48.4 | 40.2 | 2.77 | 7.4 (11) | 0 | 0 | E1:30 | H |
| H | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.21e-04 |  | 3733 | 111.0 | 113.1 | 2.53 | 20.5 (39) | 0 | 13 | E1:29,S0_floor_passes:1 | H |
| H | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 972 | 169.0 | 26.7 | 2.00 | 40.5 (67) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1779 | 175.0 | 9.7 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3404 | 201.0 | 17.1 | 1.00 | 98.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6583 | 179.0 | 23.4 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.18e-07 |  | 638 | 19.5 | 25.1 | 2.67 | 2.3 (3) | 0 | 0 | E1:23,S0_rel1e-6:7 | F1(S0.001) |
| F1 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.26e-06 |  | 869 | 25.5 | 60.9 | 2.50 | 3.7 (7) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 7.51e-05 |  | 2016 | 60.4 | 202.5 | 3.27 | 7.9 (15) | 0 | 0 | E1:26,S0_rel1e-6:2,S0_floor_passes:2 | F1(S0.001) |
| F1 | 2 | 66.67 | 9.120e-03 | 0.283 | failed at step 3: floor | - |  | 933 | 176.3 | 81.9 | 3.00 | 28.0 (60) | 0 | 2 | S0_floor_passes:1,E1:1,FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 994 | 191.0 | 40.4 | 2.00 | 46.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1787 | 183.0 | 44.8 | 2.00 | 44.0 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3382 | 179.0 | 63.6 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6601 | 197.0 | 97.9 | 2.00 | 47.5 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F3adk2F2 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.04e-07 |  | 418 | 12.2 | 11.4 | 2.00 | 1.5 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.21e-06 |  | 553 | 15.0 | 39.0 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 972 | 25.6 | 104.3 | 2.37 | 4.0 (7) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.17e-04 |  | 1627 | 40.8 | 197.4 | 2.07 | 8.4 (15) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 964 | 161.0 | 34.0 | 2.00 | 38.5 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1763 | 159.0 | 48.0 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3408 | 205.0 | 83.1 | 1.00 | 100.0 (100) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |
| F3adk2F2 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6599 | 195.0 | 95.3 | 1.00 | 95.0 (95) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.035 | 7.24e-09 / 780 / 4.80 | nonfinite at step 7 | ok, 1.09e-04 / 93 / 1161 / 2.76 | 1.33e-03 / 33 / 632 / 1.20 | 1.09e-10 |
| 0.5 | 0.071 | 1.37e-08 / 1557 / 9.85 | nonfinite at step 5 | ok, 7.47e-04 / 93 / 1542 / 2.55 | 2.41e-03 / 63 / 1240 / 2.49 | 2.05e-10 |
| 1 | 0.141 | 2.98e-08 / 3111 / 22.18 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 4.39e-03 / 120 / 2492 / 4.82 | 4.47e-10 |
| 2 | 0.283 | 5.86e-08 / 6213 / 50.10 | nonfinite at step 4 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.66e-03 / 228 / 5085 / 10.01 | 8.77e-10 |
| 4 | 0.565 | 1.20e-07 / 12417 / 108.23 | nonfinite at step 3 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.73e-02 / 438 / 10378 / 20.52 | 1.80e-09 |
| 8 | 1.131 | 3.15e-07 / 24819 / 215.86 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.94e-02 / 852 / 20798 / 40.74 | 4.71e-09 |
| 16 | 2.262 | 7.83e-07 / 49626 / 444.39 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.36e-02 / 1677 / 39857 / 75.80 | 1.17e-08 |
| 32 | 4.524 | 1.73e-06 / 99228 / 910.93 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.51e-01 / 3321 / 65678 / 130.46 | 2.60e-08 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|
| 1e-02 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 5755 f, 698.2 s (CFL 2, T 0.28, err 4.2e-04) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | 806 f, 35.4 s (own max, T 0.28, err 8.7e-03) |
| 1e-03 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 5755 f, 698.2 s (CFL 2, T 0.28, err 4.2e-04) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | 957 f, 34.2 s (own max, T 0.01, err 7.6e-04) |
| 1e-04 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 6876 f, 737.5 s (CFL 1, T 0.14, err 3.9e-05) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | none |
| 1e-05 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 7824 f, 551.6 s (CFL 0.5, T 0.07, err 2.2e-06) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2, CFL 2, T 0.283, 4.17e-04, 1627, 197.4 | 5.86e-08, 6213, 50.1 | 8.66e-03, 228, 10.0 | 0.26 | 3.94 |
| 1e-03 | F3adk2F2, CFL 2, T 0.283, 4.17e-04, 1627, 197.4 | 5.86e-08, 6213, 50.1 | 8.66e-03, 228, 10.0 | 0.26 | 3.94 |
| 1e-04 | F3adk2F2, CFL 1, T 0.141, 3.89e-05, 972, 104.3 | 2.98e-08, 3111, 22.2 | 4.39e-03, 120, 4.8 | 0.31 | 4.70 |
| 1e-05 | F3adk2F2, CFL 0.5, T 0.071, 2.21e-06, 553, 39.0 | 1.37e-08, 1557, 9.9 | 2.41e-03, 63, 2.5 | 0.36 | 3.96 |

## spot_m03_h30

heated MOVING spot: E13 'spot' (density spot advected at u = 0.3, Mach 0.3), heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1475, heat ratio 30, Mach 0.3, max(c+|u|) = 1.3000, h_RK3 = 1.8029e-04 (h_ac 5.4087e-03, h_heat 1.8029e-04).  Reference: pending.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.502e-03 | 0.047 | ok | - |  | 746 | 23.1 | 44.7 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H |
| H | 0.5 | 16.67 | 3.005e-03 | 0.093 | ok | - |  | 975 | 29.0 | 59.6 | 2.97 | 3.6 (5) | 0 | 1 | E1:30 | H |
| H | 1 | 33.33 | 6.010e-03 | 0.186 | ok | - |  | 1350 | 38.2 | 118.7 | 2.43 | 6.4 (9) | 0 | 1 | E1:30 | H |
| H | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 593 | 189.0 | 26.5 | 3.00 | 30.0 (43) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H |
| H | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 978 | 175.0 | 34.2 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 50.2 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 59.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H |
| H | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 87.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H |
| F1 | 0.25 | 8.33 | 1.502e-03 | 0.047 | ok | - |  | 710 | 21.9 | 38.4 | 2.97 | 2.3 (3) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 0.5 | 16.67 | 3.005e-03 | 0.093 | ok | - |  | 953 | 28.3 | 77.2 | 3.00 | 3.4 (5) | 0 | 0 | E1:30 | F1(S0.001) |
| F1 | 1 | 33.33 | 6.010e-03 | 0.186 | ok | - |  | 1274 | 35.7 | 129.0 | 2.07 | 7.1 (9) | 0 | 2 | E1:30 | F1(S0.001) |
| F1 | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 615 | 211.0 | 37.0 | 6.00 | 16.3 (36) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1022 | 219.0 | 51.8 | 4.00 | 26.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 71.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 97.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) |
| F1 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 157.8 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1(S0.001) |
| F3adk2F1 | 0.25 | 8.33 | 1.502e-03 | 0.047 | ok | - |  | 474 | 14.0 | 20.1 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 0.5 | 16.67 | 3.005e-03 | 0.093 | ok | - |  | 567 | 15.4 | 32.5 | 2.03 | 2.3 (3) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 1 | 33.33 | 6.010e-03 | 0.186 | ok | - |  | 904 | 23.4 | 70.2 | 2.03 | 4.2 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 22: floor | - |  | 3947 | 161.0 | 517.1 | 3.68 | 20.6 (40) | 0 | 28 | E1:21,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1014 | 211.0 | 38.0 | 2.00 | 51.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 52.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 69.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |
| F3adk2F1 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 101.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target |  |
|---|
| 1e-02 |  |
| 1e-03 |  |
| 1e-04 |  |
| 1e-05 |  |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | none | | | | |
| 1e-03 | none | | | | |
| 1e-04 | none | | | | |
| 1e-05 | none | | | | |

## Largest guarded step per (state, arm)

| state | arm | largest guarded CFL (30 steps accepted) | largest stable CFL (+ no cap, err <= 0.1) | first failing CFL: mechanism at step |
|---|---|---|---|---|
| wave_rest_h0 | H | 4 | 4 | 8: floor at step 3 |
| wave_rest_h0 | F1 | 16 | 4 | 32: non-finite at step 8 |
| wave_rest_h0 | F3adk2F2 | 16 | 4 | 32: floor at step 7 |
| wave_rest_h30 | H | 1 | 1 | 2: floor at step 1 |
| wave_rest_h30 | F1 | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F3adk2F1 | 0.5 | 0.5 | 1: floor at step 1 |
| wave_rest_h1000 | H | 0.25 | - | 0.5: floor at step 18 |
| wave_rest_h1000 | F1 | - | - | 0.25: floor at step 26 |
| wave_rest_h1000 | F3adk2F2 | 0.25 | - | 0.5: floor at step 26 |
| spot_rest_h30 | H | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | F1 | 2 | 2 | 1: floor at step 2 |
| wave_m03_h0 | H | 8 | 4 | 16: floor at step 2 |
| wave_m03_h0 | F1 | 16 | 4 | 32: cell wall cap at step 25 |
| wave_m03_h0 | F3adk2F1 | 2 | 2 | none |
| wave_m03_h30 | H | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F1 | 2 | 2 | 4: floor at step 1 |
| wave_m07_h0 | H | 8 | 4 | 16: pass cap at step 2 |
| wave_m07_h0 | F1 | 8 | 4 | 16: cell wall cap at step 27 |
| wave_m07_h0 | F3adk2F2 | 16 | 4 | none |
| wave_m07_h30 | H | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F1 | 1 | 1 | 2: floor at step 3 |
| wave_m07_h30 | F3adk2F2 | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | H | 1 | - | 2: floor at step 1 |
| spot_m03_h30 | F1 | 1 | - | 2: floor at step 1 |
| spot_m03_h30 | F3adk2F1 | 1 | - | 2: floor at step 22 |

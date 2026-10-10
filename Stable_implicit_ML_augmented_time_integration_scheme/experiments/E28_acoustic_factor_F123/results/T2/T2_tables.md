# E28 T2 tables (weight set optionB)

Conventions (stated in every table header):
  mu^-1: TWO-SOLVE form (two complex-shifted solves combined by partial fractions) in every cell of these tables.
  Production carry runs: tau_S 1e-3 (library default), no true check; arms ending S6 / files +tc: tau_S 1e-6 and the
  GCRO true-residual check at every convergence claim (E28 default for new runs, ruling 2026-10-09).
  acoustic CFL = max(c + |u|) dt / dx at U0; M = dt / h_RK3; cell = 1 RK3 start + 30 steps, end time T = 31 dt.
  error = rel_err (E13/E18): sqrt(mean over rho, m, E of |u - uref|^2 / |uref - mean uref|^2), all N = 128 cells,
  vs the RK3 reference (hb <= min(h_RK3/4, dt at CFL 1/32), Richardson e_ref); 'ref-lim' when e_ref > 0.1 err.
  our arm stable = 30 steps accepted (guarded E1) AND no capped inner solve AND err <= 0.1 (E18 criterion).
  'largest guarded step' = largest CFL whose 30 steps were all accepted by the guarded rule (capped passes allowed).
  RK3 / split stable = finite to T and err <= 0.1.
  raw f = linear-weight f evaluations incl. the RK3 start (split: flow-only f = f - f_heat evaluations, listed with
  the heat-CG matvecs separately); wall = perf_counter seconds of the run (laptop, single thread). LOADED: every wall figure since 15:30 was measured on an oversubscribed shared machine (93 % CPU); f-calls are the primary cost; quiet-window reruns of the key cells pending.


## wave_rest_h0

smooth right-going sound wave in gas at rest (rho=1, p=0.6, c=1), amplitude 1e-2, 32 cells per wavelength (E18 'wave2'), no heat conduction (kap0 = 0).  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 6.9394e-03 (h_ac 6.9394e-03, h_heat inf).  Reference: hb = 2.4095e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.81e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 462 | 15.2 | 0.3 | 2.60 | 1.5 (2) | 0 | 0 | E1:14,S0_rel1e-6:16 | H | 0 / 0 / 0 / 0 |
| H | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.59e-06 |  | 429 | 14.0 | 0.3 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.54e-05 |  | 652 | 21.4 | 0.4 | 2.67 | 2.6 (5) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 2210 | 73.1 | 12.1 | 2.87 | 11.4 (20) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.15e-02 |  | 8658 | 287.6 | 104.0 | 2.97 | 47.1 (96) | 0 | 3 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 8 | 8.89 | 6.168e-02 | 1.912 | failed at step 3: floor | - |  | 1261 | 401.7 | 20.3 | 4.33 | 45.1 (100) | 2 | 5 | E1:2,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H | 16 | 17.78 | 1.234e-01 | 3.824 | failed at step 2: floor | - |  | 859 | 374.5 | 10.2 | 4.50 | 40.3 (100) | 1 | 5 | S0_floor_passes:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 523 | 305.0 | 4.9 | 4.00 | 36.8 (74) | 0 | 3 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| F1 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 2.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 | 0 / 120 / 120 / 0 |
| F1 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.59e-06 |  | 309 | 10.0 | 5.5 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 | 0 / 120 / 126 / 0 |
| F1 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 5.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F1 | 0 / 120 / 238 / 0 |
| F1 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 396 | 12.6 | 9.3 | 2.00 | 1.6 (3) | 0 | 0 | E1:30 | F1 | 0 / 198 / 800 / 0 |
| F1 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.06e-02 |  | 854 | 27.5 | 37.4 | 2.13 | 5.0 (11) | 0 | 4 | E1:30 | F1 | 0 / 636 / 5216 / 0 |
| F1 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2393 | 77.9 | 79.2 | 2.90 | 12.1 (23) | 0 | 27 | E1:30 | F1(S0.001) | 0 / 2102 / 33252 / 0 |
| F1 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3837 | 124.2 | 147.8 | 3.27 | 17.7 (34) | 0 | 26 | E1:30 | F1(S0.001) | 0 / 3470 / 74332 / 0 |
| F1 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 8: non-finite | - |  | 2220 | 250.2 | 88.1 | 3.88 | 31.0 (61) | 0 | 11 | E1:7,nonfinite:1 | F1(S0.001) | 0 / 1924 / 43050 / 0 |
| F2 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 240 / 0 |
| F2 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.59e-06 |  | 309 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 256 / 0 |
| F2 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 360 / 0 |
| F2 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 396 | 12.6 | 3.2 | 2.00 | 1.6 (4) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 198 / 964 / 0 |
| F2 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.08e-02 |  | 794 | 25.5 | 14.0 | 2.00 | 4.9 (11) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 584 / 5612 / 0 |
| F2 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2413 | 78.6 | 70.7 | 2.97 | 11.9 (22) | 0 | 29 | E1:30 | F2(S0.001) | 0 / 2118 / 32730 / 0 |
| F2 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3833 | 124.1 | 187.2 | 3.30 | 17.5 (41) | 0 | 30 | E1:30 | F2(S0.001) | 0 / 3464 / 75838 / 0 |
| F2 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 7: floor | - |  | 1811 | 227.6 | 104.9 | 4.00 | 27.2 (67) | 0 | 12 | E1:6,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 0 / 1522 / 35400 / 0 |
| F3adk2F1 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 0.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 240 / 240 / 120 |
| F3adk2F1 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.58e-06 |  | 309 | 10.0 | 0.9 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 240 / 376 / 120 |
| F3adk2F1 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 4.2 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 240 / 540 / 120 |
| F3adk2F1 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 398 | 12.7 | 5.8 | 2.00 | 1.7 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 400 / 1692 / 200 |
| F3adk2F1 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.07e-02 |  | 766 | 24.6 | 23.7 | 2.00 | 4.6 (10) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 1112 / 9662 / 556 |
| F3adk2F1 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2245 | 73.0 | 109.0 | 2.90 | 11.2 (21) | 0 | 27 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 3908 / 58216 / 1954 |
| F3adk2F1 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3189 | 102.6 | 200.3 | 3.17 | 14.9 (25) | 0 | 28 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 5656 / 110086 / 2828 |
| F3adk2F1 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 8: floor | - |  | 1525 | 163.4 | 98.2 | 3.75 | 20.5 (57) | 0 | 13 | E1:7,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 2460 / 56400 / 1230 |
| F3adk2F2 | 0.25 | 0.28 | 1.928e-03 | 0.060 | STABLE | 2.22e-07 |  | 306 | 10.0 | 2.9 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 540 / 120 |
| F3adk2F2 | 0.5 | 0.56 | 3.855e-03 | 0.120 | STABLE | 1.58e-06 |  | 309 | 10.0 | 2.7 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 618 / 120 |
| F3adk2F2 | 1 | 1.11 | 7.710e-03 | 0.239 | STABLE | 5.52e-05 |  | 312 | 10.0 | 3.4 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 782 / 120 |
| F3adk2F2 | 2 | 2.22 | 1.542e-02 | 0.478 | STABLE | 2.41e-03 |  | 398 | 12.7 | 5.2 | 2.00 | 1.7 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 400 / 2084 / 200 |
| F3adk2F2 | 4 | 4.44 | 3.084e-02 | 0.956 | STABLE | 9.08e-02 |  | 778 | 25.0 | 24.4 | 2.00 | 4.7 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 1136 / 10872 / 568 |
| F3adk2F2 | 8 | 8.89 | 6.168e-02 | 1.912 | ok | 9.25e-01 |  | 2269 | 73.8 | 168.8 | 2.93 | 11.2 (20) | 0 | 28 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 3952 / 60814 / 1976 |
| F3adk2F2 | 16 | 17.78 | 1.234e-01 | 3.824 | ok | 1.00e+00 |  | 3065 | 98.5 | 268.2 | 3.20 | 14.1 (26) | 0 | 28 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 5404 / 109088 / 2702 |
| F3adk2F2 | 32 | 35.56 | 2.467e-01 | 7.649 | failed at step 7: floor | - |  | 1243 | 146.4 | 77.5 | 3.71 | 18.4 (44) | 0 | 11 | E1:6,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 1916 / 46690 / 958 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F2 | F3adk2F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|---|---|
| 1e-02 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 828 f, 19.5 s (CFL 2, T 0.48, err 2.4e-03) | 828 f, 6.6 s (CFL 2, T 0.48, err 2.4e-03) | 833 f, 12.1 s (CFL 2, T 0.48, err 2.4e-03) | 833 f, 10.9 s (CFL 2, T 0.48, err 2.4e-03) | 389 f, 1.4 s (CFL 1, T 0.24, err 1.9e-03) | 482 f, 1.6 s (own max, T 0.65, err 5.1e-03) |
| 1e-03 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 24.0 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 2.6 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 17.6 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 14.4 s (CFL 1, T 0.24, err 5.5e-05) | 519 f, 0.6 s (own h, T 0.04, err 2.1e-04) | 519 f, 1.8 s (own max, T 0.04, err 2.1e-04) |
| 1e-04 | 2728 f, 1.5 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 24.0 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 2.6 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 17.6 s (CFL 1, T 0.24, err 5.5e-05) | 1305 f, 14.4 s (CFL 1, T 0.24, err 5.5e-05) | 1556 f, 3.6 s (CFL 0.25, T 0.06, err 7.2e-06) | 1556 f, 5.2 s (CFL 0.25, T 0.06, err 7.2e-06) |
| 1e-05 | 3590 f, 2.1 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 45.9 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 4.8 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 7.6 s (CFL 0.5, T 0.12, err 1.6e-06) | 2586 f, 22.5 s (CFL 0.5, T 0.12, err 1.6e-06) | 1556 f, 3.6 s (CFL 0.25, T 0.06, err 7.2e-06) | 1556 f, 5.2 s (CFL 0.25, T 0.06, err 7.2e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F1, CFL 2, T 0.478, 2.41e-03, 396, 9.3 | 3.21e-03, 228, 0.3 | 3.21e-03, 237, 0.8 | 1.74 | 30.71 |
| 1e-03 | F1, CFL 1, T 0.239, 5.52e-05, 312, 5.7 | 1.34e-03, 120, 0.1 | 1.34e-03, 126, 0.4 | 2.60 | 45.92 |
| 1e-04 | F1, CFL 1, T 0.239, 5.52e-05, 312, 5.7 | 1.34e-03, 120, 0.1 | 1.34e-03, 126, 0.4 | 2.60 | 45.92 |
| 1e-05 | F1, CFL 0.5, T 0.120, 1.59e-06, 309, 5.5 | 6.16e-04, 63, 0.1 | 6.16e-04, 66, 0.2 | 4.90 | 80.28 |

## wave_rest_h30

the same wave at rest with uniform heat conduction, heat ratio h_ac/h_heat = 30 (E13 convention).  N = 128, dx = 1/128, kap0 = 0.1146, heat ratio 30, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 2.3131e-04 (h_ac 6.9394e-03, h_heat 2.3131e-04).  Reference: hb = 5.6695e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 4.91e-06.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.90e-07 |  | 622 | 19.0 | 4.9 | 2.83 | 2.0 (2) | 0 | 0 | E1:26,S0_rel1e-6:4 | H | 11899 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.17e-06 |  | 937 | 27.8 | 38.1 | 3.63 | 2.5 (4) | 0 | 0 | E1:30 | H | 27833 / 0 / 0 / 0 |
| H | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.04e-04 |  | 1402 | 40.0 | 43.7 | 4.13 | 3.6 (7) | 0 | 0 | E1:30 | H | 59297 / 0 / 0 / 0 |
| H | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 447 | 43.0 | 5.5 | 3.00 | 5.7 (8) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 2491 / 0 / 0 / 0 |
| H | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 956 | 153.0 | 21.4 | 2.00 | 36.5 (42) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13896 / 0 / 0 / 0 |
| H | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1677 | 73.0 | 15.7 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 5428 / 0 / 0 / 0 |
| H | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3298 | 95.0 | 29.6 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 9351 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6477 | 73.0 | 48.3 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 6661 / 0 / 0 / 0 |
| H+nokept | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.66e-07 |  | 630 | 19.2 | 2.1 | 2.87 | 2.0 (2) | 0 | 0 | E1:28,S0_rel1e-6:2 | H | 12212 / 0 / 0 / 0 |
| H+nokept | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.14e-06 |  | 901 | 26.6 | 24.5 | 3.37 | 2.6 (4) | 0 | 0 | E1:30 | H | 26544 / 0 / 0 / 0 |
| H+nokept | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.09e-04 |  | 1318 | 37.2 | 51.5 | 3.30 | 4.3 (7) | 0 | 0 | E1:30 | H | 54017 / 0 / 0 / 0 |
| H+nokept | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.70e-03 |  | 2979 | 85.8 | 200.4 | 3.57 | 10.7 (23) | 0 | 0 | E1:30 | H | 181611 / 0 / 0 / 0 |
| H+nokept | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 1018 | 215.0 | 31.9 | 2.00 | 52.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 19388 / 0 / 0 / 0 |
| H+nokept | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1677 | 73.0 | 20.5 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 5428 / 0 / 0 / 0 |
| H+nokept | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3298 | 95.0 | 33.7 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 9351 / 0 / 0 / 0 |
| H+nokept | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6477 | 73.0 | 57.5 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 6661 / 0 / 0 / 0 |
| H+recompute | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.88e-07 |  | 944 | 29.7 | 5.0 | 2.83 | 2.0 (2) | 0 | 0 | E1:27,S0_rel1e-6:3 | H | 11994 / 0 / 0 / 0 |
| H+recompute | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.18e-06 |  | 1587 | 49.4 | 27.2 | 3.63 | 2.5 (4) | 0 | 0 | E1:30 | H | 27674 / 0 / 0 / 0 |
| H+recompute | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 9.97e-05 |  | 2624 | 80.7 | 48.8 | 4.00 | 3.6 (6) | 0 | 0 | E1:30 | H | 58019 / 0 / 0 / 0 |
| H+recompute | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 475 | 71.0 | 3.9 | 3.00 | 5.7 (8) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 2491 / 0 / 0 / 0 |
| H+recompute | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 1044 | 241.0 | 12.6 | 2.00 | 37.5 (42) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 14266 / 0 / 0 / 0 |
| H+recompute | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1677 | 73.0 | 8.6 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 5428 / 0 / 0 / 0 |
| H+recompute | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3298 | 95.0 | 17.2 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 9351 / 0 / 0 / 0 |
| H+recompute | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6477 | 73.0 | 28.9 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 6661 / 0 / 0 / 0 |
| H+cs | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.05e-04 |  | 1470 | 42.2 | 60.4 | 4.40 | 3.6 (6) | 0 | 0 | E1:30 | H | 62670 / 0 / 0 / 0 |
| H+cs | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 447 | 43.0 | 6.1 | 3.00 | 5.7 (8) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 2491 / 0 / 0 / 0 |
| H+cs | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 960 | 157.0 | 20.5 | 2.00 | 37.5 (39) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 14268 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.55e-07 |  | 484 | 14.4 | 9.8 | 2.17 | 1.8 (2) | 0 | 0 | E1:2,S0_rel1e-6:28 | F1 | 8501 / 240 / 244 / 0 |
| F1 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.28e-06 |  | 783 | 22.6 | 16.7 | 3.47 | 2.0 (3) | 0 | 0 | E1:30 | F1 | 20335 / 410 / 672 / 0 |
| F1 | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.11e-04 |  | 886 | 22.8 | 19.9 | 3.37 | 2.1 (4) | 0 | 0 | E1:30 | F1 | 25969 / 420 / 892 / 0 |
| F1 | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.68e-03 |  | 1325 | 30.7 | 30.4 | 3.10 | 3.6 (6) | 0 | 0 | E1:30 | F1 | 52855 / 674 / 2024 / 0 |
| F1 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 946 | 143.0 | 9.0 | 2.00 | 34.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 12601 / 136 / 498 / 0 |
| F1 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1725 | 121.0 | 10.2 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 9327 / 116 / 792 / 0 |
| F1 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3334 | 131.0 | 18.5 | 1.00 | 63.0 (63) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 13433 / 126 / 1204 / 0 |
| F1 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6531 | 127.0 | 40.2 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 11921 / 122 / 1578 / 0 |
| F2 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.56e-07 |  | 474 | 14.0 | 5.3 | 2.00 | 2.0 (2) | 0 | 0 | E1:22,S0_rel1e-6:8 | F2(S0.001) | 8458 / 240 / 486 / 0 |
| F2 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.04e-06 |  | 717 | 20.4 | 29.7 | 3.07 | 2.0 (3) | 0 | 0 | E1:29,S0_rel1e-6:1 | F2(S0.001) | 18366 / 368 / 988 / 0 |
| F2 | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.10e-04 |  | 908 | 23.5 | 37.0 | 3.43 | 2.1 (4) | 0 | 0 | E1:30 | F2(S0.001) | 26966 / 438 / 1358 / 0 |
| F2 | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.67e-03 |  | 1327 | 30.8 | 69.0 | 3.30 | 3.4 (6) | 0 | 1 | E1:30 | F2(S0.001) | 52260 / 664 / 2646 / 0 |
| F2 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 954 | 151.0 | 22.6 | 2.00 | 36.0 (46) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 13250 / 144 / 668 / 0 |
| F2 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1733 | 129.0 | 22.8 | 1.00 | 62.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 10159 / 124 / 976 / 0 |
| F2 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3332 | 129.0 | 33.6 | 1.00 | 62.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 13217 / 124 / 1296 / 0 |
| F2 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6545 | 141.0 | 34.2 | 1.00 | 68.0 (68) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 13207 / 136 / 2604 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.55e-07 |  | 384 | 11.0 | 15.8 | 2.10 | 1.1 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 9511 / 288 / 296 / 144 |
| F3adk2F1 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.13e-06 |  | 555 | 15.0 | 30.4 | 2.50 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 21990 / 480 / 744 / 240 |
| F3adk2F1 | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 218 | 15.0 | 2.2 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 892 / 16 / 30 / 8 |
| F3adk2F1 | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 427 | 23.0 | 5.7 | 2.00 | 4.0 (6) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2267 / 32 / 94 / 16 |
| F3adk2F1 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 948 | 145.0 | 26.5 | 2.00 | 34.5 (50) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 24485 / 276 / 988 / 138 |
| F3adk2F1 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1731 | 127.0 | 27.5 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 20028 / 244 / 1780 / 122 |
| F3adk2F1 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3336 | 133.0 | 39.2 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 26857 / 256 / 2652 / 128 |
| F3adk2F1 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6567 | 163.0 | 69.2 | 2.00 | 39.0 (66) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 30330 / 312 / 3758 / 156 |
| F3adk2F1+nokept | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.56e-07 |  | 384 | 11.0 | 2.1 | 2.10 | 1.1 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 9557 / 288 / 294 / 144 |
| F3adk2F1+nokept | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.16e-06 |  | 561 | 15.2 | 16.5 | 2.53 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 22173 / 488 / 782 / 244 |
| F3adk2F1+nokept | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 218 | 15.0 | 1.1 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 853 / 16 / 30 / 8 |
| F3adk2F1+nokept | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 427 | 23.0 | 2.3 | 2.00 | 4.0 (6) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2238 / 32 / 94 / 16 |
| F3adk2F1+nokept | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 972 | 169.0 | 13.7 | 2.00 | 40.5 (50) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 28352 / 324 / 1200 / 162 |
| F3adk2F1+nokept | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1731 | 127.0 | 17.0 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 20028 / 244 / 1780 / 122 |
| F3adk2F1+nokept | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3336 | 133.0 | 23.1 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 26857 / 256 / 2652 / 128 |
| F3adk2F1+nokept | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6699 | 295.0 | 50.8 | 2.00 | 72.0 (78) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 55950 / 576 / 6924 / 288 |
| F3adk2F1+recompute | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.55e-07 |  | 456 | 13.4 | 2.9 | 2.10 | 1.1 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 9507 / 288 / 296 / 144 |
| F3adk2F1+recompute | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.10e-06 |  | 741 | 21.2 | 29.6 | 2.60 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 22994 / 504 / 810 / 252 |
| F3adk2F1+recompute | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 220 | 17.0 | 2.3 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 892 / 16 / 30 / 8 |
| F3adk2F1+recompute | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 431 | 27.0 | 4.9 | 2.00 | 4.0 (6) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2267 / 32 / 94 / 16 |
| F3adk2F1+recompute | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 1046 | 243.0 | 25.2 | 2.00 | 34.0 (50) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 24032 / 272 / 992 / 136 |
| F3adk2F1+recompute | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1731 | 127.0 | 30.2 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 20028 / 244 / 1780 / 122 |
| F3adk2F1+recompute | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3336 | 133.0 | 47.3 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 26857 / 256 / 2652 / 128 |
| F3adk2F1+recompute | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6697 | 293.0 | 59.7 | 2.00 | 38.5 (66) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 29997 / 308 / 3604 / 154 |
| F3adk2F2 | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.57e-07 |  | 406 | 11.8 | 9.0 | 2.30 | 1.1 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 10122 / 308 / 640 / 154 |
| F3adk2F2 | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.17e-06 |  | 555 | 15.0 | 19.4 | 2.50 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 22064 / 480 / 1186 / 240 |
| F3adk2F2 | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 218 | 15.0 | 1.2 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 885 / 16 / 48 / 8 |
| F3adk2F2 | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.69e-03 |  | 1307 | 30.1 | 72.2 | 3.50 | 3.0 (6) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 95310 / 1264 / 5064 / 632 |
| F3adk2F2 | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 934 | 131.0 | 18.7 | 2.00 | 31.0 (49) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 21904 / 248 / 1192 / 124 |
| F3adk2F2 | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1731 | 127.0 | 24.7 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 19928 / 244 / 2046 / 122 |
| F3adk2F2 | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3332 | 129.0 | 27.5 | 1.00 | 62.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 25789 / 248 / 2670 / 124 |
| F3adk2F2 | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6559 | 155.0 | 39.8 | 2.00 | 37.0 (59) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 28386 / 296 / 3638 / 148 |
| F1S6+tc | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.10e-04 |  | 1052 | 28.3 | 17.0 | 3.20 | 2.1 (4) | 0 | 0 | E1:30 | F1(S1e-06) | 24904 / 404 / 1868 / 0 |
| F1S6+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.67e-03 |  | 1533 | 37.6 | 33.3 | 3.17 | 3.6 (6) | 0 | 2 | E1:30 | F1(S1e-06) | 54033 / 688 / 4558 / 0 |
| F1S6+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 952 | 149.0 | 10.8 | 2.00 | 34.5 (56) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 12604 / 138 / 1368 / 0 |
| F1S6+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1733 | 129.0 | 11.5 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 9731 / 122 / 2180 / 0 |
| F2S6+tc | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.10e-04 |  | 1038 | 27.8 | 18.2 | 3.20 | 2.0 (4) | 0 | 0 | E1:30 | F2(S1e-06) | 24141 / 390 / 2216 / 0 |
| F2S6+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.68e-03 |  | 1601 | 39.9 | 37.4 | 3.53 | 3.4 (7) | 0 | 1 | E1:30 | F2(S1e-06) | 56162 / 712 / 5408 / 0 |
| F2S6+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 952 | 149.0 | 9.8 | 2.00 | 34.5 (49) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 12820 / 138 / 1394 / 0 |
| F2S6+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1705 | 101.0 | 10.0 | 1.00 | 47.0 (47) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 7650 / 94 / 1722 / 0 |
| F3adk2F1S6+tc | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 222 | 19.0 | 1.6 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 888 / 16 / 64 / 8 |
| F3adk2F1S6+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.70e-03 |  | 1543 | 38.0 | 65.0 | 3.47 | 3.2 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 99487 / 1324 / 8622 / 662 |
| F3adk2F1S6+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 940 | 137.0 | 23.6 | 2.00 | 31.5 (43) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 22076 / 252 / 2566 / 126 |
| F3adk2F1S6+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1745 | 141.0 | 35.8 | 1.00 | 67.0 (67) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 21579 / 268 / 4822 / 134 |
| F3adk2F2S6+tc | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 222 | 19.0 | 0.3 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 882 / 16 / 80 / 8 |
| F3adk2F2S6+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.77e-03 |  | 1433 | 34.3 | 113.5 | 3.27 | 2.9 (5) | 0 | 1 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 86510 / 1152 / 8532 / 576 |
| F3adk2F2S6+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 954 | 151.0 | 37.8 | 2.00 | 35.0 (40) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 24559 / 280 / 3028 / 140 |
| F3adk2F2S6+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1739 | 135.0 | 45.7 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 20549 / 256 / 4902 / 128 |
| Hcg10+tc | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 4.05e-07 |  | 746 | 23.1 | 8.1 | 2.67 | 1.9 (2) | 0 | 0 | E1:20,S0_rel1e-6:10 | H-exH(1e-10) | 31252 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.89e-06 |  | 1127 | 34.1 | 14.5 | 3.63 | 2.4 (4) | 0 | 0 | E1:29,S0_rel1e-6:1 | H-exH(1e-10) | 69091 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 9.51e-05 |  | 1662 | 48.6 | 32.5 | 4.33 | 3.4 (6) | 0 | 0 | E1:30 | H-exH(1e-10) | 156401 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 66.67 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 459 | 55.0 | 1.7 | 4.00 | 4.5 (8) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 6706 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 928 | 125.0 | 6.0 | 2.00 | 28.0 (51) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 27283 / 0 / 0 / 0 |
| Hcg10+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1865 | 261.0 | 16.1 | 2.00 | 62.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 76919 / 0 / 0 / 0 |
| Hcg10+tc | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3410 | 207.0 | 15.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 68333 / 0 / 0 / 0 |
| Hcg10+tc | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6483 | 79.0 | 11.4 | 1.00 | 36.0 (36) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 24518 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 3.87e-07 |  | 762 | 23.6 | 9.1 | 2.70 | 2.0 (2) | 0 | 0 | E1:23,S0_rel1e-6:7 | H-exH(1e-10) | 32599 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.15e-06 |  | 1161 | 35.2 | 22.3 | 3.60 | 2.6 (4) | 0 | 0 | E1:30 | H-exH(1e-10) | 75889 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 1 | 33.33 | 7.710e-03 | 0.239 | STABLE | 1.08e-04 |  | 1616 | 47.1 | 31.3 | 3.50 | 4.4 (7) | 0 | 0 | E1:30 | H-exH(1e-10) | 161886 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.72e-03 |  | 2847 | 81.4 | 82.8 | 3.37 | 9.8 (16) | 0 | 1 | E1:30 | H-exH(1e-10) | 447559 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 4 | 133.33 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 928 | 125.0 | 5.8 | 2.00 | 28.0 (51) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 27427 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1865 | 261.0 | 16.6 | 2.00 | 62.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 71346 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3410 | 207.0 | 17.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 68333 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6483 | 79.0 | 11.5 | 1.00 | 36.0 (36) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 24518 / 0 / 0 / 0 |
| F3adk2F1cg10+nokept+tc | 0.25 | 8.33 | 1.928e-03 | 0.060 | STABLE | 2.57e-07 |  | 546 | 16.4 | 5.6 | 2.33 | 1.1 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 30521 / 304 / 644 / 152 |
| F3adk2F1cg10+nokept+tc | 0.5 | 16.67 | 3.855e-03 | 0.120 | STABLE | 5.17e-06 |  | 777 | 22.4 | 12.6 | 2.80 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 73537 / 552 / 1552 / 276 |
| F3adk2F1cg10+nokept+tc | 1 | 33.33 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 222 | 19.0 | 0.6 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 2355 / 16 / 64 / 8 |
| F3adk2F1cg10+nokept+tc | 2 | 66.67 | 1.542e-02 | 0.478 | STABLE | 2.70e-03 |  | 1469 | 35.5 | 46.4 | 3.07 | 3.5 (6) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 278130 / 1272 / 8846 / 636 |
| F3adk2F1cg10+nokept+tc | 4 | 133.33 | 3.084e-02 | 0.956 | STABLE | 3.44e-02 |  | 2744 | 64.7 | 148.2 | 3.10 | 8.1 (14) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 765709 / 3012 / 35926 / 1506 |
| F3adk2F1cg10+nokept+tc | 8 | 266.67 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 1771 | 167.0 | 19.5 | 2.00 | 38.5 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 82773 / 308 / 5280 / 154 |
| F3adk2F1cg10+nokept+tc | 16 | 533.33 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 3318 | 115.0 | 19.1 | 1.00 | 54.0 (54) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 66320 / 216 / 6500 / 108 |
| F3adk2F1cg10+nokept+tc | 32 | 1066.67 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 6509 | 105.0 | 22.5 | 1.00 | 49.0 (49) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 65560 / 196 / 7194 / 98 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | H+cs | F1 | F2 | F3adk2F1 | F3adk2F1+nokept | F3adk2F1+recompute | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F1S6+tc | F3adk2F2S6+tc | Hcg10+tc | Hcg10+nokept+tc | F3adk2F1cg10+nokept+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 5865 f, 182.9 s (CFL 1, T 0.24, err 1.0e-04) | 5514 f, 215.3 s (CFL 1, T 0.24, err 1.1e-04) | 10978 f, 204.1 s (CFL 1, T 0.24, err 1.0e-04) | 6150 f, 252.6 s (CFL 1, T 0.24, err 1.1e-04) | 2772 f, 63.6 s (CFL 2, T 0.48, err 2.7e-03) | 2776 f, 144.4 s (CFL 2, T 0.48, err 2.7e-03) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 4694 f, 137.8 s (CFL 0.5, T 0.12, err 5.2e-06) | 6200 f, 247.4 s (CFL 0.5, T 0.12, err 5.1e-06) | 2734 f, 151.0 s (CFL 2, T 0.48, err 2.7e-03) | 3207 f, 69.6 s (CFL 2, T 0.48, err 2.7e-03) | 3349 f, 78.2 s (CFL 2, T 0.48, err 2.7e-03) | 3228 f, 136.1 s (CFL 2, T 0.48, err 2.7e-03) | 2998 f, 237.5 s (CFL 2, T 0.48, err 2.8e-03) | 6953 f, 135.8 s (CFL 1, T 0.24, err 9.5e-05) | 5955 f, 173.3 s (CFL 2, T 0.48, err 2.7e-03) | 3073 f, 97.0 s (CFL 2, T 0.48, err 2.7e-03) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | 519 f, 16.5 s (own max, T 0.04, err 3.9e-03) |
| 1e-03 | 5865 f, 182.9 s (CFL 1, T 0.24, err 1.0e-04) | 5514 f, 215.3 s (CFL 1, T 0.24, err 1.1e-04) | 10978 f, 204.1 s (CFL 1, T 0.24, err 1.0e-04) | 6150 f, 252.6 s (CFL 1, T 0.24, err 1.1e-04) | 3707 f, 83.2 s (CFL 1, T 0.24, err 1.1e-04) | 3799 f, 154.9 s (CFL 1, T 0.24, err 1.1e-04) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 4694 f, 137.8 s (CFL 0.5, T 0.12, err 5.2e-06) | 6200 f, 247.4 s (CFL 0.5, T 0.12, err 5.1e-06) | 4644 f, 162.3 s (CFL 0.5, T 0.12, err 5.2e-06) | 4401 f, 70.9 s (CFL 1, T 0.24, err 1.1e-04) | 4343 f, 76.2 s (CFL 1, T 0.24, err 1.1e-04) | none | none | 6953 f, 135.8 s (CFL 1, T 0.24, err 9.5e-05) | 6761 f, 131.0 s (CFL 1, T 0.24, err 1.1e-04) | 6501 f, 105.5 s (CFL 0.5, T 0.12, err 5.2e-06) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | 1556 f, 17.9 s (CFL 0.25, T 0.06, err 3.8e-04) |
| 1e-04 | 7840 f, 318.9 s (CFL 0.5, T 0.12, err 5.2e-06) | 7539 f, 204.7 s (CFL 0.5, T 0.12, err 5.1e-06) | 10978 f, 204.1 s (CFL 1, T 0.24, err 1.0e-04) | none | 6552 f, 139.8 s (CFL 0.5, T 0.12, err 5.3e-06) | 5999 f, 248.1 s (CFL 0.5, T 0.12, err 5.0e-06) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 4694 f, 137.8 s (CFL 0.5, T 0.12, err 5.2e-06) | 6200 f, 247.4 s (CFL 0.5, T 0.12, err 5.1e-06) | 4644 f, 162.3 s (CFL 0.5, T 0.12, err 5.2e-06) | none | none | none | none | 6953 f, 135.8 s (CFL 1, T 0.24, err 9.5e-05) | 9714 f, 186.7 s (CFL 0.5, T 0.12, err 5.1e-06) | 6501 f, 105.5 s (CFL 0.5, T 0.12, err 5.2e-06) | 12973 f, 29.0 s (own h, T 7.65, err 5.2e-05) | none |
| 1e-05 | 7840 f, 318.9 s (CFL 0.5, T 0.12, err 5.2e-06) | 7539 f, 204.7 s (CFL 0.5, T 0.12, err 5.1e-06) | 13279 f, 227.9 s (CFL 0.5, T 0.12, err 5.2e-06) | none | 6552 f, 139.8 s (CFL 0.5, T 0.12, err 5.3e-06) | 5999 f, 248.1 s (CFL 0.5, T 0.12, err 5.0e-06) | 4644 f, 254.8 s (CFL 0.5, T 0.12, err 5.1e-06) | 4694 f, 137.8 s (CFL 0.5, T 0.12, err 5.2e-06) | 6200 f, 247.4 s (CFL 0.5, T 0.12, err 5.1e-06) | 4644 f, 162.3 s (CFL 0.5, T 0.12, err 5.2e-06) | none | none | none | none | 9430 f, 121.4 s (CFL 0.5, T 0.12, err 5.9e-06) | 9714 f, 186.7 s (CFL 0.5, T 0.12, err 5.1e-06) | 6501 f, 105.5 s (CFL 0.5, T 0.12, err 5.2e-06) | 12974 f, 30.4 s (own h, T 5.18, err 8.8e-07) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2, CFL 2, T 0.478, 2.69e-03, 1307, 72.2 | 4.13e-08, 6213, 16.0 | 2.05e-02, 228, 4.6 | 0.21 | 4.50 |
| 1e-03 | F1, CFL 1, T 0.239, 1.11e-04, 886, 19.9 | 1.94e-08, 3111, 6.9 | 1.07e-02, 120, 2.7 | 0.28 | 2.88 |
| 1e-04 | F3adk2F1, CFL 0.5, T 0.120, 5.13e-06, 555, 30.4 | 9.38e-09, 1557, 3.6 | 5.55e-03, 63, 1.7 | 0.36 | 8.40 |
| 1e-05 | F3adk2F1, CFL 0.5, T 0.120, 5.13e-06, 555, 30.4 | 9.38e-09, 1557, 3.6 | 5.55e-03, 63, 1.7 | 0.36 | 8.40 |

## wave_rest_h1000

the same wave at rest, heat ratio 1000.  N = 128, dx = 1/128, kap0 = 3.818, heat ratio 1000, Mach 0, max(c+|u|) = 1.0132, h_RK3 = 6.9394e-06 (h_ac 6.9394e-03, h_heat 6.9394e-06).  Reference: hb = 1.7335e-06 = 0.2498 h_RK3, 4412416 base steps, e_ref at T(CFL 32) 1.70e-09.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 1.64e-03 |  | 2665 | 33.2 | 46.7 | 5.00 | 2.1 (7) | 0 | 0 | E1:14,S0_floor_passes:15,S0_rel1e-6:1 | H | 47276 / 0 / 0 / 0 |
| H | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 18: floor | - |  | 3883 | 30.3 | 45.6 | 3.22 | 3.4 (7) | 0 | 1 | E1:15,S0_floor_passes:2,FAIL_floor_gt_1e-3:1 | H | 37868 / 0 / 0 / 0 |
| H | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 6768 | 97.0 | 33.2 | 2.00 | 22.5 (25) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 9637 / 0 / 0 / 0 |
| H | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13434 | 97.0 | 59.8 | 1.00 | 46.0 (46) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10424 / 0 / 0 / 0 |
| H | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26786 | 117.0 | 142.5 | 1.00 | 56.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13482 / 0 / 0 / 0 |
| H | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53463 | 127.0 | 445.4 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 15224 / 0 / 0 / 0 |
| H | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: non-finite | - |  | 106874 | 204.0 | 854.6 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H | 30740 / 0 / 0 / 0 |
| H | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: non-finite | - |  | 213542 | 204.0 | 1548.6 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H | 32112 / 0 / 0 / 0 |
| H+nokept | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 3.12e-04 |  | 2599 | 31.0 | 24.2 | 4.63 | 2.1 (5) | 0 | 0 | E1:26,S0_rel1e-6:4 | H | 39763 / 0 / 0 / 0 |
| H+nokept | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 29: floor | - |  | 4115 | 26.8 | 43.0 | 3.48 | 2.6 (6) | 0 | 0 | E1:26,S0_floor_passes:2,FAIL_floor_gt_1e-3:1 | H | 49533 / 0 / 0 / 0 |
| H+nokept | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 6: floor | - |  | 7034 | 60.5 | 40.4 | 3.33 | 7.8 (25) | 0 | 4 | E1:5,FAIL_floor_gt_1e-3:1 | H | 31103 / 0 / 0 / 0 |
| H+nokept | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13434 | 97.0 | 53.4 | 1.00 | 46.0 (46) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10424 / 0 / 0 / 0 |
| H+nokept | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26786 | 117.0 | 99.1 | 1.00 | 56.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13482 / 0 / 0 / 0 |
| H+recompute | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 1.69e-03 |  | 4191 | 84.0 | 26.0 | 4.93 | 2.2 (7) | 0 | 0 | E1:12,S0_floor_passes:13,S0_rel1e-6:5 | H | 51218 / 0 / 0 / 0 |
| H+recompute | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 3: floor | - |  | 3475 | 45.7 | 9.0 | 3.00 | 3.4 (6) | 0 | 1 | E1:2,FAIL_floor_gt_1e-3:1 | H | 6305 / 0 / 0 / 0 |
| H+recompute | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 6956 | 285.0 | 20.7 | 3.00 | 22.0 (25) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 14584 / 0 / 0 / 0 |
| H+recompute | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13434 | 97.0 | 31.2 | 1.00 | 46.0 (46) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10424 / 0 / 0 / 0 |
| H+recompute | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26786 | 117.0 | 55.2 | 1.00 | 56.0 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13482 / 0 / 0 / 0 |
| H+cs | 0.25 | 277.78 | 1.928e-03 | 0.060 | failed at step 25: floor | - |  | 2629 | 38.4 | 40.5 | 5.52 | 2.3 (7) | 0 | 0 | E1:5,S0_floor_passes:15,S0_rel1e-6:4,FAIL_floor_gt_1e-3:1 | H | 44919 / 0 / 0 / 0 |
| H+cs | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 15: pass cap | - |  | 3931 | 39.5 | 76.9 | 4.47 | 3.2 (11) | 1 | 1 | E1:13,S0_rel1e-6:1,cap_hit:1 | H | 40841 / 0 / 0 / 0 |
| H+cs | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 6812 | 141.0 | 64.5 | 3.00 | 22.0 (29) | 0 | 2 | FAIL_floor_gt_1e-3:1 | H | 15101 / 0 / 0 / 0 |
| F1 | 0.25 | 277.78 | 1.928e-03 | 0.060 | failed at step 26: floor | - |  | 2317 | 24.9 | 57.7 | 4.58 | 1.5 (3) | 0 | 0 | E1:10,S0_floor_passes:15,FAIL_floor_gt_1e-3:1 | F1 | 25289 / 356 / 712 / 0 |
| F1 | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 19: floor | - |  | 3975 | 33.5 | 125.8 | 4.16 | 2.8 (6) | 0 | 0 | E1:16,S0_rel1e-6:2,FAIL_floor_gt_1e-3:1 | F1 | 39368 / 440 / 870 / 0 |
| F1 | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 12: floor | - |  | 7306 | 52.9 | 139.0 | 3.50 | 6.3 (9) | 0 | 9 | E1:11,FAIL_floor_gt_1e-3:1 | F1 | 54156 / 526 / 1066 / 0 |
| F1 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13468 | 131.0 | 107.6 | 2.00 | 31.0 (59) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 13255 / 124 / 282 / 0 |
| F1 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26804 | 135.0 | 222.6 | 1.00 | 65.0 (65) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 14329 / 130 / 646 / 0 |
| F1 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53469 | 133.0 | 398.5 | 1.00 | 64.0 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1 | 15123 / 128 / 1136 / 0 |
| F1 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: non-finite | - |  | 106874 | 204.0 | 691.5 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1 | 28889 / 200 / 2224 / 0 |
| F1 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: non-finite | - |  | 213542 | 204.0 | 2017.7 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1 | 31611 / 200 / 2622 / 0 |
| F2 | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 3.72e-04 |  | 2443 | 25.8 | 17.3 | 4.40 | 1.7 (4) | 0 | 0 | E1:13,S0_floor_passes:4,S0_rel1e-6:13 | F2(S0.001) | 30831 / 448 / 1344 / 0 |
| F2 | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 5: floor | - |  | 3463 | 25.0 | 14.5 | 3.00 | 2.8 (5) | 0 | 1 | E1:3,S0_rel1e-6:1,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 7833 / 84 / 248 / 0 |
| F2 | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 6: floor | - |  | 6890 | 36.5 | 33.0 | 3.50 | 3.9 (7) | 0 | 5 | E1:5,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 17468 / 164 / 494 / 0 |
| F2 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13448 | 111.0 | 48.1 | 1.00 | 53.0 (53) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 11952 / 106 / 376 / 0 |
| F2 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26806 | 137.0 | 85.1 | 1.00 | 66.0 (66) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 18518 / 132 / 750 / 0 |
| F2 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53483 | 147.0 | 170.8 | 1.00 | 71.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 23006 / 142 / 1170 / 0 |
| F2 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 106875 | 205.0 | 341.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 32691 / 200 / 1960 / 0 |
| F2 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 213543 | 205.0 | 684.3 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 36241 / 200 / 2608 / 0 |
| F3adk2F1 | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 2.92e-04 |  | 2247 | 19.2 | 23.0 | 3.53 | 1.4 (3) | 0 | 0 | E1:16,S0_rel1e-6:14 | F3ad[ad]-k2-F1(S0.001) | 40155 / 608 / 1198 / 304 |
| F3adk2F1 | 0.5 | 555.56 | 3.855e-03 | 0.120 | STABLE | 2.33e-03 |  | 3991 | 21.8 | 71.8 | 3.73 | 1.6 (6) | 0 | 2 | E1:25,S0_rel1e-6:5 | F3ad[ad]-k2-F1(S0.001) | 73064 / 736 / 1456 / 368 |
| F3adk2F1 | 1 | 1111.11 | 7.710e-03 | 0.239 | STABLE | 3.75e-03 |  | 7684 | 33.8 | 115.2 | 3.27 | 3.9 (9) | 0 | 9 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 150690 / 1512 / 3304 / 756 |
| F3adk2F1 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13452 | 115.0 | 57.7 | 1.00 | 55.0 (55) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 22840 / 220 / 570 / 110 |
| F3adk2F1 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26796 | 127.0 | 98.1 | 1.00 | 61.0 (61) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 25328 / 244 / 1348 / 122 |
| F3adk2F1 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53473 | 137.0 | 152.4 | 1.00 | 66.0 (66) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 29899 / 264 / 2466 / 132 |
| F3adk2F1 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 106875 | 205.0 | 364.2 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 53481 / 400 / 4312 / 200 |
| F3adk2F1 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 213543 | 205.0 | 1040.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 60768 / 400 / 4444 / 200 |
| F3adk2F2 | 0.25 | 277.78 | 1.928e-03 | 0.060 | STABLE | 3.29e-04 |  | 2235 | 18.8 | 76.6 | 3.43 | 1.4 (3) | 0 | 0 | E1:9,S0_rel1e-6:21 | F3ad[dop_ad]-k2-F2(S0.001) | 39022 / 596 / 1724 / 298 |
| F3adk2F2 | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 26: floor | - |  | 3821 | 18.6 | 124.1 | 3.19 | 1.6 (3) | 0 | 15 | E1:19,S0_floor_passes:6,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 53668 / 528 / 1572 / 264 |
| F3adk2F2 | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 3: floor | - |  | 6784 | 37.7 | 64.8 | 4.33 | 3.1 (6) | 0 | 4 | E1:2,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 16890 / 160 / 510 / 80 |
| F3adk2F2 | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13442 | 105.0 | 110.0 | 2.00 | 24.5 (29) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 21655 / 196 / 738 / 98 |
| F3adk2F2 | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26810 | 141.0 | 197.0 | 1.00 | 68.0 (68) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 34993 / 272 / 1606 / 136 |
| F3adk2F2 | 8 | 8888.89 | 6.168e-02 | 1.912 | failed at step 1: floor | - |  | 53485 | 149.0 | 364.0 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 46552 / 288 / 2374 / 144 |
| F3adk2F2 | 16 | 17777.78 | 1.234e-01 | 3.824 | failed at step 1: floor | - |  | 106875 | 205.0 | 677.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 59946 / 400 / 3754 / 200 |
| F3adk2F2 | 32 | 35555.56 | 2.467e-01 | 7.649 | failed at step 1: floor | - |  | 213543 | 205.0 | 987.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 65516 / 400 / 4694 / 200 |
| Hcg10+tc | 0.25 | 277.78 | 1.928e-03 | 0.060 | failed at step 2: floor | - |  | 1713 | 21.5 | 2.6 | 2.50 | 1.8 (3) | 0 | 0 | E1:1,FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 3465 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 555.56 | 3.855e-03 | 0.120 | failed at step 6: floor | - |  | 3517 | 29.8 | 10.3 | 3.67 | 1.8 (3) | 0 | 2 | E1:4,S0_floor_passes:1,FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 26158 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 1111.11 | 7.710e-03 | 0.239 | failed at step 1: floor | - |  | 6692 | 21.0 | 9.3 | 2.00 | 2.5 (4) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 3290 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 2222.22 | 1.542e-02 | 0.478 | failed at step 1: floor | - |  | 13392 | 55.0 | 18.8 | 4.00 | 4.5 (7) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 14045 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 4444.44 | 3.084e-02 | 0.956 | failed at step 1: floor | - |  | 26752 | 83.0 | 36.2 | 2.00 | 18.0 (27) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 30052 / 0 / 0 / 0 |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.060 | 9.12e-11 / 25836 / 32.72 | nonfinite at step 2 | ok, 9.15e-03 / 93 / 2960 / 0.65 | 3.98e-02 / 33 / 1434 / 0.38 | 8.42e-12 |
| 0.5 | 0.120 | 1.95e-10 / 51672 / 68.41 | nonfinite at step 2 | ok, 3.23e-02 / 93 / 3729 / 0.73 | 5.79e-02 / 63 / 2763 / 0.72 | 1.81e-11 |
| 1 | 0.239 | 3.53e-10 / 103344 / 130.42 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.01e-01 / 120 / 5573 / 1.40 | 3.30e-11 |
| 2 | 0.478 | 9.20e-10 / 206682 / 258.32 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.86e-01 / 228 / 11546 / 2.94 | 8.62e-11 |
| 4 | 0.956 | 1.87e-09 / 413352 / 510.88 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.43e-01 / 438 / 23223 / 5.71 | 1.75e-10 |
| 8 | 1.912 | 3.76e-09 / 826689 / 1024.85 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 5.78e-01 / 852 / 44053 / 10.13 | 3.50e-10 |
| 16 | 3.824 | 7.33e-09 / 1653357 / 2060.34 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.25e-01 / 1674 / 78651 / 17.26 | 6.87e-10 |
| 32 | 7.649 | 1.92e-08 / 3306693 / 4046.40 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 9.68e-01 / 3312 / 134473 / 28.87 | 1.70e-09 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | F2 | F3adk2F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|---|---|---|
| 1e-02 | 44598 f, 781.1 s (CFL 0.25, T 0.06, err 1.6e-03) | 43493 f, 405.3 s (CFL 0.25, T 0.06, err 3.1e-04) | 70135 f, 435.9 s (CFL 0.25, T 0.06, err 1.7e-03) | 40883 f, 288.8 s (CFL 0.25, T 0.06, err 3.7e-04) | 32147 f, 481.8 s (CFL 1, T 0.24, err 3.8e-03) | 37402 f, 1281.3 s (CFL 0.25, T 0.06, err 3.3e-04) | 432315 f, 529.0 s (own h, T 7.65, err 1.9e-08) | 1556 f, 10.8 s (CFL 0.25, T 0.06, err 9.2e-03) |
| 1e-03 | none | 43493 f, 405.3 s (CFL 0.25, T 0.06, err 3.1e-04) | none | 40883 f, 288.8 s (CFL 0.25, T 0.06, err 3.7e-04) | 37603 f, 384.9 s (CFL 0.25, T 0.06, err 2.9e-04) | 37402 f, 1281.3 s (CFL 0.25, T 0.06, err 3.3e-04) | 432315 f, 529.0 s (own h, T 7.65, err 1.9e-08) | none |
| 1e-04 | none | none | none | none | none | none | 432315 f, 529.0 s (own h, T 7.65, err 1.9e-08) | none |
| 1e-05 | none | none | none | none | none | none | 432315 f, 529.0 s (own h, T 7.65, err 1.9e-08) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F1, CFL 1, T 0.239, 3.75e-03, 7684, 115.2 | 3.53e-10, 103344, 130.4 | 1.01e-01, 120, 1.4 | 0.07 | 0.88 |
| 1e-03 | F3adk2F2, CFL 0.25, T 0.060, 3.29e-04, 2235, 76.6 | 9.12e-11, 25836, 32.7 | 3.98e-02, 33, 0.4 | 0.09 | 2.34 |
| 1e-04 | none | | | | |
| 1e-05 | none | | | | |

## spot_rest_h30

entropy (density) spot rho = 1 + 0.2 exp(-((x-0.5)/0.05)^2), p = 0.6, gas AT REST (u = 0), heat ratio 30 (E13 'spot' with the flow removed).  N = 128, dx = 1/128, kap0 = 0.1135, heat ratio 30, Mach 0, max(c+|u|) = 1.0000, h_RK3 = 2.3437e-04 (h_ac 7.0313e-03, h_heat 2.3437e-04).  Reference: hb = 5.7445e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 6.98e-09.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 658 | 20.2 | 10.4 | 3.20 | 1.8 (3) | 0 | 0 | E1:30 | H | 15546 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.95e-05 |  | 901 | 26.6 | 33.1 | 3.80 | 2.2 (4) | 0 | 0 | E1:30 | H | 28878 / 0 / 0 / 0 |
| H | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.19e-03 |  | 1466 | 42.1 | 34.3 | 4.07 | 3.9 (6) | 0 | 0 | E1:30 | H | 70693 / 0 / 0 / 0 |
| H | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 501 | 97.0 | 3.7 | 4.00 | 10.8 (18) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 8132 / 0 / 0 / 0 |
| H | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 898 | 95.0 | 4.5 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10977 / 0 / 0 / 0 |
| H | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1725 | 121.0 | 7.3 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 16216 / 0 / 0 / 0 |
| H | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3362 | 159.0 | 14.8 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 26606 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6544 | 140.0 | 18.7 | 1.00 | 68.0 (68) | 0 | 0 | nonfinite:1 | H | 26513 / 0 / 0 / 0 |
| H+nokept | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.14e-05 |  | 648 | 19.8 | 21.8 | 3.13 | 1.8 (3) | 0 | 0 | E1:30 | H | 14867 / 0 / 0 / 0 |
| H+nokept | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.96e-05 |  | 793 | 23.0 | 40.1 | 3.10 | 2.4 (4) | 0 | 0 | E1:30 | H | 24550 / 0 / 0 / 0 |
| H+nokept | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.19e-03 |  | 1176 | 32.4 | 48.4 | 3.03 | 4.0 (8) | 0 | 0 | E1:30 | H | 51525 / 0 / 0 / 0 |
| H+nokept | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.36e-02 |  | 4237 | 127.8 | 253.4 | 4.60 | 12.7 (31) | 0 | 33 | E1:30 | H | 260032 / 0 / 0 / 0 |
| H+nokept | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 898 | 95.0 | 11.9 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10977 / 0 / 0 / 0 |
| H+nokept | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1725 | 121.0 | 19.2 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 16216 / 0 / 0 / 0 |
| H+nokept | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3362 | 159.0 | 33.9 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 26606 / 0 / 0 / 0 |
| H+nokept | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6544 | 140.0 | 45.2 | 1.00 | 68.0 (68) | 0 | 0 | nonfinite:1 | H | 26513 / 0 / 0 / 0 |
| H+recompute | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 1030 | 32.6 | 4.6 | 3.20 | 1.8 (3) | 0 | 0 | E1:30 | H | 15544 / 0 / 0 / 0 |
| H+recompute | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.93e-05 |  | 1561 | 48.6 | 28.2 | 3.77 | 2.2 (4) | 0 | 0 | E1:30 | H | 28366 / 0 / 0 / 0 |
| H+recompute | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.18e-03 |  | 3000 | 93.2 | 57.4 | 4.17 | 4.0 (7) | 0 | 0 | E1:30 | H | 74349 / 0 / 0 / 0 |
| H+recompute | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 629 | 225.0 | 6.3 | 4.00 | 10.2 (18) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 7713 / 0 / 0 / 0 |
| H+recompute | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 898 | 95.0 | 8.8 | 1.00 | 45.0 (45) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 10977 / 0 / 0 / 0 |
| H+recompute | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1725 | 121.0 | 14.2 | 1.00 | 58.0 (58) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 16216 / 0 / 0 / 0 |
| H+recompute | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3362 | 159.0 | 30.6 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 26606 / 0 / 0 / 0 |
| H+recompute | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6544 | 140.0 | 43.7 | 1.00 | 68.0 (68) | 0 | 0 | nonfinite:1 | H | 26513 / 0 / 0 / 0 |
| H+cs | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.18e-03 |  | 1442 | 41.3 | 60.4 | 3.93 | 4.0 (7) | 0 | 0 | E1:30 | H | 69432 / 0 / 0 / 0 |
| H+cs | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 503 | 99.0 | 12.5 | 4.00 | 11.0 (19) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 8246 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 516 | 15.4 | 24.0 | 2.63 | 1.5 (2) | 0 | 0 | E1:30 | F1(S0.001) | 10597 / 244 / 438 / 0 |
| F1 | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 8.00e-05 |  | 643 | 18.0 | 28.5 | 2.93 | 1.7 (3) | 0 | 0 | E1:30 | F1(S0.001) | 16591 / 302 / 604 / 0 |
| F1 | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 2: floor | - |  | 242 | 19.5 | 3.3 | 2.50 | 2.4 (3) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F1(S0.001) | 1829 / 24 / 56 / 0 |
| F1 | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.37e-02 |  | 1885 | 49.4 | 169.8 | 3.87 | 5.1 (8) | 0 | 28 | E1:30 | F1(S0.001) | 109774 / 1188 / 4658 / 0 |
| F1 | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 886 | 83.0 | 33.1 | 1.00 | 39.0 (39) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 9788 / 78 / 522 / 0 |
| F1 | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1765 | 161.0 | 55.7 | 1.00 | 78.0 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 21013 / 156 / 2284 / 0 |
| F1 | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3399 | 196.0 | 118.8 | 1.00 | 96.0 (96) | 0 | 0 | nonfinite:1 | F1(S0.001) | 33996 / 192 / 5436 / 0 |
| F1 | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6594 | 190.0 | 155.6 | 1.00 | 93.0 (93) | 0 | 0 | nonfinite:1 | F1(S0.001) | 38072 / 186 / 8282 / 0 |
| F2 | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 526 | 15.8 | 3.8 | 2.63 | 1.6 (2) | 0 | 0 | E1:30 | F2(S0.001) | 10993 / 254 / 748 / 0 |
| F2 | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 8.00e-05 |  | 649 | 18.2 | 17.1 | 3.03 | 1.7 (3) | 0 | 0 | E1:30 | F2(S0.001) | 16660 / 302 / 906 / 0 |
| F2 | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 2: floor | - |  | 242 | 19.5 | 1.9 | 2.50 | 2.4 (3) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 1826 / 24 / 80 / 0 |
| F2 | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.36e-02 |  | 1607 | 40.1 | 59.4 | 3.90 | 3.9 (5) | 0 | 24 | E1:30 | F2(S0.001) | 84513 / 908 / 4476 / 0 |
| F2 | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 838 | 35.0 | 5.0 | 1.00 | 15.0 (15) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 3874 / 30 / 228 / 0 |
| F2 | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1751 | 147.0 | 19.2 | 1.00 | 71.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 19046 / 142 / 2124 / 0 |
| F2 | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3388 | 185.0 | 36.1 | 1.00 | 90.0 (90) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 30688 / 180 / 4816 / 0 |
| F2 | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6592 | 188.0 | 55.6 | 1.00 | 92.0 (92) | 0 | 0 | nonfinite:1 | F2(S0.001) | 38630 / 184 / 8374 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 504 | 15.0 | 6.5 | 2.77 | 1.3 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 18878 / 448 / 798 / 224 |
| F3adk2F1 | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.99e-05 |  | 625 | 17.4 | 19.9 | 3.00 | 1.6 (2) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 29612 / 560 / 1120 / 280 |
| F3adk2F1 | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 218 | 15.0 | 1.0 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 1206 / 16 / 32 / 8 |
| F3adk2F1 | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 423 | 19.0 | 2.0 | 2.00 | 3.0 (4) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2304 / 24 / 72 / 12 |
| F3adk2F1 | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 870 | 67.0 | 11.5 | 1.00 | 31.0 (31) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 15003 / 124 / 830 / 62 |
| F3adk2F1 | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1777 | 173.0 | 27.3 | 1.00 | 84.0 (84) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 39037 / 336 / 4860 / 168 |
| F3adk2F1 | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3405 | 202.0 | 29.8 | 1.00 | 99.0 (99) | 0 | 0 | nonfinite:1 | F3ad[ad]-k2-F1(S0.001) | 64549 / 396 / 11090 / 198 |
| F3adk2F1 | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: floor | - |  | 6601 | 197.0 | 35.7 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 74813 / 384 / 16826 / 192 |
| F3adk2F1+nokept | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 514 | 15.4 | 8.1 | 2.77 | 1.4 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 19415 / 468 / 842 / 234 |
| F3adk2F1+nokept | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.95e-05 |  | 657 | 18.4 | 20.3 | 3.10 | 1.6 (2) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 31224 / 612 / 1224 / 306 |
| F3adk2F1+nokept | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 218 | 15.0 | 1.1 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 1173 / 16 / 34 / 8 |
| F3adk2F1+nokept | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.36e-02 |  | 1705 | 43.4 | 109.7 | 3.63 | 4.7 (7) | 0 | 37 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 152715 / 2044 / 8086 / 1022 |
| F3adk2F1+nokept | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 870 | 67.0 | 15.6 | 1.00 | 31.0 (31) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 15003 / 124 / 830 / 62 |
| F3adk2F1+nokept | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1777 | 173.0 | 52.9 | 1.00 | 84.0 (84) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 39037 / 336 / 4860 / 168 |
| F3adk2F1+nokept | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3405 | 202.0 | 92.6 | 1.00 | 99.0 (99) | 0 | 0 | nonfinite:1 | F3ad[ad]-k2-F1(S0.001) | 64549 / 396 / 11090 / 198 |
| F3adk2F1+nokept | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: floor | - |  | 6601 | 197.0 | 130.3 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 74813 / 384 / 16826 / 192 |
| F3adk2F1+recompute | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 702 | 21.6 | 16.1 | 2.77 | 1.3 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 18877 / 448 / 798 / 224 |
| F3adk2F1+recompute | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.99e-05 |  | 865 | 25.4 | 38.0 | 3.00 | 1.6 (2) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 29616 / 560 / 1120 / 280 |
| F3adk2F1+recompute | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 220 | 17.0 | 1.9 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 1206 / 16 / 32 / 8 |
| F3adk2F1+recompute | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 427 | 23.0 | 4.1 | 2.00 | 3.0 (4) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2304 / 24 / 72 / 12 |
| F3adk2F1+recompute | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 870 | 67.0 | 16.2 | 1.00 | 31.0 (31) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 15003 / 124 / 830 / 62 |
| F3adk2F1+recompute | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1777 | 173.0 | 59.2 | 1.00 | 84.0 (84) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 39037 / 336 / 4860 / 168 |
| F3adk2F1+recompute | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3405 | 202.0 | 109.2 | 1.00 | 99.0 (99) | 0 | 0 | nonfinite:1 | F3ad[ad]-k2-F1(S0.001) | 64549 / 396 / 11090 / 198 |
| F3adk2F1+recompute | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: floor | - |  | 6601 | 197.0 | 122.5 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 74813 / 384 / 16826 / 192 |
| F3adk2F2 | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 504 | 15.0 | 22.0 | 2.77 | 1.3 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 18732 / 448 / 1330 / 224 |
| F3adk2F2 | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.99e-05 |  | 621 | 17.2 | 34.0 | 3.00 | 1.5 (2) | 0 | 3 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 28795 / 552 / 1656 / 276 |
| F3adk2F2 | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 218 | 15.0 | 1.8 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 1207 / 16 / 48 / 8 |
| F3adk2F2 | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.37e-02 |  | 1399 | 33.2 | 116.5 | 3.90 | 3.0 (5) | 0 | 29 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 127569 / 1400 / 6912 / 700 |
| F3adk2F2 | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 866 | 63.0 | 13.2 | 1.00 | 29.0 (29) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 13509 / 116 / 916 / 58 |
| F3adk2F2 | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1735 | 131.0 | 45.9 | 1.00 | 63.0 (63) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 32054 / 252 / 3772 / 126 |
| F3adk2F2 | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3380 | 177.0 | 90.0 | 1.00 | 86.0 (86) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 55591 / 344 / 9164 / 172 |
| F3adk2F2 | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: floor | - |  | 6589 | 185.0 | 118.9 | 1.00 | 90.0 (90) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 70762 / 360 / 15728 / 180 |
| F1S6+tc | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 2: floor | - |  | 252 | 24.5 | 2.4 | 2.50 | 2.4 (3) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 1831 / 24 / 116 / 0 |
| F1S6+tc | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.36e-02 |  | 2043 | 54.6 | 56.8 | 3.77 | 5.0 (8) | 0 | 25 | E1:30 | F1(S1e-06) | 104289 / 1126 / 8640 / 0 |
| F1S6+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 876 | 73.0 | 6.3 | 1.00 | 33.0 (33) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 8247 / 66 / 904 / 0 |
| F1S6+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1763 | 159.0 | 17.8 | 1.00 | 76.0 (76) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 20836 / 152 / 4386 / 0 |
| F2S6+tc | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 2: floor | - |  | 252 | 24.5 | 2.0 | 2.50 | 2.4 (3) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 1831 / 24 / 140 / 0 |
| F2S6+tc | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.37e-02 |  | 1833 | 47.6 | 54.9 | 3.80 | 4.0 (7) | 0 | 24 | E1:30 | F2(S1e-06) | 84788 / 912 / 7894 / 0 |
| F2S6+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 840 | 37.0 | 4.0 | 1.00 | 15.0 (15) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 3901 / 30 / 440 / 0 |
| F2S6+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1751 | 147.0 | 23.3 | 1.00 | 70.0 (70) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 18627 / 140 / 4036 / 0 |
| F3adk2F1S6+tc | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 222 | 19.0 | 2.1 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 1204 / 16 / 74 / 8 |
| F3adk2F1S6+tc | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 2: floor | - |  | 481 | 38.5 | 11.4 | 3.50 | 3.1 (5) | 0 | 4 | E1:1,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 8293 / 88 / 622 / 44 |
| F3adk2F1S6+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 864 | 61.0 | 16.3 | 1.00 | 27.0 (27) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 13228 / 108 / 1486 / 54 |
| F3adk2F1S6+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1767 | 163.0 | 34.5 | 1.00 | 78.0 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 37453 / 312 / 8958 / 156 |
| F3adk2F2S6+tc | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 222 | 19.0 | 0.3 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 1205 / 16 / 90 / 8 |
| F3adk2F2S6+tc | 2 | 66.67 | 1.562e-02 | 0.484 | STABLE | 1.36e-02 |  | 1639 | 41.2 | 167.8 | 3.93 | 3.0 (4) | 0 | 28 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 127450 / 1404 / 12290 / 702 |
| F3adk2F2S6+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 864 | 61.0 | 20.5 | 1.00 | 27.0 (27) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 12803 / 108 / 1600 / 54 |
| F3adk2F2S6+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1743 | 139.0 | 71.5 | 1.00 | 66.0 (66) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 33889 / 264 / 7564 / 132 |
| Hcg10+tc | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 852 | 26.6 | 9.9 | 3.20 | 1.8 (3) | 0 | 0 | E1:30 | H-exH(1e-10) | 48572 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.95e-05 |  | 1121 | 33.9 | 18.4 | 3.77 | 2.2 (4) | 0 | 0 | E1:30 | H-exH(1e-10) | 93608 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.14e-03 |  | 1666 | 48.8 | 42.6 | 4.03 | 3.8 (6) | 0 | 0 | E1:30 | H-exH(1e-10) | 231711 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 447 | 43.0 | 2.3 | 2.00 | 8.0 (13) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 10555 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 878 | 75.0 | 5.3 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 26455 / 0 / 0 / 0 |
| Hcg10+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1813 | 209.0 | 17.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 89369 / 0 / 0 / 0 |
| Hcg10+tc | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3409 | 206.0 | 22.8 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 103281 / 0 / 0 / 0 |
| Hcg10+tc | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6610 | 206.0 | 25.7 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 111324 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.14e-05 |  | 836 | 26.1 | 10.0 | 3.13 | 1.8 (3) | 0 | 0 | E1:30 | H-exH(1e-10) | 46874 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.97e-05 |  | 999 | 29.8 | 16.1 | 3.17 | 2.4 (4) | 0 | 0 | E1:30 | H-exH(1e-10) | 83455 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 1 | 33.33 | 7.812e-03 | 0.242 | STABLE | 1.19e-03 |  | 1364 | 38.7 | 35.1 | 3.07 | 4.0 (7) | 0 | 0 | E1:30 | H-exH(1e-10) | 182588 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 449 | 45.0 | 2.8 | 2.00 | 8.5 (14) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 11073 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 878 | 75.0 | 6.0 | 1.00 | 34.0 (34) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 26455 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1813 | 209.0 | 19.3 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 89369 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: non-finite | - |  | 3409 | 206.0 | 23.9 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 103281 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6610 | 206.0 | 26.9 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 111324 / 0 / 0 / 0 |
| F3adk2F1cg10+nokept+tc | 0.25 | 8.33 | 1.953e-03 | 0.061 | STABLE | 1.15e-05 |  | 680 | 20.9 | 11.5 | 2.77 | 1.4 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 62633 / 468 / 1404 / 234 |
| F3adk2F1cg10+nokept+tc | 0.5 | 16.67 | 3.906e-03 | 0.121 | STABLE | 7.95e-05 |  | 843 | 24.6 | 18.9 | 3.10 | 1.6 (2) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 109203 / 612 / 2126 / 306 |
| F3adk2F1cg10+nokept+tc | 1 | 33.33 | 7.812e-03 | 0.242 | failed at step 1: floor | - |  | 222 | 19.0 | 0.8 | 2.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 4086 / 16 / 74 / 8 |
| F3adk2F1cg10+nokept+tc | 2 | 66.67 | 1.562e-02 | 0.484 | failed at step 1: floor | - |  | 425 | 21.0 | 1.4 | 2.00 | 2.5 (4) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 6601 / 20 / 140 / 10 |
| F3adk2F1cg10+nokept+tc | 4 | 133.33 | 3.125e-02 | 0.969 | failed at step 1: floor | - |  | 828 | 25.0 | 4.0 | 1.00 | 9.0 (9) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 14098 / 36 / 498 / 18 |
| F3adk2F1cg10+nokept+tc | 8 | 266.67 | 6.250e-02 | 1.938 | failed at step 1: floor | - |  | 1685 | 81.0 | 14.0 | 1.00 | 36.0 (36) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 64128 / 144 / 4092 / 72 |
| F3adk2F1cg10+nokept+tc | 16 | 533.33 | 1.250e-01 | 3.875 | failed at step 1: floor | - |  | 3410 | 207.0 | 45.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 202398 / 400 / 18702 / 200 |
| F3adk2F1cg10+nokept+tc | 32 | 1066.67 | 2.500e-01 | 7.750 | failed at step 1: non-finite | - |  | 6610 | 206.0 | 55.2 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 225408 / 400 / 26330 / 200 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | H+cs | F1 | F2 | F3adk2F1 | F3adk2F1+nokept | F3adk2F1+recompute | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F2S6+tc | Hcg10+tc | Hcg10+nokept+tc | F3adk2F1cg10+nokept+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 6053 f, 141.8 s (CFL 1, T 0.24, err 1.2e-03) | 4856 f, 199.8 s (CFL 1, T 0.24, err 1.2e-03) | 12387 f, 237.1 s (CFL 1, T 0.24, err 1.2e-03) | 5954 f, 249.6 s (CFL 1, T 0.24, err 1.2e-03) | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5359 f, 141.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5161 f, 164.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 5426 f, 168.0 s (CFL 0.5, T 0.12, err 8.0e-05) | 7143 f, 313.5 s (CFL 0.5, T 0.12, err 8.0e-05) | 5128 f, 280.9 s (CFL 0.5, T 0.12, err 8.0e-05) | none | none | none | 6879 f, 175.9 s (CFL 1, T 0.24, err 1.1e-03) | 5632 f, 144.8 s (CFL 1, T 0.24, err 1.2e-03) | 6962 f, 156.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | 430 f, 9.8 s (own max, T 7.75, err 4.0e-03) |
| 1e-03 | 7441 f, 273.7 s (CFL 0.5, T 0.12, err 7.9e-05) | 6549 f, 331.0 s (CFL 0.5, T 0.12, err 8.0e-05) | 12891 f, 233.3 s (CFL 0.5, T 0.12, err 7.9e-05) | none | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5359 f, 141.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5161 f, 164.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 5426 f, 168.0 s (CFL 0.5, T 0.12, err 8.0e-05) | 7143 f, 313.5 s (CFL 0.5, T 0.12, err 8.0e-05) | 5128 f, 280.9 s (CFL 0.5, T 0.12, err 8.0e-05) | none | none | none | 9257 f, 151.6 s (CFL 0.5, T 0.12, err 7.9e-05) | 8250 f, 132.9 s (CFL 0.5, T 0.12, err 8.0e-05) | 6962 f, 156.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | 1536 f, 49.2 s (CFL 0.25, T 0.06, err 6.9e-04) |
| 1e-04 | 7441 f, 273.7 s (CFL 0.5, T 0.12, err 7.9e-05) | 6549 f, 331.0 s (CFL 0.5, T 0.12, err 8.0e-05) | 12891 f, 233.3 s (CFL 0.5, T 0.12, err 7.9e-05) | none | 5310 f, 235.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5359 f, 141.6 s (CFL 0.5, T 0.12, err 8.0e-05) | 5161 f, 164.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 5426 f, 168.0 s (CFL 0.5, T 0.12, err 8.0e-05) | 7143 f, 313.5 s (CFL 0.5, T 0.12, err 8.0e-05) | 5128 f, 280.9 s (CFL 0.5, T 0.12, err 8.0e-05) | none | none | none | 9257 f, 151.6 s (CFL 0.5, T 0.12, err 7.9e-05) | 8250 f, 132.9 s (CFL 0.5, T 0.12, err 8.0e-05) | 6962 f, 156.3 s (CFL 0.5, T 0.12, err 8.0e-05) | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | none |
| 1e-05 | none | none | none | none | none | none | none | none | none | none | none | none | none | none | none | none | 12804 f, 49.3 s (own h, T 7.75, err 8.0e-08) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | H+nokept, CFL 1, T 0.242, 1.19e-03, 1176, 48.4 | 8.35e-08, 3111, 12.3 | 2.39e-02, 126, 7.1 | 0.38 | 3.95 |
| 1e-03 | F3adk2F2, CFL 0.5, T 0.121, 7.99e-05, 621, 34.0 | 4.20e-08, 1557, 6.3 | 1.21e-02, 66, 3.4 | 0.40 | 5.42 |
| 1e-04 | F3adk2F2, CFL 0.5, T 0.121, 7.99e-05, 621, 34.0 | 4.20e-08, 1557, 6.3 | 1.21e-02, 66, 3.4 | 0.40 | 5.42 |
| 1e-05 | none | | | | |

## wave_m03_h0

the smooth wave carried by a uniform Mach-0.3 flow (u = 0.3; E18 'wave2m'), no heat.  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0.3, max(c+|u|) = 1.3132, h_RK3 = 5.3542e-03 (h_ac 5.3542e-03, h_heat inf).  Reference: hb = 1.8591e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.51e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 0.9 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.51e-06 |  | 439 | 14.4 | 0.7 | 2.00 | 2.1 (3) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 616 | 20.2 | 1.1 | 2.00 | 3.5 (5) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 2292 | 75.8 | 9.4 | 2.00 | 17.4 (31) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 8402 | 279.1 | 39.7 | 2.00 | 68.3 (96) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 18045 | 599.6 | 105.3 | 2.97 | 99.7 (100) | 30 | 21 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 16 | 17.78 | 9.519e-02 | 2.951 | failed at step 2: floor | - |  | 1529 | 709.5 | 8.6 | 3.50 | 100.0 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H | 32 | 35.56 | 1.904e-01 | 5.901 | failed at step 2: floor | - |  | 1637 | 709.5 | 9.0 | 3.50 | 100.0 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 0.2 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 445 | 14.6 | 0.2 | 2.00 | 2.1 (3) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 670 | 22.0 | 0.3 | 2.00 | 4.0 (6) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 2.00e-03 |  | 2398 | 79.4 | 1.5 | 2.00 | 18.3 (33) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept | 4 | 4.44 | 2.380e-02 | 0.738 | ok | 7.48e-02 |  | 13932 | 463.4 | 50.5 | 2.33 | 97.9 (100) | 29 | 10 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept | 8 | 8.89 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 817 | 761.0 | 2.5 | 4.00 | 93.8 (100) | 1 | 3 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept | 16 | 17.78 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 719 | 609.0 | 2.1 | 3.00 | 100.0 (100) | 1 | 2 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept | 32 | 35.56 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 827 | 609.0 | 2.1 | 3.00 | 100.0 (100) | 1 | 2 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+recompute | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 546 | 18.0 | 0.3 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.51e-06 |  | 559 | 18.4 | 0.3 | 2.00 | 2.1 (3) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 792 | 26.0 | 0.4 | 2.00 | 3.5 (5) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 2706 | 89.6 | 3.5 | 2.00 | 17.5 (31) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 13534 | 450.2 | 42.7 | 2.00 | 68.4 (94) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 36197 | 1204.7 | 139.9 | 3.00 | 99.7 (100) | 30 | 21 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+recompute | 16 | 17.78 | 9.519e-02 | 2.951 | failed at step 2: floor | - |  | 3129 | 1509.5 | 13.0 | 3.50 | 100.0 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+recompute | 32 | 35.56 | 1.904e-01 | 5.901 | failed at step 2: floor | - |  | 2635 | 1208.5 | 8.7 | 3.00 | 100.0 (100) | 2 | 2 | E1:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 546 | 18.0 | 0.6 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 565 | 18.6 | 0.7 | 2.00 | 2.1 (3) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 790 | 26.0 | 1.0 | 2.00 | 4.0 (6) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 2.00e-03 |  | 2518 | 83.4 | 3.5 | 2.00 | 18.3 (33) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 4 | 4.44 | 2.380e-02 | 0.738 | ok | 7.48e-02 |  | 13942 | 463.8 | 26.2 | 2.33 | 97.9 (100) | 29 | 10 | E1:30 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 8 | 8.89 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 819 | 763.0 | 1.5 | 4.00 | 93.8 (100) | 1 | 3 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 16 | 17.78 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 719 | 609.0 | 1.3 | 3.00 | 100.0 (100) | 1 | 2 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H+nokept+tc | 32 | 35.56 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 827 | 609.0 | 1.3 | 3.00 | 100.0 (100) | 1 | 2 | FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| F1 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 0.8 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 240 / 240 / 0 |
| F1 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 429 | 14.0 | 2.7 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 240 / 260 / 0 |
| F1 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 456 | 14.8 | 11.1 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 264 / 502 / 0 |
| F1 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 626 | 20.3 | 13.2 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 428 / 1192 / 0 |
| F1 | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 1342 | 43.8 | 65.3 | 2.00 | 9.4 (16) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 1132 / 8102 / 0 |
| F1 | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 3765 | 123.6 | 242.4 | 2.00 | 29.4 (40) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 3528 / 45604 / 0 |
| F1 | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 10453 | 344.8 | 1170.9 | 2.23 | 75.7 (100) | 30 | 7 | E1:30 | F1(S0.001) | 0 / 10148 / 185252 / 0 |
| F1 | 32 | 35.56 | 1.904e-01 | 5.901 | cell wall cap after step 25 | - |  | 11137 | 436.8 | 1541.0 | 3.12 | 68.7 (100) | 25 | 2 | E1:25 | F1(S0.001) | 0 / 10712 / 271504 / 0 |
| F2 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 306 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 360 / 0 |
| F2 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 309 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 360 / 0 |
| F2 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 312 | 10.0 | 0.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 370 / 0 |
| F2 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 402 | 12.8 | 3.9 | 2.00 | 1.7 (3) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 204 / 988 / 0 |
| F2 | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.41e-02 |  | 910 | 29.4 | 18.6 | 2.00 | 5.8 (12) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 700 / 6048 / 0 |
| F2 | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 1865 | 60.3 | 58.2 | 2.00 | 13.6 (27) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 1628 / 21994 / 0 |
| F2 | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 3401 | 109.7 | 170.0 | 2.20 | 23.5 (51) | 0 | 6 | E1:30 | F2(S0.001) | 0 / 3098 / 65780 / 0 |
| F2 | 32 | 35.56 | 1.904e-01 | 5.901 | ok | 9.99e-01 |  | 4883 | 155.5 | 313.3 | 2.10 | 35.5 (51) | 0 | 2 | E1:30 | F2(S0.001) | 0 / 4478 / 105476 / 0 |
| F3adk2F1 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 426 | 14.0 | 2.2 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 480 / 600 / 240 |
| F3adk2F1 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 429 | 14.0 | 6.0 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 480 / 648 / 240 |
| F3adk2F1 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 456 | 14.8 | 7.2 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 528 / 1094 / 264 |
| F3adk2F1 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 628 | 20.4 | 11.4 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 860 / 2792 / 430 |
| F3adk2F1 | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 1250 | 40.7 | 42.7 | 2.00 | 8.7 (14) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 2080 / 13792 / 1040 |
| F3adk2F1 | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 3677 | 120.7 | 254.1 | 2.00 | 28.7 (40) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 6880 / 86442 / 3440 |
| F3adk2F1 | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 10221 | 337.0 | 830.1 | 2.23 | 74.0 (100) | 30 | 7 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 19832 / 346834 / 9916 |
| F3adk2F1 | 32 | 35.56 | 1.904e-01 | 5.901 | ok | 1.00e+00 |  | 12759 | 418.0 | 1089.9 | 3.10 | 66.1 (100) | 30 | 3 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 24588 / 636476 / 12294 |
| F3adk2F2 | 0.25 | 0.28 | 1.487e-03 | 0.046 | STABLE | 2.23e-07 |  | 306 | 10.0 | 2.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 720 / 120 |
| F3adk2F2 | 0.5 | 0.56 | 2.975e-03 | 0.092 | STABLE | 1.50e-06 |  | 309 | 10.0 | 6.8 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 720 / 120 |
| F3adk2F2 | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 312 | 10.0 | 5.9 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 806 / 120 |
| F3adk2F2 | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 408 | 13.0 | 10.3 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 420 / 2228 / 210 |
| F3adk2F2 | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.41e-02 |  | 792 | 25.4 | 33.1 | 2.00 | 4.8 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 1164 / 10048 / 582 |
| F3adk2F2 | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 1825 | 59.0 | 126.7 | 2.00 | 13.2 (27) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 3176 / 41278 / 1588 |
| F3adk2F2 | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 3175 | 102.2 | 294.6 | 2.20 | 21.8 (49) | 0 | 6 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 5744 / 117798 / 2872 |
| F3adk2F2 | 32 | 35.56 | 1.904e-01 | 5.901 | ok | 9.99e-01 |  | 4309 | 136.4 | 449.6 | 2.10 | 31.0 (67) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 7808 / 200220 / 3904 |
| F1S6+tc | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 576 | 18.8 | 2.0 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F1(S1e-06) | 0 / 264 / 848 / 0 |
| F1S6+tc | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 748 | 24.4 | 3.4 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F1(S1e-06) | 0 / 430 / 2548 / 0 |
| F1S6+tc | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 1372 | 44.8 | 11.2 | 2.00 | 8.7 (14) | 0 | 0 | E1:30 | F1(S1e-06) | 0 / 1042 / 13156 / 0 |
| F1S6+tc | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 3777 | 124.0 | 63.2 | 2.00 | 28.5 (39) | 0 | 0 | E1:30 | F1(S1e-06) | 0 / 3420 / 85782 / 0 |
| F1S6+tc | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 10275 | 338.8 | 243.7 | 2.23 | 73.9 (100) | 30 | 7 | E1:30 | F1(S1e-06) | 0 / 9896 / 350796 / 0 |
| F2S6+tc | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 432 | 14.0 | 3.0 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S1e-06) | 0 / 120 / 640 / 0 |
| F2S6+tc | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 528 | 17.0 | 4.4 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F2(S1e-06) | 0 / 210 / 1850 / 0 |
| F2S6+tc | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.41e-02 |  | 910 | 29.4 | 27.1 | 2.00 | 4.8 (10) | 0 | 0 | E1:30 | F2(S1e-06) | 0 / 580 / 8928 / 0 |
| F2S6+tc | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 1937 | 62.7 | 113.5 | 2.00 | 13.2 (27) | 0 | 0 | E1:30 | F2(S1e-06) | 0 / 1580 / 40090 / 0 |
| F2S6+tc | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 3297 | 106.2 | 323.0 | 2.20 | 21.7 (49) | 0 | 6 | E1:30 | F2(S1e-06) | 0 / 2862 / 129176 / 0 |
| F3adk2F1S6+tc | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.02e-05 |  | 576 | 18.8 | 4.7 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 0 / 528 / 2056 / 264 |
| F3adk2F1S6+tc | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 748 | 24.4 | 11.9 | 2.00 | 3.6 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 0 / 860 / 5852 / 430 |
| F3adk2F1S6+tc | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.42e-02 |  | 1374 | 44.8 | 39.3 | 2.00 | 8.7 (14) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 0 / 2088 / 27540 / 1044 |
| F3adk2F1S6+tc | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 3781 | 124.2 | 222.9 | 2.00 | 28.5 (40) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 0 / 6848 / 170400 / 3424 |
| F3adk2F1S6+tc | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 10267 | 338.6 | 926.9 | 2.23 | 73.8 (100) | 29 | 7 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 0 / 19772 / 728866 / 9886 |
| F3adk2F2S6+tc | 1 | 1.11 | 5.949e-03 | 0.184 | STABLE | 5.01e-05 |  | 432 | 14.0 | 1.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 0 / 240 / 1492 / 120 |
| F3adk2F2S6+tc | 2 | 2.22 | 1.190e-02 | 0.369 | STABLE | 1.99e-03 |  | 528 | 17.0 | 27.5 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 0 / 420 / 4120 / 210 |
| F3adk2F2S6+tc | 4 | 4.44 | 2.380e-02 | 0.738 | STABLE | 7.41e-02 |  | 902 | 29.1 | 122.4 | 2.00 | 4.8 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 0 / 1144 / 17846 / 572 |
| F3adk2F2S6+tc | 8 | 8.89 | 4.759e-02 | 1.475 | ok | 9.24e-01 |  | 1939 | 62.8 | 496.2 | 2.00 | 13.2 (27) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 0 / 3164 / 80264 / 1582 |
| F3adk2F2S6+tc | 16 | 17.78 | 9.519e-02 | 2.951 | ok | 1.00e+00 |  | 3307 | 106.6 | 808.1 | 2.20 | 21.8 (50) | 0 | 6 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 0 / 5744 / 261040 / 2872 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | H+nokept+tc | F1 | F2 | F3adk2F1 | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F1S6+tc | F3adk2F2S6+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 3633 f, 1.9 s (CFL 1, T 0.18, err 5.0e-05) | 4295 f, 2.4 s (CFL 1, T 0.18, err 5.0e-05) | 4284 f, 5.3 s (CFL 1, T 0.18, err 5.0e-05) | 1697 f, 35.7 s (CFL 2, T 0.37, err 2.0e-03) | 1090 f, 10.5 s (CFL 2, T 0.37, err 2.0e-03) | 1703 f, 30.9 s (CFL 2, T 0.37, err 2.0e-03) | 1106 f, 27.9 s (CFL 2, T 0.37, err 2.0e-03) | 2028 f, 9.3 s (CFL 2, T 0.37, err 2.0e-03) | 1432 f, 11.9 s (CFL 2, T 0.37, err 2.0e-03) | 2028 f, 32.4 s (CFL 2, T 0.37, err 2.0e-03) | 1432 f, 74.4 s (CFL 2, T 0.37, err 2.0e-03) | 504 f, 1.7 s (CFL 1, T 0.18, err 1.9e-03) | 606 f, 2.3 s (own max, T 0.74, err 8.2e-03) |
| 1e-03 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 3633 f, 1.9 s (CFL 1, T 0.18, err 5.0e-05) | 4295 f, 2.4 s (CFL 1, T 0.18, err 5.0e-05) | 4284 f, 5.3 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 60.1 s (CFL 1, T 0.18, err 5.0e-05) | 1692 f, 3.5 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 39.0 s (CFL 1, T 0.18, err 5.0e-05) | 1692 f, 32.1 s (CFL 1, T 0.18, err 5.0e-05) | 3123 f, 10.7 s (CFL 1, T 0.18, err 5.0e-05) | 2342 f, 16.0 s (CFL 1, T 0.18, err 5.0e-05) | 3123 f, 25.4 s (CFL 1, T 0.18, err 5.0e-05) | 2342 f, 7.1 s (CFL 1, T 0.18, err 5.0e-05) | 672 f, 5.3 s (own h, T 0.03, err 2.1e-04) | 672 f, 3.8 s (own max, T 0.03, err 2.1e-04) |
| 1e-04 | 3340 f, 6.0 s (CFL 1, T 0.18, err 5.0e-05) | 3633 f, 1.9 s (CFL 1, T 0.18, err 5.0e-05) | 4295 f, 2.4 s (CFL 1, T 0.18, err 5.0e-05) | 4284 f, 5.3 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 60.1 s (CFL 1, T 0.18, err 5.0e-05) | 1692 f, 3.5 s (CFL 1, T 0.18, err 5.0e-05) | 2473 f, 39.0 s (CFL 1, T 0.18, err 5.0e-05) | 1692 f, 32.1 s (CFL 1, T 0.18, err 5.0e-05) | 3123 f, 10.7 s (CFL 1, T 0.18, err 5.0e-05) | 2342 f, 16.0 s (CFL 1, T 0.18, err 5.0e-05) | 3123 f, 25.4 s (CFL 1, T 0.18, err 5.0e-05) | 2342 f, 7.1 s (CFL 1, T 0.18, err 5.0e-05) | 2017 f, 8.5 s (CFL 0.25, T 0.05, err 7.3e-06) | 2017 f, 12.9 s (CFL 0.25, T 0.05, err 7.3e-06) |
| 1e-05 | 4761 f, 8.0 s (CFL 0.5, T 0.09, err 1.5e-06) | 4826 f, 2.5 s (CFL 0.5, T 0.09, err 1.5e-06) | 6062 f, 3.1 s (CFL 0.5, T 0.09, err 1.5e-06) | 6127 f, 7.8 s (CFL 0.5, T 0.09, err 1.5e-06) | 4652 f, 28.8 s (CFL 0.5, T 0.09, err 1.5e-06) | 3351 f, 6.8 s (CFL 0.5, T 0.09, err 1.5e-06) | 4652 f, 65.1 s (CFL 0.5, T 0.09, err 1.5e-06) | 3351 f, 73.4 s (CFL 0.5, T 0.09, err 1.5e-06) | none | none | none | none | 2017 f, 8.5 s (CFL 0.25, T 0.05, err 7.3e-06) | 2017 f, 12.9 s (CFL 0.25, T 0.05, err 7.3e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F2, CFL 2, T 0.369, 1.99e-03, 402, 3.9 | 2.98e-03, 228, 1.8 | 2.98e-03, 237, 0.8 | 1.76 | 2.12 |
| 1e-03 | F2, CFL 1, T 0.184, 5.01e-05, 312, 0.6 | 1.33e-03, 120, 1.0 | 1.33e-03, 126, 0.5 | 2.60 | 0.67 |
| 1e-04 | F2, CFL 1, T 0.184, 5.01e-05, 312, 0.6 | 1.33e-03, 120, 1.0 | 1.33e-03, 126, 0.5 | 2.60 | 0.67 |
| 1e-05 | F2, CFL 0.5, T 0.092, 1.50e-06, 309, 0.6 | 6.18e-04, 63, 0.5 | 6.18e-04, 66, 0.2 | 4.90 | 1.21 |

## wave_m03_h30

the Mach-0.3 flowing wave with heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1485, heat ratio 30, Mach 0.3, max(c+|u|) = 1.3132, h_RK3 = 1.7847e-04 (h_ac 5.3542e-03, h_heat 1.7847e-04).  Reference: hb = 4.3743e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 4.70e-08.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.73e-07 |  | 612 | 18.6 | 23.0 | 2.57 | 2.2 (3) | 0 | 0 | E1:19,S0_rel1e-6:11 | H | 12531 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.02e-06 |  | 773 | 22.3 | 52.5 | 2.23 | 3.5 (5) | 0 | 0 | E1:30 | H | 24338 / 0 / 0 / 0 |
| H | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.04e-05 |  | 1534 | 44.4 | 57.7 | 2.90 | 6.3 (10) | 0 | 0 | E1:30 | H | 73758 / 0 / 0 / 0 |
| H | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.93e-04 |  | 3827 | 114.1 | 148.6 | 2.87 | 18.5 (32) | 0 | 6 | E1:30 | H | 262182 / 0 / 0 / 0 |
| H | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 970 | 167.0 | 25.7 | 2.00 | 40.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13621 / 0 / 0 / 0 |
| H | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1753 | 149.0 | 21.1 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 12495 / 0 / 0 / 0 |
| H | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3400 | 197.0 | 34.6 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20016 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 49.7 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 18494 / 0 / 0 / 0 |
| H+nokept | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.71e-07 |  | 612 | 18.6 | 1.8 | 2.57 | 2.2 (3) | 0 | 0 | E1:19,S0_rel1e-6:11 | H | 12403 / 0 / 0 / 0 |
| H+nokept | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.99e-06 |  | 811 | 23.6 | 9.3 | 2.37 | 3.5 (5) | 0 | 0 | E1:30 | H | 25303 / 0 / 0 / 0 |
| H+nokept | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 1490 | 42.9 | 61.9 | 2.90 | 6.0 (10) | 0 | 0 | E1:30 | H | 67455 / 0 / 0 / 0 |
| H+nokept | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.86e-04 |  | 3557 | 105.1 | 177.3 | 2.87 | 17.0 (29) | 0 | 5 | E1:30 | H | 227716 / 0 / 0 / 0 |
| H+nokept | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1232 | 429.0 | 24.8 | 3.00 | 70.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 34526 / 0 / 0 / 0 |
| H+nokept | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1753 | 149.0 | 15.1 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 12495 / 0 / 0 / 0 |
| H+nokept | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3400 | 197.0 | 28.0 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20016 / 0 / 0 / 0 |
| H+nokept | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 37.4 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 18494 / 0 / 0 / 0 |
| H+recompute | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.79e-07 |  | 852 | 26.6 | 2.0 | 2.53 | 2.2 (3) | 0 | 0 | E1:18,S0_rel1e-6:12 | H | 12258 / 0 / 0 / 0 |
| H+recompute | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.00e-06 |  | 1001 | 29.9 | 19.3 | 2.17 | 3.5 (5) | 0 | 0 | E1:30 | H | 23375 / 0 / 0 / 0 |
| H+recompute | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 2486 | 76.1 | 53.1 | 2.90 | 6.3 (10) | 0 | 0 | E1:30 | H | 73885 / 0 / 0 / 0 |
| H+recompute | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.91e-04 |  | 6673 | 209.0 | 199.2 | 2.90 | 19.1 (33) | 0 | 10 | E1:30 | H | 272589 / 0 / 0 / 0 |
| H+recompute | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1112 | 309.0 | 8.6 | 2.00 | 40.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13624 / 0 / 0 / 0 |
| H+recompute | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1753 | 149.0 | 9.8 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 12495 / 0 / 0 / 0 |
| H+recompute | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3400 | 197.0 | 20.5 | 1.00 | 96.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20016 / 0 / 0 / 0 |
| H+recompute | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 25.2 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 18494 / 0 / 0 / 0 |
| H+cs | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.96e-04 |  | 3987 | 119.4 | 242.8 | 2.93 | 19.0 (30) | 0 | 7 | E1:30 | H | 274993 / 0 / 0 / 0 |
| H+cs | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 968 | 165.0 | 12.5 | 2.00 | 39.5 (70) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13411 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 2.04e-07 |  | 484 | 14.4 | 1.7 | 2.03 | 2.0 (3) | 0 | 0 | E1:3,S0_rel1e-6:27 | F1(S0.001) | 8345 / 248 / 248 / 0 |
| F1 | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.99e-06 |  | 735 | 21.0 | 58.1 | 2.13 | 3.5 (5) | 0 | 0 | E1:30 | F1(S0.001) | 22066 / 442 / 612 / 0 |
| F1 | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.05e-05 |  | 1322 | 37.3 | 128.8 | 2.10 | 7.4 (11) | 0 | 0 | E1:30 | F1(S0.001) | 60765 / 932 / 1790 / 0 |
| F1 | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 1.01e-03 |  | 5249 | 161.5 | 643.1 | 2.73 | 28.2 (53) | 0 | 0 | E1:29,S0_floor_passes:1 | F1(S0.001) | 383557 / 4620 / 11486 / 0 |
| F1 | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1000 | 197.0 | 22.5 | 2.00 | 47.5 (56) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 17020 / 190 / 574 / 0 |
| F1 | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1797 | 193.0 | 25.0 | 2.00 | 46.5 (64) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 16899 / 186 / 1006 / 0 |
| F1 | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3382 | 179.0 | 77.6 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 17874 / 174 / 1440 / 0 |
| F1 | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6595 | 191.0 | 86.4 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 17833 / 186 / 1780 / 0 |
| F2 | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.62e-07 |  | 474 | 14.0 | 1.8 | 2.00 | 2.0 (2) | 0 | 0 | E1:25,S0_rel1e-6:5 | F2(S0.001) | 8283 / 240 / 720 / 0 |
| F2 | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.96e-06 |  | 657 | 18.4 | 14.7 | 2.13 | 2.8 (3) | 0 | 0 | E1:30 | F2(S0.001) | 18193 / 364 / 1104 / 0 |
| F2 | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.00e-05 |  | 908 | 23.5 | 28.6 | 2.00 | 4.4 (6) | 0 | 0 | E1:30 | F2(S0.001) | 31244 / 524 / 2210 / 0 |
| F2 | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.85e-04 |  | 1687 | 42.8 | 62.7 | 2.03 | 9.0 (14) | 0 | 1 | E1:30 | F2(S0.001) | 80764 / 1100 / 5912 / 0 |
| F2 | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 960 | 157.0 | 12.0 | 2.00 | 37.5 (68) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 11908 / 150 / 994 / 0 |
| F2 | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1761 | 157.0 | 15.1 | 1.00 | 76.0 (76) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 12875 / 152 / 1848 / 0 |
| F2 | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3404 | 201.0 | 27.5 | 1.00 | 98.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 20384 / 196 / 3514 / 0 |
| F2 | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6593 | 189.0 | 39.2 | 1.00 | 92.0 (92) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 17121 / 184 / 4540 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.61e-07 |  | 474 | 14.0 | 4.4 | 2.00 | 2.0 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 16080 / 480 / 480 / 240 |
| F3adk2F1 | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.97e-06 |  | 577 | 15.8 | 20.0 | 2.00 | 2.4 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 28593 / 584 / 830 / 292 |
| F3adk2F1 | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.04e-05 |  | 1008 | 26.8 | 44.7 | 2.23 | 4.6 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 74966 / 1220 / 2374 / 610 |
| F3adk2F1 | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.58e-04 |  | 4215 | 127.0 | 322.4 | 2.37 | 25.4 (49) | 0 | 2 | E1:29,S0_floor_passes:1 | F3ad[ad]-k2-F1(S0.001) | 569370 / 7216 / 19374 / 3608 |
| F3adk2F1 | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 986 | 183.0 | 19.8 | 2.00 | 44.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 29595 / 352 / 1028 / 176 |
| F3adk2F1 | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1797 | 193.0 | 21.3 | 2.00 | 46.5 (72) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 33653 / 372 / 2058 / 186 |
| F3adk2F1 | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3382 | 179.0 | 40.0 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 35043 / 348 / 2828 / 174 |
| F3adk2F1 | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6593 | 189.0 | 49.7 | 1.00 | 92.0 (92) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 34861 / 368 / 3548 / 184 |
| F3adk2F1+nokept | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.61e-07 |  | 474 | 14.0 | 6.4 | 2.00 | 2.0 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 15815 / 480 / 480 / 240 |
| F3adk2F1+nokept | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.97e-06 |  | 575 | 15.7 | 20.4 | 2.00 | 2.4 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 27616 / 580 / 800 / 290 |
| F3adk2F1+nokept | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 978 | 25.8 | 65.1 | 2.13 | 4.6 (6) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 70674 / 1172 / 2294 / 586 |
| F3adk2F1+nokept | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.85e-04 |  | 4189 | 126.2 | 549.3 | 2.20 | 27.2 (54) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 545603 / 7184 / 20606 / 3592 |
| F3adk2F1+nokept | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1114 | 311.0 | 30.8 | 2.00 | 76.0 (90) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 53302 / 608 / 1884 / 304 |
| F3adk2F1+nokept | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1949 | 345.0 | 50.1 | 2.00 | 84.5 (97) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 61771 / 676 / 3820 / 338 |
| F3adk2F1+nokept | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3382 | 179.0 | 43.6 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 35043 / 348 / 2828 / 174 |
| F3adk2F1+nokept | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6593 | 189.0 | 59.9 | 1.00 | 92.0 (92) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 34861 / 368 / 3548 / 184 |
| F3adk2F1+recompute | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.61e-07 |  | 594 | 18.0 | 12.5 | 2.00 | 2.0 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S0.001) | 16059 / 480 / 480 / 240 |
| F3adk2F1+recompute | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.00e-06 |  | 845 | 24.7 | 41.8 | 2.27 | 2.5 (4) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 32990 / 676 / 940 / 338 |
| F3adk2F1+recompute | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.04e-05 |  | 1306 | 36.8 | 87.5 | 2.17 | 4.5 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 71137 / 1160 / 2252 / 580 |
| F3adk2F1+recompute | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.71e-04 |  | 5963 | 185.3 | 653.7 | 2.23 | 26.0 (48) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 551322 / 6968 / 18496 / 3484 |
| F3adk2F1+recompute | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1114 | 311.0 | 44.6 | 2.00 | 45.0 (62) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 30233 / 360 / 1062 / 180 |
| F3adk2F1+recompute | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1939 | 335.0 | 67.1 | 2.00 | 46.0 (72) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 33131 / 368 / 2020 / 184 |
| F3adk2F1+recompute | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3382 | 179.0 | 84.0 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 35043 / 348 / 2828 / 174 |
| F3adk2F1+recompute | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6593 | 189.0 | 109.8 | 1.00 | 92.0 (92) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 34861 / 368 / 3548 / 184 |
| F3adk2F2 | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.61e-07 |  | 406 | 11.8 | 16.8 | 2.00 | 1.4 (2) | 0 | 0 | E1:25,S0_rel1e-6:5 | F3ad[dop_ad]-k2-F2(S0.001) | 12087 / 344 / 1032 / 172 |
| F3adk2F2 | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.00e-06 |  | 521 | 13.9 | 29.3 | 2.03 | 1.9 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 22979 / 468 / 1418 / 234 |
| F3adk2F2 | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.01e-05 |  | 750 | 18.2 | 45.3 | 2.00 | 3.0 (4) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 43641 / 732 / 2992 / 366 |
| F3adk2F2 | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.85e-04 |  | 1285 | 29.4 | 93.2 | 2.00 | 5.8 (8) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 99459 / 1400 / 7502 / 700 |
| F3adk2F2 | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 954 | 151.0 | 24.5 | 2.00 | 36.0 (61) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 21919 / 288 / 2126 / 144 |
| F3adk2F2 | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1753 | 149.0 | 29.4 | 1.00 | 72.0 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 22793 / 288 / 3738 / 144 |
| F3adk2F2 | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3394 | 191.0 | 54.2 | 1.00 | 93.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 35533 / 372 / 6990 / 186 |
| F3adk2F2 | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6589 | 185.0 | 71.4 | 1.00 | 90.0 (90) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 30356 / 360 / 9910 / 180 |
| F1S6+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.04e-05 |  | 1676 | 49.1 | 41.7 | 2.60 | 7.0 (11) | 0 | 0 | E1:30 | F1(S1e-06) | 71768 / 1098 / 4312 / 0 |
| F1S6+tc | 2 | 66.67 | 1.190e-02 | 0.369 | ok | 9.46e-04 |  | 5509 | 170.2 | 221.9 | 2.67 | 29.5 (100) | 2 | 1 | E1:29,S0_floor_passes:1 | F1(S1e-06) | 390169 / 4718 / 24758 / 0 |
| F1S6+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1134 | 331.0 | 19.0 | 3.00 | 53.0 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 28035 / 318 / 2760 / 0 |
| F1S6+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1933 | 329.0 | 22.6 | 2.00 | 79.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 29465 / 318 / 4862 / 0 |
| F2S6+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 1128 | 30.8 | 45.7 | 2.50 | 3.8 (5) | 0 | 0 | E1:30 | F2(S1e-06) | 34227 / 564 / 4304 / 0 |
| F2S6+tc | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.85e-04 |  | 1493 | 36.3 | 70.7 | 2.00 | 6.6 (7) | 0 | 0 | E1:30 | F2(S1e-06) | 60384 / 788 / 8344 / 0 |
| F2S6+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 3: floor | - |  | 1230 | 142.3 | 33.0 | 3.00 | 21.3 (27) | 0 | 4 | E1:2,FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 31416 / 384 / 6306 / 0 |
| F2S6+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1781 | 177.0 | 21.0 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 14716 / 170 / 4900 / 0 |
| F3adk2F1S6+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.02e-05 |  | 1042 | 28.0 | 43.3 | 2.00 | 4.5 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 65569 / 1076 / 4220 / 538 |
| F3adk2F1S6+tc | 2 | 66.67 | 1.190e-02 | 0.369 | ok | 9.90e-04 |  | 4467 | 135.4 | 264.3 | 2.40 | 25.8 (100) | 1 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 581525 / 7416 / 39416 / 3708 |
| F3adk2F1S6+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1148 | 345.0 | 32.8 | 2.00 | 83.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 58057 / 668 / 6062 / 334 |
| F3adk2F1S6+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1959 | 355.0 | 48.2 | 2.00 | 85.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 69471 / 684 / 10976 / 342 |
| F3adk2F2S6+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 866 | 22.1 | 61.6 | 2.00 | 3.0 (4) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 42763 / 724 / 5210 / 362 |
| F3adk2F2S6+tc | 2 | 66.67 | 1.190e-02 | 0.369 | STABLE | 9.84e-04 |  | 1313 | 30.3 | 142.3 | 2.07 | 4.8 (6) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 88320 / 1200 / 12040 / 600 |
| F3adk2F2S6+tc | 4 | 133.33 | 2.380e-02 | 0.738 | STABLE | 8.98e-03 |  | 2796 | 66.4 | 443.1 | 2.33 | 11.8 (15) | 0 | 10 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 264184 / 3304 / 55038 / 1652 |
| F3adk2F2S6+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1775 | 171.0 | 97.2 | 1.00 | 82.0 (82) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 26873 / 328 / 9012 / 164 |
| Hcg10+tc | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.78e-07 |  | 724 | 22.4 | 6.9 | 2.53 | 2.0 (3) | 0 | 0 | E1:18,S0_rel1e-6:12 | H-exH(1e-10) | 30746 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 3.00e-06 |  | 997 | 29.8 | 13.0 | 2.73 | 3.1 (5) | 0 | 0 | E1:30 | H-exH(1e-10) | 69580 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.17e-05 |  | 1690 | 49.6 | 33.5 | 3.00 | 5.9 (9) | 0 | 0 | E1:30 | H-exH(1e-10) | 191041 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 66.67 | 1.190e-02 | 0.369 | failed at step 1: floor | - |  | 467 | 63.0 | 2.1 | 2.00 | 13.0 (20) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 10414 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1086 | 283.0 | 12.2 | 2.00 | 68.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 70849 / 0 / 0 / 0 |
| Hcg10+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1729 | 125.0 | 7.6 | 1.00 | 59.0 (59) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 32122 / 0 / 0 / 0 |
| Hcg10+tc | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3410 | 207.0 | 17.0 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 67485 / 0 / 0 / 0 |
| Hcg10+tc | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6611 | 207.0 | 19.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 71107 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.77e-07 |  | 724 | 22.4 | 7.3 | 2.53 | 2.0 (3) | 0 | 0 | E1:18,S0_rel1e-6:12 | H-exH(1e-10) | 30749 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.99e-06 |  | 999 | 29.8 | 14.7 | 2.73 | 3.1 (5) | 0 | 0 | E1:30 | H-exH(1e-10) | 70122 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.03e-05 |  | 1680 | 49.2 | 35.7 | 3.00 | 5.9 (10) | 0 | 0 | E1:30 | H-exH(1e-10) | 191353 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 2 | 66.67 | 1.190e-02 | 0.369 | failed at step 1: floor | - |  | 479 | 75.0 | 2.7 | 2.00 | 16.0 (26) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 12945 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1086 | 283.0 | 11.8 | 2.00 | 68.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 68121 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 1729 | 125.0 | 7.8 | 1.00 | 59.0 (59) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 32122 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3410 | 207.0 | 14.6 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 67485 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6611 | 207.0 | 19.0 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 71107 / 0 / 0 / 0 |
| F3adk2F1cg10+nokept+tc | 0.25 | 8.33 | 1.487e-03 | 0.046 | STABLE | 1.61e-07 |  | 594 | 18.0 | 11.0 | 2.00 | 2.0 (2) | 0 | 0 | E1:29,S0_rel1e-6:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 48316 / 480 / 960 / 240 |
| F3adk2F1cg10+nokept+tc | 0.5 | 16.67 | 2.975e-03 | 0.092 | STABLE | 2.97e-06 |  | 693 | 19.6 | 16.9 | 2.00 | 2.4 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 75717 / 576 / 1474 / 288 |
| F3adk2F1cg10+nokept+tc | 1 | 33.33 | 5.949e-03 | 0.184 | STABLE | 6.02e-05 |  | 1042 | 28.0 | 39.2 | 2.00 | 4.5 (5) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 185631 / 1076 / 4228 / 538 |
| F3adk2F1cg10+nokept+tc | 2 | 66.67 | 1.190e-02 | 0.369 | ok | 9.86e-04 |  | 5769 | 178.8 | 411.0 | 2.73 | 30.2 (100) | 2 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 2180134 / 9916 / 56490 / 4958 |
| F3adk2F1cg10+nokept+tc | 4 | 133.33 | 2.380e-02 | 0.738 | failed at step 1: floor | - |  | 1116 | 313.0 | 27.5 | 2.00 | 75.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 146411 / 604 / 5026 / 302 |
| F3adk2F1cg10+nokept+tc | 8 | 266.67 | 4.759e-02 | 1.475 | failed at step 1: floor | - |  | 2491 | 887.0 | 92.0 | 5.00 | 86.2 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 490576 / 1724 / 24880 / 862 |
| F3adk2F1cg10+nokept+tc | 16 | 533.33 | 9.519e-02 | 2.951 | failed at step 1: floor | - |  | 3374 | 171.0 | 21.5 | 1.00 | 82.0 (82) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 97005 / 328 / 5496 / 164 |
| F3adk2F1cg10+nokept+tc | 32 | 1066.67 | 1.904e-01 | 5.901 | failed at step 1: floor | - |  | 6611 | 207.0 | 36.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 141965 / 400 / 12830 / 200 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | H+cs | F1 | F2 | F3adk2F1 | F3adk2F1+nokept | F3adk2F1+recompute | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F1S6+tc | F3adk2F2S6+tc | Hcg10+tc | Hcg10+nokept+tc | F3adk2F1cg10+nokept+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 8079 f, 335.8 s (CFL 1, T 0.18, err 6.0e-05) | 10856 f, 209.2 s (CFL 0.5, T 0.09, err 3.0e-06) | 10810 f, 658.4 s (CFL 2, T 0.37, err 1.0e-03) | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 4574 f, 170.0 s (CFL 2, T 0.37, err 9.9e-04) | 5466 f, 242.4 s (CFL 1, T 0.18, err 6.0e-05) | 5303 f, 353.0 s (CFL 1, T 0.18, err 6.0e-05) | 7082 f, 474.4 s (CFL 1, T 0.18, err 6.0e-05) | 3484 f, 252.8 s (CFL 2, T 0.37, err 9.9e-04) | 9088 f, 225.9 s (CFL 1, T 0.18, err 6.0e-05) | 4048 f, 191.7 s (CFL 2, T 0.37, err 9.8e-04) | 5650 f, 234.6 s (CFL 1, T 0.18, err 6.0e-05) | 3560 f, 385.9 s (CFL 2, T 0.37, err 9.8e-04) | 9164 f, 181.8 s (CFL 1, T 0.18, err 6.2e-05) | 9110 f, 193.5 s (CFL 1, T 0.18, err 6.0e-05) | 5650 f, 212.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | 636 f, 28.7 s (own max, T 0.25, err 8.9e-03) |
| 1e-03 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 8079 f, 335.8 s (CFL 1, T 0.18, err 6.0e-05) | 10856 f, 209.2 s (CFL 0.5, T 0.09, err 3.0e-06) | 10810 f, 658.4 s (CFL 2, T 0.37, err 1.0e-03) | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 4574 f, 170.0 s (CFL 2, T 0.37, err 9.9e-04) | 5466 f, 242.4 s (CFL 1, T 0.18, err 6.0e-05) | 5303 f, 353.0 s (CFL 1, T 0.18, err 6.0e-05) | 7082 f, 474.4 s (CFL 1, T 0.18, err 6.0e-05) | 3484 f, 252.8 s (CFL 2, T 0.37, err 9.9e-04) | 9088 f, 225.9 s (CFL 1, T 0.18, err 6.0e-05) | 4048 f, 191.7 s (CFL 2, T 0.37, err 9.8e-04) | 5650 f, 234.6 s (CFL 1, T 0.18, err 6.0e-05) | 3560 f, 385.9 s (CFL 2, T 0.37, err 9.8e-04) | 9164 f, 181.8 s (CFL 1, T 0.18, err 6.2e-05) | 9110 f, 193.5 s (CFL 1, T 0.18, err 6.0e-05) | 5650 f, 212.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | 2017 f, 62.4 s (CFL 0.25, T 0.05, err 2.0e-04) |
| 1e-04 | 8318 f, 313.1 s (CFL 1, T 0.18, err 6.0e-05) | 8079 f, 335.8 s (CFL 1, T 0.18, err 6.0e-05) | 10856 f, 209.2 s (CFL 0.5, T 0.09, err 3.0e-06) | none | 7168 f, 698.3 s (CFL 1, T 0.18, err 6.0e-05) | 4924 f, 155.1 s (CFL 1, T 0.18, err 6.0e-05) | 5466 f, 242.4 s (CFL 1, T 0.18, err 6.0e-05) | 5303 f, 353.0 s (CFL 1, T 0.18, err 6.0e-05) | 7082 f, 474.4 s (CFL 1, T 0.18, err 6.0e-05) | 4067 f, 245.9 s (CFL 1, T 0.18, err 6.0e-05) | 9088 f, 225.9 s (CFL 1, T 0.18, err 6.0e-05) | 6116 f, 247.9 s (CFL 1, T 0.18, err 6.0e-05) | 5650 f, 234.6 s (CFL 1, T 0.18, err 6.0e-05) | 4696 f, 334.1 s (CFL 1, T 0.18, err 6.0e-05) | 9164 f, 181.8 s (CFL 1, T 0.18, err 6.2e-05) | 9110 f, 193.5 s (CFL 1, T 0.18, err 6.0e-05) | 5650 f, 212.3 s (CFL 1, T 0.18, err 6.0e-05) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | none |
| 1e-05 | 8383 f, 568.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 8795 f, 100.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 10856 f, 209.2 s (CFL 0.5, T 0.09, err 3.0e-06) | none | 7971 f, 630.2 s (CFL 0.5, T 0.09, err 3.0e-06) | 7125 f, 159.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 6257 f, 216.4 s (CFL 0.5, T 0.09, err 3.0e-06) | 6236 f, 221.6 s (CFL 0.5, T 0.09, err 3.0e-06) | 9164 f, 453.1 s (CFL 0.5, T 0.09, err 3.0e-06) | 5650 f, 317.6 s (CFL 0.5, T 0.09, err 3.0e-06) | none | none | none | none | 10812 f, 140.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 10834 f, 159.0 s (CFL 0.5, T 0.09, err 3.0e-06) | 7515 f, 182.9 s (CFL 0.5, T 0.09, err 3.0e-06) | 16814 f, 123.5 s (own h, T 5.90, err 1.3e-06) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2, CFL 2, T 0.369, 9.85e-04, 1285, 93.2 | 4.93e-08, 6213, 13.7 | 1.27e-02, 228, 9.9 | 0.21 | 6.82 |
| 1e-03 | F3adk2F2, CFL 2, T 0.369, 9.85e-04, 1285, 93.2 | 4.93e-08, 6213, 13.7 | 1.27e-02, 228, 9.9 | 0.21 | 6.82 |
| 1e-04 | F3adk2F2, CFL 1, T 0.184, 6.01e-05, 750, 45.3 | 2.50e-08, 3111, 6.8 | 6.10e-03, 120, 5.1 | 0.24 | 6.71 |
| 1e-05 | F3adk2F2, CFL 0.5, T 0.092, 3.00e-06, 521, 29.3 | 1.15e-08, 1557, 3.8 | 3.81e-03, 63, 2.6 | 0.33 | 7.81 |

## wave_m07_h0

the smooth wave carried by a uniform Mach-0.7 flow (u = 0.7), no heat.  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0.7, max(c+|u|) = 1.7132, h_RK3 = 4.1041e-03 (h_ac 4.1041e-03, h_heat inf).  Reference: hb = 1.4250e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 2.09e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 426 | 14.0 | 0.4 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 429 | 14.0 | 0.5 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.70e-05 |  | 604 | 19.8 | 3.1 | 2.00 | 3.4 (5) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 2224 | 73.6 | 12.0 | 2.00 | 16.9 (31) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 7844 | 260.5 | 66.4 | 2.00 | 63.6 (80) | 0 | 0 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 14013 | 465.2 | 154.3 | 2.90 | 78.9 (100) | 29 | 25 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 16 | 17.78 | 7.296e-02 | 2.262 | failed at step 2: pass cap | - |  | 2703 | 1296.5 | 29.9 | 6.50 | 98.5 (100) | 2 | 5 | E1:1,cap_hit:1 | H | 0 / 0 / 0 / 0 |
| H | 32 | 35.56 | 1.459e-01 | 4.524 | failed at step 2: floor | - |  | 1381 | 581.5 | 12.7 | 3.00 | 95.5 (100) | 2 | 3 | E1:1,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| F1 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 426 | 14.0 | 0.5 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 240 / 240 / 0 |
| F1 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 429 | 14.0 | 0.6 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 240 / 240 / 0 |
| F1 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.69e-05 |  | 492 | 16.0 | 4.3 | 2.00 | 2.5 (3) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 300 / 512 / 0 |
| F1 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 868 | 28.4 | 22.0 | 2.00 | 5.6 (10) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 670 / 1828 / 0 |
| F1 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 2768 | 91.3 | 108.7 | 2.00 | 21.3 (36) | 0 | 0 | E1:30 | F1(S0.001) | 0 / 2558 / 14842 / 0 |
| F1 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 9969 | 330.4 | 696.8 | 2.00 | 81.1 (100) | 15 | 0 | E1:30 | F1(S0.001) | 0 / 9732 / 99656 / 0 |
| F1 | 16 | 17.78 | 7.296e-02 | 2.262 | cell wall cap after step 27 | - |  | 15867 | 583.6 | 1509.3 | 3.07 | 93.6 (100) | 27 | 1 | E1:27 | F1(S0.001) | 0 / 15536 / 253256 / 0 |
| F1 | 32 | 35.56 | 1.459e-01 | 4.524 | failed at step 16: floor | - |  | 10263 | 627.8 | 1066.9 | 3.31 | 93.5 (100) | 16 | 4 | E1:15,FAIL_floor_gt_1e-3:1 | F1(S0.001) | 0 / 9906 / 261940 / 0 |
| F2 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 306 | 10.0 | 0.9 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 360 / 0 |
| F2 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 309 | 10.0 | 2.2 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 360 / 0 |
| F2 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.70e-05 |  | 312 | 10.0 | 5.2 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 120 / 398 / 0 |
| F2 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 408 | 13.0 | 7.7 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 210 / 1076 / 0 |
| F2 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 810 | 26.0 | 19.9 | 2.00 | 5.0 (11) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 600 / 5098 / 0 |
| F2 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 1809 | 58.4 | 69.6 | 2.00 | 13.1 (27) | 0 | 0 | E1:30 | F2(S0.001) | 0 / 1572 / 20944 / 0 |
| F2 | 16 | 17.78 | 7.296e-02 | 2.262 | ok | 1.00e+00 |  | 3213 | 103.4 | 220.4 | 2.13 | 22.8 (48) | 0 | 4 | E1:30 | F2(S0.001) | 0 / 2914 / 63456 / 0 |
| F2 | 32 | 35.56 | 1.459e-01 | 4.524 | ok | 1.00e+00 |  | 4563 | 144.8 | 566.5 | 2.07 | 33.5 (47) | 0 | 2 | E1:30 | F2(S0.001) | 0 / 4160 / 114452 / 0 |
| F3adk2F1 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 426 | 14.0 | 2.7 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 480 / 542 / 240 |
| F3adk2F1 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 429 | 14.0 | 3.0 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 480 / 600 / 240 |
| F3adk2F1 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.69e-05 |  | 492 | 16.0 | 3.3 | 2.00 | 2.5 (3) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 600 / 1096 / 300 |
| F3adk2F1 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 874 | 28.6 | 12.0 | 2.00 | 5.6 (10) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 1352 / 4246 / 676 |
| F3adk2F1 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 2526 | 83.2 | 48.1 | 2.00 | 19.3 (32) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 4632 / 27184 / 2316 |
| F3adk2F1 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 9439 | 312.8 | 377.7 | 2.00 | 76.7 (100) | 21 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 18404 / 188210 / 9202 |
| F3adk2F1 | 16 | 17.78 | 7.296e-02 | 2.262 | ok | 1.00e+00 |  | 16133 | 534.1 | 973.1 | 3.03 | 86.7 (100) | 30 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 31560 / 505280 / 15780 |
| F3adk2F1 | 32 | 35.56 | 1.459e-01 | 4.524 | cell wall cap after step 23 | - |  | 15237 | 653.0 | 1550.2 | 3.43 | 93.8 (100) | 23 | 2 | E1:23 | F3ad[ad]-k2-F1(S0.001) | 0 / 29628 / 728372 / 14814 |
| F3adk2F2 | 0.25 | 0.28 | 1.140e-03 | 0.035 | STABLE | 2.24e-07 |  | 306 | 10.0 | 3.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 780 / 120 |
| F3adk2F2 | 0.5 | 0.56 | 2.280e-03 | 0.071 | STABLE | 1.46e-06 |  | 309 | 10.0 | 7.6 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 780 / 120 |
| F3adk2F2 | 1 | 1.11 | 4.560e-03 | 0.141 | STABLE | 4.70e-05 |  | 312 | 10.0 | 8.3 | 2.00 | 1.0 (1) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 240 / 920 / 120 |
| F3adk2F2 | 2 | 2.22 | 9.120e-03 | 0.283 | STABLE | 1.74e-03 |  | 410 | 13.1 | 13.0 | 2.00 | 1.8 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 424 / 2454 / 212 |
| F3adk2F2 | 4 | 4.44 | 1.824e-02 | 0.565 | STABLE | 6.22e-02 |  | 792 | 25.4 | 53.5 | 2.00 | 4.8 (10) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 1164 / 10068 / 582 |
| F3adk2F2 | 8 | 8.89 | 3.648e-02 | 1.131 | ok | 9.26e-01 |  | 1693 | 54.6 | 135.2 | 2.00 | 12.1 (26) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 2912 / 38470 / 1456 |
| F3adk2F2 | 16 | 17.78 | 7.296e-02 | 2.262 | ok | 1.00e+00 |  | 2913 | 93.4 | 419.7 | 2.13 | 20.4 (46) | 0 | 4 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 5228 / 112534 / 2614 |
| F3adk2F2 | 32 | 35.56 | 1.459e-01 | 4.524 | ok | 1.00e+00 |  | 4123 | 130.2 | 798.0 | 2.07 | 30.0 (66) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 7440 / 230182 / 3720 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F2 | F3adk2F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|---|---|
| 1e-02 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3070 f, 77.8 s (CFL 2, T 0.28, err 1.7e-03) | 1443 f, 27.1 s (CFL 2, T 0.28, err 1.7e-03) | 3091 f, 42.4 s (CFL 2, T 0.28, err 1.7e-03) | 1450 f, 46.1 s (CFL 2, T 0.28, err 1.7e-03) | 658 f, 3.3 s (CFL 1, T 0.14, err 1.9e-03) | 791 f, 4.0 s (own max, T 0.57, err 7.0e-03) |
| 1e-03 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 30.6 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 36.6 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 23.7 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 58.8 s (CFL 1, T 0.14, err 4.7e-05) | 877 f, 3.7 s (own h, T 0.02, err 2.1e-04) | 877 f, 6.2 s (own max, T 0.02, err 2.1e-04) |
| 1e-04 | 4273 f, 22.0 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 30.6 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 36.6 s (CFL 1, T 0.14, err 4.7e-05) | 3480 f, 23.7 s (CFL 1, T 0.14, err 4.7e-05) | 2207 f, 58.8 s (CFL 1, T 0.14, err 4.7e-05) | 2632 f, 7.4 s (CFL 0.25, T 0.04, err 7.3e-06) | 2632 f, 12.4 s (CFL 0.25, T 0.04, err 7.3e-06) |
| 1e-05 | 6069 f, 6.4 s (CFL 0.5, T 0.07, err 1.5e-06) | 6069 f, 7.9 s (CFL 0.5, T 0.07, err 1.5e-06) | 4372 f, 30.8 s (CFL 0.5, T 0.07, err 1.5e-06) | 6069 f, 42.0 s (CFL 0.5, T 0.07, err 1.5e-06) | 4372 f, 107.0 s (CFL 0.5, T 0.07, err 1.5e-06) | 2632 f, 7.4 s (CFL 0.25, T 0.04, err 7.3e-06) | 2632 f, 12.4 s (CFL 0.25, T 0.04, err 7.3e-06) |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F2, CFL 2, T 0.283, 1.74e-03, 408, 7.7 | 2.85e-03, 228, 0.8 | 2.85e-03, 237, 1.1 | 1.79 | 9.59 |
| 1e-03 | F2, CFL 1, T 0.141, 4.70e-05, 312, 5.2 | 1.32e-03, 120, 0.5 | 1.32e-03, 126, 0.6 | 2.60 | 11.29 |
| 1e-04 | F2, CFL 1, T 0.141, 4.70e-05, 312, 5.2 | 1.32e-03, 120, 0.5 | 1.32e-03, 126, 0.6 | 2.60 | 11.29 |
| 1e-05 | F2, CFL 0.5, T 0.071, 1.46e-06, 309, 2.2 | 6.20e-04, 63, 0.2 | 6.19e-04, 66, 0.3 | 4.90 | 10.44 |

## wave_m07_h30

the Mach-0.7 flowing wave with heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1937, heat ratio 30, Mach 0.7, max(c+|u|) = 1.7132, h_RK3 = 1.3680e-04 (h_ac 4.1041e-03, h_heat 1.3680e-04).  Reference: hb = 3.3530e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 2.60e-08.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.42e-07 |  | 624 | 19.0 | 16.8 | 2.60 | 2.3 (3) | 0 | 0 | E1:21,S0_rel1e-6:9 | H | 13107 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.13e-06 |  | 763 | 22.0 | 16.8 | 2.07 | 3.8 (5) | 0 | 0 | E1:30 | H | 24662 / 0 / 0 / 0 |
| H | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.87e-05 |  | 1654 | 48.4 | 40.2 | 2.77 | 7.4 (11) | 0 | 0 | E1:30 | H | 85168 / 0 / 0 / 0 |
| H | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.21e-04 |  | 3733 | 111.0 | 113.1 | 2.53 | 20.5 (39) | 0 | 13 | E1:29,S0_floor_passes:1 | H | 252424 / 0 / 0 / 0 |
| H | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 972 | 169.0 | 26.7 | 2.00 | 40.5 (67) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13562 / 0 / 0 / 0 |
| H | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1779 | 175.0 | 9.7 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 15795 / 0 / 0 / 0 |
| H | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3404 | 201.0 | 17.1 | 1.00 | 98.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20122 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6583 | 179.0 | 23.4 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 17268 / 0 / 0 / 0 |
| H+nokept | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.29e-07 |  | 638 | 19.5 | 2.0 | 2.67 | 2.3 (3) | 0 | 0 | E1:23,S0_rel1e-6:7 | H | 13458 / 0 / 0 / 0 |
| H+nokept | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.18e-06 |  | 871 | 25.6 | 23.9 | 2.47 | 3.8 (5) | 0 | 0 | E1:30 | H | 28980 / 0 / 0 / 0 |
| H+nokept | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 1536 | 44.4 | 56.4 | 2.73 | 6.8 (10) | 0 | 0 | E1:30 | H | 75901 / 0 / 0 / 0 |
| H+nokept | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.16e-04 |  | 3637 | 107.8 | 153.0 | 2.47 | 20.4 (38) | 0 | 14 | E1:30 | H | 230057 / 0 / 0 / 0 |
| H+nokept | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1096 | 293.0 | 22.9 | 2.00 | 71.5 (76) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 23826 / 0 / 0 / 0 |
| H+nokept | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1779 | 175.0 | 16.9 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 15795 / 0 / 0 / 0 |
| H+nokept | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3404 | 201.0 | 23.7 | 1.00 | 98.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20122 / 0 / 0 / 0 |
| H+nokept | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6583 | 179.0 | 35.2 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 17268 / 0 / 0 / 0 |
| H+recompute | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.36e-07 |  | 918 | 28.8 | 8.4 | 2.67 | 2.3 (3) | 0 | 0 | E1:23,S0_rel1e-6:7 | H | 13526 / 0 / 0 / 0 |
| H+recompute | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.13e-06 |  | 997 | 29.8 | 23.6 | 2.10 | 3.8 (5) | 0 | 0 | E1:30 | H | 25151 / 0 / 0 / 0 |
| H+recompute | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.86e-05 |  | 2708 | 83.5 | 55.8 | 2.77 | 7.5 (14) | 0 | 0 | E1:30 | H | 86528 / 0 / 0 / 0 |
| H+recompute | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.03e-04 |  | 5321 | 163.9 | 132.7 | 2.40 | 20.8 (41) | 0 | 12 | E1:30 | H | 241807 / 0 / 0 / 0 |
| H+recompute | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1104 | 301.0 | 10.0 | 2.00 | 40.0 (67) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 13352 / 0 / 0 / 0 |
| H+recompute | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1779 | 175.0 | 11.8 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 15795 / 0 / 0 / 0 |
| H+recompute | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3404 | 201.0 | 19.1 | 1.00 | 98.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20122 / 0 / 0 / 0 |
| H+recompute | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6583 | 179.0 | 25.4 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 17268 / 0 / 0 / 0 |
| H+cs | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 3.94e-04 |  | 4001 | 119.9 | 190.6 | 2.57 | 22.0 (40) | 0 | 17 | E1:30 | H | 274094 / 0 / 0 / 0 |
| H+cs | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 974 | 171.0 | 10.0 | 2.00 | 41.0 (71) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 14122 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.18e-07 |  | 638 | 19.5 | 25.1 | 2.67 | 2.3 (3) | 0 | 0 | E1:23,S0_rel1e-6:7 | F1(S0.001) | 13368 / 364 / 364 / 0 |
| F1 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.26e-06 |  | 869 | 25.5 | 60.9 | 2.50 | 3.7 (7) | 0 | 0 | E1:30 | F1(S0.001) | 28492 / 554 / 590 / 0 |
| F1 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 7.51e-05 |  | 2016 | 60.4 | 202.5 | 3.27 | 7.9 (15) | 0 | 0 | E1:26,S0_rel1e-6:2,S0_floor_passes:2 | F1(S0.001) | 93832 / 1556 / 2926 / 0 |
| F1 | 2 | 66.67 | 9.120e-03 | 0.283 | failed at step 3: floor | - |  | 933 | 176.3 | 81.9 | 3.00 | 28.0 (60) | 0 | 2 | S0_floor_passes:1,E1:1,FAIL_floor_gt_1e-3:1 | F1(S0.001) | 39892 / 504 / 1000 / 0 |
| F1 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 994 | 191.0 | 40.4 | 2.00 | 46.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 15121 / 184 / 466 / 0 |
| F1 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1787 | 183.0 | 44.8 | 2.00 | 44.0 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 15934 / 176 / 610 / 0 |
| F1 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3382 | 179.0 | 63.6 | 1.00 | 87.0 (87) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 17223 / 174 / 992 / 0 |
| F1 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6601 | 197.0 | 97.9 | 2.00 | 47.5 (78) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 18258 / 190 / 1630 / 0 |
| F2 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.03e-07 |  | 478 | 14.2 | 3.1 | 2.00 | 2.0 (3) | 0 | 0 | E1:30 | F2(S0.001) | 8504 / 244 / 732 / 0 |
| F2 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.17e-06 |  | 701 | 19.9 | 21.5 | 2.13 | 3.2 (4) | 0 | 0 | E1:30 | F2(S0.001) | 20484 / 408 / 1398 / 0 |
| F2 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.91e-05 |  | 1480 | 42.6 | 56.8 | 2.43 | 7.3 (11) | 0 | 0 | E1:30 | F2(S0.001) | 70160 / 1070 / 4552 / 0 |
| F2 | 2 | 66.67 | 9.120e-03 | 0.283 | failed at step 2: floor | - |  | 621 | 108.5 | 16.8 | 2.50 | 20.2 (34) | 0 | 1 | E1:1,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 13674 / 202 / 1358 / 0 |
| F2 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 962 | 159.0 | 12.1 | 2.00 | 38.0 (73) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 11860 / 152 / 1374 / 0 |
| F2 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1779 | 175.0 | 20.2 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 15158 / 170 / 2064 / 0 |
| F2 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3408 | 205.0 | 35.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 20954 / 200 / 3602 / 0 |
| F2 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6603 | 199.0 | 71.1 | 1.00 | 97.0 (97) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 19196 / 194 / 4900 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.04e-07 |  | 474 | 14.0 | 7.9 | 2.00 | 2.0 (2) | 0 | 0 | E1:17,S0_rel1e-6:13 | F3ad[ad]-k2-F1(S0.001) | 16388 / 480 / 480 / 240 |
| F3adk2F1 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.17e-06 |  | 787 | 22.8 | 33.6 | 2.80 | 2.7 (4) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 47487 / 908 / 1024 / 454 |
| F3adk2F1 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.90e-05 |  | 1208 | 33.5 | 67.9 | 2.40 | 5.6 (9) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 105253 / 1600 / 2770 / 800 |
| F3adk2F1 | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.15e-04 |  | 4509 | 136.8 | 387.4 | 2.57 | 25.3 (53) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 621566 / 7780 / 15720 / 3890 |
| F3adk2F1 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1002 | 199.0 | 21.2 | 2.00 | 48.0 (81) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 31659 / 384 / 1122 / 192 |
| F3adk2F1 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1809 | 205.0 | 29.6 | 3.00 | 32.7 (84) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 36119 / 392 / 1590 / 196 |
| F3adk2F1 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3380 | 177.0 | 33.9 | 1.00 | 86.0 (86) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 33456 / 344 / 2118 / 172 |
| F3adk2F1 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6595 | 191.0 | 47.5 | 2.00 | 46.0 (79) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 35450 / 368 / 3290 / 184 |
| F3adk2F1+nokept | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.04e-07 |  | 474 | 14.0 | 9.1 | 2.00 | 2.0 (2) | 0 | 0 | E1:17,S0_rel1e-6:13 | F3ad[ad]-k2-F1(S0.001) | 16223 / 480 / 480 / 240 |
| F3adk2F1+nokept | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.16e-06 |  | 771 | 22.2 | 61.7 | 2.73 | 2.7 (4) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 45493 / 884 / 1154 / 442 |
| F3adk2F1+nokept | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 1140 | 31.2 | 112.0 | 2.27 | 5.4 (9) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 97346 / 1480 / 2700 / 740 |
| F3adk2F1+nokept | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.16e-04 |  | 4851 | 148.2 | 601.0 | 2.67 | 26.4 (45) | 0 | 3 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 666428 / 8452 / 18772 / 4226 |
| F3adk2F1+nokept | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1152 | 349.0 | 67.3 | 2.00 | 85.5 (90) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 57827 / 684 / 2170 / 342 |
| F3adk2F1+nokept | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1961 | 357.0 | 73.5 | 2.00 | 87.5 (91) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 65973 / 700 / 2840 / 350 |
| F3adk2F1+nokept | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3380 | 177.0 | 40.4 | 1.00 | 86.0 (86) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 33456 / 344 / 2118 / 172 |
| F3adk2F1+nokept | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6753 | 349.0 | 78.0 | 2.00 | 85.5 (92) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 67513 / 684 / 6230 / 342 |
| F3adk2F1+recompute | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.04e-07 |  | 594 | 18.0 | 13.6 | 2.00 | 2.0 (2) | 0 | 0 | E1:17,S0_rel1e-6:13 | F3ad[ad]-k2-F1(S0.001) | 16357 / 480 / 480 / 240 |
| F3adk2F1+recompute | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.17e-06 |  | 1155 | 35.0 | 81.6 | 2.80 | 2.7 (4) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 48034 / 920 / 1038 / 460 |
| F3adk2F1+recompute | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 1794 | 53.0 | 110.8 | 2.40 | 5.7 (9) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 106846 / 1628 / 2756 / 814 |
| F3adk2F1+recompute | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.21e-04 |  | 7451 | 234.9 | 812.8 | 2.53 | 24.8 (42) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 607046 / 7540 / 15246 / 3770 |
| F3adk2F1+recompute | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1164 | 361.0 | 35.0 | 2.00 | 48.0 (81) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 31496 / 384 / 1120 / 192 |
| F3adk2F1+recompute | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 2165 | 561.0 | 43.7 | 3.00 | 33.7 (84) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 37272 / 404 / 1682 / 202 |
| F3adk2F1+recompute | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3380 | 177.0 | 45.9 | 1.00 | 86.0 (86) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 33456 / 344 / 2118 / 172 |
| F3adk2F1+recompute | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6755 | 351.0 | 78.3 | 2.00 | 46.5 (79) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 35771 / 372 / 3310 / 186 |
| F3adk2F2 | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.04e-07 |  | 418 | 12.2 | 11.4 | 2.00 | 1.5 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 13230 / 368 / 1110 / 184 |
| F3adk2F2 | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.21e-06 |  | 553 | 15.0 | 39.0 | 2.00 | 2.2 (3) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 26315 / 536 / 1854 / 268 |
| F3adk2F2 | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 972 | 25.6 | 104.3 | 2.37 | 4.0 (7) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 74183 / 1132 / 5036 / 566 |
| F3adk2F2 | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.17e-04 |  | 1627 | 40.8 | 197.4 | 2.07 | 8.4 (15) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 141913 / 2076 / 14522 / 1038 |
| F3adk2F2 | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 964 | 161.0 | 34.0 | 2.00 | 38.5 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 22359 / 308 / 3018 / 154 |
| F3adk2F2 | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1763 | 159.0 | 48.0 | 1.00 | 77.0 (77) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 25052 / 308 / 4118 / 154 |
| F3adk2F2 | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3408 | 205.0 | 83.1 | 1.00 | 100.0 (100) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 38974 / 400 / 7710 / 200 |
| F3adk2F2 | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6599 | 195.0 | 95.3 | 1.00 | 95.0 (95) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 33665 / 380 / 10598 / 190 |
| F1S6+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.88e-05 |  | 1960 | 58.6 | 50.8 | 2.43 | 9.6 (14) | 0 | 0 | E1:30 | F1(S1e-06) | 93309 / 1404 / 4212 / 0 |
| F1S6+tc | 2 | 66.67 | 9.120e-03 | 0.283 | failed at step 19: non-finite | - |  | 3884 | 183.2 | 76.9 | 2.79 | 30.4 (100) | 2 | 3 | E1:17,S0_floor_passes:1,nonfinite:1 | F1(S1e-06) | 267863 / 3224 / 13504 / 0 |
| F1S6+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 2: floor | - |  | 1544 | 370.5 | 16.8 | 3.50 | 51.0 (100) | 2 | 2 | E1:1,FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 61922 / 714 / 5098 / 0 |
| F1S6+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1985 | 381.0 | 12.7 | 2.00 | 92.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 36031 / 370 / 4866 / 0 |
| F2S6+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.87e-05 |  | 1326 | 37.4 | 59.7 | 2.57 | 4.9 (6) | 0 | 0 | E1:30 | F2(S1e-06) | 50253 / 754 / 6520 / 0 |
| F2S6+tc | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.15e-04 |  | 1893 | 49.6 | 90.2 | 2.00 | 9.9 (12) | 0 | 0 | E1:30 | F2(S1e-06) | 85568 / 1188 / 16434 / 0 |
| F2S6+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 964 | 161.0 | 13.2 | 2.00 | 37.5 (72) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 11723 / 150 / 3150 / 0 |
| F2S6+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1815 | 211.0 | 24.3 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 19287 / 200 / 6866 / 0 |
| F3adk2F1S6+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.92e-05 |  | 1276 | 35.8 | 42.5 | 2.23 | 5.6 (10) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 99082 / 1488 / 4474 / 744 |
| F3adk2F1S6+tc | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.08e-04 |  | 4101 | 123.2 | 237.5 | 2.40 | 23.2 (39) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 538352 / 6680 / 27948 / 3340 |
| F3adk2F1S6+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1164 | 361.0 | 41.8 | 3.00 | 58.0 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 58206 / 696 / 5010 / 348 |
| F3adk2F1S6+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1981 | 377.0 | 44.9 | 2.00 | 91.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 75198 / 732 / 9494 / 366 |
| F3adk2F2S6+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.74e-05 |  | 972 | 25.6 | 72.6 | 2.40 | 2.9 (4) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 43847 / 840 / 8202 / 420 |
| F3adk2F2S6+tc | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.15e-04 |  | 1361 | 31.9 | 133.2 | 2.00 | 5.5 (6) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 93218 / 1308 / 18042 / 654 |
| F3adk2F2S6+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 988 | 185.0 | 37.1 | 3.00 | 28.3 (52) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 26114 / 340 / 6884 / 170 |
| F3adk2F2S6+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1801 | 197.0 | 95.8 | 1.00 | 95.0 (95) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 34827 / 380 / 13450 / 190 |
| Hcg10+tc | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.46e-07 |  | 734 | 22.7 | 7.0 | 2.57 | 2.0 (3) | 0 | 0 | E1:20,S0_rel1e-6:10 | H-exH(1e-10) | 31776 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.17e-06 |  | 1091 | 32.9 | 14.8 | 2.93 | 3.3 (4) | 0 | 0 | E1:30 | H-exH(1e-10) | 81462 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.83e-05 |  | 2048 | 61.5 | 43.1 | 3.87 | 5.7 (8) | 0 | 0 | E1:28,S0_rel1e-6:2 | H-exH(1e-10) | 230720 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 3.24e-04 |  | 3537 | 104.4 | 114.6 | 3.27 | 13.6 (22) | 0 | 0 | E1:30 | H-exH(1e-10) | 598637 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1060 | 257.0 | 12.7 | 2.00 | 61.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 63651 / 0 / 0 / 0 |
| Hcg10+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1811 | 207.0 | 11.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 56887 / 0 / 0 / 0 |
| Hcg10+tc | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3410 | 207.0 | 15.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 63990 / 0 / 0 / 0 |
| Hcg10+tc | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6611 | 207.0 | 23.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 70238 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.44e-07 |  | 734 | 22.7 | 7.4 | 2.57 | 2.0 (3) | 0 | 0 | E1:20,S0_rel1e-6:10 | H-exH(1e-10) | 31697 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.21e-06 |  | 1051 | 31.6 | 15.8 | 2.73 | 3.4 (5) | 0 | 0 | E1:30 | H-exH(1e-10) | 79034 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.88e-05 |  | 1690 | 49.6 | 35.4 | 3.00 | 5.9 (9) | 0 | 0 | E1:30 | H-exH(1e-10) | 195122 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 2 | 66.67 | 9.120e-03 | 0.283 | STABLE | 4.16e-04 |  | 3239 | 94.5 | 96.5 | 3.00 | 13.4 (24) | 0 | 0 | E1:30 | H-exH(1e-10) | 543883 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 5: floor | - |  | 3382 | 515.8 | 112.6 | 4.40 | 56.2 (100) | 1 | 2 | E1:4,FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 677182 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 1811 | 207.0 | 11.0 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 56887 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 3410 | 207.0 | 12.0 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 63990 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6611 | 207.0 | 13.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 70238 / 0 / 0 / 0 |
| F3adk2F1cg10+nokept+tc | 0.25 | 8.33 | 1.140e-03 | 0.035 | STABLE | 1.03e-07 |  | 596 | 18.1 | 12.2 | 2.00 | 2.0 (3) | 0 | 0 | E1:17,S0_rel1e-6:13 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 49036 / 484 / 968 / 242 |
| F3adk2F1cg10+nokept+tc | 0.5 | 16.67 | 2.280e-03 | 0.071 | STABLE | 2.18e-06 |  | 875 | 25.7 | 24.9 | 2.67 | 2.4 (4) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 108534 / 780 / 1886 / 390 |
| F3adk2F1cg10+nokept+tc | 1 | 33.33 | 4.560e-03 | 0.141 | STABLE | 3.89e-05 |  | 1316 | 37.1 | 55.8 | 2.40 | 5.3 (9) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 273512 / 1528 / 4670 / 764 |
| F3adk2F1cg10+nokept+tc | 2 | 66.67 | 9.120e-03 | 0.283 | ok | 4.16e-04 |  | 5253 | 161.6 | 354.8 | 3.00 | 24.5 (100) | 2 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 1990258 / 8816 / 40358 / 4408 |
| F3adk2F1cg10+nokept+tc | 4 | 133.33 | 1.824e-02 | 0.565 | failed at step 1: floor | - |  | 1534 | 731.0 | 65.8 | 4.00 | 89.0 (100) | 1 | 2 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 368268 / 1424 / 10260 / 712 |
| F3adk2F1cg10+nokept+tc | 8 | 266.67 | 3.648e-02 | 1.131 | failed at step 1: floor | - |  | 2013 | 409.0 | 43.6 | 2.00 | 99.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 225491 / 792 / 8738 / 396 |
| F3adk2F1cg10+nokept+tc | 16 | 533.33 | 7.296e-02 | 2.262 | failed at step 1: floor | - |  | 4006 | 803.0 | 98.1 | 4.00 | 98.0 (100) | 1 | 3 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 513614 / 1568 / 23508 / 784 |
| F3adk2F1cg10+nokept+tc | 32 | 1066.67 | 1.459e-01 | 4.524 | failed at step 1: floor | - |  | 6997 | 593.0 | 97.2 | 3.00 | 96.7 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 434798 / 1160 / 26510 / 580 |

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

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | H+cs | F1 | F2 | F3adk2F1 | F3adk2F1+nokept | F3adk2F1+recompute | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F1S6+tc | F3adk2F2S6+tc | Hcg10+tc | Hcg10+nokept+tc | F3adk2F1cg10+nokept+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 10866 f, 399.0 s (CFL 1, T 0.14, err 3.9e-05) | 14106 f, 333.3 s (CFL 0.5, T 0.07, err 2.1e-06) | 14152 f, 674.3 s (CFL 2, T 0.28, err 3.9e-04) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 9918 f, 304.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 8545 f, 480.3 s (CFL 1, T 0.14, err 3.9e-05) | 8064 f, 792.6 s (CFL 1, T 0.14, err 3.9e-05) | 12691 f, 783.5 s (CFL 1, T 0.14, err 3.9e-05) | 5755 f, 698.2 s (CFL 2, T 0.28, err 4.2e-04) | 13865 f, 359.3 s (CFL 1, T 0.14, err 3.9e-05) | 6696 f, 319.0 s (CFL 2, T 0.28, err 4.2e-04) | 9026 f, 300.5 s (CFL 1, T 0.14, err 3.9e-05) | 4814 f, 471.1 s (CFL 2, T 0.28, err 4.2e-04) | 12510 f, 405.5 s (CFL 2, T 0.28, err 3.2e-04) | 11456 f, 341.2 s (CFL 2, T 0.28, err 4.2e-04) | 9309 f, 394.5 s (CFL 1, T 0.14, err 3.9e-05) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | 806 f, 35.4 s (own max, T 0.28, err 8.7e-03) |
| 1e-03 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 10866 f, 399.0 s (CFL 1, T 0.14, err 3.9e-05) | 14106 f, 333.3 s (CFL 0.5, T 0.07, err 2.1e-06) | 14152 f, 674.3 s (CFL 2, T 0.28, err 3.9e-04) | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 9918 f, 304.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 8545 f, 480.3 s (CFL 1, T 0.14, err 3.9e-05) | 8064 f, 792.6 s (CFL 1, T 0.14, err 3.9e-05) | 12691 f, 783.5 s (CFL 1, T 0.14, err 3.9e-05) | 5755 f, 698.2 s (CFL 2, T 0.28, err 4.2e-04) | 13865 f, 359.3 s (CFL 1, T 0.14, err 3.9e-05) | 6696 f, 319.0 s (CFL 2, T 0.28, err 4.2e-04) | 9026 f, 300.5 s (CFL 1, T 0.14, err 3.9e-05) | 4814 f, 471.1 s (CFL 2, T 0.28, err 4.2e-04) | 12510 f, 405.5 s (CFL 2, T 0.28, err 3.2e-04) | 11456 f, 341.2 s (CFL 2, T 0.28, err 4.2e-04) | 9309 f, 394.5 s (CFL 1, T 0.14, err 3.9e-05) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | 957 f, 34.2 s (own max, T 0.01, err 7.6e-04) |
| 1e-04 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 10866 f, 399.0 s (CFL 1, T 0.14, err 3.9e-05) | 14106 f, 333.3 s (CFL 0.5, T 0.07, err 2.1e-06) | none | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 9918 f, 304.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 8545 f, 480.3 s (CFL 1, T 0.14, err 3.9e-05) | 8064 f, 792.6 s (CFL 1, T 0.14, err 3.9e-05) | 12691 f, 783.5 s (CFL 1, T 0.14, err 3.9e-05) | 6876 f, 737.5 s (CFL 1, T 0.14, err 3.9e-05) | 13865 f, 359.3 s (CFL 1, T 0.14, err 3.9e-05) | 9380 f, 422.1 s (CFL 1, T 0.14, err 3.9e-05) | 9026 f, 300.5 s (CFL 1, T 0.14, err 3.9e-05) | 6876 f, 513.4 s (CFL 1, T 0.14, err 3.7e-05) | 14488 f, 304.8 s (CFL 1, T 0.14, err 3.8e-05) | 11955 f, 250.3 s (CFL 1, T 0.14, err 3.9e-05) | 9309 f, 394.5 s (CFL 1, T 0.14, err 3.9e-05) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | none |
| 1e-05 | 10795 f, 237.5 s (CFL 0.5, T 0.07, err 2.1e-06) | 12323 f, 338.5 s (CFL 0.5, T 0.07, err 2.2e-06) | 14106 f, 333.3 s (CFL 0.5, T 0.07, err 2.1e-06) | none | 12295 f, 861.1 s (CFL 0.5, T 0.07, err 2.3e-06) | 9918 f, 304.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 11134 f, 475.5 s (CFL 0.5, T 0.07, err 2.2e-06) | 10908 f, 873.2 s (CFL 0.5, T 0.07, err 2.2e-06) | 16341 f, 1154.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 7824 f, 551.6 s (CFL 0.5, T 0.07, err 2.2e-06) | none | none | none | none | 15435 f, 208.8 s (CFL 0.5, T 0.07, err 2.2e-06) | 14870 f, 223.3 s (CFL 0.5, T 0.07, err 2.2e-06) | 12379 f, 351.8 s (CFL 0.5, T 0.07, err 2.2e-06) | 21936 f, 201.4 s (own h, T 4.52, err 1.7e-06) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2S6+tc, CFL 2, T 0.283, 4.15e-04, 1361, 133.2 | 5.86e-08, 6213, 50.1 | 8.66e-03, 228, 10.0 | 0.22 | 2.66 |
| 1e-03 | F3adk2F2S6+tc, CFL 2, T 0.283, 4.15e-04, 1361, 133.2 | 5.86e-08, 6213, 50.1 | 8.66e-03, 228, 10.0 | 0.22 | 2.66 |
| 1e-04 | F3adk2F2, CFL 1, T 0.141, 3.89e-05, 972, 104.3 | 2.98e-08, 3111, 22.2 | 4.39e-03, 120, 4.8 | 0.31 | 4.70 |
| 1e-05 | F3adk2F2, CFL 0.5, T 0.071, 2.21e-06, 553, 39.0 | 1.37e-08, 1557, 9.9 | 2.41e-03, 63, 2.5 | 0.36 | 3.96 |

## spot_m03_h30

heated MOVING spot: E13 'spot' (density spot advected at u = 0.3, Mach 0.3), heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.1475, heat ratio 30, Mach 0.3, max(c+|u|) = 1.3000, h_RK3 = 1.8029e-04 (h_ac 5.4087e-03, h_heat 1.8029e-04).  Reference: hb = 4.4188e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 9.50e-09.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.55e-06 |  | 746 | 23.1 | 44.7 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H | 20429 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.60e-05 |  | 975 | 29.0 | 59.6 | 2.97 | 3.6 (5) | 0 | 1 | E1:30 | H | 36275 / 0 / 0 / 0 |
| H | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 1350 | 38.2 | 118.7 | 2.43 | 6.4 (9) | 0 | 1 | E1:30 | H | 68245 / 0 / 0 / 0 |
| H | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 593 | 189.0 | 26.5 | 3.00 | 30.0 (43) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 17115 / 0 / 0 / 0 |
| H | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 978 | 175.0 | 34.2 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20326 / 0 / 0 / 0 |
| H | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 50.2 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 26885 / 0 / 0 / 0 |
| H | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 59.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 33053 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 87.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 38180 / 0 / 0 / 0 |
| H+nokept | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.63e-06 |  | 744 | 23.0 | 6.8 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H | 19402 / 0 / 0 / 0 |
| H+nokept | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 985 | 29.4 | 24.9 | 3.00 | 3.6 (5) | 0 | 1 | E1:30 | H | 34892 / 0 / 0 / 0 |
| H+nokept | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 1326 | 37.4 | 41.2 | 2.43 | 6.3 (9) | 0 | 1 | E1:30 | H | 62878 / 0 / 0 / 0 |
| H+nokept | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 6659 | 208.5 | 278.7 | 3.67 | 27.2 (57) | 0 | 50 | E1:30 | H | 432903 / 0 / 0 / 0 |
| H+nokept | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 978 | 175.0 | 15.6 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20326 / 0 / 0 / 0 |
| H+nokept | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 22.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 26885 / 0 / 0 / 0 |
| H+nokept | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 27.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 33053 / 0 / 0 / 0 |
| H+nokept | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 45.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 38180 / 0 / 0 / 0 |
| H+recompute | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.55e-06 |  | 1150 | 36.6 | 9.8 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H | 20585 / 0 / 0 / 0 |
| H+recompute | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.60e-05 |  | 1545 | 48.0 | 22.9 | 2.97 | 3.5 (5) | 0 | 1 | E1:30 | H | 36145 / 0 / 0 / 0 |
| H+recompute | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 1922 | 57.3 | 37.9 | 2.40 | 6.4 (10) | 0 | 1 | E1:30 | H | 66880 / 0 / 0 / 0 |
| H+recompute | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 763 | 359.0 | 10.7 | 3.00 | 30.7 (39) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 17524 / 0 / 0 / 0 |
| H+recompute | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 978 | 175.0 | 12.0 | 1.00 | 85.0 (85) | 0 | 0 | FAIL_floor_gt_1e-3:1 | H | 20326 / 0 / 0 / 0 |
| H+recompute | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 16.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 26885 / 0 / 0 / 0 |
| H+recompute | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 21.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 33053 / 0 / 0 / 0 |
| H+recompute | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 25.6 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H | 38180 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.83e-06 |  | 710 | 21.9 | 38.4 | 2.97 | 2.3 (3) | 0 | 0 | E1:30 | F1(S0.001) | 18703 / 418 / 766 / 0 |
| F1 | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 953 | 28.3 | 77.2 | 3.00 | 3.4 (5) | 0 | 0 | E1:30 | F1(S0.001) | 34577 / 608 / 1216 / 0 |
| F1 | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.97e-04 |  | 1274 | 35.7 | 129.0 | 2.07 | 7.1 (9) | 0 | 2 | E1:30 | F1(S0.001) | 65021 / 886 / 1772 / 0 |
| F1 | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 615 | 211.0 | 37.0 | 6.00 | 16.3 (36) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 18705 / 196 / 582 / 0 |
| F1 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1022 | 219.0 | 51.8 | 4.00 | 26.0 (93) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 25166 / 208 / 1018 / 0 |
| F1 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 71.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 30529 / 200 / 2024 / 0 |
| F1 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 97.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 37272 / 200 / 3998 / 0 |
| F1 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 157.8 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F1(S0.001) | 44369 / 200 / 7570 / 0 |
| F2 | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.56e-06 |  | 476 | 14.1 | 3.0 | 2.00 | 2.0 (3) | 0 | 0 | E1:30 | F2(S0.001) | 10915 / 242 / 802 / 0 |
| F2 | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 651 | 18.2 | 17.6 | 2.03 | 3.0 (3) | 0 | 1 | E1:30 | F2(S0.001) | 19816 / 364 / 1394 / 0 |
| F2 | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.99e-04 |  | 870 | 22.2 | 29.3 | 2.03 | 4.0 (5) | 0 | 1 | E1:30 | F2(S0.001) | 34931 / 484 / 2346 / 0 |
| F2 | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 2227 | 60.8 | 98.9 | 3.57 | 7.2 (9) | 0 | 47 | E1:30 | F2(S0.001) | 136740 / 1548 / 10276 / 0 |
| F2 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 992 | 189.0 | 17.1 | 3.00 | 30.0 (47) | 0 | 1 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 21176 / 180 / 1812 / 0 |
| F2 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 24.6 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 23999 / 200 / 3564 / 0 |
| F2 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 43.2 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 30963 / 200 / 6526 / 0 |
| F2 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 68.0 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F2(S0.001) | 40852 / 200 / 11976 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.70e-06 |  | 474 | 14.0 | 20.1 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 20695 / 480 / 852 / 240 |
| F3adk2F1 | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.66e-05 |  | 567 | 15.4 | 32.5 | 2.03 | 2.3 (3) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 30311 / 560 / 1120 / 280 |
| F3adk2F1 | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 904 | 23.4 | 70.2 | 2.03 | 4.2 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 73116 / 1036 / 2072 / 518 |
| F3adk2F1 | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 22: floor | - |  | 3947 | 161.0 | 517.1 | 3.68 | 20.6 (40) | 0 | 28 | E1:21,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 580162 / 6672 / 20056 / 3336 |
| F3adk2F1 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1014 | 211.0 | 38.0 | 2.00 | 51.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 46718 / 408 / 2054 / 204 |
| F3adk2F1 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 52.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 58821 / 400 / 4182 / 200 |
| F3adk2F1 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 69.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 72543 / 400 / 8042 / 200 |
| F3adk2F1 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 101.4 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 92074 / 400 / 13440 / 200 |
| F3adk2F1+nokept | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.72e-06 |  | 474 | 14.0 | 15.0 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 20264 / 480 / 874 / 240 |
| F3adk2F1+nokept | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 589 | 16.2 | 41.1 | 2.10 | 2.4 (3) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 31326 / 596 / 1192 / 298 |
| F3adk2F1+nokept | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.99e-04 |  | 912 | 23.6 | 85.0 | 2.03 | 4.3 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 70920 / 1052 / 2104 / 526 |
| F3adk2F1+nokept | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 5799 | 179.8 | 771.9 | 3.63 | 23.5 (33) | 0 | 49 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 753780 / 10232 / 30718 / 5116 |
| F3adk2F1+nokept | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1388 | 585.0 | 134.8 | 3.00 | 96.0 (98) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 112415 / 1152 / 6032 / 576 |
| F3adk2F1+nokept | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 60.2 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 58821 / 400 / 4182 / 200 |
| F3adk2F1+nokept | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 88.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 72543 / 400 / 8042 / 200 |
| F3adk2F1+nokept | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 135.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 92074 / 400 / 13440 / 200 |
| F3adk2F1+recompute | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.70e-06 |  | 594 | 18.0 | 21.9 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 20699 / 480 / 854 / 240 |
| F3adk2F1+recompute | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.66e-05 |  | 695 | 19.7 | 48.2 | 2.03 | 2.3 (3) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 30294 / 560 / 1120 / 280 |
| F3adk2F1+recompute | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 1160 | 31.9 | 77.0 | 2.03 | 4.2 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 72840 / 1032 / 2064 / 516 |
| F3adk2F1+recompute | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 21: floor | - |  | 8467 | 384.0 | 790.1 | 3.52 | 21.6 (37) | 0 | 28 | E1:20,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 555596 / 6380 / 19156 / 3190 |
| F3adk2F1+recompute | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1206 | 403.0 | 54.9 | 2.00 | 51.0 (96) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 46717 / 408 / 2054 / 204 |
| F3adk2F1+recompute | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 52.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 58821 / 400 / 4182 / 200 |
| F3adk2F1+recompute | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 89.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 72543 / 400 / 8042 / 200 |
| F3adk2F1+recompute | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 108.5 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 92074 / 400 / 13440 / 200 |
| F3adk2F2 | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.69e-06 |  | 562 | 17.0 | 12.7 | 2.90 | 1.6 (2) | 0 | 0 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 23155 / 548 / 1814 / 274 |
| F3adk2F2 | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 693 | 19.6 | 30.8 | 2.97 | 2.0 (3) | 0 | 3 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 37240 / 700 / 2736 / 350 |
| F3adk2F2 | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.96e-04 |  | 752 | 18.3 | 34.9 | 2.03 | 3.0 (3) | 0 | 1 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 51975 / 732 / 3324 / 366 |
| F3adk2F2 | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 1765 | 45.4 | 118.6 | 3.67 | 4.9 (6) | 0 | 50 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 186457 / 2160 / 14152 / 1080 |
| F3adk2F2 | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 978 | 175.0 | 32.4 | 4.00 | 20.5 (28) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 36488 / 328 / 3294 / 164 |
| F3adk2F2 | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 25.3 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 46038 / 400 / 7140 / 200 |
| F3adk2F2 | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: non-finite | - |  | 3407 | 204.0 | 65.1 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F3ad[dop_ad]-k2-F2(S0.001) | 56426 / 400 / 12910 / 200 |
| F3adk2F2 | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 84.6 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | F3ad[dop_ad]-k2-F2(S0.001) | 72415 / 400 / 23258 / 200 |
| F1S6+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.97e-04 |  | 1402 | 40.0 | 18.4 | 2.07 | 7.2 (9) | 0 | 2 | E1:30 | F1(S1e-06) | 65285 / 890 / 3560 / 0 |
| F1S6+tc | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 1: floor | - |  | 613 | 209.0 | 5.6 | 6.00 | 15.3 (39) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 17560 / 184 / 1096 / 0 |
| F1S6+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1204 | 401.0 | 13.7 | 3.00 | 64.3 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 45643 / 386 / 4120 / 0 |
| F1S6+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 10.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F1(S1e-06) | 30693 / 200 / 4292 / 0 |
| F2S6+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 996 | 26.4 | 23.8 | 2.03 | 4.0 (5) | 0 | 1 | E1:30 | F2(S1e-06) | 35273 / 488 / 3882 / 0 |
| F2S6+tc | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 2425 | 67.4 | 132.8 | 3.57 | 7.2 (9) | 0 | 47 | E1:30 | F2(S1e-06) | 134954 / 1532 / 18250 / 0 |
| F2S6+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 998 | 195.0 | 15.7 | 4.00 | 22.0 (32) | 0 | 2 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 20521 / 176 / 3362 / 0 |
| F2S6+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 28.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F2(S1e-06) | 26214 / 200 / 7138 / 0 |
| F3adk2F1S6+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.98e-04 |  | 1018 | 27.2 | 38.0 | 2.03 | 4.2 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 72093 / 1020 / 4080 / 510 |
| F3adk2F1S6+tc | 2 | 66.67 | 1.202e-02 | 0.373 | ok | 5.65e-03 |  | 5855 | 181.7 | 455.0 | 3.83 | 21.4 (100) | 1 | 42 | E1:30 | F3ad[ad]-k2-F1(S1e-06) | 850546 / 9852 / 59374 / 4926 |
| F3adk2F1S6+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1206 | 403.0 | 51.9 | 3.00 | 65.0 (100) | 1 | 1 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 86269 / 780 / 8506 / 390 |
| F3adk2F1S6+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 37.8 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06) | 58652 / 400 / 8650 / 200 |
| F3adk2F2S6+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.95e-04 |  | 874 | 22.4 | 105.6 | 2.03 | 3.0 (3) | 0 | 1 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 52269 / 732 / 5822 / 366 |
| F3adk2F2S6+tc | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 1965 | 52.0 | 418.4 | 3.67 | 4.8 (6) | 0 | 50 | E1:30 | F3ad[dop_ad]-k2-F2(S1e-06) | 183984 / 2120 / 25158 / 1060 |
| F3adk2F2S6+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 992 | 189.0 | 88.0 | 6.00 | 13.5 (18) | 0 | 4 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 35605 / 324 / 6214 / 162 |
| F3adk2F2S6+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 145.9 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S1e-06) | 46855 / 400 / 14326 / 200 |
| Hcg10+tc | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.54e-06 |  | 924 | 29.0 | 16.7 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H-exH(1e-10) | 63711 / 0 / 0 / 0 |
| Hcg10+tc | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.60e-05 |  | 1149 | 34.8 | 25.4 | 2.97 | 3.5 (5) | 0 | 1 | E1:30 | H-exH(1e-10) | 117801 / 0 / 0 / 0 |
| Hcg10+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 6.00e-04 |  | 1648 | 48.2 | 46.4 | 3.00 | 5.7 (9) | 0 | 0 | E1:30 | H-exH(1e-10) | 262075 / 0 / 0 / 0 |
| Hcg10+tc | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 2: floor | - |  | 657 | 126.5 | 13.3 | 3.50 | 15.6 (24) | 0 | 2 | E1:1,FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 72519 / 0 / 0 / 0 |
| Hcg10+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1140 | 337.0 | 25.3 | 2.00 | 81.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 133411 / 0 / 0 / 0 |
| Hcg10+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1811 | 207.0 | 23.7 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 107376 / 0 / 0 / 0 |
| Hcg10+tc | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: non-finite | - |  | 3407 | 204.0 | 33.4 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 125296 / 0 / 0 / 0 |
| Hcg10+tc | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 30.8 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 132261 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.63e-06 |  | 920 | 28.9 | 12.2 | 2.93 | 2.6 (3) | 0 | 0 | E1:30 | H-exH(1e-10) | 61787 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 1163 | 35.3 | 21.5 | 3.00 | 3.5 (5) | 0 | 1 | E1:30 | H-exH(1e-10) | 117265 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.99e-04 |  | 1650 | 48.2 | 45.5 | 3.00 | 5.7 (10) | 0 | 0 | E1:30 | H-exH(1e-10) | 256164 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 2 | 66.67 | 1.202e-02 | 0.373 | failed at step 2: floor | - |  | 649 | 122.5 | 11.7 | 3.50 | 15.1 (26) | 0 | 2 | E1:1,FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 67750 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 1140 | 337.0 | 21.2 | 2.00 | 81.5 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 130792 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1811 | 207.0 | 18.1 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | H-exH(1e-10) | 107376 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: non-finite | - |  | 3407 | 204.0 | 20.1 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 125296 / 0 / 0 / 0 |
| Hcg10+nokept+tc | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: non-finite | - |  | 6608 | 204.0 | 25.0 | 1.00 | 100.0 (100) | 1 | 0 | nonfinite:1 | H-exH(1e-10) | 132261 / 0 / 0 / 0 |
| F3adk2F1cg10+nokept+tc | 0.25 | 8.33 | 1.502e-03 | 0.047 | STABLE | 7.72e-06 |  | 594 | 18.0 | 13.2 | 2.00 | 2.0 (2) | 0 | 0 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 65010 / 480 / 1380 / 240 |
| F3adk2F1cg10+nokept+tc | 0.5 | 16.67 | 3.005e-03 | 0.093 | STABLE | 4.61e-05 |  | 715 | 20.4 | 17.8 | 2.10 | 2.4 (3) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 108090 / 596 / 1788 / 298 |
| F3adk2F1cg10+nokept+tc | 1 | 33.33 | 6.010e-03 | 0.186 | STABLE | 5.99e-04 |  | 1032 | 27.6 | 46.6 | 2.03 | 4.3 (5) | 0 | 1 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 257612 / 1048 / 4192 / 524 |
| F3adk2F1cg10+nokept+tc | 2 | 66.67 | 1.202e-02 | 0.373 | STABLE | 5.66e-03 |  | 5735 | 177.7 | 512.0 | 3.60 | 22.4 (58) | 0 | 48 | E1:30 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 2978418 / 9676 / 58022 / 4838 |
| F3adk2F1cg10+nokept+tc | 4 | 133.33 | 2.404e-02 | 0.745 | failed at step 1: floor | - |  | 2126 | 1323.0 | 144.5 | 7.00 | 92.1 (100) | 1 | 4 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 944273 / 2580 / 26494 / 1290 |
| F3adk2F1cg10+nokept+tc | 8 | 266.67 | 4.808e-02 | 1.490 | failed at step 1: floor | - |  | 1809 | 205.0 | 34.6 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 216458 / 400 / 8648 / 200 |
| F3adk2F1cg10+nokept+tc | 16 | 533.33 | 9.615e-02 | 2.981 | failed at step 1: floor | - |  | 3408 | 205.0 | 46.3 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 252617 / 400 / 16314 / 200 |
| F3adk2F1cg10+nokept+tc | 32 | 1066.67 | 1.923e-01 | 5.962 | failed at step 1: floor | - |  | 6609 | 205.0 | 55.6 | 1.00 | 100.0 (100) | 1 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S1e-06)-exH(1e-10) | 270991 / 400 / 19808 / 200 |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.047 | 2.83e-08 / 780 / 3.06 | nonfinite at step 4 | ok, 3.59e-04 / 93 / 2973 / 1.73 | 3.99e-03 / 33 / 2001 / 1.21 | 4.22e-10 |
| 0.5 | 0.093 | 4.54e-08 / 1557 / 6.01 | nonfinite at step 3 | ok, 2.71e-03 / 93 / 4248 / 2.36 | 7.92e-03 / 66 / 3680 / 2.28 | 6.81e-10 |
| 1 | 0.186 | 8.79e-08 / 3111 / 12.17 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.52e-02 / 126 / 6901 / 3.96 | 1.32e-09 |
| 2 | 0.373 | 2.25e-07 / 6213 / 21.78 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.47e-02 / 237 / 13193 / 7.76 | 3.37e-09 |
| 4 | 0.745 | 6.82e-07 / 12417 / 44.61 | nonfinite at step 2 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 8.00e-02 / 453 / 24789 / 14.38 | 1.02e-08 |
| 8 | 1.490 | 1.53e-06 / 24819 / 89.38 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.33e-01 / 873 / 43550 / 25.56 | 2.28e-08 |
| 16 | 2.981 | 1.75e-06 / 49623 / 175.17 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 1.16e-01 / 1701 / 71820 / 46.84 | 2.62e-08 |
| 32 | 5.962 | 6.04e-07 / 99225 / 349.44 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | 3.58e-02 / 3348 / 105531 / 64.58 | 9.50e-09 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | H+nokept | H+recompute | F1 | F2 | F3adk2F1 | F3adk2F1+nokept | F3adk2F1+recompute | F3adk2F2 | F1S6+tc | F2S6+tc | F3adk2F1S6+tc | F3adk2F2S6+tc | Hcg10+tc | Hcg10+nokept+tc | F3adk2F1cg10+nokept+tc | RK3 | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-02 | 7246 f, 637.0 s (CFL 1, T 0.19, err 6.0e-04) | 7118 f, 221.3 s (CFL 1, T 0.19, err 6.0e-04) | 10317 f, 203.2 s (CFL 1, T 0.19, err 6.0e-04) | 6839 f, 692.4 s (CFL 1, T 0.19, err 6.0e-04) | 4670 f, 157.3 s (CFL 1, T 0.19, err 6.0e-04) | 4852 f, 376.8 s (CFL 1, T 0.19, err 6.0e-04) | 4895 f, 456.1 s (CFL 1, T 0.19, err 6.0e-04) | 6227 f, 413.2 s (CFL 1, T 0.19, err 6.0e-04) | 4037 f, 187.3 s (CFL 1, T 0.19, err 6.0e-04) | 7526 f, 99.0 s (CFL 1, T 0.19, err 6.0e-04) | 5346 f, 127.9 s (CFL 1, T 0.19, err 6.0e-04) | 5464 f, 204.0 s (CFL 1, T 0.19, err 6.0e-04) | 4691 f, 566.8 s (CFL 1, T 0.19, err 6.0e-04) | 8846 f, 249.2 s (CFL 1, T 0.19, err 6.0e-04) | 8857 f, 244.4 s (CFL 1, T 0.19, err 6.0e-04) | 5540 f, 250.2 s (CFL 1, T 0.19, err 6.0e-04) | 16644 f, 58.6 s (own h, T 5.96, err 6.0e-07) | 666 f, 24.9 s (own max, T 0.03, err 2.9e-03) |
| 1e-03 | 7246 f, 637.0 s (CFL 1, T 0.19, err 6.0e-04) | 7118 f, 221.3 s (CFL 1, T 0.19, err 6.0e-04) | 10317 f, 203.2 s (CFL 1, T 0.19, err 6.0e-04) | 6839 f, 692.4 s (CFL 1, T 0.19, err 6.0e-04) | 4670 f, 157.3 s (CFL 1, T 0.19, err 6.0e-04) | 4852 f, 376.8 s (CFL 1, T 0.19, err 6.0e-04) | 4895 f, 456.1 s (CFL 1, T 0.19, err 6.0e-04) | 6227 f, 413.2 s (CFL 1, T 0.19, err 6.0e-04) | 4037 f, 187.3 s (CFL 1, T 0.19, err 6.0e-04) | 7526 f, 99.0 s (CFL 1, T 0.19, err 6.0e-04) | 5346 f, 127.9 s (CFL 1, T 0.19, err 6.0e-04) | 5464 f, 204.0 s (CFL 1, T 0.19, err 6.0e-04) | 4691 f, 566.8 s (CFL 1, T 0.19, err 6.0e-04) | 8846 f, 249.2 s (CFL 1, T 0.19, err 6.0e-04) | 8857 f, 244.4 s (CFL 1, T 0.19, err 6.0e-04) | 5540 f, 250.2 s (CFL 1, T 0.19, err 6.0e-04) | 16644 f, 58.6 s (own h, T 5.96, err 6.0e-07) | 1997 f, 37.2 s (CFL 0.25, T 0.05, err 3.6e-04) |
| 1e-04 | 10467 f, 639.3 s (CFL 0.5, T 0.09, err 4.6e-05) | 10574 f, 267.5 s (CFL 0.5, T 0.09, err 4.6e-05) | 16586 f, 245.4 s (CFL 0.5, T 0.09, err 4.6e-05) | 10231 f, 828.7 s (CFL 0.5, T 0.09, err 4.6e-05) | 6989 f, 189.1 s (CFL 0.5, T 0.09, err 4.6e-05) | 6087 f, 349.3 s (CFL 0.5, T 0.09, err 4.7e-05) | 6323 f, 441.2 s (CFL 0.5, T 0.09, err 4.6e-05) | 7461 f, 517.7 s (CFL 0.5, T 0.09, err 4.7e-05) | 7440 f, 330.2 s (CFL 0.5, T 0.09, err 4.6e-05) | none | none | none | none | 12335 f, 273.0 s (CFL 0.5, T 0.09, err 4.6e-05) | 12485 f, 230.4 s (CFL 0.5, T 0.09, err 4.6e-05) | 7676 f, 190.8 s (CFL 0.5, T 0.09, err 4.6e-05) | 16644 f, 58.6 s (own h, T 5.96, err 6.0e-07) | none |
| 1e-05 | 16017 f, 958.9 s (CFL 0.25, T 0.05, err 7.5e-06) | 15974 f, 146.9 s (CFL 0.25, T 0.05, err 7.6e-06) | 24692 f, 210.9 s (CFL 0.25, T 0.05, err 7.5e-06) | 15244 f, 824.5 s (CFL 0.25, T 0.05, err 7.8e-06) | 10220 f, 63.6 s (CFL 0.25, T 0.05, err 7.6e-06) | 10177 f, 432.5 s (CFL 0.25, T 0.05, err 7.7e-06) | 10177 f, 321.9 s (CFL 0.25, T 0.05, err 7.7e-06) | 12754 f, 470.7 s (CFL 0.25, T 0.05, err 7.7e-06) | 12067 f, 272.0 s (CFL 0.25, T 0.05, err 7.7e-06) | none | none | none | none | 19839 f, 358.8 s (CFL 0.25, T 0.05, err 7.5e-06) | 19753 f, 262.1 s (CFL 0.25, T 0.05, err 7.6e-06) | 12754 f, 283.9 s (CFL 0.25, T 0.05, err 7.7e-06) | 16644 f, 58.6 s (own h, T 5.96, err 6.0e-07) | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F3adk2F2, CFL 1, T 0.186, 5.96e-04, 752, 34.9 | 8.79e-08, 3111, 12.2 | 1.52e-02, 126, 4.0 | 0.24 | 2.87 |
| 1e-03 | F3adk2F2, CFL 1, T 0.186, 5.96e-04, 752, 34.9 | 8.79e-08, 3111, 12.2 | 1.52e-02, 126, 4.0 | 0.24 | 2.87 |
| 1e-04 | F3adk2F1, CFL 0.5, T 0.093, 4.66e-05, 567, 32.5 | 4.54e-08, 1557, 6.0 | 7.92e-03, 66, 2.3 | 0.36 | 5.42 |
| 1e-05 | F3adk2F1, CFL 0.25, T 0.047, 7.70e-06, 474, 20.1 | 2.83e-08, 780, 3.1 | 3.99e-03, 33, 1.2 | 0.61 | 6.59 |

## sod_h0

periodic double Sod shock tube on the E13 1D mirror (gamma = 5/3, R = 0.6, N = 128, dx = 1/128): rho = 1, p = 1 for 0.25 <= x < 0.75, rho = 0.125, p = 0.1 elsewhere, u = 0 (two Riemann problems; periodic BCs as the rest of the mirror); linear-weight f, no limiter, no positivity clipping; tau_in 3e-3 (production flow-case value: a shock problem is a flow case); heat ratio 0.  N = 128, dx = 1/128, kap0 = 0, heat ratio 0, Mach 0, max(c+|u|) = 1.2910, h_RK3 = 5.4464e-03 (h_ac 5.4464e-03, h_heat inf).  Reference: hb = 1.8911e-04 = 0.0347 h_RK3, 31744 base steps, e_ref at T(CFL 32) 1.18e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 0.28 | 1.513e-03 | 0.047 | STABLE | 7.13e-04 |  | 788 | 26.1 | 0.4 | 2.80 | 3.3 (4) | 0 | 2 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 0.5 | 0.56 | 3.026e-03 | 0.094 | STABLE | 2.22e-03 |  | 1291 | 42.8 | 0.7 | 3.93 | 4.2 (6) | 0 | 4 | E1:30 | H | 0 / 0 / 0 / 0 |
| H | 1 | 1.11 | 6.052e-03 | 0.188 | failed at step 5: floor | - |  | 580 | 113.8 | 0.4 | 7.20 | 6.8 (10) | 0 | 1 | E1:4,FAIL_floor_gt_1e-3:1 | H | 0 / 0 / 0 / 0 |
| H | 2 | 2.22 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 19 | 2.0 | 0.0 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 0 / 0 / 0 / 0 |
| H | 4 | 4.44 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 31 | 2.0 | 0.0 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 0 / 0 / 0 / 0 |
| H | 8 | 8.89 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 58 | 2.0 | 0.0 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 0 / 0 / 0 / 0 |
| H | 16 | 17.78 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 112 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 0 / 0 / 0 / 0 |
| H | 32 | 35.56 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 220 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 0 / 0 / 0 / 0 |
| F1 | 0.25 | 0.28 | 1.513e-03 | 0.047 | STABLE | 7.14e-04 |  | 672 | 22.2 | 1.0 | 2.80 | 2.6 (3) | 0 | 2 | E1:30 | F1(S0.001) | 0 / 438 / 876 / 0 |
| F1 | 0.5 | 0.56 | 3.026e-03 | 0.094 | STABLE | 2.22e-03 |  | 1085 | 35.9 | 3.7 | 3.93 | 3.3 (4) | 0 | 4 | E1:30 | F1(S0.001) | 0 / 780 / 1560 / 0 |
| F1 | 1 | 1.11 | 6.052e-03 | 0.188 | failed at step 5: floor | - |  | 398 | 77.4 | 4.1 | 7.20 | 4.2 (7) | 0 | 1 | E1:4,FAIL_floor_gt_1e-3:1 | F1(S0.001) | 0 / 304 / 914 / 0 |
| F1 | 2 | 2.22 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 19 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 0 / 0 / 0 / 0 |
| F1 | 4 | 4.44 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 31 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 0 / 0 / 0 / 0 |
| F1 | 8 | 8.89 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 58 | 2.0 | 0.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 0 / 0 / 0 / 0 |
| F1 | 16 | 17.78 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 112 | 2.0 | 0.3 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 0 / 0 / 0 / 0 |
| F1 | 32 | 35.56 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 220 | 2.0 | 0.8 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 0 / 0 / 0 / 0 |
| F2 | 0.25 | 0.28 | 1.513e-03 | 0.047 | STABLE | 7.13e-04 |  | 654 | 21.6 | 1.7 | 2.80 | 2.5 (3) | 0 | 2 | E1:30 | F2(S0.001) | 0 / 420 / 1632 / 0 |
| F2 | 0.5 | 0.56 | 3.026e-03 | 0.094 | STABLE | 2.22e-03 |  | 985 | 32.6 | 11.4 | 3.93 | 2.9 (4) | 0 | 4 | E1:30 | F2(S0.001) | 0 / 680 / 3314 / 0 |
| F2 | 1 | 1.11 | 6.052e-03 | 0.188 | failed at step 5: floor | - |  | 358 | 69.4 | 6.2 | 7.20 | 3.7 (7) | 0 | 1 | E1:4,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 0 / 264 / 1504 / 0 |
| F2 | 2 | 2.22 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 19 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 0 / 0 / 0 / 0 |
| F2 | 4 | 4.44 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 31 | 2.0 | 0.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 0 / 0 / 0 / 0 |
| F2 | 8 | 8.89 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 58 | 2.0 | 0.3 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 0 / 0 / 0 / 0 |
| F2 | 16 | 17.78 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 112 | 2.0 | 0.4 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 0 / 0 / 0 / 0 |
| F2 | 32 | 35.56 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 220 | 2.0 | 0.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F1 | 0.25 | 0.28 | 1.513e-03 | 0.047 | STABLE | 7.14e-04 |  | 672 | 22.2 | 1.8 | 2.80 | 2.6 (3) | 0 | 2 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 876 / 1752 / 438 |
| F3adk2F1 | 0.5 | 0.56 | 3.026e-03 | 0.094 | STABLE | 2.22e-03 |  | 1087 | 36.0 | 14.8 | 3.93 | 3.3 (4) | 0 | 4 | E1:30 | F3ad[ad]-k2-F1(S0.001) | 0 / 1564 / 3128 / 782 |
| F3adk2F1 | 1 | 1.11 | 6.052e-03 | 0.188 | failed at step 5: floor | - |  | 398 | 77.4 | 6.9 | 7.20 | 4.2 (7) | 0 | 1 | E1:4,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 608 / 1826 / 304 |
| F3adk2F1 | 2 | 2.22 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 19 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F1 | 4 | 4.44 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 31 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F1 | 8 | 8.89 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 58 | 2.0 | 0.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F1 | 16 | 17.78 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 112 | 2.0 | 0.4 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F1 | 32 | 35.56 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 220 | 2.0 | 0.7 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F2 | 0.25 | 0.28 | 1.513e-03 | 0.047 | STABLE | 7.13e-04 |  | 654 | 21.6 | 6.9 | 2.80 | 2.5 (3) | 0 | 2 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 840 / 3262 / 420 |
| F3adk2F2 | 0.5 | 0.56 | 3.026e-03 | 0.094 | STABLE | 2.22e-03 |  | 985 | 32.6 | 35.0 | 3.93 | 2.9 (4) | 0 | 4 | E1:30 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 1360 / 6622 / 680 |
| F3adk2F2 | 1 | 1.11 | 6.052e-03 | 0.188 | failed at step 5: floor | - |  | 358 | 69.4 | 12.6 | 7.20 | 3.7 (7) | 0 | 1 | E1:4,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 528 / 3010 / 264 |
| F3adk2F2 | 2 | 2.22 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 19 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F2 | 4 | 4.44 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 31 | 2.0 | 0.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F2 | 8 | 8.89 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 58 | 2.0 | 0.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F2 | 16 | 17.78 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 112 | 2.0 | 0.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 0 / 0 / 0 |
| F3adk2F2 | 32 | 35.56 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 220 | 2.0 | 0.7 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 0 / 0 / 0 / 0 |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.047 | nonfinite at step 1 | ok, 2.48e-03 / 93 / 0.37 | ok, 2.48e-03 / 93 / 0 / 0.31 | nonfinite at step 1 | 8.35e-06 |
| 0.5 | 0.094 | nonfinite at step 1 | ok, 1.12e-02 / 93 / 0.29 | ok, 1.12e-02 / 93 / 0 / 0.36 | nonfinite at step 1 | 6.33e-06 |
| 1 | 0.188 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 6.34e-06 |
| 2 | 0.375 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 4.36e-06 |
| 4 | 0.750 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 3.77e-06 |
| 8 | 1.501 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 8.80e-06 |
| 16 | 3.002 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 6.85e-06 |
| 32 | 6.003 | nonfinite at step 1 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 1.18e-05 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | H | F1 | F2 | F3adk2F1 | F3adk2F2 | RK3 | split |
|---|---|---|---|---|---|---|---|
| 1e-02 | 13764 f, 7.5 s (CFL 0.5, T 0.09, err 2.2e-03) | 11567 f, 39.0 s (CFL 0.5, T 0.09, err 2.2e-03) | 10501 f, 121.0 s (CFL 0.5, T 0.09, err 2.2e-03) | 11589 f, 157.5 s (CFL 0.5, T 0.09, err 2.2e-03) | 10501 f, 373.0 s (CFL 0.5, T 0.09, err 2.2e-03) | 1983 f, 8.0 s (CFL 0.25, T 0.05, err 2.5e-03) | 1983 f, 6.6 s (CFL 0.25, T 0.05, err 2.5e-03) |
| 1e-03 | 16802 f, 8.3 s (CFL 0.25, T 0.05, err 7.1e-04) | 14329 f, 20.7 s (CFL 0.25, T 0.05, err 7.1e-04) | 13945 f, 37.2 s (CFL 0.25, T 0.05, err 7.1e-04) | 14329 f, 38.1 s (CFL 0.25, T 0.05, err 7.1e-04) | 13945 f, 147.2 s (CFL 0.25, T 0.05, err 7.1e-04) | none | none |
| 1e-04 | none | none | none | none | none | none | none |
| 1e-05 | none | none | none | none | none | none | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | f ratio ours/RK3 | wall ratio ours/RK3 |
|---|---|---|---|---|---|
| 1e-02 | F2, CFL 0.5, T 0.094, 2.22e-03, 985, 11.4 | pending | pending | - | - |
| 1e-03 | F2, CFL 0.25, T 0.047, 7.13e-04, 654, 1.7 | pending | pending | - | - |
| 1e-04 | none | | | | |
| 1e-05 | none | | | | |

## sod_h30

periodic double Sod shock tube on the E13 1D mirror (gamma = 5/3, R = 0.6, N = 128, dx = 1/128): rho = 1, p = 1 for 0.25 <= x < 0.75, rho = 0.125, p = 0.1 elsewhere, u = 0 (two Riemann problems; periodic BCs as the rest of the mirror); linear-weight f, no limiter, no positivity clipping; tau_in 3e-3 (production flow-case value: a shock problem is a flow case); heat ratio 30.  N = 128, dx = 1/128, kap0 = 0.007729, heat ratio 30, Mach 0, max(c+|u|) = 1.2910, h_RK3 = 1.8155e-04 (h_ac 5.4464e-03, h_heat 1.8155e-04).  Reference: hb = 4.4497e-05 = 0.2451 h_RK3, 134912 base steps, e_ref at T(CFL 32) 6.54e-05.


### Our scheme, per arm and CFL (30 steps; T = 31 dt)

| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | 0.25 | 8.33 | 1.513e-03 | 0.047 | failed at step 5: floor | - |  | 220 | 33.4 | 0.6 | 6.20 | 1.5 (3) | 0 | 8 | E1:4,FAIL_floor_gt_1e-3:1 | H | 4056 / 0 / 0 / 0 |
| H | 0.5 | 16.67 | 3.026e-03 | 0.094 | failed at step 1: floor | - |  | 145 | 41.0 | 0.3 | 6.00 | 2.2 (3) | 0 | 1 | FAIL_floor_gt_1e-3:1 | H | 1350 / 0 / 0 / 0 |
| H | 1 | 33.33 | 6.052e-03 | 0.188 | failed at step 1: non-finite | - |  | 217 | 14.0 | 0.2 | 1.00 | 5.0 (5) | 0 | 0 | nonfinite:1 | H | 766 / 0 / 0 / 0 |
| H | 2 | 66.67 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 406 | 2.0 | 0.3 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 91 / 0 / 0 / 0 |
| H | 4 | 133.33 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 805 | 2.0 | 0.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 120 / 0 / 0 / 0 |
| H | 8 | 266.67 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 1606 | 2.0 | 5.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 94 / 0 / 0 / 0 |
| H | 16 | 533.33 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 3205 | 2.0 | 14.0 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 99 / 0 / 0 / 0 |
| H | 32 | 1066.67 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 6406 | 2.0 | 24.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | H | 116 / 0 / 0 / 0 |
| F1 | 0.25 | 8.33 | 1.513e-03 | 0.047 | failed at step 6: floor | - |  | 232 | 29.8 | 0.9 | 5.50 | 1.5 (3) | 0 | 8 | E1:5,FAIL_floor_gt_1e-3:1 | F1(S0.001) | 4381 / 100 / 200 / 0 |
| F1 | 0.5 | 16.67 | 3.026e-03 | 0.094 | failed at step 1: floor | - |  | 129 | 25.0 | 0.3 | 3.00 | 2.7 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F1(S0.001) | 854 / 16 / 32 / 0 |
| F1 | 1 | 33.33 | 6.052e-03 | 0.188 | failed at step 1: non-finite | - |  | 229 | 26.0 | 0.4 | 2.00 | 5.0 (5) | 0 | 0 | nonfinite:1 | F1(S0.001) | 1475 / 20 / 60 / 0 |
| F1 | 2 | 66.67 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 406 | 2.0 | 0.3 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 91 / 0 / 0 / 0 |
| F1 | 4 | 133.33 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 805 | 2.0 | 2.0 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 120 / 0 / 0 / 0 |
| F1 | 8 | 266.67 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 1606 | 2.0 | 4.8 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 94 / 0 / 0 / 0 |
| F1 | 16 | 533.33 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 3205 | 2.0 | 10.3 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 99 / 0 / 0 / 0 |
| F1 | 32 | 1066.67 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 6406 | 2.0 | 16.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F1(S0.001) | 116 / 0 / 0 / 0 |
| F2 | 0.25 | 8.33 | 1.513e-03 | 0.047 | failed at step 9: floor | - |  | 316 | 29.2 | 1.1 | 5.56 | 1.4 (3) | 0 | 12 | E1:8,FAIL_floor_gt_1e-3:1 | F2(S0.001) | 6275 / 144 / 560 / 0 |
| F2 | 0.5 | 16.67 | 3.026e-03 | 0.094 | failed at step 1: floor | - |  | 135 | 31.0 | 0.2 | 4.00 | 2.5 (4) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F2(S0.001) | 1055 / 20 / 80 / 0 |
| F2 | 1 | 33.33 | 6.052e-03 | 0.188 | failed at step 1: non-finite | - |  | 223 | 20.0 | 0.3 | 1.00 | 8.0 (8) | 0 | 0 | nonfinite:1 | F2(S0.001) | 1181 / 16 / 80 / 0 |
| F2 | 2 | 66.67 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 406 | 2.0 | 0.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 91 / 0 / 0 / 0 |
| F2 | 4 | 133.33 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 805 | 2.0 | 0.4 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 120 / 0 / 0 / 0 |
| F2 | 8 | 266.67 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 1606 | 2.0 | 3.7 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 94 / 0 / 0 / 0 |
| F2 | 16 | 533.33 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 3205 | 2.0 | 6.8 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 99 / 0 / 0 / 0 |
| F2 | 32 | 1066.67 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 6406 | 2.0 | 14.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F2(S0.001) | 116 / 0 / 0 / 0 |
| F3adk2F1 | 0.25 | 8.33 | 1.513e-03 | 0.047 | failed at step 7: floor | - |  | 256 | 29.0 | 3.9 | 6.00 | 1.2 (3) | 0 | 10 | E1:6,FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 8761 / 208 / 416 / 104 |
| F3adk2F1 | 0.5 | 16.67 | 3.026e-03 | 0.094 | failed at step 1: floor | - |  | 137 | 33.0 | 2.4 | 5.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 1999 / 40 / 80 / 20 |
| F3adk2F1 | 1 | 33.33 | 6.052e-03 | 0.188 | failed at step 1: floor | - |  | 228 | 25.0 | 2.3 | 2.00 | 4.5 (5) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[ad]-k2-F1(S0.001) | 2503 / 36 / 108 / 18 |
| F3adk2F1 | 2 | 66.67 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 406 | 2.0 | 1.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 91 / 0 / 0 / 0 |
| F3adk2F1 | 4 | 133.33 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 805 | 2.0 | 2.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 120 / 0 / 0 / 0 |
| F3adk2F1 | 8 | 266.67 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 1606 | 2.0 | 4.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 94 / 0 / 0 / 0 |
| F3adk2F1 | 16 | 533.33 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 3205 | 2.0 | 8.6 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 99 / 0 / 0 / 0 |
| F3adk2F1 | 32 | 1066.67 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 6406 | 2.0 | 15.2 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[ad]-k2-F1(S0.001) | 116 / 0 / 0 / 0 |
| F3adk2F2 | 0.25 | 8.33 | 1.513e-03 | 0.047 | failed at step 19: floor | - |  | 598 | 28.7 | 18.3 | 5.79 | 1.3 (3) | 0 | 15 | E1:18,FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 23296 / 572 / 2404 / 286 |
| F3adk2F2 | 0.5 | 16.67 | 3.026e-03 | 0.094 | failed at step 1: floor | - |  | 137 | 33.0 | 2.1 | 5.00 | 2.0 (3) | 0 | 0 | FAIL_floor_gt_1e-3:1 | F3ad[dop_ad]-k2-F2(S0.001) | 1981 / 40 / 160 / 20 |
| F3adk2F2 | 1 | 33.33 | 6.052e-03 | 0.188 | failed at step 1: non-finite | - |  | 229 | 26.0 | 2.9 | 1.00 | 11.0 (11) | 0 | 0 | nonfinite:1 | F3ad[dop_ad]-k2-F2(S0.001) | 3162 / 44 / 220 / 22 |
| F3adk2F2 | 2 | 66.67 | 1.210e-02 | 0.375 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 406 | 2.0 | 1.1 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 91 / 0 / 0 / 0 |
| F3adk2F2 | 4 | 133.33 | 2.421e-02 | 0.750 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 805 | 2.0 | 2.7 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 120 / 0 / 0 / 0 |
| F3adk2F2 | 8 | 266.67 | 4.841e-02 | 1.501 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 1606 | 2.0 | 4.8 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 94 / 0 / 0 / 0 |
| F3adk2F2 | 16 | 533.33 | 9.682e-02 | 3.002 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 3205 | 2.0 | 9.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 99 / 0 / 0 / 0 |
| F3adk2F2 | 32 | 1066.67 | 1.936e-01 | 6.003 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | - |  | 6406 | 2.0 | 17.5 | 0.00 | - (None) | 0 | 0 | nonfinite_before_solve:1 | F3ad[dop_ad]-k2-F2(S0.001) | 116 / 0 / 0 / 0 |

### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)

| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |
|---|---|---|---|---|---|---|
| 0.25 | 0.047 | nonfinite at step 243 | nonfinite at step 1 | ok, 1.07e-02 / 93 / 5769 / 3.67 | nonfinite at step 1 | 2.12e-06 |
| 0.5 | 0.094 | nonfinite at step 243 | nonfinite at step 1 | ok, 2.83e-02 / 93 / 8729 / 4.86 | nonfinite at step 1 | 1.37e-06 |
| 1 | 0.188 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 1.92e-03 |
| 2 | 0.375 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 2.47e-04 |
| 4 | 0.750 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 6.03e-05 |
| 8 | 1.501 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 2.04e-05 |
| 16 | 3.002 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 2.21e-05 |
| 32 | 6.003 | nonfinite at step 243 | nonfinite at step 1 | not_run: ladder dt above the split's acoustic max (CFL 0.9) | nonfinite at step 1 | 6.54e-05 |

### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED wall s / T; error at that cell's own end time T, listed; horizons differ between cells)

| target | RK3 | split |
|---|---|---|
| 1e-02 | 16585 f, 54.7 s (own h, T 0.02, err 9.3e-03) | none |
| 1e-03 | none | none |
| 1e-04 | none | none |
| 1e-05 | none | none |

### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)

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
| wave_rest_h0 | F2 | 16 | 4 | 32: floor at step 7 |
| wave_rest_h0 | F3adk2F1 | 16 | 4 | 32: floor at step 8 |
| wave_rest_h0 | F3adk2F2 | 16 | 4 | 32: floor at step 7 |
| wave_rest_h30 | H | 1 | 1 | 2: floor at step 1 |
| wave_rest_h30 | H+nokept | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | H+recompute | 1 | 1 | 2: floor at step 1 |
| wave_rest_h30 | H+cs | 1 | 1 | 2: floor at step 1 |
| wave_rest_h30 | F1 | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F2 | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F3adk2F1 | 0.5 | 0.5 | 1: floor at step 1 |
| wave_rest_h30 | F3adk2F1+nokept | 0.5 | 0.5 | 1: floor at step 1 |
| wave_rest_h30 | F3adk2F1+recompute | 0.5 | 0.5 | 1: floor at step 1 |
| wave_rest_h30 | F3adk2F2 | 2 | 2 | 1: floor at step 1 |
| wave_rest_h30 | F1S6+tc | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F2S6+tc | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F3adk2F1S6+tc | 2 | 2 | 1: floor at step 1 |
| wave_rest_h30 | F3adk2F2S6+tc | 2 | 2 | 1: floor at step 1 |
| wave_rest_h30 | Hcg10+tc | 1 | 1 | 2: floor at step 1 |
| wave_rest_h30 | Hcg10+nokept+tc | 2 | 2 | 4: floor at step 1 |
| wave_rest_h30 | F3adk2F1cg10+nokept+tc | 4 | 4 | 1: floor at step 1 |
| wave_rest_h1000 | H | 0.25 | 0.25 | 0.5: floor at step 18 |
| wave_rest_h1000 | H+nokept | 0.25 | 0.25 | 0.5: floor at step 29 |
| wave_rest_h1000 | H+recompute | 0.25 | 0.25 | 0.5: floor at step 3 |
| wave_rest_h1000 | H+cs | - | - | 0.25: floor at step 25 |
| wave_rest_h1000 | F1 | - | - | 0.25: floor at step 26 |
| wave_rest_h1000 | F2 | 0.25 | 0.25 | 0.5: floor at step 5 |
| wave_rest_h1000 | F3adk2F1 | 1 | 1 | 2: floor at step 1 |
| wave_rest_h1000 | F3adk2F2 | 0.25 | 0.25 | 0.5: floor at step 26 |
| wave_rest_h1000 | Hcg10+tc | - | - | 0.25: floor at step 2 |
| spot_rest_h30 | H | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | H+nokept | 2 | 2 | 4: floor at step 1 |
| spot_rest_h30 | H+recompute | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | H+cs | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | F1 | 2 | 2 | 1: floor at step 2 |
| spot_rest_h30 | F2 | 2 | 2 | 1: floor at step 2 |
| spot_rest_h30 | F3adk2F1 | 0.5 | 0.5 | 1: floor at step 1 |
| spot_rest_h30 | F3adk2F1+nokept | 2 | 2 | 1: floor at step 1 |
| spot_rest_h30 | F3adk2F1+recompute | 0.5 | 0.5 | 1: floor at step 1 |
| spot_rest_h30 | F3adk2F2 | 2 | 2 | 1: floor at step 1 |
| spot_rest_h30 | F1S6+tc | 2 | 2 | 1: floor at step 2 |
| spot_rest_h30 | F2S6+tc | 2 | 2 | 1: floor at step 2 |
| spot_rest_h30 | F3adk2F1S6+tc | - | - | 1: floor at step 1 |
| spot_rest_h30 | F3adk2F2S6+tc | 2 | 2 | 1: floor at step 1 |
| spot_rest_h30 | Hcg10+tc | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | Hcg10+nokept+tc | 1 | 1 | 2: floor at step 1 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 0.5 | 0.5 | 1: floor at step 1 |
| wave_m03_h0 | H | 8 | 4 | 16: floor at step 2 |
| wave_m03_h0 | H+nokept | 4 | 2 | 8: floor at step 1 |
| wave_m03_h0 | H+recompute | 8 | 4 | 16: floor at step 2 |
| wave_m03_h0 | H+nokept+tc | 4 | 2 | 8: floor at step 1 |
| wave_m03_h0 | F1 | 16 | 4 | 32: cell wall cap at step 25 |
| wave_m03_h0 | F2 | 32 | 4 | none |
| wave_m03_h0 | F3adk2F1 | 32 | 4 | none |
| wave_m03_h0 | F3adk2F2 | 32 | 4 | none |
| wave_m03_h0 | F1S6+tc | 16 | 4 | none |
| wave_m03_h0 | F2S6+tc | 16 | 4 | none |
| wave_m03_h0 | F3adk2F1S6+tc | 16 | 4 | none |
| wave_m03_h0 | F3adk2F2S6+tc | 16 | 4 | none |
| wave_m03_h30 | H | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | H+nokept | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | H+recompute | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | H+cs | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F1 | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F2 | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F3adk2F1 | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F3adk2F1+nokept | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F3adk2F1+recompute | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F3adk2F2 | 2 | 2 | 4: floor at step 1 |
| wave_m03_h30 | F1S6+tc | 2 | 1 | 4: floor at step 1 |
| wave_m03_h30 | F2S6+tc | 2 | 2 | 4: floor at step 3 |
| wave_m03_h30 | F3adk2F1S6+tc | 2 | 1 | 4: floor at step 1 |
| wave_m03_h30 | F3adk2F2S6+tc | 4 | 4 | 8: floor at step 1 |
| wave_m03_h30 | Hcg10+tc | 1 | 1 | 2: floor at step 1 |
| wave_m03_h30 | Hcg10+nokept+tc | 1 | 1 | 2: floor at step 1 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 2 | 1 | 4: floor at step 1 |
| wave_m07_h0 | H | 8 | 4 | 16: pass cap at step 2 |
| wave_m07_h0 | F1 | 8 | 4 | 16: cell wall cap at step 27 |
| wave_m07_h0 | F2 | 32 | 4 | none |
| wave_m07_h0 | F3adk2F1 | 16 | 4 | 32: cell wall cap at step 23 |
| wave_m07_h0 | F3adk2F2 | 32 | 4 | none |
| wave_m07_h30 | H | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | H+nokept | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | H+recompute | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | H+cs | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F1 | 1 | 1 | 2: floor at step 3 |
| wave_m07_h30 | F2 | 1 | 1 | 2: floor at step 2 |
| wave_m07_h30 | F3adk2F1 | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F3adk2F1+nokept | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F3adk2F1+recompute | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F3adk2F2 | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F1S6+tc | 1 | 1 | 2: non-finite at step 19 |
| wave_m07_h30 | F2S6+tc | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F3adk2F1S6+tc | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | F3adk2F2S6+tc | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | Hcg10+tc | 2 | 2 | 4: floor at step 1 |
| wave_m07_h30 | Hcg10+nokept+tc | 2 | 2 | 4: floor at step 5 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 2 | 1 | 4: floor at step 1 |
| spot_m03_h30 | H | 1 | 1 | 2: floor at step 1 |
| spot_m03_h30 | H+nokept | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | H+recompute | 1 | 1 | 2: floor at step 1 |
| spot_m03_h30 | F1 | 1 | 1 | 2: floor at step 1 |
| spot_m03_h30 | F2 | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | F3adk2F1 | 1 | 1 | 2: floor at step 22 |
| spot_m03_h30 | F3adk2F1+nokept | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | F3adk2F1+recompute | 1 | 1 | 2: floor at step 21 |
| spot_m03_h30 | F3adk2F2 | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | F1S6+tc | 1 | 1 | 2: floor at step 1 |
| spot_m03_h30 | F2S6+tc | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | F3adk2F1S6+tc | 2 | 1 | 4: floor at step 1 |
| spot_m03_h30 | F3adk2F2S6+tc | 2 | 2 | 4: floor at step 1 |
| spot_m03_h30 | Hcg10+tc | 1 | 1 | 2: floor at step 2 |
| spot_m03_h30 | Hcg10+nokept+tc | 1 | 1 | 2: floor at step 2 |
| spot_m03_h30 | F3adk2F1cg10+nokept+tc | 2 | 2 | 4: floor at step 1 |
| sod_h0 | H | 0.5 | 0.5 | 1: floor at step 5 |
| sod_h0 | F1 | 0.5 | 0.5 | 1: floor at step 5 |
| sod_h0 | F2 | 0.5 | 0.5 | 1: floor at step 5 |
| sod_h0 | F3adk2F1 | 0.5 | 0.5 | 1: floor at step 5 |
| sod_h0 | F3adk2F2 | 0.5 | 0.5 | 1: floor at step 5 |
| sod_h30 | H | - | - | 0.25: floor at step 5 |
| sod_h30 | F1 | - | - | 0.25: floor at step 6 |
| sod_h30 | F2 | - | - | 0.25: floor at step 9 |
| sod_h30 | F3adk2F1 | - | - | 0.25: floor at step 7 |
| sod_h30 | F3adk2F2 | - | - | 0.25: floor at step 19 |

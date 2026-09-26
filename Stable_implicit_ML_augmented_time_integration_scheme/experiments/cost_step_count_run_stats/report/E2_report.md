# E2 cost inventory: report (numbers only)

Assembled 2026-09-26T17:39:51+00:00 from `results`. Planned entries 1294, recorded 1294 (planned+recorded 1294), unplanned recorded 0. Status counts: {"ok": 1292, "not_converged": 2}. First/last entry finished (UTC): 2026-09-26T00:33:46+00:00 / 2026-09-26T07:36:07+00:00.

Definitions of the derived columns: ratio_to_f_M1_M2 = mean_ms / mean_ms(M1 'f', set C, same state+grid, limiters = row's for C/E/A, lane for G/V); ratio_to_f_M5_M6 = wall per GMRES iteration (ms) / t_f(C, lane limiters, same state; row grid if an M1 row exists there, else 128^3); ratio_to_f_M7 = total Newton wall (ms) / t_f(C, lane limiters, same state; grid rule as M5); ratio_to_f_M8 = mean_ms / t_f(C, lane limiters) of H1 (128^3; grid rule as M5); z_L_M5_M6_M7 = h_mult * h_RK3 * |lambda_max(J_G)| (M4 power_JG, same state and grid); ratio_stable_over_stock = mean_ms(*_stable_tangent row) / mean_ms(stock row, same key and base variant); jvp_rule_provenance = recorded | code without stable-tangent path (deployed before 2026-09-26) | no JAX residual (archived-run baseline) | pending.

## States (Section 3)

Lanes: H = Q10 (`blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2`), B = C3_mu1em6 (`blast_g1.667_kappa0.216T3_mu1e-6_T01e-3`), T = E1 HIT case with E1 'weno' numerics (10 RK3 steps). Runs: Q10 64: N64_t1.2; Q10 128: N128_t1.1; C3 64: N64_t1.2; C3 128: N128_t1.2.

| state | t | dx | h_RK3 | max kappa/(rho c_v) | max(|v|+c) | lambda_diff | lambda_ac | lambda_diff/lambda_ac | max Mach | limiters (lane) | verified | #failed checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_64 | 1.1000093 | 0.01562 | 1.115e-05 | 1.825 | 0.8659 | 8.969e+04 | 166.3 | 539.5 | 1.269 | on | yes | 0 |
| H1_128 | 1.100002 | 0.007812 | 2.802e-06 | 1.815 | 0.8661 | 3.569e+05 | 332.6 | 1073 | 1.274 | on | yes | 0 |
| H2_64 | 0.55001766 | 0.01562 | 2.263e-05 | 0.8988 | 0.858 | 4.418e+04 | 164.7 | 268.2 | 1.265 | on | yes | 0 |
| H2_128 | 0.55000035 | 0.007812 | 5.72e-06 | 0.8893 | 0.8585 | 1.748e+05 | 329.7 | 530.4 | 1.273 | on | yes | 0 |
| B1_64 | 0.020122272 | 0.01562 | 0.0003182 | 0.06393 | 0.8672 | 3142 | 166.5 | 18.87 | 0.4452 | on | yes | 0 |
| B1_128 | 0.020054463 | 0.007812 | 7.973e-05 | 0.06379 | 0.8489 | 1.254e+04 | 326 | 38.48 | 0.5421 | on | yes | 0 |
| B2_64 | 0.50206807 | 0.01562 | 0.004334 | 0.004695 | 0.4016 | 230.8 | 77.1 | 2.993 | 1.2 | on | yes | 0 |
| B2_128 | 0.50075758 | 0.007812 | 0.001011 | 0.005029 | 0.4164 | 988.7 | 159.9 | 6.184 | 1.22 | on | yes | 0 |
| T1_64 | 0.041400323 | 0.09817 | 0.004135 | 0.005678 | 5.059 | 7.069 | 154.6 | 0.04572 | 1.024 | none | yes | 0 |
| T1_128 | 0.019853431 | 0.04909 | 0.001987 | 0.005507 | 5.55 | 27.42 | 339.2 | 0.08084 | 1.219 | none | yes | 0 |

lambda_diff = 12 max[kappa/(rho c_v)]/dx^2; lambda_ac = 3 max(|v|+c)/dx (|v| = magnitude).

## (i) t/t_f per term set (M1) and JVP variants (M2), 128^3

| state | N | M | set | lim | variant | jvp_rule | mean ms | std ms | min ms | compile s | peak GB | t/t_f | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 128 | M1 | C | on | f | stock_jvp | 43.16 | 0.2821 | 42.95 | 12.25 | 2.88 | 1 | ok |
| H1 | 128 | M1 | C | on | f_noheater | stock_jvp | 43.12 | 0.1449 | 43.02 | 11.7 | 2.88 | 0.999 | ok |
| H1 | 128 | M1 | C | off | f | stock_jvp | 32.58 | 0.09625 | 32.42 | 9.307 | 1.982 | 1 | ok |
| H1 | 128 | M1 | C | off | f_noheater | stock_jvp | 32.43 | 0.1168 | 32.17 | 8.177 | 1.982 | 0.9955 | ok |
| H1 | 128 | M1 | E | on | f | stock_jvp | 43.61 | 0.1955 | 43.37 | 18.58 | 2.606 | 1.01 | ok |
| H1 | 128 | M1 | E | off | f | stock_jvp | 32.44 | 0.09657 | 32.33 | 8.387 | 1.894 | 0.9956 | ok |
| H1 | 128 | M1 | G | on | f | stock_jvp | 0.9712 | 0.06579 | 0.926 | 2.043 | 1.029 | 0.0225 | ok |
| H1 | 128 | M1 | A | on | f | stock_jvp | 38.07 | 0.4329 | 37.12 | 15.77 | 3.092 | 0.8821 | ok |
| H1 | 128 | M1 | A | off | f | stock_jvp | 23.17 | 0.03716 | 23.07 | 3.818 | 1.467 | 0.7113 | ok |
| H1 | 128 | M1 | V | on | f | stock_jvp | 2.631 | 0.0451 | 2.606 | 1.453 | 1.066 | 0.06095 | ok |
| H2 | 128 | M1 | C | on | f | stock_jvp | 44.55 | 0.5772 | 44.24 | 20.32 | 2.88 | 1 | ok |
| H2 | 128 | M1 | C | on | f_noheater | stock_jvp | 44.58 | 0.5094 | 44.17 | 19.49 | 2.88 | 1.001 | ok |
| H2 | 128 | M1 | C | off | f | stock_jvp | 32.71 | 0.2429 | 32.51 | 9.51 | 1.982 | 1 | ok |
| H2 | 128 | M1 | C | off | f_noheater | stock_jvp | 32.64 | 0.07747 | 32.5 | 8.184 | 1.982 | 0.9977 | ok |
| H2 | 128 | M1 | E | on | f | stock_jvp | 45.07 | 0.1638 | 44.95 | 18.51 | 2.606 | 1.012 | ok |
| H2 | 128 | M1 | E | off | f | stock_jvp | 32.92 | 0.2792 | 32.75 | 15.51 | 1.894 | 1.006 | ok |
| H2 | 128 | M1 | G | on | f | stock_jvp | 0.9483 | 0.05144 | 0.9234 | 2.033 | 1.029 | 0.02129 | ok |
| H2 | 128 | M1 | A | on | f | stock_jvp | 37.84 | 0.6006 | 36.85 | 8.861 | 3.092 | 0.8495 | ok |
| H2 | 128 | M1 | A | off | f | stock_jvp | 23.34 | 0.04598 | 23.26 | 3.812 | 1.484 | 0.7136 | ok |
| H2 | 128 | M1 | V | on | f | stock_jvp | 2.705 | 0.1102 | 2.634 | 1.98 | 1.066 | 0.06073 | ok |
| B1 | 128 | M1 | C | on | f | stock_jvp | 44.3 | 0.2732 | 43.94 | 11.8 | 2.796 | 1 | ok |
| B1 | 128 | M1 | C | off | f | stock_jvp | 33.59 | 0.276 | 33.23 | 16 | 1.898 | 1 | ok |
| B1 | 128 | M1 | E | on | f | stock_jvp | 45.4 | 0.1673 | 45.23 | 18.55 | 2.606 | 1.025 | ok |
| B1 | 128 | M1 | E | off | f | stock_jvp | 33.33 | 0.2588 | 32.95 | 16.2 | 1.894 | 0.9922 | ok |
| B1 | 128 | M1 | G | on | f | stock_jvp | 0.9478 | 0.05248 | 0.9227 | 2.031 | 1.029 | 0.0214 | ok |
| B1 | 128 | M1 | A | on | f | stock_jvp | 37.29 | 0.1721 | 37.01 | 9.035 | 3.075 | 0.8418 | ok |
| B1 | 128 | M1 | A | off | f | stock_jvp | 24.6 | 0.1546 | 24.37 | 7.491 | 1.484 | 0.7325 | ok |
| B1 | 128 | M1 | V | on | f | stock_jvp | 2.634 | 0.04608 | 2.613 | 1.462 | 1.066 | 0.05947 | ok |
| B2 | 128 | M1 | C | on | f | stock_jvp | 44.42 | 0.5079 | 43.98 | 19.87 | 2.796 | 1 | ok |
| B2 | 128 | M1 | C | off | f | stock_jvp | 32.73 | 0.08622 | 32.64 | 8.405 | 1.898 | 1 | ok |
| B2 | 128 | M1 | E | on | f | stock_jvp | 45.12 | 0.1304 | 44.98 | 18.46 | 2.606 | 1.016 | ok |
| B2 | 128 | M1 | E | off | f | stock_jvp | 32.87 | 0.2405 | 32.55 | 15.84 | 1.894 | 1.004 | ok |
| B2 | 128 | M1 | G | on | f | stock_jvp | 0.9462 | 0.05374 | 0.9197 | 2.094 | 1.029 | 0.0213 | ok |
| B2 | 128 | M1 | A | on | f | stock_jvp | 37.27 | 0.464 | 36.75 | 8.807 | 3.092 | 0.8392 | ok |
| B2 | 128 | M1 | A | off | f | stock_jvp | 23.87 | 0.1167 | 23.69 | 7.821 | 1.484 | 0.7294 | ok |
| B2 | 128 | M1 | V | on | f | stock_jvp | 2.637 | 0.04532 | 2.611 | 1.474 | 1.066 | 0.05937 | ok |
| T1 | 128 | M1 | C | none | f | stock_jvp | 26.42 | 0.22 | 26.1 | 25.62 | 2.253 | 1 | ok |
| T1 | 128 | M1 | E | none | f | stock_jvp | 25.71 | 0.1019 | 25.6 | 13.86 | 2.253 | 0.9731 | ok |
| T1 | 128 | M1 | G | none | f | stock_jvp | 1.841 | 0.06421 | 1.816 | 2.075 | 1.029 | 0.06966 | ok |
| T1 | 128 | M1 | A | none | f | stock_jvp | 21.43 | 0.1231 | 21.23 | 7.593 | 1.484 | 0.8109 | ok |
| T1 | 128 | M1 | V | none | f | stock_jvp | 3.488 | 0.05586 | 3.463 | 1.564 | 1.121 | 0.132 | ok |
| H1 | 128 | M2 | C | on | jvp_fu | stock_jvp | 125.3 | 0.2781 | 124.9 | 33.53 | 9.014 | 2.902 | ok |
| H1 | 128 | M2 | C | on | jvp_rand | stock_jvp | 125.3 | 0.1984 | 125.1 | 0.1289 | 9.098 | 2.904 | ok |
| H1 | 128 | M2 | C | on | linearize | stock_jvp | 137.2 | - | - | 37.83 | 33.77 | 3.178 | ok |
| H1 | 128 | M2 | C | on | linapply_fu | stock_jvp | 198.1 | 0.4579 | 197.6 | 54.69 | 36.8 | 4.59 | ok |
| H1 | 128 | M2 | C | on | linapply_rand | stock_jvp | 198.2 | 0.4798 | 197.5 | 0.2036 | 36.88 | 4.592 | ok |
| H1 | 128 | M2 | C | off | jvp_fu | stock_jvp | 68.84 | 0.1456 | 68.71 | 23.56 | 4.516 | 2.113 | ok |
| H1 | 128 | M2 | C | off | jvp_rand | stock_jvp | 68.76 | 0.1504 | 68.64 | 0.06989 | 4.6 | 2.111 | ok |
| H1 | 128 | M2 | C | off | linearize | stock_jvp | 83.57 | - | - | 9.471 | 24.4 | 2.565 | ok |
| H1 | 128 | M2 | C | off | linapply_fu | stock_jvp | 111.5 | 0.4238 | 111 | 58.47 | 26.96 | 3.422 | ok |
| H1 | 128 | M2 | C | off | linapply_rand | stock_jvp | 111.8 | 0.4489 | 111.5 | 0.114 | 27.05 | 3.431 | ok |
| H1 | 128 | M2 | E | on | jvp_fu | stock_jvp | 127.4 | 0.7388 | 126.9 | 58.14 | 8.472 | 2.952 | ok |
| H1 | 128 | M2 | E | on | jvp_rand | stock_jvp | 127.4 | 0.8961 | 126.9 | 0.1319 | 8.556 | 2.951 | ok |
| H1 | 128 | M2 | E | on | linearize | stock_jvp | 128.5 | - | - | 22.47 | 33.41 | 2.978 | ok |
| H1 | 128 | M2 | E | on | linapply_fu | stock_jvp | 174 | 0.4433 | 173.7 | 52.07 | 36.19 | 4.031 | ok |
| H1 | 128 | M2 | E | on | linapply_rand | stock_jvp | 173.7 | 0.3898 | 173.5 | 0.1772 | 36.27 | 4.025 | ok |
| H1 | 128 | M2 | E | off | jvp_fu | stock_jvp | 70.27 | 0.3821 | 69.92 | 41.99 | 4.771 | 2.157 | ok |
| H1 | 128 | M2 | E | off | jvp_rand | stock_jvp | 70.28 | 0.2375 | 70.07 | 0.07172 | 4.854 | 2.157 | ok |
| H1 | 128 | M2 | E | off | linearize | stock_jvp | 79.59 | - | - | 8.309 | 24.04 | 2.443 | ok |
| H1 | 128 | M2 | E | off | linapply_fu | stock_jvp | 103.4 | 0.5022 | 103.1 | 58.81 | 26.48 | 3.173 | ok |
| H1 | 128 | M2 | E | off | linapply_rand | stock_jvp | 103.4 | 0.3984 | 103.1 | 0.1054 | 26.57 | 3.174 | ok |
| H1 | 128 | M2 | G | on | jvp_fu | stock_jvp | 2.427 | 0.2035 | 2.341 | 4.06 | 1.029 | 0.05623 | ok |
| H1 | 128 | M2 | G | on | jvp_rand | stock_jvp | 2.397 | 0.1364 | 2.331 | 0.003513 | 1.066 | 0.05554 | ok |
| H1 | 128 | M2 | G | on | linearize | stock_jvp | 4.499 | - | - | 2.321 | 1.359 | 0.1042 | ok |
| H1 | 128 | M2 | G | on | linapply_fu | stock_jvp | 5.041 | 0.4766 | 4.816 | 5.597 | 1.737 | 0.1168 | ok |
| H1 | 128 | M2 | G | on | linapply_rand | stock_jvp | 4.998 | 0.3595 | 4.807 | 0.006949 | 1.821 | 0.1158 | ok |
| H1 | 128 | M2 | A | on | jvp_fu | stock_jvp | 111.5 | 0.4376 | 110.8 | 23.65 | 7.758 | 2.584 | ok |
| H1 | 128 | M2 | A | on | jvp_rand | stock_jvp | 109.4 | 0.5146 | 108.6 | 0.1121 | 7.858 | 2.535 | ok |
| H1 | 128 | M2 | A | on | linearize | stock_jvp | 123.7 | - | - | 7.253 | 33.14 | 2.866 | ok |
| H1 | 128 | M2 | A | on | linapply_fu | stock_jvp | 140.6 | 0.3211 | 140.2 | 15.01 | 35.77 | 3.256 | ok |
| H1 | 128 | M2 | A | on | linapply_rand | stock_jvp | 140.3 | 0.2953 | 140 | 0.1424 | 35.86 | 3.251 | ok |
| H1 | 128 | M2 | A | off | jvp_fu | stock_jvp | 68.91 | 0.08735 | 68.77 | 17.44 | 5.903 | 2.115 | ok |
| H1 | 128 | M2 | A | off | jvp_rand | stock_jvp | 66.79 | 0.06924 | 66.67 | 0.06749 | 6.003 | 2.05 | ok |
| H1 | 128 | M2 | A | off | linearize | stock_jvp | 80.63 | - | - | 8.046 | 23.74 | 2.475 | ok |
| H1 | 128 | M2 | A | off | linapply_fu | stock_jvp | 88.21 | 0.5427 | 87.21 | 24.49 | 25.46 | 2.708 | ok |
| H1 | 128 | M2 | A | off | linapply_rand | stock_jvp | 88.42 | 0.3084 | 87.83 | 0.09016 | 25.54 | 2.714 | ok |
| H1 | 128 | M2 | V | on | jvp_fu | stock_jvp | 7.744 | 0.06526 | 7.671 | 3.46 | 1.284 | 0.1794 | ok |
| H1 | 128 | M2 | V | on | jvp_rand | stock_jvp | 7.802 | 0.09212 | 7.715 | 0.008468 | 1.368 | 0.1808 | ok |
| H1 | 128 | M2 | V | on | linearize | stock_jvp | 10.42 | - | - | 2.202 | 1.434 | 0.2415 | ok |
| H1 | 128 | M2 | V | on | linapply_fu | stock_jvp | 12.47 | 0.07692 | 12.35 | 56.79 | 2.669 | 0.289 | ok |
| H1 | 128 | M2 | V | on | linapply_rand | stock_jvp | 12.32 | 0.04486 | 12.25 | 0.01323 | 2.753 | 0.2854 | ok |
| H2 | 128 | M2 | C | on | jvp_fu | stock_jvp | 126.3 | 0.8032 | 125.9 | 60.52 | 9.014 | 2.836 | ok |
| H2 | 128 | M2 | C | on | jvp_rand | stock_jvp | 126.3 | 0.6595 | 125.6 | 0.133 | 9.098 | 2.835 | ok |
| H2 | 128 | M2 | C | on | linearize | stock_jvp | 130 | - | - | 23.08 | 33.77 | 2.919 | ok |
| H2 | 128 | M2 | C | on | linapply_fu | stock_jvp | 195.7 | 0.9868 | 194.5 | 33.04 | 36.8 | 4.394 | ok |
| H2 | 128 | M2 | C | on | linapply_rand | stock_jvp | 194.8 | 0.284 | 194.5 | 0.1982 | 36.88 | 4.372 | ok |
| H2 | 128 | M2 | C | off | jvp_fu | stock_jvp | 69.51 | 0.3929 | 69.25 | 41.64 | 4.516 | 2.125 | ok |
| H2 | 128 | M2 | C | off | jvp_rand | stock_jvp | 69.36 | 0.2551 | 69.16 | 0.07013 | 4.6 | 2.12 | ok |
| H2 | 128 | M2 | C | off | linearize | stock_jvp | 83.64 | - | - | 9.666 | 24.4 | 2.557 | ok |
| H2 | 128 | M2 | C | off | linapply_fu | stock_jvp | 111.5 | 0.4596 | 111.2 | 58.25 | 26.96 | 3.41 | ok |
| H2 | 128 | M2 | C | off | linapply_rand | stock_jvp | 111.8 | 0.3954 | 111.5 | 0.1139 | 27.05 | 3.416 | ok |
| H2 | 128 | M2 | E | on | jvp_fu | stock_jvp | 127.9 | 0.7256 | 127.5 | 58.81 | 8.472 | 2.871 | ok |
| H2 | 128 | M2 | E | on | jvp_rand | stock_jvp | 127.7 | 0.7383 | 127.3 | 0.1335 | 8.556 | 2.868 | ok |
| H2 | 128 | M2 | E | on | linearize | stock_jvp | 128.1 | - | - | 22.21 | 33.41 | 2.876 | ok |
| H2 | 128 | M2 | E | on | linapply_fu | stock_jvp | 173.8 | 0.4632 | 173.5 | 51.92 | 36.19 | 3.902 | ok |
| H2 | 128 | M2 | E | on | linapply_rand | stock_jvp | 173.6 | 0.3996 | 173.3 | 0.1768 | 36.27 | 3.896 | ok |
| H2 | 128 | M2 | E | off | jvp_fu | stock_jvp | 70.56 | 0.4552 | 70.25 | 41.67 | 4.771 | 2.157 | ok |
| H2 | 128 | M2 | E | off | jvp_rand | stock_jvp | 70.52 | 0.2752 | 70.23 | 0.07188 | 4.854 | 2.156 | ok |
| H2 | 128 | M2 | E | off | linearize | stock_jvp | 79.54 | - | - | 8.502 | 24.04 | 2.431 | ok |
| H2 | 128 | M2 | E | off | linapply_fu | stock_jvp | 103.3 | 0.4575 | 103.1 | 58.02 | 26.48 | 3.158 | ok |
| H2 | 128 | M2 | E | off | linapply_rand | stock_jvp | 103.4 | 0.4035 | 103.1 | 0.1054 | 26.57 | 3.162 | ok |
| H2 | 128 | M2 | G | on | jvp_fu | stock_jvp | 2.48 | 0.2924 | 2.36 | 4.112 | 1.029 | 0.05568 | ok |
| H2 | 128 | M2 | G | on | jvp_rand | stock_jvp | 2.396 | 0.1597 | 2.32 | 0.003569 | 1.066 | 0.05378 | ok |
| H2 | 128 | M2 | G | on | linearize | stock_jvp | 3.745 | - | - | 1.727 | 1.359 | 0.08406 | ok |
| H2 | 128 | M2 | G | on | linapply_fu | stock_jvp | 4.834 | 0.1623 | 4.768 | 3.477 | 1.737 | 0.1085 | ok |
| H2 | 128 | M2 | G | on | linapply_rand | stock_jvp | 4.827 | 0.1358 | 4.767 | 0.005884 | 1.821 | 0.1084 | ok |
| H2 | 128 | M2 | A | on | jvp_fu | stock_jvp | 114.2 | 0.6016 | 113.2 | 23.25 | 7.741 | 2.564 | ok |
| H2 | 128 | M2 | A | on | jvp_rand | stock_jvp | 110.8 | 0.5926 | 109.6 | 0.1143 | 7.842 | 2.487 | ok |
| H2 | 128 | M2 | A | on | linearize | stock_jvp | 121.9 | - | - | 7.181 | 33.14 | 2.737 | ok |
| H2 | 128 | M2 | A | on | linapply_fu | stock_jvp | 141.5 | 0.5281 | 141.1 | 14.99 | 35.77 | 3.177 | ok |
| H2 | 128 | M2 | A | on | linapply_rand | stock_jvp | 140.3 | 0.2832 | 139.9 | 0.1423 | 35.86 | 3.15 | ok |
| H2 | 128 | M2 | A | off | jvp_fu | stock_jvp | 70.06 | 0.1024 | 69.86 | 16.66 | 5.903 | 2.142 | ok |
| H2 | 128 | M2 | A | off | jvp_rand | stock_jvp | 67.56 | 0.07947 | 67.44 | 0.06818 | 6.003 | 2.065 | ok |
| H2 | 128 | M2 | A | off | linearize | stock_jvp | 81.9 | - | - | 7.788 | 23.74 | 2.503 | ok |
| H2 | 128 | M2 | A | off | linapply_fu | stock_jvp | 88.29 | 0.428 | 87.5 | 24.98 | 25.46 | 2.699 | ok |
| H2 | 128 | M2 | A | off | linapply_rand | stock_jvp | 88.31 | 0.3549 | 87.61 | 0.08828 | 25.54 | 2.699 | ok |
| H2 | 128 | M2 | V | on | jvp_fu | stock_jvp | 7.726 | 0.06707 | 7.667 | 3.44 | 1.284 | 0.1734 | ok |
| H2 | 128 | M2 | V | on | jvp_rand | stock_jvp | 7.772 | 0.07218 | 7.685 | 0.008363 | 1.368 | 0.1745 | ok |
| H2 | 128 | M2 | V | on | linearize | stock_jvp | 11.34 | - | - | 2.245 | 1.434 | 0.2546 | ok |
| H2 | 128 | M2 | V | on | linapply_fu | stock_jvp | 12.37 | 0.08006 | 12.29 | 56.65 | 2.669 | 0.2776 | ok |
| H2 | 128 | M2 | V | on | linapply_rand | stock_jvp | 12.31 | 0.06884 | 12.16 | 0.01332 | 2.753 | 0.2762 | ok |
| B1 | 128 | M2 | C | on | jvp_fu | stock_jvp | 127.4 | 0.7913 | 127 | 58.43 | 8.93 | 2.876 | ok |
| B1 | 128 | M2 | C | on | jvp_rand | stock_jvp | 126.5 | 0.9365 | 126 | 0.1327 | 9.014 | 2.856 | ok |
| B1 | 128 | M2 | C | on | linearize | stock_jvp | 130.2 | - | - | 22.53 | 33.67 | 2.939 | ok |
| B1 | 128 | M2 | C | on | linapply_fu | stock_jvp | 195.3 | 0.3159 | 195.1 | 35.46 | 36.7 | 4.41 | ok |
| B1 | 128 | M2 | C | on | linapply_rand | stock_jvp | 194.6 | 0.3535 | 194.2 | 0.1979 | 36.78 | 4.392 | ok |
| B1 | 128 | M2 | C | off | jvp_fu | stock_jvp | 71.02 | 0.489 | 70.51 | 42.94 | 4.433 | 2.115 | ok |
| B1 | 128 | M2 | C | off | jvp_rand | stock_jvp | 69.93 | 0.3029 | 69.72 | 0.07112 | 4.516 | 2.082 | ok |
| B1 | 128 | M2 | C | off | linearize | stock_jvp | 83.1 | - | - | 8.483 | 24.31 | 2.474 | ok |
| B1 | 128 | M2 | C | off | linapply_fu | stock_jvp | 112 | 0.4215 | 111.6 | 56.91 | 26.88 | 3.334 | ok |
| B1 | 128 | M2 | C | off | linapply_rand | stock_jvp | 111.5 | 0.4063 | 111.2 | 0.1137 | 26.96 | 3.319 | ok |
| B1 | 128 | M2 | E | on | jvp_fu | stock_jvp | 128.8 | 0.7738 | 128.3 | 58.04 | 8.472 | 2.908 | ok |
| B1 | 128 | M2 | E | on | jvp_rand | stock_jvp | 127.9 | 0.7959 | 127.1 | 0.1344 | 8.556 | 2.887 | ok |
| B1 | 128 | M2 | E | on | linearize | stock_jvp | 128.1 | - | - | 22.3 | 33.41 | 2.893 | ok |
| B1 | 128 | M2 | E | on | linapply_fu | stock_jvp | 174.6 | 0.4633 | 174.2 | 51.29 | 36.19 | 3.941 | ok |
| B1 | 128 | M2 | E | on | linapply_rand | stock_jvp | 173.5 | 0.3798 | 173.1 | 0.1773 | 36.27 | 3.917 | ok |
| B1 | 128 | M2 | E | off | jvp_fu | stock_jvp | 72.13 | 0.3381 | 71.69 | 42.14 | 4.771 | 2.148 | ok |
| B1 | 128 | M2 | E | off | jvp_rand | stock_jvp | 71.25 | 0.3617 | 71.01 | 0.07274 | 4.854 | 2.121 | ok |
| B1 | 128 | M2 | E | off | linearize | stock_jvp | 79.41 | - | - | 8.467 | 24.04 | 2.364 | ok |
| B1 | 128 | M2 | E | off | linapply_fu | stock_jvp | 103.5 | 0.4712 | 102.9 | 58.34 | 26.48 | 3.083 | ok |
| B1 | 128 | M2 | E | off | linapply_rand | stock_jvp | 103.2 | 0.4314 | 102.7 | 0.1051 | 26.57 | 3.073 | ok |
| B1 | 128 | M2 | G | on | jvp_fu | stock_jvp | 2.434 | 0.1497 | 2.365 | 4.188 | 1.029 | 0.05495 | ok |
| B1 | 128 | M2 | G | on | jvp_rand | stock_jvp | 2.385 | 0.1507 | 2.322 | 0.003551 | 1.066 | 0.05385 | ok |
| B1 | 128 | M2 | G | on | linearize | stock_jvp | 3.696 | - | - | 1.738 | 1.359 | 0.08345 | ok |
| B1 | 128 | M2 | G | on | linapply_fu | stock_jvp | 4.83 | 0.1544 | 4.766 | 3.587 | 1.737 | 0.109 | ok |
| B1 | 128 | M2 | G | on | linapply_rand | stock_jvp | 4.82 | 0.1379 | 4.762 | 0.00586 | 1.821 | 0.1088 | ok |
| B1 | 128 | M2 | A | on | jvp_fu | stock_jvp | 114.1 | 0.5595 | 113.3 | 23.5 | 7.758 | 2.575 | ok |
| B1 | 128 | M2 | A | on | jvp_rand | stock_jvp | 110.6 | 0.7177 | 109.7 | 0.1143 | 7.858 | 2.497 | ok |
| B1 | 128 | M2 | A | on | linearize | stock_jvp | 123.3 | - | - | 7.295 | 33.13 | 2.783 | ok |
| B1 | 128 | M2 | A | on | linapply_fu | stock_jvp | 142.3 | 0.5567 | 141.9 | 14.78 | 35.76 | 3.212 | ok |
| B1 | 128 | M2 | A | on | linapply_rand | stock_jvp | 140.8 | 0.8301 | 140.1 | 0.1427 | 35.85 | 3.179 | ok |
| B1 | 128 | M2 | A | off | jvp_fu | stock_jvp | 70.23 | 0.1012 | 70.06 | 16.68 | 5.903 | 2.091 | ok |
| B1 | 128 | M2 | A | off | jvp_rand | stock_jvp | 67.91 | 0.09506 | 67.77 | 0.0685 | 6.003 | 2.022 | ok |
| B1 | 128 | M2 | A | off | linearize | stock_jvp | 82.06 | - | - | 8.279 | 23.74 | 2.443 | ok |
| B1 | 128 | M2 | A | off | linapply_fu | stock_jvp | 88.47 | 0.8627 | 87.57 | 24.87 | 25.46 | 2.634 | ok |
| B1 | 128 | M2 | A | off | linapply_rand | stock_jvp | 88.56 | 0.3744 | 87.95 | 0.08972 | 25.54 | 2.637 | ok |
| B1 | 128 | M2 | V | on | jvp_fu | stock_jvp | 7.723 | 0.06899 | 7.632 | 3.503 | 1.284 | 0.1744 | ok |
| B1 | 128 | M2 | V | on | jvp_rand | stock_jvp | 7.793 | 0.07884 | 7.717 | 0.00834 | 1.368 | 0.1759 | ok |
| B1 | 128 | M2 | V | on | linearize | stock_jvp | 11.31 | - | - | 2.19 | 1.434 | 0.2554 | ok |
| B1 | 128 | M2 | V | on | linapply_fu | stock_jvp | 12.38 | 0.08886 | 12.24 | 56.39 | 2.669 | 0.2794 | ok |
| B1 | 128 | M2 | V | on | linapply_rand | stock_jvp | 12.34 | 0.0389 | 12.26 | 0.01309 | 2.753 | 0.2785 | ok |
| B2 | 128 | M2 | C | on | jvp_fu | stock_jvp | 126.2 | 0.6591 | 125.8 | 58.78 | 8.93 | 2.842 | ok |
| B2 | 128 | M2 | C | on | jvp_rand | stock_jvp | 126.2 | 0.8656 | 125.7 | 0.1324 | 9.014 | 2.842 | ok |
| B2 | 128 | M2 | C | on | linearize | stock_jvp | 129.8 | - | - | 22.46 | 33.67 | 2.922 | ok |
| B2 | 128 | M2 | C | on | linapply_fu | stock_jvp | 194.8 | 0.3068 | 194.5 | 36.29 | 36.7 | 4.387 | ok |
| B2 | 128 | M2 | C | on | linapply_rand | stock_jvp | 194.6 | 0.231 | 194.4 | 0.1981 | 36.78 | 4.382 | ok |
| B2 | 128 | M2 | C | off | jvp_fu | stock_jvp | 69.82 | 0.4711 | 69.41 | 42.68 | 4.433 | 2.133 | ok |
| B2 | 128 | M2 | C | off | jvp_rand | stock_jvp | 69.42 | 0.3467 | 69.22 | 0.07077 | 4.516 | 2.121 | ok |
| B2 | 128 | M2 | C | off | linearize | stock_jvp | 83.51 | - | - | 8.789 | 24.32 | 2.551 | ok |
| B2 | 128 | M2 | C | off | linapply_fu | stock_jvp | 113 | 0.5069 | 112.7 | 58.44 | 26.89 | 3.453 | ok |
| B2 | 128 | M2 | C | off | linapply_rand | stock_jvp | 112.1 | 0.5142 | 111.6 | 0.1143 | 26.97 | 3.424 | ok |
| B2 | 128 | M2 | E | on | jvp_fu | stock_jvp | 127.4 | 0.5256 | 127.1 | 57.1 | 8.472 | 2.869 | ok |
| B2 | 128 | M2 | E | on | jvp_rand | stock_jvp | 127.5 | 0.6995 | 127.1 | 0.1331 | 8.556 | 2.87 | ok |
| B2 | 128 | M2 | E | on | linearize | stock_jvp | 128.1 | - | - | 22.2 | 33.41 | 2.884 | ok |
| B2 | 128 | M2 | E | on | linapply_fu | stock_jvp | 174.3 | 0.6159 | 173.8 | 51.47 | 36.19 | 3.925 | ok |
| B2 | 128 | M2 | E | on | linapply_rand | stock_jvp | 175 | 0.4471 | 174.6 | 0.1777 | 36.27 | 3.94 | ok |
| B2 | 128 | M2 | E | off | jvp_fu | stock_jvp | 70.99 | 0.2889 | 70.69 | 40.72 | 4.771 | 2.169 | ok |
| B2 | 128 | M2 | E | off | jvp_rand | stock_jvp | 70.68 | 0.1663 | 70.52 | 0.07174 | 4.854 | 2.159 | ok |
| B2 | 128 | M2 | E | off | linearize | stock_jvp | 79.47 | - | - | 8.642 | 24.04 | 2.428 | ok |
| B2 | 128 | M2 | E | off | linapply_fu | stock_jvp | 103.4 | 0.4403 | 103.1 | 59.51 | 26.48 | 3.159 | ok |
| B2 | 128 | M2 | E | off | linapply_rand | stock_jvp | 103.4 | 0.4226 | 103 | 0.1053 | 26.57 | 3.16 | ok |
| B2 | 128 | M2 | G | on | jvp_fu | stock_jvp | 2.461 | 0.275 | 2.329 | 4.107 | 1.029 | 0.05542 | ok |
| B2 | 128 | M2 | G | on | jvp_rand | stock_jvp | 2.399 | 0.1519 | 2.313 | 0.003601 | 1.066 | 0.05402 | ok |
| B2 | 128 | M2 | G | on | linearize | stock_jvp | 3.809 | - | - | 1.735 | 1.359 | 0.08577 | ok |
| B2 | 128 | M2 | G | on | linapply_fu | stock_jvp | 4.832 | 0.1536 | 4.764 | 3.528 | 1.737 | 0.1088 | ok |
| B2 | 128 | M2 | G | on | linapply_rand | stock_jvp | 4.822 | 0.1404 | 4.764 | 0.005819 | 1.821 | 0.1086 | ok |
| B2 | 128 | M2 | A | on | jvp_fu | stock_jvp | 114.1 | 0.5911 | 113.1 | 22.66 | 7.758 | 2.57 | ok |
| B2 | 128 | M2 | A | on | jvp_rand | stock_jvp | 110.2 | 0.2684 | 109.8 | 0.1114 | 7.858 | 2.482 | ok |
| B2 | 128 | M2 | A | on | linearize | stock_jvp | 124.4 | - | - | 7.276 | 33.14 | 2.8 | ok |
| B2 | 128 | M2 | A | on | linapply_fu | stock_jvp | 141.6 | 0.3907 | 141.2 | 14.82 | 35.77 | 3.188 | ok |
| B2 | 128 | M2 | A | on | linapply_rand | stock_jvp | 140.3 | 0.2848 | 140.1 | 0.142 | 35.86 | 3.159 | ok |
| B2 | 128 | M2 | A | off | jvp_fu | stock_jvp | 69.89 | 0.1092 | 69.63 | 17.32 | 5.903 | 2.135 | ok |
| B2 | 128 | M2 | A | off | jvp_rand | stock_jvp | 67.54 | 0.1264 | 67.34 | 0.06809 | 6.003 | 2.064 | ok |
| B2 | 128 | M2 | A | off | linearize | stock_jvp | 81.82 | - | - | 8.069 | 23.74 | 2.5 | ok |
| B2 | 128 | M2 | A | off | linapply_fu | stock_jvp | 88.14 | 0.3825 | 87.47 | 23.9 | 25.46 | 2.693 | ok |
| B2 | 128 | M2 | A | off | linapply_rand | stock_jvp | 88.39 | 0.3755 | 87.84 | 0.08909 | 25.54 | 2.7 | ok |
| B2 | 128 | M2 | V | on | jvp_fu | stock_jvp | 7.737 | 0.06128 | 7.682 | 3.447 | 1.284 | 0.1742 | ok |
| B2 | 128 | M2 | V | on | jvp_rand | stock_jvp | 7.787 | 0.08819 | 7.685 | 0.008457 | 1.368 | 0.1753 | ok |
| B2 | 128 | M2 | V | on | linearize | stock_jvp | 10.65 | - | - | 2.201 | 1.434 | 0.2397 | ok |
| B2 | 128 | M2 | V | on | linapply_fu | stock_jvp | 12.39 | 0.06719 | 12.34 | 56.72 | 2.669 | 0.279 | ok |
| B2 | 128 | M2 | V | on | linapply_rand | stock_jvp | 12.27 | 0.0684 | 12.16 | 0.01329 | 2.753 | 0.2762 | ok |
| T1 | 128 | M2 | C | none | jvp_fu | stock_jvp | 65.26 | 0.3918 | 64.97 | 41.02 | 4.992 | 2.47 | ok |
| T1 | 128 | M2 | C | none | jvp_rand | stock_jvp | 65.09 | 0.4487 | 64.82 | 0.06716 | 5.075 | 2.464 | ok |
| T1 | 128 | M2 | C | none | linearize | stock_jvp | 80.34 | - | - | 13.46 | 24.73 | 3.041 | ok |
| T1 | 128 | M2 | C | none | linapply_fu | stock_jvp | 113 | 0.4846 | 112.7 | 57.32 | 27.23 | 4.277 | ok |
| T1 | 128 | M2 | C | none | linapply_rand | stock_jvp | 113.1 | 0.4608 | 112.8 | 0.1153 | 27.31 | 4.279 | ok |
| T1 | 128 | M2 | E | none | jvp_fu | stock_jvp | 65.83 | 0.4079 | 65.61 | 41.23 | 5.694 | 2.491 | ok |
| T1 | 128 | M2 | E | none | jvp_rand | stock_jvp | 65.87 | 0.339 | 65.6 | 0.06759 | 5.778 | 2.493 | ok |
| T1 | 128 | M2 | E | none | linearize | stock_jvp | 79.83 | - | - | 13.02 | 24.52 | 3.021 | ok |
| T1 | 128 | M2 | E | none | linapply_fu | stock_jvp | 104.5 | 0.5403 | 104.1 | 57.62 | 26.91 | 3.953 | ok |
| T1 | 128 | M2 | E | none | linapply_rand | stock_jvp | 104.4 | 0.4526 | 104 | 0.1066 | 27 | 3.951 | ok |
| T1 | 128 | M2 | G | none | jvp_fu | stock_jvp | 4.211 | 0.2935 | 4.084 | 4.173 | 1.029 | 0.1594 | ok |
| T1 | 128 | M2 | G | none | jvp_rand | stock_jvp | 4.224 | 0.183 | 4.089 | 0.005435 | 1.066 | 0.1598 | ok |
| T1 | 128 | M2 | G | none | linearize | stock_jvp | 6.031 | - | - | 2.452 | 1.359 | 0.2283 | ok |
| T1 | 128 | M2 | G | none | linapply_fu | stock_jvp | 4.976 | 0.3795 | 4.8 | 5.578 | 1.737 | 0.1883 | ok |
| T1 | 128 | M2 | G | none | linapply_rand | stock_jvp | 4.987 | 0.3315 | 4.828 | 0.006418 | 1.821 | 0.1887 | ok |
| T1 | 128 | M2 | A | none | jvp_fu | stock_jvp | 63.35 | 0.2569 | 63.11 | 28.87 | 5.886 | 2.397 | ok |
| T1 | 128 | M2 | A | none | jvp_rand | stock_jvp | 63.38 | 0.1609 | 63.17 | 0.06432 | 5.986 | 2.399 | ok |
| T1 | 128 | M2 | A | none | linearize | stock_jvp | 77.58 | - | - | 4.585 | 23.74 | 2.936 | ok |
| T1 | 128 | M2 | A | none | linapply_fu | stock_jvp | 86.05 | 0.4453 | 85.34 | 14.98 | 25.46 | 3.257 | ok |
| T1 | 128 | M2 | A | none | linapply_rand | stock_jvp | 86.08 | 0.5944 | 85.17 | 0.08599 | 25.54 | 3.258 | ok |
| T1 | 128 | M2 | V | none | jvp_fu | stock_jvp | 8.085 | 0.08959 | 8.041 | 2.924 | 1.665 | 0.306 | ok |
| T1 | 128 | M2 | V | none | jvp_rand | stock_jvp | 8.094 | 0.07644 | 8.035 | 0.00885 | 1.749 | 0.3063 | ok |
| T1 | 128 | M2 | V | none | linearize | stock_jvp | 10.63 | - | - | 2.19 | 1.918 | 0.4025 | ok |
| T1 | 128 | M2 | V | none | linapply_fu | stock_jvp | 13.24 | 0.1334 | 13.13 | 56.32 | 3.153 | 0.5011 | ok |
| T1 | 128 | M2 | V | none | linapply_rand | stock_jvp | 13.51 | 0.1101 | 13.33 | 0.01433 | 3.266 | 0.5112 | ok |
| H1 | 128 | M2 | C | on | jvp_fu_stable_tangent | stable_tangent | 124.6 | 0.275 | 124.3 | 38.15 | 7.609 | 2.888 | ok |
| H1 | 128 | M2 | C | on | jvp_rand_stable_tangent | stable_tangent | 124.6 | 0.5621 | 124.2 | 0.1279 | 7.693 | 2.886 | ok |
| H1 | 128 | M2 | C | on | linearize_stable_tangent | stable_tangent | 124.3 | - | - | 24.35 | 30.4 | 2.879 | ok |
| H1 | 128 | M2 | C | on | linapply_fu_stable_tangent | stable_tangent | 174.7 | 0.7984 | 173.9 | 38.14 | 33.17 | 4.048 | ok |
| H1 | 128 | M2 | C | on | linapply_rand_stable_tangent | stable_tangent | 174.7 | 0.6964 | 173.5 | 0.1783 | 33.26 | 4.049 | ok |
| H1 | 128 | M2 | C | off | jvp_fu_stable_tangent | stable_tangent | 76.36 | 0.279 | 76.16 | 27.26 | 5.683 | 2.344 | ok |
| H1 | 128 | M2 | C | off | jvp_rand_stable_tangent | stable_tangent | 76.05 | 0.1522 | 75.86 | 0.07682 | 5.767 | 2.334 | ok |
| H1 | 128 | M2 | C | off | linearize_stable_tangent | stable_tangent | 77.4 | - | - | 19.49 | 20.78 | 2.376 | ok |
| H1 | 128 | M2 | C | off | linapply_fu_stable_tangent | stable_tangent | 110.2 | 0.6597 | 109.8 | 66.16 | 23.16 | 3.383 | ok |
| H1 | 128 | M2 | C | off | linapply_rand_stable_tangent | stable_tangent | 110.4 | 0.7227 | 109.9 | 0.1121 | 23.24 | 3.388 | ok |
| H1 | 128 | M2 | E | on | jvp_fu_stable_tangent | stable_tangent | 127.1 | 0.3768 | 126.7 | 36.89 | 8.654 | 2.945 | ok |
| H1 | 128 | M2 | E | on | jvp_rand_stable_tangent | stable_tangent | 127.1 | 0.3758 | 126.9 | 0.1308 | 8.737 | 2.946 | ok |
| H1 | 128 | M2 | E | on | linearize_stable_tangent | stable_tangent | 121.6 | - | - | 22.76 | 30.21 | 2.818 | ok |
| H1 | 128 | M2 | E | on | linapply_fu_stable_tangent | stable_tangent | 153.6 | 0.7071 | 153.1 | 61.65 | 32.48 | 3.558 | ok |
| H1 | 128 | M2 | E | on | linapply_rand_stable_tangent | stable_tangent | 153.6 | 0.5872 | 153.1 | 0.1575 | 32.57 | 3.558 | ok |
| H1 | 128 | M2 | E | off | jvp_fu_stable_tangent | stable_tangent | 77.57 | 0.1866 | 77.38 | 24.42 | 5.589 | 2.381 | ok |
| H1 | 128 | M2 | E | off | jvp_rand_stable_tangent | stable_tangent | 77.16 | 0.1696 | 76.97 | 0.07778 | 5.673 | 2.368 | ok |
| H1 | 128 | M2 | E | off | linearize_stable_tangent | stable_tangent | 74.45 | - | - | 18.72 | 20.43 | 2.285 | ok |
| H1 | 128 | M2 | E | off | linapply_fu_stable_tangent | stable_tangent | 88.99 | 0.6188 | 88.65 | 66.47 | 22.87 | 2.731 | ok |
| H1 | 128 | M2 | E | off | linapply_rand_stable_tangent | stable_tangent | 88.87 | 0.5997 | 88.29 | 0.09035 | 22.95 | 2.728 | ok |
| H1 | 128 | M2 | A | on | jvp_fu_stable_tangent | stable_tangent | 117.1 | 0.2094 | 116.7 | 14.06 | 7.219 | 2.713 | ok |
| H1 | 128 | M2 | A | on | jvp_rand_stable_tangent | stable_tangent | 113.9 | 0.633 | 112.7 | 0.116 | 7.32 | 2.64 | ok |
| H1 | 128 | M2 | A | on | linearize_stable_tangent | stable_tangent | 117.8 | - | - | 7.401 | 29.65 | 2.729 | ok |
| H1 | 128 | M2 | A | on | linapply_fu_stable_tangent | stable_tangent | 117.9 | 0.3953 | 117.6 | 14 | 32.18 | 2.731 | ok |
| H1 | 128 | M2 | A | on | linapply_rand_stable_tangent | stable_tangent | 116.9 | 0.3061 | 116.5 | 0.1188 | 32.27 | 2.708 | ok |
| H1 | 128 | M2 | A | off | jvp_fu_stable_tangent | stable_tangent | 74.64 | 0.2412 | 74.44 | 18.64 | 5.733 | 2.291 | ok |
| H1 | 128 | M2 | A | off | jvp_rand_stable_tangent | stable_tangent | 70.79 | 0.1343 | 70.65 | 0.07148 | 5.834 | 2.173 | ok |
| H1 | 128 | M2 | A | off | linearize_stable_tangent | stable_tangent | 68.28 | - | - | 4.592 | 20.19 | 2.096 | ok |
| H1 | 128 | M2 | A | off | linapply_fu_stable_tangent | stable_tangent | 76.29 | 0.2193 | 75.97 | 9.078 | 21.3 | 2.342 | ok |
| H1 | 128 | M2 | A | off | linapply_rand_stable_tangent | stable_tangent | 73.86 | 0.1581 | 73.66 | 0.07492 | 21.39 | 2.267 | ok |
| H2 | 128 | M2 | C | on | jvp_fu_stable_tangent | stable_tangent | 126.2 | 0.1545 | 126 | 33.86 | 7.592 | 2.833 | ok |
| H2 | 128 | M2 | C | on | jvp_rand_stable_tangent | stable_tangent | 125.9 | 0.2638 | 125.6 | 0.1287 | 7.676 | 2.825 | ok |
| H2 | 128 | M2 | C | on | linearize_stable_tangent | stable_tangent | 126.5 | - | - | 26.09 | 30.39 | 2.839 | ok |
| H2 | 128 | M2 | C | on | linapply_fu_stable_tangent | stable_tangent | 176.1 | 0.8882 | 175.2 | 39.94 | 33.16 | 3.954 | ok |
| H2 | 128 | M2 | C | on | linapply_rand_stable_tangent | stable_tangent | 176.9 | 1.038 | 176.1 | 0.1799 | 33.25 | 3.971 | ok |
| H2 | 128 | M2 | C | off | jvp_fu_stable_tangent | stable_tangent | 77.14 | 0.1407 | 76.98 | 23.68 | 5.7 | 2.358 | ok |
| H2 | 128 | M2 | C | off | jvp_rand_stable_tangent | stable_tangent | 76.84 | 0.1532 | 76.6 | 0.07773 | 5.784 | 2.349 | ok |
| H2 | 128 | M2 | C | off | linearize_stable_tangent | stable_tangent | 76.81 | - | - | 19.36 | 20.78 | 2.348 | ok |
| H2 | 128 | M2 | C | off | linapply_fu_stable_tangent | stable_tangent | 110.1 | 0.6211 | 109.8 | 65.93 | 23.16 | 3.367 | ok |
| H2 | 128 | M2 | C | off | linapply_rand_stable_tangent | stable_tangent | 110 | 0.3987 | 109.6 | 0.1123 | 23.24 | 3.362 | ok |
| H2 | 128 | M2 | E | on | jvp_fu_stable_tangent | stable_tangent | 128.6 | 0.2288 | 128.4 | 35.37 | 8.654 | 2.887 | ok |
| H2 | 128 | M2 | E | on | jvp_rand_stable_tangent | stable_tangent | 128.4 | 0.2461 | 128.2 | 0.1313 | 8.737 | 2.882 | ok |
| H2 | 128 | M2 | E | on | linearize_stable_tangent | stable_tangent | 121.3 | - | - | 22.26 | 30.21 | 2.722 | ok |
| H2 | 128 | M2 | E | on | linapply_fu_stable_tangent | stable_tangent | 153.8 | 0.6695 | 153.3 | 60.04 | 32.48 | 3.453 | ok |
| H2 | 128 | M2 | E | on | linapply_rand_stable_tangent | stable_tangent | 153.9 | 0.6348 | 153.3 | 0.1576 | 32.57 | 3.454 | ok |
| H2 | 128 | M2 | E | off | jvp_fu_stable_tangent | stable_tangent | 78.79 | 0.2893 | 78.58 | 27.02 | 5.589 | 2.409 | ok |
| H2 | 128 | M2 | E | off | jvp_rand_stable_tangent | stable_tangent | 78.49 | 0.1474 | 78.24 | 0.07923 | 5.673 | 2.399 | ok |
| H2 | 128 | M2 | E | off | linearize_stable_tangent | stable_tangent | 74.7 | - | - | 19.14 | 20.43 | 2.284 | ok |
| H2 | 128 | M2 | E | off | linapply_fu_stable_tangent | stable_tangent | 89.96 | 0.6028 | 89.68 | 72.49 | 22.87 | 2.75 | ok |
| H2 | 128 | M2 | E | off | linapply_rand_stable_tangent | stable_tangent | 89.88 | 0.525 | 89.54 | 0.09085 | 22.95 | 2.748 | ok |
| H2 | 128 | M2 | A | on | jvp_fu_stable_tangent | stable_tangent | 121.1 | 0.5356 | 120.1 | 14.03 | 7.236 | 2.718 | ok |
| H2 | 128 | M2 | A | on | jvp_rand_stable_tangent | stable_tangent | 116.1 | 0.5507 | 115.2 | 0.1171 | 7.336 | 2.606 | ok |
| H2 | 128 | M2 | A | on | linearize_stable_tangent | stable_tangent | 118.4 | - | - | 7.246 | 29.65 | 2.659 | ok |
| H2 | 128 | M2 | A | on | linapply_fu_stable_tangent | stable_tangent | 121 | 0.4945 | 120.6 | 13.73 | 32.18 | 2.717 | ok |
| H2 | 128 | M2 | A | on | linapply_rand_stable_tangent | stable_tangent | 118.3 | 0.3275 | 117.9 | 0.1201 | 32.27 | 2.655 | ok |
| H2 | 128 | M2 | A | off | jvp_fu_stable_tangent | stable_tangent | 76.4 | 0.07949 | 76.31 | 15.83 | 5.733 | 2.336 | ok |
| H2 | 128 | M2 | A | off | jvp_rand_stable_tangent | stable_tangent | 72.09 | 0.1245 | 71.94 | 0.0724 | 5.834 | 2.204 | ok |
| H2 | 128 | M2 | A | off | linearize_stable_tangent | stable_tangent | 69.05 | - | - | 4.992 | 20.17 | 2.111 | ok |
| H2 | 128 | M2 | A | off | linapply_fu_stable_tangent | stable_tangent | 80.34 | 0.3537 | 79.4 | 9.743 | 21.29 | 2.456 | ok |
| H2 | 128 | M2 | A | off | linapply_rand_stable_tangent | stable_tangent | 76.19 | 0.3388 | 75.84 | 0.07648 | 21.37 | 2.329 | ok |
| B1 | 128 | M2 | C | on | jvp_fu_stable_tangent | stable_tangent | 128.5 | 0.2233 | 128.2 | 34.56 | 7.508 | 2.9 | ok |
| B1 | 128 | M2 | C | on | jvp_rand_stable_tangent | stable_tangent | 127.5 | 0.2413 | 127.2 | 0.1306 | 7.592 | 2.878 | ok |
| B1 | 128 | M2 | C | on | linearize_stable_tangent | stable_tangent | 125.7 | - | - | 24.16 | 30.31 | 2.837 | ok |
| B1 | 128 | M2 | C | on | linapply_fu_stable_tangent | stable_tangent | 176.2 | 0.7729 | 175.5 | 36.36 | 33.08 | 3.978 | ok |
| B1 | 128 | M2 | C | on | linapply_rand_stable_tangent | stable_tangent | 175.7 | 0.6098 | 174.8 | 0.1794 | 33.16 | 3.966 | ok |
| B1 | 128 | M2 | C | off | jvp_fu_stable_tangent | stable_tangent | 80.21 | 0.1269 | 80.09 | 23.98 | 5.599 | 2.388 | ok |
| B1 | 128 | M2 | C | off | jvp_rand_stable_tangent | stable_tangent | 79.16 | 0.1704 | 79.02 | 0.0804 | 5.683 | 2.357 | ok |
| B1 | 128 | M2 | C | off | linearize_stable_tangent | stable_tangent | 76.18 | - | - | 17.04 | 20.69 | 2.268 | ok |
| B1 | 128 | M2 | C | off | linapply_fu_stable_tangent | stable_tangent | 111.6 | 0.724 | 111.1 | 65.33 | 23.07 | 3.324 | ok |
| B1 | 128 | M2 | C | off | linapply_rand_stable_tangent | stable_tangent | 111.3 | 0.6111 | 110.9 | 0.113 | 23.16 | 3.314 | ok |
| B1 | 128 | M2 | E | on | jvp_fu_stable_tangent | stable_tangent | 131.1 | 0.2019 | 130.9 | 33.68 | 8.654 | 2.96 | ok |
| B1 | 128 | M2 | E | on | jvp_rand_stable_tangent | stable_tangent | 130.1 | 0.2684 | 129.9 | 0.1334 | 8.737 | 2.938 | ok |
| B1 | 128 | M2 | E | on | linearize_stable_tangent | stable_tangent | 121.9 | - | - | 22.35 | 30.21 | 2.751 | ok |
| B1 | 128 | M2 | E | on | linapply_fu_stable_tangent | stable_tangent | 155.2 | 0.7045 | 154.7 | 57.59 | 32.48 | 3.503 | ok |
| B1 | 128 | M2 | E | on | linapply_rand_stable_tangent | stable_tangent | 154.4 | 0.619 | 153.9 | 0.1575 | 32.57 | 3.485 | ok |
| B1 | 128 | M2 | E | off | jvp_fu_stable_tangent | stable_tangent | 81.89 | 0.2542 | 81.67 | 25.71 | 5.589 | 2.438 | ok |
| B1 | 128 | M2 | E | off | jvp_rand_stable_tangent | stable_tangent | 80.98 | 0.1799 | 80.79 | 0.0819 | 5.673 | 2.411 | ok |
| B1 | 128 | M2 | E | off | linearize_stable_tangent | stable_tangent | 73.98 | - | - | 18.65 | 20.43 | 2.203 | ok |
| B1 | 128 | M2 | E | off | linapply_fu_stable_tangent | stable_tangent | 90.72 | 0.6616 | 90.12 | 65.09 | 22.87 | 2.701 | ok |
| B1 | 128 | M2 | E | off | linapply_rand_stable_tangent | stable_tangent | 89.85 | 0.5675 | 89.56 | 0.09184 | 22.95 | 2.675 | ok |
| B1 | 128 | M2 | A | on | jvp_fu_stable_tangent | stable_tangent | 120.5 | 0.2865 | 119.9 | 14.06 | 7.236 | 2.719 | ok |
| B1 | 128 | M2 | A | on | jvp_rand_stable_tangent | stable_tangent | 118.2 | 0.3746 | 117.5 | 0.1193 | 7.336 | 2.669 | ok |
| B1 | 128 | M2 | A | on | linearize_stable_tangent | stable_tangent | 118.2 | - | - | 7.223 | 29.65 | 2.668 | ok |
| B1 | 128 | M2 | A | on | linapply_fu_stable_tangent | stable_tangent | 121.2 | 0.369 | 120.8 | 14.05 | 32.18 | 2.736 | ok |
| B1 | 128 | M2 | A | on | linapply_rand_stable_tangent | stable_tangent | 119.6 | 0.4071 | 119.3 | 0.1221 | 32.27 | 2.7 | ok |
| B1 | 128 | M2 | A | off | jvp_fu_stable_tangent | stable_tangent | 77.03 | 0.1398 | 76.9 | 17.8 | 5.733 | 2.294 | ok |
| B1 | 128 | M2 | A | off | jvp_rand_stable_tangent | stable_tangent | 74.41 | 0.08539 | 74.23 | 0.07496 | 5.834 | 2.215 | ok |
| B1 | 128 | M2 | A | off | linearize_stable_tangent | stable_tangent | 67.89 | - | - | 4.577 | 20.19 | 2.021 | ok |
| B1 | 128 | M2 | A | off | linapply_fu_stable_tangent | stable_tangent | 79.59 | 0.3014 | 79.2 | 8.815 | 21.3 | 2.37 | ok |
| B1 | 128 | M2 | A | off | linapply_rand_stable_tangent | stable_tangent | 76.66 | 0.2152 | 76.48 | 0.07775 | 21.39 | 2.283 | ok |
| B2 | 128 | M2 | C | on | jvp_fu_stable_tangent | stable_tangent | 126.8 | 0.1658 | 126.5 | 34.11 | 7.508 | 2.854 | ok |
| B2 | 128 | M2 | C | on | jvp_rand_stable_tangent | stable_tangent | 126.4 | 0.2915 | 126.1 | 0.1299 | 7.592 | 2.846 | ok |
| B2 | 128 | M2 | C | on | linearize_stable_tangent | stable_tangent | 124.9 | - | - | 23.43 | 30.31 | 2.812 | ok |
| B2 | 128 | M2 | C | on | linapply_fu_stable_tangent | stable_tangent | 175.8 | 0.8144 | 175 | 36.91 | 33.08 | 3.957 | ok |
| B2 | 128 | M2 | C | on | linapply_rand_stable_tangent | stable_tangent | 175.2 | 0.6613 | 174.6 | 0.178 | 33.16 | 3.945 | ok |
| B2 | 128 | M2 | C | off | jvp_fu_stable_tangent | stable_tangent | 78.52 | 0.1637 | 78.32 | 24.25 | 5.616 | 2.399 | ok |
| B2 | 128 | M2 | C | off | jvp_rand_stable_tangent | stable_tangent | 77.91 | 0.146 | 77.69 | 0.07892 | 5.7 | 2.38 | ok |
| B2 | 128 | M2 | C | off | linearize_stable_tangent | stable_tangent | 76.84 | - | - | 17.56 | 20.69 | 2.347 | ok |
| B2 | 128 | M2 | C | off | linapply_fu_stable_tangent | stable_tangent | 111.5 | 0.7067 | 111 | 67.48 | 23.07 | 3.407 | ok |
| B2 | 128 | M2 | C | off | linapply_rand_stable_tangent | stable_tangent | 111.1 | 0.6315 | 110.6 | 0.1129 | 23.16 | 3.393 | ok |
| B2 | 128 | M2 | E | on | jvp_fu_stable_tangent | stable_tangent | 129.3 | 0.2298 | 129.1 | 33.79 | 8.654 | 2.912 | ok |
| B2 | 128 | M2 | E | on | jvp_rand_stable_tangent | stable_tangent | 129 | 0.2499 | 128.6 | 0.1321 | 8.737 | 2.903 | ok |
| B2 | 128 | M2 | E | on | linearize_stable_tangent | stable_tangent | 121.7 | - | - | 22.55 | 30.21 | 2.741 | ok |
| B2 | 128 | M2 | E | on | linapply_fu_stable_tangent | stable_tangent | 154.5 | 0.7622 | 154.1 | 62.3 | 32.48 | 3.479 | ok |
| B2 | 128 | M2 | E | on | linapply_rand_stable_tangent | stable_tangent | 153.8 | 0.627 | 153.5 | 0.1574 | 32.57 | 3.463 | ok |
| B2 | 128 | M2 | E | off | jvp_fu_stable_tangent | stable_tangent | 80.2 | 0.2593 | 79.94 | 26.27 | 5.589 | 2.45 | ok |
| B2 | 128 | M2 | E | off | jvp_rand_stable_tangent | stable_tangent | 79.62 | 0.2046 | 79.39 | 0.0806 | 5.673 | 2.433 | ok |
| B2 | 128 | M2 | E | off | linearize_stable_tangent | stable_tangent | 74.21 | - | - | 18.52 | 20.43 | 2.267 | ok |
| B2 | 128 | M2 | E | off | linapply_fu_stable_tangent | stable_tangent | 90.73 | 0.6001 | 90.36 | 64.12 | 22.87 | 2.772 | ok |
| B2 | 128 | M2 | E | off | linapply_rand_stable_tangent | stable_tangent | 89.94 | 0.5183 | 89.43 | 0.09192 | 22.95 | 2.748 | ok |
| B2 | 128 | M2 | A | on | jvp_fu_stable_tangent | stable_tangent | 120.4 | 0.5562 | 119.1 | 14.39 | 7.236 | 2.712 | ok |
| B2 | 128 | M2 | A | on | jvp_rand_stable_tangent | stable_tangent | 116.7 | 0.5583 | 115.6 | 0.118 | 7.336 | 2.627 | ok |
| B2 | 128 | M2 | A | on | linearize_stable_tangent | stable_tangent | 117.9 | - | - | 7.377 | 29.65 | 2.655 | ok |
| B2 | 128 | M2 | A | on | linapply_fu_stable_tangent | stable_tangent | 120.9 | 0.511 | 120.3 | 13.17 | 32.18 | 2.722 | ok |
| B2 | 128 | M2 | A | on | linapply_rand_stable_tangent | stable_tangent | 118.6 | 0.3145 | 118.3 | 0.1206 | 32.27 | 2.671 | ok |
| B2 | 128 | M2 | A | off | jvp_fu_stable_tangent | stable_tangent | 76.45 | 0.1093 | 76.32 | 16.84 | 5.717 | 2.336 | ok |
| B2 | 128 | M2 | A | off | jvp_rand_stable_tangent | stable_tangent | 73.01 | 0.08771 | 72.83 | 0.07355 | 5.817 | 2.231 | ok |
| B2 | 128 | M2 | A | off | linearize_stable_tangent | stable_tangent | 67.85 | - | - | 4.657 | 20.17 | 2.073 | ok |
| B2 | 128 | M2 | A | off | linapply_fu_stable_tangent | stable_tangent | 79.49 | 0.3854 | 78.97 | 8.845 | 21.29 | 2.428 | ok |
| B2 | 128 | M2 | A | off | linapply_rand_stable_tangent | stable_tangent | 75.44 | 0.2199 | 75.26 | 0.07656 | 21.37 | 2.305 | ok |
| T1 | 128 | M2 | C | none | jvp_fu_stable_tangent | stable_tangent | 67.74 | 0.2951 | 67.56 | 26.33 | 4.461 | 2.563 | ok |
| T1 | 128 | M2 | C | none | jvp_rand_stable_tangent | stable_tangent | 67.84 | 0.2582 | 67.66 | 0.06903 | 4.545 | 2.567 | ok |
| T1 | 128 | M2 | C | none | linearize_stable_tangent | stable_tangent | 74.53 | - | - | 16.59 | 21.1 | 2.821 | ok |
| T1 | 128 | M2 | C | none | linapply_fu_stable_tangent | stable_tangent | 106.1 | 0.4304 | 105.8 | 64.84 | 23.41 | 4.015 | ok |
| T1 | 128 | M2 | C | none | linapply_rand_stable_tangent | stable_tangent | 106.2 | 0.5079 | 105.8 | 0.1088 | 23.5 | 4.018 | ok |
| T1 | 128 | M2 | E | none | jvp_fu_stable_tangent | stable_tangent | 66.61 | 0.4457 | 66.1 | 25.6 | 5.504 | 2.521 | ok |
| T1 | 128 | M2 | E | none | jvp_rand_stable_tangent | stable_tangent | 66.48 | 0.3257 | 65.86 | 0.06794 | 5.588 | 2.516 | ok |
| T1 | 128 | M2 | E | none | linearize_stable_tangent | stable_tangent | 73.92 | - | - | 16.69 | 20.91 | 2.798 | ok |
| T1 | 128 | M2 | E | none | linapply_fu_stable_tangent | stable_tangent | 86.2 | 0.4695 | 85.89 | 63.49 | 23.28 | 3.262 | ok |
| T1 | 128 | M2 | E | none | linapply_rand_stable_tangent | stable_tangent | 86.26 | 0.4319 | 86.02 | 0.08861 | 23.37 | 3.265 | ok |
| T1 | 128 | M2 | A | none | jvp_fu_stable_tangent | stable_tangent | 63.36 | 0.1013 | 63.2 | 17.38 | 5.717 | 2.398 | ok |
| T1 | 128 | M2 | A | none | jvp_rand_stable_tangent | stable_tangent | 63.13 | 0.11 | 62.96 | 0.06365 | 5.817 | 2.389 | ok |
| T1 | 128 | M2 | A | none | linearize_stable_tangent | stable_tangent | 68.35 | - | - | 5.1 | 20.17 | 2.587 | ok |
| T1 | 128 | M2 | A | none | linapply_fu_stable_tangent | stable_tangent | 74.19 | 0.2789 | 73.93 | 9.647 | 21.29 | 2.808 | ok |
| T1 | 128 | M2 | A | none | linapply_rand_stable_tangent | stable_tangent | 74.2 | 0.2928 | 73.71 | 0.07502 | 21.37 | 2.808 | ok |

### (i-b) M2, sets A/E/C: stock_jvp vs stable_tangent side by side

| state | N | set | lim | variant | stock ms | stock t/t_f | stock peak GB | stock status | stable ms | stable t/t_f | stable peak GB | stable status | stable/stock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 128 | C | on | jvp_fu | 125.3 | 2.902 | 9.014 | ok | 124.6 | 2.888 | 7.609 | ok | 0.995 |
| H1 | 128 | C | on | jvp_rand | 125.3 | 2.904 | 9.098 | ok | 124.6 | 2.886 | 7.693 | ok | 0.9937 |
| H1 | 128 | C | on | linearize | 137.2 | 3.178 | 33.77 | ok | 124.3 | 2.879 | 30.4 | ok | 0.906 |
| H1 | 128 | C | on | linapply_fu | 198.1 | 4.59 | 36.8 | ok | 174.7 | 4.048 | 33.17 | ok | 0.8819 |
| H1 | 128 | C | on | linapply_rand | 198.2 | 4.592 | 36.88 | ok | 174.7 | 4.049 | 33.26 | ok | 0.8816 |
| H1 | 128 | C | off | jvp_fu | 68.84 | 2.113 | 4.516 | ok | 76.36 | 2.344 | 5.683 | ok | 1.109 |
| H1 | 128 | C | off | jvp_rand | 68.76 | 2.111 | 4.6 | ok | 76.05 | 2.334 | 5.767 | ok | 1.106 |
| H1 | 128 | C | off | linearize | 83.57 | 2.565 | 24.4 | ok | 77.4 | 2.376 | 20.78 | ok | 0.9262 |
| H1 | 128 | C | off | linapply_fu | 111.5 | 3.422 | 26.96 | ok | 110.2 | 3.383 | 23.16 | ok | 0.9885 |
| H1 | 128 | C | off | linapply_rand | 111.8 | 3.431 | 27.05 | ok | 110.4 | 3.388 | 23.24 | ok | 0.9875 |
| H1 | 128 | E | on | jvp_fu | 127.4 | 2.952 | 8.472 | ok | 127.1 | 2.945 | 8.654 | ok | 0.9974 |
| H1 | 128 | E | on | jvp_rand | 127.4 | 2.951 | 8.556 | ok | 127.1 | 2.946 | 8.737 | ok | 0.9981 |
| H1 | 128 | E | on | linearize | 128.5 | 2.978 | 33.41 | ok | 121.6 | 2.818 | 30.21 | ok | 0.9464 |
| H1 | 128 | E | on | linapply_fu | 174 | 4.031 | 36.19 | ok | 153.6 | 3.558 | 32.48 | ok | 0.8826 |
| H1 | 128 | E | on | linapply_rand | 173.7 | 4.025 | 36.27 | ok | 153.6 | 3.558 | 32.57 | ok | 0.884 |
| H1 | 128 | E | off | jvp_fu | 70.27 | 2.157 | 4.771 | ok | 77.57 | 2.381 | 5.589 | ok | 1.104 |
| H1 | 128 | E | off | jvp_rand | 70.28 | 2.157 | 4.854 | ok | 77.16 | 2.368 | 5.673 | ok | 1.098 |
| H1 | 128 | E | off | linearize | 79.59 | 2.443 | 24.04 | ok | 74.45 | 2.285 | 20.43 | ok | 0.9354 |
| H1 | 128 | E | off | linapply_fu | 103.4 | 3.173 | 26.48 | ok | 88.99 | 2.731 | 22.87 | ok | 0.8607 |
| H1 | 128 | E | off | linapply_rand | 103.4 | 3.174 | 26.57 | ok | 88.87 | 2.728 | 22.95 | ok | 0.8596 |
| H1 | 128 | A | on | jvp_fu | 111.5 | 2.584 | 7.758 | ok | 117.1 | 2.713 | 7.219 | ok | 1.05 |
| H1 | 128 | A | on | jvp_rand | 109.4 | 2.535 | 7.858 | ok | 113.9 | 2.64 | 7.32 | ok | 1.041 |
| H1 | 128 | A | on | linearize | 123.7 | 2.866 | 33.14 | ok | 117.8 | 2.729 | 29.65 | ok | 0.9525 |
| H1 | 128 | A | on | linapply_fu | 140.6 | 3.256 | 35.77 | ok | 117.9 | 2.731 | 32.18 | ok | 0.8387 |
| H1 | 128 | A | on | linapply_rand | 140.3 | 3.251 | 35.86 | ok | 116.9 | 2.708 | 32.27 | ok | 0.833 |
| H1 | 128 | A | off | jvp_fu | 68.91 | 2.115 | 5.903 | ok | 74.64 | 2.291 | 5.733 | ok | 1.083 |
| H1 | 128 | A | off | jvp_rand | 66.79 | 2.05 | 6.003 | ok | 70.79 | 2.173 | 5.834 | ok | 1.06 |
| H1 | 128 | A | off | linearize | 80.63 | 2.475 | 23.74 | ok | 68.28 | 2.096 | 20.19 | ok | 0.8469 |
| H1 | 128 | A | off | linapply_fu | 88.21 | 2.708 | 25.46 | ok | 76.29 | 2.342 | 21.3 | ok | 0.8648 |
| H1 | 128 | A | off | linapply_rand | 88.42 | 2.714 | 25.54 | ok | 73.86 | 2.267 | 21.39 | ok | 0.8354 |
| H2 | 128 | C | on | jvp_fu | 126.3 | 2.836 | 9.014 | ok | 126.2 | 2.833 | 7.592 | ok | 0.9989 |
| H2 | 128 | C | on | jvp_rand | 126.3 | 2.835 | 9.098 | ok | 125.9 | 2.825 | 7.676 | ok | 0.9967 |
| H2 | 128 | C | on | linearize | 130 | 2.919 | 33.77 | ok | 126.5 | 2.839 | 30.39 | ok | 0.9726 |
| H2 | 128 | C | on | linapply_fu | 195.7 | 4.394 | 36.8 | ok | 176.1 | 3.954 | 33.16 | ok | 0.8999 |
| H2 | 128 | C | on | linapply_rand | 194.8 | 4.372 | 36.88 | ok | 176.9 | 3.971 | 33.25 | ok | 0.9083 |
| H2 | 128 | C | off | jvp_fu | 69.51 | 2.125 | 4.516 | ok | 77.14 | 2.358 | 5.7 | ok | 1.11 |
| H2 | 128 | C | off | jvp_rand | 69.36 | 2.12 | 4.6 | ok | 76.84 | 2.349 | 5.784 | ok | 1.108 |
| H2 | 128 | C | off | linearize | 83.64 | 2.557 | 24.4 | ok | 76.81 | 2.348 | 20.78 | ok | 0.9183 |
| H2 | 128 | C | off | linapply_fu | 111.5 | 3.41 | 26.96 | ok | 110.1 | 3.367 | 23.16 | ok | 0.9874 |
| H2 | 128 | C | off | linapply_rand | 111.8 | 3.416 | 27.05 | ok | 110 | 3.362 | 23.24 | ok | 0.9839 |
| H2 | 128 | E | on | jvp_fu | 127.9 | 2.871 | 8.472 | ok | 128.6 | 2.887 | 8.654 | ok | 1.005 |
| H2 | 128 | E | on | jvp_rand | 127.7 | 2.868 | 8.556 | ok | 128.4 | 2.882 | 8.737 | ok | 1.005 |
| H2 | 128 | E | on | linearize | 128.1 | 2.876 | 33.41 | ok | 121.3 | 2.722 | 30.21 | ok | 0.9466 |
| H2 | 128 | E | on | linapply_fu | 173.8 | 3.902 | 36.19 | ok | 153.8 | 3.453 | 32.48 | ok | 0.8848 |
| H2 | 128 | E | on | linapply_rand | 173.6 | 3.896 | 36.27 | ok | 153.9 | 3.454 | 32.57 | ok | 0.8864 |
| H2 | 128 | E | off | jvp_fu | 70.56 | 2.157 | 4.771 | ok | 78.79 | 2.409 | 5.589 | ok | 1.117 |
| H2 | 128 | E | off | jvp_rand | 70.52 | 2.156 | 4.854 | ok | 78.49 | 2.399 | 5.673 | ok | 1.113 |
| H2 | 128 | E | off | linearize | 79.54 | 2.431 | 24.04 | ok | 74.7 | 2.284 | 20.43 | ok | 0.9392 |
| H2 | 128 | E | off | linapply_fu | 103.3 | 3.158 | 26.48 | ok | 89.96 | 2.75 | 22.87 | ok | 0.8709 |
| H2 | 128 | E | off | linapply_rand | 103.4 | 3.162 | 26.57 | ok | 89.88 | 2.748 | 22.95 | ok | 0.8691 |
| H2 | 128 | A | on | jvp_fu | 114.2 | 2.564 | 7.741 | ok | 121.1 | 2.718 | 7.236 | ok | 1.06 |
| H2 | 128 | A | on | jvp_rand | 110.8 | 2.487 | 7.842 | ok | 116.1 | 2.606 | 7.336 | ok | 1.048 |
| H2 | 128 | A | on | linearize | 121.9 | 2.737 | 33.14 | ok | 118.4 | 2.659 | 29.65 | ok | 0.9715 |
| H2 | 128 | A | on | linapply_fu | 141.5 | 3.177 | 35.77 | ok | 121 | 2.717 | 32.18 | ok | 0.855 |
| H2 | 128 | A | on | linapply_rand | 140.3 | 3.15 | 35.86 | ok | 118.3 | 2.655 | 32.27 | ok | 0.8431 |
| H2 | 128 | A | off | jvp_fu | 70.06 | 2.142 | 5.903 | ok | 76.4 | 2.336 | 5.733 | ok | 1.091 |
| H2 | 128 | A | off | jvp_rand | 67.56 | 2.065 | 6.003 | ok | 72.09 | 2.204 | 5.834 | ok | 1.067 |
| H2 | 128 | A | off | linearize | 81.9 | 2.503 | 23.74 | ok | 69.05 | 2.111 | 20.17 | ok | 0.8431 |
| H2 | 128 | A | off | linapply_fu | 88.29 | 2.699 | 25.46 | ok | 80.34 | 2.456 | 21.29 | ok | 0.9099 |
| H2 | 128 | A | off | linapply_rand | 88.31 | 2.699 | 25.54 | ok | 76.19 | 2.329 | 21.37 | ok | 0.8628 |
| B1 | 128 | C | on | jvp_fu | 127.4 | 2.876 | 8.93 | ok | 128.5 | 2.9 | 7.508 | ok | 1.008 |
| B1 | 128 | C | on | jvp_rand | 126.5 | 2.856 | 9.014 | ok | 127.5 | 2.878 | 7.592 | ok | 1.008 |
| B1 | 128 | C | on | linearize | 130.2 | 2.939 | 33.67 | ok | 125.7 | 2.837 | 30.31 | ok | 0.9653 |
| B1 | 128 | C | on | linapply_fu | 195.3 | 4.41 | 36.7 | ok | 176.2 | 3.978 | 33.08 | ok | 0.9021 |
| B1 | 128 | C | on | linapply_rand | 194.6 | 4.392 | 36.78 | ok | 175.7 | 3.966 | 33.16 | ok | 0.9029 |
| B1 | 128 | C | off | jvp_fu | 71.02 | 2.115 | 4.433 | ok | 80.21 | 2.388 | 5.599 | ok | 1.129 |
| B1 | 128 | C | off | jvp_rand | 69.93 | 2.082 | 4.516 | ok | 79.16 | 2.357 | 5.683 | ok | 1.132 |
| B1 | 128 | C | off | linearize | 83.1 | 2.474 | 24.31 | ok | 76.18 | 2.268 | 20.69 | ok | 0.9167 |
| B1 | 128 | C | off | linapply_fu | 112 | 3.334 | 26.88 | ok | 111.6 | 3.324 | 23.07 | ok | 0.9968 |
| B1 | 128 | C | off | linapply_rand | 111.5 | 3.319 | 26.96 | ok | 111.3 | 3.314 | 23.16 | ok | 0.9985 |
| B1 | 128 | E | on | jvp_fu | 128.8 | 2.908 | 8.472 | ok | 131.1 | 2.96 | 8.654 | ok | 1.018 |
| B1 | 128 | E | on | jvp_rand | 127.9 | 2.887 | 8.556 | ok | 130.1 | 2.938 | 8.737 | ok | 1.018 |
| B1 | 128 | E | on | linearize | 128.1 | 2.893 | 33.41 | ok | 121.9 | 2.751 | 30.21 | ok | 0.9509 |
| B1 | 128 | E | on | linapply_fu | 174.6 | 3.941 | 36.19 | ok | 155.2 | 3.503 | 32.48 | ok | 0.8888 |
| B1 | 128 | E | on | linapply_rand | 173.5 | 3.917 | 36.27 | ok | 154.4 | 3.485 | 32.57 | ok | 0.8898 |
| B1 | 128 | E | off | jvp_fu | 72.13 | 2.148 | 4.771 | ok | 81.89 | 2.438 | 5.589 | ok | 1.135 |
| B1 | 128 | E | off | jvp_rand | 71.25 | 2.121 | 4.854 | ok | 80.98 | 2.411 | 5.673 | ok | 1.137 |
| B1 | 128 | E | off | linearize | 79.41 | 2.364 | 24.04 | ok | 73.98 | 2.203 | 20.43 | ok | 0.9316 |
| B1 | 128 | E | off | linapply_fu | 103.5 | 3.083 | 26.48 | ok | 90.72 | 2.701 | 22.87 | ok | 0.8762 |
| B1 | 128 | E | off | linapply_rand | 103.2 | 3.073 | 26.57 | ok | 89.85 | 2.675 | 22.95 | ok | 0.8706 |
| B1 | 128 | A | on | jvp_fu | 114.1 | 2.575 | 7.758 | ok | 120.5 | 2.719 | 7.236 | ok | 1.056 |
| B1 | 128 | A | on | jvp_rand | 110.6 | 2.497 | 7.858 | ok | 118.2 | 2.669 | 7.336 | ok | 1.069 |
| B1 | 128 | A | on | linearize | 123.3 | 2.783 | 33.13 | ok | 118.2 | 2.668 | 29.65 | ok | 0.9586 |
| B1 | 128 | A | on | linapply_fu | 142.3 | 3.212 | 35.76 | ok | 121.2 | 2.736 | 32.18 | ok | 0.8518 |
| B1 | 128 | A | on | linapply_rand | 140.8 | 3.179 | 35.85 | ok | 119.6 | 2.7 | 32.27 | ok | 0.8493 |
| B1 | 128 | A | off | jvp_fu | 70.23 | 2.091 | 5.903 | ok | 77.03 | 2.294 | 5.733 | ok | 1.097 |
| B1 | 128 | A | off | jvp_rand | 67.91 | 2.022 | 6.003 | ok | 74.41 | 2.215 | 5.834 | ok | 1.096 |
| B1 | 128 | A | off | linearize | 82.06 | 2.443 | 23.74 | ok | 67.89 | 2.021 | 20.19 | ok | 0.8272 |
| B1 | 128 | A | off | linapply_fu | 88.47 | 2.634 | 25.46 | ok | 79.59 | 2.37 | 21.3 | ok | 0.8996 |
| B1 | 128 | A | off | linapply_rand | 88.56 | 2.637 | 25.54 | ok | 76.66 | 2.283 | 21.39 | ok | 0.8656 |
| B2 | 128 | C | on | jvp_fu | 126.2 | 2.842 | 8.93 | ok | 126.8 | 2.854 | 7.508 | ok | 1.004 |
| B2 | 128 | C | on | jvp_rand | 126.2 | 2.842 | 9.014 | ok | 126.4 | 2.846 | 7.592 | ok | 1.001 |
| B2 | 128 | C | on | linearize | 129.8 | 2.922 | 33.67 | ok | 124.9 | 2.812 | 30.31 | ok | 0.9622 |
| B2 | 128 | C | on | linapply_fu | 194.8 | 4.387 | 36.7 | ok | 175.8 | 3.957 | 33.08 | ok | 0.9022 |
| B2 | 128 | C | on | linapply_rand | 194.6 | 4.382 | 36.78 | ok | 175.2 | 3.945 | 33.16 | ok | 0.9002 |
| B2 | 128 | C | off | jvp_fu | 69.82 | 2.133 | 4.433 | ok | 78.52 | 2.399 | 5.616 | ok | 1.125 |
| B2 | 128 | C | off | jvp_rand | 69.42 | 2.121 | 4.516 | ok | 77.91 | 2.38 | 5.7 | ok | 1.122 |
| B2 | 128 | C | off | linearize | 83.51 | 2.551 | 24.32 | ok | 76.84 | 2.347 | 20.69 | ok | 0.92 |
| B2 | 128 | C | off | linapply_fu | 113 | 3.453 | 26.89 | ok | 111.5 | 3.407 | 23.07 | ok | 0.9867 |
| B2 | 128 | C | off | linapply_rand | 112.1 | 3.424 | 26.97 | ok | 111.1 | 3.393 | 23.16 | ok | 0.991 |
| B2 | 128 | E | on | jvp_fu | 127.4 | 2.869 | 8.472 | ok | 129.3 | 2.912 | 8.654 | ok | 1.015 |
| B2 | 128 | E | on | jvp_rand | 127.5 | 2.87 | 8.556 | ok | 129 | 2.903 | 8.737 | ok | 1.012 |
| B2 | 128 | E | on | linearize | 128.1 | 2.884 | 33.41 | ok | 121.7 | 2.741 | 30.21 | ok | 0.9503 |
| B2 | 128 | E | on | linapply_fu | 174.3 | 3.925 | 36.19 | ok | 154.5 | 3.479 | 32.48 | ok | 0.8865 |
| B2 | 128 | E | on | linapply_rand | 175 | 3.94 | 36.27 | ok | 153.8 | 3.463 | 32.57 | ok | 0.879 |
| B2 | 128 | E | off | jvp_fu | 70.99 | 2.169 | 4.771 | ok | 80.2 | 2.45 | 5.589 | ok | 1.13 |
| B2 | 128 | E | off | jvp_rand | 70.68 | 2.159 | 4.854 | ok | 79.62 | 2.433 | 5.673 | ok | 1.127 |
| B2 | 128 | E | off | linearize | 79.47 | 2.428 | 24.04 | ok | 74.21 | 2.267 | 20.43 | ok | 0.9339 |
| B2 | 128 | E | off | linapply_fu | 103.4 | 3.159 | 26.48 | ok | 90.73 | 2.772 | 22.87 | ok | 0.8775 |
| B2 | 128 | E | off | linapply_rand | 103.4 | 3.16 | 26.57 | ok | 89.94 | 2.748 | 22.95 | ok | 0.8697 |
| B2 | 128 | A | on | jvp_fu | 114.1 | 2.57 | 7.758 | ok | 120.4 | 2.712 | 7.236 | ok | 1.055 |
| B2 | 128 | A | on | jvp_rand | 110.2 | 2.482 | 7.858 | ok | 116.7 | 2.627 | 7.336 | ok | 1.059 |
| B2 | 128 | A | on | linearize | 124.4 | 2.8 | 33.14 | ok | 117.9 | 2.655 | 29.65 | ok | 0.9482 |
| B2 | 128 | A | on | linapply_fu | 141.6 | 3.188 | 35.77 | ok | 120.9 | 2.722 | 32.18 | ok | 0.8537 |
| B2 | 128 | A | on | linapply_rand | 140.3 | 3.159 | 35.86 | ok | 118.6 | 2.671 | 32.27 | ok | 0.8455 |
| B2 | 128 | A | off | jvp_fu | 69.89 | 2.135 | 5.903 | ok | 76.45 | 2.336 | 5.717 | ok | 1.094 |
| B2 | 128 | A | off | jvp_rand | 67.54 | 2.064 | 6.003 | ok | 73.01 | 2.231 | 5.817 | ok | 1.081 |
| B2 | 128 | A | off | linearize | 81.82 | 2.5 | 23.74 | ok | 67.85 | 2.073 | 20.17 | ok | 0.8293 |
| B2 | 128 | A | off | linapply_fu | 88.14 | 2.693 | 25.46 | ok | 79.49 | 2.428 | 21.29 | ok | 0.9018 |
| B2 | 128 | A | off | linapply_rand | 88.39 | 2.7 | 25.54 | ok | 75.44 | 2.305 | 21.37 | ok | 0.8535 |
| T1 | 128 | C | none | jvp_fu | 65.26 | 2.47 | 4.992 | ok | 67.74 | 2.563 | 4.461 | ok | 1.038 |
| T1 | 128 | C | none | jvp_rand | 65.09 | 2.464 | 5.075 | ok | 67.84 | 2.567 | 4.545 | ok | 1.042 |
| T1 | 128 | C | none | linearize | 80.34 | 3.041 | 24.73 | ok | 74.53 | 2.821 | 21.1 | ok | 0.9277 |
| T1 | 128 | C | none | linapply_fu | 113 | 4.277 | 27.23 | ok | 106.1 | 4.015 | 23.41 | ok | 0.9389 |
| T1 | 128 | C | none | linapply_rand | 113.1 | 4.279 | 27.31 | ok | 106.2 | 4.018 | 23.5 | ok | 0.939 |
| T1 | 128 | E | none | jvp_fu | 65.83 | 2.491 | 5.694 | ok | 66.61 | 2.521 | 5.504 | ok | 1.012 |
| T1 | 128 | E | none | jvp_rand | 65.87 | 2.493 | 5.778 | ok | 66.48 | 2.516 | 5.588 | ok | 1.009 |
| T1 | 128 | E | none | linearize | 79.83 | 3.021 | 24.52 | ok | 73.92 | 2.798 | 20.91 | ok | 0.926 |
| T1 | 128 | E | none | linapply_fu | 104.5 | 3.953 | 26.91 | ok | 86.2 | 3.262 | 23.28 | ok | 0.8252 |
| T1 | 128 | E | none | linapply_rand | 104.4 | 3.951 | 27 | ok | 86.26 | 3.265 | 23.37 | ok | 0.8262 |
| T1 | 128 | A | none | jvp_fu | 63.35 | 2.397 | 5.886 | ok | 63.36 | 2.398 | 5.717 | ok | 1 |
| T1 | 128 | A | none | jvp_rand | 63.38 | 2.399 | 5.986 | ok | 63.13 | 2.389 | 5.817 | ok | 0.9959 |
| T1 | 128 | A | none | linearize | 77.58 | 2.936 | 23.74 | ok | 68.35 | 2.587 | 20.17 | ok | 0.8809 |
| T1 | 128 | A | none | linapply_fu | 86.05 | 3.257 | 25.46 | ok | 74.19 | 2.808 | 21.29 | ok | 0.8621 |
| T1 | 128 | A | none | linapply_rand | 86.08 | 3.258 | 25.54 | ok | 74.2 | 2.808 | 21.37 | ok | 0.862 |

H states: f on set C includes the heater (reference t_f); f_noheater = same without it. linearize: one timed call after one warm-up (std = -).

## (ii) Eigenvalues (M4) and ratios to the formula rates

| state | abs lambda(J_G) | Re | Im | power its | status | abs/lambda_diff | max abs Ritz J_E k40 | k60 | #moved of 10 | /lambda_ac | max abs Ritz J_C k40 | k60 | #moved of 10 | /lambda_ac | jvp_rule J_E / J_C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_64 | 9.382e+04 | -9.382e+04 | 0 | 28 | ok | 1.046 | 165.8 | 165.8 | 9 | 0.9976 | 9.389e+04 | 9.389e+04 | 3 | 564.8 | stable_tangent / stable_tangent |
| H1_128 | 3.92e+05 | -3.92e+05 | 0 | 38 | ok | 1.098 | 331.2 | 331.4 | 8 | 0.9963 | 3.924e+05 | 3.924e+05 | 4 | 1180 | stable_tangent / stable_tangent |
| H2_64 | 4.609e+04 | -4.609e+04 | 0 | 27 | ok | 1.043 | 160.4 | 160.4 | 9 | 0.9735 | 4.616e+04 | 4.616e+04 | 2 | 280.2 | stable_tangent / stable_tangent |
| H2_128 | 1.917e+05 | -1.917e+05 | 0 | 37 | ok | 1.097 | 325.7 | 325.8 | 8 | 0.9882 | 1.92e+05 | 1.92e+05 | 3 | 582.3 | stable_tangent / stable_tangent |
| B1_64 | 3265 | -3265 | 0 | 26 | ok | 1.039 | 199.7 | 199 | 6 | 1.195 | 3315 | 3315 | 4 | 19.91 | stable_tangent / stable_tangent |
| B1_128 | 1.372e+04 | -1.372e+04 | 0 | 34 | ok | 1.094 | 387.8 | 387.9 | 7 | 1.19 | 1.385e+04 | 1.385e+04 | 2 | 42.5 | stable_tangent / stable_tangent |
| B2_64 | 233.9 | -233.9 | 0 | 25 | ok | 1.013 | 83.53 | 83.53 | 8 | 1.083 | 297.5 | 297.5 | 2 | 3.859 | stable_tangent / stable_tangent |
| B2_128 | 1104 | -1104 | 0 | 26 | ok | 1.117 | 153.2 | 153.2 | 9 | 0.9584 | 1183 | 1183 | 4 | 7.401 | stable_tangent / stable_tangent |
| T1_64 | 7.792 | -7.792 | 0 | 29 | ok | 1.102 | 926.4 | 926.4 | 0 | 5.992 | 922.9 | 922.9 | 0 | 5.969 | stable_tangent / stable_tangent |
| T1_128 | 31.14 | -31.14 | 0 | 29 | ok | 1.135 | 1175 | 1175 | 1 | 3.463 | 1178 | 1178 | 2 | 3.472 | stable_tangent / stable_tangent |

J_E (M4b) and J_C (M4c): stable_tangent JVP (variants *_stable_tangent); J_G (M4a): no WENO, jvp_rule none.


|z| = h |lambda| for h = h_RK3 x {1, 2, 5, 10, 20} (zL: J_G power; zN: max over the 10 largest J_E Ritz values; zC: same for J_C; complex values in eigs.json):

| state | z | h x1 | h x2 | h x5 | h x10 | h x20 |
|---|---|---|---|---|---|---|
| H1_64 | zL | 1.046 | 2.092 | 5.23 | 10.46 | 20.92 |
| H1_64 | zN | 0.001849 | 0.003698 | 0.009245 | 0.01849 | 0.03698 |
| H1_64 | zC | 1.047 | 2.094 | 5.234 | 10.47 | 20.94 |
| H1_128 | zL | 1.098 | 2.197 | 5.492 | 10.98 | 21.97 |
| H1_128 | zN | 0.0009285 | 0.001857 | 0.004643 | 0.009285 | 0.01857 |
| H1_128 | zC | 1.099 | 2.199 | 5.497 | 10.99 | 21.99 |
| H2_64 | zL | 1.043 | 2.087 | 5.217 | 10.43 | 20.87 |
| H2_64 | zN | 0.00363 | 0.00726 | 0.01815 | 0.0363 | 0.0726 |
| H2_64 | zC | 1.045 | 2.09 | 5.224 | 10.45 | 20.9 |
| H2_128 | zL | 1.097 | 2.193 | 5.483 | 10.97 | 21.93 |
| H2_128 | zN | 0.001863 | 0.003726 | 0.009316 | 0.01863 | 0.03726 |
| H2_128 | zC | 1.098 | 2.196 | 5.49 | 10.98 | 21.96 |
| B1_64 | zL | 1.039 | 2.078 | 5.195 | 10.39 | 20.78 |
| B1_64 | zN | 0.06334 | 0.1267 | 0.3167 | 0.6334 | 1.267 |
| B1_64 | zC | 1.055 | 2.11 | 5.275 | 10.55 | 21.1 |
| B1_128 | zL | 1.094 | 2.188 | 5.47 | 10.94 | 21.88 |
| B1_128 | zN | 0.03093 | 0.06185 | 0.1546 | 0.3093 | 0.6185 |
| B1_128 | zC | 1.105 | 2.209 | 5.523 | 11.05 | 22.09 |
| B2_64 | zL | 1.013 | 2.027 | 5.067 | 10.13 | 20.27 |
| B2_64 | zN | 0.362 | 0.724 | 1.81 | 3.62 | 7.24 |
| B2_64 | zC | 1.289 | 2.579 | 6.447 | 12.89 | 25.79 |
| B2_128 | zL | 1.117 | 2.233 | 5.583 | 11.17 | 22.33 |
| B2_128 | zN | 0.155 | 0.31 | 0.775 | 1.55 | 3.1 |
| B2_128 | zC | 1.197 | 2.394 | 5.984 | 11.97 | 23.94 |
| T1_64 | zL | 0.03222 | 0.06444 | 0.1611 | 0.3222 | 0.6444 |
| T1_64 | zN | 3.83 | 7.661 | 19.15 | 38.3 | 76.61 |
| T1_64 | zC | 3.816 | 7.632 | 19.08 | 38.16 | 76.32 |
| T1_128 | zL | 0.06186 | 0.1237 | 0.3093 | 0.6186 | 1.237 |
| T1_128 | zN | 2.334 | 4.668 | 11.67 | 23.34 | 46.68 |
| T1_128 | zC | 2.34 | 4.679 | 11.7 | 23.4 | 46.79 |

## (iii-a) Krylov counts on conduction operators (M5): (a) I - h/4 J_G, (b) 25/12 I - h J_G, (c) T4(-h J_G)

| state | N | operator_rhs | jvp_rule | h/h_RK3 | z_L | its 1e-6 | 1e-8 | 1e-10 | 1e-12 | count | #J applications | ms/it | total s | true final res | peak GB | (ms/it)/t_f | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 64 | a_hf_validate_jax_scipy | stock_jvp | 1 | 1.046 | 3 | 4 | 6 | 7 | 7 | 8 | 4.211 | 0.02948 | 1.676e-13 | 0.984 | 0.09757 | ok |
| H1 | 64 | a_hf | stock_jvp | 1 | 1.046 | 3 | 4 | 6 | 7 | 7 | 8 | 2.634 | 0.01844 | 1.676e-13 | 0.984 | 0.06103 | ok |
| H1 | 64 | a_hf | stock_jvp | 2 | 2.092 | 4 | 5 | 7 | 9 | 9 | 10 | 1.402 | 0.01262 | 1.265e-13 | 0.984 | 0.03248 | ok |
| H1 | 64 | a_hf | stock_jvp | 5 | 5.23 | 5 | 7 | 10 | 13 | 13 | 14 | 1.404 | 0.01825 | 1.966e-13 | 0.984 | 0.03252 | ok |
| H1 | 64 | a_hf | stock_jvp | 10 | 10.46 | 7 | 10 | 14 | 17 | 17 | 18 | 1.451 | 0.02466 | 5.003e-13 | 0.984 | 0.03361 | ok |
| H1 | 64 | a_hf | stock_jvp | 20 | 20.92 | 10 | 15 | 19 | 24 | 24 | 25 | 1.599 | 0.03837 | 3.376e-13 | 0.984 | 0.03704 | ok |
| H1 | 64 | a_rand | stock_jvp | 1 | 1.046 | 4 | 6 | 8 | 9 | 9 | 10 | 2.423 | 0.02181 | 5.256e-13 | 0.984 | 0.05613 | ok |
| H1 | 64 | a_rand | stock_jvp | 2 | 2.092 | 5 | 8 | 10 | 12 | 12 | 13 | 1.42 | 0.01704 | 1.287e-13 | 0.984 | 0.0329 | ok |
| H1 | 64 | a_rand | stock_jvp | 5 | 5.23 | 8 | 11 | 14 | 16 | 16 | 17 | 1.461 | 0.02338 | 5.846e-13 | 0.984 | 0.03386 | ok |
| H1 | 64 | a_rand | stock_jvp | 10 | 10.46 | 11 | 14 | 18 | 22 | 22 | 23 | 1.556 | 0.03423 | 3.244e-13 | 0.984 | 0.03604 | ok |
| H1 | 64 | a_rand | stock_jvp | 20 | 20.92 | 14 | 20 | 24 | 29 | 29 | 30 | 1.682 | 0.04878 | 8.861e-13 | 0.984 | 0.03897 | ok |
| H1 | 64 | b_hf | stock_jvp | 1 | 1.046 | 4 | 5 | 7 | 9 | 9 | 10 | 2.284 | 0.02056 | 9.011e-14 | 0.984 | 0.05292 | ok |
| H1 | 64 | b_hf | stock_jvp | 2 | 2.092 | 5 | 6 | 9 | 11 | 11 | 12 | 1.353 | 0.01489 | 5.906e-13 | 0.984 | 0.03135 | ok |
| H1 | 64 | b_hf | stock_jvp | 5 | 5.23 | 7 | 10 | 14 | 17 | 17 | 18 | 1.418 | 0.0241 | 3.124e-13 | 0.984 | 0.03284 | ok |
| H1 | 64 | b_hf | stock_jvp | 10 | 10.46 | 10 | 15 | 19 | 23 | 23 | 24 | 1.515 | 0.03485 | 6.484e-13 | 0.984 | 0.03511 | ok |
| H1 | 64 | b_hf | stock_jvp | 20 | 20.92 | 15 | 21 | 27 | 32 | 32 | 34 | 1.647 | 0.0527 | 7.934e-13 | 0.984 | 0.03815 | ok |
| H1 | 64 | b_rand | stock_jvp | 1 | 1.046 | 5 | 7 | 9 | 11 | 11 | 12 | 3.103 | 0.03414 | 9.186e-13 | 0.984 | 0.0719 | ok |
| H1 | 64 | b_rand | stock_jvp | 2 | 2.092 | 7 | 10 | 12 | 15 | 15 | 16 | 1.673 | 0.0251 | 2.014e-13 | 0.984 | 0.03876 | ok |
| H1 | 64 | b_rand | stock_jvp | 5 | 5.23 | 10 | 14 | 18 | 21 | 21 | 22 | 1.716 | 0.03604 | 7.066e-13 | 0.984 | 0.03976 | ok |
| H1 | 64 | b_rand | stock_jvp | 10 | 10.46 | 14 | 19 | 24 | 29 | 29 | 30 | 1.876 | 0.05439 | 5.284e-13 | 0.984 | 0.04345 | ok |
| H1 | 64 | b_rand | stock_jvp | 20 | 20.92 | 20 | 26 | 34 | 41 | 41 | 43 | 1.818 | 0.07456 | 6.199e-13 | 0.984 | 0.04213 | ok |
| H1 | 64 | c_hf | stock_jvp | 1 | 1.046 | 5 | 7 | 10 | 13 | 13 | 56 | 3.758 | 0.04886 | 4.018e-13 | 0.984 | 0.08707 | ok |
| H1 | 64 | c_hf | stock_jvp | 2 | 2.092 | 8 | 12 | 16 | 20 | 20 | 84 | 3.164 | 0.06328 | 4.668e-13 | 0.984 | 0.07331 | ok |
| H1 | 64 | c_hf | stock_jvp | 5 | 5.23 | 22 | 29 | 39 | 49 | 49 | 204 | 3.252 | 0.1594 | 6.162e-13 | 0.984 | 0.07535 | ok |
| H1 | 64 | c_hf | stock_jvp | 10 | 10.46 | 61 | 87 | 113 | 139 | 139 | 576 | 3.294 | 0.4579 | 9.459e-13 | 0.984 | 0.07632 | ok |
| H1 | 64 | c_hf | stock_jvp | 20 | 20.92 | 288 | 398 | 505 | 618 | 619 | 2564 | 3.323 | 2.057 | 9.901e-13 | 0.984 | 0.07698 | ok |
| H1 | 64 | c_rand | stock_jvp | 1 | 1.046 | 9 | 12 | 15 | 18 | 18 | 76 | 3.775 | 0.06795 | 3.951e-13 | 0.984 | 0.08746 | ok |
| H1 | 64 | c_rand | stock_jvp | 2 | 2.092 | 15 | 20 | 25 | 30 | 30 | 124 | 3.356 | 0.1007 | 3.528e-13 | 0.984 | 0.07775 | ok |
| H1 | 64 | c_rand | stock_jvp | 5 | 5.23 | 43 | 57 | 73 | 88 | 88 | 364 | 3.322 | 0.2923 | 7.449e-13 | 0.984 | 0.07696 | ok |
| H1 | 64 | c_rand | stock_jvp | 10 | 10.46 | 143 | 200 | 257 | 312 | 312 | 1292 | 3.324 | 1.037 | 9.726e-13 | 0.984 | 0.07701 | ok |
| H1 | 64 | c_rand | stock_jvp | 20 | 20.92 | 1012 | 1324 | 1619 | 1920 | 1920 | 7936 | 3.333 | 6.4 | 8.803e-13 | 0.984 | 0.07722 | ok |
| H1 | 128 | a_hf | stock_jvp | 1 | 1.098 | 3 | 3 | 4 | 5 | 5 | 6 | 14.63 | 0.07316 | 3.611e-13 | 7.223 | 0.339 | ok |
| H1 | 128 | a_hf | stock_jvp | 2 | 2.197 | 3 | 4 | 5 | 7 | 7 | 8 | 11.17 | 0.07819 | 9.427e-14 | 7.223 | 0.2588 | ok |
| H1 | 128 | a_hf | stock_jvp | 5 | 5.492 | 3 | 5 | 7 | 10 | 10 | 11 | 12.02 | 0.1202 | 3.133e-13 | 7.223 | 0.2785 | ok |
| H1 | 128 | a_hf | stock_jvp | 10 | 10.98 | 4 | 6 | 10 | 14 | 14 | 15 | 12.74 | 0.1783 | 4.917e-13 | 7.223 | 0.2951 | ok |
| H1 | 128 | a_hf | stock_jvp | 20 | 21.97 | 5 | 10 | 15 | 20 | 20 | 21 | 14.85 | 0.297 | 8.23e-13 | 7.223 | 0.3441 | ok |
| H1 | 128 | a_rand | stock_jvp | 1 | 1.098 | 5 | 6 | 8 | 9 | 9 | 10 | 13.79 | 0.1241 | 8.408e-13 | 7.223 | 0.3196 | ok |
| H1 | 128 | a_rand | stock_jvp | 2 | 2.197 | 6 | 8 | 10 | 12 | 12 | 13 | 12.54 | 0.1505 | 2.149e-13 | 7.223 | 0.2905 | ok |
| H1 | 128 | a_rand | stock_jvp | 5 | 5.492 | 8 | 11 | 14 | 17 | 17 | 18 | 13.82 | 0.2349 | 3.389e-13 | 7.223 | 0.3202 | ok |
| H1 | 128 | a_rand | stock_jvp | 10 | 10.98 | 11 | 15 | 19 | 23 | 23 | 24 | 15.43 | 0.3548 | 3.056e-13 | 7.223 | 0.3574 | ok |
| H1 | 128 | a_rand | stock_jvp | 20 | 21.97 | 15 | 20 | 26 | 31 | 31 | 33 | 17.48 | 0.5418 | 7.496e-13 | 7.223 | 0.4049 | ok |
| H1 | 128 | b_hf | stock_jvp | 1 | 1.098 | 3 | 4 | 5 | 6 | 6 | 7 | 11.66 | 0.06995 | 9.964e-13 | 7.223 | 0.2701 | ok |
| H1 | 128 | b_hf | stock_jvp | 2 | 2.197 | 3 | 4 | 6 | 9 | 9 | 10 | 10.54 | 0.09483 | 1.801e-13 | 7.223 | 0.2441 | ok |
| H1 | 128 | b_hf | stock_jvp | 5 | 5.492 | 4 | 6 | 10 | 14 | 14 | 15 | 11.74 | 0.1643 | 3.312e-13 | 7.223 | 0.2719 | ok |
| H1 | 128 | b_hf | stock_jvp | 10 | 10.98 | 5 | 10 | 15 | 20 | 20 | 21 | 13.44 | 0.2687 | 5.257e-13 | 7.223 | 0.3113 | ok |
| H1 | 128 | b_hf | stock_jvp | 20 | 21.97 | 9 | 16 | 23 | 30 | 30 | 31 | 16.23 | 0.4868 | 5.08e-13 | 7.223 | 0.3759 | ok |
| H1 | 128 | b_rand | stock_jvp | 1 | 1.098 | 6 | 8 | 10 | 12 | 12 | 13 | 13.61 | 0.1633 | 1.434e-13 | 7.223 | 0.3152 | ok |
| H1 | 128 | b_rand | stock_jvp | 2 | 2.197 | 7 | 10 | 12 | 15 | 15 | 16 | 13.13 | 0.197 | 5.065e-13 | 7.223 | 0.3043 | ok |
| H1 | 128 | b_rand | stock_jvp | 5 | 5.492 | 11 | 15 | 18 | 22 | 22 | 23 | 15.15 | 0.3333 | 6.293e-13 | 7.223 | 0.351 | ok |
| H1 | 128 | b_rand | stock_jvp | 10 | 10.98 | 15 | 20 | 25 | 30 | 30 | 31 | 17.63 | 0.5289 | 8.416e-13 | 7.223 | 0.4085 | ok |
| H1 | 128 | b_rand | stock_jvp | 20 | 21.97 | 21 | 28 | 35 | 43 | 43 | 45 | 15.96 | 0.6862 | 6.473e-13 | 7.223 | 0.3697 | ok |
| H1 | 128 | c_hf | stock_jvp | 1 | 1.098 | 3 | 4 | 7 | 10 | 10 | 44 | 28.63 | 0.2863 | 6.894e-13 | 7.365 | 0.6633 | ok |
| H1 | 128 | c_hf | stock_jvp | 2 | 2.197 | 4 | 8 | 13 | 18 | 18 | 76 | 29.04 | 0.5228 | 5.149e-13 | 7.365 | 0.6729 | ok |
| H1 | 128 | c_hf | stock_jvp | 5 | 5.492 | 15 | 28 | 43 | 57 | 57 | 236 | 31.73 | 1.808 | 8.024e-13 | 7.365 | 0.735 | ok |
| H1 | 128 | c_hf | stock_jvp | 10 | 10.98 | 68 | 117 | 168 | 221 | 221 | 916 | 31.84 | 7.036 | 9.296e-13 | 7.365 | 0.7376 | ok |
| H1 | 128 | c_hf | stock_jvp | 20 | 21.97 | 558 | 871 | 1186 | 1510 | 1511 | 6252 | 32.01 | 48.36 | 9.949e-13 | 7.365 | 0.7416 | ok |
| H1 | 128 | c_rand | stock_jvp | 1 | 1.098 | 9 | 13 | 16 | 19 | 19 | 80 | 31.14 | 0.5917 | 4.963e-13 | 7.223 | 0.7215 | ok |
| H1 | 128 | c_rand | stock_jvp | 2 | 2.197 | 16 | 22 | 27 | 34 | 34 | 144 | 32.72 | 1.112 | 4.695e-13 | 7.223 | 0.758 | ok |
| H1 | 128 | c_rand | stock_jvp | 5 | 5.492 | 52 | 71 | 90 | 110 | 110 | 456 | 32.46 | 3.571 | 8.926e-13 | 7.223 | 0.7521 | ok |
| H1 | 128 | c_rand | stock_jvp | 10 | 10.98 | 198 | 281 | 362 | 441 | 441 | 1824 | 32.53 | 14.35 | 9.546e-13 | 7.223 | 0.7538 | ok |
| H1 | 128 | c_rand | stock_jvp | 20 | 21.97 | 1514 | 1888 | 2173 | 2423 | 2423 | 10016 | 32.57 | 78.92 | 9.962e-13 | 7.223 | 0.7546 | ok |
| H2 | 64 | a_hf | stock_jvp | 1 | 1.043 | 3 | 4 | 6 | 7 | 7 | 8 | 2.589 | 0.01813 | 4.755e-13 | 0.984 | 0.05813 | ok |
| H2 | 64 | a_hf | stock_jvp | 2 | 2.087 | 4 | 5 | 7 | 9 | 9 | 10 | 1.405 | 0.01265 | 2.865e-13 | 0.984 | 0.03155 | ok |
| H2 | 64 | a_hf | stock_jvp | 5 | 5.217 | 5 | 8 | 10 | 13 | 13 | 14 | 1.414 | 0.01839 | 1.644e-13 | 0.984 | 0.03175 | ok |
| H2 | 64 | a_hf | stock_jvp | 10 | 10.43 | 7 | 11 | 14 | 17 | 17 | 18 | 1.458 | 0.02479 | 6.006e-13 | 0.984 | 0.03274 | ok |
| H2 | 64 | a_hf | stock_jvp | 20 | 20.87 | 11 | 15 | 19 | 24 | 24 | 25 | 1.578 | 0.03787 | 3.591e-13 | 0.984 | 0.03542 | ok |
| H2 | 64 | a_rand | stock_jvp | 1 | 1.043 | 4 | 6 | 8 | 9 | 9 | 10 | 2.434 | 0.0219 | 4.295e-13 | 0.984 | 0.05464 | ok |
| H2 | 64 | a_rand | stock_jvp | 2 | 2.087 | 5 | 7 | 9 | 12 | 12 | 13 | 1.425 | 0.0171 | 9.737e-14 | 0.984 | 0.032 | ok |
| H2 | 64 | a_rand | stock_jvp | 5 | 5.217 | 8 | 11 | 13 | 16 | 16 | 17 | 1.442 | 0.02307 | 4.321e-13 | 0.984 | 0.03237 | ok |
| H2 | 64 | a_rand | stock_jvp | 10 | 10.43 | 10 | 14 | 18 | 21 | 21 | 22 | 1.523 | 0.03199 | 8.11e-13 | 0.984 | 0.0342 | ok |
| H2 | 64 | a_rand | stock_jvp | 20 | 20.87 | 14 | 19 | 24 | 29 | 29 | 30 | 1.669 | 0.0484 | 6.384e-13 | 0.984 | 0.03747 | ok |
| H2 | 64 | b_hf | stock_jvp | 1 | 1.043 | 4 | 5 | 7 | 9 | 9 | 10 | 3.147 | 0.02832 | 2.049e-13 | 0.984 | 0.07065 | ok |
| H2 | 64 | b_hf | stock_jvp | 2 | 2.087 | 5 | 7 | 9 | 11 | 11 | 12 | 1.679 | 0.01847 | 7.85e-13 | 0.984 | 0.03769 | ok |
| H2 | 64 | b_hf | stock_jvp | 5 | 5.217 | 7 | 10 | 13 | 17 | 17 | 18 | 1.73 | 0.02941 | 3.751e-13 | 0.984 | 0.03884 | ok |
| H2 | 64 | b_hf | stock_jvp | 10 | 10.43 | 10 | 15 | 19 | 23 | 23 | 24 | 1.776 | 0.04085 | 6.204e-13 | 0.984 | 0.03987 | ok |
| H2 | 64 | b_hf | stock_jvp | 20 | 20.87 | 15 | 21 | 27 | 32 | 32 | 34 | 1.979 | 0.06333 | 7.233e-13 | 0.984 | 0.04443 | ok |
| H2 | 64 | b_rand | stock_jvp | 1 | 1.043 | 5 | 7 | 9 | 11 | 11 | 12 | 2.083 | 0.02292 | 7.243e-13 | 0.984 | 0.04677 | ok |
| H2 | 64 | b_rand | stock_jvp | 2 | 2.087 | 7 | 10 | 12 | 15 | 15 | 16 | 1.378 | 0.02067 | 1.439e-13 | 0.984 | 0.03093 | ok |
| H2 | 64 | b_rand | stock_jvp | 5 | 5.217 | 10 | 14 | 17 | 21 | 21 | 22 | 1.466 | 0.03078 | 5.009e-13 | 0.984 | 0.0329 | ok |
| H2 | 64 | b_rand | stock_jvp | 10 | 10.43 | 14 | 19 | 24 | 28 | 28 | 29 | 1.602 | 0.04485 | 9.127e-13 | 0.984 | 0.03596 | ok |
| H2 | 64 | b_rand | stock_jvp | 20 | 20.87 | 19 | 26 | 33 | 40 | 40 | 42 | 1.548 | 0.06194 | 8.025e-13 | 0.984 | 0.03476 | ok |
| H2 | 64 | c_hf | stock_jvp | 1 | 1.043 | 5 | 8 | 10 | 13 | 13 | 56 | 4.754 | 0.0618 | 3.282e-13 | 0.984 | 0.1067 | ok |
| H2 | 64 | c_hf | stock_jvp | 2 | 2.087 | 8 | 12 | 16 | 20 | 20 | 84 | 3.574 | 0.07149 | 3.925e-13 | 0.984 | 0.08024 | ok |
| H2 | 64 | c_hf | stock_jvp | 5 | 5.217 | 22 | 28 | 39 | 48 | 48 | 200 | 3.678 | 0.1766 | 6.426e-13 | 0.984 | 0.08258 | ok |
| H2 | 64 | c_hf | stock_jvp | 10 | 10.43 | 59 | 83 | 108 | 132 | 132 | 548 | 3.81 | 0.5029 | 9.901e-13 | 0.984 | 0.08553 | ok |
| H2 | 64 | c_hf | stock_jvp | 20 | 20.87 | 264 | 368 | 470 | 564 | 565 | 2340 | 4.014 | 2.268 | 9.919e-13 | 0.984 | 0.09012 | ok |
| H2 | 64 | c_rand | stock_jvp | 1 | 1.043 | 9 | 12 | 15 | 18 | 18 | 76 | 3.631 | 0.06536 | 2.821e-13 | 0.984 | 0.08151 | ok |
| H2 | 64 | c_rand | stock_jvp | 2 | 2.087 | 14 | 19 | 24 | 29 | 29 | 120 | 3.34 | 0.09686 | 6.146e-13 | 0.984 | 0.07498 | ok |
| H2 | 64 | c_rand | stock_jvp | 5 | 5.217 | 41 | 55 | 71 | 86 | 86 | 356 | 3.313 | 0.2849 | 7.198e-13 | 0.984 | 0.07437 | ok |
| H2 | 64 | c_rand | stock_jvp | 10 | 10.43 | 133 | 189 | 243 | 297 | 297 | 1228 | 3.318 | 0.9855 | 9.794e-13 | 0.984 | 0.07449 | ok |
| H2 | 64 | c_rand | stock_jvp | 20 | 20.87 | 915 | 1281 | 1635 | 1989 | 1989 | 8224 | 3.334 | 6.631 | 9.823e-13 | 0.984 | 0.07485 | ok |
| H2 | 128 | a_hf | stock_jvp | 1 | 1.097 | 3 | 3 | 4 | 6 | 6 | 7 | 11.73 | 0.07036 | 2.138e-13 | 7.223 | 0.2632 | ok |
| H2 | 128 | a_hf | stock_jvp | 2 | 2.193 | 3 | 4 | 6 | 8 | 8 | 9 | 10.27 | 0.08215 | 1.103e-13 | 7.223 | 0.2305 | ok |
| H2 | 128 | a_hf | stock_jvp | 5 | 5.483 | 3 | 5 | 8 | 11 | 11 | 12 | 11.15 | 0.1227 | 5.375e-13 | 7.223 | 0.2503 | ok |
| H2 | 128 | a_hf | stock_jvp | 10 | 10.97 | 4 | 8 | 12 | 16 | 16 | 17 | 12.16 | 0.1945 | 2.944e-13 | 7.223 | 0.2729 | ok |
| H2 | 128 | a_hf | stock_jvp | 20 | 21.93 | 7 | 12 | 17 | 22 | 22 | 23 | 13.95 | 0.307 | 7.532e-13 | 7.223 | 0.3132 | ok |
| H2 | 128 | a_rand | stock_jvp | 1 | 1.097 | 4 | 6 | 8 | 9 | 9 | 10 | 11.52 | 0.1037 | 6.777e-13 | 7.223 | 0.2586 | ok |
| H2 | 128 | a_rand | stock_jvp | 2 | 2.193 | 6 | 8 | 10 | 12 | 12 | 13 | 10.96 | 0.1315 | 1.728e-13 | 7.223 | 0.246 | ok |
| H2 | 128 | a_rand | stock_jvp | 5 | 5.483 | 8 | 11 | 14 | 17 | 17 | 18 | 12.57 | 0.2137 | 2.582e-13 | 7.223 | 0.2822 | ok |
| H2 | 128 | a_rand | stock_jvp | 10 | 10.97 | 11 | 15 | 18 | 22 | 22 | 23 | 13.94 | 0.3068 | 7.479e-13 | 7.223 | 0.313 | ok |
| H2 | 128 | a_rand | stock_jvp | 20 | 21.93 | 15 | 20 | 25 | 30 | 30 | 31 | 16.36 | 0.4907 | 9.731e-13 | 7.223 | 0.3672 | ok |
| H2 | 128 | b_hf | stock_jvp | 1 | 1.097 | 3 | 4 | 6 | 7 | 7 | 8 | 13.95 | 0.09763 | 8.505e-13 | 7.223 | 0.3131 | ok |
| H2 | 128 | b_hf | stock_jvp | 2 | 2.193 | 3 | 5 | 7 | 10 | 10 | 11 | 12.15 | 0.1215 | 2.893e-13 | 7.223 | 0.2728 | ok |
| H2 | 128 | b_hf | stock_jvp | 5 | 5.483 | 4 | 8 | 12 | 15 | 15 | 16 | 13.28 | 0.1991 | 7.47e-13 | 7.223 | 0.298 | ok |
| H2 | 128 | b_hf | stock_jvp | 10 | 10.97 | 7 | 12 | 17 | 22 | 22 | 23 | 15.27 | 0.336 | 4.723e-13 | 7.223 | 0.3428 | ok |
| H2 | 128 | b_hf | stock_jvp | 20 | 21.93 | 12 | 18 | 25 | 32 | 32 | 34 | 17.31 | 0.554 | 6.729e-13 | 7.223 | 0.3887 | ok |
| H2 | 128 | b_rand | stock_jvp | 1 | 1.097 | 5 | 8 | 10 | 12 | 12 | 13 | 11.94 | 0.1433 | 1.154e-13 | 7.223 | 0.2681 | ok |
| H2 | 128 | b_rand | stock_jvp | 2 | 2.193 | 7 | 10 | 12 | 15 | 15 | 16 | 11.75 | 0.1762 | 3.967e-13 | 7.223 | 0.2638 | ok |
| H2 | 128 | b_rand | stock_jvp | 5 | 5.483 | 10 | 14 | 18 | 22 | 22 | 23 | 13.95 | 0.3069 | 4.593e-13 | 7.223 | 0.3132 | ok |
| H2 | 128 | b_rand | stock_jvp | 10 | 10.97 | 14 | 20 | 25 | 30 | 30 | 31 | 16.23 | 0.4868 | 5.847e-13 | 7.223 | 0.3643 | ok |
| H2 | 128 | b_rand | stock_jvp | 20 | 21.93 | 20 | 27 | 35 | 42 | 42 | 44 | 14.75 | 0.6196 | 7.956e-13 | 7.223 | 0.3312 | ok |
| H2 | 128 | c_hf | stock_jvp | 1 | 1.097 | 3 | 6 | 9 | 12 | 12 | 52 | 30.19 | 0.3622 | 4.166e-13 | 7.365 | 0.6777 | ok |
| H2 | 128 | c_hf | stock_jvp | 2 | 2.193 | 5 | 11 | 15 | 20 | 20 | 84 | 30.48 | 0.6097 | 5.369e-13 | 7.365 | 0.6844 | ok |
| H2 | 128 | c_hf | stock_jvp | 5 | 5.483 | 20 | 33 | 48 | 60 | 60 | 248 | 33.25 | 1.995 | 9.617e-13 | 7.365 | 0.7465 | ok |
| H2 | 128 | c_hf | stock_jvp | 10 | 10.97 | 79 | 128 | 172 | 223 | 223 | 924 | 32.37 | 7.218 | 9.334e-13 | 7.365 | 0.7267 | ok |
| H2 | 128 | c_hf | stock_jvp | 20 | 21.93 | 566 | 851 | 1136 | 1415 | 1416 | 5860 | 32.5 | 46.01 | 9.947e-13 | 7.365 | 0.7295 | ok |
| H2 | 128 | c_rand | stock_jvp | 1 | 1.097 | 9 | 12 | 16 | 19 | 19 | 80 | 29.79 | 0.5659 | 3.743e-13 | 7.223 | 0.6687 | ok |
| H2 | 128 | c_rand | stock_jvp | 2 | 2.193 | 16 | 21 | 27 | 33 | 33 | 140 | 31.97 | 1.055 | 6.911e-13 | 7.223 | 0.7177 | ok |
| H2 | 128 | c_rand | stock_jvp | 5 | 5.483 | 50 | 69 | 88 | 108 | 108 | 448 | 31.33 | 3.383 | 9.317e-13 | 7.223 | 0.7032 | ok |
| H2 | 128 | c_rand | stock_jvp | 10 | 10.97 | 189 | 268 | 349 | 431 | 431 | 1784 | 31.78 | 13.7 | 9.624e-13 | 7.223 | 0.7135 | ok |
| H2 | 128 | c_rand | stock_jvp | 20 | 21.93 | 1504 | 1934 | 2329 | 2644 | 2644 | 10932 | 31.81 | 84.11 | 9.909e-13 | 7.223 | 0.7141 | ok |
| B1 | 64 | a_hf | stock_jvp | 1 | 1.039 | 4 | 5 | 7 | 8 | 8 | 9 | 4.058 | 0.03246 | 7.268e-13 | 0.984 | 0.09161 | ok |
| B1 | 64 | a_hf | stock_jvp | 2 | 2.078 | 5 | 7 | 9 | 10 | 10 | 11 | 1.705 | 0.01705 | 3.97e-13 | 0.984 | 0.03849 | ok |
| B1 | 64 | a_hf | stock_jvp | 5 | 5.195 | 7 | 9 | 12 | 14 | 14 | 15 | 1.773 | 0.02482 | 2.14e-13 | 0.984 | 0.04002 | ok |
| B1 | 64 | a_hf | stock_jvp | 10 | 10.39 | 9 | 12 | 15 | 18 | 18 | 19 | 1.755 | 0.03159 | 4.448e-13 | 0.984 | 0.03962 | ok |
| B1 | 64 | a_hf | stock_jvp | 20 | 20.78 | 12 | 16 | 20 | 24 | 24 | 25 | 1.829 | 0.04391 | 2.158e-13 | 0.984 | 0.0413 | ok |
| B1 | 64 | a_rand | stock_jvp | 1 | 1.039 | 4 | 6 | 7 | 9 | 9 | 10 | 2.455 | 0.0221 | 2.175e-13 | 0.984 | 0.05543 | ok |
| B1 | 64 | a_rand | stock_jvp | 2 | 2.078 | 5 | 7 | 9 | 11 | 11 | 12 | 1.408 | 0.01549 | 4.592e-13 | 0.984 | 0.03179 | ok |
| B1 | 64 | a_rand | stock_jvp | 5 | 5.195 | 7 | 10 | 13 | 15 | 15 | 16 | 1.447 | 0.0217 | 9.74e-13 | 0.984 | 0.03266 | ok |
| B1 | 64 | a_rand | stock_jvp | 10 | 10.39 | 10 | 13 | 17 | 21 | 21 | 22 | 1.537 | 0.03227 | 3.127e-13 | 0.984 | 0.03469 | ok |
| B1 | 64 | a_rand | stock_jvp | 20 | 20.78 | 13 | 18 | 23 | 28 | 28 | 29 | 1.666 | 0.04664 | 6.188e-13 | 0.984 | 0.0376 | ok |
| B1 | 64 | b_hf | stock_jvp | 1 | 1.039 | 5 | 7 | 8 | 10 | 10 | 11 | 3.341 | 0.03341 | 2.768e-13 | 0.984 | 0.07543 | ok |
| B1 | 64 | b_hf | stock_jvp | 2 | 2.078 | 6 | 8 | 10 | 13 | 13 | 14 | 1.493 | 0.01941 | 1.107e-13 | 0.984 | 0.0337 | ok |
| B1 | 64 | b_hf | stock_jvp | 5 | 5.195 | 9 | 12 | 15 | 18 | 18 | 19 | 1.682 | 0.03028 | 2.742e-13 | 0.984 | 0.03798 | ok |
| B1 | 64 | b_hf | stock_jvp | 10 | 10.39 | 12 | 16 | 20 | 23 | 23 | 24 | 1.691 | 0.03889 | 6.261e-13 | 0.984 | 0.03817 | ok |
| B1 | 64 | b_hf | stock_jvp | 20 | 20.78 | 17 | 22 | 26 | 30 | 30 | 31 | 1.801 | 0.05403 | 6.193e-13 | 0.984 | 0.04066 | ok |
| B1 | 64 | b_rand | stock_jvp | 1 | 1.039 | 5 | 7 | 9 | 11 | 11 | 12 | 2.096 | 0.02306 | 3.167e-13 | 0.984 | 0.04733 | ok |
| B1 | 64 | b_rand | stock_jvp | 2 | 2.078 | 6 | 9 | 12 | 14 | 14 | 15 | 1.369 | 0.01917 | 4.01e-13 | 0.984 | 0.03091 | ok |
| B1 | 64 | b_rand | stock_jvp | 5 | 5.195 | 9 | 13 | 17 | 20 | 20 | 21 | 1.491 | 0.02982 | 7.613e-13 | 0.984 | 0.03366 | ok |
| B1 | 64 | b_rand | stock_jvp | 10 | 10.39 | 13 | 18 | 23 | 27 | 27 | 28 | 1.608 | 0.04341 | 9.733e-13 | 0.984 | 0.0363 | ok |
| B1 | 64 | b_rand | stock_jvp | 20 | 20.78 | 18 | 24 | 31 | 39 | 39 | 41 | 1.576 | 0.06148 | 6.082e-13 | 0.984 | 0.03559 | ok |
| B1 | 64 | c_hf | stock_jvp | 1 | 1.039 | 7 | 9 | 12 | 14 | 14 | 60 | 3.727 | 0.05218 | 5.085e-13 | 0.984 | 0.08414 | ok |
| B1 | 64 | c_hf | stock_jvp | 2 | 2.078 | 10 | 14 | 17 | 20 | 20 | 84 | 3.174 | 0.06348 | 4.258e-13 | 0.984 | 0.07165 | ok |
| B1 | 64 | c_hf | stock_jvp | 5 | 5.195 | 21 | 26 | 32 | 41 | 41 | 172 | 3.261 | 0.1337 | 9.528e-13 | 0.984 | 0.07362 | ok |
| B1 | 64 | c_hf | stock_jvp | 10 | 10.39 | 50 | 63 | 83 | 105 | 105 | 436 | 3.307 | 0.3472 | 7.305e-13 | 0.984 | 0.07465 | ok |
| B1 | 64 | c_hf | stock_jvp | 20 | 20.78 | 179 | 247 | 320 | 383 | 383 | 1584 | 3.313 | 1.269 | 9.688e-13 | 0.984 | 0.07479 | ok |
| B1 | 64 | c_rand | stock_jvp | 1 | 1.039 | 8 | 11 | 14 | 17 | 17 | 72 | 4.484 | 0.07623 | 5.038e-13 | 0.984 | 0.1012 | ok |
| B1 | 64 | c_rand | stock_jvp | 2 | 2.078 | 13 | 18 | 23 | 28 | 28 | 116 | 3.654 | 0.1023 | 4.104e-13 | 0.984 | 0.08249 | ok |
| B1 | 64 | c_rand | stock_jvp | 5 | 5.195 | 36 | 50 | 65 | 80 | 80 | 332 | 3.696 | 0.2957 | 8.935e-13 | 0.984 | 0.08343 | ok |
| B1 | 64 | c_rand | stock_jvp | 10 | 10.39 | 114 | 169 | 223 | 275 | 275 | 1140 | 3.814 | 1.049 | 9.822e-13 | 0.984 | 0.08611 | ok |
| B1 | 64 | c_rand | stock_jvp | 20 | 20.78 | 660 | 962 | 1277 | 1576 | 1576 | 6516 | 3.831 | 6.038 | 9.963e-13 | 0.984 | 0.08649 | ok |
| B1 | 128 | a_hf | stock_jvp | 1 | 1.094 | 3 | 5 | 6 | 7 | 7 | 8 | 11.64 | 0.08147 | 9.322e-13 | 7.223 | 0.2627 | ok |
| B1 | 128 | a_hf | stock_jvp | 2 | 2.188 | 4 | 6 | 7 | 9 | 9 | 10 | 10.43 | 0.09384 | 8.757e-13 | 7.223 | 0.2354 | ok |
| B1 | 128 | a_hf | stock_jvp | 5 | 5.47 | 6 | 8 | 11 | 14 | 14 | 15 | 11.61 | 0.1625 | 2.585e-13 | 7.223 | 0.2621 | ok |
| B1 | 128 | a_hf | stock_jvp | 10 | 10.94 | 8 | 11 | 15 | 18 | 18 | 19 | 12.79 | 0.2302 | 9.983e-13 | 7.223 | 0.2887 | ok |
| B1 | 128 | a_hf | stock_jvp | 20 | 21.88 | 11 | 16 | 21 | 26 | 26 | 27 | 15.11 | 0.3928 | 4.801e-13 | 7.223 | 0.3411 | ok |
| B1 | 128 | a_rand | stock_jvp | 1 | 1.094 | 4 | 6 | 7 | 9 | 9 | 10 | 11.49 | 0.1034 | 3.274e-13 | 7.223 | 0.2593 | ok |
| B1 | 128 | a_rand | stock_jvp | 2 | 2.188 | 5 | 7 | 9 | 11 | 11 | 12 | 10.83 | 0.1191 | 7.763e-13 | 7.223 | 0.2444 | ok |
| B1 | 128 | a_rand | stock_jvp | 5 | 5.47 | 7 | 10 | 13 | 16 | 16 | 17 | 12.17 | 0.1946 | 5.451e-13 | 7.223 | 0.2746 | ok |
| B1 | 128 | a_rand | stock_jvp | 10 | 10.94 | 10 | 14 | 18 | 21 | 21 | 22 | 13.59 | 0.2853 | 9.757e-13 | 7.223 | 0.3067 | ok |
| B1 | 128 | a_rand | stock_jvp | 20 | 21.88 | 13 | 19 | 24 | 29 | 29 | 30 | 15.98 | 0.4633 | 9.021e-13 | 7.223 | 0.3607 | ok |
| B1 | 128 | b_hf | stock_jvp | 1 | 1.094 | 4 | 6 | 7 | 9 | 9 | 10 | 11.65 | 0.1048 | 6.293e-13 | 7.223 | 0.2629 | ok |
| B1 | 128 | b_hf | stock_jvp | 2 | 2.188 | 5 | 7 | 10 | 12 | 12 | 13 | 11.29 | 0.1355 | 6.107e-13 | 7.223 | 0.2549 | ok |
| B1 | 128 | b_hf | stock_jvp | 5 | 5.47 | 7 | 11 | 15 | 18 | 18 | 19 | 12.98 | 0.2337 | 6.287e-13 | 7.223 | 0.2931 | ok |
| B1 | 128 | b_hf | stock_jvp | 10 | 10.94 | 11 | 16 | 21 | 25 | 25 | 26 | 14.98 | 0.3745 | 7.586e-13 | 7.223 | 0.3382 | ok |
| B1 | 128 | b_hf | stock_jvp | 20 | 21.88 | 16 | 23 | 29 | 36 | 36 | 38 | 15.32 | 0.5516 | 7.113e-13 | 7.223 | 0.3459 | ok |
| B1 | 128 | b_rand | stock_jvp | 1 | 1.094 | 5 | 7 | 9 | 11 | 11 | 12 | 13.61 | 0.1498 | 5.375e-13 | 7.223 | 0.3074 | ok |
| B1 | 128 | b_rand | stock_jvp | 2 | 2.188 | 7 | 9 | 12 | 15 | 15 | 16 | 13.19 | 0.1978 | 1.79e-13 | 7.223 | 0.2977 | ok |
| B1 | 128 | b_rand | stock_jvp | 5 | 5.47 | 10 | 14 | 17 | 21 | 21 | 22 | 14.85 | 0.3118 | 6.151e-13 | 7.223 | 0.3352 | ok |
| B1 | 128 | b_rand | stock_jvp | 10 | 10.94 | 13 | 18 | 24 | 29 | 29 | 30 | 17.18 | 0.4984 | 5.529e-13 | 7.223 | 0.388 | ok |
| B1 | 128 | b_rand | stock_jvp | 20 | 21.88 | 18 | 26 | 33 | 41 | 41 | 43 | 15.93 | 0.6532 | 5.866e-13 | 7.223 | 0.3596 | ok |
| B1 | 128 | c_hf | stock_jvp | 1 | 1.094 | 6 | 9 | 12 | 15 | 15 | 64 | 28.94 | 0.434 | 2.557e-13 | 7.365 | 0.6532 | ok |
| B1 | 128 | c_hf | stock_jvp | 2 | 2.188 | 10 | 15 | 19 | 24 | 24 | 100 | 30.53 | 0.7327 | 4.122e-13 | 7.365 | 0.6892 | ok |
| B1 | 128 | c_hf | stock_jvp | 5 | 5.47 | 29 | 43 | 56 | 69 | 69 | 288 | 31.42 | 2.168 | 8.302e-13 | 7.365 | 0.7092 | ok |
| B1 | 128 | c_hf | stock_jvp | 10 | 10.94 | 106 | 147 | 194 | 236 | 236 | 976 | 31.89 | 7.527 | 9.353e-13 | 7.365 | 0.72 | ok |
| B1 | 128 | c_hf | stock_jvp | 20 | 21.88 | 546 | 701 | 803 | 907 | 907 | 3752 | 31.84 | 28.88 | 9.626e-13 | 7.365 | 0.7188 | ok |
| B1 | 128 | c_rand | stock_jvp | 1 | 1.094 | 8 | 12 | 15 | 18 | 18 | 76 | 30.82 | 0.5548 | 6.427e-13 | 7.223 | 0.6958 | ok |
| B1 | 128 | c_rand | stock_jvp | 2 | 2.188 | 15 | 20 | 26 | 32 | 32 | 136 | 33.36 | 1.068 | 4.885e-13 | 7.223 | 0.7531 | ok |
| B1 | 128 | c_rand | stock_jvp | 5 | 5.47 | 45 | 65 | 83 | 104 | 104 | 432 | 32.28 | 3.357 | 9.505e-13 | 7.223 | 0.7287 | ok |
| B1 | 128 | c_rand | stock_jvp | 10 | 10.94 | 157 | 233 | 311 | 387 | 387 | 1600 | 32.49 | 12.57 | 9.796e-13 | 7.223 | 0.7334 | ok |
| B1 | 128 | c_rand | stock_jvp | 20 | 21.88 | 1273 | 1767 | 2273 | 2761 | 2761 | 11416 | 32.59 | 89.99 | 9.843e-13 | 7.223 | 0.7358 | ok |
| B2 | 64 | a_hf | stock_jvp | 1 | 1.013 | 4 | 6 | 7 | 9 | 9 | 10 | 2.451 | 0.02206 | 3.613e-14 | 0.984 | 0.05518 | ok |
| B2 | 64 | a_hf | stock_jvp | 2 | 2.027 | 5 | 7 | 9 | 10 | 10 | 11 | 1.416 | 0.01416 | 7.407e-13 | 0.984 | 0.03189 | ok |
| B2 | 64 | a_hf | stock_jvp | 5 | 5.067 | 7 | 10 | 12 | 15 | 15 | 16 | 1.449 | 0.02173 | 2.369e-13 | 0.984 | 0.03262 | ok |
| B2 | 64 | a_hf | stock_jvp | 10 | 10.13 | 9 | 13 | 16 | 19 | 19 | 20 | 1.513 | 0.02875 | 8.744e-13 | 0.984 | 0.03407 | ok |
| B2 | 64 | a_hf | stock_jvp | 20 | 20.27 | 13 | 18 | 22 | 26 | 26 | 27 | 1.624 | 0.04224 | 4.546e-13 | 0.984 | 0.03657 | ok |
| B2 | 64 | a_rand | stock_jvp | 1 | 1.013 | 4 | 6 | 8 | 9 | 9 | 10 | 2.413 | 0.02172 | 3.833e-13 | 0.984 | 0.05434 | ok |
| B2 | 64 | a_rand | stock_jvp | 2 | 2.027 | 5 | 7 | 9 | 11 | 11 | 12 | 1.391 | 0.0153 | 8.89e-13 | 0.984 | 0.03131 | ok |
| B2 | 64 | a_rand | stock_jvp | 5 | 5.067 | 8 | 10 | 13 | 16 | 16 | 17 | 1.432 | 0.02291 | 4.87e-13 | 0.984 | 0.03224 | ok |
| B2 | 64 | a_rand | stock_jvp | 10 | 10.13 | 10 | 14 | 18 | 21 | 21 | 22 | 1.518 | 0.03188 | 9.618e-13 | 0.984 | 0.03418 | ok |
| B2 | 64 | a_rand | stock_jvp | 20 | 20.27 | 14 | 19 | 24 | 29 | 29 | 30 | 1.66 | 0.04814 | 6.823e-13 | 0.984 | 0.03737 | ok |
| B2 | 64 | b_hf | stock_jvp | 1 | 1.013 | 5 | 7 | 9 | 10 | 10 | 11 | 3.353 | 0.03353 | 5.164e-13 | 0.984 | 0.0755 | ok |
| B2 | 64 | b_hf | stock_jvp | 2 | 2.027 | 6 | 9 | 11 | 13 | 13 | 14 | 1.724 | 0.02242 | 6.794e-13 | 0.984 | 0.03882 | ok |
| B2 | 64 | b_hf | stock_jvp | 5 | 5.067 | 9 | 13 | 16 | 19 | 19 | 20 | 1.739 | 0.03304 | 5.346e-13 | 0.984 | 0.03915 | ok |
| B2 | 64 | b_hf | stock_jvp | 10 | 10.13 | 13 | 17 | 21 | 25 | 25 | 26 | 1.833 | 0.04582 | 9.107e-13 | 0.984 | 0.04127 | ok |
| B2 | 64 | b_hf | stock_jvp | 20 | 20.27 | 18 | 24 | 29 | 35 | 35 | 37 | 1.891 | 0.06619 | 5.91e-13 | 0.984 | 0.04258 | ok |
| B2 | 64 | b_rand | stock_jvp | 1 | 1.013 | 5 | 7 | 9 | 11 | 11 | 12 | 2.119 | 0.02331 | 6.124e-13 | 0.984 | 0.04772 | ok |
| B2 | 64 | b_rand | stock_jvp | 2 | 2.027 | 7 | 9 | 12 | 15 | 15 | 16 | 1.415 | 0.02123 | 1.661e-13 | 0.984 | 0.03186 | ok |
| B2 | 64 | b_rand | stock_jvp | 5 | 5.067 | 10 | 14 | 17 | 21 | 21 | 22 | 1.505 | 0.0316 | 5.983e-13 | 0.984 | 0.03388 | ok |
| B2 | 64 | b_rand | stock_jvp | 10 | 10.13 | 14 | 19 | 24 | 29 | 29 | 30 | 1.648 | 0.04779 | 4.105e-13 | 0.984 | 0.0371 | ok |
| B2 | 64 | b_rand | stock_jvp | 20 | 20.27 | 19 | 26 | 33 | 40 | 40 | 42 | 1.576 | 0.06305 | 8.806e-13 | 0.984 | 0.03549 | ok |
| B2 | 64 | c_hf | stock_jvp | 1 | 1.013 | 7 | 10 | 13 | 15 | 15 | 64 | 3.669 | 0.05504 | 6.482e-13 | 0.984 | 0.08261 | ok |
| B2 | 64 | c_hf | stock_jvp | 2 | 2.027 | 12 | 16 | 19 | 22 | 22 | 92 | 3.189 | 0.07016 | 8.513e-13 | 0.984 | 0.0718 | ok |
| B2 | 64 | c_hf | stock_jvp | 5 | 5.067 | 26 | 34 | 45 | 53 | 53 | 220 | 3.279 | 0.1738 | 8.87e-13 | 0.984 | 0.07383 | ok |
| B2 | 64 | c_hf | stock_jvp | 10 | 10.13 | 73 | 99 | 124 | 149 | 149 | 616 | 3.314 | 0.4937 | 9.334e-13 | 0.984 | 0.07461 | ok |
| B2 | 64 | c_hf | stock_jvp | 20 | 20.27 | 324 | 438 | 553 | 663 | 663 | 2744 | 3.332 | 2.209 | 9.821e-13 | 0.984 | 0.07502 | ok |
| B2 | 64 | c_rand | stock_jvp | 1 | 1.013 | 8 | 12 | 15 | 18 | 18 | 76 | 4.383 | 0.0789 | 4.009e-13 | 0.984 | 0.09869 | ok |
| B2 | 64 | c_rand | stock_jvp | 2 | 2.027 | 15 | 20 | 25 | 30 | 30 | 124 | 3.712 | 0.1113 | 4.218e-13 | 0.984 | 0.08357 | ok |
| B2 | 64 | c_rand | stock_jvp | 5 | 5.067 | 42 | 57 | 75 | 90 | 90 | 372 | 3.775 | 0.3398 | 8.093e-13 | 0.984 | 0.085 | ok |
| B2 | 64 | c_rand | stock_jvp | 10 | 10.13 | 138 | 199 | 260 | 322 | 322 | 1332 | 3.804 | 1.225 | 9.486e-13 | 0.984 | 0.08565 | ok |
| B2 | 64 | c_rand | stock_jvp | 20 | 20.27 | 1060 | 1470 | 1874 | 2277 | 2277 | 9412 | 4.085 | 9.303 | 9.996e-13 | 0.984 | 0.09198 | ok |
| B2 | 128 | a_hf | stock_jvp | 1 | 1.117 | 4 | 5 | 7 | 8 | 8 | 9 | 11.68 | 0.09344 | 7.004e-13 | 7.223 | 0.263 | ok |
| B2 | 128 | a_hf | stock_jvp | 2 | 2.233 | 5 | 7 | 9 | 10 | 10 | 11 | 10.66 | 0.1066 | 9.453e-13 | 7.223 | 0.24 | ok |
| B2 | 128 | a_hf | stock_jvp | 5 | 5.583 | 7 | 9 | 12 | 15 | 15 | 16 | 11.9 | 0.1786 | 3.661e-13 | 7.223 | 0.268 | ok |
| B2 | 128 | a_hf | stock_jvp | 10 | 11.17 | 9 | 13 | 17 | 20 | 20 | 21 | 13.36 | 0.2673 | 5.874e-13 | 7.223 | 0.3009 | ok |
| B2 | 128 | a_hf | stock_jvp | 20 | 22.33 | 13 | 18 | 23 | 28 | 28 | 29 | 15.9 | 0.4453 | 4.553e-13 | 7.223 | 0.3581 | ok |
| B2 | 128 | a_rand | stock_jvp | 1 | 1.117 | 4 | 6 | 8 | 9 | 9 | 10 | 11.53 | 0.1038 | 6.303e-13 | 7.223 | 0.2596 | ok |
| B2 | 128 | a_rand | stock_jvp | 2 | 2.233 | 5 | 8 | 10 | 12 | 12 | 13 | 11.07 | 0.1328 | 1.706e-13 | 7.223 | 0.2491 | ok |
| B2 | 128 | a_rand | stock_jvp | 5 | 5.583 | 8 | 11 | 14 | 17 | 17 | 18 | 12.44 | 0.2115 | 2.654e-13 | 7.223 | 0.2801 | ok |
| B2 | 128 | a_rand | stock_jvp | 10 | 11.17 | 10 | 14 | 18 | 22 | 22 | 23 | 13.92 | 0.3063 | 7.689e-13 | 7.223 | 0.3135 | ok |
| B2 | 128 | a_rand | stock_jvp | 20 | 22.33 | 14 | 20 | 25 | 31 | 31 | 33 | 16.24 | 0.5035 | 5.833e-13 | 7.223 | 0.3657 | ok |
| B2 | 128 | b_hf | stock_jvp | 1 | 1.117 | 5 | 7 | 8 | 10 | 10 | 11 | 11.86 | 0.1186 | 6.639e-13 | 7.223 | 0.267 | ok |
| B2 | 128 | b_hf | stock_jvp | 2 | 2.233 | 6 | 8 | 11 | 13 | 13 | 14 | 11.51 | 0.1496 | 8.555e-13 | 7.223 | 0.2591 | ok |
| B2 | 128 | b_hf | stock_jvp | 5 | 5.583 | 9 | 13 | 16 | 20 | 20 | 21 | 13.44 | 0.2687 | 3.6e-13 | 7.223 | 0.3025 | ok |
| B2 | 128 | b_hf | stock_jvp | 10 | 11.17 | 13 | 18 | 23 | 27 | 27 | 28 | 15.51 | 0.4189 | 7.047e-13 | 7.223 | 0.3493 | ok |
| B2 | 128 | b_hf | stock_jvp | 20 | 22.33 | 18 | 25 | 32 | 39 | 39 | 41 | 15.08 | 0.588 | 5.329e-13 | 7.223 | 0.3394 | ok |
| B2 | 128 | b_rand | stock_jvp | 1 | 1.117 | 5 | 7 | 10 | 12 | 12 | 13 | 11.99 | 0.1438 | 1.142e-13 | 7.223 | 0.2699 | ok |
| B2 | 128 | b_rand | stock_jvp | 2 | 2.233 | 7 | 10 | 12 | 15 | 15 | 16 | 11.97 | 0.1795 | 3.915e-13 | 7.223 | 0.2695 | ok |
| B2 | 128 | b_rand | stock_jvp | 5 | 5.583 | 10 | 14 | 18 | 22 | 22 | 23 | 13.98 | 0.3075 | 4.75e-13 | 7.223 | 0.3147 | ok |
| B2 | 128 | b_rand | stock_jvp | 10 | 11.17 | 14 | 19 | 25 | 30 | 30 | 31 | 16.12 | 0.4836 | 6.241e-13 | 7.223 | 0.3629 | ok |
| B2 | 128 | b_rand | stock_jvp | 20 | 22.33 | 20 | 27 | 35 | 42 | 42 | 44 | 14.64 | 0.615 | 8.555e-13 | 7.223 | 0.3297 | ok |
| B2 | 128 | c_hf | stock_jvp | 1 | 1.117 | 7 | 10 | 13 | 16 | 16 | 68 | 30.83 | 0.4933 | 5.332e-13 | 7.365 | 0.6941 | ok |
| B2 | 128 | c_hf | stock_jvp | 2 | 2.233 | 12 | 17 | 22 | 26 | 26 | 108 | 32.38 | 0.8418 | 7.69e-13 | 7.365 | 0.7289 | ok |
| B2 | 128 | c_hf | stock_jvp | 5 | 5.583 | 36 | 51 | 65 | 80 | 80 | 332 | 32.23 | 2.578 | 7.731e-13 | 7.365 | 0.7257 | ok |
| B2 | 128 | c_hf | stock_jvp | 10 | 11.17 | 122 | 173 | 225 | 274 | 274 | 1136 | 32.87 | 9.007 | 9.786e-13 | 7.365 | 0.7401 | ok |
| B2 | 128 | c_hf | stock_jvp | 20 | 22.33 | 771 | 1049 | 1277 | 1546 | 1547 | 6400 | 32.52 | 50.31 | 9.923e-13 | 7.365 | 0.7322 | ok |
| B2 | 128 | c_rand | stock_jvp | 1 | 1.117 | 9 | 12 | 16 | 19 | 19 | 80 | 29.55 | 0.5615 | 4.483e-13 | 7.223 | 0.6653 | ok |
| B2 | 128 | c_rand | stock_jvp | 2 | 2.233 | 16 | 22 | 27 | 34 | 34 | 144 | 31.55 | 1.073 | 5.985e-13 | 7.223 | 0.7103 | ok |
| B2 | 128 | c_rand | stock_jvp | 5 | 5.583 | 51 | 72 | 92 | 113 | 113 | 468 | 31.37 | 3.545 | 7.679e-13 | 7.223 | 0.7064 | ok |
| B2 | 128 | c_rand | stock_jvp | 10 | 11.17 | 193 | 278 | 365 | 451 | 451 | 1868 | 31.77 | 14.33 | 9.505e-13 | 7.223 | 0.7154 | ok |
| B2 | 128 | c_rand | stock_jvp | 20 | 22.33 | 1879 | 2550 | - | - | 3000 | 12400 | 31.77 | 95.3 | 4.462e-10 | 7.223 | 0.7152 | not_converged |

## (iii-b) Krylov counts on full-Jacobian operators (M6, stable_tangent JVP): AM4 I - 3/8 h f', BDF4 I - 12/25 h f'

| state | N | operator_rhs | jvp_rule | h/h_RK3 | z_L | its 1e-6 | 1e-8 | 1e-10 | 1e-12 | count | #J applications | ms/it | total s | true final res | peak GB | (ms/it)/t_f | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 64 | am4_hf_stable_tangent | stable_tangent | 1 | 1.046 | 2 | 3 | 3 | 4 | 4 | 5 | 30.63 | 0.1225 | 4.066e-16 | 4.637 | 0.7096 | ok |
| H1 | 64 | am4_hf_stable_tangent | stable_tangent | 2 | 2.092 | 2 | 3 | 3 | 4 | 4 | 5 | 27.7 | 0.1108 | 5.084e-15 | 4.637 | 0.6417 | ok |
| H1 | 64 | am4_hf_stable_tangent | stable_tangent | 5 | 5.23 | 2 | 3 | 4 | 4 | 4 | 5 | 27.8 | 0.1112 | 1.978e-13 | 4.637 | 0.6441 | ok |
| H1 | 64 | am4_hf_stable_tangent | stable_tangent | 10 | 10.46 | 3 | 3 | 4 | 5 | 5 | 6 | 26.6 | 0.133 | 1.776e-13 | 4.637 | 0.6162 | ok |
| H1 | 64 | am4_hf_stable_tangent | stable_tangent | 20 | 20.92 | 3 | 4 | 4 | 8 | 8 | 9 | 24.79 | 0.1983 | 5.097e-13 | 4.637 | 0.5742 | ok |
| H1 | 64 | am4_rand_stable_tangent | stable_tangent | 1 | 1.046 | 5 | 7 | 9 | 11 | 11 | 12 | 25.36 | 0.2789 | 1.131e-13 | 4.74 | 0.5875 | ok |
| H1 | 64 | am4_rand_stable_tangent | stable_tangent | 2 | 2.092 | 7 | 9 | 11 | 14 | 14 | 15 | 23.69 | 0.3317 | 1.261e-13 | 4.74 | 0.5489 | ok |
| H1 | 64 | am4_rand_stable_tangent | stable_tangent | 5 | 5.23 | 10 | 13 | 16 | 19 | 19 | 20 | 23.32 | 0.443 | 7.906e-13 | 4.74 | 0.5402 | ok |
| H1 | 64 | am4_rand_stable_tangent | stable_tangent | 10 | 10.46 | 13 | 17 | 22 | 26 | 26 | 27 | 23.01 | 0.5982 | 6.997e-13 | 4.74 | 0.5331 | ok |
| H1 | 64 | am4_rand_stable_tangent | stable_tangent | 20 | 20.92 | 18 | 24 | 30 | 37 | 37 | 39 | 23.62 | 0.8741 | 7.472e-13 | 4.74 | 0.5474 | ok |
| H1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.046 | 2 | 3 | 3 | 4 | 4 | 5 | 30.61 | 0.1225 | 8.613e-16 | 4.637 | 0.7093 | ok |
| H1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.092 | 2 | 3 | 3 | 4 | 4 | 5 | 27.71 | 0.1109 | 1.361e-14 | 4.637 | 0.6421 | ok |
| H1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.23 | 2 | 3 | 4 | 4 | 4 | 5 | 27.77 | 0.1111 | 5.307e-13 | 4.637 | 0.6433 | ok |
| H1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.46 | 3 | 3 | 4 | 5 | 5 | 6 | 26.53 | 0.1327 | 6.072e-13 | 4.637 | 0.6147 | ok |
| H1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 20 | 20.92 | 3 | 4 | 5 | 9 | 9 | 10 | 24.57 | 0.2211 | 9.968e-13 | 4.637 | 0.5691 | ok |
| H1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.046 | 6 | 8 | 10 | 12 | 12 | 13 | 24.94 | 0.2993 | 1.068e-13 | 4.74 | 0.5779 | ok |
| H1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.092 | 7 | 10 | 12 | 15 | 15 | 16 | 23.35 | 0.3503 | 2.522e-13 | 4.74 | 0.541 | ok |
| H1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.23 | 11 | 14 | 18 | 21 | 21 | 22 | 23.44 | 0.4923 | 9.404e-13 | 4.74 | 0.5431 | ok |
| H1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.46 | 15 | 20 | 24 | 29 | 29 | 30 | 23.37 | 0.6778 | 8.248e-13 | 4.74 | 0.5415 | ok |
| H1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 20 | 20.92 | 20 | 27 | 35 | 42 | 42 | 44 | 23.63 | 0.9924 | 6.382e-13 | 4.74 | 0.5474 | ok |
| H1 | 128 | am4_hf_stable_tangent | stable_tangent | 1 | 1.098 | 2 | 2 | 3 | 3 | 3 | 4 | 240.3 | 0.7209 | 2.143e-13 | 36.02 | 5.567 | ok |
| H1 | 128 | am4_hf_stable_tangent | stable_tangent | 2 | 2.197 | 2 | 3 | 3 | 4 | 4 | 5 | 221.2 | 0.8849 | 5.152e-16 | 36.02 | 5.125 | ok |
| H1 | 128 | am4_hf_stable_tangent | stable_tangent | 5 | 5.492 | 2 | 3 | 3 | 4 | 4 | 5 | 221.3 | 0.8853 | 1.854e-14 | 36.02 | 5.128 | ok |
| H1 | 128 | am4_hf_stable_tangent | stable_tangent | 10 | 10.98 | 2 | 3 | 4 | 4 | 4 | 5 | 221.3 | 0.885 | 2.963e-13 | 36.02 | 5.126 | ok |
| H1 | 128 | am4_hf_stable_tangent | stable_tangent | 20 | 21.97 | 3 | 3 | 4 | 7 | 7 | 8 | 203.7 | 1.426 | 4.542e-13 | 36.02 | 4.719 | ok |
| H1 | 128 | am4_rand_stable_tangent | stable_tangent | 1 | 1.098 | 5 | 7 | 9 | 11 | 11 | 12 | 197.4 | 2.172 | 1.698e-13 | 36.02 | 4.574 | ok |
| H1 | 128 | am4_rand_stable_tangent | stable_tangent | 2 | 2.197 | 7 | 9 | 11 | 14 | 14 | 15 | 194.1 | 2.717 | 2.691e-13 | 36.02 | 4.497 | ok |
| H1 | 128 | am4_rand_stable_tangent | stable_tangent | 5 | 5.492 | 10 | 13 | 17 | 20 | 20 | 21 | 192.1 | 3.842 | 5.472e-13 | 36.02 | 4.451 | ok |
| H1 | 128 | am4_rand_stable_tangent | stable_tangent | 10 | 10.98 | 13 | 18 | 23 | 27 | 27 | 28 | 192.2 | 5.19 | 8.399e-13 | 36.02 | 4.453 | ok |
| H1 | 128 | am4_rand_stable_tangent | stable_tangent | 20 | 21.97 | 19 | 25 | 32 | 38 | 38 | 40 | 194.2 | 7.379 | 9.192e-13 | 36.1 | 4.499 | ok |
| H1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.098 | 2 | 2 | 3 | 3 | 3 | 4 | 240.6 | 0.7219 | 4.494e-13 | 36.02 | 5.575 | ok |
| H1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.197 | 2 | 3 | 3 | 4 | 4 | 5 | 221 | 0.8841 | 1.307e-15 | 36.02 | 5.121 | ok |
| H1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.492 | 2 | 3 | 3 | 4 | 4 | 5 | 221.6 | 0.8862 | 4.975e-14 | 36.02 | 5.133 | ok |
| H1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.98 | 2 | 3 | 4 | 4 | 4 | 5 | 221.3 | 0.8852 | 7.948e-13 | 36.02 | 5.127 | ok |
| H1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 20 | 21.97 | 3 | 3 | 4 | 8 | 8 | 9 | 200.7 | 1.606 | 4.04e-13 | 36.02 | 4.65 | ok |
| H1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.098 | 6 | 8 | 10 | 12 | 12 | 13 | 196.5 | 2.358 | 1.748e-13 | 36.02 | 4.553 | ok |
| H1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.197 | 7 | 10 | 13 | 15 | 15 | 16 | 193.5 | 2.903 | 6.18e-13 | 36.02 | 4.484 | ok |
| H1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.492 | 11 | 15 | 19 | 22 | 22 | 23 | 190.4 | 4.189 | 7.713e-13 | 36.02 | 4.411 | ok |
| H1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.98 | 15 | 20 | 25 | 31 | 31 | 33 | 195.9 | 6.073 | 5.675e-13 | 36.1 | 4.539 | ok |
| H1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 20 | 21.97 | 21 | 28 | 36 | 43 | 43 | 45 | 191.3 | 8.226 | 9.267e-13 | 36.1 | 4.432 | ok |
| H2 | 64 | am4_hf_stable_tangent | stable_tangent | 1 | 1.043 | 2 | 3 | 3 | 4 | 4 | 5 | 31.24 | 0.1249 | 6.427e-14 | 4.637 | 0.7012 | ok |
| H2 | 64 | am4_hf_stable_tangent | stable_tangent | 2 | 2.087 | 2 | 3 | 4 | 5 | 5 | 6 | 26.6 | 0.133 | 4.162e-14 | 4.637 | 0.5972 | ok |
| H2 | 64 | am4_hf_stable_tangent | stable_tangent | 5 | 5.217 | 3 | 3 | 4 | 6 | 6 | 7 | 25.98 | 0.1559 | 8.153e-13 | 4.637 | 0.5833 | ok |
| H2 | 64 | am4_hf_stable_tangent | stable_tangent | 10 | 10.43 | 3 | 4 | 5 | 10 | 10 | 11 | 24.42 | 0.2442 | 3.703e-13 | 4.637 | 0.5483 | ok |
| H2 | 64 | am4_hf_stable_tangent | stable_tangent | 20 | 20.87 | 3 | 5 | 10 | 15 | 15 | 16 | 23.77 | 0.3566 | 5.473e-13 | 4.637 | 0.5337 | ok |
| H2 | 64 | am4_rand_stable_tangent | stable_tangent | 1 | 1.043 | 5 | 7 | 9 | 11 | 11 | 12 | 25.33 | 0.2786 | 9.377e-14 | 4.74 | 0.5687 | ok |
| H2 | 64 | am4_rand_stable_tangent | stable_tangent | 2 | 2.087 | 6 | 9 | 11 | 13 | 13 | 14 | 23.81 | 0.3095 | 8.031e-13 | 4.74 | 0.5345 | ok |
| H2 | 64 | am4_rand_stable_tangent | stable_tangent | 5 | 5.217 | 9 | 13 | 16 | 19 | 19 | 20 | 23.41 | 0.4447 | 7.01e-13 | 4.74 | 0.5255 | ok |
| H2 | 64 | am4_rand_stable_tangent | stable_tangent | 10 | 10.43 | 13 | 17 | 22 | 26 | 26 | 27 | 23.22 | 0.6038 | 5.602e-13 | 4.74 | 0.5213 | ok |
| H2 | 64 | am4_rand_stable_tangent | stable_tangent | 20 | 20.87 | 18 | 24 | 30 | 37 | 37 | 39 | 23.75 | 0.8786 | 5.738e-13 | 4.74 | 0.5331 | ok |
| H2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.043 | 2 | 3 | 3 | 4 | 4 | 5 | 32.29 | 0.1292 | 1.724e-13 | 4.637 | 0.7249 | ok |
| H2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.087 | 2 | 3 | 4 | 5 | 5 | 6 | 27.2 | 0.136 | 1.399e-13 | 4.637 | 0.6105 | ok |
| H2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.217 | 3 | 3 | 5 | 7 | 7 | 8 | 25.95 | 0.1816 | 8.543e-13 | 4.637 | 0.5825 | ok |
| H2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.43 | 3 | 4 | 7 | 11 | 11 | 12 | 24.46 | 0.2691 | 8e-13 | 4.637 | 0.5492 | ok |
| H2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 20 | 20.87 | 3 | 5 | 12 | 17 | 17 | 18 | 23.93 | 0.4068 | 9.207e-13 | 4.637 | 0.5371 | ok |
| H2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.043 | 5 | 7 | 9 | 11 | 11 | 12 | 25.33 | 0.2786 | 9.489e-13 | 4.74 | 0.5686 | ok |
| H2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.087 | 7 | 10 | 12 | 15 | 15 | 16 | 23.82 | 0.3573 | 2.014e-13 | 4.74 | 0.5347 | ok |
| H2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.217 | 11 | 14 | 18 | 21 | 21 | 22 | 23.55 | 0.4944 | 8.372e-13 | 4.74 | 0.5286 | ok |
| H2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.43 | 14 | 19 | 24 | 29 | 29 | 30 | 23.31 | 0.6761 | 6.99e-13 | 4.74 | 0.5234 | ok |
| H2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 20 | 20.87 | 20 | 27 | 34 | 41 | 41 | 43 | 23.64 | 0.9692 | 9.556e-13 | 4.74 | 0.5307 | ok |
| H2 | 128 | am4_hf_stable_tangent | stable_tangent | 1 | 1.097 | 2 | 3 | 3 | 4 | 4 | 5 | 226.9 | 0.9078 | 5.293e-15 | 36.02 | 5.095 | ok |
| H2 | 128 | am4_hf_stable_tangent | stable_tangent | 2 | 2.193 | 2 | 3 | 3 | 4 | 4 | 5 | 223.4 | 0.8937 | 8.459e-14 | 36.02 | 5.016 | ok |
| H2 | 128 | am4_hf_stable_tangent | stable_tangent | 5 | 5.483 | 2 | 3 | 4 | 5 | 5 | 6 | 215 | 1.075 | 1.719e-13 | 36.02 | 4.827 | ok |
| H2 | 128 | am4_hf_stable_tangent | stable_tangent | 10 | 10.97 | 3 | 3 | 4 | 7 | 7 | 8 | 204.8 | 1.433 | 4.063e-13 | 36.02 | 4.597 | ok |
| H2 | 128 | am4_hf_stable_tangent | stable_tangent | 20 | 21.93 | 3 | 4 | 6 | 12 | 12 | 13 | 196.2 | 2.354 | 6.235e-13 | 36.02 | 4.404 | ok |
| H2 | 128 | am4_rand_stable_tangent | stable_tangent | 1 | 1.097 | 5 | 7 | 9 | 11 | 11 | 12 | 197 | 2.167 | 1.41e-13 | 36.03 | 4.422 | ok |
| H2 | 128 | am4_rand_stable_tangent | stable_tangent | 2 | 2.193 | 7 | 9 | 11 | 14 | 14 | 15 | 193.1 | 2.703 | 2.185e-13 | 36.03 | 4.334 | ok |
| H2 | 128 | am4_rand_stable_tangent | stable_tangent | 5 | 5.483 | 10 | 13 | 17 | 20 | 20 | 21 | 191.1 | 3.822 | 4.245e-13 | 36.03 | 4.29 | ok |
| H2 | 128 | am4_rand_stable_tangent | stable_tangent | 10 | 10.97 | 13 | 18 | 22 | 27 | 27 | 28 | 191 | 5.156 | 7.14e-13 | 36.03 | 4.287 | ok |
| H2 | 128 | am4_rand_stable_tangent | stable_tangent | 20 | 21.93 | 18 | 25 | 32 | 38 | 38 | 40 | 193.1 | 7.339 | 8.252e-13 | 36.11 | 4.336 | ok |
| H2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.097 | 2 | 3 | 3 | 4 | 4 | 5 | 226.9 | 0.9076 | 1.42e-14 | 36.02 | 5.094 | ok |
| H2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.193 | 2 | 3 | 3 | 4 | 4 | 5 | 223.7 | 0.8946 | 2.27e-13 | 36.02 | 5.021 | ok |
| H2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.483 | 3 | 3 | 4 | 5 | 5 | 6 | 214.5 | 1.072 | 5.666e-13 | 36.02 | 4.815 | ok |
| H2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.97 | 3 | 3 | 5 | 8 | 8 | 9 | 202.5 | 1.62 | 6.999e-13 | 36.02 | 4.545 | ok |
| H2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 20 | 21.93 | 3 | 4 | 7 | 14 | 14 | 15 | 194.7 | 2.726 | 8.907e-13 | 36.02 | 4.37 | ok |
| H2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.097 | 6 | 8 | 10 | 12 | 12 | 13 | 195.5 | 2.346 | 1.449e-13 | 36.02 | 4.389 | ok |
| H2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.193 | 7 | 10 | 12 | 15 | 15 | 16 | 192.4 | 2.886 | 4.974e-13 | 36.02 | 4.319 | ok |
| H2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.483 | 11 | 15 | 18 | 22 | 22 | 23 | 190.7 | 4.195 | 6.091e-13 | 36.02 | 4.281 | ok |
| H2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.97 | 15 | 20 | 25 | 30 | 30 | 31 | 191.2 | 5.735 | 9.25e-13 | 36.02 | 4.292 | ok |
| H2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 20 | 21.93 | 21 | 28 | 36 | 43 | 43 | 45 | 191.8 | 8.249 | 8.629e-13 | 36.1 | 4.307 | ok |
| B1 | 64 | am4_hf_stable_tangent | stable_tangent | 1 | 1.039 | 4 | 5 | 7 | 9 | 9 | 10 | 26.82 | 0.2414 | 1.415e-13 | 4.604 | 0.6055 | ok |
| B1 | 64 | am4_hf_stable_tangent | stable_tangent | 2 | 2.078 | 5 | 7 | 9 | 11 | 11 | 12 | 24.89 | 0.2738 | 3.445e-13 | 4.604 | 0.5619 | ok |
| B1 | 64 | am4_hf_stable_tangent | stable_tangent | 5 | 5.195 | 7 | 10 | 13 | 16 | 16 | 17 | 24.29 | 0.3886 | 2.263e-13 | 4.604 | 0.5483 | ok |
| B1 | 64 | am4_hf_stable_tangent | stable_tangent | 10 | 10.39 | 10 | 14 | 18 | 21 | 21 | 22 | 23.95 | 0.503 | 8.687e-13 | 4.604 | 0.5407 | ok |
| B1 | 64 | am4_hf_stable_tangent | stable_tangent | 20 | 20.78 | 15 | 20 | 25 | 30 | 30 | 31 | 23.74 | 0.7121 | 4.737e-13 | 4.604 | 0.5358 | ok |
| B1 | 64 | am4_rand_stable_tangent | stable_tangent | 1 | 1.039 | 5 | 7 | 9 | 11 | 11 | 12 | 25.38 | 0.2791 | 1.264e-13 | 4.604 | 0.5729 | ok |
| B1 | 64 | am4_rand_stable_tangent | stable_tangent | 2 | 2.078 | 7 | 9 | 11 | 14 | 14 | 15 | 23.95 | 0.3353 | 1.546e-13 | 4.604 | 0.5407 | ok |
| B1 | 64 | am4_rand_stable_tangent | stable_tangent | 5 | 5.195 | 10 | 13 | 16 | 20 | 20 | 21 | 23.48 | 0.4695 | 2.948e-13 | 4.604 | 0.53 | ok |
| B1 | 64 | am4_rand_stable_tangent | stable_tangent | 10 | 10.39 | 14 | 18 | 23 | 27 | 27 | 28 | 23.37 | 0.631 | 7.73e-13 | 4.604 | 0.5276 | ok |
| B1 | 64 | am4_rand_stable_tangent | stable_tangent | 20 | 20.78 | 20 | 26 | 33 | 40 | 40 | 42 | 23.64 | 0.9458 | 8.406e-13 | 4.604 | 0.5338 | ok |
| B1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.039 | 4 | 6 | 8 | 10 | 10 | 11 | 25.77 | 0.2577 | 7.129e-14 | 4.604 | 0.5818 | ok |
| B1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.078 | 5 | 8 | 10 | 12 | 12 | 13 | 24.13 | 0.2896 | 3.691e-13 | 4.604 | 0.5448 | ok |
| B1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.195 | 8 | 11 | 15 | 18 | 18 | 19 | 23.68 | 0.4262 | 2.28e-13 | 4.604 | 0.5346 | ok |
| B1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.39 | 12 | 16 | 20 | 24 | 24 | 25 | 23.43 | 0.5624 | 5.179e-13 | 4.604 | 0.529 | ok |
| B1 | 64 | bdf4_hf_stable_tangent | stable_tangent | 20 | 20.78 | 18 | 23 | 29 | 36 | 36 | 38 | 23.74 | 0.8545 | 4.94e-13 | 4.604 | 0.5359 | ok |
| B1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.039 | 6 | 8 | 10 | 12 | 12 | 13 | 25.49 | 0.3059 | 1.139e-13 | 4.604 | 0.5754 | ok |
| B1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.078 | 7 | 10 | 12 | 15 | 15 | 16 | 23.95 | 0.3592 | 3.18e-13 | 4.604 | 0.5406 | ok |
| B1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.195 | 11 | 15 | 18 | 22 | 22 | 23 | 23.58 | 0.5188 | 5.006e-13 | 4.604 | 0.5323 | ok |
| B1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.39 | 15 | 20 | 26 | 31 | 31 | 33 | 24.19 | 0.7499 | 6.773e-13 | 4.604 | 0.5461 | ok |
| B1 | 64 | bdf4_rand_stable_tangent | stable_tangent | 20 | 20.78 | 22 | 30 | 39 | 47 | 47 | 49 | 23.57 | 1.108 | 5.766e-13 | 4.604 | 0.5322 | ok |
| B1 | 128 | am4_hf_stable_tangent | stable_tangent | 1 | 1.094 | 3 | 4 | 6 | 7 | 7 | 8 | 208.1 | 1.457 | 3.655e-13 | 35.93 | 4.698 | ok |
| B1 | 128 | am4_hf_stable_tangent | stable_tangent | 2 | 2.188 | 4 | 5 | 7 | 9 | 9 | 10 | 200.8 | 1.808 | 4.19e-13 | 35.93 | 4.534 | ok |
| B1 | 128 | am4_hf_stable_tangent | stable_tangent | 5 | 5.47 | 5 | 8 | 11 | 14 | 14 | 15 | 195.5 | 2.737 | 4.892e-13 | 35.93 | 4.414 | ok |
| B1 | 128 | am4_hf_stable_tangent | stable_tangent | 10 | 10.94 | 7 | 11 | 16 | 20 | 20 | 21 | 193.3 | 3.867 | 9.173e-13 | 35.93 | 4.364 | ok |
| B1 | 128 | am4_hf_stable_tangent | stable_tangent | 20 | 21.88 | 12 | 18 | 24 | 30 | 30 | 31 | 193.4 | 5.801 | 6.985e-13 | 35.93 | 4.365 | ok |
| B1 | 128 | am4_rand_stable_tangent | stable_tangent | 1 | 1.094 | 5 | 7 | 9 | 11 | 11 | 12 | 197.7 | 2.175 | 1.366e-13 | 35.93 | 4.464 | ok |
| B1 | 128 | am4_rand_stable_tangent | stable_tangent | 2 | 2.188 | 7 | 9 | 11 | 14 | 14 | 15 | 193.7 | 2.711 | 2.215e-13 | 35.93 | 4.372 | ok |
| B1 | 128 | am4_rand_stable_tangent | stable_tangent | 5 | 5.47 | 10 | 13 | 17 | 20 | 20 | 21 | 191.7 | 3.834 | 5.125e-13 | 35.93 | 4.328 | ok |
| B1 | 128 | am4_rand_stable_tangent | stable_tangent | 10 | 10.94 | 13 | 18 | 23 | 28 | 28 | 29 | 191.4 | 5.359 | 3.732e-13 | 35.93 | 4.321 | ok |
| B1 | 128 | am4_rand_stable_tangent | stable_tangent | 20 | 21.88 | 19 | 26 | 33 | 40 | 40 | 42 | 193 | 7.719 | 5.686e-13 | 36.01 | 4.357 | ok |
| B1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.094 | 3 | 5 | 6 | 8 | 8 | 9 | 205.2 | 1.641 | 1.315e-13 | 35.93 | 4.632 | ok |
| B1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.188 | 4 | 6 | 8 | 10 | 10 | 11 | 199.2 | 1.992 | 4.321e-13 | 35.93 | 4.497 | ok |
| B1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.47 | 6 | 9 | 12 | 16 | 16 | 17 | 194.1 | 3.106 | 4.907e-13 | 35.93 | 4.382 | ok |
| B1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.94 | 8 | 13 | 19 | 23 | 23 | 24 | 192.9 | 4.436 | 8.556e-13 | 35.93 | 4.354 | ok |
| B1 | 128 | bdf4_hf_stable_tangent | stable_tangent | 20 | 21.88 | 14 | 21 | 28 | 35 | 35 | 37 | 196.3 | 6.872 | 7.073e-13 | 36.01 | 4.432 | ok |
| B1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.094 | 6 | 8 | 10 | 12 | 12 | 13 | 196.7 | 2.36 | 1.396e-13 | 35.93 | 4.44 | ok |
| B1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.188 | 7 | 10 | 12 | 15 | 15 | 16 | 192.9 | 2.894 | 5.257e-13 | 35.93 | 4.355 | ok |
| B1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.47 | 11 | 15 | 19 | 22 | 22 | 23 | 191.3 | 4.208 | 7.737e-13 | 35.93 | 4.318 | ok |
| B1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.94 | 15 | 20 | 26 | 31 | 31 | 33 | 196.9 | 6.104 | 8.957e-13 | 36.01 | 4.445 | ok |
| B1 | 128 | bdf4_rand_stable_tangent | stable_tangent | 20 | 21.88 | 22 | 29 | 37 | 46 | 46 | 48 | 191.9 | 8.827 | 6.023e-13 | 36.01 | 4.332 | ok |
| B2 | 64 | am4_hf_stable_tangent | stable_tangent | 1 | 1.013 | 5 | 6 | 8 | 9 | 9 | 10 | 26.83 | 0.2415 | 4.986e-13 | 4.604 | 0.604 | ok |
| B2 | 64 | am4_hf_stable_tangent | stable_tangent | 2 | 2.027 | 6 | 8 | 10 | 12 | 12 | 13 | 24.51 | 0.2941 | 8.997e-13 | 4.604 | 0.5519 | ok |
| B2 | 64 | am4_hf_stable_tangent | stable_tangent | 5 | 5.067 | 9 | 13 | 17 | 20 | 20 | 21 | 23.99 | 0.4798 | 5.564e-13 | 4.604 | 0.5401 | ok |
| B2 | 64 | am4_hf_stable_tangent | stable_tangent | 10 | 10.13 | 15 | 21 | 27 | 33 | 33 | 35 | 24.34 | 0.8033 | 7.363e-13 | 4.604 | 0.5481 | ok |
| B2 | 64 | am4_hf_stable_tangent | stable_tangent | 20 | 20.27 | 28 | 41 | 52 | 63 | 63 | 66 | 23.99 | 1.512 | 7.815e-13 | 4.604 | 0.5402 | ok |
| B2 | 64 | am4_rand_stable_tangent | stable_tangent | 1 | 1.013 | 7 | 9 | 11 | 13 | 13 | 14 | 24.97 | 0.3246 | 6.475e-13 | 4.604 | 0.5623 | ok |
| B2 | 64 | am4_rand_stable_tangent | stable_tangent | 2 | 2.027 | 9 | 12 | 15 | 18 | 18 | 19 | 23.71 | 0.4268 | 2.996e-13 | 4.604 | 0.5339 | ok |
| B2 | 64 | am4_rand_stable_tangent | stable_tangent | 5 | 5.067 | 16 | 20 | 24 | 29 | 29 | 30 | 23.42 | 0.6791 | 5.076e-13 | 4.604 | 0.5272 | ok |
| B2 | 64 | am4_rand_stable_tangent | stable_tangent | 10 | 10.13 | 25 | 32 | 40 | 47 | 47 | 49 | 23.58 | 1.108 | 7.297e-13 | 4.604 | 0.5308 | ok |
| B2 | 64 | am4_rand_stable_tangent | stable_tangent | 20 | 20.27 | 46 | 59 | 73 | 86 | 86 | 89 | 23.45 | 2.016 | 8.782e-13 | 4.604 | 0.5279 | ok |
| B2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.013 | 5 | 7 | 8 | 10 | 10 | 11 | 25.87 | 0.2587 | 7.175e-13 | 4.604 | 0.5825 | ok |
| B2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.027 | 6 | 9 | 11 | 14 | 14 | 15 | 24.04 | 0.3365 | 3.909e-13 | 4.604 | 0.5411 | ok |
| B2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.067 | 11 | 15 | 19 | 24 | 24 | 25 | 23.52 | 0.5644 | 3.536e-13 | 4.604 | 0.5295 | ok |
| B2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 10 | 10.13 | 18 | 25 | 33 | 41 | 41 | 43 | 23.75 | 0.9736 | 9.638e-13 | 4.604 | 0.5346 | ok |
| B2 | 64 | bdf4_hf_stable_tangent | stable_tangent | 20 | 20.27 | 39 | 54 | 68 | 84 | 84 | 87 | 23.49 | 1.973 | 8.266e-13 | 4.604 | 0.5288 | ok |
| B2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.013 | 8 | 10 | 12 | 15 | 15 | 16 | 24.98 | 0.3746 | 1.902e-13 | 4.604 | 0.5623 | ok |
| B2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.027 | 11 | 14 | 17 | 20 | 20 | 21 | 23.85 | 0.4771 | 4.968e-13 | 4.604 | 0.5371 | ok |
| B2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.067 | 18 | 23 | 28 | 34 | 34 | 36 | 24.13 | 0.8203 | 5.128e-13 | 4.604 | 0.5432 | ok |
| B2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 10 | 10.13 | 30 | 39 | 48 | 57 | 57 | 59 | 23.56 | 1.343 | 8.557e-13 | 4.604 | 0.5305 | ok |
| B2 | 64 | bdf4_rand_stable_tangent | stable_tangent | 20 | 20.27 | 59 | 77 | 94 | 113 | 113 | 117 | 23.57 | 2.664 | 8.233e-13 | 4.604 | 0.5307 | ok |
| B2 | 128 | am4_hf_stable_tangent | stable_tangent | 1 | 1.117 | 4 | 5 | 6 | 7 | 7 | 8 | 206.6 | 1.446 | 6.674e-13 | 35.93 | 4.651 | ok |
| B2 | 128 | am4_hf_stable_tangent | stable_tangent | 2 | 2.233 | 5 | 6 | 7 | 10 | 10 | 11 | 197.7 | 1.977 | 2.681e-13 | 35.93 | 4.45 | ok |
| B2 | 128 | am4_hf_stable_tangent | stable_tangent | 5 | 5.583 | 6 | 9 | 12 | 16 | 16 | 17 | 192.6 | 3.082 | 3.104e-13 | 35.93 | 4.337 | ok |
| B2 | 128 | am4_hf_stable_tangent | stable_tangent | 10 | 11.17 | 9 | 14 | 19 | 24 | 24 | 25 | 191.1 | 4.586 | 6.08e-13 | 35.93 | 4.302 | ok |
| B2 | 128 | am4_hf_stable_tangent | stable_tangent | 20 | 22.33 | 17 | 24 | 33 | 42 | 42 | 44 | 192.4 | 8.079 | 6.978e-13 | 36.01 | 4.331 | ok |
| B2 | 128 | am4_rand_stable_tangent | stable_tangent | 1 | 1.117 | 6 | 8 | 10 | 12 | 12 | 13 | 197.7 | 2.373 | 2.843e-13 | 35.93 | 4.452 | ok |
| B2 | 128 | am4_rand_stable_tangent | stable_tangent | 2 | 2.233 | 8 | 10 | 13 | 16 | 16 | 17 | 193.6 | 3.098 | 2.569e-13 | 35.93 | 4.36 | ok |
| B2 | 128 | am4_rand_stable_tangent | stable_tangent | 5 | 5.583 | 12 | 16 | 20 | 24 | 24 | 25 | 192.3 | 4.616 | 8.397e-13 | 35.93 | 4.33 | ok |
| B2 | 128 | am4_rand_stable_tangent | stable_tangent | 10 | 11.17 | 19 | 25 | 31 | 37 | 37 | 39 | 195.1 | 7.219 | 6.891e-13 | 36.01 | 4.393 | ok |
| B2 | 128 | am4_rand_stable_tangent | stable_tangent | 20 | 22.33 | 31 | 41 | 51 | 61 | 61 | 64 | 195.4 | 11.92 | 8.017e-13 | 36.01 | 4.4 | ok |
| B2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 1 | 1.117 | 4 | 5 | 7 | 8 | 8 | 9 | 203.4 | 1.627 | 6.817e-13 | 35.93 | 4.579 | ok |
| B2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 2 | 2.233 | 5 | 6 | 9 | 11 | 11 | 12 | 196.1 | 2.158 | 3.654e-13 | 35.93 | 4.416 | ok |
| B2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 5 | 5.583 | 7 | 10 | 14 | 18 | 18 | 19 | 192.2 | 3.46 | 7.153e-13 | 35.93 | 4.328 | ok |
| B2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 10 | 11.17 | 11 | 17 | 23 | 29 | 29 | 30 | 191.4 | 5.549 | 4.984e-13 | 35.93 | 4.308 | ok |
| B2 | 128 | bdf4_hf_stable_tangent | stable_tangent | 20 | 22.33 | 21 | 30 | 42 | 52 | 52 | 54 | 191.4 | 9.953 | 7.39e-13 | 36.01 | 4.309 | ok |
| B2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 1 | 1.117 | 7 | 9 | 11 | 13 | 13 | 14 | 196.5 | 2.554 | 4.296e-13 | 35.93 | 4.424 | ok |
| B2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 2 | 2.233 | 9 | 12 | 15 | 18 | 18 | 19 | 193.1 | 3.475 | 2.254e-13 | 35.93 | 4.347 | ok |
| B2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 5 | 5.583 | 14 | 19 | 23 | 28 | 28 | 29 | 192.1 | 5.378 | 6.079e-13 | 35.93 | 4.324 | ok |
| B2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 10 | 11.17 | 22 | 29 | 36 | 44 | 44 | 46 | 193.3 | 8.504 | 6.652e-13 | 36.01 | 4.352 | ok |
| B2 | 128 | bdf4_rand_stable_tangent | stable_tangent | 20 | 22.33 | 38 | 50 | 62 | 75 | 75 | 78 | 193.1 | 14.48 | 7.15e-13 | 36.01 | 4.348 | ok |
| H1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 1 | 1.046 | 2 | 3 | 3 | 4 | 4 | 5 | 23.44 | 0.09375 | 4.115e-16 | 1.391 | 0.543 | ok |
| H1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 5 | 5.23 | 2 | 3 | 4 | 4 | 4 | 5 | 20.49 | 0.08195 | 1.978e-13 | 1.391 | 0.4747 | ok |
| H1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 20 | 20.92 | 3 | 4 | 4 | 8 | 8 | 9 | 18.21 | 0.1457 | 5.097e-13 | 1.391 | 0.422 | ok |
| H1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 1 | 1.046 | 5 | 7 | 9 | 11 | 11 | 12 | 18.48 | 0.2032 | 1.131e-13 | 1.382 | 0.4281 | ok |
| H1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 5 | 5.23 | 10 | 13 | 16 | 19 | 19 | 20 | 17.04 | 0.3238 | 7.906e-13 | 1.382 | 0.3949 | ok |
| H1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 20 | 20.92 | 18 | 24 | 30 | 37 | 37 | 39 | 17.13 | 0.6338 | 7.472e-13 | 1.393 | 0.3969 | ok |
| H1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 1 | 1.046 | 2 | 3 | 3 | 4 | 4 | 5 | 23.39 | 0.09355 | 8.643e-16 | 1.382 | 0.5419 | ok |
| H1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 5 | 5.23 | 2 | 3 | 4 | 4 | 4 | 5 | 20.47 | 0.08187 | 5.307e-13 | 1.382 | 0.4742 | ok |
| H1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 20 | 20.92 | 3 | 4 | 5 | 9 | 9 | 10 | 17.89 | 0.161 | 9.968e-13 | 1.382 | 0.4145 | ok |
| H1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 1 | 1.046 | 6 | 8 | 10 | 12 | 12 | 13 | 18.37 | 0.2204 | 1.068e-13 | 1.391 | 0.4256 | ok |
| H1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 5 | 5.23 | 11 | 14 | 18 | 21 | 21 | 22 | 16.87 | 0.3543 | 9.404e-13 | 1.391 | 0.3909 | ok |
| H1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 20 | 20.92 | 20 | 27 | 35 | 42 | 42 | 44 | 16.97 | 0.7125 | 6.382e-13 | 1.401 | 0.3931 | ok |
| B1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 1 | 1.039 | 4 | 5 | 7 | 9 | 9 | 10 | 20.13 | 0.1812 | 1.415e-13 | 1.38 | 0.4545 | ok |
| B1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 5 | 5.195 | 7 | 10 | 13 | 16 | 16 | 17 | 17.82 | 0.2851 | 2.263e-13 | 1.38 | 0.4023 | ok |
| B1 | 64 | am4_hf_jvproute_stable_tangent | stable_tangent | 20 | 20.78 | 15 | 20 | 25 | 30 | 30 | 31 | 17.58 | 0.5275 | 4.737e-13 | 1.38 | 0.3969 | ok |
| B1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 1 | 1.039 | 5 | 7 | 9 | 11 | 11 | 12 | 18.87 | 0.2076 | 1.264e-13 | 1.38 | 0.4261 | ok |
| B1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 5 | 5.195 | 10 | 13 | 16 | 20 | 20 | 21 | 17.43 | 0.3487 | 2.948e-13 | 1.38 | 0.3936 | ok |
| B1 | 64 | am4_rand_jvproute_stable_tangent | stable_tangent | 20 | 20.78 | 20 | 26 | 33 | 40 | 40 | 42 | 17.45 | 0.698 | 8.406e-13 | 1.391 | 0.3939 | ok |
| B1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 1 | 1.039 | 4 | 6 | 8 | 10 | 10 | 11 | 19.33 | 0.1933 | 7.13e-14 | 1.38 | 0.4363 | ok |
| B1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 5 | 5.195 | 8 | 11 | 15 | 18 | 18 | 19 | 17.54 | 0.3157 | 2.28e-13 | 1.38 | 0.3959 | ok |
| B1 | 64 | bdf4_hf_jvproute_stable_tangent | stable_tangent | 20 | 20.78 | 18 | 23 | 29 | 36 | 36 | 38 | 17.71 | 0.6376 | 4.94e-13 | 1.391 | 0.3999 | ok |
| B1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 1 | 1.039 | 6 | 8 | 10 | 12 | 12 | 13 | 18.86 | 0.2263 | 1.139e-13 | 1.38 | 0.4257 | ok |
| B1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 5 | 5.195 | 11 | 15 | 18 | 22 | 22 | 23 | 17.44 | 0.3838 | 5.006e-13 | 1.38 | 0.3938 | ok |
| B1 | 64 | bdf4_rand_jvproute_stable_tangent | stable_tangent | 20 | 20.78 | 22 | 30 | 39 | 47 | 47 | 49 | 17.55 | 0.8247 | 5.766e-13 | 1.391 | 0.3961 | ok |

## (iv) Newton for y - h/4 G(y) = r (M7)

| state | N | h/h_RK3 | z_L | Newton its 1e-8 | Newton its 1e-12 | total GMRES its | one-step rel err | total ms | total/t_f | status |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 128 | 1 | 1.098 | 2 | - | 192 | 5.516e-07 | 4668 | 108.2 | not_converged |
| H1 | 128 | 5 | 5.492 | 2 | 3 | 39 | 1.336e-05 | 832.8 | 19.29 | ok |
| H1 | 128 | 20 | 21.97 | 2 | 3 | 71 | 0.0001918 | 1169 | 27.08 | ok |
| B1 | 128 | 1 | 1.094 | 2 | 2 | 15 | 8.944e-06 | 409.9 | 9.254 | ok |
| B1 | 128 | 5 | 5.47 | 2 | 3 | 44 | 0.0002134 | 661.3 | 14.93 | ok |
| B1 | 128 | 20 | 21.88 | 3 | 3 | 79 | 0.002969 | 1622 | 36.61 | ok |

## (v) Vector operations and GMRES overhead (M8, 128^3, one state vector 5x128^3 doubles)

| variant | mean ms | std ms | min ms | count | peak GB | /t_f | status |
|---|---|---|---|---|---|---|---|
| axpy | 0.4081 | 0.0117 | 0.397 | - | 0.7885 | 0.009456 | ok |
| dot | 0.2782 | 0.01048 | 0.2708 | - | 0.7885 | 0.006447 | ok |
| norm | 0.0935 | 0.00653 | 0.08676 | - | 0.7885 | 0.002166 | ok |
| lincomb4 | 0.6162 | 0.008494 | 0.6087 | - | 0.7885 | 0.01428 | ok |
| cheap_operator | 0.4107 | 0.008521 | 0.3986 | - | 0.7885 | 0.009515 | ok |
| gmres_overhead_r20 | 7.654 | - | - | 300 | 4.815 | 0.1773 | ok |
| gmres_overhead_r30 | 10.69 | - | - | 300 | 6.493 | 0.2477 | ok |
| gmres_overhead_r50 | 16.79 | - | - | 300 | 9.664 | 0.389 | ok |

## (vi) Explicit TVD-RK3 baseline from the archived runs (M9)

| lane | run | N | RK3 steps | t_end | steps to t=1.1 | wall simulate s | sum step walls s | wall/step ms (mean, steps>=10) | wall/f ms | binding counts (all steps) | binding at outputs | max lambda_diff/lambda_ac | last | max Mach (outputs) | GPU | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q10 | N64_t1.2 | 64 | 63405 | 1.200005 | 54235 | 1520 | 1380 | 20.91 | 6.971 | {"heat_cp": 63405} | {"heat_cp": 25} | 563 | 563 | 1.282 | NVIDIA L40S | ok |
| Q10 | N128_t1.1 | 128 | 218977 | 1.100002 | 218977 | 3.475e+04 | 3.221e+04 | 146.9 (segments 144.1, 150.3) | 48.95 | {"heat_cp": 218977} | {"heat_cp": 23} | 1073 | 1073 | 1.32 | NVIDIA L40S | ok |
| Q1 | N64_t1.2 | 64 | 15338 | 1.200034 | 12851 | 412.6 | 376.8 | 21.05 | 7.016 | {"heat_cp": 15338} | {"heat_cp": 25} | 209.2 | 209.2 | 1.212 | NVIDIA L40S | ok |
| Q1 | N128_t1.2 | 128 | 61810 | 1.200002 | 51830 | 9579 | 9378 | 150.4 | 50.13 | {"heat_cp": 61810} | {"heat_cp": 25} | 418.6 | 418.6 | 1.245 | NVIDIA L40S | ok |
| C3_mu1em6 | N64_t1.2 | 64 | 430 | 1.204045 | 419 | 69.47 | 66.36 | 22.45 | 7.483 | {"heat_cp": 383, "acoustic": 47} | {"heat_cp": 17, "acoustic": 8} | 61.44 | 1.401 | 1.212 | NVIDIA L40S | ok |
| C3_mu1em6 | N128_t1.2 | 128 | 1693 | 1.202863 | 1659 | 306.9 | 298.6 | 145.2 | 48.41 | {"heat_cp": 1693} | {"heat_cp": 25} | 122.9 | 2.782 | 1.246 | NVIDIA L40S | ok |
| C03 | N64_t1.2 | 64 | 3422 | 1.200065 | 2975 | 129.4 | 119.8 | 19.32 | 6.439 | null | {"heat_cp": 1, "viscous": 24} | 6.144 | 0.6279 | 0.9217 | NVIDIA L40S | ok |
| C03_mu1em6 | N64_t1.2 | 64 | 262 | 1.20633 | 248 | 65.3 | 62.46 | 20.25 | 6.749 | null | {"heat_cp": 2, "acoustic": 23} | 6.144 | 0.6098 | 1.217 | NVIDIA L40S | ok |
| S | N64_t1.2 | 64 | 283 | 1.203114 | 264 | 64.97 | 62.38 | 20.67 | 6.891 | null | {"acoustic": 25} | 0 | 0 | 1.218 | NVIDIA L40S | ok |
| S | N128_t1.2 | 128 | 634 | 1.200787 | 591 | 147.6 | 141.1 | 140 | 46.65 | null | {"acoustic": 25} | 0 | 0 | 1.269 | NVIDIA L40S | ok |

wall/f = wall/step / 3. lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx (magnitude) in every lane's primary ratio column (definitions per run in results.json M9 extra['definitions']). Binding at outputs: steps.csv binding_next of the row ending at the output (Q10/Q1/C3; t = 0 from run_meta limits_t0), field-formula binding from the h5 fields (C03, S: no per-step binding column). Q10 128^3 wall simulate includes the steps recomputed after the restart; sum of step walls covers stitched steps only.

### (vi-b) per-output histories

| lane | N | t | lambda_diff (c_v) | lambda_ac (3 max(|v|+c)/dx) | ratio | max Mach | binding |
|---|---|---|---|---|---|---|---|
| Q10 | 64 | 0 | 1.18e+04 | 192 | 61.44 | 0 | heat_cp |
| Q10 | 64 | 0.050204 | 3211 | 181.4 | 17.7 | 0.6592 | heat_cp |
| Q10 | 64 | 0.10019 | 4358 | 196.4 | 22.19 | 0.907 | heat_cp |
| Q10 | 64 | 0.15003 | 1.339e+04 | 202.2 | 66.22 | 1.07 | heat_cp |
| Q10 | 64 | 0.20001 | 3.982e+04 | 181.3 | 219.6 | 1.185 | heat_cp |
| Q10 | 64 | 0.25 | 5.119e+04 | 174 | 294.3 | 1.247 | heat_cp |
| Q10 | 64 | 0.3 | 3.175e+04 | 170.6 | 186.1 | 1.273 | heat_cp |
| Q10 | 64 | 0.35002 | 3.455e+04 | 165.1 | 209.2 | 1.277 | heat_cp |
| Q10 | 64 | 0.40002 | 3.768e+04 | 163.3 | 230.7 | 1.282 | heat_cp |
| Q10 | 64 | 0.45001 | 3.977e+04 | 163.6 | 243.1 | 1.278 | heat_cp |
| Q10 | 64 | 0.5 | 4.166e+04 | 164.1 | 253.9 | 1.268 | heat_cp |
| Q10 | 64 | 0.55002 | 4.418e+04 | 164.7 | 268.2 | 1.265 | heat_cp |
| Q10 | 64 | 0.60002 | 4.783e+04 | 165.8 | 288.5 | 1.257 | heat_cp |
| Q10 | 64 | 0.65001 | 5.283e+04 | 166.4 | 317.6 | 1.254 | heat_cp |
| Q10 | 64 | 0.70001 | 5.83e+04 | 166.3 | 350.5 | 1.25 | heat_cp |
| Q10 | 64 | 0.75001 | 6.369e+04 | 166.3 | 383 | 1.251 | heat_cp |
| Q10 | 64 | 0.8 | 6.886e+04 | 166.2 | 414.4 | 1.252 | heat_cp |
| Q10 | 64 | 0.85 | 7.359e+04 | 166 | 443.2 | 1.255 | heat_cp |
| Q10 | 64 | 0.90001 | 7.776e+04 | 166 | 468.3 | 1.256 | heat_cp |
| Q10 | 64 | 0.95001 | 8.137e+04 | 166.1 | 489.9 | 1.257 | heat_cp |
| Q10 | 64 | 1 | 8.452e+04 | 166.2 | 508.7 | 1.263 | heat_cp |
| Q10 | 64 | 1.05 | 8.733e+04 | 166.2 | 525.4 | 1.268 | heat_cp |
| Q10 | 64 | 1.1 | 8.969e+04 | 166.3 | 539.5 | 1.269 | heat_cp |
| Q10 | 64 | 1.15 | 9.17e+04 | 166.3 | 551.3 | 1.271 | heat_cp |
| Q10 | 64 | 1.2 | 9.374e+04 | 166.5 | 563 | 1.273 | heat_cp |
| Q10 | 128 | 0 | 4.719e+04 | 384 | 122.9 | 0 | heat_cp |
| Q10 | 128 | 0.050047 | 1.303e+04 | 362 | 35.99 | 0.7935 | heat_cp |
| Q10 | 128 | 0.10006 | 1.712e+04 | 392.8 | 43.58 | 1.092 | heat_cp |
| Q10 | 128 | 0.15 | 4.774e+04 | 408.4 | 116.9 | 1.214 | heat_cp |
| Q10 | 128 | 0.2 | 1.637e+05 | 372.2 | 439.8 | 1.274 | heat_cp |
| Q10 | 128 | 0.25 | 2.476e+05 | 360.5 | 686.8 | 1.307 | heat_cp |
| Q10 | 128 | 0.30001 | 1.253e+05 | 347.1 | 361 | 1.32 | heat_cp |
| Q10 | 128 | 0.35 | 1.352e+05 | 331 | 408.3 | 1.311 | heat_cp |
| Q10 | 128 | 0.4 | 1.535e+05 | 327.6 | 468.6 | 1.294 | heat_cp |
| Q10 | 128 | 0.45 | 1.607e+05 | 326.7 | 491.8 | 1.282 | heat_cp |
| Q10 | 128 | 0.5 | 1.653e+05 | 328 | 504 | 1.276 | heat_cp |
| Q10 | 128 | 0.55 | 1.748e+05 | 329.7 | 530.4 | 1.273 | heat_cp |
| Q10 | 128 | 0.6 | 1.896e+05 | 331.8 | 571.4 | 1.271 | heat_cp |
| Q10 | 128 | 0.65 | 2.099e+05 | 333.3 | 629.7 | 1.272 | heat_cp |
| Q10 | 128 | 0.7 | 2.339e+05 | 333.8 | 700.7 | 1.273 | heat_cp |
| Q10 | 128 | 0.75 | 2.581e+05 | 333 | 775.3 | 1.274 | heat_cp |
| Q10 | 128 | 0.8 | 2.791e+05 | 332.1 | 840.6 | 1.273 | heat_cp |
| Q10 | 128 | 0.85 | 2.964e+05 | 331.9 | 892.9 | 1.272 | heat_cp |
| Q10 | 128 | 0.9 | 3.132e+05 | 332.3 | 942.5 | 1.271 | heat_cp |
| Q10 | 128 | 0.95 | 3.292e+05 | 332.2 | 991.1 | 1.27 | heat_cp |
| Q10 | 128 | 1 | 3.406e+05 | 332.1 | 1026 | 1.272 | heat_cp |
| Q10 | 128 | 1.05 | 3.486e+05 | 332.3 | 1049 | 1.274 | heat_cp |
| Q10 | 128 | 1.1 | 3.569e+05 | 332.6 | 1073 | 1.274 | heat_cp |
| Q1 | 64 | 0 | 1.18e+04 | 192 | 61.44 | 0 | heat_cp |
| Q1 | 64 | 0.050116 | 1538 | 164.9 | 9.329 | 0.7228 | heat_cp |
| Q1 | 64 | 0.1006 | 772.9 | 158.1 | 4.887 | 0.9576 | heat_cp |
| Q1 | 64 | 0.15003 | 792.2 | 148.8 | 5.324 | 1.075 | heat_cp |
| Q1 | 64 | 0.20041 | 1886 | 142.2 | 13.26 | 1.147 | heat_cp |
| Q1 | 64 | 0.25001 | 5361 | 137.2 | 39.09 | 1.195 | heat_cp |
| Q1 | 64 | 0.30002 | 1.089e+04 | 125.2 | 86.95 | 1.186 | heat_cp |
| Q1 | 64 | 0.35007 | 1.319e+04 | 124 | 106.4 | 1.212 | heat_cp |
| Q1 | 64 | 0.4 | 9321 | 129.6 | 71.91 | 1.207 | heat_cp |
| Q1 | 64 | 0.45003 | 8304 | 121.1 | 68.56 | 1.198 | heat_cp |
| Q1 | 64 | 0.50001 | 9028 | 121.7 | 74.18 | 1.201 | heat_cp |
| Q1 | 64 | 0.55003 | 9771 | 122.2 | 79.94 | 1.209 | heat_cp |
| Q1 | 64 | 0.60002 | 1.079e+04 | 123.4 | 87.47 | 1.205 | heat_cp |
| Q1 | 64 | 0.65005 | 1.221e+04 | 124 | 98.5 | 1.199 | heat_cp |
| Q1 | 64 | 0.70005 | 1.38e+04 | 123.8 | 111.5 | 1.196 | heat_cp |
| Q1 | 64 | 0.75005 | 1.535e+04 | 123.3 | 124.5 | 1.194 | heat_cp |
| Q1 | 64 | 0.80002 | 1.681e+04 | 123 | 136.6 | 1.188 | heat_cp |
| Q1 | 64 | 0.85 | 1.814e+04 | 122.9 | 147.6 | 1.184 | heat_cp |
| Q1 | 64 | 0.90003 | 1.939e+04 | 122.9 | 157.7 | 1.176 | heat_cp |
| Q1 | 64 | 0.95001 | 2.054e+04 | 123 | 167 | 1.171 | heat_cp |
| Q1 | 64 | 1 | 2.164e+04 | 123.1 | 175.8 | 1.165 | heat_cp |
| Q1 | 64 | 1.05 | 2.274e+04 | 123.3 | 184.5 | 1.161 | heat_cp |
| Q1 | 64 | 1.1 | 2.383e+04 | 123.4 | 193.1 | 1.157 | heat_cp |
| Q1 | 64 | 1.15 | 2.489e+04 | 123.5 | 201.5 | 1.151 | heat_cp |
| Q1 | 64 | 1.2 | 2.583e+04 | 123.5 | 209.2 | 1.146 | heat_cp |
| Q1 | 128 | 0 | 4.719e+04 | 384 | 122.9 | 0 | heat_cp |
| Q1 | 128 | 0.050034 | 6201 | 328.6 | 18.87 | 0.8989 | heat_cp |
| Q1 | 128 | 0.1003 | 3199 | 315.9 | 10.13 | 1.146 | heat_cp |
| Q1 | 128 | 0.1502 | 3068 | 298.2 | 10.29 | 1.224 | heat_cp |
| Q1 | 128 | 0.2 | 6529 | 286.9 | 22.76 | 1.245 | heat_cp |
| Q1 | 128 | 0.25 | 2.053e+04 | 279.7 | 73.4 | 1.244 | heat_cp |
| Q1 | 128 | 0.30001 | 4.584e+04 | 256.2 | 178.9 | 1.243 | heat_cp |
| Q1 | 128 | 0.35001 | 6.316e+04 | 251.1 | 251.5 | 1.239 | heat_cp |
| Q1 | 128 | 0.40001 | 3.663e+04 | 269.9 | 135.7 | 1.234 | heat_cp |
| Q1 | 128 | 0.45002 | 3.018e+04 | 248.2 | 121.6 | 1.23 | heat_cp |
| Q1 | 128 | 0.50002 | 3.308e+04 | 246.9 | 134 | 1.225 | heat_cp |
| Q1 | 128 | 0.55001 | 3.793e+04 | 248.2 | 152.8 | 1.22 | heat_cp |
| Q1 | 128 | 0.6 | 4.33e+04 | 248 | 174.6 | 1.214 | heat_cp |
| Q1 | 128 | 0.65 | 4.926e+04 | 247.5 | 199 | 1.208 | heat_cp |
| Q1 | 128 | 0.7 | 5.545e+04 | 247.1 | 224.4 | 1.203 | heat_cp |
| Q1 | 128 | 0.75 | 6.182e+04 | 246.8 | 250.5 | 1.198 | heat_cp |
| Q1 | 128 | 0.80001 | 6.812e+04 | 246.3 | 276.6 | 1.194 | heat_cp |
| Q1 | 128 | 0.85 | 7.38e+04 | 245.7 | 300.4 | 1.19 | heat_cp |
| Q1 | 128 | 0.90001 | 7.855e+04 | 245.5 | 319.9 | 1.185 | heat_cp |
| Q1 | 128 | 0.95001 | 8.279e+04 | 245.8 | 336.8 | 1.18 | heat_cp |
| Q1 | 128 | 1 | 8.709e+04 | 246.2 | 353.7 | 1.176 | heat_cp |
| Q1 | 128 | 1.05 | 9.154e+04 | 246.5 | 371.3 | 1.171 | heat_cp |
| Q1 | 128 | 1.1 | 9.59e+04 | 246.7 | 388.7 | 1.167 | heat_cp |
| Q1 | 128 | 1.15 | 9.99e+04 | 246.8 | 404.8 | 1.162 | heat_cp |
| Q1 | 128 | 1.2 | 1.033e+05 | 246.9 | 418.6 | 1.156 | heat_cp |
| C3_mu1em6 | 64 | 0 | 1.18e+04 | 192 | 61.44 | 0 | heat_cp |
| C3_mu1em6 | 64 | 0.050014 | 1379 | 163 | 8.46 | 0.733 | heat_cp |
| C3_mu1em6 | 64 | 0.10162 | 546 | 151.3 | 3.608 | 0.9706 | heat_cp |
| C3_mu1em6 | 64 | 0.15141 | 354.9 | 134.7 | 2.636 | 1.087 | heat_cp |
| C3_mu1em6 | 64 | 0.20031 | 262.5 | 117.6 | 2.232 | 1.157 | heat_cp |
| C3_mu1em6 | 64 | 0.25109 | 211.3 | 103.7 | 2.037 | 1.176 | heat_cp |
| C3_mu1em6 | 64 | 0.3015 | 185.3 | 93.51 | 1.982 | 1.196 | heat_cp |
| C3_mu1em6 | 64 | 0.35165 | 174.7 | 85.72 | 2.038 | 1.186 | heat_cp |
| C3_mu1em6 | 64 | 0.40336 | 178.1 | 79.71 | 2.235 | 1.212 | heat_cp |
| C3_mu1em6 | 64 | 0.45425 | 223 | 77.91 | 2.862 | 1.204 | heat_cp |
| C3_mu1em6 | 64 | 0.50207 | 230.8 | 77.1 | 2.993 | 1.2 | heat_cp |
| C3_mu1em6 | 64 | 0.55108 | 215.7 | 73.05 | 2.952 | 1.195 | heat_cp |
| C3_mu1em6 | 64 | 0.60417 | 196.9 | 71.66 | 2.748 | 1.19 | heat_cp |
| C3_mu1em6 | 64 | 0.65172 | 179.7 | 71.57 | 2.511 | 1.188 | heat_cp |
| C3_mu1em6 | 64 | 0.70422 | 161.4 | 71.09 | 2.271 | 1.183 | heat_cp |
| C3_mu1em6 | 64 | 0.75606 | 145.7 | 70.2 | 2.076 | 1.179 | heat_cp |
| C3_mu1em6 | 64 | 0.806 | 133.3 | 69.04 | 1.93 | 1.173 | heat_cp |
| C3_mu1em6 | 64 | 0.85194 | 123.9 | 67.96 | 1.823 | 1.174 | acoustic |
| C3_mu1em6 | 64 | 0.90697 | 114.5 | 66.65 | 1.718 | 1.169 | acoustic |
| C3_mu1em6 | 64 | 0.95528 | 107.5 | 65.31 | 1.646 | 1.157 | acoustic |
| C3_mu1em6 | 64 | 1.0047 | 101.3 | 64 | 1.582 | 1.148 | acoustic |
| C3_mu1em6 | 64 | 1.0551 | 95.52 | 62.61 | 1.526 | 1.146 | acoustic |
| C3_mu1em6 | 64 | 1.1067 | 90.26 | 61.12 | 1.477 | 1.144 | acoustic |
| C3_mu1em6 | 64 | 1.1505 | 86.25 | 59.9 | 1.44 | 1.131 | acoustic |
| C3_mu1em6 | 64 | 1.204 | 81.93 | 58.47 | 1.401 | 1.128 | acoustic |
| C3_mu1em6 | 128 | 0 | 4.719e+04 | 384 | 122.9 | 0 | heat_cp |
| C3_mu1em6 | 128 | 0.050018 | 5537 | 324.5 | 17.07 | 0.9116 | heat_cp |
| C3_mu1em6 | 128 | 0.10014 | 2219 | 303.5 | 7.312 | 1.166 | heat_cp |
| C3_mu1em6 | 128 | 0.15038 | 1415 | 270.6 | 5.229 | 1.239 | heat_cp |
| C3_mu1em6 | 128 | 0.20056 | 1051 | 235.4 | 4.464 | 1.246 | heat_cp |
| C3_mu1em6 | 128 | 0.25019 | 861.4 | 206 | 4.181 | 1.245 | heat_cp |
| C3_mu1em6 | 128 | 0.30086 | 765.8 | 186.2 | 4.113 | 1.239 | heat_cp |
| C3_mu1em6 | 128 | 0.35096 | 717 | 170.7 | 4.199 | 1.234 | heat_cp |
| C3_mu1em6 | 128 | 0.40108 | 733.3 | 158 | 4.642 | 1.23 | heat_cp |
| C3_mu1em6 | 128 | 0.45095 | 956.7 | 163.5 | 5.85 | 1.224 | heat_cp |
| C3_mu1em6 | 128 | 0.50076 | 988.7 | 159.9 | 6.184 | 1.22 | heat_cp |
| C3_mu1em6 | 128 | 0.55105 | 880.4 | 147.7 | 5.959 | 1.214 | heat_cp |
| C3_mu1em6 | 128 | 0.6005 | 778.1 | 148.1 | 5.254 | 1.208 | heat_cp |
| C3_mu1em6 | 128 | 0.65057 | 700.2 | 146.9 | 4.766 | 1.202 | heat_cp |
| C3_mu1em6 | 128 | 0.70155 | 633.6 | 144.9 | 4.372 | 1.193 | heat_cp |
| C3_mu1em6 | 128 | 0.75103 | 578.4 | 142.6 | 4.057 | 1.19 | heat_cp |
| C3_mu1em6 | 128 | 0.80152 | 530.3 | 139.9 | 3.79 | 1.183 | heat_cp |
| C3_mu1em6 | 128 | 0.85047 | 490.5 | 137.1 | 3.577 | 1.176 | heat_cp |
| C3_mu1em6 | 128 | 0.9012 | 455.2 | 134 | 3.396 | 1.17 | heat_cp |
| C3_mu1em6 | 128 | 0.95113 | 425.4 | 130.9 | 3.25 | 1.163 | heat_cp |
| C3_mu1em6 | 128 | 1.002 | 399.1 | 127.6 | 3.128 | 1.154 | heat_cp |
| C3_mu1em6 | 128 | 1.051 | 377 | 124.5 | 3.027 | 1.148 | heat_cp |
| C3_mu1em6 | 128 | 1.1027 | 356.3 | 121.5 | 2.933 | 1.141 | heat_cp |
| C3_mu1em6 | 128 | 1.1516 | 339.1 | 118.8 | 2.854 | 1.135 | heat_cp |
| C3_mu1em6 | 128 | 1.2029 | 323.1 | 116.2 | 2.782 | 1.127 | heat_cp |
| C03 | 64 | 0 | 1180 | 192 | 6.144 | 0 | heat_cp |
| C03 | 64 | 0.05024 | 552.2 | 194.4 | 2.84 | 0.9217 | viscous |
| C03 | 64 | 0.10095 | 284.5 | 163.2 | 1.743 | 0.9056 | viscous |
| C03 | 64 | 0.15071 | 205.7 | 140.9 | 1.46 | 0.8786 | viscous |
| C03 | 64 | 0.20049 | 167.2 | 126.9 | 1.317 | 0.8542 | viscous |
| C03 | 64 | 0.25043 | 142.9 | 117.4 | 1.217 | 0.8322 | viscous |
| C03 | 64 | 0.30015 | 125.9 | 110.6 | 1.138 | 0.809 | viscous |
| C03 | 64 | 0.35015 | 113 | 105.4 | 1.072 | 0.7913 | viscous |
| C03 | 64 | 0.40023 | 102.9 | 101.2 | 1.016 | 0.7738 | viscous |
| C03 | 64 | 0.4502 | 94.72 | 97.8 | 0.9685 | 0.7576 | viscous |
| C03 | 64 | 0.50025 | 87.94 | 94.9 | 0.9267 | 0.7427 | viscous |
| C03 | 64 | 0.55015 | 82.24 | 92.41 | 0.89 | 0.729 | viscous |
| C03 | 64 | 0.60003 | 77.36 | 90.23 | 0.8573 | 0.7163 | viscous |
| C03 | 64 | 0.65 | 73.11 | 88.32 | 0.8278 | 0.7042 | viscous |
| C03 | 64 | 0.70013 | 69.38 | 86.61 | 0.8011 | 0.6922 | viscous |
| C03 | 64 | 0.75016 | 66.09 | 85.06 | 0.7769 | 0.6817 | viscous |
| C03 | 64 | 0.80018 | 63.15 | 83.66 | 0.7549 | 0.6718 | viscous |
| C03 | 64 | 0.85024 | 60.51 | 82.38 | 0.7346 | 0.6622 | viscous |
| C03 | 64 | 0.90012 | 58.14 | 81.21 | 0.7159 | 0.6526 | viscous |
| C03 | 64 | 0.95013 | 55.97 | 80.13 | 0.6985 | 0.6441 | viscous |
| C03 | 64 | 1.0001 | 54 | 79.12 | 0.6824 | 0.6356 | viscous |
| C03 | 64 | 1.0502 | 52.18 | 78.18 | 0.6674 | 0.6274 | viscous |
| C03 | 64 | 1.1 | 50.51 | 77.31 | 0.6534 | 0.6199 | viscous |
| C03 | 64 | 1.1501 | 48.96 | 76.48 | 0.6402 | 0.6121 | viscous |
| C03 | 64 | 1.2001 | 47.53 | 75.71 | 0.6279 | 0.6051 | viscous |
| C03_mu1em6 | 64 | 0 | 1180 | 192 | 6.144 | 0 | heat_cp |
| C03_mu1em6 | 64 | 0.050182 | 562.5 | 217.7 | 2.583 | 0.9002 | heat_cp |
| C03_mu1em6 | 64 | 0.10227 | 201.1 | 193.7 | 1.038 | 1.06 | acoustic |
| C03_mu1em6 | 64 | 0.15021 | 142.5 | 151.7 | 0.9398 | 1.149 | acoustic |
| C03_mu1em6 | 64 | 0.20009 | 109.7 | 125 | 0.8775 | 1.17 | acoustic |
| C03_mu1em6 | 64 | 0.25375 | 92.95 | 108.6 | 0.8559 | 1.195 | acoustic |
| C03_mu1em6 | 64 | 0.30336 | 117 | 134.9 | 0.8671 | 1.217 | acoustic |
| C03_mu1em6 | 64 | 0.35225 | 193.9 | 116.2 | 1.668 | 1.201 | acoustic |
| C03_mu1em6 | 64 | 0.40221 | 133.1 | 113.4 | 1.174 | 1.21 | acoustic |
| C03_mu1em6 | 64 | 0.45052 | 101.2 | 108.7 | 0.9313 | 1.213 | acoustic |
| C03_mu1em6 | 64 | 0.50129 | 82.93 | 104 | 0.7977 | 1.202 | acoustic |
| C03_mu1em6 | 64 | 0.55474 | 71.71 | 99.24 | 0.7226 | 1.188 | acoustic |
| C03_mu1em6 | 64 | 0.60556 | 64.04 | 94.76 | 0.6758 | 1.18 | acoustic |
| C03_mu1em6 | 64 | 0.65341 | 58.49 | 89.78 | 0.6515 | 1.18 | acoustic |
| C03_mu1em6 | 64 | 0.70363 | 53.69 | 84.39 | 0.6362 | 1.178 | acoustic |
| C03_mu1em6 | 64 | 0.75576 | 49.63 | 80.31 | 0.6179 | 1.167 | acoustic |
| C03_mu1em6 | 64 | 0.80289 | 46.72 | 77.45 | 0.6032 | 1.169 | acoustic |
| C03_mu1em6 | 64 | 0.85137 | 44.45 | 74.73 | 0.5949 | 1.169 | acoustic |
| C03_mu1em6 | 64 | 0.90104 | 42.78 | 72.37 | 0.5911 | 1.166 | acoustic |
| C03_mu1em6 | 64 | 0.9518 | 41.54 | 70.4 | 0.5901 | 1.16 | acoustic |
| C03_mu1em6 | 64 | 1.0035 | 40.68 | 68.72 | 0.5919 | 1.144 | acoustic |
| C03_mu1em6 | 64 | 1.0559 | 40.27 | 67.38 | 0.5976 | 1.141 | acoustic |
| C03_mu1em6 | 64 | 1.1011 | 40.24 | 66.68 | 0.6035 | 1.14 | acoustic |
| C03_mu1em6 | 64 | 1.1538 | 40.45 | 66.87 | 0.6049 | 1.136 | acoustic |
| C03_mu1em6 | 64 | 1.2063 | 40.86 | 67.01 | 0.6098 | 1.122 | acoustic |
| S | 64 | 0 | 0 | 192 | 0 | 0 | acoustic |
| S | 64 | 0.052418 | 0 | 243.6 | 0 | 0.9915 | acoustic |
| S | 64 | 0.10194 | 0 | 219.2 | 0 | 1.092 | acoustic |
| S | 64 | 0.15252 | 0 | 160.4 | 0 | 1.149 | acoustic |
| S | 64 | 0.20263 | 0 | 129.6 | 0 | 1.182 | acoustic |
| S | 64 | 0.25014 | 0 | 162.5 | 0 | 1.207 | acoustic |
| S | 64 | 0.30121 | 0 | 161.3 | 0 | 1.218 | acoustic |
| S | 64 | 0.35317 | 0 | 142 | 0 | 1.205 | acoustic |
| S | 64 | 0.40274 | 0 | 130.2 | 0 | 1.211 | acoustic |
| S | 64 | 0.45206 | 0 | 124.8 | 0 | 1.213 | acoustic |
| S | 64 | 0.50073 | 0 | 119.7 | 0 | 1.201 | acoustic |
| S | 64 | 0.5523 | 0 | 113.4 | 0 | 1.187 | acoustic |
| S | 64 | 0.6014 | 0 | 100.4 | 0 | 1.181 | acoustic |
| S | 64 | 0.65234 | 0 | 97.06 | 0 | 1.177 | acoustic |
| S | 64 | 0.70479 | 0 | 94.46 | 0 | 1.174 | acoustic |
| S | 64 | 0.75297 | 0 | 92.9 | 0 | 1.166 | acoustic |
| S | 64 | 0.80168 | 0 | 92.16 | 0 | 1.167 | acoustic |
| S | 64 | 0.85041 | 0 | 92.98 | 0 | 1.166 | acoustic |
| S | 64 | 0.90382 | 0 | 95.46 | 0 | 1.161 | acoustic |
| S | 64 | 0.95076 | 0 | 97.47 | 0 | 1.161 | acoustic |
| S | 64 | 1.0021 | 0 | 97.49 | 0 | 1.148 | acoustic |
| S | 64 | 1.0534 | 0 | 97.49 | 0 | 1.139 | acoustic |
| S | 64 | 1.1003 | 0 | 95.33 | 0 | 1.139 | acoustic |
| S | 64 | 1.1537 | 0 | 92.58 | 0 | 1.136 | acoustic |
| S | 64 | 1.2031 | 0 | 90.5 | 0 | 1.122 | acoustic |
| S | 128 | 0 | 0 | 384 | 0 | 0 | acoustic |
| S | 128 | 0.050062 | 0 | 490.5 | 0 | 1.123 | acoustic |
| S | 128 | 0.10041 | 0 | 451.4 | 0 | 1.258 | acoustic |
| S | 128 | 0.15022 | 0 | 332.8 | 0 | 1.269 | acoustic |
| S | 128 | 0.20015 | 0 | 274.5 | 0 | 1.264 | acoustic |
| S | 128 | 0.25049 | 0 | 399 | 0 | 1.257 | acoustic |
| S | 128 | 0.30124 | 0 | 357.8 | 0 | 1.249 | acoustic |
| S | 128 | 0.35063 | 0 | 318.6 | 0 | 1.242 | acoustic |
| S | 128 | 0.40163 | 0 | 293 | 0 | 1.236 | acoustic |
| S | 128 | 0.45151 | 0 | 271.8 | 0 | 1.228 | acoustic |
| S | 128 | 0.50117 | 0 | 254.6 | 0 | 1.221 | acoustic |
| S | 128 | 0.55195 | 0 | 240.3 | 0 | 1.214 | acoustic |
| S | 128 | 0.60113 | 0 | 229.4 | 0 | 1.207 | acoustic |
| S | 128 | 0.65016 | 0 | 221 | 0 | 1.2 | acoustic |
| S | 128 | 0.70079 | 0 | 214.9 | 0 | 1.195 | acoustic |
| S | 128 | 0.75022 | 0 | 210.9 | 0 | 1.187 | acoustic |
| S | 128 | 0.80033 | 0 | 208.8 | 0 | 1.18 | acoustic |
| S | 128 | 0.85058 | 0 | 210.1 | 0 | 1.174 | acoustic |
| S | 128 | 0.90018 | 0 | 215.2 | 0 | 1.166 | acoustic |
| S | 128 | 0.9519 | 0 | 239.9 | 0 | 1.158 | acoustic |
| S | 128 | 1.0014 | 0 | 243 | 0 | 1.153 | acoustic |
| S | 128 | 1.0502 | 0 | 231 | 0 | 1.145 | acoustic |
| S | 128 | 1.101 | 0 | 222.8 | 0 | 1.138 | acoustic |
| S | 128 | 1.1514 | 0 | 215.8 | 0 | 1.13 | acoustic |
| S | 128 | 1.2008 | 0 | 210.2 | 0 | 1.124 | acoustic |

## (vii) Correctness checks (M3)

| state | N | set | lim | check | jvp_rule | numbers | status |
|---|---|---|---|---|---|---|---|
| H1 | 128 | C | on | fd_vs_jvp | stock_jvp | rel_l2 3.764e-09; max_abs_over_maxref 9.331e-09; max_abs_over_field_max 2.182e-07; eps 4.154e-08; n_cells_above 644696 | ok |
| H1 | 128 | C | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | C | on | jvp_linearity | stock_jvp | additivity_rand 0.002888; homogeneity_3_rand 0.004159; homogeneity_1e-3_rand 0.004159; oddness_rand 0; repeat_rand 0; additivity_fu 0.002565; homogeneity_3_fu 4.908e-15 | ok |
| H1 | 128 | C | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H1 | 128 | C | off | fd_vs_jvp | stock_jvp | rel_l2 3.764e-09; max_abs_over_maxref 9.331e-09; max_abs_over_field_max 2.182e-07; eps 4.154e-08; n_cells_above 644696 | ok |
| H1 | 128 | C | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | C | off | jvp_linearity | stock_jvp | additivity_rand 0.002888; homogeneity_3_rand 0.004159; homogeneity_1e-3_rand 0.004159; oddness_rand 0; repeat_rand 0; additivity_fu 0.002565; homogeneity_3_fu 4.908e-15 | ok |
| H1 | 128 | C | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | E | on | fd_vs_jvp | stock_jvp | rel_l2 5.417e-10; max_abs_over_maxref 8.314e-10; max_abs_over_field_max 6.349e-09; eps 4.154e-08; n_cells_above 214936 | ok |
| H1 | 128 | E | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | E | on | jvp_linearity | stock_jvp | additivity_rand 0.01436; homogeneity_3_rand 0.02054; homogeneity_1e-3_rand 0.02054; oddness_rand 0; repeat_rand 0; additivity_fu 0.01239; homogeneity_3_fu 5.211e-15 | ok |
| H1 | 128 | E | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H1 | 128 | E | off | fd_vs_jvp | stock_jvp | rel_l2 5.417e-10; max_abs_over_maxref 8.314e-10; max_abs_over_field_max 6.349e-09; eps 4.154e-08; n_cells_above 214936 | ok |
| H1 | 128 | E | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | E | off | jvp_linearity | stock_jvp | additivity_rand 0.01436; homogeneity_3_rand 0.02054; homogeneity_1e-3_rand 0.02054; oddness_rand 0; repeat_rand 0; additivity_fu 0.01239; homogeneity_3_fu 5.709e-15 | ok |
| H1 | 128 | E | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | G | on | fd_vs_jvp | stock_jvp | rel_l2 1.152e-08; max_abs_over_maxref 2.134e-08; max_abs_over_field_max 2.134e-08; eps 4.278e-07; n_cells_above 21464 | ok |
| H1 | 128 | G | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | G | on | jvp_linearity | stock_jvp | additivity_rand 1.736e-16; homogeneity_3_rand 2.523e-16; homogeneity_1e-3_rand 2.486e-16; oddness_rand 0; repeat_rand 0; additivity_fu 2.95e-15; homogeneity_3_fu 1.503e-14 | ok |
| H1 | 128 | G | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | A | on | fd_vs_jvp | stock_jvp | rel_l2 5.368e-10; max_abs_over_maxref 7.868e-10; max_abs_over_field_max 6.457e-09; eps 4.154e-08; n_cells_above 212120 | ok |
| H1 | 128 | A | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | A | on | jvp_linearity | stock_jvp | additivity_rand 0.01436; homogeneity_3_rand 0.02054; homogeneity_1e-3_rand 0.02054; oddness_rand 0; repeat_rand 0; additivity_fu 0.01196; homogeneity_3_fu 5.552e-15 | ok |
| H1 | 128 | A | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H1 | 128 | A | off | fd_vs_jvp | stock_jvp | rel_l2 5.368e-10; max_abs_over_maxref 7.868e-10; max_abs_over_field_max 6.457e-09; eps 4.154e-08; n_cells_above 212120 | ok |
| H1 | 128 | A | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | A | off | jvp_linearity | stock_jvp | additivity_rand 0.01436; homogeneity_3_rand 0.02054; homogeneity_1e-3_rand 0.02054; oddness_rand 0; repeat_rand 0; additivity_fu 0.01196; homogeneity_3_fu 5.552e-15 | ok |
| H1 | 128 | A | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | V | on | fd_vs_jvp | stock_jvp | rel_l2 9.5e-12; max_abs_over_maxref 9.706e-12; max_abs_over_field_max 9.706e-12; eps 0.00105; n_cells_above 96 | ok |
| H1 | 128 | V | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | V | on | jvp_linearity | stock_jvp | additivity_rand 1.28e-16; homogeneity_3_rand 1.867e-16; homogeneity_1e-3_rand 1.833e-16; oddness_rand 0; repeat_rand 0; additivity_fu 1.424e-16; homogeneity_3_fu 1.873e-16 | ok |
| H1 | 128 | V | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | C=E+G | on | additivity | stock_jvp | rel_l2 1.576e-17; max_abs_over_maxref 4.17e-17; rel_l2_heater_minus_S 1.576e-17 | ok |
| H1 | 128 | E=A+V | on | additivity | stock_jvp | rel_l2 4.742e-17; max_abs_over_maxref 4.17e-17 | ok |
| H1 | 128 | C=E+G | off | additivity | stock_jvp | rel_l2 1.576e-17; max_abs_over_maxref 4.17e-17; rel_l2_heater_minus_S 1.576e-17; G_on_vs_off_rel_l2 0 | ok |
| H1 | 128 | E=A+V | off | additivity | stock_jvp | rel_l2 4.742e-17; max_abs_over_maxref 4.17e-17; V_on_vs_off_rel_l2 0 | ok |
| H2 | 128 | C | on | fd_vs_jvp | stock_jvp | rel_l2 2.864e-09; max_abs_over_maxref 6.887e-09; max_abs_over_field_max 9.446e-08; eps 3.137e-08; n_cells_above 291936 | ok |
| H2 | 128 | C | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | C | on | jvp_linearity | stock_jvp | additivity_rand 0.006698; homogeneity_3_rand 0.00962; homogeneity_1e-3_rand 0.009607; oddness_rand 0; repeat_rand 0; additivity_fu 0.00494; homogeneity_3_fu 1.882e-15 | ok |
| H2 | 128 | C | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H2 | 128 | C | off | fd_vs_jvp | stock_jvp | rel_l2 2.864e-09; max_abs_over_maxref 6.887e-09; max_abs_over_field_max 9.446e-08; eps 3.137e-08; n_cells_above 291936 | ok |
| H2 | 128 | C | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | C | off | jvp_linearity | stock_jvp | additivity_rand 0.006698; homogeneity_3_rand 0.00962; homogeneity_1e-3_rand 0.009607; oddness_rand 0; repeat_rand 0; additivity_fu 0.00494; homogeneity_3_fu 1.882e-15 | ok |
| H2 | 128 | C | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | E | on | fd_vs_jvp | stock_jvp | rel_l2 4.157e-10; max_abs_over_maxref 4.959e-10; max_abs_over_field_max 7.504e-10; eps 3.137e-08; n_cells_above 214976 | ok |
| H2 | 128 | E | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | E | on | jvp_linearity | stock_jvp | additivity_rand 0.01483; homogeneity_3_rand 0.02113; homogeneity_1e-3_rand 0.02111; oddness_rand 0; repeat_rand 0; additivity_fu 0.009492; homogeneity_3_fu 2.56e-15 | ok |
| H2 | 128 | E | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H2 | 128 | E | off | fd_vs_jvp | stock_jvp | rel_l2 4.157e-10; max_abs_over_maxref 4.959e-10; max_abs_over_field_max 7.504e-10; eps 3.137e-08; n_cells_above 214976 | ok |
| H2 | 128 | E | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | E | off | jvp_linearity | stock_jvp | additivity_rand 0.01483; homogeneity_3_rand 0.02113; homogeneity_1e-3_rand 0.02111; oddness_rand 0; repeat_rand 0; additivity_fu 0.009492; homogeneity_3_fu 2.56e-15 | ok |
| H2 | 128 | E | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | G | on | fd_vs_jvp | stock_jvp | rel_l2 3.255e-09; max_abs_over_maxref 5.834e-09; max_abs_over_field_max 5.834e-09; eps 4.185e-07; n_cells_above 144 | ok |
| H2 | 128 | G | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | G | on | jvp_linearity | stock_jvp | additivity_rand 1.759e-16; homogeneity_3_rand 2.534e-16; homogeneity_1e-3_rand 2.446e-16; oddness_rand 0; repeat_rand 0; additivity_fu 3.277e-15; homogeneity_3_fu 1.34e-14 | ok |
| H2 | 128 | G | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | A | on | fd_vs_jvp | stock_jvp | rel_l2 4.269e-10; max_abs_over_maxref 6.313e-10; max_abs_over_field_max 1.003e-09; eps 3.137e-08; n_cells_above 214432 | ok |
| H2 | 128 | A | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | A | on | jvp_linearity | stock_jvp | additivity_rand 0.01483; homogeneity_3_rand 0.02113; homogeneity_1e-3_rand 0.02111; oddness_rand 0; repeat_rand 0; additivity_fu 0.009492; homogeneity_3_fu 2.532e-15 | ok |
| H2 | 128 | A | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| H2 | 128 | A | off | fd_vs_jvp | stock_jvp | rel_l2 4.269e-10; max_abs_over_maxref 6.313e-10; max_abs_over_field_max 1.003e-09; eps 3.137e-08; n_cells_above 214432 | ok |
| H2 | 128 | A | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | A | off | jvp_linearity | stock_jvp | additivity_rand 0.01483; homogeneity_3_rand 0.02113; homogeneity_1e-3_rand 0.02111; oddness_rand 0; repeat_rand 0; additivity_fu 0.009492; homogeneity_3_fu 2.532e-15 | ok |
| H2 | 128 | A | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | V | on | fd_vs_jvp | stock_jvp | rel_l2 1.257e-11; max_abs_over_maxref 1.207e-11; max_abs_over_field_max 1.966e-11; eps 0.0007706; n_cells_above 16 | ok |
| H2 | 128 | V | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | V | on | jvp_linearity | stock_jvp | additivity_rand 1.252e-16; homogeneity_3_rand 1.826e-16; homogeneity_1e-3_rand 1.785e-16; oddness_rand 0; repeat_rand 0; additivity_fu 1.247e-16; homogeneity_3_fu 1.957e-16 | ok |
| H2 | 128 | V | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | C=E+G | on | additivity | stock_jvp | rel_l2 1.786e-17; max_abs_over_maxref 3.238e-17; rel_l2_heater_minus_S 1.786e-17 | ok |
| H2 | 128 | E=A+V | on | additivity | stock_jvp | rel_l2 5.38e-17; max_abs_over_maxref 6.476e-17 | ok |
| H2 | 128 | C=E+G | off | additivity | stock_jvp | rel_l2 1.786e-17; max_abs_over_maxref 3.238e-17; rel_l2_heater_minus_S 1.786e-17; G_on_vs_off_rel_l2 0 | ok |
| H2 | 128 | E=A+V | off | additivity | stock_jvp | rel_l2 5.38e-17; max_abs_over_maxref 6.476e-17; V_on_vs_off_rel_l2 0 | ok |
| B1 | 128 | C | on | fd_vs_jvp | stock_jvp | rel_l2 1.379e-09; max_abs_over_maxref 1.924e-09; max_abs_over_field_max 3.833e-09; eps 2.246e-08; n_cells_above 30992 | ok |
| B1 | 128 | C | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | C | on | jvp_linearity | stock_jvp | additivity_rand 0.00862; homogeneity_3_rand 0.01203; homogeneity_1e-3_rand 0.01202; oddness_rand 0; repeat_rand 0; additivity_fu 0.005439; homogeneity_3_fu 3.979e-15 | ok |
| B1 | 128 | C | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B1 | 128 | C | off | fd_vs_jvp | stock_jvp | rel_l2 1.379e-09; max_abs_over_maxref 1.924e-09; max_abs_over_field_max 3.833e-09; eps 2.246e-08; n_cells_above 30992 | ok |
| B1 | 128 | C | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | C | off | jvp_linearity | stock_jvp | additivity_rand 0.00862; homogeneity_3_rand 0.01203; homogeneity_1e-3_rand 0.01202; oddness_rand 0; repeat_rand 0; additivity_fu 0.005439; homogeneity_3_fu 3.979e-15 | ok |
| B1 | 128 | C | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | E | on | fd_vs_jvp | stock_jvp | rel_l2 3.245e-10; max_abs_over_maxref 3.86e-10; max_abs_over_field_max 6.679e-10; eps 2.246e-08; n_cells_above 41616 | ok |
| B1 | 128 | E | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | E | on | jvp_linearity | stock_jvp | additivity_rand 0.008654; homogeneity_3_rand 0.01207; homogeneity_1e-3_rand 0.01207; oddness_rand 0; repeat_rand 0; additivity_fu 0.005756; homogeneity_3_fu 2.844e-15 | ok |
| B1 | 128 | E | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B1 | 128 | E | off | fd_vs_jvp | stock_jvp | rel_l2 3.245e-10; max_abs_over_maxref 3.86e-10; max_abs_over_field_max 6.679e-10; eps 2.246e-08; n_cells_above 41616 | ok |
| B1 | 128 | E | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | E | off | jvp_linearity | stock_jvp | additivity_rand 0.008654; homogeneity_3_rand 0.01207; homogeneity_1e-3_rand 0.01207; oddness_rand 0; repeat_rand 0; additivity_fu 0.005756; homogeneity_3_fu 2.844e-15 | ok |
| B1 | 128 | E | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | G | on | fd_vs_jvp | stock_jvp | rel_l2 2.08e-09; max_abs_over_maxref 2.345e-09; max_abs_over_field_max 2.345e-09; eps 7.63e-08; n_cells_above 0 | ok |
| B1 | 128 | G | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | G | on | jvp_linearity | stock_jvp | additivity_rand 1.756e-16; homogeneity_3_rand 2.52e-16; homogeneity_1e-3_rand 2.494e-16; oddness_rand 0; repeat_rand 0; additivity_fu 1.716e-15; homogeneity_3_fu 2.386e-15 | ok |
| B1 | 128 | G | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | A | on | fd_vs_jvp | stock_jvp | rel_l2 3.181e-10; max_abs_over_maxref 3.338e-10; max_abs_over_field_max 9.04e-10; eps 2.246e-08; n_cells_above 41992 | ok |
| B1 | 128 | A | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | A | on | jvp_linearity | stock_jvp | additivity_rand 0.008654; homogeneity_3_rand 0.01207; homogeneity_1e-3_rand 0.01207; oddness_rand 0; repeat_rand 0; additivity_fu 0.005755; homogeneity_3_fu 2.184e-15 | ok |
| B1 | 128 | A | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B1 | 128 | A | off | fd_vs_jvp | stock_jvp | rel_l2 3.181e-10; max_abs_over_maxref 3.338e-10; max_abs_over_field_max 9.04e-10; eps 2.246e-08; n_cells_above 41992 | ok |
| B1 | 128 | A | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | A | off | jvp_linearity | stock_jvp | additivity_rand 0.008654; homogeneity_3_rand 0.01207; homogeneity_1e-3_rand 0.01207; oddness_rand 0; repeat_rand 0; additivity_fu 0.005755; homogeneity_3_fu 2.184e-15 | ok |
| B1 | 128 | A | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | V | on | fd_vs_jvp | stock_jvp | rel_l2 1.71e-11; max_abs_over_maxref 1.776e-11; max_abs_over_field_max 2.205e-11; eps 0.0002383; n_cells_above 0 | ok |
| B1 | 128 | V | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | V | on | jvp_linearity | stock_jvp | additivity_rand 1.105e-16; homogeneity_3_rand 1.622e-16; homogeneity_1e-3_rand 1.59e-16; oddness_rand 0; repeat_rand 0; additivity_fu 9.49e-17; homogeneity_3_fu 1.953e-16 | ok |
| B1 | 128 | V | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | C=E+G | on | additivity | stock_jvp | rel_l2 8.121e-17; max_abs_over_maxref 1.248e-16 | ok |
| B1 | 128 | E=A+V | on | additivity | stock_jvp | rel_l2 1.503e-16; max_abs_over_maxref 1.109e-16 | ok |
| B1 | 128 | C=E+G | off | additivity | stock_jvp | rel_l2 8.121e-17; max_abs_over_maxref 1.248e-16; G_on_vs_off_rel_l2 0 | ok |
| B1 | 128 | E=A+V | off | additivity | stock_jvp | rel_l2 1.503e-16; max_abs_over_maxref 1.109e-16; V_on_vs_off_rel_l2 0 | ok |
| B2 | 128 | C | on | fd_vs_jvp | stock_jvp | rel_l2 2.615e-10; max_abs_over_maxref 4.277e-10; max_abs_over_field_max 5.677e-10; eps 4.507e-08; n_cells_above 57360 | ok |
| B2 | 128 | C | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | C | on | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008975; homogeneity_3_fu 9.481e-16 | ok |
| B2 | 128 | C | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B2 | 128 | C | off | fd_vs_jvp | stock_jvp | rel_l2 2.615e-10; max_abs_over_maxref 4.277e-10; max_abs_over_field_max 5.677e-10; eps 4.507e-08; n_cells_above 57360 | ok |
| B2 | 128 | C | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | C | off | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008975; homogeneity_3_fu 9.481e-16 | ok |
| B2 | 128 | C | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | E | on | fd_vs_jvp | stock_jvp | rel_l2 2.659e-10; max_abs_over_maxref 4.142e-10; max_abs_over_field_max 5.377e-10; eps 4.507e-08; n_cells_above 56384 | ok |
| B2 | 128 | E | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | E | on | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008976; homogeneity_3_fu 9.736e-16 | ok |
| B2 | 128 | E | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B2 | 128 | E | off | fd_vs_jvp | stock_jvp | rel_l2 2.659e-10; max_abs_over_maxref 4.142e-10; max_abs_over_field_max 5.377e-10; eps 4.507e-08; n_cells_above 56384 | ok |
| B2 | 128 | E | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | E | off | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008976; homogeneity_3_fu 9.736e-16 | ok |
| B2 | 128 | E | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | G | on | fd_vs_jvp | stock_jvp | rel_l2 2.624e-08; max_abs_over_maxref 5.361e-08; max_abs_over_field_max 5.361e-08; eps 7.06e-05; n_cells_above 32 | ok |
| B2 | 128 | G | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | G | on | jvp_linearity | stock_jvp | additivity_rand 1.684e-16; homogeneity_3_rand 2.465e-16; homogeneity_1e-3_rand 2.394e-16; oddness_rand 0; repeat_rand 0; additivity_fu 1.745e-15; homogeneity_3_fu 3.306e-15 | ok |
| B2 | 128 | G | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | A | on | fd_vs_jvp | stock_jvp | rel_l2 2.565e-10; max_abs_over_maxref 4.006e-10; max_abs_over_field_max 5.451e-10; eps 4.507e-08; n_cells_above 56304 | ok |
| B2 | 128 | A | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | A | on | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008731; homogeneity_3_fu 1.245e-15 | ok |
| B2 | 128 | A | on | finite | stock_jvp | all_finite yes; n_outputs_checked 5 | ok |
| B2 | 128 | A | off | fd_vs_jvp | stock_jvp | rel_l2 2.565e-10; max_abs_over_maxref 4.006e-10; max_abs_over_field_max 5.451e-10; eps 4.507e-08; n_cells_above 56304 | ok |
| B2 | 128 | A | off | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | A | off | jvp_linearity | stock_jvp | additivity_rand 0.01019; homogeneity_3_rand 0.01458; homogeneity_1e-3_rand 0.01452; oddness_rand 0; repeat_rand 0; additivity_fu 0.008731; homogeneity_3_fu 1.245e-15 | ok |
| B2 | 128 | A | off | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | V | on | fd_vs_jvp | stock_jvp | rel_l2 9.889e-12; max_abs_over_maxref 8.389e-12; max_abs_over_field_max 1.534e-11; eps 0.001018; n_cells_above 0 | ok |
| B2 | 128 | V | on | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | V | on | jvp_linearity | stock_jvp | additivity_rand 1.21e-16; homogeneity_3_rand 1.769e-16; homogeneity_1e-3_rand 1.733e-16; oddness_rand 0; repeat_rand 0; additivity_fu 1.119e-16; homogeneity_3_fu 1.974e-16 | ok |
| B2 | 128 | V | on | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | C=E+G | on | additivity | stock_jvp | rel_l2 4.846e-18; max_abs_over_maxref 1.251e-17 | ok |
| B2 | 128 | E=A+V | on | additivity | stock_jvp | rel_l2 3.345e-17; max_abs_over_maxref 5.003e-17 | ok |
| B2 | 128 | C=E+G | off | additivity | stock_jvp | rel_l2 4.846e-18; max_abs_over_maxref 1.251e-17; G_on_vs_off_rel_l2 0 | ok |
| B2 | 128 | E=A+V | off | additivity | stock_jvp | rel_l2 3.345e-17; max_abs_over_maxref 5.003e-17; V_on_vs_off_rel_l2 0 | ok |
| T1 | 128 | C | none | fd_vs_jvp | stock_jvp | rel_l2 3.693e-07; max_abs_over_maxref 5.267e-05; max_abs_over_field_max 5.686e-05; eps 4.917e-07; n_cells_above 25170 | ok |
| T1 | 128 | C | none | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | C | none | jvp_linearity | stock_jvp | additivity_rand 7.671e-12; homogeneity_3_rand 1.107e-11; homogeneity_1e-3_rand 1.211e-11; oddness_rand 0; repeat_rand 0; additivity_fu 9.872e-12; homogeneity_3_fu 5.164e-14 | ok |
| T1 | 128 | C | none | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | E | none | fd_vs_jvp | stock_jvp | rel_l2 4.16e-07; max_abs_over_maxref 5.955e-05; max_abs_over_field_max 6.442e-05; eps 4.916e-07; n_cells_above 24706 | ok |
| T1 | 128 | E | none | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | E | none | jvp_linearity | stock_jvp | additivity_rand 8.026e-12; homogeneity_3_rand 1.158e-11; homogeneity_1e-3_rand 1.267e-11; oddness_rand 0; repeat_rand 0; additivity_fu 9.424e-12; homogeneity_3_fu 5.398e-14 | ok |
| T1 | 128 | E | none | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | G | none | fd_vs_jvp | stock_jvp | rel_l2 5.513e-09; max_abs_over_maxref 8.131e-10; max_abs_over_field_max 8.131e-10; eps 0.0006421; n_cells_above 16689 | ok |
| T1 | 128 | G | none | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | G | none | jvp_linearity | stock_jvp | additivity_rand 1.961e-16; homogeneity_3_rand 2.833e-16; homogeneity_1e-3_rand 2.786e-16; oddness_rand 0; repeat_rand 0; additivity_fu 2.091e-16; homogeneity_3_fu 1.854e-15 | ok |
| T1 | 128 | G | none | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | A | none | fd_vs_jvp | stock_jvp | rel_l2 3.841e-07; max_abs_over_maxref 5.488e-05; max_abs_over_field_max 5.93e-05; eps 4.892e-07; n_cells_above 24302 | ok |
| T1 | 128 | A | none | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | A | none | jvp_linearity | stock_jvp | additivity_rand 8.057e-12; homogeneity_3_rand 1.162e-11; homogeneity_1e-3_rand 1.272e-11; oddness_rand 0; repeat_rand 0; additivity_fu 9.295e-12; homogeneity_3_fu 4.748e-14 | ok |
| T1 | 128 | A | none | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | V | none | fd_vs_jvp | stock_jvp | rel_l2 1.86e-09; max_abs_over_maxref 4.099e-09; max_abs_over_field_max 4.099e-09; eps 3.111e-05; n_cells_above 7523 | ok |
| T1 | 128 | V | none | lin_vs_jvp | stock_jvp | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | V | none | jvp_linearity | stock_jvp | additivity_rand 1.424e-16; homogeneity_3_rand 2.068e-16; homogeneity_1e-3_rand 2.034e-16; oddness_rand 0; repeat_rand 0; additivity_fu 2.078e-16; homogeneity_3_fu 5.765e-15 | ok |
| T1 | 128 | V | none | finite | stock_jvp | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | C=E+G | none | additivity | stock_jvp | rel_l2 4.817e-15; max_abs_over_maxref 6.999e-15 | ok |
| T1 | 128 | E=A+V | none | additivity | stock_jvp | rel_l2 5.538e-15; max_abs_over_maxref 7.741e-15 | ok |
| H1 | 128 | C | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.764e-09; max_abs_over_maxref 9.331e-09; max_abs_over_field_max 2.182e-07; eps 4.154e-08; n_cells_above 644696 | ok |
| H1 | 128 | C | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | C | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 5.553e-15; homogeneity_3_rand 9.803e-15; homogeneity_1e-3_rand 9.106e-15; oddness_rand 0; repeat_rand 0; additivity_fu 5.514e-15; homogeneity_3_fu 4.224e-16 | ok |
| H1 | 128 | C | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | C | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.764e-09; max_abs_over_maxref 9.331e-09; max_abs_over_field_max 2.182e-07; eps 4.154e-08; n_cells_above 644696 | ok |
| H1 | 128 | C | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | C | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 5.553e-15; homogeneity_3_rand 9.803e-15; homogeneity_1e-3_rand 9.106e-15; oddness_rand 0; repeat_rand 0; additivity_fu 5.514e-15; homogeneity_3_fu 4.224e-16 | ok |
| H1 | 128 | C | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | E | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 5.417e-10; max_abs_over_maxref 8.314e-10; max_abs_over_field_max 6.349e-09; eps 4.154e-08; n_cells_above 214936 | ok |
| H1 | 128 | E | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | E | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.757e-14; homogeneity_3_rand 4.835e-14; homogeneity_1e-3_rand 4.491e-14; oddness_rand 0; repeat_rand 0; additivity_fu 2.687e-14; homogeneity_3_fu 4.051e-16 | ok |
| H1 | 128 | E | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | E | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 5.417e-10; max_abs_over_maxref 8.314e-10; max_abs_over_field_max 6.349e-09; eps 4.154e-08; n_cells_above 214936 | ok |
| H1 | 128 | E | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | E | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.757e-14; homogeneity_3_rand 4.835e-14; homogeneity_1e-3_rand 4.491e-14; oddness_rand 0; repeat_rand 0; additivity_fu 2.687e-14; homogeneity_3_fu 4.051e-16 | ok |
| H1 | 128 | E | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | A | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 5.368e-10; max_abs_over_maxref 7.868e-10; max_abs_over_field_max 6.457e-09; eps 4.154e-08; n_cells_above 212120 | ok |
| H1 | 128 | A | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | A | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.757e-14; homogeneity_3_rand 4.835e-14; homogeneity_1e-3_rand 4.491e-14; oddness_rand 0; repeat_rand 0; additivity_fu 2.617e-14; homogeneity_3_fu 3.874e-16 | ok |
| H1 | 128 | A | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H1 | 128 | A | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 5.368e-10; max_abs_over_maxref 7.868e-10; max_abs_over_field_max 6.457e-09; eps 4.154e-08; n_cells_above 212120 | ok |
| H1 | 128 | A | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H1 | 128 | A | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.757e-14; homogeneity_3_rand 4.835e-14; homogeneity_1e-3_rand 4.491e-14; oddness_rand 0; repeat_rand 0; additivity_fu 2.617e-14; homogeneity_3_fu 3.874e-16 | ok |
| H1 | 128 | A | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | C | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.864e-09; max_abs_over_maxref 6.887e-09; max_abs_over_field_max 9.446e-08; eps 3.137e-08; n_cells_above 291936 | ok |
| H2 | 128 | C | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | C | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 1.228e-14; homogeneity_3_rand 1.647e-14; homogeneity_1e-3_rand 1.531e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.635e-14; homogeneity_3_fu 4.282e-16 | ok |
| H2 | 128 | C | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | C | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.864e-09; max_abs_over_maxref 6.887e-09; max_abs_over_field_max 9.446e-08; eps 3.137e-08; n_cells_above 291936 | ok |
| H2 | 128 | C | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | C | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 1.228e-14; homogeneity_3_rand 1.647e-14; homogeneity_1e-3_rand 1.531e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.635e-14; homogeneity_3_fu 4.282e-16 | ok |
| H2 | 128 | C | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | E | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 4.157e-10; max_abs_over_maxref 4.959e-10; max_abs_over_field_max 7.504e-10; eps 3.137e-08; n_cells_above 214976 | ok |
| H2 | 128 | E | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | E | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.716e-14; homogeneity_3_rand 3.613e-14; homogeneity_1e-3_rand 3.358e-14; oddness_rand 0; repeat_rand 0; additivity_fu 3.523e-14; homogeneity_3_fu 3.881e-16 | ok |
| H2 | 128 | E | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | E | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 4.157e-10; max_abs_over_maxref 4.959e-10; max_abs_over_field_max 7.504e-10; eps 3.137e-08; n_cells_above 214976 | ok |
| H2 | 128 | E | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | E | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.716e-14; homogeneity_3_rand 3.613e-14; homogeneity_1e-3_rand 3.358e-14; oddness_rand 0; repeat_rand 0; additivity_fu 3.523e-14; homogeneity_3_fu 3.881e-16 | ok |
| H2 | 128 | E | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | A | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 4.269e-10; max_abs_over_maxref 6.313e-10; max_abs_over_field_max 1.003e-09; eps 3.137e-08; n_cells_above 214432 | ok |
| H2 | 128 | A | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | A | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.716e-14; homogeneity_3_rand 3.613e-14; homogeneity_1e-3_rand 3.358e-14; oddness_rand 0; repeat_rand 0; additivity_fu 3.732e-14; homogeneity_3_fu 3.856e-16 | ok |
| H2 | 128 | A | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| H2 | 128 | A | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 4.269e-10; max_abs_over_maxref 6.313e-10; max_abs_over_field_max 1.003e-09; eps 3.137e-08; n_cells_above 214432 | ok |
| H2 | 128 | A | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| H2 | 128 | A | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 2.716e-14; homogeneity_3_rand 3.613e-14; homogeneity_1e-3_rand 3.358e-14; oddness_rand 0; repeat_rand 0; additivity_fu 3.732e-14; homogeneity_3_fu 3.856e-16 | ok |
| H2 | 128 | A | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | C | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 1.379e-09; max_abs_over_maxref 1.924e-09; max_abs_over_field_max 3.833e-09; eps 2.246e-08; n_cells_above 30992 | ok |
| B1 | 128 | C | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | C | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.7e-16; homogeneity_3_rand 6.553e-16; homogeneity_1e-3_rand 6.415e-16; oddness_rand 0; repeat_rand 0; additivity_fu 4.738e-16; homogeneity_3_fu 9.932e-16 | ok |
| B1 | 128 | C | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | C | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 1.379e-09; max_abs_over_maxref 1.924e-09; max_abs_over_field_max 3.833e-09; eps 2.246e-08; n_cells_above 30992 | ok |
| B1 | 128 | C | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | C | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.7e-16; homogeneity_3_rand 6.553e-16; homogeneity_1e-3_rand 6.415e-16; oddness_rand 0; repeat_rand 0; additivity_fu 4.738e-16; homogeneity_3_fu 9.932e-16 | ok |
| B1 | 128 | C | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | E | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.245e-10; max_abs_over_maxref 3.86e-10; max_abs_over_field_max 6.679e-10; eps 2.246e-08; n_cells_above 41616 | ok |
| B1 | 128 | E | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | E | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.715e-16; homogeneity_3_rand 6.574e-16; homogeneity_1e-3_rand 6.435e-16; oddness_rand 0; repeat_rand 0; additivity_fu 4.967e-16; homogeneity_3_fu 5.574e-16 | ok |
| B1 | 128 | E | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | E | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.245e-10; max_abs_over_maxref 3.86e-10; max_abs_over_field_max 6.679e-10; eps 2.246e-08; n_cells_above 41616 | ok |
| B1 | 128 | E | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | E | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.715e-16; homogeneity_3_rand 6.574e-16; homogeneity_1e-3_rand 6.435e-16; oddness_rand 0; repeat_rand 0; additivity_fu 4.967e-16; homogeneity_3_fu 5.574e-16 | ok |
| B1 | 128 | E | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | A | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.181e-10; max_abs_over_maxref 3.338e-10; max_abs_over_field_max 9.04e-10; eps 2.246e-08; n_cells_above 41992 | ok |
| B1 | 128 | A | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | A | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.715e-16; homogeneity_3_rand 6.574e-16; homogeneity_1e-3_rand 6.435e-16; oddness_rand 0; repeat_rand 0; additivity_fu 5.514e-16; homogeneity_3_fu 5.457e-16 | ok |
| B1 | 128 | A | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B1 | 128 | A | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.181e-10; max_abs_over_maxref 3.338e-10; max_abs_over_field_max 9.04e-10; eps 2.246e-08; n_cells_above 41992 | ok |
| B1 | 128 | A | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B1 | 128 | A | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 4.715e-16; homogeneity_3_rand 6.574e-16; homogeneity_1e-3_rand 6.435e-16; oddness_rand 0; repeat_rand 0; additivity_fu 5.514e-16; homogeneity_3_fu 5.457e-16 | ok |
| B1 | 128 | A | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | C | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.615e-10; max_abs_over_maxref 4.277e-10; max_abs_over_field_max 5.677e-10; eps 4.507e-08; n_cells_above 57360 | ok |
| B2 | 128 | C | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | C | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.636e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.042e-14; homogeneity_3_fu 3.141e-16 | ok |
| B2 | 128 | C | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | C | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.615e-10; max_abs_over_maxref 4.277e-10; max_abs_over_field_max 5.677e-10; eps 4.507e-08; n_cells_above 57360 | ok |
| B2 | 128 | C | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | C | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.636e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.042e-14; homogeneity_3_fu 3.141e-16 | ok |
| B2 | 128 | C | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | E | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.659e-10; max_abs_over_maxref 4.142e-10; max_abs_over_field_max 5.377e-10; eps 4.507e-08; n_cells_above 56384 | ok |
| B2 | 128 | E | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | E | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.637e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.03e-14; homogeneity_3_fu 3.022e-16 | ok |
| B2 | 128 | E | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | E | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.659e-10; max_abs_over_maxref 4.142e-10; max_abs_over_field_max 5.377e-10; eps 4.507e-08; n_cells_above 56384 | ok |
| B2 | 128 | E | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | E | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.637e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.03e-14; homogeneity_3_fu 3.022e-16 | ok |
| B2 | 128 | E | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | A | on | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.565e-10; max_abs_over_maxref 4.006e-10; max_abs_over_field_max 5.451e-10; eps 4.507e-08; n_cells_above 56304 | ok |
| B2 | 128 | A | on | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | A | on | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.637e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.12e-14; homogeneity_3_fu 3.064e-16 | ok |
| B2 | 128 | A | on | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| B2 | 128 | A | off | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 2.565e-10; max_abs_over_maxref 4.006e-10; max_abs_over_field_max 5.451e-10; eps 4.507e-08; n_cells_above 56304 | ok |
| B2 | 128 | A | off | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| B2 | 128 | A | off | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 9.637e-15; homogeneity_3_rand 1.47e-14; homogeneity_1e-3_rand 1.293e-14; oddness_rand 0; repeat_rand 0; additivity_fu 1.12e-14; homogeneity_3_fu 3.064e-16 | ok |
| B2 | 128 | A | off | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | C | none | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.693e-07; max_abs_over_maxref 5.267e-05; max_abs_over_field_max 5.686e-05; eps 4.917e-07; n_cells_above 25170 | ok |
| T1 | 128 | C | none | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | C | none | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 3.684e-16; homogeneity_3_rand 5.272e-16; homogeneity_1e-3_rand 5.209e-16; oddness_rand 0; repeat_rand 0; additivity_fu 5.11e-16; homogeneity_3_fu 2.037e-15 | ok |
| T1 | 128 | C | none | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | E | none | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 4.16e-07; max_abs_over_maxref 5.955e-05; max_abs_over_field_max 6.442e-05; eps 4.916e-07; n_cells_above 24707 | ok |
| T1 | 128 | E | none | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | E | none | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 3.679e-16; homogeneity_3_rand 5.263e-16; homogeneity_1e-3_rand 5.202e-16; oddness_rand 0; repeat_rand 0; additivity_fu 5.084e-16; homogeneity_3_fu 1.965e-15 | ok |
| T1 | 128 | E | none | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |
| T1 | 128 | A | none | fd_vs_jvp_stable_tangent | stable_tangent | rel_l2 3.841e-07; max_abs_over_maxref 5.488e-05; max_abs_over_field_max 5.93e-05; eps 4.892e-07; n_cells_above 24302 | ok |
| T1 | 128 | A | none | lin_vs_jvp_stable_tangent | stable_tangent | rel_l2_fu 0; max_abs_over_maxref_fu 0; rel_l2_rand 0; max_abs_over_maxref_rand 0 | ok |
| T1 | 128 | A | none | jvp_linearity_stable_tangent | stable_tangent | additivity_rand 3.65e-16; homogeneity_3_rand 5.218e-16; homogeneity_1e-3_rand 5.16e-16; oddness_rand 0; repeat_rand 0; additivity_fu 5.025e-16; homogeneity_3_fu 1.897e-15 | ok |
| T1 | 128 | A | none | finite_stable_tangent | stable_tangent | all_finite yes; n_outputs_checked 11 | ok |

### (vii-b) M3, sets A/E/C: stock_jvp vs stable_tangent side by side

| state | N | set | lim | check | number | stock_jvp | stable_tangent | stock status | stable status |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 128 | A | off | fd_vs_jvp | rel_l2 | 3.181e-10 | 3.181e-10 | ok | ok |
| B1 | 128 | A | off | fd_vs_jvp | max_abs_over_field_max | 9.04e-10 | 9.04e-10 | ok | ok |
| B1 | 128 | A | off | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | A | off | jvp_linearity | additivity_rand | 0.008654 | 4.715e-16 | ok | ok |
| B1 | 128 | A | off | jvp_linearity | homogeneity_3_rand | 0.01207 | 6.574e-16 | ok | ok |
| B1 | 128 | A | off | jvp_linearity | homogeneity_1e-3_rand | 0.01207 | 6.435e-16 | ok | ok |
| B1 | 128 | A | off | jvp_linearity | additivity_fu | 0.005755 | 5.514e-16 | ok | ok |
| B1 | 128 | A | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | A | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | A | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | A | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B1 | 128 | A | on | fd_vs_jvp | rel_l2 | 3.181e-10 | 3.181e-10 | ok | ok |
| B1 | 128 | A | on | fd_vs_jvp | max_abs_over_field_max | 9.04e-10 | 9.04e-10 | ok | ok |
| B1 | 128 | A | on | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | A | on | jvp_linearity | additivity_rand | 0.008654 | 4.715e-16 | ok | ok |
| B1 | 128 | A | on | jvp_linearity | homogeneity_3_rand | 0.01207 | 6.574e-16 | ok | ok |
| B1 | 128 | A | on | jvp_linearity | homogeneity_1e-3_rand | 0.01207 | 6.435e-16 | ok | ok |
| B1 | 128 | A | on | jvp_linearity | additivity_fu | 0.005755 | 5.514e-16 | ok | ok |
| B1 | 128 | A | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | A | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | A | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | A | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | off | fd_vs_jvp | rel_l2 | 1.379e-09 | 1.379e-09 | ok | ok |
| B1 | 128 | C | off | fd_vs_jvp | max_abs_over_field_max | 3.833e-09 | 3.833e-09 | ok | ok |
| B1 | 128 | C | off | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | C | off | jvp_linearity | additivity_rand | 0.00862 | 4.7e-16 | ok | ok |
| B1 | 128 | C | off | jvp_linearity | homogeneity_3_rand | 0.01203 | 6.553e-16 | ok | ok |
| B1 | 128 | C | off | jvp_linearity | homogeneity_1e-3_rand | 0.01202 | 6.415e-16 | ok | ok |
| B1 | 128 | C | off | jvp_linearity | additivity_fu | 0.005439 | 4.738e-16 | ok | ok |
| B1 | 128 | C | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | C | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | on | fd_vs_jvp | rel_l2 | 1.379e-09 | 1.379e-09 | ok | ok |
| B1 | 128 | C | on | fd_vs_jvp | max_abs_over_field_max | 3.833e-09 | 3.833e-09 | ok | ok |
| B1 | 128 | C | on | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | C | on | jvp_linearity | additivity_rand | 0.00862 | 4.7e-16 | ok | ok |
| B1 | 128 | C | on | jvp_linearity | homogeneity_3_rand | 0.01203 | 6.553e-16 | ok | ok |
| B1 | 128 | C | on | jvp_linearity | homogeneity_1e-3_rand | 0.01202 | 6.415e-16 | ok | ok |
| B1 | 128 | C | on | jvp_linearity | additivity_fu | 0.005439 | 4.738e-16 | ok | ok |
| B1 | 128 | C | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | C | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | C | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | off | fd_vs_jvp | rel_l2 | 3.245e-10 | 3.245e-10 | ok | ok |
| B1 | 128 | E | off | fd_vs_jvp | max_abs_over_field_max | 6.679e-10 | 6.679e-10 | ok | ok |
| B1 | 128 | E | off | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | E | off | jvp_linearity | additivity_rand | 0.008654 | 4.715e-16 | ok | ok |
| B1 | 128 | E | off | jvp_linearity | homogeneity_3_rand | 0.01207 | 6.574e-16 | ok | ok |
| B1 | 128 | E | off | jvp_linearity | homogeneity_1e-3_rand | 0.01207 | 6.435e-16 | ok | ok |
| B1 | 128 | E | off | jvp_linearity | additivity_fu | 0.005756 | 4.967e-16 | ok | ok |
| B1 | 128 | E | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | E | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | on | fd_vs_jvp | rel_l2 | 3.245e-10 | 3.245e-10 | ok | ok |
| B1 | 128 | E | on | fd_vs_jvp | max_abs_over_field_max | 6.679e-10 | 6.679e-10 | ok | ok |
| B1 | 128 | E | on | finite | all_finite | yes | yes | ok | ok |
| B1 | 128 | E | on | jvp_linearity | additivity_rand | 0.008654 | 4.715e-16 | ok | ok |
| B1 | 128 | E | on | jvp_linearity | homogeneity_3_rand | 0.01207 | 6.574e-16 | ok | ok |
| B1 | 128 | E | on | jvp_linearity | homogeneity_1e-3_rand | 0.01207 | 6.435e-16 | ok | ok |
| B1 | 128 | E | on | jvp_linearity | additivity_fu | 0.005756 | 4.967e-16 | ok | ok |
| B1 | 128 | E | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B1 | 128 | E | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B1 | 128 | E | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | off | fd_vs_jvp | rel_l2 | 2.565e-10 | 2.565e-10 | ok | ok |
| B2 | 128 | A | off | fd_vs_jvp | max_abs_over_field_max | 5.451e-10 | 5.451e-10 | ok | ok |
| B2 | 128 | A | off | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | A | off | jvp_linearity | additivity_rand | 0.01019 | 9.637e-15 | ok | ok |
| B2 | 128 | A | off | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | A | off | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | A | off | jvp_linearity | additivity_fu | 0.008731 | 1.12e-14 | ok | ok |
| B2 | 128 | A | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | A | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | on | fd_vs_jvp | rel_l2 | 2.565e-10 | 2.565e-10 | ok | ok |
| B2 | 128 | A | on | fd_vs_jvp | max_abs_over_field_max | 5.451e-10 | 5.451e-10 | ok | ok |
| B2 | 128 | A | on | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | A | on | jvp_linearity | additivity_rand | 0.01019 | 9.637e-15 | ok | ok |
| B2 | 128 | A | on | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | A | on | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | A | on | jvp_linearity | additivity_fu | 0.008731 | 1.12e-14 | ok | ok |
| B2 | 128 | A | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | A | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | A | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | off | fd_vs_jvp | rel_l2 | 2.615e-10 | 2.615e-10 | ok | ok |
| B2 | 128 | C | off | fd_vs_jvp | max_abs_over_field_max | 5.677e-10 | 5.677e-10 | ok | ok |
| B2 | 128 | C | off | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | C | off | jvp_linearity | additivity_rand | 0.01019 | 9.636e-15 | ok | ok |
| B2 | 128 | C | off | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | C | off | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | C | off | jvp_linearity | additivity_fu | 0.008975 | 1.042e-14 | ok | ok |
| B2 | 128 | C | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | C | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | on | fd_vs_jvp | rel_l2 | 2.615e-10 | 2.615e-10 | ok | ok |
| B2 | 128 | C | on | fd_vs_jvp | max_abs_over_field_max | 5.677e-10 | 5.677e-10 | ok | ok |
| B2 | 128 | C | on | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | C | on | jvp_linearity | additivity_rand | 0.01019 | 9.636e-15 | ok | ok |
| B2 | 128 | C | on | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | C | on | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | C | on | jvp_linearity | additivity_fu | 0.008975 | 1.042e-14 | ok | ok |
| B2 | 128 | C | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | C | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | C | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | off | fd_vs_jvp | rel_l2 | 2.659e-10 | 2.659e-10 | ok | ok |
| B2 | 128 | E | off | fd_vs_jvp | max_abs_over_field_max | 5.377e-10 | 5.377e-10 | ok | ok |
| B2 | 128 | E | off | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | E | off | jvp_linearity | additivity_rand | 0.01019 | 9.637e-15 | ok | ok |
| B2 | 128 | E | off | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | E | off | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | E | off | jvp_linearity | additivity_fu | 0.008976 | 1.03e-14 | ok | ok |
| B2 | 128 | E | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | E | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | on | fd_vs_jvp | rel_l2 | 2.659e-10 | 2.659e-10 | ok | ok |
| B2 | 128 | E | on | fd_vs_jvp | max_abs_over_field_max | 5.377e-10 | 5.377e-10 | ok | ok |
| B2 | 128 | E | on | finite | all_finite | yes | yes | ok | ok |
| B2 | 128 | E | on | jvp_linearity | additivity_rand | 0.01019 | 9.637e-15 | ok | ok |
| B2 | 128 | E | on | jvp_linearity | homogeneity_3_rand | 0.01458 | 1.47e-14 | ok | ok |
| B2 | 128 | E | on | jvp_linearity | homogeneity_1e-3_rand | 0.01452 | 1.293e-14 | ok | ok |
| B2 | 128 | E | on | jvp_linearity | additivity_fu | 0.008976 | 1.03e-14 | ok | ok |
| B2 | 128 | E | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| B2 | 128 | E | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| B2 | 128 | E | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | off | fd_vs_jvp | rel_l2 | 5.368e-10 | 5.368e-10 | ok | ok |
| H1 | 128 | A | off | fd_vs_jvp | max_abs_over_field_max | 6.457e-09 | 6.457e-09 | ok | ok |
| H1 | 128 | A | off | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | A | off | jvp_linearity | additivity_rand | 0.01436 | 2.757e-14 | ok | ok |
| H1 | 128 | A | off | jvp_linearity | homogeneity_3_rand | 0.02054 | 4.835e-14 | ok | ok |
| H1 | 128 | A | off | jvp_linearity | homogeneity_1e-3_rand | 0.02054 | 4.491e-14 | ok | ok |
| H1 | 128 | A | off | jvp_linearity | additivity_fu | 0.01196 | 2.617e-14 | ok | ok |
| H1 | 128 | A | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | A | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | on | fd_vs_jvp | rel_l2 | 5.368e-10 | 5.368e-10 | ok | ok |
| H1 | 128 | A | on | fd_vs_jvp | max_abs_over_field_max | 6.457e-09 | 6.457e-09 | ok | ok |
| H1 | 128 | A | on | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | A | on | jvp_linearity | additivity_rand | 0.01436 | 2.757e-14 | ok | ok |
| H1 | 128 | A | on | jvp_linearity | homogeneity_3_rand | 0.02054 | 4.835e-14 | ok | ok |
| H1 | 128 | A | on | jvp_linearity | homogeneity_1e-3_rand | 0.02054 | 4.491e-14 | ok | ok |
| H1 | 128 | A | on | jvp_linearity | additivity_fu | 0.01196 | 2.617e-14 | ok | ok |
| H1 | 128 | A | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | A | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | A | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | off | fd_vs_jvp | rel_l2 | 3.764e-09 | 3.764e-09 | ok | ok |
| H1 | 128 | C | off | fd_vs_jvp | max_abs_over_field_max | 2.182e-07 | 2.182e-07 | ok | ok |
| H1 | 128 | C | off | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | C | off | jvp_linearity | additivity_rand | 0.002888 | 5.553e-15 | ok | ok |
| H1 | 128 | C | off | jvp_linearity | homogeneity_3_rand | 0.004159 | 9.803e-15 | ok | ok |
| H1 | 128 | C | off | jvp_linearity | homogeneity_1e-3_rand | 0.004159 | 9.106e-15 | ok | ok |
| H1 | 128 | C | off | jvp_linearity | additivity_fu | 0.002565 | 5.514e-15 | ok | ok |
| H1 | 128 | C | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | C | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | on | fd_vs_jvp | rel_l2 | 3.764e-09 | 3.764e-09 | ok | ok |
| H1 | 128 | C | on | fd_vs_jvp | max_abs_over_field_max | 2.182e-07 | 2.182e-07 | ok | ok |
| H1 | 128 | C | on | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | C | on | jvp_linearity | additivity_rand | 0.002888 | 5.553e-15 | ok | ok |
| H1 | 128 | C | on | jvp_linearity | homogeneity_3_rand | 0.004159 | 9.803e-15 | ok | ok |
| H1 | 128 | C | on | jvp_linearity | homogeneity_1e-3_rand | 0.004159 | 9.106e-15 | ok | ok |
| H1 | 128 | C | on | jvp_linearity | additivity_fu | 0.002565 | 5.514e-15 | ok | ok |
| H1 | 128 | C | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | C | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | C | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | off | fd_vs_jvp | rel_l2 | 5.417e-10 | 5.417e-10 | ok | ok |
| H1 | 128 | E | off | fd_vs_jvp | max_abs_over_field_max | 6.349e-09 | 6.349e-09 | ok | ok |
| H1 | 128 | E | off | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | E | off | jvp_linearity | additivity_rand | 0.01436 | 2.757e-14 | ok | ok |
| H1 | 128 | E | off | jvp_linearity | homogeneity_3_rand | 0.02054 | 4.835e-14 | ok | ok |
| H1 | 128 | E | off | jvp_linearity | homogeneity_1e-3_rand | 0.02054 | 4.491e-14 | ok | ok |
| H1 | 128 | E | off | jvp_linearity | additivity_fu | 0.01239 | 2.687e-14 | ok | ok |
| H1 | 128 | E | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | E | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | on | fd_vs_jvp | rel_l2 | 5.417e-10 | 5.417e-10 | ok | ok |
| H1 | 128 | E | on | fd_vs_jvp | max_abs_over_field_max | 6.349e-09 | 6.349e-09 | ok | ok |
| H1 | 128 | E | on | finite | all_finite | yes | yes | ok | ok |
| H1 | 128 | E | on | jvp_linearity | additivity_rand | 0.01436 | 2.757e-14 | ok | ok |
| H1 | 128 | E | on | jvp_linearity | homogeneity_3_rand | 0.02054 | 4.835e-14 | ok | ok |
| H1 | 128 | E | on | jvp_linearity | homogeneity_1e-3_rand | 0.02054 | 4.491e-14 | ok | ok |
| H1 | 128 | E | on | jvp_linearity | additivity_fu | 0.01239 | 2.687e-14 | ok | ok |
| H1 | 128 | E | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H1 | 128 | E | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H1 | 128 | E | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | off | fd_vs_jvp | rel_l2 | 4.269e-10 | 4.269e-10 | ok | ok |
| H2 | 128 | A | off | fd_vs_jvp | max_abs_over_field_max | 1.003e-09 | 1.003e-09 | ok | ok |
| H2 | 128 | A | off | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | A | off | jvp_linearity | additivity_rand | 0.01483 | 2.716e-14 | ok | ok |
| H2 | 128 | A | off | jvp_linearity | homogeneity_3_rand | 0.02113 | 3.613e-14 | ok | ok |
| H2 | 128 | A | off | jvp_linearity | homogeneity_1e-3_rand | 0.02111 | 3.358e-14 | ok | ok |
| H2 | 128 | A | off | jvp_linearity | additivity_fu | 0.009492 | 3.732e-14 | ok | ok |
| H2 | 128 | A | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | A | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | on | fd_vs_jvp | rel_l2 | 4.269e-10 | 4.269e-10 | ok | ok |
| H2 | 128 | A | on | fd_vs_jvp | max_abs_over_field_max | 1.003e-09 | 1.003e-09 | ok | ok |
| H2 | 128 | A | on | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | A | on | jvp_linearity | additivity_rand | 0.01483 | 2.716e-14 | ok | ok |
| H2 | 128 | A | on | jvp_linearity | homogeneity_3_rand | 0.02113 | 3.613e-14 | ok | ok |
| H2 | 128 | A | on | jvp_linearity | homogeneity_1e-3_rand | 0.02111 | 3.358e-14 | ok | ok |
| H2 | 128 | A | on | jvp_linearity | additivity_fu | 0.009492 | 3.732e-14 | ok | ok |
| H2 | 128 | A | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | A | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | A | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | off | fd_vs_jvp | rel_l2 | 2.864e-09 | 2.864e-09 | ok | ok |
| H2 | 128 | C | off | fd_vs_jvp | max_abs_over_field_max | 9.446e-08 | 9.446e-08 | ok | ok |
| H2 | 128 | C | off | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | C | off | jvp_linearity | additivity_rand | 0.006698 | 1.228e-14 | ok | ok |
| H2 | 128 | C | off | jvp_linearity | homogeneity_3_rand | 0.00962 | 1.647e-14 | ok | ok |
| H2 | 128 | C | off | jvp_linearity | homogeneity_1e-3_rand | 0.009607 | 1.531e-14 | ok | ok |
| H2 | 128 | C | off | jvp_linearity | additivity_fu | 0.00494 | 1.635e-14 | ok | ok |
| H2 | 128 | C | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | C | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | on | fd_vs_jvp | rel_l2 | 2.864e-09 | 2.864e-09 | ok | ok |
| H2 | 128 | C | on | fd_vs_jvp | max_abs_over_field_max | 9.446e-08 | 9.446e-08 | ok | ok |
| H2 | 128 | C | on | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | C | on | jvp_linearity | additivity_rand | 0.006698 | 1.228e-14 | ok | ok |
| H2 | 128 | C | on | jvp_linearity | homogeneity_3_rand | 0.00962 | 1.647e-14 | ok | ok |
| H2 | 128 | C | on | jvp_linearity | homogeneity_1e-3_rand | 0.009607 | 1.531e-14 | ok | ok |
| H2 | 128 | C | on | jvp_linearity | additivity_fu | 0.00494 | 1.635e-14 | ok | ok |
| H2 | 128 | C | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | C | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | C | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | off | fd_vs_jvp | rel_l2 | 4.157e-10 | 4.157e-10 | ok | ok |
| H2 | 128 | E | off | fd_vs_jvp | max_abs_over_field_max | 7.504e-10 | 7.504e-10 | ok | ok |
| H2 | 128 | E | off | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | E | off | jvp_linearity | additivity_rand | 0.01483 | 2.716e-14 | ok | ok |
| H2 | 128 | E | off | jvp_linearity | homogeneity_3_rand | 0.02113 | 3.613e-14 | ok | ok |
| H2 | 128 | E | off | jvp_linearity | homogeneity_1e-3_rand | 0.02111 | 3.358e-14 | ok | ok |
| H2 | 128 | E | off | jvp_linearity | additivity_fu | 0.009492 | 3.523e-14 | ok | ok |
| H2 | 128 | E | off | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | off | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | off | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | E | off | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | on | fd_vs_jvp | rel_l2 | 4.157e-10 | 4.157e-10 | ok | ok |
| H2 | 128 | E | on | fd_vs_jvp | max_abs_over_field_max | 7.504e-10 | 7.504e-10 | ok | ok |
| H2 | 128 | E | on | finite | all_finite | yes | yes | ok | ok |
| H2 | 128 | E | on | jvp_linearity | additivity_rand | 0.01483 | 2.716e-14 | ok | ok |
| H2 | 128 | E | on | jvp_linearity | homogeneity_3_rand | 0.02113 | 3.613e-14 | ok | ok |
| H2 | 128 | E | on | jvp_linearity | homogeneity_1e-3_rand | 0.02111 | 3.358e-14 | ok | ok |
| H2 | 128 | E | on | jvp_linearity | additivity_fu | 0.009492 | 3.523e-14 | ok | ok |
| H2 | 128 | E | on | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | on | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| H2 | 128 | E | on | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| H2 | 128 | E | on | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| T1 | 128 | A | none | fd_vs_jvp | rel_l2 | 3.841e-07 | 3.841e-07 | ok | ok |
| T1 | 128 | A | none | fd_vs_jvp | max_abs_over_field_max | 5.93e-05 | 5.93e-05 | ok | ok |
| T1 | 128 | A | none | finite | all_finite | yes | yes | ok | ok |
| T1 | 128 | A | none | jvp_linearity | additivity_rand | 8.057e-12 | 3.65e-16 | ok | ok |
| T1 | 128 | A | none | jvp_linearity | homogeneity_3_rand | 1.162e-11 | 5.218e-16 | ok | ok |
| T1 | 128 | A | none | jvp_linearity | homogeneity_1e-3_rand | 1.272e-11 | 5.16e-16 | ok | ok |
| T1 | 128 | A | none | jvp_linearity | additivity_fu | 9.295e-12 | 5.025e-16 | ok | ok |
| T1 | 128 | A | none | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| T1 | 128 | A | none | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| T1 | 128 | A | none | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| T1 | 128 | A | none | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| T1 | 128 | C | none | fd_vs_jvp | rel_l2 | 3.693e-07 | 3.693e-07 | ok | ok |
| T1 | 128 | C | none | fd_vs_jvp | max_abs_over_field_max | 5.686e-05 | 5.686e-05 | ok | ok |
| T1 | 128 | C | none | finite | all_finite | yes | yes | ok | ok |
| T1 | 128 | C | none | jvp_linearity | additivity_rand | 7.671e-12 | 3.684e-16 | ok | ok |
| T1 | 128 | C | none | jvp_linearity | homogeneity_3_rand | 1.107e-11 | 5.272e-16 | ok | ok |
| T1 | 128 | C | none | jvp_linearity | homogeneity_1e-3_rand | 1.211e-11 | 5.209e-16 | ok | ok |
| T1 | 128 | C | none | jvp_linearity | additivity_fu | 9.872e-12 | 5.11e-16 | ok | ok |
| T1 | 128 | C | none | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| T1 | 128 | C | none | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| T1 | 128 | C | none | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| T1 | 128 | C | none | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |
| T1 | 128 | E | none | fd_vs_jvp | rel_l2 | 4.16e-07 | 4.16e-07 | ok | ok |
| T1 | 128 | E | none | fd_vs_jvp | max_abs_over_field_max | 6.442e-05 | 6.442e-05 | ok | ok |
| T1 | 128 | E | none | finite | all_finite | yes | yes | ok | ok |
| T1 | 128 | E | none | jvp_linearity | additivity_rand | 8.026e-12 | 3.679e-16 | ok | ok |
| T1 | 128 | E | none | jvp_linearity | homogeneity_3_rand | 1.158e-11 | 5.263e-16 | ok | ok |
| T1 | 128 | E | none | jvp_linearity | homogeneity_1e-3_rand | 1.267e-11 | 5.202e-16 | ok | ok |
| T1 | 128 | E | none | jvp_linearity | additivity_fu | 9.424e-12 | 5.084e-16 | ok | ok |
| T1 | 128 | E | none | jvp_linearity | oddness_rand | 0 | 0 | ok | ok |
| T1 | 128 | E | none | jvp_linearity | repeat_rand | 0 | 0 | ok | ok |
| T1 | 128 | E | none | lin_vs_jvp | rel_l2_fu | 0 | 0 | ok | ok |
| T1 | 128 | E | none | lin_vs_jvp | rel_l2_rand | 0 | 0 | ok | ok |

fd_vs_jvp: central FD with eps = 1e-6 ||u||_inf/||v||_inf, v = f(u); reference jax.jvp; max_abs_over_maxref normalised by the max over all 5 fields, max_abs_over_field_max per field (top-20 cells with (i,j,k) and radius in checks.json). Additivity: heater excluded from f(C) (decision 5); rel_l2_heater_minus_S = f(C with heater) - S vs f(E) + f(G).

f(u) on set C (lane limiters, lane heater) vs the state builder's f_C_lane.npy:

| entry | rel l2 | status |
|---|---|---|
| M1/B1/128/C/on/f/- | 0 | ok |
| M1/B2/128/C/on/f/- | 0 | ok |
| M1/H1/128/C/on/f/- | 0 | ok |
| M1/H2/128/C/on/f/- | 0 | ok |
| M1/T1/128/C/none/f/- | 0 | ok |

GMRES (own, MGS) vs jax.scipy.sparse.linalg.gmres:

| entry | rel l2 diff of solutions | jax.scipy true residual | status |
|---|---|---|---|
| M5/H1/64/G/on/a_hf_validate_jax_scipy/1 | 1.681e-13 | 2.045e-14 | ok |

## Finding: WENO5-Z tangent cancellation

Source: `diag/tangent/FINDING.md` (sub-agent 3 diagnosis; text verbatim, headings demoted).


Diagnosis 2026-09-25 (sub-agent 3; CPU jobs at 64^3; outputs in this folder: maps_*.json, stages_*.json,
jaxpr_*.json/.txt, remedy_*_cpu.json, modules_H1.json; code: code/diag_tangent.py, code/diag_linearity.py).
Coordinator decision 2026-09-26: the stable-tangent JVP is the default for every Jacobian-based measurement;
the stock rows stay as the comparison variant (jvp_rule = stock_jvp).

### Symptom
First seen as M6 am4 random-RHS GMRES (dev job 23959660, H1_64): Givens estimate 1e-13, true residual
8.7e-5 .. 1.8e-3. Direct check (diag job 23961685): for sets A, E, C the JVP J v (jax.jvp and jax.linearize
identical, rel 0.0) violates linearity.

add = ||J(v1+v2) - Jv1 - Jv2|| / (||Jv1|| + ||Jv2||);  hom(a) = ||J(a v)/a - Jv|| / ||Jv||

| state | sets | add (random v) | hom, a in 1e-6..1e2 | hom along f(u)/||f(u)|| |
|---|---|---|---|---|
| H1_64 | A, E (limiters on/off identical) | 1.4e-2 | 2.0e-2 | 4e-15 .. 1.6e-14 |
| H1_64 | C | 6.2e-3 | 8.7e-3 | 4e-15 |
| B1_64 | A, E, C | 7.7e-3 | 1.0e-2 .. 1.1e-2 | 1.2e-15 .. 2.1e-15 |
| T1_64 (no limiters) | A, E, C | 1.2e-12 .. 1.3e-12 | 1.7e-12 .. 2.3e-12 | 2e-14 .. 4e-14 |
| H1_64, B1_64 | G, V | 1.3e-16 .. 1.7e-16 | 1.9e-16 .. 2.5e-16 | - |

J(-v) = -Jv exactly; repeated evaluation bitwise; defect independent of a.
Defect cells (|defect| > 1e-6 max): H1 52,830 (limiters on) / 59,020 (off) = 20-23% of cells, radius from the
box centre 0.489 / 0.543 / 0.592 (min/median/max); B1 15,781 (6%), r = 0.185 / 0.243 / 0.290.
Stencil flatness there (median neighbour difference / field max): H1 rho 3e-12, E 1.7e-13; B1 rho 2e-14,
E 1e-15; elsewhere (H1) rho 6.7e-3.  v restricted to the defect region D (core dilated by 4) vs the rest:
H1 A 1.5e-2 vs 2.7e-11; B1 A 1.3e-2 vs 2.6e-16.

### Localization (each stage's own JVP, fed the true tangents; additivity defect, H1 A limiters on)
| stage | add |
|---|---|
| conservatives -> primitives | 6e-17 |
| halo update | 4e-17 |
| characteristic transform | 1.5e-16 |
| **WENO5-Z reconstruction** | **1.64e-2** (B1 9.5e-3; T1 1.1e-11) |
| characteristics -> physical | 1.2e-16 |
| interpolation limiter | 3.6e-17 |
| HLLC + Einfeldt signal speeds | 2.1e-16 |
| NASA flux limiter | 3.7e-17 |

JAX-Fluids 819edcd (read-only clone diag/jaxfluids_819edcd): no custom_jvp / custom_vjp / stop_gradient on the
flux path; jaxpr of jax.jvp(f) (set A): 0 custom calls, 0 cond, 0 while.  Tangent-dependency walk of the
linearized jaxpr: no product of two tangents, no tangent denominator, no predicate on a tangent, no nonlinear
primitive on a tangent.  E1's jet patches (e1_ad) are not loaded in the E2 process.
WENO5-Z form: beta_k (Jiang-Shu), tau = |beta_0 - beta_2|, alpha_k = d_k (1 + tau/(beta_k + eps)),
eps = 1e-30 (double precision), omega_k = alpha_k / sum alpha.

### Exact-arithmetic evidence (top-6 defect cells per state; fractions.Fraction evaluation of the same float
formula at the same inputs)
- stencil spread 1e-15 .. 3e-11 on values ~0.4; beta_k in [0, 1e-21], comparable to eps;
- max |d omega_k| 3e9 .. 1.9e14 against output tangents 0.1 .. 3.6 (ratio 2e10 .. 4.8e14; T1 3e3 .. 8e5);
- exact arithmetic: additivity defect 0; float64 stock formula: 2e-2 .. 0.56; error vs exact 2e-2 .. 0.36.
Mechanism: the stock tangent forms sum_k d omega_k p_k with sum_k d omega_k = 0 exactly; |d omega| ~ 1e14
times p ~ 0.4 leaves an O(1) rounding residue that depends on the rounding of each evaluation, hence the
additivity/homogeneity failures with exact oddness and bitwise repeats.

### Remedy adopted: stable-tangent WENO5-Z (code/e2_weno_tangent.py; flag build_residual(stable_tangent=True))
jax.custom_jvp on the residual's own WENO5Z instance (JAX-Fluids not modified); the primal calls the original
method unchanged; the tangent uses d omega_k = (d alpha_k - omega_k dS)/S and
dout = d omega_0 (p_0 - p_1) + d omega_2 (p_2 - p_1) + sum_k omega_k dp_k with p_0 - p_1 = (u_0 - u_3)/3 - (u_1 - u_2),
p_2 - p_1 = (u_1 - u_4)/6 - (u_2 - u_3)/2 taken from the stencil.
Diagnosis numbers (CPU): primal bitwise equal in all 10 set x limiter configurations; linearity H1 add 3.1e-14 (A)
/ 1.4e-14 (C), hom 4e-14 .. 5e-14; B1 add 1.7e-15; T1 3.6e-16.  Stable vs stock: outside D 2.8e-16 .. 5.3e-11
(random v), along f(u) 1.6e-15 .. 3.3e-14 everywhere, inside D 1.9e-2 .. 2.4e-2 (the stock error).
Per defect cell vs exact: stock 5e-2 .. 0.36 -> stable 5e-6 .. 3.5e-2.
Production gate: M0 pre-flight (code/m_stable.py; results/checks.json).

Alternatives measured: central FD J v (random v) 0.41 .. 0.63 rel-l2 vs the stable JVP at c = 1e-4 .. 1e-10
(FD additivity 0.11); along f(u) 1.6e-9 .. 5.4e-8.  Complex step not applicable (abs, sign, max, min, select_n in
the primal; float64 fixed by JAX-Fluids).

### Residual floor (caveat)
In near-flat stencils the derivative itself is determined only to 2e-10 .. 3.8e-2 per cell: the exact
derivatives of two algebraically equal float forms of WENO-Z differ by that much there (float coefficients
1/3, 7/6, ... do not sum exactly; rounding of the primal intermediates adds more).  The stable form fixes the
linearity of the JVP; it does not remove this intrinsic ill-definition of WENO-Z's derivative at flat states.

### M0 pre-flight of the stable-tangent JVP (checks.json M0_preflight)

Gate: primal bitwise; stable linearity <= 1e-12; agreement with stock <= 1e-10 outside the flat core dilated by 8 cells (coordinator ruling 2026-09-26: within 4-8 cells the stock JVP is itself non-linear, column 'stock add. outside D'). Columns dil k = rel diff (random v) outside the core dilated by k cells.

| state | N | set_lim | primal bitwise | max linearity defect (stable) | gate: max rel diff outside D (dil 8) | dil 0 | dil 2 | dil 4 | dil 8 | dil 12 | stock add. outside D | rel diff inside D (random v) | #flat core cells | #cells in D (dil 8) | stock additivity (random) | stable additivity (random) | linearize vs jvp route (random v) | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 64 | A_on | yes | 4.795e-15 | 6.359e-15 | 5.936e-05 | 1.407e-09 | 1.008e-12 | 2.153e-16 | 0 | 3.762e-16 | 0.01941 | 15819 | 56140 | 0.008343 | 2.477e-15 | 0 | yes |
| B1 | 64 | A_off | yes | 4.795e-15 | 6.359e-15 | 5.936e-05 | 1.407e-09 | 1.008e-12 | 2.153e-16 | 0 | 3.762e-16 | 0.01941 | 15819 | 56140 | 0.008343 | 2.477e-15 | 0 | yes |
| B1 | 64 | E_on | yes | 4.795e-15 | 5.517e-15 | 5.936e-05 | 1.407e-09 | 1.008e-12 | 2.153e-16 | 0 | 3.762e-16 | 0.01941 | 15819 | 56140 | 0.008343 | 2.477e-15 | 0 | yes |
| B1 | 64 | E_off | yes | 4.795e-15 | 5.517e-15 | 5.936e-05 | 1.407e-09 | 1.008e-12 | 2.153e-16 | 0 | 3.762e-16 | 0.01941 | 15819 | 56140 | 0.008343 | 2.477e-15 | 0 | yes |
| B1 | 64 | C_on | yes | 4.79e-15 | 4.072e-15 | 5.93e-05 | 1.406e-09 | 1.007e-12 | 2.151e-16 | 0 | 3.761e-16 | 0.01939 | 15819 | 56140 | 0.008335 | 2.475e-15 | 0 | yes |
| B1 | 64 | C_off | yes | 4.79e-15 | 4.072e-15 | 5.93e-05 | 1.406e-09 | 1.007e-12 | 2.151e-16 | 0 | 3.761e-16 | 0.01939 | 15819 | 56140 | 0.008335 | 2.475e-15 | 0 | yes |
| B1 | 64 | ALL |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | yes (tol lin 1e-12, agree 1e-10) |
| H1 | 64 | A_on | yes | 6.729e-14 | 2.982e-12 | 0.0001828 | 9.876e-09 | 2.699e-10 | 2.982e-12 | 1.286e-13 | 2.925e-12 | 0.02556 | 52846 | 153497 | 0.01613 | 4.779e-14 | 0 | yes |
| H1 | 64 | A_off | yes | 6.729e-14 | 2.982e-12 | 0.0001828 | 9.876e-09 | 2.699e-10 | 2.982e-12 | 1.286e-13 | 2.925e-12 | 0.02556 | 52846 | 153497 | 0.01613 | 4.779e-14 | 0 | yes |
| H1 | 64 | E_on | yes | 6.729e-14 | 2.982e-12 | 0.0001828 | 9.876e-09 | 2.699e-10 | 2.982e-12 | 1.286e-13 | 2.925e-12 | 0.02556 | 52846 | 153497 | 0.01613 | 4.779e-14 | 0 | yes |
| H1 | 64 | E_off | yes | 6.729e-14 | 2.982e-12 | 0.0001828 | 9.876e-09 | 2.699e-10 | 2.982e-12 | 1.286e-13 | 2.925e-12 | 0.02556 | 52846 | 153497 | 0.01613 | 4.779e-14 | 0 | yes |
| H1 | 64 | C_on | yes | 2.947e-14 | 3.917e-13 | 6.71e-05 | 2.894e-09 | 5.7e-11 | 3.917e-13 | 1.167e-14 | 3.812e-13 | 0.02556 | 52846 | 153497 | 0.006981 | 2.069e-14 | 0 | yes |
| H1 | 64 | C_off | yes | 2.947e-14 | 3.917e-13 | 6.71e-05 | 2.894e-09 | 5.7e-11 | 3.917e-13 | 1.167e-14 | 3.812e-13 | 0.02556 | 52846 | 153497 | 0.006981 | 2.069e-14 | 0 | yes |
| H1 | 64 | ALL |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | yes (tol lin 1e-12, agree 1e-10) |

### Route comparison: forced jvp route vs production linearize route (stable tangent, 64^3)

M4bJ/M4cJ/M6J rows (variants *_jvproute_stable_tangent, operator_mode jvp_forced) against the production rows of the same state/grid (operator_mode as recorded). Same start vectors / RHS seeds. This bounds the effect of the route choice, including the jvp fallback, which at 128^3 occurs only in M4 Arnoldi (operator_mode jvp_fallback_arnoldi_oom: 16 of 25 rows); all 120 M5 rows, all 80 M6 rows and all 6 M7 rows (operator_mode linearize_jit) at 128^3 used the linearize route.

| state | operator | Arnoldi k | top Ritz Re (linearize) | top Ritz Re (jvp) | max rel dist top-10 | median rel dist top-10 | operator_mode lin / jvp |
|---|---|---|---|---|---|---|---|
| H1 | J_E | 40 | -165.8 | -165.8 | 7.684e-15 | 3.344e-15 | linearize / jvp_forced |
| H1 | J_E | 60 | -165.8 | -165.8 | 8.641e-15 | 2.528e-15 | linearize / jvp_forced |
| H1 | J_C | 40 | -9.389e+04 | -9.389e+04 | 0 | 0 | linearize / jvp_forced |
| H1 | J_C | 60 | -9.389e+04 | -9.389e+04 | 0 | 0 | linearize / jvp_forced |
| B1 | J_E | 40 | -199.7 | -199.7 | 2.01e-15 | 1.368e-15 | linearize / jvp_forced |
| B1 | J_E | 60 | -199 | -199 | 6.204e-15 | 2.49e-15 | linearize / jvp_forced |
| B1 | J_C | 40 | -3315 | -3315 | 8.062e-11 | 2.813e-12 | linearize / jvp_forced |
| B1 | J_C | 60 | -3315 | -3315 | 0.005217 | 1.482e-10 | linearize / jvp_forced |

| state | operator_rhs | h mult | its 1e-6/8/10/12 (linearize) | its (jvp) | true residual (linearize) | true residual (jvp) |
|---|---|---|---|---|---|---|
| H1 | am4_hf | 1 | 2/3/3/4 | 2/3/3/4 | 4.066e-16 | 4.115e-16 |
| H1 | am4_hf | 5 | 2/3/4/4 | 2/3/4/4 | 1.978e-13 | 1.978e-13 |
| H1 | am4_hf | 20 | 3/4/4/8 | 3/4/4/8 | 5.097e-13 | 5.097e-13 |
| H1 | am4_rand | 1 | 5/7/9/11 | 5/7/9/11 | 1.131e-13 | 1.131e-13 |
| H1 | am4_rand | 5 | 10/13/16/19 | 10/13/16/19 | 7.906e-13 | 7.906e-13 |
| H1 | am4_rand | 20 | 18/24/30/37 | 18/24/30/37 | 7.472e-13 | 7.472e-13 |
| H1 | bdf4_hf | 1 | 2/3/3/4 | 2/3/3/4 | 8.613e-16 | 8.643e-16 |
| H1 | bdf4_hf | 5 | 2/3/4/4 | 2/3/4/4 | 5.307e-13 | 5.307e-13 |
| H1 | bdf4_hf | 20 | 3/4/5/9 | 3/4/5/9 | 9.968e-13 | 9.968e-13 |
| H1 | bdf4_rand | 1 | 6/8/10/12 | 6/8/10/12 | 1.068e-13 | 1.068e-13 |
| H1 | bdf4_rand | 5 | 11/14/18/21 | 11/14/18/21 | 9.404e-13 | 9.404e-13 |
| H1 | bdf4_rand | 20 | 20/27/35/42 | 20/27/35/42 | 6.382e-13 | 6.382e-13 |
| B1 | am4_hf | 1 | 4/5/7/9 | 4/5/7/9 | 1.415e-13 | 1.415e-13 |
| B1 | am4_hf | 5 | 7/10/13/16 | 7/10/13/16 | 2.263e-13 | 2.263e-13 |
| B1 | am4_hf | 20 | 15/20/25/30 | 15/20/25/30 | 4.737e-13 | 4.737e-13 |
| B1 | am4_rand | 1 | 5/7/9/11 | 5/7/9/11 | 1.264e-13 | 1.264e-13 |
| B1 | am4_rand | 5 | 10/13/16/20 | 10/13/16/20 | 2.948e-13 | 2.948e-13 |
| B1 | am4_rand | 20 | 20/26/33/40 | 20/26/33/40 | 8.406e-13 | 8.406e-13 |
| B1 | bdf4_hf | 1 | 4/6/8/10 | 4/6/8/10 | 7.129e-14 | 7.13e-14 |
| B1 | bdf4_hf | 5 | 8/11/15/18 | 8/11/15/18 | 2.28e-13 | 2.28e-13 |
| B1 | bdf4_hf | 20 | 18/23/29/36 | 18/23/29/36 | 4.94e-13 | 4.94e-13 |
| B1 | bdf4_rand | 1 | 6/8/10/12 | 6/8/10/12 | 1.139e-13 | 1.139e-13 |
| B1 | bdf4_rand | 5 | 11/15/18/22 | 11/15/18/22 | 5.006e-13 | 5.006e-13 |
| B1 | bdf4_rand | 20 | 22/30/39/47 | 22/30/39/47 | 5.766e-13 | 5.766e-13 |

## (viii) Entries not finished or not ok

Pending (not recorded) per measurement: none

| entry | status |
|---|---|
| M5/B2/128/G/on/c_rand/20 | not_converged |
| M7/H1/128/G/on/newton/1 | not_converged |

## (ix) Deviations from the instructions

Supervisor list (maintained in report/E2_deviations.md; included verbatim by e2_report.py).

1. Wrapper-vs-stepper check, 5 of 90 state entries (H1_128 G and V, B1_64 V, B1_128 V, T1_128 G): rel-l2 1.11e-11 .. 7.71e-11 at the stepper dt, above the 1e-11 threshold; every cell within 1 ulp of fl(u + dt f); T1_128 G measured 7.22e-11 vs the state-rounding floor 7.29e-11 (diag job 23960119). Passed on the re-check with the stepper dt and f's dt both x1000 (1.2e-14 .. 9.5e-13; jobs 23963522, 23963523). Coordinator accepted this pass basis.
2. XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 in every job script (default 0.75 of the 46 GB L40S made linearize(C) + apply OOM at 128^3; dev jobs 23960229 / 23961914).
3. Set C linearization at 128^3 can exceed the L40S together with the Krylov basis; M4-M7 can fall back to jax.jvp (the spec's M2 fallback); every row records operator_mode (linearize | linearize_jit | jvp_fallback | jvp_fallback_arnoldi_oom | jvp_forced; in results.json extra, not a results.csv column). Recorded at 128^3 (production rows): M4 9 linearize + 16 jvp_fallback_arnoldi_oom (the Arnoldi J_E/J_C k40/k60 rows, item 4); M5 120 of 120 linearize; M6 80 of 80 linearize; M7 6 of 6 linearize_jit; jvp_fallback (linearization OOM) 0 rows.
4. M4b/M4c at 128^3: the first runs OOMed in the Arnoldi re-orthogonalisation Gram (linearization residuals + 61-vector basis + a 4.78 GiB copy); rerun with the jvp route on Arnoldi OOM (operator_mode jvp_fallback_arnoldi_oom). The 56 + 7 OOM entry files are kept in results/superseded/ (moved, not deleted; README.txt there).
5. M3 at 128^3: 24 entries (lin_vs_jvp, jvp_linearity; sets C/E/A, limiters on; H1, H2, B1, B2) first OOMed because the M3 process still held arrays during linearize; m_time.py fixed (dev job 23986703), entries rerun under the same ids; originals in results/superseded/.
6. Added check: M3 "jvp_linearity" for every set (additivity, homogeneity, oddness, repeatability of the JVP in the tangent) -- the coordinator's L003 stop on the tangent nonlinearity.
7. Stable-tangent WENO5-Z JVP (coordinator decision + user approval, 2026-09-26): default for M4b, M4c, M6 and for added M2/M3 rows of sets A/E/C (variants *_stable_tangent, jvp_rule stable_tangent). The stock rows are the comparison variant (jvp_rule stock_jvp). The primal f is bitwise unchanged; M1 is unaffected. Root cause and evidence: section "Finding" and diag/tangent/FINDING.md.
8. M0 pre-flight gate region: flat core dilated by 8 cells instead of the 4 cells of the diagnosis (the stock JVP is itself non-linear at 1.8e-10 within 4-8 cells of the flat cells); tolerance unchanged (1e-10). Accepted by the coordinator; the 0/2/4/8/12-cell table is in the M0 section and checks.json.
9. Route comparison added (coordinator ruling): M4b, M4c and M6 (h x 1, 5, 20; both operators, both RHS) on H1_64 and B1_64 with the jvp route forced (M4bJ, M4cJ, M6J), next to the production linearize-route rows.
10. M4-M7 use the lane limiter setting only (C/E/A limiter on/off pairs are measured in M1-M3).
11. Arnoldi (M4) uses modified Gram-Schmidt with one full re-orthogonalisation pass (plain MGS lost orthogonality, 0.675 after 60 steps on the unit-test matrix, producing duplicate Ritz values); GMRES is plain MGS (Saad Alg. 6.9 with restarts). The 40-step result is the leading block of the 60-step run (same start vector).
12. M7 re-linearizes with its own jitted jax.linearize (identical to e2_common.linearize_op at y0: rel 0.0) to avoid recompiling the apply at every Newton iterate.
13. GMRES "converged" = true residual <= tol at a cycle end; the Givens estimate <= tol only ends a cycle early; its_1e-x come from the per-iteration Givens estimate.
14. peak_mem_GB is the process-lifetime peak of the fresh process of each group (decision 8); XLA memory_analysis is recorded in results.json.
15. B1: rerun with the run's own run_pilot.py from a copy of its code/ and setup/ in states/B1_<N>/; only end_time and save_dt changed to 0.02; the run's own slurm file was not used (its build_case --check refuses the edited case JSON). The t = 0.02 output lies at t = 0.0201223 (64^3) and 0.0200545 (128^3).
16. M9: C03 and S runs have no per-step binding column (binding counts over all steps not available; binding per output from the field formula); M9 rows carry jvp_rule "none". An extra field n_steps_to_reach_t1.1 is recorded.
17. results.csv carries bookkeeping columns after the spec's: entry_id, job_id, finished_utc, jvp_rule, jvp_rule_provenance.
18. z_L column = h |lambda_max(J_G)| (positive magnitude); the complex h lambda is in count_detail. zN/zC rows carry h x the top-10 Ritz values of J_E / J_C.
19. M5 B2_128 c_rand h x 20: not_converged at 3000 iterations (recorded as measured). M7 H1_128 h x 1: not_converged, Newton stagnates at ||F||/||F0|| = 1.10e-12 after 20 iterations (1e-8 reached at 2 iterations; round-off floor; ||F|| history in results.json).

Caveats (recorded): (1) Jacobian-based rows of sets A/E/C use the stable-tangent WENO5-Z JVP by coordinator decision 2026-09-26 (variants *_stable_tangent, jvp_rule stable_tangent); the stock rows are the comparison variant (jvp_rule stock_jvp). (2) Residual floor: in near-flat stencils the WENO-Z derivative is determined only to 2e-10 .. 3.8e-2 per cell (FINDING.md); the stable form fixes the linearity of the JVP, not WENO-Z's intrinsic ill-definition of the derivative at flat states. (3) Rows recorded before the jvp_rule column existed carry jvp_rule stock_jvp with jvp_rule_provenance 'code without stable-tangent path (deployed before 2026-09-26)'.

Automatically detected:

none

## (x) Hardware and software (env.json)

| key | value |
|---|---|
| jax | "0.11.2" |
| jaxlib | "0.11.2" |
| jaxfluids | "0.2.1" |
| jaxfluids_commit | "819edcd2f496e1719d1f7db751d06b9fd9a1f3cc" |
| python_short | "3.12.12" |
| device_kind | "NVIDIA L40S" |
| nvidia_smi | "NVIDIA L40S, 590.48.01, 46068 MiB" |
| x64_enabled | true |
| numpy | "2.5.3" |
| jax_cuda_plugin | {"jax-cuda13-pjrt": "0.11.2", "jax-cuda13-plugin": "0.11.2"} |
| jvp_rule_in_effect | ["mixed:stable_tangent,stock_jvp", "stable_tangent", "stock_jvp", null] |
| stable_tangent_flag | [false, null, true] |
| jvp_rule_in_effect (distinct over env records) | None, mixed:stable_tangent,stock_jvp, stable_tangent, stock_jvp |
| stable_tangent_flag (distinct) | False, None, True |
| jvp_rule counts over results rows | null |
| jvp_rule_provenance counts | null |
| hostnames | ["node3203", "node3207", "node3402", "node3506", "node3511"] |
| start_utc | 2026-09-26T00:33:46+00:00 |
| end_utc | 2026-09-26T07:36:07+00:00 |
| n_env_records | 373 |

## Consistency audit (2026-09-26)

Audit jobs 23993946 (m6) and 23993985 (t1), L40S, code `code/audit_20260926.py` (sha256 8ef3f64a...; the m6 job ran the first deploy 95b7dc18..., whose m6 path is identical). Outputs: `results/audit_20260926/m6_components.json`, `t1_ritz.json`. No E2 entry was modified.

### A1. M6 cost per GMRES iteration at 128^3 (201-241 ms vs the 135 ms building-block estimate)

- Route: every M6 row at 128^3 (80 of 80) has operator_mode = `linearize`, not the jvp fallback. The jvp fallback at 128^3 is used only by M4 Arnoldi (operator_mode `jvp_fallback_arnoldi_oom`). So the correct building block is linearize-apply (M2 linapply stable-tangent, H1_128: 174.7 ms = 4.05 t_f), not jvp (124.6 ms). The route-comparison sentence "including the jvp fallback used for set C at 128^3" is true for M4 only (corrected above: it is now generated from the operator_mode column).
- One iteration = 1 operator application + 1 MGS kernel + 1 host copy of the Hessenberg column. No re-linearization (one linearize per group, 23-25 s, outside the clock). No recompilation (increments steady within 3 ms). Each cycle end adds update_x + 1 application (true residual) + resid.
- Components, measured (H1_128, set C, lanes on, heater, stable tangent):

| component | ms |
|---|---|
| apply J (linearize route) | 173.7 |
| am4 operator (J + axpby) | 173.8 |
| MGS at column j (j = 0/5/15/29) | 1.25 / 4.34 / 10.79 / 19.07 (about 1.25 + 0.61 j) |
| host copy of h | 0.3 |
| host Givens/dispatch (remainder at j = 0) | about 2.5 |
| cycle end: update_x + apply + resid | 4.1 + 173.8 + 0.45 = 178.4 |

- Per iteration: 177.9 + 0.61 j ms. Re-run of the recorded solve (am4, rand, h x5): increments 177.9 -> 188.6 ms over j = 0..19, tail 178.2 ms, ms/it 191.6 (recorded 192.1).
- The reported ms/it = total wall / its = mean increment + (cycles x 178 ms)/its. The 201-241 ms rows are the hf solves with 3-8 iterations, where the one true-residual application is spread over few iterations: its = 3 gives 177.4 + 178/3 = 237 (recorded 240.3). its = 20 gives 182.7 + 178/20 = 192 (recorded 192.1).
- Steady-state per iteration for a full restart-30 cycle: 173.8 + 10.7 (M8 r30) = 184.5 ms = 4.28 t_f. M8's 10.7 ms is consistent with the MGS fit: 1.25 + 0.61 x 14.5 + 0.3 + (4.1 + 0.45)/30 = 10.6 ms.

### A2. T1 extreme J_E Ritz value (926.4 at 64^3 vs 1175 at 128^3)

- dx = 2pi/N is correct (0.098175, 0.049087). lambda_ac recomputed from the saved conservatives matches the state table (154.6, 339.2).
- The Ritz values are converged: 0-3 of the top 10 moved between k40 and k60. Both saved-state values reproduce (926.38, -1174.71).
- The two extremes are real-axis values of OPPOSITE sign: T1_64 = +926.4 (growing), T1_128 = -1174.7 (T1_128 also has +779.6). Neither is the advective edge. The imaginary-axis (advective) edge follows the grid law: max|Im| = 109.3 -> 250.6 (ratio 2.29; lambda_ac ratio 2.19). max|Im|/lambda_ac = 0.68-0.74 in all 7 T1 states below.
- The extreme real values are localized point modes: in every 64^3 state, >99.99% of the eigenvector energy sits in the top 0.1% of cells (at most 262 cells). Their peak cells are not the maximum-compression cell. They are 61-1222x larger than max|grad u| (7.1-7.7). They change sign and size from step to step:

| state | N | t | max Re | min Re | max|Im| | lambda_ac | max|Im|/lambda_ac | max|grad u| |
|---|---|---|---|---|---|---|---|---|
| IC | 64 | 0 | +1210.1 | -1109.6 | 110.9 | 155.8 | 0.711 | 7.29 |
| 5 steps | 64 | 0.0207 | +463.7 | -1127.0 | 109.3 | 154.9 | 0.706 | 7.54 |
| T1_64 (10 steps) | 64 | 0.0414 | +926.4 | -533.5 | 109.3 | 154.6 | 0.707 | 7.66 |
| T1_128 restricted to 64 (2x2x2 mean) | 64 | 0.0199 | +902.2 | -2111.7 | 114.5 | 168.3 | 0.680 | 7.09 |
| IC | 128 | 0 | +8690.9 | -8906.1 | 252.1 | 339.1 | 0.743 | 7.29 |
| T1_128 (10 steps) | 128 | 0.0199 | +779.6 | -1174.7 | 250.6 | 339.2 | 0.739 | 7.37 |
| 20 steps | 128 | 0.0397 | +713.7 | -1903.5 | 250.7 | 338.9 | 0.740 | 7.59 |

- Physical time does not restore the grid law. At matched t of about 0.020, max|Ritz| is 1127 vs 1175 (ratio 1.04). At matched t of about 0.040, max|Ritz| is 926 vs 1904 (ratio 2.05). The ratio depends on which step is paired, not on N.
- The two grids are different flows. The HIT IC (JAX-Fluids, random_seed 0) draws a grid-size-dependent random field: restricted IC128 vs IC64 momentum rel-l2 = 1.41 (about sqrt 2, i.e. uncorrelated). So a localized point mode has no grid-law partner.
- Explanation of the 1.27: it is the ratio of two unrelated localized real-axis point eigenvalues, of opposite sign, in two independent flow realizations. It is not an advective or acoustic rate. max|Ritz J_E|/lambda_ac is therefore not a grid-law quantity for T1. For H/B the top value is the dissipative edge at about lambda_ac (ratio about 1) and scales about 2x. The T1 rate that does scale with the grid is max|Im| = 0.71-0.74 lambda_ac. Candidate origin (not verified here): the nonlinear-weight terms of the stable-tangent WENO5-Z Jacobian (T1 runs with limiters none).

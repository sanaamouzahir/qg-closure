# 3-D learned start (NN1) and learned pass correction (NN2) — results per case x dt

Scheme: the three-step order-5 scheme with the 1-D adopted rules (slow-pass threshold and stop cap 0.98, no refresh recompute, a pass rate > 1 rejects the attempt, the 4th slow pass rejects, the 60-pass cap rejects, retry from the quintic or the cubic Hermite start with the operators built there, then sub-steps; floor on |D_k| after the net; plain-Picard stop test before the net; net only when the Picard secant q_Φ > 0.2; stop F(q_D)|D_k| ≤ 0.1 e_prev, F(q) = q/(1−q), q ≤ 0.98, e_prev = the exact embedded estimate) plus the 3-D first-step allowance. Warm-started shifted solves. Every shifted solve (data, targets, all arms, ARK3) by the scheme's own GMRES + multigrid at relative residual 1e-12 (no banded / direct solve exists at 64³).
Cost: C = Σ counts × measured unit prices ÷ price of one f, feature builds (input channels and their κ / speed fields) EXCLUDED and shown apart; nets at their measured GPU time; 'C arith' = the same with the nets at the 1-D arithmetic price (MAC + tanh per cell × N³ × axpy price per point). Plain wall = median timed run.

## 1. Every cell: per test case and dt

### Kelvin–Helmholtz

| dt | method | stable | error at T | error / base | C | C arith | C features (excl.) | wall (s) | passes/step | sub-step fallbacks | retries | rejections (rate>1 / slow / cap / diverged) | net passes | gate off | plain-Picard stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001917 | RK3 | True | 2.54e-10 | - | 2481 | 2481 | 0 | 15 | - | - | - | - / - / - / - | - | - | - |
| 0.0003835 | RK3 | True | 2.15e-09 | - | 1241 | 1241 | 0 | 7.49 | - | - | - | - / - / - / - | - | - | - |
| 0.0005745 | RK3 | True | 7.23e-09 | - | 828.1 | 828.1 | 0 | 5 | - | - | - | - / - / - / - | - | - | - |
| 0.0007669 | RK3 | True | 1.72e-08 | - | 620.3 | 620.3 | 0 | 3.75 | - | - | - | - / - / - / - | - | - | - |
| 0.0009586 | base (1-D rules, no net) | True | 8.34e-09 | 1.00 | 6451 | 6451 | 0 | 51.2 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0009586 | + learned start | True | 8.34e-09 | 1.00 | 9463 | 1.146e+04 | 155 | 69.9 | 3.99 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0009586 | + learned start + pass correction | True | 8.34e-09 | 1.00 | 9463 | 1.146e+04 | 155 | 68.8 | 3.99 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 626 | 0 |
| 0.0009586 | + pass correction (in-loop) | True | 8.34e-09 | 1.00 | 6451 | 6451 | 0 | 49.8 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 308 | 0 |
| 0.0009586 | + pass correction, Newton-increment target | True | 8.34e-09 | 1.00 | 6451 | 6451 | 0 | 49.4 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 308 | 0 |
| 0.0009586 | + pass correction, exact target, offline | True | 8.34e-09 | 1.00 | 6451 | 6451 | 0 | 49.7 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 308 | 0 |
| 0.001917 | ARK3 | True | 6.94e-08 | 2.09 | 1405 | 1405 | 0 | 13.2 | - | - | - | - / - / - / - | - | - | - |
| 0.001917 | base (1-D rules, no net) | True | 3.32e-08 | 1.00 | 3759 | 3759 | 0 | 29.1 | 2.22 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001917 | + learned start | True | 3.31e-08 | 1.00 | 6246 | 7220 | 75.6 | 44.2 | 5.49 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001917 | + learned start + pass correction | True | 3.31e-08 | 1.00 | 6278 | 7669 | 187 | 45.7 | 5.49 | 0 | 0 | 0 / 0 / 0 / 0 | 120 | 285 | 18 |
| 0.001917 | + pass correction (in-loop) | True | 3.32e-08 | 1.00 | 3797 | 3859 | 16.8 | 28.5 | 2.27 | 0 | 0 | 0 / 0 / 0 / 0 | 18 | 155 | 2 |
| 0.001917 | + pass correction, Newton-increment target | True | 3.32e-08 | 1.00 | 3796 | 3859 | 16.8 | 28.1 | 2.27 | 0 | 0 | 0 / 0 / 0 / 0 | 18 | 155 | 2 |
| 0.001917 | + pass correction, exact target, offline | True | 3.32e-08 | 1.00 | 3796 | 3859 | 16.8 | 26.4 | 2.27 | 0 | 0 | 0 / 0 / 0 / 0 | 18 | 155 | 2 |
| 0.003835 | ARK3 | True | 4.55e-07 | 3.31 | 775.7 | 775.7 | 0 | 7.33 | - | - | - | - / - / - / - | - | - | - |
| 0.003835 | base (1-D rules, no net) | True | 1.37e-07 | 1.00 | 3893 | 3893 | 0 | 29.5 | 6.97 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.003835 | + learned start | True | 1.38e-07 | 1.00 | 5198 | 5659 | 35.8 | 37.5 | 9.95 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.003835 | + learned start + pass correction | True | 1.38e-07 | 1.00 | 5382 | 6939 | 329 | 42.5 | 10.24 | 0 | 0 | 0 / 0 / 0 / 0 | 315 | 32 | 32 |
| 0.003835 | + pass correction (in-loop) | True | 1.38e-07 | 1.00 | 3966 | 4693 | 195 | 30.9 | 7.03 | 0 | 0 | 0 / 0 / 0 / 0 | 209 | 14 | 37 |
| 0.003835 | + pass correction, Newton-increment target | True | 1.38e-07 | 1.00 | 3965 | 4697 | 196 | 31.4 | 7.03 | 0 | 0 | 0 / 0 / 0 / 0 | 210 | 13 | 37 |
| 0.003835 | + pass correction, exact target, offline | True | 1.38e-07 | 1.00 | 3965 | 4693 | 195 | 33.4 | 7.03 | 0 | 0 | 0 / 0 / 0 / 0 | 209 | 14 | 37 |
| 0.005681 | base (1-D rules, no net) | True | 2.97e-07 | 1.00 | 1.545e+04 | 1.545e+04 | 0 | 116 | 50.75 | 1 | 4 | 0 / 0 / 5 / 0 | 0 | 0 | 0 |
| 0.005681 | + learned start | True | 2.97e-07 | 1.00 | 2.864e+04 | 2.893e+04 | 21.9 | 198 | 50.75 | 1 | 4 | 0 / 0 / 27 / 0 | 0 | 0 | 0 |
| 0.005681 | + learned start + pass correction | True | 1.6e-07 | 0.54 | 3.04e+04 | 3.996e+04 | 2.55e+03 | 236 | 9.58 | 20 | 23 | 0 / 18 / 26 / 0 | 2733 | 1 | 0 |
| 0.005681 | + pass correction (in-loop) | True | 1.6e-07 | 0.54 | 2.855e+04 | 3.744e+04 | 2.38e+03 | 225 | 9.58 | 20 | 23 | 0 / 18 / 25 / 0 | 2556 | 1 | 0 |
| 0.005681 | + pass correction, Newton-increment target | True | 1.4e-07 | 0.47 | 2.921e+04 | 3.83e+04 | 2.43e+03 | 235 | 6.96 | 21 | 24 | 0 / 18 / 27 / 0 | 2610 | 1 | 0 |
| 0.005681 | + pass correction, exact target, offline | True | 1.6e-07 | 0.54 | 2.853e+04 | 3.744e+04 | 2.38e+03 | 218 | 9.58 | 20 | 23 | 0 / 18 / 25 / 0 | 2556 | 1 | 0 |
| 0.007669 | base (1-D rules, no net) | True | 3.39e-07 | 1.00 | 5818 | 5818 | 0 | 46.8 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.007669 | + learned start | True | 3.39e-07 | 1.00 | 5818 | 5818 | 0 | 42.1 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.007669 | + learned start + pass correction | True | 3.39e-07 | 1.00 | 5840 | 6668 | 222 | 45.7 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 238 | 1 | 0 |
| 0.007669 | + pass correction (in-loop) | True | 3.39e-07 | 1.00 | 5840 | 6668 | 222 | 42.9 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 238 | 1 | 0 |
| 0.007669 | + pass correction, Newton-increment target | True | 3.39e-07 | 1.00 | 5839 | 6668 | 222 | 46.3 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 238 | 1 | 0 |
| 0.007669 | + pass correction, exact target, offline | True | 3.39e-07 | 1.00 | 5838 | 6668 | 222 | 49 | 0.00 | 17 | 17 | 34 / 0 / 0 / 0 | 238 | 1 | 0 |
| 0.009586 | base (1-D rules, no net) | True | 6.23e-07 | 1.00 | 3512 | 3512 | 0 | 29.8 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.009586 | + learned start | True | 6.23e-07 | 1.00 | 3512 | 3512 | 0 | 26.8 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.009586 | + learned start + pass correction | True | 6.23e-07 | 1.00 | 3546 | 3835 | 77.3 | 27.1 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 83 | 1 | 0 |
| 0.009586 | + pass correction (in-loop) | True | 6.23e-07 | 1.00 | 3546 | 3835 | 77.3 | 26.4 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 83 | 1 | 0 |
| 0.009586 | + pass correction, Newton-increment target | True | 6.23e-07 | 1.00 | 3546 | 3835 | 77.3 | 28.3 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 83 | 1 | 0 |
| 0.009586 | + pass correction, exact target, offline | True | 6.23e-07 | 1.00 | 3545 | 3835 | 77.3 | 26.8 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 83 | 1 | 0 |
| 0.0118 | base (1-D rules, no net) | True | 7.62e-07 | 1.00 | 3292 | 3292 | 0 | 28.2 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0118 | + learned start | True | 7.62e-07 | 1.00 | 3292 | 3292 | 0 | 25.3 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0118 | + learned start + pass correction | True | 7.62e-07 | 1.00 | 3318 | 3492 | 46.6 | 25.2 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 50 | 1 | 0 |
| 0.0118 | + pass correction (in-loop) | True | 7.62e-07 | 1.00 | 3318 | 3492 | 46.6 | 24.7 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 50 | 1 | 0 |
| 0.0118 | + pass correction, Newton-increment target | True | 7.62e-07 | 1.00 | 3318 | 3492 | 46.6 | 26.3 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 50 | 1 | 0 |
| 0.0118 | + pass correction, exact target, offline | True | 7.62e-07 | 1.00 | 3318 | 3492 | 46.6 | 25.9 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 50 | 1 | 0 |
| 0.01534 | base (1-D rules, no net) | True | 5.02e-07 | 1.00 | 4155 | 4155 | 0 | 33.3 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01534 | + learned start | True | 5.02e-07 | 1.00 | 4155 | 4155 | 0 | 32.3 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01534 | + learned start + pass correction | True | 5.02e-07 | 1.00 | 4163 | 4267 | 27.9 | 31.5 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 30 | 1 | 0 |
| 0.01534 | + pass correction (in-loop) | True | 5.02e-07 | 1.00 | 4163 | 4267 | 27.9 | 32.8 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 30 | 1 | 0 |
| 0.01534 | + pass correction, Newton-increment target | True | 5.02e-07 | 1.00 | 4163 | 4267 | 27.9 | 31.8 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 30 | 1 | 0 |
| 0.01534 | + pass correction, exact target, offline | True | 5.02e-07 | 1.00 | 4163 | 4267 | 27.9 | 35.6 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 30 | 1 | 0 |

### Taylor–Green

| dt | method | stable | error at T | error / base | C | C arith | C features (excl.) | wall (s) | passes/step | sub-step fallbacks | retries | rejections (rate>1 / slow / cap / diverged) | net passes | gate off | plain-Picard stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.000204 | RK3 | True | 1.72e-11 | - | 2475 | 2475 | 0 | 15 | - | - | - | - / - / - / - | - | - | - |
| 0.000408 | RK3 | True | 1.54e-10 | - | 1237 | 1237 | 0 | 7.49 | - | - | - | - / - / - / - | - | - | - |
| 0.0006113 | RK3 | True | 5.22e-10 | - | 825.9 | 825.9 | 0 | 5 | - | - | - | - / - / - / - | - | - | - |
| 0.000816 | RK3 | True | 1.25e-09 | - | 618.7 | 618.7 | 0 | 3.75 | - | - | - | - / - / - / - | - | - | - |
| 0.00102 | base (1-D rules, no net) | True | 2.64e-10 | 1.00 | 5198 | 5198 | 0 | 39.1 | 1.01 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00102 | + learned start | True | 6.23e-10 | 2.36 | 8520 | 1.041e+04 | 148 | 62.4 | 3.38 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00102 | + learned start + pass correction | True | 6.23e-10 | 2.36 | 8520 | 1.041e+04 | 148 | 67.6 | 3.38 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 530 | 0 |
| 0.00102 | + pass correction (in-loop) | True | 2.64e-10 | 1.00 | 5198 | 5198 | 0 | 44.8 | 1.01 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 158 | 0 |
| 0.00102 | + pass correction, Newton-increment target | True | 2.64e-10 | 1.00 | 5198 | 5198 | 0 | 38.7 | 1.01 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 158 | 0 |
| 0.00102 | + pass correction, exact target, offline | True | 2.64e-10 | 1.00 | 5198 | 5198 | 0 | 39.8 | 1.01 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 158 | 0 |
| 0.00204 | ARK3 | True | 5.09e-09 | 4.91 | 1398 | 1398 | 0 | 11.3 | - | - | - | - / - / - / - | - | - | - |
| 0.00204 | base (1-D rules, no net) | True | 1.04e-09 | 1.00 | 3013 | 3013 | 0 | 22.8 | 1.27 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00204 | + learned start | True | 1.47e-09 | 1.42 | 5064 | 5985 | 72.3 | 39.8 | 3.97 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00204 | + learned start + pass correction | True | 1.47e-09 | 1.42 | 5064 | 5985 | 72.3 | 36.6 | 3.97 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 306 | 0 |
| 0.00204 | + pass correction (in-loop) | True | 1.04e-09 | 1.00 | 3013 | 3013 | 0 | 25.3 | 1.27 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 98 | 0 |
| 0.00204 | + pass correction, Newton-increment target | True | 1.04e-09 | 1.00 | 3013 | 3013 | 0 | 22.3 | 1.27 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 98 | 0 |
| 0.00204 | + pass correction, exact target, offline | True | 1.04e-09 | 1.00 | 3013 | 3013 | 0 | 22.2 | 1.27 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 98 | 0 |
| 0.00408 | ARK3 | True | 3.53e-08 | 8.44 | 770.4 | 770.4 | 0 | 6.66 | - | - | - | - / - / - / - | - | - | - |
| 0.00408 | base (1-D rules, no net) | True | 4.18e-09 | 1.00 | 2313 | 2313 | 0 | 21.1 | 3.03 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00408 | + learned start | True | 3.87e-09 | 0.92 | 3683 | 4120 | 34.3 | 26.7 | 6.35 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00408 | + learned start + pass correction | True | 4.37e-09 | 1.04 | 3733 | 4745 | 187 | 32.3 | 6.38 | 0 | 0 | 0 / 0 / 0 / 0 | 175 | 61 | 0 |
| 0.00408 | + pass correction (in-loop) | True | 4.52e-09 | 1.08 | 2381 | 2730 | 92.7 | 21.9 | 3.16 | 0 | 0 | 0 / 0 / 0 / 0 | 106 | 10 | 1 |
| 0.00408 | + pass correction, Newton-increment target | True | 4.52e-09 | 1.08 | 2381 | 2730 | 92.7 | 19.9 | 3.16 | 0 | 0 | 0 / 0 / 0 / 0 | 106 | 10 | 1 |
| 0.00408 | + pass correction, exact target, offline | True | 4.52e-09 | 1.08 | 2381 | 2730 | 92.7 | 18.8 | 3.16 | 0 | 0 | 0 / 0 / 0 / 0 | 106 | 10 | 1 |
| 0.00816 | base (1-D rules, no net) | True | 2.89e-08 | 1.00 | 5544 | 5544 | 0 | 43.1 | 28.06 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00816 | + learned start | True | 2.89e-08 | 1.00 | 6703 | 6897 | 15.2 | 50.2 | 33.71 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00816 | + learned start + pass correction | True | 2.77e-08 | 0.96 | 1.078e+04 | 1.409e+04 | 844 | 88.8 | 42.71 | 1 | 1 | 0 / 0 / 3 / 0 | 949 | 10 | 0 |
| 0.00816 | + pass correction (in-loop) | True | 2.76e-08 | 0.96 | 7843 | 1.009e+04 | 597 | 67.9 | 33.18 | 1 | 1 | 0 / 0 / 2 / 0 | 683 | 1 | 0 |
| 0.00816 | + pass correction, Newton-increment target | True | 2.76e-08 | 0.96 | 7439 | 9549 | 559 | 58.9 | 30.65 | 1 | 1 | 0 / 0 / 2 / 0 | 640 | 1 | 0 |
| 0.00816 | + pass correction, exact target, offline | True | 2.76e-08 | 0.96 | 7845 | 1.009e+04 | 597 | 62.2 | 33.18 | 1 | 1 | 0 / 0 / 2 / 0 | 683 | 1 | 0 |
| 0.0102 | base (1-D rules, no net) | True | 6.99e-08 | 1.00 | 4092 | 4092 | 0 | 34.7 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0102 | + learned start | True | 6.99e-08 | 1.00 | 4092 | 4092 | 0 | 31.8 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0102 | + learned start + pass correction | True | 6.99e-08 | 1.00 | 4153 | 4736 | 155 | 33.3 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 177 | 1 | 0 |
| 0.0102 | + pass correction (in-loop) | True | 6.99e-08 | 1.00 | 4153 | 4736 | 155 | 32.4 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 177 | 1 | 0 |
| 0.0102 | + pass correction, Newton-increment target | True | 6.99e-08 | 1.00 | 4152 | 4736 | 155 | 34 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 177 | 1 | 0 |
| 0.0102 | + pass correction, exact target, offline | True | 6.99e-08 | 1.00 | 4153 | 4736 | 155 | 33 | 0.00 | 13 | 13 | 26 / 0 / 0 / 0 | 177 | 1 | 0 |
| 0.01255 | base (1-D rules, no net) | True | 1.25e-07 | 1.00 | 2467 | 2467 | 0 | 23.1 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01255 | + learned start | True | 1.25e-07 | 1.00 | 2467 | 2467 | 0 | 18.4 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01255 | + learned start + pass correction | True | 1.25e-07 | 1.00 | 2485 | 2690 | 54.2 | 20.6 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 62 | 1 | 0 |
| 0.01255 | + pass correction (in-loop) | True | 1.25e-07 | 1.00 | 2485 | 2690 | 54.2 | 20.7 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 62 | 1 | 0 |
| 0.01255 | + pass correction, Newton-increment target | True | 1.25e-07 | 1.00 | 2485 | 2690 | 54.2 | 18.5 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 62 | 1 | 0 |
| 0.01255 | + pass correction, exact target, offline | True | 1.25e-07 | 1.00 | 2486 | 2690 | 54.2 | 19.6 | 0.00 | 10 | 10 | 20 / 0 / 0 / 0 | 62 | 1 | 0 |
| 0.01632 | base (1-D rules, no net) | True | 2.95e-07 | 1.00 | 2162 | 2162 | 0 | 19.6 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01632 | + learned start | True | 2.95e-07 | 1.00 | 2162 | 2162 | 0 | 17.3 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01632 | + learned start + pass correction | True | 2.95e-07 | 1.00 | 2168 | 2270 | 27.1 | 17.2 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 31 | 1 | 0 |
| 0.01632 | + pass correction (in-loop) | True | 2.95e-07 | 1.00 | 2168 | 2270 | 27.1 | 19.3 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 31 | 1 | 0 |
| 0.01632 | + pass correction, Newton-increment target | True | 2.95e-07 | 1.00 | 2168 | 2270 | 27.1 | 16.7 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 31 | 1 | 0 |
| 0.01632 | + pass correction, exact target, offline | True | 2.95e-07 | 1.00 | 2168 | 2270 | 27.1 | 17 | 0.00 | 7 | 7 | 14 / 0 / 0 / 0 | 31 | 1 | 0 |
| 0.0204 | base (1-D rules, no net) | True | 3.02e-07 | 1.00 | 3932 | 3932 | 0 | 30 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0204 | + learned start | True | 3.02e-07 | 1.00 | 3932 | 3932 | 0 | 30.7 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0204 | + learned start + pass correction | True | 3.02e-07 | 1.00 | 3937 | 4000 | 16.6 | 30.3 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 19 | 1 | 0 |
| 0.0204 | + pass correction (in-loop) | True | 3.02e-07 | 1.00 | 3937 | 4000 | 16.6 | 29 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 19 | 1 | 0 |
| 0.0204 | + pass correction, Newton-increment target | True | 3.02e-07 | 1.00 | 3937 | 4000 | 16.6 | 28 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 19 | 1 | 0 |
| 0.0204 | + pass correction, exact target, offline | True | 3.02e-07 | 1.00 | 3937 | 4000 | 16.6 | 28.3 | 0.00 | 5 | 5 | 10 / 0 / 0 / 0 | 19 | 1 | 0 |

### strong heater

| dt | method | stable | error at T | error / base | C | C arith | C features (excl.) | wall (s) | passes/step | sub-step fallbacks | retries | rejections (rate>1 / slow / cap / diverged) | net passes | gate off | plain-Picard stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.115e-05 | RK3 | True | 2.14e-07 | - | 1.052e+04 | 1.052e+04 | 0 | 64.1 | - | - | - | - / - / - / - | - | - | - |
| 2.23e-05 | RK3 | True | 4.26e-07 | - | 5259 | 5259 | 0 | 32.1 | - | - | - | - / - / - / - | - | - | - |
| 3.345e-05 | RK3 | True | 6.52e-07 | - | 3507 | 3507 | 0 | 21.4 | - | - | - | - / - / - / - | - | - | - |
| 0.0003152 | ARK3 | True | 1.57e-05 | 1.43 | 2648 | 2648 | 0 | 23.1 | - | - | - | - / - / - / - | - | - | - |
| 0.0003152 | base (1-D rules, no net) | True | 1.09e-05 | 1.00 | 3936 | 3936 | 0 | 30.2 | 1.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0003152 | + learned start | True | 1.09e-05 | 1.00 | 5388 | 6843 | 114 | 38 | 1.97 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0003152 | + learned start + pass correction | True | 1.09e-05 | 1.00 | 5388 | 6843 | 114 | 38.4 | 1.97 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 231 | 0 |
| 0.0003152 | + pass correction (in-loop) | True | 1.09e-05 | 1.00 | 3936 | 3936 | 0 | 26.9 | 1.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 123 | 0 |
| 0.0003152 | + pass correction, Newton-increment target | True | 1.09e-05 | 1.00 | 3936 | 3936 | 0 | 26.8 | 1.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 123 | 0 |
| 0.0003152 | + pass correction, exact target, offline | True | 1.09e-05 | 1.00 | 3936 | 3936 | 0 | 26.7 | 1.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 123 | 0 |
| 0.0006305 | ARK3 | True | 2.84e-05 | 1.39 | 1438 | 1438 | 0 | 12.6 | - | - | - | - / - / - / - | - | - | - |
| 0.0006305 | base (1-D rules, no net) | True | 2.05e-05 | 1.00 | 2265 | 2265 | 0 | 18.6 | 1.07 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0006305 | + learned start | True | 2.05e-05 | 1.00 | 3140 | 3842 | 55.1 | 22.2 | 2.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0006305 | + learned start + pass correction | True | 2.05e-05 | 1.00 | 3140 | 3842 | 55.1 | 23.6 | 2.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 117 | 0 |
| 0.0006305 | + pass correction (in-loop) | True | 2.05e-05 | 1.00 | 2265 | 2265 | 0 | 17 | 1.07 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 61 | 0 |
| 0.0006305 | + pass correction, Newton-increment target | True | 2.05e-05 | 1.00 | 2265 | 2265 | 0 | 15.5 | 1.07 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 61 | 0 |
| 0.0006305 | + pass correction, exact target, offline | True | 2.05e-05 | 1.00 | 2265 | 2265 | 0 | 16.3 | 1.07 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 61 | 0 |
| 0.001261 | ARK3 | True | 5.95e-05 | 1.54 | 775.7 | 775.7 | 0 | 6.89 | - | - | - | - / - / - / - | - | - | - |
| 0.001261 | base (1-D rules, no net) | True | 3.86e-05 | 1.00 | 1340 | 1340 | 0 | 10.3 | 1.15 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001261 | + learned start | True | 3.97e-05 | 1.03 | 2228 | 2541 | 24.6 | 17.1 | 2.11 | 1 | 1 | 2 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001261 | + learned start + pass correction | True | 3.97e-05 | 1.03 | 2449 | 2835 | 43 | 18.9 | 2.19 | 1 | 1 | 2 / 0 / 0 / 0 | 21 | 55 | 2 |
| 0.001261 | + pass correction (in-loop) | True | 3.86e-05 | 1.00 | 1340 | 1340 | 0 | 10.7 | 1.15 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 31 | 0 |
| 0.001261 | + pass correction, Newton-increment target | True | 3.86e-05 | 1.00 | 1340 | 1340 | 0 | 9.92 | 1.15 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 31 | 0 |
| 0.001261 | + pass correction, exact target, offline | True | 3.86e-05 | 1.00 | 1340 | 1340 | 0 | 10 | 1.15 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 31 | 0 |
| 0.001891 | base (1-D rules, no net) | True | 5.86e-05 | 1.00 | 1005 | 1005 | 0 | 7.69 | 1.24 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001891 | + learned start | True | 5.86e-05 | 1.00 | 1703 | 1904 | 15.7 | 14.3 | 2.88 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.001891 | + learned start + pass correction | True | 5.86e-05 | 1.00 | 1702 | 1940 | 25.4 | 13.9 | 2.82 | 0 | 0 | 0 / 0 / 0 / 0 | 11 | 35 | 2 |
| 0.001891 | + pass correction (in-loop) | True | 5.86e-05 | 1.00 | 1005 | 1005 | 0 | 7.66 | 1.24 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 21 | 0 |
| 0.001891 | + pass correction, Newton-increment target | True | 5.86e-05 | 1.00 | 1005 | 1005 | 0 | 7.73 | 1.24 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 21 | 0 |
| 0.001891 | + pass correction, exact target, offline | True | 5.86e-05 | 1.00 | 1005 | 1005 | 0 | 7.7 | 1.24 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 21 | 0 |
| 0.002522 | ARK3 | True | 0.000117 | 1.47 | 416.3 | 416.3 | 0 | 3.75 | - | - | - | - / - / - / - | - | - | - |
| 0.002522 | base (1-D rules, no net) | True | 7.93e-05 | 1.00 | 934.1 | 934.1 | 0 | 7.09 | 1.92 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.002522 | + learned start | True | 7.92e-05 | 1.00 | 1382 | 1520 | 10.8 | 12 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.002522 | + learned start + pass correction | True | 7.93e-05 | 1.00 | 1486 | 1668 | 22.2 | 12.3 | 2.83 | 0 | 0 | 0 / 0 / 0 / 0 | 13 | 27 | 1 |
| 0.002522 | + pass correction (in-loop) | True | 7.93e-05 | 1.00 | 934.1 | 934.1 | 0 | 7.03 | 1.92 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 23 | 0 |
| 0.002522 | + pass correction, Newton-increment target | True | 7.93e-05 | 1.00 | 934.1 | 934.1 | 0 | 7.15 | 1.92 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 23 | 0 |
| 0.002522 | + pass correction, exact target, offline | True | 7.93e-05 | 1.00 | 934.1 | 934.1 | 0 | 7.38 | 1.92 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 23 | 0 |
| 0.003439 | base (1-D rules, no net) | True | 0.000102 | 1.00 | 782.1 | 782.1 | 0 | 6.08 | 2.12 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.003439 | + learned start | True | 0.000102 | 1.00 | 1217 | 1305 | 6.89 | 10.6 | 3.88 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.003439 | + learned start + pass correction | True | 0.000102 | 1.00 | 1508 | 1695 | 32.3 | 12.9 | 4.62 | 0 | 0 | 1 / 0 / 0 / 0 | 29 | 13 | 3 |
| 0.003439 | + pass correction (in-loop) | True | 0.000102 | 1.00 | 782.1 | 782.1 | 0 | 5.95 | 2.12 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 17 | 0 |
| 0.003439 | + pass correction, Newton-increment target | True | 0.000102 | 1.00 | 782.1 | 782.1 | 0 | 6.07 | 2.12 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 17 | 0 |
| 0.003439 | + pass correction, exact target, offline | True | 0.000102 | 1.00 | 782.1 | 782.1 | 0 | 6.24 | 2.12 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 17 | 0 |
| 0.004729 | base (1-D rules, no net) | True | 0.000134 | 1.00 | 667.9 | 667.9 | 0 | 5.33 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.004729 | + learned start | True | 0.000134 | 1.00 | 850.7 | 900.9 | 3.93 | 6.98 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.004729 | + learned start + pass correction | True | 0.000134 | 1.00 | 1104 | 1202 | 16.2 | 9.97 | 2.80 | 0 | 0 | 1 / 0 / 0 / 0 | 14 | 12 | 1 |
| 0.004729 | + pass correction (in-loop) | True | 0.000134 | 1.00 | 667.9 | 667.9 | 0 | 5.39 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |
| 0.004729 | + pass correction, Newton-increment target | True | 0.000134 | 1.00 | 667.9 | 667.9 | 0 | 5.43 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |
| 0.004729 | + pass correction, exact target, offline | True | 0.000134 | 1.00 | 667.9 | 667.9 | 0 | 5.5 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |

### weak heater

| dt | method | stable | error at T | error / base | C | C arith | C features (excl.) | wall (s) | passes/step | sub-step fallbacks | retries | rejections (rate>1 / slow / cap / diverged) | net passes | gate off | plain-Picard stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9.268e-05 | RK3 | True | 1.86e-06 | - | 3134 | 3134 | 0 | 19.1 | - | - | - | - / - / - / - | - | - | - |
| 0.0001854 | RK3 | True | 3.49e-06 | - | 1567 | 1567 | 0 | 9.55 | - | - | - | - / - / - / - | - | - | - |
| 0.0002778 | RK3 | True | 0.000402 | - | 1046 | 1046 | 0 | 6.37 | - | - | - | - / - / - / - | - | - | - |
| 0.00156 | ARK3 | True | 7.78e-05 | 1.37 | 1228 | 1228 | 0 | 9.64 | - | - | - | - / - / - / - | - | - | - |
| 0.00156 | base (1-D rules, no net) | True | 5.68e-05 | 1.00 | 2388 | 2388 | 0 | 17.7 | 1.11 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00156 | + learned start | True | 5.63e-05 | 0.99 | 3317 | 4048 | 51.9 | 23.8 | 2.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00156 | + learned start + pass correction | True | 5.63e-05 | 0.99 | 3317 | 4048 | 51.9 | 22.9 | 2.05 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 117 | 0 |
| 0.00156 | + pass correction (in-loop) | True | 5.68e-05 | 1.00 | 2388 | 2388 | 0 | 16.3 | 1.11 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 63 | 0 |
| 0.00156 | + pass correction, Newton-increment target | True | 5.68e-05 | 1.00 | 2388 | 2388 | 0 | 16.8 | 1.11 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 63 | 0 |
| 0.00156 | + pass correction, exact target, offline | True | 5.68e-05 | 1.00 | 2388 | 2388 | 0 | 16.1 | 1.11 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 63 | 0 |
| 0.00312 | ARK3 | True | 0.000157 | 1.30 | 691.3 | 691.3 | 0 | 5.58 | - | - | - | - / - / - / - | - | - | - |
| 0.00312 | base (1-D rules, no net) | True | 0.00012 | 1.00 | 1694 | 1694 | 0 | 12.2 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00312 | + learned start | True | 0.00012 | 1.00 | 2119 | 2459 | 24.1 | 15.9 | 2.19 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00312 | + learned start + pass correction | True | 0.00012 | 1.00 | 2120 | 2466 | 25.8 | 16.2 | 2.19 | 0 | 0 | 0 / 0 / 0 / 0 | 2 | 57 | 0 |
| 0.00312 | + pass correction (in-loop) | True | 0.00012 | 1.00 | 1694 | 1694 | 0 | 12.2 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 53 | 0 |
| 0.00312 | + pass correction, Newton-increment target | True | 0.00012 | 1.00 | 1694 | 1694 | 0 | 11.6 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 53 | 0 |
| 0.00312 | + pass correction, exact target, offline | True | 0.00012 | 1.00 | 1694 | 1694 | 0 | 12 | 1.96 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 53 | 0 |
| 0.00624 | ARK3 | True | 0.000334 | 1.63 | 386.8 | 386.8 | 0 | 3.27 | - | - | - | - / - / - / - | - | - | - |
| 0.00624 | base (1-D rules, no net) | True | 0.000205 | 1.00 | 1050 | 1050 | 0 | 7.93 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00624 | + learned start | True | 0.000205 | 1.00 | 1503 | 1646 | 10.2 | 11.6 | 3.33 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00624 | + learned start + pass correction | True | 0.000205 | 1.00 | 1505 | 1695 | 20.9 | 11.7 | 3.33 | 0 | 0 | 0 / 0 / 0 / 0 | 13 | 27 | 0 |
| 0.00624 | + pass correction (in-loop) | True | 0.000205 | 1.00 | 1050 | 1050 | 0 | 8.45 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 24 | 0 |
| 0.00624 | + pass correction, Newton-increment target | True | 0.000205 | 1.00 | 1050 | 1050 | 0 | 7.54 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 24 | 0 |
| 0.00624 | + pass correction, exact target, offline | True | 0.000205 | 1.00 | 1050 | 1050 | 0 | 7.9 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 24 | 0 |
| 0.00936 | base (1-D rules, no net) | True | 0.000269 | 1.00 | 805.8 | 805.8 | 0 | 6.32 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00936 | + learned start | True | 0.00027 | 1.00 | 1122 | 1200 | 5.56 | 8.7 | 2.57 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.00936 | + learned start + pass correction | True | 0.000269 | 1.00 | 1299 | 1449 | 22.1 | 10.9 | 4.14 | 0 | 0 | 0 / 0 / 0 / 0 | 20 | 13 | 2 |
| 0.00936 | + pass correction (in-loop) | True | 0.000269 | 1.00 | 805.8 | 805.8 | 0 | 6.89 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 14 | 0 |
| 0.00936 | + pass correction, Newton-increment target | True | 0.000269 | 1.00 | 805.8 | 805.8 | 0 | 6.02 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 14 | 0 |
| 0.00936 | + pass correction, exact target, offline | True | 0.000269 | 1.00 | 805.8 | 805.8 | 0 | 6.4 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 14 | 0 |
| 0.0117 | base (1-D rules, no net) | True | 0.00034 | 1.00 | 773.6 | 773.6 | 0 | 6.1 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0117 | + learned start | True | 0.00034 | 1.00 | 1011 | 1063 | 3.71 | 8.25 | 2.80 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.0117 | + learned start + pass correction | True | 0.00034 | 1.00 | 1102 | 1197 | 13.6 | 9.29 | 3.60 | 0 | 0 | 0 / 0 / 0 / 0 | 12 | 11 | 1 |
| 0.0117 | + pass correction (in-loop) | True | 0.00034 | 1.00 | 773.6 | 773.6 | 0 | 6.49 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |
| 0.0117 | + pass correction, Newton-increment target | True | 0.00034 | 1.00 | 773.6 | 773.6 | 0 | 5.97 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |
| 0.0117 | + pass correction, exact target, offline | True | 0.00034 | 1.00 | 773.6 | 773.6 | 0 | 6.25 | 2.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 10 | 0 |
| 0.01872 | base (1-D rules, no net) | True | 0.000458 | 1.00 | 831.3 | 831.3 | 0 | 6.63 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01872 | + learned start | True | 0.000458 | 1.00 | 899.5 | 912.6 | 0.927 | 7.4 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0 |
| 0.01872 | + learned start + pass correction | True | 0.000374 | 0.82 | 1232 | 1284 | 10 | 10.3 | 1.50 | 1 | 1 | 2 / 0 / 0 / 0 | 11 | 3 | 1 |
| 0.01872 | + pass correction (in-loop) | True | 0.000458 | 1.00 | 836.7 | 840.3 | 0.826 | 7.3 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 1 | 3 | 2 |
| 0.01872 | + pass correction, Newton-increment target | True | 0.000458 | 1.00 | 836.7 | 840.3 | 0.826 | 6.52 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 1 | 3 | 2 |
| 0.01872 | + pass correction, exact target, offline | True | 0.000458 | 1.00 | 836.7 | 840.3 | 0.826 | 6.95 | 3.00 | 0 | 0 | 0 / 0 / 0 / 0 | 1 | 3 | 2 |

## 2. Pass rates per test case, dt and arm (every pass of every attempt, rejected ones included)

q_Φ = the Picard secant min(1, |d_k − d_{k−1} + D_{k−1}| / |D_{k−1}|); q_D = |D_k| / |D_{k−1}| (the stop / rate-test rate). 'rej. pass q' = the rate measured on the pass that rejected an attempt.

| case | dt | arm | passes | median q_Φ | median q_D | p90 q_D | fraction q_D > 0.98 | median q_D by pass index 1..6 | rejected attempts: reason (rate) |
|---|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | 0.0009586 | base (1-D rules, no net) | 308 | 0.032 | 0.032 | 0.041 | 0.00 | 0.03 - - - - - |  |
| Kelvin–Helmholtz | 0.0009586 | + learned start | 626 | 0.056 | 0.056 | 0.165 | 0.00 | 0.03 0.15 0.06 - - - |  |
| Kelvin–Helmholtz | 0.0009586 | + learned start + pass correction | 626 | 0.056 | 0.056 | 0.165 | 0.00 | 0.03 0.15 0.06 - - - |  |
| Kelvin–Helmholtz | 0.0009586 | + pass correction (in-loop) | 308 | 0.032 | 0.032 | 0.041 | 0.00 | 0.03 - - - - - |  |
| Kelvin–Helmholtz | 0.0009586 | + pass correction, Newton-increment target | 308 | 0.032 | 0.032 | 0.041 | 0.00 | 0.03 - - - - - |  |
| Kelvin–Helmholtz | 0.0009586 | + pass correction, exact target, offline | 308 | 0.032 | 0.032 | 0.041 | 0.00 | 0.03 - - - - - |  |
| Kelvin–Helmholtz | 0.001917 | base (1-D rules, no net) | 171 | 0.076 | 0.076 | 0.265 | 0.00 | 0.07 0.31 0.19 - - - |  |
| Kelvin–Helmholtz | 0.001917 | + learned start | 423 | 0.161 | 0.161 | 0.299 | 0.00 | 0.06 0.28 0.11 0.27 0.16 - |  |
| Kelvin–Helmholtz | 0.001917 | + learned start + pass correction | 423 | 0.158 | 0.159 | 0.293 | 0.00 | 0.06 0.28 0.11 0.26 0.16 - |  |
| Kelvin–Helmholtz | 0.001917 | + pass correction (in-loop) | 175 | 0.078 | 0.079 | 0.256 | 0.00 | 0.07 0.27 0.20 - - - |  |
| Kelvin–Helmholtz | 0.001917 | + pass correction, Newton-increment target | 175 | 0.078 | 0.079 | 0.255 | 0.00 | 0.07 0.27 0.20 - - - |  |
| Kelvin–Helmholtz | 0.001917 | + pass correction, exact target, offline | 175 | 0.078 | 0.079 | 0.256 | 0.00 | 0.07 0.27 0.20 - - - |  |
| Kelvin–Helmholtz | 0.003835 | base (1-D rules, no net) | 258 | 0.493 | 0.493 | 0.670 | 0.00 | 0.24 0.70 0.35 0.57 0.48 0.55 |  |
| Kelvin–Helmholtz | 0.003835 | + learned start | 368 | 0.464 | 0.464 | 0.551 | 0.00 | 0.16 0.44 0.25 0.49 0.37 0.52 |  |
| Kelvin–Helmholtz | 0.003835 | + learned start + pass correction | 379 | 0.468 | 0.467 | 0.575 | 0.00 | 0.17 0.42 0.26 0.49 0.37 0.51 |  |
| Kelvin–Helmholtz | 0.003835 | + pass correction (in-loop) | 260 | 0.473 | 0.482 | 0.572 | 0.00 | 0.34 0.43 0.36 0.55 0.49 0.54 |  |
| Kelvin–Helmholtz | 0.003835 | + pass correction, Newton-increment target | 260 | 0.473 | 0.482 | 0.572 | 0.00 | 0.33 0.43 0.36 0.55 0.49 0.54 |  |
| Kelvin–Helmholtz | 0.003835 | + pass correction, exact target, offline | 260 | 0.473 | 0.482 | 0.572 | 0.00 | 0.34 0.43 0.36 0.55 0.49 0.54 |  |
| Kelvin–Helmholtz | 0.005681 | base (1-D rules, no net) | 1398 | 0.924 | 0.924 | 0.949 | 0.00 | 0.44 0.67 0.56 0.73 0.71 0.79 | pass_cap (0.94); pass_cap (0.94); pass_cap (0.94) |
| Kelvin–Helmholtz | 0.005681 | + learned start | 2658 | 0.930 | 0.930 | 0.953 | 0.00 | 0.36 0.60 0.56 0.68 0.69 0.75 | pass_cap (0.93); pass_cap (0.94); pass_cap (0.94); pass_cap (0.93); pass_cap (0.94); pass_cap (0.94) (+18) |
| Kelvin–Helmholtz | 0.005681 | + learned start + pass correction | 410 | 0.941 | 0.938 | 0.961 | 0.00 | 0.46 0.59 0.61 0.67 0.69 0.73 | pass_cap (0.97); pass_cap (0.96); pass_cap (0.97) |
| Kelvin–Helmholtz | 0.005681 | + pass correction (in-loop) | 410 | 0.941 | 0.938 | 0.961 | 0.00 | 0.46 0.59 0.61 0.67 0.69 0.73 | pass_cap (0.97); pass_cap (0.96); pass_cap (0.97) |
| Kelvin–Helmholtz | 0.005681 | + pass correction, Newton-increment target | 347 | 0.939 | 0.936 | 0.958 | 0.00 | 0.48 0.57 0.62 0.69 0.69 0.73 | pass_cap (0.95); pass_cap (0.96); pass_cap (0.98) |
| Kelvin–Helmholtz | 0.005681 | + pass correction, exact target, offline | 410 | 0.941 | 0.938 | 0.961 | 0.00 | 0.46 0.59 0.61 0.67 0.69 0.73 | pass_cap (0.97); pass_cap (0.96); pass_cap (0.97) |
| Kelvin–Helmholtz | 0.007669 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.007669 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.007669 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.007669 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.007669 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.007669 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.009586 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.0118 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Kelvin–Helmholtz | 0.01534 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.00102 | base (1-D rules, no net) | 158 | 0.051 | 0.051 | 0.051 | 0.00 | 0.05 - - - - - |  |
| Taylor–Green | 0.00102 | + learned start | 530 | 0.045 | 0.045 | 0.084 | 0.00 | 0.02 0.08 0.05 - - - |  |
| Taylor–Green | 0.00102 | + learned start + pass correction | 530 | 0.045 | 0.045 | 0.084 | 0.00 | 0.02 0.08 0.05 - - - |  |
| Taylor–Green | 0.00102 | + pass correction (in-loop) | 158 | 0.051 | 0.051 | 0.051 | 0.00 | 0.05 - - - - - |  |
| Taylor–Green | 0.00102 | + pass correction, Newton-increment target | 158 | 0.051 | 0.051 | 0.051 | 0.00 | 0.05 - - - - - |  |
| Taylor–Green | 0.00102 | + pass correction, exact target, offline | 158 | 0.051 | 0.051 | 0.051 | 0.00 | 0.05 - - - - - |  |
| Taylor–Green | 0.00204 | base (1-D rules, no net) | 98 | 0.072 | 0.072 | 0.094 | 0.00 | 0.07 - - - - - |  |
| Taylor–Green | 0.00204 | + learned start | 306 | 0.090 | 0.090 | 0.163 | 0.00 | 0.04 0.16 0.09 - - - |  |
| Taylor–Green | 0.00204 | + learned start + pass correction | 306 | 0.090 | 0.090 | 0.163 | 0.00 | 0.04 0.16 0.09 - - - |  |
| Taylor–Green | 0.00204 | + pass correction (in-loop) | 98 | 0.072 | 0.072 | 0.094 | 0.00 | 0.07 - - - - - |  |
| Taylor–Green | 0.00204 | + pass correction, Newton-increment target | 98 | 0.072 | 0.072 | 0.094 | 0.00 | 0.07 - - - - - |  |
| Taylor–Green | 0.00204 | + pass correction, exact target, offline | 98 | 0.072 | 0.072 | 0.094 | 0.00 | 0.07 - - - - - |  |
| Taylor–Green | 0.00408 | base (1-D rules, no net) | 112 | 0.316 | 0.316 | 0.391 | 0.00 | 0.24 0.32 0.39 0.36 - - |  |
| Taylor–Green | 0.00408 | + learned start | 235 | 0.268 | 0.268 | 0.347 | 0.00 | 0.08 0.29 0.19 0.34 0.24 0.35 |  |
| Taylor–Green | 0.00408 | + learned start + pass correction | 236 | 0.259 | 0.260 | 0.345 | 0.00 | 0.09 0.28 0.20 0.34 0.25 0.35 |  |
| Taylor–Green | 0.00408 | + pass correction (in-loop) | 117 | 0.280 | 0.289 | 0.386 | 0.00 | 0.29 0.28 0.38 0.36 - - |  |
| Taylor–Green | 0.00408 | + pass correction, Newton-increment target | 117 | 0.280 | 0.289 | 0.386 | 0.00 | 0.29 0.28 0.38 0.36 - - |  |
| Taylor–Green | 0.00408 | + pass correction, exact target, offline | 117 | 0.280 | 0.289 | 0.386 | 0.00 | 0.29 0.28 0.38 0.36 - - |  |
| Taylor–Green | 0.00816 | base (1-D rules, no net) | 477 | 0.865 | 0.865 | 0.888 | 0.00 | 0.65 0.62 0.72 0.73 0.77 0.79 |  |
| Taylor–Green | 0.00816 | + learned start | 573 | 0.867 | 0.867 | 0.892 | 0.00 | 0.20 0.49 0.50 0.57 0.62 0.66 |  |
| Taylor–Green | 0.00816 | + learned start + pass correction | 839 | 0.909 | 0.911 | 0.961 | 0.00 | 0.22 0.44 0.50 0.57 0.62 0.66 | rate_fallback_to_rational (0.98); pass_cap (0.97) |
| Taylor–Green | 0.00816 | + pass correction (in-loop) | 564 | 0.895 | 0.896 | 0.946 | 0.00 | 0.65 0.60 0.72 0.73 0.77 0.79 |  |
| Taylor–Green | 0.00816 | + pass correction, Newton-increment target | 521 | 0.886 | 0.886 | 0.934 | 0.00 | 0.65 0.60 0.72 0.73 0.77 0.79 |  |
| Taylor–Green | 0.00816 | + pass correction, exact target, offline | 564 | 0.895 | 0.896 | 0.946 | 0.00 | 0.65 0.60 0.72 0.73 0.77 0.79 |  |
| Taylor–Green | 0.0102 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0102 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0102 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0102 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0102 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0102 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01255 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.01632 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | base (1-D rules, no net) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | + learned start | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | + learned start + pass correction | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | + pass correction (in-loop) | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | + pass correction, Newton-increment target | 0 | - | - | - | - | - - - - - - |  |
| Taylor–Green | 0.0204 | + pass correction, exact target, offline | 0 | - | - | - | - | - - - - - - |  |
| strong heater | 0.0003152 | base (1-D rules, no net) | 123 | 0.002 | 0.002 | 0.002 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0003152 | + learned start | 231 | 0.011 | 0.011 | 0.039 | 0.00 | 0.01 0.00 - - - - |  |
| strong heater | 0.0003152 | + learned start + pass correction | 231 | 0.011 | 0.011 | 0.039 | 0.00 | 0.01 0.00 - - - - |  |
| strong heater | 0.0003152 | + pass correction (in-loop) | 123 | 0.002 | 0.002 | 0.002 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0003152 | + pass correction, Newton-increment target | 123 | 0.002 | 0.002 | 0.002 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0003152 | + pass correction, exact target, offline | 123 | 0.002 | 0.002 | 0.002 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0006305 | base (1-D rules, no net) | 61 | 0.004 | 0.004 | 0.004 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0006305 | + learned start | 117 | 0.022 | 0.022 | 0.051 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.0006305 | + learned start + pass correction | 117 | 0.022 | 0.022 | 0.051 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.0006305 | + pass correction (in-loop) | 61 | 0.004 | 0.004 | 0.004 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0006305 | + pass correction, Newton-increment target | 61 | 0.004 | 0.004 | 0.004 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.0006305 | + pass correction, exact target, offline | 61 | 0.004 | 0.004 | 0.004 | 0.00 | 0.00 - - - - - |  |
| strong heater | 0.001261 | base (1-D rules, no net) | 31 | 0.008 | 0.008 | 0.008 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001261 | + learned start | 57 | 0.048 | 0.048 | 0.121 | 0.00 | 0.04 0.13 0.05 - - - |  |
| strong heater | 0.001261 | + learned start + pass correction | 59 | 0.049 | 0.054 | 0.205 | 0.00 | 0.05 0.12 0.07 - - - |  |
| strong heater | 0.001261 | + pass correction (in-loop) | 31 | 0.008 | 0.008 | 0.008 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001261 | + pass correction, Newton-increment target | 31 | 0.008 | 0.008 | 0.008 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001261 | + pass correction, exact target, offline | 31 | 0.008 | 0.008 | 0.008 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001891 | base (1-D rules, no net) | 21 | 0.012 | 0.012 | 0.041 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001891 | + learned start | 49 | 0.093 | 0.093 | 0.408 | 0.00 | 0.08 0.41 0.08 - - - |  |
| strong heater | 0.001891 | + learned start + pass correction | 48 | 0.110 | 0.131 | 0.401 | 0.00 | 0.09 0.37 0.13 0.04 - - |  |
| strong heater | 0.001891 | + pass correction (in-loop) | 21 | 0.012 | 0.012 | 0.041 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001891 | + pass correction, Newton-increment target | 21 | 0.012 | 0.012 | 0.041 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.001891 | + pass correction, exact target, offline | 21 | 0.012 | 0.012 | 0.041 | 0.00 | 0.01 - - - - - |  |
| strong heater | 0.002522 | base (1-D rules, no net) | 23 | 0.017 | 0.017 | 0.042 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.002522 | + learned start | 36 | 0.167 | 0.167 | 0.516 | 0.00 | 0.10 0.32 0.19 0.14 - - |  |
| strong heater | 0.002522 | + learned start + pass correction | 41 | 0.176 | 0.199 | 0.534 | 0.00 | 0.11 0.30 0.20 0.28 0.63 - | rate_fallback_to_rational (1.37) |
| strong heater | 0.002522 | + pass correction (in-loop) | 23 | 0.017 | 0.017 | 0.042 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.002522 | + pass correction, Newton-increment target | 23 | 0.017 | 0.017 | 0.042 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.002522 | + pass correction, exact target, offline | 23 | 0.017 | 0.017 | 0.042 | 0.00 | 0.02 0.01 - - - - |  |
| strong heater | 0.003439 | base (1-D rules, no net) | 17 | 0.027 | 0.027 | 0.175 | 0.00 | 0.03 0.02 - - - - |  |
| strong heater | 0.003439 | + learned start | 31 | 0.271 | 0.271 | 0.694 | 0.00 | 0.29 0.46 0.38 0.22 0.26 - |  |
| strong heater | 0.003439 | + learned start + pass correction | 45 | 0.444 | 0.464 | 0.731 | 0.00 | 0.33 0.46 0.48 0.35 0.46 0.51 | rate_gt1 (1.04) |
| strong heater | 0.003439 | + pass correction (in-loop) | 17 | 0.027 | 0.027 | 0.175 | 0.00 | 0.03 0.02 - - - - |  |
| strong heater | 0.003439 | + pass correction, Newton-increment target | 17 | 0.027 | 0.027 | 0.175 | 0.00 | 0.03 0.02 - - - - |  |
| strong heater | 0.003439 | + pass correction, exact target, offline | 17 | 0.027 | 0.027 | 0.175 | 0.00 | 0.03 0.02 - - - - |  |
| strong heater | 0.004729 | base (1-D rules, no net) | 10 | 0.041 | 0.041 | 0.045 | 0.00 | 0.04 - - - - - |  |
| strong heater | 0.004729 | + learned start | 16 | 0.087 | 0.074 | 0.442 | 0.00 | 0.07 - - - - - | rate_fallback_to_rational (1.08); rate_fallback_to_rational (1.09) |
| strong heater | 0.004729 | + learned start + pass correction | 27 | 0.440 | 0.302 | 0.589 | 0.00 | 0.24 0.18 0.45 0.48 0.63 - | rate_fallback_to_rational (1.09); rate_fallback_to_rational (1.06); rate_gt1 (1.00) |
| strong heater | 0.004729 | + pass correction (in-loop) | 10 | 0.041 | 0.041 | 0.045 | 0.00 | 0.04 - - - - - |  |
| strong heater | 0.004729 | + pass correction, Newton-increment target | 10 | 0.041 | 0.041 | 0.045 | 0.00 | 0.04 - - - - - |  |
| strong heater | 0.004729 | + pass correction, exact target, offline | 10 | 0.041 | 0.041 | 0.045 | 0.00 | 0.04 - - - - - |  |
| weak heater | 0.00156 | base (1-D rules, no net) | 63 | 0.009 | 0.009 | 0.010 | 0.00 | 0.01 - - - - - |  |
| weak heater | 0.00156 | + learned start | 117 | 0.018 | 0.018 | 0.060 | 0.00 | 0.02 0.01 - - - - |  |
| weak heater | 0.00156 | + learned start + pass correction | 117 | 0.018 | 0.018 | 0.060 | 0.00 | 0.02 0.01 - - - - |  |
| weak heater | 0.00156 | + pass correction (in-loop) | 63 | 0.009 | 0.009 | 0.010 | 0.00 | 0.01 - - - - - |  |
| weak heater | 0.00156 | + pass correction, Newton-increment target | 63 | 0.009 | 0.009 | 0.010 | 0.00 | 0.01 - - - - - |  |
| weak heater | 0.00156 | + pass correction, exact target, offline | 63 | 0.009 | 0.009 | 0.010 | 0.00 | 0.01 - - - - - |  |
| weak heater | 0.00312 | base (1-D rules, no net) | 53 | 0.018 | 0.018 | 0.061 | 0.00 | 0.02 - - - - - |  |
| weak heater | 0.00312 | + learned start | 59 | 0.083 | 0.083 | 0.142 | 0.00 | 0.07 0.39 0.09 - - - |  |
| weak heater | 0.00312 | + learned start + pass correction | 59 | 0.083 | 0.083 | 0.142 | 0.00 | 0.07 0.39 0.13 - - - |  |
| weak heater | 0.00312 | + pass correction (in-loop) | 53 | 0.018 | 0.018 | 0.061 | 0.00 | 0.02 - - - - - |  |
| weak heater | 0.00312 | + pass correction, Newton-increment target | 53 | 0.018 | 0.018 | 0.061 | 0.00 | 0.02 - - - - - |  |
| weak heater | 0.00312 | + pass correction, exact target, offline | 53 | 0.018 | 0.018 | 0.061 | 0.00 | 0.02 - - - - - |  |
| weak heater | 0.00624 | base (1-D rules, no net) | 24 | 0.040 | 0.040 | 0.053 | 0.00 | 0.04 - - - - - |  |
| weak heater | 0.00624 | + learned start | 40 | 0.208 | 0.208 | 0.840 | 0.00 | 0.21 0.82 0.17 - - - |  |
| weak heater | 0.00624 | + learned start + pass correction | 40 | 0.182 | 0.229 | 0.778 | 0.00 | 0.18 0.76 0.21 - - - |  |
| weak heater | 0.00624 | + pass correction (in-loop) | 24 | 0.040 | 0.040 | 0.053 | 0.00 | 0.04 - - - - - |  |
| weak heater | 0.00624 | + pass correction, Newton-increment target | 24 | 0.040 | 0.040 | 0.053 | 0.00 | 0.04 - - - - - |  |
| weak heater | 0.00624 | + pass correction, exact target, offline | 24 | 0.040 | 0.040 | 0.053 | 0.00 | 0.04 - - - - - |  |
| weak heater | 0.00936 | base (1-D rules, no net) | 14 | 0.063 | 0.063 | 0.074 | 0.00 | 0.06 - - - - - |  |
| weak heater | 0.00936 | + learned start | 27 | 0.299 | 0.175 | 0.693 | 0.00 | 0.08 0.94 0.30 0.69 0.45 - | rate_fallback_to_rational (1.17); rate_fallback_to_rational (1.19); rate_fallback_to_rational (1.10) |
| weak heater | 0.00936 | + learned start + pass correction | 35 | 0.410 | 0.413 | 0.800 | 0.00 | 0.27 0.44 0.43 0.59 0.66 0.48 | rate_fallback_to_rational (1.16); rate_fallback_to_rational (1.15) |
| weak heater | 0.00936 | + pass correction (in-loop) | 14 | 0.063 | 0.063 | 0.074 | 0.00 | 0.06 - - - - - |  |
| weak heater | 0.00936 | + pass correction, Newton-increment target | 14 | 0.063 | 0.063 | 0.074 | 0.00 | 0.06 - - - - - |  |
| weak heater | 0.00936 | + pass correction, exact target, offline | 14 | 0.063 | 0.063 | 0.074 | 0.00 | 0.06 - - - - - |  |
| weak heater | 0.0117 | base (1-D rules, no net) | 10 | 0.082 | 0.082 | 0.087 | 0.00 | 0.08 - - - - - |  |
| weak heater | 0.0117 | + learned start | 20 | 0.428 | 0.331 | 0.769 | 0.00 | 0.09 0.77 0.33 0.95 0.43 - | rate_fallback_to_rational (1.43); rate_fallback_to_rational (1.51) |
| weak heater | 0.0117 | + learned start + pass correction | 24 | 0.330 | 0.274 | 0.772 | 0.00 | 0.27 0.12 0.34 0.90 0.50 0.71 | rate_fallback_to_rational (1.18); rate_fallback_to_rational (1.36) |
| weak heater | 0.0117 | + pass correction (in-loop) | 10 | 0.082 | 0.082 | 0.087 | 0.00 | 0.08 - - - - - |  |
| weak heater | 0.0117 | + pass correction, Newton-increment target | 10 | 0.082 | 0.082 | 0.087 | 0.00 | 0.08 - - - - - |  |
| weak heater | 0.0117 | + pass correction, exact target, offline | 10 | 0.082 | 0.082 | 0.087 | 0.00 | 0.08 - - - - - |  |
| weak heater | 0.01872 | base (1-D rules, no net) | 6 | 0.200 | 0.200 | 0.255 | 0.00 | 0.15 0.25 - - - - |  |
| weak heater | 0.01872 | + learned start | 9 | 0.248 | 0.240 | 0.276 | 0.00 | 0.16 0.25 - - - - | rate_fallback_to_rational (1.84) |
| weak heater | 0.01872 | + learned start + pass correction | 3 | 0.200 | 0.200 | 0.240 | 0.00 | 0.16 0.24 - - - - |  |
| weak heater | 0.01872 | + pass correction (in-loop) | 6 | 0.200 | 0.200 | 0.255 | 0.00 | 0.16 0.25 - - - - |  |
| weak heater | 0.01872 | + pass correction, Newton-increment target | 6 | 0.200 | 0.200 | 0.256 | 0.00 | 0.16 0.25 - - - - |  |
| weak heater | 0.01872 | + pass correction, exact target, offline | 6 | 0.200 | 0.200 | 0.255 | 0.00 | 0.16 0.25 - - - - |  |

## 3. Cost at equal error against the base arm (arm's C interpolated at base's error, log-log along the arm's own stable ladder; < 1 = cheaper)

| case | dt (base rung) | base error | + learned start | + pass correction (in-loop) | + learned start + pass correction | + pass correction, Newton-increment target | + pass correction, exact target, offline |
|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | 0.0009586 | 8.34e-09 | 1.47 | 1.00 | 1.47 | 1.00 | 1.00 |
| Kelvin–Helmholtz | 0.001917 | 3.32e-08 | 1.66 | 1.01 | 1.67 | 1.01 | 1.01 |
| Kelvin–Helmholtz | 0.003835 | 1.37e-07 | 1.34 | 1.02 | 1.38 | 1.02 | 1.02 |
| Kelvin–Helmholtz | 0.005681 | 2.97e-07 | 1.85 | 0.50 | 0.50 | 0.48 | 0.50 |
| Kelvin–Helmholtz | 0.007669 | 3.39e-07 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Kelvin–Helmholtz | 0.009586 | 6.23e-07 | 1.00 | 1.01 | 1.01 | 1.01 | 1.01 |
| Kelvin–Helmholtz | 0.0118 | 7.62e-07 | 1.00 | 1.01 | 1.01 | 1.01 | 1.01 |
| Kelvin–Helmholtz | 0.01534 | 5.02e-07 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Taylor–Green | 0.00102 | 2.64e-10 | not bracketed | 1.00 | not bracketed | 1.00 | 1.00 |
| Taylor–Green | 0.00204 | 1.04e-09 | 2.08 | 1.00 | 2.08 | 1.00 | 1.00 |
| Taylor–Green | 0.00408 | 4.18e-09 | 1.63 | 1.04 | 1.63 | 1.04 | 1.04 |
| Taylor–Green | 0.00816 | 2.89e-08 | 1.21 | 1.37 | 1.86 | 1.30 | 1.37 |
| Taylor–Green | 0.0102 | 6.99e-08 | 1.00 | 1.01 | 1.01 | 1.01 | 1.01 |
| Taylor–Green | 0.01255 | 1.25e-07 | 1.00 | 1.01 | 1.01 | 1.01 | 1.01 |
| Taylor–Green | 0.01632 | 2.95e-07 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Taylor–Green | 0.0204 | 3.02e-07 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| strong heater | 0.0003152 | 1.09e-05 | not bracketed | 1.00 | not bracketed | 1.00 | 1.00 |
| strong heater | 0.0006305 | 2.05e-05 | 1.39 | 1.00 | 1.39 | 1.00 | 1.00 |
| strong heater | 0.001261 | 3.86e-05 | 1.69 | 1.00 | 1.85 | 1.00 | 1.00 |
| strong heater | 0.001891 | 5.86e-05 | 1.70 | 1.00 | 1.69 | 1.00 | 1.00 |
| strong heater | 0.002522 | 7.93e-05 | 1.48 | 1.00 | 1.59 | 1.00 | 1.00 |
| strong heater | 0.003439 | 0.000102 | 1.56 | 1.00 | 1.93 | 1.00 | 1.00 |
| strong heater | 0.004729 | 0.000134 | 1.28 | 1.00 | not bracketed | 1.00 | 1.00 |
| weak heater | 0.00156 | 5.68e-05 | 1.38 | 1.00 | 1.38 | 1.00 | 1.00 |
| weak heater | 0.00312 | 0.00012 | 1.25 | 1.00 | 1.25 | 1.00 | 1.00 |
| weak heater | 0.00624 | 0.000205 | 1.43 | 1.00 | 1.43 | 1.00 | 1.00 |
| weak heater | 0.00936 | 0.000269 | 1.39 | 1.00 | 1.61 | 1.00 | 1.00 |
| weak heater | 0.0117 | 0.00034 | 1.31 | 1.00 | 1.42 | 1.00 | 1.00 |
| weak heater | 0.01872 | 0.000458 | 1.08 | 1.01 | not bracketed | 1.01 | 1.01 |

## 4. Cost to reach a tolerance: the cheapest stable run with error at T ≤ τ (C, and its dt)

| case | method | error ≤ 1e-04 | error ≤ 1e-05 | error ≤ 1e-06 | error ≤ 1e-07 | error ≤ 1e-08 |
|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | base (1-D rules, no net) | 3292 (dt 0.0118) | 3292 (dt 0.0118) | 3292 (dt 0.0118) | 3759 (dt 0.00192) | 6451 (dt 0.000959) |
| Kelvin–Helmholtz | + learned start | 3292 (dt 0.0118) | 3292 (dt 0.0118) | 3292 (dt 0.0118) | 6246 (dt 0.00192) | 9463 (dt 0.000959) |
| Kelvin–Helmholtz | + pass correction (in-loop) | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3797 (dt 0.00192) | 6451 (dt 0.000959) |
| Kelvin–Helmholtz | + learned start + pass correction | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 6278 (dt 0.00192) | 9463 (dt 0.000959) |
| Kelvin–Helmholtz | + pass correction, Newton-increment target | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3796 (dt 0.00192) | 6451 (dt 0.000959) |
| Kelvin–Helmholtz | + pass correction, exact target, offline | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3318 (dt 0.0118) | 3796 (dt 0.00192) | 6451 (dt 0.000959) |
| Kelvin–Helmholtz | RK3 | 620.3 (dt 0.000767) | 620.3 (dt 0.000767) | 620.3 (dt 0.000767) | 620.3 (dt 0.000767) | 828.1 (dt 0.000574) |
| Kelvin–Helmholtz | ARK3 | 775.7 (dt 0.00383) | 775.7 (dt 0.00383) | 775.7 (dt 0.00383) | 1405 (dt 0.00192) | - |
| Taylor–Green | base (1-D rules, no net) | 2162 (dt 0.0163) | 2162 (dt 0.0163) | 2162 (dt 0.0163) | 2313 (dt 0.00408) | 2313 (dt 0.00408) |
| Taylor–Green | + learned start | 2162 (dt 0.0163) | 2162 (dt 0.0163) | 2162 (dt 0.0163) | 3683 (dt 0.00408) | 3683 (dt 0.00408) |
| Taylor–Green | + pass correction (in-loop) | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2381 (dt 0.00408) | 2381 (dt 0.00408) |
| Taylor–Green | + learned start + pass correction | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 3733 (dt 0.00408) | 3733 (dt 0.00408) |
| Taylor–Green | + pass correction, Newton-increment target | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2381 (dt 0.00408) | 2381 (dt 0.00408) |
| Taylor–Green | + pass correction, exact target, offline | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2168 (dt 0.0163) | 2381 (dt 0.00408) | 2381 (dt 0.00408) |
| Taylor–Green | RK3 | 618.7 (dt 0.000816) | 618.7 (dt 0.000816) | 618.7 (dt 0.000816) | 618.7 (dt 0.000816) | 618.7 (dt 0.000816) |
| Taylor–Green | ARK3 | 770.4 (dt 0.00408) | 770.4 (dt 0.00408) | 770.4 (dt 0.00408) | 770.4 (dt 0.00408) | 1398 (dt 0.00204) |
| strong heater | base (1-D rules, no net) | 934.1 (dt 0.00252) | - | - | - | - |
| strong heater | + learned start | 1382 (dt 0.00252) | - | - | - | - |
| strong heater | + pass correction (in-loop) | 934.1 (dt 0.00252) | - | - | - | - |
| strong heater | + learned start + pass correction | 1486 (dt 0.00252) | - | - | - | - |
| strong heater | + pass correction, Newton-increment target | 934.1 (dt 0.00252) | - | - | - | - |
| strong heater | + pass correction, exact target, offline | 934.1 (dt 0.00252) | - | - | - | - |
| strong heater | RK3 | 3507 (dt 3.34e-05) | 3507 (dt 3.34e-05) | 3507 (dt 3.34e-05) | - | - |
| strong heater | ARK3 | 775.7 (dt 0.00126) | - | - | - | - |
| weak heater | base (1-D rules, no net) | 2388 (dt 0.00156) | - | - | - | - |
| weak heater | + learned start | 3317 (dt 0.00156) | - | - | - | - |
| weak heater | + pass correction (in-loop) | 2388 (dt 0.00156) | - | - | - | - |
| weak heater | + learned start + pass correction | 3317 (dt 0.00156) | - | - | - | - |
| weak heater | + pass correction, Newton-increment target | 2388 (dt 0.00156) | - | - | - | - |
| weak heater | + pass correction, exact target, offline | 2388 (dt 0.00156) | - | - | - | - |
| weak heater | RK3 | 1567 (dt 0.000185) | 1567 (dt 0.000185) | - | - | - |
| weak heater | ARK3 | 1228 (dt 0.00156) | - | - | - | - |

## 5. A-priori tables (val / test samples)

### nn1.json

| model | split | case | dt_dir | dt | n | n_nonfinite | target | rho_median | rho_p90 | a_median | a_p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nn1 | val | TGVm_64 | dt0p002731 | 0.00273 | 6 | 0 | (u* - u_R)/s | 8.75e+03 | 1.2e+04 | 8.75e+03 | 1.2e+04 |
| nn1 | val | TGVm_64 | dt0p005461 | 0.00546 | 6 | 0 | (u* - u_R)/s | 563 | 807 | 563 | 807 |
| nn1 | val | TGVm_64 | dt0p007646 | 0.00765 | 6 | 0 | (u* - u_R)/s | 152 | 227 | 152 | 227 |
| nn1 | val | TGVm_64 | dt0p00983 | 0.00983 | 6 | 0 | (u* - u_R)/s | 58.7 | 90.5 | 58.7 | 90.6 |
| nn1 | val | TGVm_64 | dt0p01311 | 0.0131 | 6 | 0 | (u* - u_R)/s | 20.5 | 32.5 | 20.5 | 32.5 |
| nn1 | val | TGVm_64 | dt0p01638 | 0.0164 | 6 | 0 | (u* - u_R)/s | 9.36 | 15 | 9.33 | 15 |
| nn1 | val | TGVm_64 | dt0p02184 | 0.0218 | 6 | 0 | (u* - u_R)/s | 3.65 | 5.67 | 3.53 | 5.6 |
| nn1 | test | H1_64 | dt0p00126 | 0.00126 | 3 | 0 | (u* - u_R)/s | 1.71 | 1.77 | 1.39 | 1.46 |
| nn1 | test | H1_64 | dt0p00252 | 0.00252 | 4 | 0 | (u* - u_R)/s | 1.31 | 1.38 | 0.845 | 0.955 |
| nn1 | test | KHr_64 | dt0p001917 | 0.00192 | 4 | 0 | (u* - u_R)/s | 131 | 223 | 131 | 223 |
| nn1 | test | KHr_64 | dt0p003835 | 0.00383 | 4 | 0 | (u* - u_R)/s | 42 | 61.6 | 42 | 61.7 |
| nn1 | test | KHr_64 | dt0p005368 | 0.00537 | 4 | 0 | (u* - u_R)/s | 17.9 | 28.8 | 17.9 | 28.8 |
| nn1 | test | KHr_64 | dt0p006902 | 0.0069 | 4 | 0 | (u* - u_R)/s | 8.23 | 15.7 | 8.22 | 15.7 |
| nn1 | test | KHr_64 | dt0p009586 | 0.00959 | 4 | 0 | (u* - u_R)/s | 3.53 | 6.33 | 3.44 | 6.32 |
| nn1 | test | KHr_64 | dt0p01189 | 0.0119 | 4 | 0 | (u* - u_R)/s | 2.43 | 3.61 | 2.32 | 3.54 |
| nn1 | test | KHr_64 | dt0p01572 | 0.0157 | 4 | 0 | (u* - u_R)/s | 1.66 | 1.94 | 1.5 | 1.79 |
| nn1 | test | Q1a_64 | dt0p003151 | 0.00315 | 1 | 0 | (u* - u_R)/s | 1.23 | 1.23 | 0.719 | 0.719 |
| nn1 | test | Q1a_64 | dt0p006209 | 0.00621 | 4 | 0 | (u* - u_R)/s | 1.1 | 1.14 | 0.462 | 0.53 |
| nn1 | test | Q1a_64 | dt0p01242 | 0.0124 | 4 | 0 | (u* - u_R)/s | 1.05 | 1.06 | 0.326 | 0.342 |
| nn1 | test | TGVL_64 | dt0p002856 | 0.00286 | 4 | 0 | (u* - u_R)/s | 1.02e+03 | 1.57e+03 | 1.02e+03 | 1.57e+03 |
| nn1 | test | TGVL_64 | dt0p005712 | 0.00571 | 4 | 0 | (u* - u_R)/s | 289 | 434 | 289 | 434 |
| nn1 | test | TGVL_64 | dt0p00816 | 0.00816 | 4 | 0 | (u* - u_R)/s | 111 | 219 | 111 | 219 |
| nn1 | test | TGVL_64 | dt0p0102 | 0.0102 | 4 | 0 | (u* - u_R)/s | 50.8 | 119 | 50.8 | 119 |
| nn1 | test | TGVL_64 | dt0p01387 | 0.0139 | 4 | 0 | (u* - u_R)/s | 16.7 | 44.6 | 16.7 | 44.6 |
| nn1 | test | TGVL_64 | dt0p01714 | 0.0171 | 4 | 0 | (u* - u_R)/s | 8.25 | 21.8 | 8.17 | 21.8 |
| nn1 | test | TGVL_64 | dt0p02326 | 0.0233 | 4 | 0 | (u* - u_R)/s | 3.62 | 8.21 | 3.46 | 8.15 |

### nn2_inloop.json

| model | split | case | dt_dir | dt | n | n_nonfinite | target | eps_median | eps_p90 | eps_amp_median | eps_amp_p90 | top_shell_median | top_shell_p90 | q_D_median | q_D_p90 | eps_vs_newton_median | eps_vs_newton_p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nn2_inloop | val | TGVm_64 | dt0p002731 | 0.00273 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.02 | 1 | 1.01 | 0.103 | 0.135 | 1 | 1.02 |
| nn2_inloop | val | TGVm_64 | dt0p005461 | 0.00546 | 30 | 0 | exact | 1 | 1.03 | 1 | 1.02 | 1 | 1.03 | 0.209 | 0.311 | 1.01 | 1.03 |
| nn2_inloop | val | TGVm_64 | dt0p007646 | 0.00765 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 8.17 | 0.294 | 0.468 | 1.01 | 1.02 |
| nn2_inloop | val | TGVm_64 | dt0p00983 | 0.00983 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 7.97 | 0.377 | 0.606 | 1.01 | 1.02 |
| nn2_inloop | val | TGVm_64 | dt0p01311 | 0.0131 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 5.66 | 0.494 | 0.774 | 1.01 | 1.02 |
| nn2_inloop | val | TGVm_64 | dt0p01638 | 0.0164 | 30 | 0 | exact | 1 | 1.02 | 1 | 1 | 1 | 4.4 | 0.605 | 0.934 | 1.01 | 1.02 |
| nn2_inloop | val | TGVm_64 | dt0p02184 | 0.0218 | 30 | 0 | exact | 1 | 1.02 | 1 | 1 | 1 | 3.02 | 0.749 | 1.05 | 1.01 | 1.02 |
| nn2_inloop | test | H1_64 | dt0p00126 | 0.00126 | 15 | 0 | exact | 1.04 | 1.08 | 1.04 | 1.08 | 1 | 1.01 | 0.00859 | 0.00993 | 1.04 | 1.08 |
| nn2_inloop | test | H1_64 | dt0p00252 | 0.00252 | 20 | 0 | exact | 1.03 | 2.43 | 1.03 | 2.49 | 1.01 | 2.23 | 0.0187 | 1.37 | 1.03 | 4.84 |
| nn2_inloop | test | KHr_64 | dt0p001917 | 0.00192 | 20 | 0 | exact | 1.01 | 1.39 | 1.01 | 1.34 | 1 | 1.01 | 0.116 | 0.714 | 1.01 | 1.27 |
| nn2_inloop | test | KHr_64 | dt0p003835 | 0.00383 | 20 | 0 | exact | 1.01 | 1.25 | 1.01 | 1.23 | 1 | 1.04 | 0.304 | 0.743 | 1.01 | 1.27 |
| nn2_inloop | test | KHr_64 | dt0p005368 | 0.00537 | 20 | 0 | exact | 1.01 | 1.13 | 1.01 | 1.09 | 1 | 1.04 | 0.559 | 1.04 | 1.02 | 1.14 |
| nn2_inloop | test | KHr_64 | dt0p006902 | 0.0069 | 20 | 0 | exact | 1.01 | 1.1 | 1 | 1.06 | 1 | 1.02 | 0.727 | 0.942 | 1.02 | 1.11 |
| nn2_inloop | test | KHr_64 | dt0p009586 | 0.00959 | 20 | 0 | exact | 1.01 | 1.04 | 1 | 1.01 | 1 | 1.02 | 0.991 | 1.27 | 1.01 | 1.05 |
| nn2_inloop | test | KHr_64 | dt0p01189 | 0.0119 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.01 | 1.05 | 1.52 | 1.01 | 1.02 |
| nn2_inloop | test | KHr_64 | dt0p01572 | 0.0157 | 20 | 0 | exact | 1 | 1.01 | 1 | 1 | 1 | 1.01 | 1.37 | 1.85 | 1 | 1.01 |
| nn2_inloop | test | Q1a_64 | dt0p003151 | 0.00315 | 5 | 0 | exact | 1.05 | 1.07 | 1.05 | 1.07 | 1 | 1.01 | 0.0186 | 0.019 | 1.06 | 1.07 |
| nn2_inloop | test | Q1a_64 | dt0p006209 | 0.00621 | 20 | 0 | exact | 1.03 | 1.18 | 1.03 | 1.19 | 1 | 1.06 | 0.0499 | 0.296 | 1.13 | 2.62 |
| nn2_inloop | test | Q1a_64 | dt0p01242 | 0.0124 | 19 | 0 | exact | 1.02 | 1.03 | 1.02 | 1.03 | 1 | 1.01 | 0.0817 | 0.1 | 1.03 | 1.03 |
| nn2_inloop | test | TGVL_64 | dt0p002856 | 0.00286 | 20 | 0 | exact | 1.02 | 1.23 | 1.02 | 1.29 | 1 | 1.01 | 0.125 | 0.293 | 1.02 | 1.24 |
| nn2_inloop | test | TGVL_64 | dt0p005712 | 0.00571 | 20 | 0 | exact | 1.02 | 1.18 | 1.01 | 1.13 | 1 | 1.01 | 0.422 | 0.471 | 1.02 | 1.22 |
| nn2_inloop | test | TGVL_64 | dt0p00816 | 0.00816 | 20 | 0 | exact | 1.02 | 1.07 | 1.01 | 1.04 | 1 | 1.1 | 0.623 | 0.828 | 1.03 | 1.12 |
| nn2_inloop | test | TGVL_64 | dt0p0102 | 0.0102 | 20 | 0 | exact | 1.02 | 1.05 | 1 | 1.02 | 1 | 1.07 | 0.776 | 1.09 | 1.02 | 1.07 |
| nn2_inloop | test | TGVL_64 | dt0p01387 | 0.0139 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.04 | 1.02 | 1.43 | 1.01 | 1.03 |
| nn2_inloop | test | TGVL_64 | dt0p01714 | 0.0171 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 0.999 | 1.02 | 1.1 | 1.79 | 1.01 | 1.02 |
| nn2_inloop | test | TGVL_64 | dt0p02326 | 0.0233 | 20 | 0 | exact | 1 | 1.01 | 1 | 1 | 0.999 | 1 | 1.56 | 2.14 | 1 | 1.01 |

### nn2_offline_exact.json

| model | split | case | dt_dir | dt | n | n_nonfinite | target | eps_median | eps_p90 | eps_amp_median | eps_amp_p90 | top_shell_median | top_shell_p90 | q_D_median | q_D_p90 | eps_vs_newton_median | eps_vs_newton_p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nn2_offline_exact | val | TGVm_64 | dt0p002731 | 0.00273 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.02 | 1 | 1.01 | 0.103 | 0.135 | 1 | 1.02 |
| nn2_offline_exact | val | TGVm_64 | dt0p005461 | 0.00546 | 30 | 0 | exact | 1 | 1.03 | 1 | 1.02 | 1 | 1.03 | 0.209 | 0.311 | 1.01 | 1.03 |
| nn2_offline_exact | val | TGVm_64 | dt0p007646 | 0.00765 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 8.17 | 0.294 | 0.468 | 1.01 | 1.02 |
| nn2_offline_exact | val | TGVm_64 | dt0p00983 | 0.00983 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 7.97 | 0.377 | 0.606 | 1.01 | 1.02 |
| nn2_offline_exact | val | TGVm_64 | dt0p01311 | 0.0131 | 30 | 0 | exact | 1 | 1.02 | 1 | 1.01 | 1 | 5.66 | 0.494 | 0.774 | 1.01 | 1.02 |
| nn2_offline_exact | val | TGVm_64 | dt0p01638 | 0.0164 | 30 | 0 | exact | 1 | 1.02 | 1 | 1 | 1 | 4.4 | 0.605 | 0.934 | 1.01 | 1.02 |
| nn2_offline_exact | val | TGVm_64 | dt0p02184 | 0.0218 | 30 | 0 | exact | 1 | 1.02 | 1 | 1 | 1 | 3.02 | 0.749 | 1.05 | 1.01 | 1.02 |
| nn2_offline_exact | test | H1_64 | dt0p00126 | 0.00126 | 15 | 0 | exact | 1.04 | 1.08 | 1.04 | 1.08 | 1 | 1.01 | 0.00859 | 0.00993 | 1.04 | 1.08 |
| nn2_offline_exact | test | H1_64 | dt0p00252 | 0.00252 | 20 | 0 | exact | 1.03 | 2.43 | 1.03 | 2.49 | 1.01 | 2.23 | 0.0187 | 1.37 | 1.03 | 4.84 |
| nn2_offline_exact | test | KHr_64 | dt0p001917 | 0.00192 | 20 | 0 | exact | 1.01 | 1.39 | 1.01 | 1.34 | 1 | 1.01 | 0.116 | 0.714 | 1.01 | 1.27 |
| nn2_offline_exact | test | KHr_64 | dt0p003835 | 0.00383 | 20 | 0 | exact | 1.01 | 1.25 | 1.01 | 1.23 | 1 | 1.04 | 0.304 | 0.743 | 1.01 | 1.27 |
| nn2_offline_exact | test | KHr_64 | dt0p005368 | 0.00537 | 20 | 0 | exact | 1.01 | 1.13 | 1.01 | 1.09 | 1 | 1.04 | 0.559 | 1.04 | 1.02 | 1.14 |
| nn2_offline_exact | test | KHr_64 | dt0p006902 | 0.0069 | 20 | 0 | exact | 1.01 | 1.1 | 1 | 1.06 | 1 | 1.02 | 0.727 | 0.942 | 1.02 | 1.11 |
| nn2_offline_exact | test | KHr_64 | dt0p009586 | 0.00959 | 20 | 0 | exact | 1.01 | 1.04 | 1 | 1.01 | 1 | 1.02 | 0.991 | 1.27 | 1.01 | 1.05 |
| nn2_offline_exact | test | KHr_64 | dt0p01189 | 0.0119 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.01 | 1.05 | 1.52 | 1.01 | 1.02 |
| nn2_offline_exact | test | KHr_64 | dt0p01572 | 0.0157 | 20 | 0 | exact | 1 | 1.01 | 1 | 1 | 1 | 1.01 | 1.37 | 1.85 | 1 | 1.01 |
| nn2_offline_exact | test | Q1a_64 | dt0p003151 | 0.00315 | 5 | 0 | exact | 1.05 | 1.07 | 1.05 | 1.07 | 1 | 1.01 | 0.0186 | 0.019 | 1.06 | 1.07 |
| nn2_offline_exact | test | Q1a_64 | dt0p006209 | 0.00621 | 20 | 0 | exact | 1.03 | 1.18 | 1.03 | 1.19 | 1 | 1.06 | 0.0499 | 0.296 | 1.13 | 2.62 |
| nn2_offline_exact | test | Q1a_64 | dt0p01242 | 0.0124 | 19 | 0 | exact | 1.02 | 1.03 | 1.02 | 1.03 | 1 | 1.01 | 0.0817 | 0.1 | 1.03 | 1.03 |
| nn2_offline_exact | test | TGVL_64 | dt0p002856 | 0.00286 | 20 | 0 | exact | 1.02 | 1.23 | 1.02 | 1.29 | 1 | 1.01 | 0.125 | 0.293 | 1.02 | 1.24 |
| nn2_offline_exact | test | TGVL_64 | dt0p005712 | 0.00571 | 20 | 0 | exact | 1.02 | 1.18 | 1.01 | 1.13 | 1 | 1.01 | 0.422 | 0.471 | 1.02 | 1.22 |
| nn2_offline_exact | test | TGVL_64 | dt0p00816 | 0.00816 | 20 | 0 | exact | 1.02 | 1.07 | 1.01 | 1.04 | 1 | 1.1 | 0.623 | 0.828 | 1.03 | 1.12 |
| nn2_offline_exact | test | TGVL_64 | dt0p0102 | 0.0102 | 20 | 0 | exact | 1.02 | 1.05 | 1 | 1.02 | 1 | 1.07 | 0.776 | 1.09 | 1.02 | 1.07 |
| nn2_offline_exact | test | TGVL_64 | dt0p01387 | 0.0139 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.04 | 1.02 | 1.43 | 1.01 | 1.03 |
| nn2_offline_exact | test | TGVL_64 | dt0p01714 | 0.0171 | 20 | 0 | exact | 1.01 | 1.02 | 1 | 1.01 | 0.999 | 1.02 | 1.1 | 1.79 | 1.01 | 1.02 |
| nn2_offline_exact | test | TGVL_64 | dt0p02326 | 0.0233 | 20 | 0 | exact | 1 | 1.01 | 1 | 1 | 0.999 | 1 | 1.56 | 2.14 | 1 | 1.01 |

### nn2_offline_newton.json

| model | split | case | dt_dir | dt | n | n_nonfinite | target | eps_median | eps_p90 | eps_amp_median | eps_amp_p90 | top_shell_median | top_shell_p90 | q_D_median | q_D_p90 | eps_vs_newton_median | eps_vs_newton_p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nn2_offline_newton | val | TGVm_64 | dt0p002731 | 0.00273 | 30 | 0 | newton | 1 | 1.02 | 1 | 1.02 | 1 | 1.01 | 0.103 | 0.135 | 1 | 1.02 |
| nn2_offline_newton | val | TGVm_64 | dt0p005461 | 0.00546 | 30 | 0 | newton | 1 | 1.03 | 1 | 1.02 | 1 | 1.03 | 0.209 | 0.311 | 1.01 | 1.03 |
| nn2_offline_newton | val | TGVm_64 | dt0p007646 | 0.00765 | 30 | 0 | newton | 1 | 1.02 | 1 | 1.01 | 1 | 8.28 | 0.294 | 0.468 | 1.01 | 1.02 |
| nn2_offline_newton | val | TGVm_64 | dt0p00983 | 0.00983 | 30 | 0 | newton | 1 | 1.02 | 1 | 1.01 | 1 | 7.97 | 0.377 | 0.606 | 1.01 | 1.02 |
| nn2_offline_newton | val | TGVm_64 | dt0p01311 | 0.0131 | 30 | 0 | newton | 1 | 1.02 | 1 | 1.01 | 1 | 5.62 | 0.494 | 0.774 | 1.01 | 1.02 |
| nn2_offline_newton | val | TGVm_64 | dt0p01638 | 0.0164 | 30 | 0 | newton | 1 | 1.02 | 1 | 1 | 1 | 4.4 | 0.605 | 0.932 | 1.01 | 1.02 |
| nn2_offline_newton | val | TGVm_64 | dt0p02184 | 0.0218 | 30 | 0 | newton | 1 | 1.02 | 1 | 1 | 1 | 3.03 | 0.749 | 1.05 | 1.01 | 1.02 |
| nn2_offline_newton | test | H1_64 | dt0p00126 | 0.00126 | 15 | 0 | newton | 1.04 | 1.08 | 1.04 | 1.08 | 1 | 1.01 | 0.0086 | 0.00993 | 1.05 | 1.08 |
| nn2_offline_newton | test | H1_64 | dt0p00252 | 0.00252 | 20 | 0 | newton | 1.03 | 2.43 | 1.03 | 2.48 | 1.01 | 2.22 | 0.0187 | 1.36 | 1.03 | 4.81 |
| nn2_offline_newton | test | KHr_64 | dt0p001917 | 0.00192 | 20 | 0 | newton | 1.01 | 1.38 | 1.01 | 1.34 | 1 | 1.01 | 0.116 | 0.713 | 1.01 | 1.26 |
| nn2_offline_newton | test | KHr_64 | dt0p003835 | 0.00383 | 20 | 0 | newton | 1.01 | 1.24 | 1.01 | 1.22 | 1 | 1.04 | 0.302 | 0.743 | 1.01 | 1.26 |
| nn2_offline_newton | test | KHr_64 | dt0p005368 | 0.00537 | 20 | 0 | newton | 1.01 | 1.13 | 1.01 | 1.08 | 1 | 1.04 | 0.559 | 1.04 | 1.02 | 1.14 |
| nn2_offline_newton | test | KHr_64 | dt0p006902 | 0.0069 | 20 | 0 | newton | 1.01 | 1.1 | 1 | 1.06 | 1 | 1.02 | 0.727 | 0.942 | 1.01 | 1.11 |
| nn2_offline_newton | test | KHr_64 | dt0p009586 | 0.00959 | 20 | 0 | newton | 1.01 | 1.04 | 1 | 1.01 | 1 | 1.02 | 0.991 | 1.27 | 1.01 | 1.05 |
| nn2_offline_newton | test | KHr_64 | dt0p01189 | 0.0119 | 20 | 0 | newton | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.01 | 1.05 | 1.52 | 1.01 | 1.02 |
| nn2_offline_newton | test | KHr_64 | dt0p01572 | 0.0157 | 20 | 0 | newton | 1 | 1.01 | 1 | 1 | 1 | 1.01 | 1.37 | 1.85 | 1 | 1.01 |
| nn2_offline_newton | test | Q1a_64 | dt0p003151 | 0.00315 | 5 | 0 | newton | 1.05 | 1.07 | 1.05 | 1.07 | 1 | 1.01 | 0.0185 | 0.0189 | 1.06 | 1.07 |
| nn2_offline_newton | test | Q1a_64 | dt0p006209 | 0.00621 | 20 | 0 | newton | 1.03 | 1.19 | 1.03 | 1.19 | 1 | 1.06 | 0.0499 | 0.296 | 1.13 | 2.64 |
| nn2_offline_newton | test | Q1a_64 | dt0p01242 | 0.0124 | 19 | 0 | newton | 1.02 | 1.03 | 1.02 | 1.03 | 1 | 1.01 | 0.0817 | 0.1 | 1.03 | 1.03 |
| nn2_offline_newton | test | TGVL_64 | dt0p002856 | 0.00286 | 20 | 0 | newton | 1.02 | 1.22 | 1.02 | 1.28 | 1 | 1.01 | 0.125 | 0.294 | 1.02 | 1.23 |
| nn2_offline_newton | test | TGVL_64 | dt0p005712 | 0.00571 | 20 | 0 | newton | 1.02 | 1.18 | 1.01 | 1.13 | 1 | 1.01 | 0.422 | 0.471 | 1.02 | 1.22 |
| nn2_offline_newton | test | TGVL_64 | dt0p00816 | 0.00816 | 20 | 0 | newton | 1.02 | 1.07 | 1.01 | 1.04 | 1 | 1.1 | 0.622 | 0.828 | 1.03 | 1.12 |
| nn2_offline_newton | test | TGVL_64 | dt0p0102 | 0.0102 | 20 | 0 | newton | 1.02 | 1.05 | 1 | 1.02 | 1 | 1.07 | 0.776 | 1.09 | 1.02 | 1.07 |
| nn2_offline_newton | test | TGVL_64 | dt0p01387 | 0.0139 | 20 | 0 | newton | 1.01 | 1.02 | 1 | 1.01 | 1 | 1.04 | 1.02 | 1.43 | 1.01 | 1.02 |
| nn2_offline_newton | test | TGVL_64 | dt0p01714 | 0.0171 | 20 | 0 | newton | 1.01 | 1.02 | 1 | 1.01 | 0.999 | 1.02 | 1.1 | 1.79 | 1.01 | 1.02 |
| nn2_offline_newton | test | TGVL_64 | dt0p02326 | 0.0233 | 20 | 0 | newton | 1 | 1.01 | 1 | 1 | 0.999 | 1 | 1.56 | 2.14 | 1 | 1.01 |

### first-pass / post-pass residual checks (one Picard map evaluation per sample)

| net | case | dt | n | median ρ (NN1) | median first-pass ratio (NN1) | median post-pass residual ratio (NN2) | median ε (NN2) |
|---|---|---|---|---|---|---|---|
| nn1 | strong heater | 0.00126 | 3 | 1.71 | 1.72 | - | - |
| nn1 | strong heater | 0.00252 | 4 | 1.31 | 1.31 | - | - |
| nn1 | Kelvin–Helmholtz | 0.001917 | 4 | 131 | 126 | - | - |
| nn1 | Kelvin–Helmholtz | 0.003835 | 4 | 42 | 39.6 | - | - |
| nn1 | weak heater | 0.003151 | 1 | 1.23 | 1.24 | - | - |
| nn1 | weak heater | 0.006209 | 4 | 1.1 | 1.11 | - | - |
| nn1 | weak heater | 0.01242 | 3 | 1.05 | 1.06 | - | - |
| nn1 | Taylor–Green | 0.002856 | 4 | 1.02e+03 | 985 | - | - |
| nn1 | Taylor–Green | 0.005712 | 4 | 289 | 268 | - | - |
| nn1 | Taylor–Green variant | 0.002731 | 6 | 8.75e+03 | 8.9e+03 | - | - |
| nn1 | Taylor–Green variant | 0.005461 | 2 | 148 | 146 | - | - |
| nn2_inloop | strong heater | 0.00126 | 3 | - | - | 1.09 | 1.09 |
| nn2_inloop | Kelvin–Helmholtz | 0.001917 | 3 | - | - | 1.01 | 1.01 |
| nn2_inloop | weak heater | 0.003151 | 2 | - | - | 1.07 | 1.07 |
| nn2_inloop | weak heater | 0.006209 | 1 | - | - | 1.04 | 1.04 |
| nn2_inloop | Taylor–Green | 0.002856 | 3 | - | - | 1.02 | 1.02 |
| nn2_inloop | Taylor–Green variant | 0.002731 | 3 | - | - | 1.02 | 1.02 |
| nn2_offline_exact | strong heater | 0.00126 | 3 | - | - | 1.09 | 1.09 |
| nn2_offline_exact | Kelvin–Helmholtz | 0.001917 | 3 | - | - | 1.01 | 1.01 |
| nn2_offline_exact | weak heater | 0.003151 | 2 | - | - | 1.07 | 1.07 |
| nn2_offline_exact | weak heater | 0.006209 | 1 | - | - | 1.04 | 1.04 |
| nn2_offline_exact | Taylor–Green | 0.002856 | 3 | - | - | 1.02 | 1.02 |
| nn2_offline_exact | Taylor–Green variant | 0.002731 | 3 | - | - | 1.02 | 1.02 |
| nn2_offline_newton | strong heater | 0.00126 | 3 | - | - | 1.09 | 1.09 |
| nn2_offline_newton | Kelvin–Helmholtz | 0.001917 | 3 | - | - | 1.01 | 1.01 |
| nn2_offline_newton | weak heater | 0.003151 | 2 | - | - | 1.07 | 1.07 |
| nn2_offline_newton | weak heater | 0.006209 | 1 | - | - | 1.04 | 1.04 |
| nn2_offline_newton | Taylor–Green | 0.002856 | 3 | - | - | 1.02 | 1.02 |
| nn2_offline_newton | Taylor–Green variant | 0.002731 | 3 | - | - | 1.02 | 1.02 |

## 6. Data and training

### data: strong heater

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.00126 | 3 | 3 | 0.0698 | 114 | 0 | 2.49e-05 | 0.008 |
| 0.00252 | 4 | 4 | 0.14 | 228 | 0 | 8.75e-05 | 0.018 |

### data: hot conduction bump

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 1.615e-06 | 10 | 10 | 9.41e-05 | 16.9 | 0 | 4.4e-09 | 0.001 |
| 3.23e-06 | 10 | 10 | 0.00018 | 26.2 | 0 | 1.58e-08 | 0.001 |
| 6.461e-06 | 10 | 10 | 0.00035 | 44.1 | 0 | 1.46e-07 | 0.001 |
| 1.292e-05 | 10 | 10 | 0.000688 | 78.6 | 0 | 1.68e-06 | 0.002 |

### data: Kelvin–Helmholtz variant

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.001803 | 10 | 10 | 0.245 | 14 | 2 | 2.23e-07 | 0.166 |
| 0.003605 | 10 | 10 | 0.49 | 27.8 | 8 | 6.82e-06 | 0.344 |
| 0.00507 | 10 | 10 | 0.689 | 39.1 | 10 | 3.66e-05 | 0.460 |
| 0.006535 | 10 | 10 | 0.888 | 50.2 | 10 | 0.000126 | 0.607 |
| 0.008675 | 10 | 10 | 1.18 | 66.4 | 10 | 0.000491 | 0.823 |
| 0.01082 | 10 | 10 | 1.47 | 82.6 | 10 | 0.00138 | 1.035 |
| 0.01442 | 10 | 10 | 1.96 | 109 | 10 | 0.0051 | 1.361 |

### data: Kelvin–Helmholtz

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.001917 | 4 | 4 | 0.246 | 5.07 | 0 | 3.81e-08 | 0.095 |
| 0.003835 | 4 | 4 | 0.492 | 10.1 | 2 | 2.53e-07 | 0.247 |
| 0.005368 | 4 | 4 | 0.689 | 14.2 | 4 | 9.25e-07 | 0.479 |
| 0.006902 | 4 | 4 | 0.887 | 18.3 | 4 | 2.64e-06 | 0.650 |
| 0.009586 | 4 | 4 | 1.23 | 25.4 | 4 | 1.04e-05 | 0.903 |
| 0.01189 | 4 | 4 | 1.53 | 31.6 | 4 | 2.4e-05 | 1.135 |
| 0.01572 | 4 | 4 | 2.02 | 41.8 | 4 | 7.48e-05 | 1.489 |

### data: weak heater

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.003151 | 1 | 1 | 0.13 | 35 | 0 | 5.47e-05 | 0.017 |
| 0.006209 | 4 | 4 | 0.256 | 76.4 | 0 | 0.000207 | 0.052 |
| 0.01242 | 4 | 4 | 0.513 | 155 | 1 | 0.000614 | 0.077 |

### data: slab with pressure

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.007377 | 10 | 10 | 0.232 | 5.09 | 0 | 1.89e-05 | 0.075 |
| 0.01475 | 10 | 10 | 0.463 | 10.1 | 0 | 0.000362 | 0.175 |
| 0.0209 | 10 | 10 | 0.655 | 14.3 | 2 | 0.00237 | 0.290 |
| 0.02582 | 10 | 10 | 0.808 | 17.6 | 9 | 0.00591 | 0.359 |
| 0.03443 | 10 | 10 | 1.08 | 23.4 | 10 | 0.0202 | 0.504 |
| 0.04426 | 10 | 9 | 1.37 | 29.6 | 9 | 0.0466 | 0.691 |
| 0.05779 | 10 | 5 | 1.77 | 37.5 | 5 | 0.0866 | 0.828 |

### data: Taylor–Green

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.002856 | 4 | 4 | 0.244 | 7.05 | 0 | 2.92e-09 | 0.113 |
| 0.005712 | 4 | 4 | 0.488 | 14.1 | 0 | 2.34e-08 | 0.355 |
| 0.00816 | 4 | 4 | 0.698 | 20.2 | 4 | 1.09e-07 | 0.598 |
| 0.0102 | 4 | 4 | 0.872 | 25.2 | 4 | 3.08e-07 | 0.756 |
| 0.01387 | 4 | 4 | 1.19 | 34.3 | 4 | 1.23e-06 | 1.008 |
| 0.01714 | 4 | 4 | 1.46 | 42.4 | 4 | 3.1e-06 | 1.211 |
| 0.02326 | 4 | 4 | 1.99 | 57.5 | 4 | 1.08e-05 | 1.587 |

### data: Taylor–Green variant

| dt | steps | ok | median acoustic CFL | median diffusion number | fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |
|---|---|---|---|---|---|---|---|
| 0.002731 | 6 | 6 | 0.239 | 7.87 | 0 | 5.62e-10 | 0.108 |
| 0.005461 | 6 | 6 | 0.478 | 15.7 | 0 | 1.76e-08 | 0.224 |
| 0.007646 | 6 | 6 | 0.67 | 22 | 6 | 9.28e-08 | 0.315 |
| 0.00983 | 6 | 6 | 0.861 | 28.2 | 6 | 3.2e-07 | 0.403 |
| 0.01311 | 6 | 6 | 1.15 | 37.5 | 6 | 1.31e-06 | 0.527 |
| 0.01638 | 6 | 6 | 1.44 | 46.7 | 6 | 3.89e-06 | 0.637 |
| 0.02184 | 6 | 6 | 1.91 | 62 | 6 | 1.56e-05 | 0.785 |

- net nn1: target (u* - u_R)/s, loss mean log(rho^2 + 1e-30), rho = |s(g-y)w| / |s y w|, steps 7813, best val 8.25 at step 7600, plateau False, extended False, MAC/cell 4176, parameters 4506
- net nn2_inloop: target exact, loss mean max(q,1e-2) sum_s ws_s E_s(s(net-y)) / den  (nn12.shell_energy, W-norm), steps 1600, best val 0.434 at step 0, plateau True, extended False, MAC/cell 1152, parameters 1370
- net nn2_offline_exact: target exact, loss mean max(q,1e-2) sum_s ws_s E_s(s(net-y)) / den  (nn12.shell_energy, W-norm), steps 1600, best val 0.434 at step 0, plateau True, extended False, MAC/cell 1152, parameters 1370
- net nn2_offline_newton: target newton, loss mean max(q,1e-2) sum_s ws_s E_s(s(net-y)) / den  (nn12.shell_energy, W-norm), steps 1600, best val 0.434 at step 0, plateau True, extended False, MAC/cell 1152, parameters 1370

## Stage markers

apriori_H1_64.ok.json, apriori_KHr_64.ok.json, apriori_Q1a_64.ok.json, apriori_TGVL_64.ok.json, apriori_TGVm_64.ok.json, data_H1_64.failed.json, data_HOT_64.failed.json, data_KHm_64.failed.json, data_KHr_64.failed.json, data_Q1a_64.failed.json, data_SLABprm_64.failed.json, data_TGVL_64.failed.json, data_TGVm_64.failed.json, eval_H1_64.ok.json, eval_KHr_64.ok.json, eval_Q1a_64.ok.json, eval_TGVL_64.ok.json, inloop_HOT_64.ok.json, inloop_KHm_64.ok.json, inloop_SLABprm_64.ok.json, prices_H1_64.ok.json, prices_KHr_64.ok.json, prices_Q1a_64.ok.json, prices_TGVL_64.ok.json, train_nn1.ok.json, train_nn2_exact.ok.json, train_nn2_inloop.ok.json, train_nn2_newton.ok.json


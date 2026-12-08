# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| strong heater | three-step scheme (production) | 56.5 | ok | True | 0 | 2.05e-05 | 16.8 | 4.96 |
| strong heater | three-step scheme (production) | 113 | ok | True | 0 | 3.86e-05 | 9.83 | 2.9 |
| strong heater | three-step scheme (production) | 226 | ok | True | 0 | 7.93e-05 | 7.57 | 2.23 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | ok | True | 0 | 3.04e-06 | 61.9 | 18.2 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | ok | True | 0 | 1.09e-05 | 20 | 5.89 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | ok | True | 0 | 2.05e-05 | 11.7 | 3.45 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | ok | True | 0 | 3.86e-05 | 7.22 | 2.13 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 7.93e-05 | 5.18 | 1.53 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 452 | ok | True | 0 | 0.000134 | 3.9 | 1.15 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 678 | ok | True | 0 | 0.000175 | 5.16 | 1.52 |
| strong heater | RK3 | 2 | ok | True | 0 | 4.26e-07 | 32 | 9.42 |
| strong heater | RK3 | 3 | ok | True | 0 | 6.52e-07 | 21.3 | 6.29 |
| strong heater | ARK3 | 28.2 | ok | True | 0 | 1.57e-05 | 17.8 | 5.25 |
| strong heater | ARK3 | 56.5 | ok | True | 0 | 2.84e-05 | 10.1 | 2.98 |
| strong heater | ARK3 | 113 | ok | True | 0 | 5.95e-05 | 5.41 | 1.59 |
| strong heater | ARK3 | 226 | ok | True | 0 | 0.000117 | 3.02 | 0.891 |
| hot conduction bump | three-step scheme (production) | 100 | ok | True | 0 | 3.23e-07 | 18 | 2.9 |
| hot conduction bump | three-step scheme (production) | 200 | ok | True | 0 | 1.35e-06 | 11.5 | 1.85 |
| hot conduction bump | three-step scheme (production) | 400 | ok | True | 0 | 4.19e-06 | 7.93 | 1.28 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 16 | ok | True | 0 | 8.47e-09 | 55 | 8.87 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | ok | True | 0 | 8.55e-08 | 21.1 | 3.41 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 100 | ok | True | 0 | 3.22e-07 | 12.7 | 2.06 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 200 | ok | True | 0 | 1.34e-06 | 8.34 | 1.35 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 400 | ok | True | 0 | 4.31e-06 | 6.09 | 0.982 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 800 | ok | True | 0 | 1.26e-05 | 4.74 | 0.765 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 1.55e+03 | ok | True | 0 | 3.65e-05 | 3.99 | 0.643 |
| hot conduction bump | RK3 | 1 | ok | True | 0 | 1.36e-10 | 116 | 18.8 |
| hot conduction bump | RK3 | 2 | ok | True | 0 | 1.17e-09 | 58.2 | 9.39 |
| hot conduction bump | ARK3 | 16 | ok | True | 0 | 1.28e-07 | 39.4 | 6.36 |
| hot conduction bump | ARK3 | 32 | ok | True | 0 | 8.58e-07 | 22.6 | 3.65 |
| hot conduction bump | ARK3 | 50 | ok | True | 0 | 2.86e-06 | 15.4 | 2.48 |
| hot conduction bump | ARK3 | 100 | ok | True | 0 | 1.79e-05 | 8.49 | 1.37 |
| hot conduction bump | ARK3 | 150 | ok | True | 0 | 5.4e-05 | 5.98 | 0.965 |
| weak heater | three-step scheme (production) | 33.5 | ok | True | 0 | 0.00012 | 11.2 | 11.1 |
| weak heater | three-step scheme (production) | 67 | ok | True | 0 | 0.000205 | 6.88 | 6.82 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | ok | True | 0 | 5.63e-05 | 14.7 | 14.5 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | ok | True | 0 | 0.00012 | 8.95 | 8.86 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | ok | True | 0 | 0.000205 | 5.63 | 5.57 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | ok | True | 0 | 0.00034 | 4.47 | 4.42 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 202 | ok | True | 0 | 0.000458 | 5.29 | 5.24 |
| weak heater | RK3 | 2 | ok | True | 0 | 3.49e-06 | 9.52 | 9.43 |
| weak heater | RK3 | 3 | ok | True | 0 | 0.000402 | 6.36 | 6.29 |
| weak heater | ARK3 | 16.8 | ok | True | 0 | 7.78e-05 | 8.7 | 8.62 |
| weak heater | ARK3 | 33.5 | ok | True | 0 | 0.000157 | 5.01 | 4.96 |
| weak heater | ARK3 | 67 | ok | True | 0 | 0.000334 | 2.7 | 2.67 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|
| hot conduction bump | 1.36e-10 | not bracketed | not bracketed | not bracketed | 400 / 1.55e+03 / 2 |

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| strong heater | three-step scheme (production) | 56.5 | 2.05e-05 | 4.96 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 113 | 3.86e-05 | 2.9 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 226 | 7.93e-05 | 2.23 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | 3.04e-06 | 18.2 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | 1.09e-05 | 5.89 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | 2.05e-05 | 3.45 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | 3.86e-05 | 2.13 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | 7.93e-05 | 1.53 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 452 | 0.000134 | 1.15 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 678 | 0.000175 | 1.52 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 100 | 3.23e-07 | 2.9 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 200 | 1.35e-06 | 1.85 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 400 | 4.19e-06 | 1.28 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 16 | 8.47e-09 | 8.87 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | 8.55e-08 | 3.41 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 100 | 3.22e-07 | 2.06 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 200 | 1.34e-06 | 1.35 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 400 | 4.31e-06 | 0.982 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 800 | 1.26e-05 | 0.765 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 1.55e+03 | 3.65e-05 | 0.643 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 33.5 | 0.00012 | 11.1 | 6.97 | 0.63 |
| weak heater | three-step scheme (production) | 67 | 0.000205 | 6.82 | 6.66 | 0.98 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | 5.63e-05 | 14.5 | 7.44 | 0.51 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | 0.00012 | 8.86 | 6.97 | 0.79 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | 0.000205 | 5.57 | 6.66 | 1.20 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | 0.00034 | 4.42 | 6.38 | 1.44 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 202 | 0.000458 | 5.24 | outside RK3's ladder | - |

## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)

| case | method | rungs (M) | orders |
|---|---|---|---|
| strong heater | three-step scheme (production) | 56.5, 113, 226 | 0.91, 1.04 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8, 28.2, 56.5, 113, 226, 452, 678 | 1.01, 0.90, 0.91, 1.04, 0.75, 0.66 |
| strong heater | RK3 | 2, 3 | 1.05 |
| strong heater | ARK3 | 28.2, 56.5, 113, 226 | 0.86, 1.07, 0.97 |
| hot conduction bump | three-step scheme (production) | 100, 200, 400 | 2.06, 1.64 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 16, 50, 100, 200, 400, 800, 1.55e+03 | 2.03, 1.91, 2.06, 1.68, 1.54, 1.61 |
| hot conduction bump | RK3 | 1, 2 | 3.11 |
| hot conduction bump | ARK3 | 16, 32, 50, 100, 150 | 2.75, 2.69, 2.65, 2.72 |
| weak heater | three-step scheme (production) | 33.5, 67 | 0.77 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8, 33.5, 67, 134, 202 | 1.10, 0.77, 0.73, 0.72 |
| weak heater | RK3 | 2, 3 | 11.70 |
| weak heater | ARK3 | 16.8, 33.5, 67 | 1.01, 1.09 |

## 5. Cost to reach a tolerance: the cheapest stable run with error at T <= tau (wall per h_RK3 in ms, its M)

| case | method | error <= 1e-04 | error <= 1e-05 | error <= 1e-06 | error <= 1e-07 | error <= 1e-08 |
|---|---|---|---|---|---|---|
| strong heater | three-step scheme (production) | 2.23 (M 226) | - | - | - | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 1.53 (M 226) | 18.2 (M 8) | - | - | - |
| strong heater | RK3 | 6.29 (M 3) | 6.29 (M 3) | 6.29 (M 3) | - | - |
| strong heater | ARK3 | 1.59 (M 113) | - | - | - | - |
| hot conduction bump | three-step scheme (production) | 1.28 (M 400) | 1.28 (M 400) | 2.9 (M 100) | - | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 0.643 (M 1.55e+03) | 0.982 (M 400) | 2.06 (M 100) | 3.41 (M 50) | 8.87 (M 16) |
| hot conduction bump | RK3 | 9.39 (M 2) | 9.39 (M 2) | 9.39 (M 2) | 9.39 (M 2) | 9.39 (M 2) |
| hot conduction bump | ARK3 | 0.965 (M 150) | 2.48 (M 50) | 3.65 (M 32) | - | - |
| weak heater | three-step scheme (production) | - | - | - | - | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 14.5 (M 16.8) | - | - | - | - |
| weak heater | RK3 | 9.43 (M 2) | 9.43 (M 2) | - | - | - |
| weak heater | ARK3 | 8.62 (M 16.8) | - | - | - | - |


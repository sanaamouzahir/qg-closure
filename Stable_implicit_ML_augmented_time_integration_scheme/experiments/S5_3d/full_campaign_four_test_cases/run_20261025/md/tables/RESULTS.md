# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 2.5 | ok | True | 0 | 6.99e-09 | 20.5 | 102 |
| Kelvin–Helmholtz | three-step scheme (production) | 5 | ok | True | 0 | 2.89e-08 | 12.8 | 64 |
| Kelvin–Helmholtz | three-step scheme (production) | 10 | ok | True | 0 | 1.07e-07 | 14.6 | 72.8 |
| Kelvin–Helmholtz | three-step scheme (production) | 20 | ok | True | 0 | 5.09e-07 | 14.7 | 73.4 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 6.95e-09 | 14.3 | 71.4 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 2.88e-08 | 9.3 | 46.5 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 1.07e-07 | 9.95 | 49.7 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 5.09e-07 | 11.7 | 58.3 |
| Kelvin–Helmholtz | RK3 | 0.5 | ok | True | 0 | 3e-10 | 7.5 | 37.5 |
| Kelvin–Helmholtz | RK3 | 1 | ok | True | 0 | 2.61e-09 | 3.75 | 18.7 |
| Kelvin–Helmholtz | RK3 | 1.5 | ok | True | 0 | 8.95e-09 | 2.5 | 12.5 |
| Kelvin–Helmholtz | RK3 | 2 | ok | True | 0 | 2.11e-08 | 1.88 | 9.41 |
| Kelvin–Helmholtz | ARK3 | 5 | ok | True | 0 | 8.01e-08 | 4.5 | 22.5 |
| Kelvin–Helmholtz | ARK3 | 10 | ok | True | 0 | 5.37e-07 | 2.58 | 12.9 |
| strong heater | three-step scheme (production) | 28.2 | ok | True | 0 | 1.09e-05 | 25.8 | 7.6 |
| strong heater | three-step scheme (production) | 56.5 | ok | True | 0 | 2.05e-05 | 15.2 | 4.49 |
| strong heater | three-step scheme (production) | 113 | ok | True | 0 | 3.86e-05 | 8.92 | 2.63 |
| strong heater | three-step scheme (production) | 226 | ok | True | 0 | 7.93e-05 | 6.82 | 2.01 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | ok | True | 0 | 3.04e-06 | 56.2 | 16.6 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | ok | True | 0 | 1.09e-05 | 18.3 | 5.38 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | ok | True | 0 | 2.05e-05 | 10.6 | 3.12 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | ok | True | 0 | 3.86e-05 | 6.56 | 1.93 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 7.92e-05 | 4.83 | 1.42 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 452 | ok | True | 0 | 0.000134 | 3.51 | 1.03 |
| strong heater | RK3 | 2 | ok | True | 0 | 4.26e-07 | 31.9 | 9.42 |
| strong heater | RK3 | 3 | ok | True | 0 | 6.52e-07 | 21.3 | 6.29 |
| strong heater | ARK3 | 28.2 | ok | True | 0 | 1.57e-05 | 15.5 | 4.57 |
| strong heater | ARK3 | 56.5 | ok | True | 0 | 2.84e-05 | 8.6 | 2.54 |
| strong heater | ARK3 | 113 | ok | True | 0 | 5.95e-05 | 4.76 | 1.4 |
| strong heater | ARK3 | 226 | ok | True | 0 | 0.000117 | 2.67 | 0.787 |
| weak heater | three-step scheme (production) | 33.5 | ok | True | 0 | 0.00012 | 10.1 | 10 |
| weak heater | three-step scheme (production) | 67 | ok | True | 0 | 0.000205 | 6.34 | 6.28 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | ok | True | 0 | 5.63e-05 | 12.9 | 12.7 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | ok | True | 0 | 0.00012 | 7.96 | 7.88 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | ok | True | 0 | 0.000205 | 5.08 | 5.03 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | ok | True | 0 | 0.00034 | 4.05 | 4.01 |
| weak heater | RK3 | 1 | ok | True | 0 | 1.86e-06 | 19 | 18.9 |
| weak heater | RK3 | 2 | ok | True | 0 | 3.49e-06 | 9.52 | 9.43 |
| weak heater | RK3 | 3 | ok | True | 0 | 0.000402 | 6.36 | 6.29 |
| weak heater | ARK3 | 16.8 | ok | True | 0 | 7.78e-05 | 7.43 | 7.35 |
| weak heater | ARK3 | 33.5 | ok | True | 0 | 0.000157 | 4.25 | 4.21 |
| weak heater | ARK3 | 67 | ok | True | 0 | 0.000334 | 2.39 | 2.36 |
| Taylor–Green | three-step scheme (production) | 2.5 | ok | True | 0 | 4.42e-10 | 15.2 | 76.1 |
| Taylor–Green | three-step scheme (production) | 5 | ok | True | 0 | 2.14e-09 | 9.79 | 48.9 |
| Taylor–Green | three-step scheme (production) | 10 | ok | True | 0 | 5.46e-09 | 8.97 | 44.8 |
| Taylor–Green | three-step scheme (production) | 20 | ok | True | 0 | 4.68e-08 | 27.3 | 137 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 4.73e-10 | 11 | 55 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 2.14e-09 | 7.02 | 35.1 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 5.46e-09 | 6.13 | 30.6 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 4.68e-08 | 16.5 | 82.7 |
| Taylor–Green | RK3 | 0.5 | ok | True | 0 | 1.95e-11 | 7.5 | 37.5 |
| Taylor–Green | RK3 | 1 | ok | True | 0 | 1.75e-10 | 3.75 | 18.8 |
| Taylor–Green | RK3 | 1.5 | ok | True | 0 | 6.04e-10 | 2.5 | 12.5 |
| Taylor–Green | RK3 | 2 | ok | True | 0 | 1.43e-09 | 1.88 | 9.38 |
| Taylor–Green | ARK3 | 5 | ok | True | 0 | 5.69e-09 | 4.4 | 22 |
| Taylor–Green | ARK3 | 10 | ok | True | 0 | 3.87e-08 | 2.52 | 12.6 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | ok | True | 0 | 4.69e-06 | 200 | 22.2 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 3.29e-05 | 43.6 | 4.85 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | ok | True | 0 | 6.5e-05 | 31 | 3.45 |
| strong heater 128^3 | RK3 | 1 | ok | True | 0 | 8.42e-08 | 1.44e+03 | 160 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|
| Kelvin–Helmholtz | 2.61e-09 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |
| weak heater | 1.86e-06 | not bracketed | not bracketed | not bracketed | 67 / 134 / 3 |
| Taylor–Green | 1.75e-10 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |
| strong heater 128^3 | 8.42e-08 | not bracketed | not bracketed | not bracketed | - / 452 / 1 |

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 2.5 | 6.99e-09 | 102 | 13.6 | 0.13 |
| Kelvin–Helmholtz | three-step scheme (production) | 5 | 2.89e-08 | 64 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme (production) | 10 | 1.07e-07 | 72.8 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme (production) | 20 | 5.09e-07 | 73.4 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 2.5 | 6.95e-09 | 71.4 | 13.6 | 0.19 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 5 | 2.88e-08 | 46.5 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 10 | 1.07e-07 | 49.7 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 20 | 5.09e-07 | 58.3 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 28.2 | 1.09e-05 | 7.6 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 56.5 | 2.05e-05 | 4.49 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 113 | 3.86e-05 | 2.63 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 226 | 7.93e-05 | 2.01 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | 3.04e-06 | 16.6 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | 1.09e-05 | 5.38 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | 2.05e-05 | 3.12 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | 3.86e-05 | 1.93 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | 7.92e-05 | 1.42 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 452 | 0.000134 | 1.03 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 33.5 | 0.00012 | 10 | 6.97 | 0.69 |
| weak heater | three-step scheme (production) | 67 | 0.000205 | 6.28 | 6.66 | 1.06 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | 5.63e-05 | 12.7 | 7.44 | 0.58 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | 0.00012 | 7.88 | 6.97 | 0.88 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | 0.000205 | 5.03 | 6.66 | 1.32 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | 0.00034 | 4.01 | 6.38 | 1.59 |
| Taylor–Green | three-step scheme (production) | 2.5 | 4.42e-10 | 76.1 | 13.8 | 0.18 |
| Taylor–Green | three-step scheme (production) | 5 | 2.14e-09 | 48.9 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme (production) | 10 | 5.46e-09 | 44.8 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme (production) | 20 | 4.68e-08 | 137 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 2.5 | 4.73e-10 | 55 | 13.5 | 0.25 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 5 | 2.14e-09 | 35.1 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 10 | 5.46e-09 | 30.6 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 20 | 4.68e-08 | 82.7 | outside RK3's ladder | - |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | 4.69e-06 | 22.2 | outside RK3's ladder | - |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | 3.29e-05 | 4.85 | outside RK3's ladder | - |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | 6.5e-05 | 3.45 | outside RK3's ladder | - |

## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)

| case | method | rungs (M) | orders |
|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 2.5, 5, 10, 20 | 2.05, 1.89, 2.25 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 2.5, 5, 10, 20 | 2.05, 1.90, 2.25 |
| Kelvin–Helmholtz | RK3 | 0.5, 1, 1.5, 2 | 3.12, 3.04, 2.99 |
| Kelvin–Helmholtz | ARK3 | 5, 10 | 2.75 |
| strong heater | three-step scheme (production) | 28.2, 56.5, 113, 226 | 0.90, 0.91, 1.04 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8, 28.2, 56.5, 113, 226, 452 | 1.01, 0.90, 0.91, 1.04, 0.75 |
| strong heater | RK3 | 2, 3 | 1.05 |
| strong heater | ARK3 | 28.2, 56.5, 113, 226 | 0.86, 1.07, 0.97 |
| weak heater | three-step scheme (production) | 33.5, 67 | 0.77 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8, 33.5, 67, 134 | 1.09, 0.77, 0.73 |
| weak heater | RK3 | 1, 2, 3 | 0.91, 11.70 |
| weak heater | ARK3 | 16.8, 33.5, 67 | 1.01, 1.09 |
| Taylor–Green | three-step scheme (production) | 2.5, 5, 10, 20 | 2.27, 1.35, 3.10 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 2.5, 5, 10, 20 | 2.17, 1.35, 3.10 |
| Taylor–Green | RK3 | 0.5, 1, 1.5, 2 | 3.17, 3.05, 2.99 |
| Taylor–Green | ARK3 | 5, 10 | 2.77 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32, 226, 452 | 1.00, 0.98 |

## 5. Cost to reach a tolerance: the cheapest stable run with error at T <= tau (wall per h_RK3 in ms, its M)

| case | method | error <= 1e-04 | error <= 1e-05 | error <= 1e-06 | error <= 1e-07 | error <= 1e-08 |
|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 64 (M 5) | 64 (M 5) | 64 (M 5) | 64 (M 5) | 102 (M 2.5) |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 46.5 (M 5) | 46.5 (M 5) | 46.5 (M 5) | 46.5 (M 5) | 71.4 (M 2.5) |
| Kelvin–Helmholtz | RK3 | 9.41 (M 2) | 9.41 (M 2) | 9.41 (M 2) | 9.41 (M 2) | 12.5 (M 1.5) |
| Kelvin–Helmholtz | ARK3 | 12.9 (M 10) | 12.9 (M 10) | 12.9 (M 10) | 22.5 (M 5) | - |
| strong heater | three-step scheme (production) | 2.01 (M 226) | - | - | - | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 1.42 (M 226) | 16.6 (M 8) | - | - | - |
| strong heater | RK3 | 6.29 (M 3) | 6.29 (M 3) | 6.29 (M 3) | - | - |
| strong heater | ARK3 | 1.4 (M 113) | - | - | - | - |
| weak heater | three-step scheme (production) | - | - | - | - | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 12.7 (M 16.8) | - | - | - | - |
| weak heater | RK3 | 9.43 (M 2) | 9.43 (M 2) | - | - | - |
| weak heater | ARK3 | 7.35 (M 16.8) | - | - | - | - |
| Taylor–Green | three-step scheme (production) | 44.8 (M 10) | 44.8 (M 10) | 44.8 (M 10) | 44.8 (M 10) | 44.8 (M 10) |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 30.6 (M 10) | 30.6 (M 10) | 30.6 (M 10) | 30.6 (M 10) | 30.6 (M 10) |
| Taylor–Green | RK3 | 9.38 (M 2) | 9.38 (M 2) | 9.38 (M 2) | 9.38 (M 2) | 9.38 (M 2) |
| Taylor–Green | ARK3 | 12.6 (M 10) | 12.6 (M 10) | 12.6 (M 10) | 12.6 (M 10) | 22 (M 5) |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 3.45 (M 452) | 22.2 (M 32) | - | - | - |
| strong heater 128^3 | RK3 | 160 (M 1) | 160 (M 1) | 160 (M 1) | 160 (M 1) | - |


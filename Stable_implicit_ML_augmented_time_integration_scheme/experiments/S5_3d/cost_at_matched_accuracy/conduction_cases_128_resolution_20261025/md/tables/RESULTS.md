# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226 | ok | True | 0 | 3.3e-05 | 52.3 | 5.81 |
| strong heater 128^3 | three-step scheme (production) | 452 | ok | True | 0 | 6.5e-05 | 38.9 | 4.32 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | ok | True | 0 | 4.69e-06 | 200 | 22.2 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 113 | ok | True | 0 | 1.64e-05 | 66.5 | 7.38 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 3.3e-05 | 40 | 4.45 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | ok | True | 0 | 6.5e-05 | 30.6 | 3.4 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 904 | ok | True | 0 | 0.000114 | 32.9 | 3.65 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 1.8e+03 | ok | True | 0 | 0.000187 | 47.2 | 5.24 |
| strong heater 128^3 | RK3 | 2 | ok | True | 0 | 1.61e-07 | 720 | 80 |
| strong heater 128^3 | RK3 | 3 | ok | True | 0 | 0.000358 | 480 | 53.3 |
| strong heater 128^3 | ARK3 | 113 | ok | True | 0 | 2.22e-05 | 48.6 | 5.4 |
| strong heater 128^3 | ARK3 | 226 | ok | True | 0 | 4.37e-05 | 26.2 | 2.91 |
| strong heater 128^3 | ARK3 | 452 | ok | True | 0 | 8.79e-05 | 14.1 | 1.57 |
| hot conduction bump 128^3 | three-step scheme (production) | 400 | ok | True | 0 | 7.48e-07 | 49 | 3.95 |
| hot conduction bump 128^3 | three-step scheme (production) | 800 | ok | True | 0 | 2.82e-06 | 34.1 | 2.75 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 64 | ok | True | 0 | 1.62e-08 | 159 | 12.9 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 200 | ok | True | 0 | 1.92e-07 | 63 | 5.08 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 400 | ok | True | 0 | 7.46e-07 | 38.3 | 3.09 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 800 | ok | True | 0 | 2.82e-06 | 27.7 | 2.23 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 1.6e+03 | ok | True | 0 | 9.51e-06 | 21.4 | 1.72 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 3.1e+03 | ok | True | 0 | 2.62e-05 | 17.2 | 1.39 |
| hot conduction bump 128^3 | RK3 | 2 | ok | True | 0 | 4.43e-05 | 990 | 79.8 |
| hot conduction bump 128^3 | RK3 | 3 | nonfinite | False | 0 | nan | 685 | 55.2 |
| hot conduction bump 128^3 | ARK3 | 64 | ok | True | 0 | 2.66e-07 | 94.8 | 7.64 |
| hot conduction bump 128^3 | ARK3 | 200 | ok | True | 0 | 5.95e-06 | 34.1 | 2.75 |
| hot conduction bump 128^3 | ARK3 | 400 | ok | True | 0 | 3.73e-05 | 18.5 | 1.49 |
| weak heater 128^3 | three-step scheme (production) | 134 | ok | True | 0 | 0.000143 | 40.9 | 15.1 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67 | ok | True | 0 | 7.04e-05 | 61 | 22.6 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 134 | ok | True | 0 | 0.000143 | 35.5 | 13.1 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 268 | ok | True | 0 | 0.000276 | 27.6 | 10.2 |
| weak heater 128^3 | RK3 | 2 | ok | True | 0 | 1.21e-06 | 216 | 79.9 |
| weak heater 128^3 | RK3 | 3 | ok | True | 0 | 0.000432 | 144 | 53.3 |
| weak heater 128^3 | ARK3 | 67 | ok | True | 0 | 0.000107 | 24.4 | 9.05 |
| weak heater 128^3 | ARK3 | 134 | ok | True | 0 | 0.000207 | 12.5 | 4.62 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226 | 3.3e-05 | 5.81 | 60.4 | 10.41 |
| strong heater 128^3 | three-step scheme (production) | 452 | 6.5e-05 | 4.32 | 58.3 | 13.50 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | 4.69e-06 | 22.2 | 67 | 3.01 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 113 | 1.64e-05 | 7.38 | 62.7 | 8.49 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | 3.3e-05 | 4.45 | 60.4 | 13.60 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | 6.5e-05 | 3.4 | 58.3 | 17.15 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 904 | 0.000114 | 3.65 | 56.6 | 15.51 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 1.8e+03 | 0.000187 | 5.24 | 55.2 | 10.53 |
| hot conduction bump 128^3 | three-step scheme (production) | 400 | 7.48e-07 | 3.95 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme (production) | 800 | 2.82e-06 | 2.75 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 64 | 1.62e-08 | 12.9 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 200 | 1.92e-07 | 5.08 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 400 | 7.46e-07 | 3.09 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 800 | 2.82e-06 | 2.23 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 1.6e+03 | 9.51e-06 | 1.72 | outside RK3's ladder | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 3.1e+03 | 2.62e-05 | 1.39 | outside RK3's ladder | - |
| weak heater 128^3 | three-step scheme (production) | 134 | 0.000143 | 15.1 | 57.5 | 3.80 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67 | 7.04e-05 | 22.6 | 60.4 | 2.67 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 134 | 0.000143 | 13.1 | 57.5 | 4.37 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 268 | 0.000276 | 10.2 | 55 | 5.37 |

## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)

| case | method | rungs (M) | orders |
|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226, 452 | 0.98 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32, 113, 226, 452, 904, 1.8e+03 | 0.99, 1.01, 0.98, 0.81, 0.72 |
| strong heater 128^3 | RK3 | 2, 3 | 19.01 |
| strong heater 128^3 | ARK3 | 113, 226, 452 | 0.98, 1.01 |
| hot conduction bump 128^3 | three-step scheme (production) | 400, 800 | 1.92 |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 64, 200, 400, 800, 1.6e+03, 3.1e+03 | 2.17, 1.96, 1.92, 1.75, 1.53 |
| hot conduction bump 128^3 | ARK3 | 64, 200, 400 | 2.73, 2.65 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67, 134, 268 | 1.03, 0.95 |
| weak heater 128^3 | RK3 | 2, 3 | 14.49 |
| weak heater 128^3 | ARK3 | 67, 134 | 0.95 |

## 5. Cost to reach a tolerance: the cheapest stable run with error at T <= tau (wall per h_RK3 in ms, its M)

| case | method | error <= 1e-04 | error <= 1e-05 | error <= 1e-06 | error <= 1e-07 | error <= 1e-08 |
|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 4.32 (M 452) | - | - | - | - |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 3.4 (M 452) | 22.2 (M 32) | - | - | - |
| strong heater 128^3 | RK3 | 80 (M 2) | 80 (M 2) | 80 (M 2) | - | - |
| strong heater 128^3 | ARK3 | 1.57 (M 452) | - | - | - | - |
| hot conduction bump 128^3 | three-step scheme (production) | 2.75 (M 800) | 2.75 (M 800) | 3.95 (M 400) | - | - |
| hot conduction bump 128^3 | three-step scheme + warm-started solves + learned estimate | 1.39 (M 3.1e+03) | 1.72 (M 1.6e+03) | 3.09 (M 400) | 12.9 (M 64) | - |
| hot conduction bump 128^3 | RK3 | 79.8 (M 2) | - | - | - | - |
| hot conduction bump 128^3 | ARK3 | 1.49 (M 400) | 2.75 (M 200) | 7.64 (M 64) | - | - |
| weak heater 128^3 | three-step scheme (production) | - | - | - | - | - |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 22.6 (M 67) | - | - | - | - |
| weak heater 128^3 | RK3 | 79.9 (M 2) | 79.9 (M 2) | - | - | - |
| weak heater 128^3 | ARK3 | - | - | - | - | - |


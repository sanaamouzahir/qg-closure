# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226 | ok | True | 0 | 3.3e-05 | 52.8 | 5.87 |
| strong heater 128^3 | three-step scheme (production) | 452 | ok | True | 0 | 6.5e-05 | 39.2 | 4.36 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | ok | True | 0 | 4.69e-06 | 201 | 22.3 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 113 | ok | True | 0 | 1.64e-05 | 67.4 | 7.49 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 3.3e-05 | 40.2 | 4.47 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | ok | True | 0 | 6.5e-05 | 31.1 | 3.46 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 904 | ok | True | 0 | 0.000114 | 33.8 | 3.76 |
| strong heater 128^3 | RK3 | 2 | ok | True | 0 | 1.61e-07 | 721 | 80.1 |
| strong heater 128^3 | RK3 | 3 | ok | True | 0 | 0.000358 | 480 | 53.4 |
| strong heater 128^3 | ARK3 | 113 | ok | True | 0 | 2.22e-05 | 49.5 | 5.5 |
| strong heater 128^3 | ARK3 | 226 | ok | True | 0 | 4.37e-05 | 27.2 | 3.02 |
| strong heater 128^3 | ARK3 | 452 | ok | True | 0 | 8.79e-05 | 14.4 | 1.6 |
| weak heater 128^3 | three-step scheme (production) | 134 | ok | True | 0 | 0.000143 | 41.2 | 15.3 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67 | ok | True | 0 | 7.04e-05 | 61.2 | 22.7 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 134 | ok | True | 0 | 0.000142 | 47.6 | 17.6 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 268 | ok | True | 0 | 0.000258 | 41.7 | 15.4 |
| weak heater 128^3 | RK3 | 1 | ok | True | 0 | 6.36e-07 | 432 | 160 |
| weak heater 128^3 | RK3 | 2 | ok | True | 0 | 1.21e-06 | 216 | 80 |
| weak heater 128^3 | RK3 | 3 | ok | True | 0 | 0.000432 | 144 | 53.3 |
| weak heater 128^3 | ARK3 | 67 | ok | True | 0 | 0.000107 | 24.7 | 9.15 |
| weak heater 128^3 | ARK3 | 134 | ok | True | 0 | 0.000207 | 12.5 | 4.61 |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 5 | ok | True | 0 | 1.08e-09 | 41.8 | 209 |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 10 | ok | True | 0 | 5.13e-09 | 30.7 | 154 |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 20 | ok | True | 0 | 1.81e-08 | 31.8 | 159 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 2.09e-10 | 59.4 | 297 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 1.08e-09 | 33.9 | 169 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 5.12e-09 | 23.9 | 120 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 1.8e-08 | 25 | 125 |
| Kelvin-Helmholtz 128^3 | RK3 | 0.5 | ok | True | 0 | 6.43e-12 | 63.9 | 320 |
| Kelvin-Helmholtz 128^3 | RK3 | 1 | ok | True | 0 | 5.63e-11 | 32 | 160 |
| Kelvin-Helmholtz 128^3 | RK3 | 2 | ok | True | 0 | 4.56e-10 | 16 | 80 |
| Kelvin-Helmholtz 128^3 | ARK3 | 5 | ok | True | 0 | 1.71e-09 | 19.3 | 96.3 |
| Kelvin-Helmholtz 128^3 | ARK3 | 10 | ok | True | 0 | 1e-08 | 10.6 | 52.9 |
| Taylor-Green 128^3 | three-step scheme (production) | 5 | ok | True | 0 | 1.08e-10 | 42.6 | 213 |
| Taylor-Green 128^3 | three-step scheme (production) | 10 | ok | True | 0 | 5.32e-10 | 23.1 | 115 |
| Taylor-Green 128^3 | three-step scheme (production) | 20 | ok | True | 0 | 2.4e-09 | 18.3 | 91.6 |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 5.41e-11 | 59.2 | 296 |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 4.43e-10 | 31.8 | 159 |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 5.31e-10 | 18.6 | 93.1 |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 2.41e-09 | 14.8 | 74 |
| Taylor-Green 128^3 | RK3 | 0.5 | ok | True | 0 | 4.27e-13 | 63.9 | 320 |
| Taylor-Green 128^3 | RK3 | 1 | ok | True | 0 | 3.83e-12 | 32 | 160 |
| Taylor-Green 128^3 | RK3 | 2 | ok | True | 0 | 3.11e-11 | 16 | 79.9 |
| Taylor-Green 128^3 | ARK3 | 5 | ok | True | 0 | 1.04e-10 | 19.3 | 96.5 |
| Taylor-Green 128^3 | ARK3 | 10 | ok | True | 0 | 7.84e-10 | 10.6 | 52.9 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|
| weak heater 128^3 | 6.36e-07 | not bracketed | not bracketed | not bracketed | 134 / 268 / 3 |
| Kelvin-Helmholtz 128^3 | 5.63e-11 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |
| Taylor-Green 128^3 | 3.83e-12 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226 | 3.3e-05 | 5.87 | 60.5 | 10.32 |
| strong heater 128^3 | three-step scheme (production) | 452 | 6.5e-05 | 4.36 | 58.4 | 13.39 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32 | 4.69e-06 | 22.3 | 67 | 3.01 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 113 | 1.64e-05 | 7.49 | 62.8 | 8.38 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 226 | 3.3e-05 | 4.47 | 60.5 | 13.54 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 452 | 6.5e-05 | 3.46 | 58.4 | 16.87 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 904 | 0.000114 | 3.76 | 56.7 | 15.09 |
| weak heater 128^3 | three-step scheme (production) | 134 | 0.000143 | 15.3 | 57.6 | 3.77 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67 | 7.04e-05 | 22.7 | 60.5 | 2.67 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 134 | 0.000142 | 17.6 | 57.6 | 3.27 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 268 | 0.000258 | 15.4 | 55.3 | 3.58 |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 5 | 1.08e-09 | 209 | outside RK3's ladder | - |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 10 | 5.13e-09 | 154 | outside RK3's ladder | - |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 20 | 1.81e-08 | 159 | outside RK3's ladder | - |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5 | 2.09e-10 | 297 | 104 | 0.35 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 5 | 1.08e-09 | 169 | outside RK3's ladder | - |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 10 | 5.12e-09 | 120 | outside RK3's ladder | - |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 20 | 1.8e-08 | 125 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme (production) | 5 | 1.08e-10 | 213 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme (production) | 10 | 5.32e-10 | 115 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme (production) | 20 | 2.4e-09 | 91.6 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5 | 5.41e-11 | 296 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 5 | 4.43e-10 | 159 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 10 | 5.31e-10 | 93.1 | outside RK3's ladder | - |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 20 | 2.41e-09 | 74 | outside RK3's ladder | - |

## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)

| case | method | rungs (M) | orders |
|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 226, 452 | 0.98 |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 32, 113, 226, 452, 904 | 0.99, 1.01, 0.98, 0.81 |
| strong heater 128^3 | RK3 | 2, 3 | 19.01 |
| strong heater 128^3 | ARK3 | 113, 226, 452 | 0.98, 1.01 |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 67, 134, 268 | 1.01, 0.87 |
| weak heater 128^3 | RK3 | 1, 2, 3 | 0.93, 14.49 |
| weak heater 128^3 | ARK3 | 67, 134 | 0.95 |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 5, 10, 20 | 2.25, 1.82 |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5, 5, 10, 20 | 2.37, 2.25, 1.82 |
| Kelvin-Helmholtz 128^3 | RK3 | 0.5, 1, 2 | 3.13, 3.02 |
| Kelvin-Helmholtz 128^3 | ARK3 | 5, 10 | 2.55 |
| Taylor-Green 128^3 | three-step scheme (production) | 5, 10, 20 | 2.30, 2.18 |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 2.5, 5, 10, 20 | 3.03, 0.26, 2.18 |
| Taylor-Green 128^3 | RK3 | 0.5, 1, 2 | 3.16, 3.03 |
| Taylor-Green 128^3 | ARK3 | 5, 10 | 2.91 |

## 5. Cost to reach a tolerance: the cheapest stable run with error at T <= tau (wall per h_RK3 in ms, its M)

| case | method | error <= 1e-04 | error <= 1e-05 | error <= 1e-06 | error <= 1e-07 | error <= 1e-08 |
|---|---|---|---|---|---|---|
| strong heater 128^3 | three-step scheme (production) | 4.36 (M 452) | - | - | - | - |
| strong heater 128^3 | three-step scheme + warm-started solves + learned estimate | 3.46 (M 452) | 22.3 (M 32) | - | - | - |
| strong heater 128^3 | RK3 | 80.1 (M 2) | 80.1 (M 2) | 80.1 (M 2) | - | - |
| strong heater 128^3 | ARK3 | 1.6 (M 452) | - | - | - | - |
| weak heater 128^3 | three-step scheme (production) | - | - | - | - | - |
| weak heater 128^3 | three-step scheme + warm-started solves + learned estimate | 22.7 (M 67) | - | - | - | - |
| weak heater 128^3 | RK3 | 80 (M 2) | 80 (M 2) | 160 (M 1) | - | - |
| weak heater 128^3 | ARK3 | - | - | - | - | - |
| Kelvin-Helmholtz 128^3 | three-step scheme (production) | 154 (M 10) | 154 (M 10) | 154 (M 10) | 154 (M 10) | 154 (M 10) |
| Kelvin-Helmholtz 128^3 | three-step scheme + warm-started solves + learned estimate | 120 (M 10) | 120 (M 10) | 120 (M 10) | 120 (M 10) | 120 (M 10) |
| Kelvin-Helmholtz 128^3 | RK3 | 80 (M 2) | 80 (M 2) | 80 (M 2) | 80 (M 2) | 80 (M 2) |
| Kelvin-Helmholtz 128^3 | ARK3 | 52.9 (M 10) | 52.9 (M 10) | 52.9 (M 10) | 52.9 (M 10) | 96.3 (M 5) |
| Taylor-Green 128^3 | three-step scheme (production) | 91.6 (M 20) | 91.6 (M 20) | 91.6 (M 20) | 91.6 (M 20) | 91.6 (M 20) |
| Taylor-Green 128^3 | three-step scheme + warm-started solves + learned estimate | 74 (M 20) | 74 (M 20) | 74 (M 20) | 74 (M 20) | 74 (M 20) |
| Taylor-Green 128^3 | RK3 | 79.9 (M 2) | 79.9 (M 2) | 79.9 (M 2) | 79.9 (M 2) | 79.9 (M 2) |
| Taylor-Green 128^3 | ARK3 | 52.9 (M 10) | 52.9 (M 10) | 52.9 (M 10) | 52.9 (M 10) | 52.9 (M 10) |


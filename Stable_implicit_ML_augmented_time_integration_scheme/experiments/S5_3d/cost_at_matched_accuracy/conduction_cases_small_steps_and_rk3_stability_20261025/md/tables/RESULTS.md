# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | RK3 | 2.5 | nonfinite | False | 0 | nan | 1.56 | 7.79 |
| Kelvin–Helmholtz | RK3 | 3 | nonfinite | False | 0 | nan | 1.33 | 6.63 |
| Kelvin–Helmholtz | RK3 | 4 | nonfinite | False | 0 | nan | 0.997 | 4.98 |
| slab with pressure | RK3 | 2.5 | ok | True | 0 | 0.000146 | 1.51 | 7.53 |
| slab with pressure | RK3 | 3 | ok | True | 0 | 9.14e-05 | 1.26 | 6.31 |
| slab with pressure | RK3 | 4 | ok | True | 0 | 0.000219 | 0.943 | 4.71 |
| strong heater | three-step scheme (production) | 4 | ok | True | 0 | 7.56e-07 | 50 | 55.3 |
| strong heater | three-step scheme (production) | 8 | ok | True | 0 | 1.17e-06 | 26.2 | 29 |
| strong heater | three-step scheme (production) | 16 | ok | True | 0 | 3.08e-06 | 14.9 | 16.5 |
| strong heater | three-step scheme (production) | 28.2 | ok | True | 0 | 4.82e-06 | 9.66 | 10.7 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 4 | ok | True | 0 | 7.56e-07 | 32 | 35.3 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | ok | True | 0 | 1.17e-06 | 17.5 | 19.3 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 16 | ok | True | 0 | 3.08e-06 | 9.29 | 10.3 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | ok | True | 0 | 4.82e-06 | 6.28 | 6.95 |
| strong heater | RK3 | 2 | ok | True | 0 | 2.28e-07 | 8.53 | 9.43 |
| strong heater | RK3 | 3 | ok | True | 0 | 2.8e-07 | 5.68 | 6.28 |
| strong heater | RK3 | 4 | ok | True | 0 | 0.00105 | 4.26 | 4.72 |
| strong heater | RK3 | 6 | nonfinite | False | 0 | nan | 3.03 | 3.35 |
| strong heater | RK3 | 8 | nonfinite | False | 0 | nan | 2.27 | 2.51 |
| strong heater | RK3 | 12 | nonfinite | False | 0 | nan | 1.51 | 1.66 |
| strong heater | RK3 | 16 | nonfinite | False | 0 | nan | 1.12 | 1.24 |
| strong heater | RK3 | 24 | nonfinite | False | 0 | nan | 0.761 | 0.842 |
| strong heater | RK3 | 32 | nonfinite | False | 0 | nan | 0.56 | 0.62 |
| strong heater | ARK3 | 4 | ok | True | 0 | 9.35e-07 | 27.6 | 30.5 |
| strong heater | ARK3 | 8 | ok | True | 0 | 2.15e-06 | 13.8 | 15.3 |
| strong heater | ARK3 | 16 | ok | True | 0 | 4.54e-06 | 7.51 | 8.31 |
| strong heater | ARK3 | 28.2 | ok | True | 0 | 7.63e-06 | 4.87 | 5.38 |
| strong heater | three-step scheme, every pass loop converged (diagnostic) | 8 | ok | True | 0 | 1.17e-06 | 38.9 | 43 |
| strong heater | three-step scheme, every pass loop converged (diagnostic) | 16 | ok | True | 0 | 3.08e-06 | 22.5 | 24.9 |
| hot conduction bump | three-step scheme (production) | 8 | ok | True | 0 | 4.1e-09 | 45.1 | 28.2 |
| hot conduction bump | three-step scheme (production) | 16 | ok | True | 0 | 3.12e-08 | 25.8 | 16.1 |
| hot conduction bump | three-step scheme (production) | 32 | ok | True | 0 | 1.18e-07 | 15 | 9.38 |
| hot conduction bump | three-step scheme (production) | 50 | ok | True | 0 | 3.66e-07 | 10.9 | 6.83 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 8 | ok | True | 0 | 4.7e-09 | 30.6 | 19.1 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 16 | ok | True | 0 | 3.17e-08 | 17.9 | 11.2 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 32 | ok | True | 0 | 1.19e-07 | 10.4 | 6.5 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | ok | True | 0 | 3.68e-07 | 7.89 | 4.93 |
| hot conduction bump | RK3 | 2 | ok | True | 0 | 5.04e-09 | 15 | 9.38 |
| hot conduction bump | RK3 | 3 | ok | True | 0 | 0.000208 | 10 | 6.25 |
| hot conduction bump | RK3 | 4 | nonfinite | False | 0 | nan | 8.05 | 5.03 |
| hot conduction bump | RK3 | 6 | nonfinite | False | 0 | nan | 5.37 | 3.36 |
| hot conduction bump | RK3 | 8 | nonfinite | False | 0 | nan | 4.02 | 2.51 |
| hot conduction bump | RK3 | 12 | nonfinite | False | 0 | nan | 2.67 | 1.67 |
| hot conduction bump | RK3 | 16 | nonfinite | False | 0 | nan | 2.01 | 1.26 |
| hot conduction bump | RK3 | 24 | nonfinite | False | 0 | nan | 1.35 | 0.841 |
| hot conduction bump | RK3 | 32 | nonfinite | False | 0 | nan | 1 | 0.628 |
| hot conduction bump | ARK3 | 8 | ok | True | 0 | 7.82e-08 | 21.6 | 13.5 |
| hot conduction bump | ARK3 | 16 | ok | True | 0 | 5.53e-07 | 12.3 | 7.67 |
| hot conduction bump | ARK3 | 32 | ok | True | 0 | 3.72e-06 | 6.25 | 3.91 |
| hot conduction bump | ARK3 | 50 | ok | True | 0 | 1.23e-05 | 4.36 | 2.73 |
| hot conduction bump | three-step scheme, every pass loop converged (diagnostic) | 16 | ok | True | 0 | 3.17e-08 | 27.8 | 17.4 |
| hot conduction bump | three-step scheme, every pass loop converged (diagnostic) | 32 | ok | True | 0 | 1.17e-07 | 18.5 | 11.5 |
| weak heater | three-step scheme (production) | 5 | ok | True | 0 | 1.24e-05 | 30.5 | 45.6 |
| weak heater | three-step scheme (production) | 10 | ok | True | 0 | 2.73e-05 | 16.5 | 24.6 |
| weak heater | three-step scheme (production) | 16.8 | ok | True | 0 | 4.53e-05 | 11.1 | 16.6 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 1.24e-05 | 22.5 | 33.6 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 2.73e-05 | 14.9 | 22.3 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | ok | True | 0 | 4.52e-05 | 10.5 | 15.6 |
| weak heater | RK3 | 2 | ok | True | 0 | 2.84e-06 | 6.32 | 9.44 |
| weak heater | RK3 | 3 | ok | True | 0 | 4.51e-06 | 4.21 | 6.28 |
| weak heater | RK3 | 4 | ok | True | 0 | 0.000888 | 3.17 | 4.73 |
| weak heater | RK3 | 6 | nonfinite | False | 0 | nan | 2.25 | 3.35 |
| weak heater | RK3 | 8 | nonfinite | False | 0 | nan | 1.69 | 2.52 |
| weak heater | RK3 | 12 | nonfinite | False | 0 | nan | 1.12 | 1.68 |
| weak heater | RK3 | 16 | nonfinite | False | 0 | nan | 0.842 | 1.26 |
| weak heater | RK3 | 24 | nonfinite | False | 0 | nan | 0.561 | 0.837 |
| weak heater | RK3 | 32 | nonfinite | False | 0 | nan | 0.422 | 0.629 |
| weak heater | ARK3 | 5 | ok | True | 0 | 1.6e-05 | 16.3 | 24.3 |
| weak heater | ARK3 | 10 | ok | True | 0 | 3.41e-05 | 9.03 | 13.5 |
| weak heater | ARK3 | 16.8 | ok | True | 0 | 5.36e-05 | 5.92 | 8.83 |
| weak heater | three-step scheme, every pass loop converged (diagnostic) | 5 | ok | True | 0 | 1.24e-05 | 55.2 | 82.4 |
| weak heater | three-step scheme, every pass loop converged (diagnostic) | 10 | ok | True | 0 | 2.73e-05 | 31.6 | 47.2 |
| Taylor–Green | RK3 | 2.5 | nonfinite | False | 0 | nan | 1.57 | 7.84 |
| Taylor–Green | RK3 | 3 | nonfinite | False | 0 | nan | 1.33 | 6.66 |
| Taylor–Green | RK3 | 4 | nonfinite | False | 0 | nan | 0.999 | 5 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| strong heater | three-step scheme (production) | 4 | 7.56e-07 | 55.3 | 6.06 | 0.11 |
| strong heater | three-step scheme (production) | 8 | 1.17e-06 | 29 | 5.97 | 0.21 |
| strong heater | three-step scheme (production) | 16 | 3.08e-06 | 16.5 | 5.78 | 0.35 |
| strong heater | three-step scheme (production) | 28.2 | 4.82e-06 | 10.7 | 5.69 | 0.53 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 4 | 7.56e-07 | 35.3 | 6.06 | 0.17 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 8 | 1.17e-06 | 19.3 | 5.97 | 0.31 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 16 | 3.08e-06 | 10.3 | 5.78 | 0.56 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | 4.82e-06 | 6.95 | 5.69 | 0.82 |
| hot conduction bump | three-step scheme (production) | 8 | 4.1e-09 | 28.2 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 16 | 3.12e-08 | 16.1 | 8.75 | 0.54 |
| hot conduction bump | three-step scheme (production) | 32 | 1.18e-07 | 9.38 | 8.32 | 0.89 |
| hot conduction bump | three-step scheme (production) | 50 | 3.66e-07 | 6.83 | 7.96 | 1.17 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 8 | 4.7e-09 | 19.1 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 16 | 3.17e-08 | 11.2 | 8.74 | 0.78 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 32 | 1.19e-07 | 6.5 | 8.32 | 1.28 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | 3.68e-07 | 4.93 | 7.96 | 1.62 |
| weak heater | three-step scheme (production) | 5 | 1.24e-05 | 45.6 | 5.95 | 0.13 |
| weak heater | three-step scheme (production) | 10 | 2.73e-05 | 24.6 | 5.7 | 0.23 |
| weak heater | three-step scheme (production) | 16.8 | 4.53e-05 | 16.6 | 5.55 | 0.33 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 5 | 1.24e-05 | 33.6 | 5.95 | 0.18 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 10 | 2.73e-05 | 22.3 | 5.7 | 0.26 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | 4.52e-05 | 15.6 | 5.55 | 0.36 |

## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)

| case | method | rungs (M) | orders |
|---|---|---|---|
| slab with pressure | RK3 | 2.5, 3, 4 | -2.59, 3.04 |
| strong heater | three-step scheme (production) | 4, 8, 16, 28.2 | 0.63, 1.40, 0.79 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 4, 8, 16, 28.2 | 0.63, 1.40, 0.79 |
| strong heater | RK3 | 2, 3, 4 | 0.50, 28.61 |
| strong heater | ARK3 | 4, 8, 16, 28.2 | 1.20, 1.08, 0.91 |
| strong heater | three-step scheme, every pass loop converged (diagnostic) | 8, 16 | 1.40 |
| hot conduction bump | three-step scheme (production) | 8, 16, 32, 50 | 2.93, 1.92, 2.53 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 8, 16, 32, 50 | 2.76, 1.90, 2.54 |
| hot conduction bump | RK3 | 2, 3 | 26.21 |
| hot conduction bump | ARK3 | 8, 16, 32, 50 | 2.82, 2.75, 2.69 |
| hot conduction bump | three-step scheme, every pass loop converged (diagnostic) | 16, 32 | 1.89 |
| weak heater | three-step scheme (production) | 5, 10, 16.8 | 1.14, 0.98 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 5, 10, 16.8 | 1.14, 0.98 |
| weak heater | RK3 | 2, 3, 4 | 1.15, 18.36 |
| weak heater | ARK3 | 5, 10, 16.8 | 1.09, 0.88 |
| weak heater | three-step scheme, every pass loop converged (diagnostic) | 5, 10 | 1.14 |


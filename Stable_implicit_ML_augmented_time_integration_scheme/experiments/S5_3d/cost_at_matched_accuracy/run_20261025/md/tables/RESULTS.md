# Cost at matched accuracy, six 64^3 cases (cost_at_matched_accuracy_20261025)

Methods: production three-step scheme; the best ML-augmented arm (+ warm-started solves + learned estimate); RK3 at M = [0.5, 1, 1.25, 1.5, 2] x h_RK3; ARK3 at the production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node.

## 1. Every run, per case x method x M

| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |
|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 2.5 | ok | True | 0 | 6.99e-09 | 19.9 | 99.7 |
| Kelvin–Helmholtz | three-step scheme (production) | 5 | ok | True | 0 | 2.89e-08 | 15 | 75 |
| Kelvin–Helmholtz | three-step scheme (production) | 10 | ok | True | 0 | 1.07e-07 | 14.3 | 71.3 |
| Kelvin–Helmholtz | three-step scheme (production) | 20 | ok | True | 0 | 5.09e-07 | 14.6 | 73 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 6.95e-09 | 14.5 | 72.5 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 2.89e-08 | 9.12 | 45.6 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 1.07e-07 | 9.8 | 49 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 5.09e-07 | 12 | 59.9 |
| Kelvin–Helmholtz | RK3 | 0.5 | ok | True | 0 | 3e-10 | 7.5 | 37.5 |
| Kelvin–Helmholtz | RK3 | 1 | ok | True | 0 | 2.61e-09 | 3.74 | 18.7 |
| Kelvin–Helmholtz | RK3 | 1.25 | ok | True | 0 | 5.13e-09 | 3 | 15 |
| Kelvin–Helmholtz | RK3 | 1.5 | ok | True | 0 | 8.95e-09 | 2.49 | 12.5 |
| Kelvin–Helmholtz | RK3 | 2 | ok | True | 0 | 2.11e-08 | 1.87 | 9.37 |
| Kelvin–Helmholtz | ARK3 | 5 | ok | True | 0 | 8.01e-08 | 4.38 | 21.9 |
| Kelvin–Helmholtz | ARK3 | 10 | ok | True | 0 | 5.37e-07 | 2.48 | 12.4 |
| slab with pressure | three-step scheme (production) | 2.5 | ok | True | 0 | 0.000268 | 19.4 | 97 |
| slab with pressure | three-step scheme (production) | 5 | ok | True | 0 | 0.000464 | 11.3 | 56.4 |
| slab with pressure | three-step scheme (production) | 10 | ok | True | 0 | 0.000856 | 8.12 | 40.6 |
| slab with pressure | three-step scheme (production) | 20 | ok | True | 0 | 0.00173 | 9.75 | 48.8 |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 0.000268 | 15.8 | 78.9 |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 0.000464 | 9.31 | 46.5 |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 0.000856 | 6.5 | 32.5 |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 0.00173 | 7.77 | 38.9 |
| slab with pressure | RK3 | 0.5 | ok | True | 0 | 2.49e-05 | 7.51 | 37.6 |
| slab with pressure | RK3 | 1 | ok | True | 0 | 4.88e-05 | 3.75 | 18.8 |
| slab with pressure | RK3 | 1.25 | ok | True | 0 | 5.64e-05 | 3 | 15 |
| slab with pressure | RK3 | 1.5 | ok | True | 0 | 0.000148 | 2.49 | 12.5 |
| slab with pressure | RK3 | 2 | ok | True | 0 | 0.000117 | 1.88 | 9.38 |
| slab with pressure | ARK3 | 5 | ok | True | 0 | 0.000564 | 4.74 | 23.7 |
| slab with pressure | ARK3 | 10 | ok | True | 0 | 0.00218 | 2.05 | 10.2 |
| strong heater | three-step scheme (production) | 28.2 | ok | True | 0 | 4.82e-06 | 8.11 | 8.97 |
| strong heater | three-step scheme (production) | 56.5 | ok | True | 0 | 8.8e-06 | 4.97 | 5.5 |
| strong heater | three-step scheme (production) | 113 | ok | True | 0 | 1.28e-05 | 3.51 | 3.88 |
| strong heater | three-step scheme (production) | 226 | ok | True | 0 | 2.52e-05 | 2.55 | 2.82 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | ok | True | 0 | 4.82e-06 | 5.48 | 6.06 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | ok | True | 0 | 8.8e-06 | 3.74 | 4.13 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | ok | True | 0 | 1.28e-05 | 2.62 | 2.9 |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | ok | True | 0 | 2.52e-05 | 2.04 | 2.25 |
| strong heater | RK3 | 0.5 | ok | True | 0 | 5.65e-08 | 34.1 | 37.8 |
| strong heater | RK3 | 1 | ok | True | 0 | 9.07e-08 | 17.1 | 18.9 |
| strong heater | RK3 | 1.25 | ok | True | 0 | 1.33e-07 | 13.7 | 15.1 |
| strong heater | RK3 | 1.5 | ok | True | 0 | 1.5e-07 | 11.4 | 12.6 |
| strong heater | RK3 | 2 | ok | True | 0 | 2.28e-07 | 8.54 | 9.45 |
| strong heater | ARK3 | 56.5 | ok | True | 0 | 1.24e-05 | 2.3 | 2.54 |
| strong heater | ARK3 | 113 | ok | True | 0 | 2.98e-05 | 1.3 | 1.44 |
| hot conduction bump | three-step scheme (production) | 50 | ok | True | 0 | 3.66e-07 | 9.21 | 5.75 |
| hot conduction bump | three-step scheme (production) | 100 | ok | True | 0 | 1.39e-06 | 6.27 | 3.92 |
| hot conduction bump | three-step scheme (production) | 200 | ok | True | 0 | 5.85e-06 | 4.63 | 2.9 |
| hot conduction bump | three-step scheme (production) | 400 | ok | True | 0 | 1.89e-05 | 3.44 | 2.15 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | ok | True | 0 | 3.68e-07 | 6.87 | 4.29 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 100 | ok | True | 0 | 1.39e-06 | 4.75 | 2.97 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 200 | ok | True | 0 | 5.85e-06 | 3.8 | 2.38 |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 400 | ok | True | 0 | 1.89e-05 | 3.06 | 1.91 |
| hot conduction bump | RK3 | 0.5 | ok | True | 0 | 6.31e-11 | 60 | 37.5 |
| hot conduction bump | RK3 | 1 | ok | True | 0 | 5.85e-10 | 30 | 18.7 |
| hot conduction bump | RK3 | 1.25 | ok | True | 0 | 1.17e-09 | 24 | 15 |
| hot conduction bump | RK3 | 1.5 | ok | True | 0 | 2.06e-09 | 20 | 12.5 |
| hot conduction bump | RK3 | 2 | ok | True | 0 | 5.04e-09 | 15 | 9.37 |
| hot conduction bump | ARK3 | 100 | ok | True | 0 | 7.73e-05 | 2.19 | 1.37 |
| hot conduction bump | ARK3 | 200 | inadmissible | False | 0 | - | 0.418 | 0.261 |
| weak heater | three-step scheme (production) | 16.8 | ok | True | 0 | 4.53e-05 | 9.22 | 13.8 |
| weak heater | three-step scheme (production) | 33.5 | ok | True | 0 | 8.91e-05 | 7.33 | 10.9 |
| weak heater | three-step scheme (production) | 67 | ok | True | 0 | 0.000157 | 4.6 | 6.87 |
| weak heater | three-step scheme (production) | 134 | ok | True | 0 | 0.000239 | 3.65 | 5.45 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | ok | True | 0 | 4.52e-05 | 9.11 | 13.6 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | ok | True | 0 | 8.91e-05 | 5.65 | 8.44 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | ok | True | 0 | 0.000157 | 3.86 | 5.76 |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | ok | True | 0 | 0.000239 | 3.14 | 4.68 |
| weak heater | RK3 | 0.5 | ok | True | 0 | 7.97e-07 | 25.3 | 37.8 |
| weak heater | RK3 | 1 | ok | True | 0 | 1.4e-06 | 12.7 | 18.9 |
| weak heater | RK3 | 1.25 | ok | True | 0 | 1.81e-06 | 10.1 | 15.1 |
| weak heater | RK3 | 1.5 | ok | True | 0 | 1.91e-06 | 8.46 | 12.6 |
| weak heater | RK3 | 2 | ok | True | 0 | 2.84e-06 | 6.34 | 9.46 |
| weak heater | ARK3 | 33.5 | ok | True | 0 | 0.000123 | 2.83 | 4.22 |
| weak heater | ARK3 | 67 | ok | True | 0 | 0.000281 | 1.59 | 2.37 |
| Taylor–Green | three-step scheme (production) | 2.5 | ok | True | 0 | 4.42e-10 | 14.9 | 74.5 |
| Taylor–Green | three-step scheme (production) | 5 | ok | True | 0 | 2.14e-09 | 9.37 | 46.9 |
| Taylor–Green | three-step scheme (production) | 10 | ok | True | 0 | 5.46e-09 | 8.72 | 43.6 |
| Taylor–Green | three-step scheme (production) | 20 | ok | True | 0 | 4.68e-08 | 26.1 | 131 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 2.5 | ok | True | 0 | 4.73e-10 | 10.7 | 53.4 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 5 | ok | True | 0 | 2.14e-09 | 6.82 | 34.1 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 10 | ok | True | 0 | 5.46e-09 | 6.02 | 30.1 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 20 | ok | True | 0 | 4.68e-08 | 15.8 | 79.1 |
| Taylor–Green | RK3 | 0.5 | ok | True | 0 | 1.95e-11 | 7.51 | 37.5 |
| Taylor–Green | RK3 | 1 | ok | True | 0 | 1.75e-10 | 3.75 | 18.8 |
| Taylor–Green | RK3 | 1.25 | ok | True | 0 | 3.45e-10 | 3 | 15 |
| Taylor–Green | RK3 | 1.5 | ok | True | 0 | 6.04e-10 | 2.49 | 12.5 |
| Taylor–Green | RK3 | 2 | ok | True | 0 | 1.43e-09 | 1.88 | 9.38 |
| Taylor–Green | ARK3 | 5 | ok | True | 0 | 5.69e-09 | 5.02 | 25.1 |
| Taylor–Green | ARK3 | 10 | ok | True | 0 | 3.87e-08 | 2.46 | 12.3 |

## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)

| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |
|---|---|---|---|---|---|
| Kelvin–Helmholtz | 2.61e-09 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |
| slab with pressure | 4.88e-05 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |
| strong heater | 9.07e-08 | not bracketed | not bracketed | not bracketed | 226 / 226 / 2 |
| hot conduction bump | 5.85e-10 | not bracketed | not bracketed | not bracketed | 400 / 400 / 2 |
| weak heater | 1.4e-06 | not bracketed | not bracketed | not bracketed | 134 / 134 / 2 |
| Taylor–Green | 1.75e-10 | not bracketed | not bracketed | not bracketed | 20 / 20 / 2 |

'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from above.

## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)

| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |
|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | three-step scheme (production) | 2.5 | 6.99e-09 | 99.7 | 13.5 | 0.14 |
| Kelvin–Helmholtz | three-step scheme (production) | 5 | 2.89e-08 | 75 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme (production) | 10 | 1.07e-07 | 71.3 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme (production) | 20 | 5.09e-07 | 73 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 2.5 | 6.95e-09 | 72.5 | 13.5 | 0.19 |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 5 | 2.89e-08 | 45.6 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 10 | 1.07e-07 | 49 | outside RK3's ladder | - |
| Kelvin–Helmholtz | three-step scheme + warm-started solves + learned estimate | 20 | 5.09e-07 | 59.9 | outside RK3's ladder | - |
| slab with pressure | three-step scheme (production) | 2.5 | 0.000268 | 97 | outside RK3's ladder | - |
| slab with pressure | three-step scheme (production) | 5 | 0.000464 | 56.4 | outside RK3's ladder | - |
| slab with pressure | three-step scheme (production) | 10 | 0.000856 | 40.6 | outside RK3's ladder | - |
| slab with pressure | three-step scheme (production) | 20 | 0.00173 | 48.8 | outside RK3's ladder | - |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 2.5 | 0.000268 | 78.9 | outside RK3's ladder | - |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 5 | 0.000464 | 46.5 | outside RK3's ladder | - |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 10 | 0.000856 | 32.5 | outside RK3's ladder | - |
| slab with pressure | three-step scheme + warm-started solves + learned estimate | 20 | 0.00173 | 38.9 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 28.2 | 4.82e-06 | 8.97 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 56.5 | 8.8e-06 | 5.5 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 113 | 1.28e-05 | 3.88 | outside RK3's ladder | - |
| strong heater | three-step scheme (production) | 226 | 2.52e-05 | 2.82 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 28.2 | 4.82e-06 | 6.06 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 56.5 | 8.8e-06 | 4.13 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 113 | 1.28e-05 | 2.9 | outside RK3's ladder | - |
| strong heater | three-step scheme + warm-started solves + learned estimate | 226 | 2.52e-05 | 2.25 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 50 | 3.66e-07 | 5.75 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 100 | 1.39e-06 | 3.92 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 200 | 5.85e-06 | 2.9 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme (production) | 400 | 1.89e-05 | 2.15 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 50 | 3.68e-07 | 4.29 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 100 | 1.39e-06 | 2.97 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 200 | 5.85e-06 | 2.38 | outside RK3's ladder | - |
| hot conduction bump | three-step scheme + warm-started solves + learned estimate | 400 | 1.89e-05 | 1.91 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 16.8 | 4.53e-05 | 13.8 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 33.5 | 8.91e-05 | 10.9 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 67 | 0.000157 | 6.87 | outside RK3's ladder | - |
| weak heater | three-step scheme (production) | 134 | 0.000239 | 5.45 | outside RK3's ladder | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 16.8 | 4.52e-05 | 13.6 | outside RK3's ladder | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 33.5 | 8.91e-05 | 8.44 | outside RK3's ladder | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 67 | 0.000157 | 5.76 | outside RK3's ladder | - |
| weak heater | three-step scheme + warm-started solves + learned estimate | 134 | 0.000239 | 4.68 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme (production) | 2.5 | 4.42e-10 | 74.5 | 13.8 | 0.19 |
| Taylor–Green | three-step scheme (production) | 5 | 2.14e-09 | 46.9 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme (production) | 10 | 5.46e-09 | 43.6 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme (production) | 20 | 4.68e-08 | 131 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 2.5 | 4.73e-10 | 53.4 | 13.5 | 0.25 |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 5 | 2.14e-09 | 34.1 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 10 | 5.46e-09 | 30.1 | outside RK3's ladder | - |
| Taylor–Green | three-step scheme + warm-started solves + learned estimate | 20 | 4.68e-08 | 79.1 | outside RK3's ladder | - |


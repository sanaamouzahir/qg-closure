# Learned predictor on top of the accepted scheme (learned_predictor_20261025)

Arms: accepted = accepted scheme (warm solves + learned estimate, rational predictor); quintic = accepted scheme + free quintic predictor; learned = accepted scheme + learned predictor. 'Same accuracy' = error at T <= 1.05 x the accepted scheme at the same (case, M).

## 1. Predictor a-priori (per case, M): median |u_{n+1} - u_P| / |u_{n+1} - u_Q|

| set | case | M | n | learned predictor | rational predictor (one action) |
|---|---|---|---|---|---|
| train | Kelvin–Helmholtz | 2.5 | 77 | 1.332 | 0.489 |
| train | Kelvin–Helmholtz | 5 | 37 | 1.187 | 0.463 |
| train | Kelvin–Helmholtz | 10 | 17 | 1.728 | 0.589 |
| train | slab with pressure | 2.5 | 77 | 15.043 | 0.589 |
| train | slab with pressure | 5 | 37 | 7.007 | 0.335 |
| train | slab with pressure | 10 | 17 | 6.959 | 0.358 |
| train | strong heater | 28.25 | 29 | 7.486 | 0.322 |
| train | strong heater | 56.5 | 13 | 6.187 | 0.319 |
| train | strong heater | 113 | 5 | 5.494 | 0.328 |
| val | hot conduction bump | 50 | 29 | 2.436 | 0.770 |
| val | hot conduction bump | 100 | 13 | 1.053 | 0.488 |
| val | hot conduction bump | 200 | 5 | 1.096 | 0.186 |
| test | weak heater | 33.5 | 17 | 6.338 | 0.336 |
| test | Taylor–Green | 5 | 37 | 1.340 | 0.277 |

## 2. Per (case, M, arm)

| case | split | M | arm | status | passes/step | actions/step | predictor fallbacks | error at T | error / accepted | wall (s) | wall / accepted | wall per h / RK3 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | train | 5 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 2.41 | 3.78 | 0 | 2.89e-08 | 1.000 | 9.01 | 1.000 | 2.41 | reference |
| Kelvin–Helmholtz | train | 5 | accepted scheme + free quintic predictor | ok | 3.57 | 3.97 | 0 | 2.86e-08 | 0.991 | 9.65 | 1.071 | 2.58 | same accuracy, wall 1.07x |
| Kelvin–Helmholtz | train | 5 | accepted scheme + learned predictor | ok | 3.54 | 3.95 | 0 | 2.87e-08 | 0.994 | 9.88 | 1.097 | 2.64 | same accuracy, wall 1.10x |
| Kelvin–Helmholtz | train | 10 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 7.47 | 9.41 | 0 | 1.07e-07 | 1.000 | 9.95 | 1.000 | 2.66 | reference |
| Kelvin–Helmholtz | train | 10 | accepted scheme + free quintic predictor | ok | 8.24 | 9.94 | 3 | 1.07e-07 | 0.999 | 10.2 | 1.025 | 2.73 | same accuracy, wall 1.03x |
| Kelvin–Helmholtz | train | 10 | accepted scheme + learned predictor | ok | 8.24 | 9.94 | 3 | 1.07e-07 | 0.999 | 10.5 | 1.051 | 2.79 | same accuracy, wall 1.05x |
| slab with pressure | train | 5 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 2.65 | 4.16 | 0 | 0.000464 | 1.000 | 9.56 | 1.000 | 2.54 | reference |
| slab with pressure | train | 5 | accepted scheme + free quintic predictor | ok | 2.86 | 3.41 | 0 | 0.000462 | 0.996 | 8.91 | 0.932 | 2.37 | same accuracy, wall 0.93x |
| slab with pressure | train | 5 | accepted scheme + learned predictor | ok | 3.57 | 4.19 | 3 | 0.000464 | 0.999 | 10.6 | 1.113 | 2.83 | same accuracy, wall 1.11x |
| slab with pressure | train | 10 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 3.47 | 6.06 | 0 | 0.000856 | 1.000 | 6.54 | 1.000 | 1.74 | reference |
| slab with pressure | train | 10 | accepted scheme + free quintic predictor | ok | 3.82 | 5.47 | 0 | 0.000863 | 1.008 | 6.18 | 0.945 | 1.65 | same accuracy, wall 0.95x |
| slab with pressure | train | 10 | accepted scheme + learned predictor | ok | 3.76 | 5.88 | 8 | 0.000866 | 1.011 | 6.8 | 1.040 | 1.81 | same accuracy, wall 1.04x |
| strong heater | train | 56.5 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 1.31 | 3.46 | 0 | 8.8e-06 | 1.000 | 3.72 | 1.000 | 0.22 | reference |
| strong heater | train | 56.5 | accepted scheme + free quintic predictor | ok | 1.38 | 2.62 | 0 | 8.8e-06 | 1.000 | 3.18 | 0.854 | 0.19 | same accuracy, wall 0.85x |
| strong heater | train | 56.5 | accepted scheme + learned predictor | ok | 2 | 3.23 | 0 | 8.8e-06 | 1.000 | 4.21 | 1.131 | 0.25 | same accuracy, wall 1.13x |
| strong heater | train | 113 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 1.8 | 6 | 0 | 1.28e-05 | 1.000 | 2.63 | 1.000 | 0.15 | reference |
| strong heater | train | 113 | accepted scheme + free quintic predictor | ok | 2.2 | 5.6 | 0 | 1.28e-05 | 0.999 | 2.6 | 0.988 | 0.15 | same accuracy, wall 0.99x |
| strong heater | train | 113 | accepted scheme + learned predictor | ok | 2 | 5.4 | 0 | 1.28e-05 | 0.999 | 2.75 | 1.046 | 0.16 | same accuracy, wall 1.05x |
| hot conduction bump | val | 100 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 1.46 | 4.23 | 0 | 1.39e-06 | 1.000 | 4.78 | 1.000 | 0.16 | reference |
| hot conduction bump | val | 100 | accepted scheme + free quintic predictor | ok | 1.46 | 3.31 | 0 | 1.66e-06 | 1.198 | 4.29 | 0.898 | 0.14 | LESS ACCURATE (1.2x) |
| hot conduction bump | val | 100 | accepted scheme + learned predictor | ok | 1.77 | 3.62 | 0 | 1.64e-06 | 1.186 | 4.53 | 0.948 | 0.15 | LESS ACCURATE (1.19x) |
| hot conduction bump | val | 200 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 2 | 8.4 | 0 | 5.85e-06 | 1.000 | 3.91 | 1.000 | 0.13 | reference |
| hot conduction bump | val | 200 | accepted scheme + free quintic predictor | ok | 2 | 7.6 | 0 | 6.08e-06 | 1.039 | 3.61 | 0.922 | 0.12 | same accuracy, wall 0.92x |
| hot conduction bump | val | 200 | accepted scheme + learned predictor | ok | 2 | 7.6 | 0 | 6.09e-06 | 1.041 | 3.63 | 0.928 | 0.12 | same accuracy, wall 0.93x |
| weak heater | test | 33.5 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 2 | 4.06 | 0 | 8.91e-05 | 1.000 | 5.8 | 1.000 | 0.46 | reference |
| weak heater | test | 33.5 | accepted scheme + free quintic predictor | ok | 2 | 3.12 | 0 | 8.92e-05 | 1.001 | 5.13 | 0.884 | 0.41 | same accuracy, wall 0.88x |
| weak heater | test | 33.5 | accepted scheme + learned predictor | ok | 2.29 | 3.41 | 0 | 8.93e-05 | 1.001 | 5.95 | 1.026 | 0.47 | same accuracy, wall 1.03x |
| weak heater | test | 67 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 2 | 5.71 | 0 | 0.000157 | 1.000 | 3.77 | 1.000 | 0.30 | reference |
| weak heater | test | 67 | accepted scheme + free quintic predictor | ok | 2.57 | 5.43 | 0 | 0.000162 | 1.034 | 3.95 | 1.045 | 0.31 | same accuracy, wall 1.05x |
| weak heater | test | 67 | accepted scheme + learned predictor | ok | 2.14 | 5.57 | 4 | 0.000161 | 1.029 | 3.9 | 1.033 | 0.31 | same accuracy, wall 1.03x |
| Taylor–Green | test | 5 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 1.35 | 2.65 | 0 | 2.14e-09 | 1.000 | 7.16 | 1.000 | 1.91 | reference |
| Taylor–Green | test | 5 | accepted scheme + free quintic predictor | ok | 2.38 | 2.7 | 0 | 2.1e-09 | 0.982 | 7.23 | 1.010 | 1.93 | same accuracy, wall 1.01x |
| Taylor–Green | test | 5 | accepted scheme + learned predictor | ok | 2.38 | 2.7 | 0 | 2.06e-09 | 0.966 | 7.5 | 1.047 | 2.00 | same accuracy, wall 1.05x |
| Taylor–Green | test | 10 | accepted scheme (warm solves + learned estimate, rational predictor) | ok | 3.71 | 5.35 | 0 | 5.46e-09 | 1.000 | 6.39 | 1.000 | 1.71 | reference |
| Taylor–Green | test | 10 | accepted scheme + free quintic predictor | ok | 4.41 | 5.12 | 0 | 5.03e-09 | 0.921 | 6.14 | 0.961 | 1.64 | same accuracy, wall 0.96x |
| Taylor–Green | test | 10 | accepted scheme + learned predictor | ok | 4.41 | 5.12 | 0 | 5.03e-09 | 0.921 | 6.4 | 1.002 | 1.71 | same accuracy, wall 1.00x |

## 3. Pre-registered verdict

- accepted scheme + free quintic predictor: 11 of 12 cells same accuracy + stable; wall vs accepted: 1.07, 1.03, 0.93, 0.95, 0.85, 0.99, 0.92, 0.88, 1.05, 1.01, 0.96 -> NOT accepted
- accepted scheme + learned predictor: 11 of 12 cells same accuracy + stable; wall vs accepted: 1.10, 1.05, 1.11, 1.04, 1.13, 1.05, 0.93, 1.03, 1.03, 1.05, 1.00 -> NOT accepted

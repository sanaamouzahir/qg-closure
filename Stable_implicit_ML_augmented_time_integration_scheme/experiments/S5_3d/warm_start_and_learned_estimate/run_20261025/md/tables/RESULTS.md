# Warm-started solves and the learned estimate on the six 64^3 cases (warm_start_and_learned_estimate_20261025)

Arms: base = three-step scheme (production); warm = + warm-started shifted solves; warm_n3 = + warm-started solves + learned estimate. Each adds one change to the previous one. Same S5 cell path as job 26560873 (cold run with errors at every reference point, then timed repeats; median wall). RK3 at h_RK3 = the comparator on this node. 'Same accuracy' = error at T <= 1.05 x the production scheme at the same (case, M).

## 1. Learned estimate, a-priori (per case, M): log10(estimate / exact)

Trained on 310 steps (train cases), validated on 48 (hot bump). The run-time estimate is e_bound x 10^min(0, net): never above the bound; an UNDER-estimate loosens the stop test.

| set | case | M | n | median | rms | under 2x | under 10x | worst |
|---|---|---|---|---|---|---|---|---|
| train | Kelvin–Helmholtz | 2.5 | 77 | -0.147 | 0.149 | 0% | 0% | -0.21 |
| train | Kelvin–Helmholtz | 5 | 37 | +0.000 | 0.000 | 0% | 0% | -0.00 |
| train | Kelvin–Helmholtz | 10 | 17 | +0.000 | 0.001 | 0% | 0% | +0.00 |
| train | slab with pressure | 2.5 | 77 | -0.101 | 0.199 | 18% | 0% | -0.45 |
| train | slab with pressure | 5 | 37 | -0.000 | 0.059 | 0% | 0% | -0.21 |
| train | slab with pressure | 10 | 17 | +0.000 | 0.010 | 0% | 0% | -0.04 |
| train | strong heater | 28.25 | 29 | -0.063 | 0.065 | 0% | 0% | -0.11 |
| train | strong heater | 56.5 | 13 | -0.000 | 0.018 | 0% | 0% | -0.05 |
| train | strong heater | 113 | 5 | -0.000 | 0.000 | 0% | 0% | -0.00 |
| train | strong heater | 226 | 1 | -0.000 | 0.000 | 0% | 0% | -0.00 |
| val | hot conduction bump | 50 | 29 | +0.092 | 0.120 | 0% | 0% | +0.06 |
| val | hot conduction bump | 100 | 13 | +0.165 | 0.187 | 0% | 0% | +0.11 |
| val | hot conduction bump | 200 | 5 | +0.265 | 0.278 | 0% | 0% | +0.22 |
| val | hot conduction bump | 400 | 1 | +0.372 | 0.372 | 0% | 0% | +0.37 |
| test | weak heater | 16.75 | 37 | -0.688 | 0.688 | 100% | 0% | -0.73 |
| test | weak heater | 33.5 | 17 | -0.516 | 0.524 | 100% | 0% | -0.61 |
| test | weak heater | 67 | 7 | -0.188 | 0.207 | 0% | 0% | -0.26 |
| test | weak heater | 134 | 2 | -0.000 | 0.000 | 0% | 0% | -0.00 |
| test | Taylor–Green | 2.5 | 77 | +0.000 | 0.030 | 0% | 0% | -0.26 |
| test | Taylor–Green | 5 | 37 | +0.000 | 0.004 | 0% | 0% | -0.02 |
| test | Taylor–Green | 10 | 17 | +0.001 | 0.008 | 0% | 0% | -0.00 |

## 2. Per (case, M, arm)

| case | split | M | arm | status | halvings | fallbacks | passes/step | actions/step | error at T | error / production | wall (s) | wall / production | wall per h / RK3 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz | train | 5 | three-step scheme (production) | ok | 0 | 0 | 2.41 | 4.76 | 2.89e-08 | 1.000 | 15.6 | 1.000 | 4.15 | reference |
| Kelvin–Helmholtz | train | 5 | + warm-started shifted solves | ok | 0 | 0 | 2.41 | 4.76 | 2.89e-08 | 1.000 | 14.3 | 0.918 | 3.82 | same accuracy, wall 0.92x |
| Kelvin–Helmholtz | train | 5 | + warm-started solves + learned estimate | ok | 0 | 0 | 2.41 | 3.78 | 2.89e-08 | 1.000 | 9.58 | 0.616 | 2.56 | same accuracy, wall 0.62x |
| Kelvin–Helmholtz | train | 10 | three-step scheme (production) | ok | 0 | 0 | 7.47 | 10.4 | 1.07e-07 | 1.000 | 17.7 | 1.000 | 4.72 | reference |
| Kelvin–Helmholtz | train | 10 | + warm-started shifted solves | ok | 0 | 0 | 7.47 | 10.4 | 1.07e-07 | 1.000 | 13.9 | 0.784 | 3.70 | same accuracy, wall 0.78x |
| Kelvin–Helmholtz | train | 10 | + warm-started solves + learned estimate | ok | 0 | 0 | 7.47 | 9.41 | 1.07e-07 | 1.000 | 11.7 | 0.662 | 3.13 | same accuracy, wall 0.66x |
| Kelvin–Helmholtz | train | 20 | three-step scheme (production) | ok | 0 | 7 | - | 158 | 5.09e-07 | 1.000 | 14.2 | 1.000 | 3.78 | reference |
| Kelvin–Helmholtz | train | 20 | + warm-started solves + learned estimate | ok | 0 | 7 | - | 158 | 5.09e-07 | 1.000 | 11.5 | 0.812 | 3.07 | same accuracy, wall 0.81x |
| slab with pressure | train | 5 | three-step scheme (production) | ok | 0 | 0 | 2.62 | 5.11 | 0.000464 | 1.000 | 11.7 | 1.000 | 3.12 | reference |
| slab with pressure | train | 5 | + warm-started shifted solves | ok | 0 | 0 | 2.62 | 5.11 | 0.000464 | 1.000 | 11.1 | 0.943 | 2.94 | same accuracy, wall 0.94x |
| slab with pressure | train | 5 | + warm-started solves + learned estimate | ok | 0 | 0 | 2.65 | 4.16 | 0.000464 | 1.000 | 9.51 | 0.812 | 2.53 | same accuracy, wall 0.81x |
| slab with pressure | train | 10 | three-step scheme (production) | ok | 0 | 0 | 3.47 | 7.06 | 0.000856 | 1.000 | 8.57 | 1.000 | 2.28 | reference |
| slab with pressure | train | 10 | + warm-started shifted solves | ok | 0 | 0 | 3.47 | 7.06 | 0.000856 | 1.000 | 8.03 | 0.937 | 2.14 | same accuracy, wall 0.94x |
| slab with pressure | train | 10 | + warm-started solves + learned estimate | ok | 0 | 0 | 3.47 | 6.06 | 0.000856 | 1.000 | 6.71 | 0.783 | 1.79 | same accuracy, wall 0.78x |
| slab with pressure | train | 20 | three-step scheme (production) | ok | 0 | 0 | 9 | 18 | 0.00173 | 1.000 | 9.59 | 1.000 | 2.55 | reference |
| slab with pressure | train | 20 | + warm-started solves + learned estimate | ok | 0 | 0 | 9 | 17 | 0.00173 | 1.000 | 7.5 | 0.782 | 2.00 | same accuracy, wall 0.78x |
| strong heater | train | 56.5 | three-step scheme (production) | ok | 0 | 0 | 1.31 | 4.46 | 8.8e-06 | 1.000 | 5.38 | 1.000 | 0.32 | reference |
| strong heater | train | 56.5 | + warm-started shifted solves | ok | 0 | 0 | 1.31 | 4.46 | 8.8e-06 | 1.000 | 4.37 | 0.811 | 0.26 | same accuracy, wall 0.81x |
| strong heater | train | 56.5 | + warm-started solves + learned estimate | ok | 0 | 0 | 1.31 | 3.46 | 8.8e-06 | 1.000 | 3.82 | 0.709 | 0.22 | same accuracy, wall 0.71x |
| strong heater | train | 113 | three-step scheme (production) | ok | 0 | 0 | 1.8 | 7 | 1.28e-05 | 1.000 | 3.72 | 1.000 | 0.22 | reference |
| strong heater | train | 113 | + warm-started shifted solves | ok | 0 | 0 | 1.8 | 7 | 1.28e-05 | 1.000 | 2.91 | 0.782 | 0.17 | same accuracy, wall 0.78x |
| strong heater | train | 113 | + warm-started solves + learned estimate | ok | 0 | 0 | 1.8 | 6 | 1.28e-05 | 1.000 | 2.6 | 0.700 | 0.15 | same accuracy, wall 0.70x |
| strong heater | train | 226 | three-step scheme (production) | ok | 0 | 0 | 2 | 22 | 2.52e-05 | 1.000 | 2.5 | 1.000 | 0.15 | reference |
| strong heater | train | 226 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 21 | 2.52e-05 | 1.000 | 1.95 | 0.780 | 0.11 | same accuracy, wall 0.78x |
| hot conduction bump | val | 100 | three-step scheme (production) | ok | 0 | 0 | 1.46 | 5.23 | 1.39e-06 | 1.000 | 6.3 | 1.000 | 0.21 | reference |
| hot conduction bump | val | 100 | + warm-started shifted solves | ok | 0 | 0 | 1.46 | 5.23 | 1.39e-06 | 1.000 | 5.57 | 0.884 | 0.19 | same accuracy, wall 0.88x |
| hot conduction bump | val | 100 | + warm-started solves + learned estimate | ok | 0 | 0 | 1.46 | 4.23 | 1.39e-06 | 0.998 | 4.62 | 0.732 | 0.15 | same accuracy, wall 0.73x |
| hot conduction bump | val | 200 | three-step scheme (production) | ok | 0 | 0 | 2 | 9.4 | 5.85e-06 | 1.000 | 5.18 | 1.000 | 0.17 | reference |
| hot conduction bump | val | 200 | + warm-started shifted solves | ok | 0 | 0 | 2 | 9.4 | 5.85e-06 | 1.000 | 4.5 | 0.869 | 0.15 | same accuracy, wall 0.87x |
| hot conduction bump | val | 200 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 8.4 | 5.85e-06 | 1.000 | 3.84 | 0.742 | 0.13 | same accuracy, wall 0.74x |
| hot conduction bump | val | 400 | three-step scheme (production) | ok | 0 | 0 | 2 | 33 | 1.89e-05 | 1.000 | 3.4 | 1.000 | 0.11 | reference |
| hot conduction bump | val | 400 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 32 | 1.89e-05 | 1.000 | 3 | 0.884 | 0.10 | same accuracy, wall 0.88x |
| weak heater | test | 33.5 | three-step scheme (production) | ok | 0 | 0 | 2 | 5.06 | 8.91e-05 | 1.000 | 6.97 | 1.000 | 0.55 | reference |
| weak heater | test | 33.5 | + warm-started shifted solves | ok | 0 | 0 | 2 | 5.06 | 8.91e-05 | 1.000 | 6.06 | 0.869 | 0.48 | same accuracy, wall 0.87x |
| weak heater | test | 33.5 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 4.06 | 8.91e-05 | 1.000 | 5.42 | 0.777 | 0.43 | same accuracy, wall 0.78x |
| weak heater | test | 67 | three-step scheme (production) | ok | 0 | 0 | 2 | 6.71 | 0.000157 | 1.000 | 4.48 | 1.000 | 0.35 | reference |
| weak heater | test | 67 | + warm-started shifted solves | ok | 0 | 0 | 2 | 6.71 | 0.000157 | 1.000 | 3.95 | 0.883 | 0.31 | same accuracy, wall 0.88x |
| weak heater | test | 67 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 5.71 | 0.000157 | 1.000 | 3.6 | 0.804 | 0.29 | same accuracy, wall 0.80x |
| weak heater | test | 134 | three-step scheme (production) | ok | 0 | 0 | 2 | 16 | 0.000239 | 1.000 | 3.48 | 1.000 | 0.28 | reference |
| weak heater | test | 134 | + warm-started solves + learned estimate | ok | 0 | 0 | 2 | 15 | 0.000239 | 1.000 | 2.99 | 0.860 | 0.24 | same accuracy, wall 0.86x |
| Taylor–Green | test | 5 | three-step scheme (production) | ok | 0 | 0 | 1.35 | 3.62 | 2.14e-09 | 1.000 | 9.34 | 1.000 | 2.50 | reference |
| Taylor–Green | test | 5 | + warm-started shifted solves | ok | 0 | 0 | 1.35 | 3.62 | 2.14e-09 | 1.000 | 8.76 | 0.937 | 2.34 | same accuracy, wall 0.94x |
| Taylor–Green | test | 5 | + warm-started solves + learned estimate | ok | 0 | 0 | 1.35 | 2.65 | 2.14e-09 | 1.000 | 6.77 | 0.724 | 1.81 | same accuracy, wall 0.72x |
| Taylor–Green | test | 10 | three-step scheme (production) | ok | 0 | 0 | 3.71 | 6.35 | 5.46e-09 | 1.000 | 8.6 | 1.000 | 2.30 | reference |
| Taylor–Green | test | 10 | + warm-started shifted solves | ok | 0 | 0 | 3.71 | 6.35 | 5.46e-09 | 1.000 | 7.06 | 0.821 | 1.89 | same accuracy, wall 0.82x |
| Taylor–Green | test | 10 | + warm-started solves + learned estimate | ok | 0 | 0 | 3.71 | 5.35 | 5.46e-09 | 1.000 | 5.87 | 0.682 | 1.57 | same accuracy, wall 0.68x |
| Taylor–Green | test | 20 | three-step scheme (production) | ok | 0 | 0 | 37.6 | 41.9 | 4.68e-08 | 1.000 | 26 | 1.000 | 6.95 | reference |
| Taylor–Green | test | 20 | + warm-started solves + learned estimate | ok | 0 | 0 | 37.6 | 40.9 | 4.68e-08 | 1.000 | 15.7 | 0.603 | 4.19 | same accuracy, wall 0.60x |

RK3 at h_RK3 per case: Kelvin–Helmholtz error at T 2.61e-09, wall per h 0.0187 s; slab with pressure error at T 4.88e-05, wall per h 0.0188 s; strong heater error at T 9.07e-08, wall per h 0.0189 s; hot conduction bump error at T 5.85e-10, wall per h 0.0188 s; weak heater error at T 1.4e-06, wall per h 0.0189 s; Taylor–Green error at T 1.75e-10, wall per h 0.0187 s

## 3. Pre-registered verdict

- + warm-started shifted solves: 12 of 12 production cells at the same accuracy and stable; wall vs production per cell: 0.78, 0.92, 0.94, 0.94, 0.78, 0.81, 0.87, 0.88, 0.88, 0.87, 0.82, 0.94. ACCEPTED iff all cells pass and every wall ratio < 1. -> ACCEPTED
- + warm-started solves + learned estimate: 12 of 12 production cells at the same accuracy and stable; wall vs production per cell: 0.66, 0.62, 0.78, 0.81, 0.70, 0.71, 0.74, 0.73, 0.80, 0.78, 0.68, 0.72. ACCEPTED iff all cells pass and every wall ratio < 1. -> ACCEPTED
- stretch rungs (stability): Taylor–Green M=20 three-step scheme (production): stable; Taylor–Green M=20 + warm-started solves + learned estimate: stable; Kelvin–Helmholtz M=20 three-step scheme (production): stable; Kelvin–Helmholtz M=20 + warm-started solves + learned estimate: stable; slab with pressure M=20 three-step scheme (production): stable; slab with pressure M=20 + warm-started solves + learned estimate: stable; strong heater M=226 three-step scheme (production): stable; strong heater M=226 + warm-started solves + learned estimate: stable; weak heater M=134 three-step scheme (production): stable; weak heater M=134 + warm-started solves + learned estimate: stable; hot conduction bump M=400 three-step scheme (production): stable; hot conduction bump M=400 + warm-started solves + learned estimate: stable


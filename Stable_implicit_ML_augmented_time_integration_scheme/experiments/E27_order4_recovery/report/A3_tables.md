# E27 A3 — 1D order read-out: rational (running) vs exact weights

N = 128, Δx = 1/128, γ = 5/3, R = 0.6, κ = κ0 T³; κ0 chosen so |x|max = 600 at acoustic CFL 0.5 (heat ratio 478). Scheme = adopted heat-only step mirrored in 1D (E18 StepA: L = exact heat Jacobian at u_n, sound out of L, 6c preconditioner, chord at u_n, FD slope 1e-7, SBDF2 exact-L predictor, E1 + guard 1e-3 + ruled fail-safe, caps 10/100, τ_in 3e-2; FGMRES(10) instead of GCRO — declared) with LINEAR reconstruction weights (1/10, 6/10, 3/10). Start: u_0 and u_1 = u(Δt) from fine RK3 (exact start). Errors: scheme norm, all 128 cells × 3 fields.

## 1D entropy wave with conduction (E13 'spot': rho = 1 + 0.2 exp(-(d/0.05)^2), u = 0.3, p = 0.6)

κ0 = 2.351, h_RK3 = 1.1313e-05 (heat-limited; h_ac = 5.4087e-03), |λ(L_EE)|max = 1.9968e+05 at u_0.

Arms: **rational** = running weights, production form, adopted solver; **rational_u** = running weights, unmultiplied form (form check), adopted solver; **exact_u** = EXACT phi-weights (dense matrix functions), unmultiplied form, adopted solver; **rational_tight** = running weights, tight solve (floor-limited, tau_in 1e-8); **rational_u_tight** = running weights, unmultiplied, tight solve; **exact_u_tight** = exact weights, tight solve; **rational_u_tight_kconst** = DIAGNOSTIC constant kappa = kap0 Tmax^3 (kappa(T) nonlinearity removed), running, tight; **exact_u_tight_kconst** = DIAGNOSTIC constant kappa, exact weights, tight; **rational_u_tight_klin** = DIAGNOSTIC LINEAR heat (constant kappa and T = E/(rho0 c_v) in the heat term: L exact, N = flow only), running weights, tight; **exact_u_tight_klin** = DIAGNOSTIC LINEAR heat, exact weights, tight; **rational_u_tight_start3d** = DIAGNOSTIC start interval as in 3D (RK3 at h_RK3), running, tight; **exact_u_tight_start3d** = DIAGNOSTIC start as in 3D, exact weights, tight

| \|x\|max | Δt = M × h_RK3 (abs.) | ac. CFL | rational: e(Δt) / e(Δt/2) / order | rational_u: e(Δt) / e(Δt/2) / order | exact_u: e(Δt) / e(Δt/2) / order | rational_tight: e(Δt) / e(Δt/2) / order | rational_u_tight: e(Δt) / e(Δt/2) / order | exact_u_tight: e(Δt) / e(Δt/2) / order | rational_u_tight_kconst: e(Δt) / e(Δt/2) / order | exact_u_tight_kconst: e(Δt) / e(Δt/2) / order | rational_u_tight_klin: e(Δt) / e(Δt/2) / order | exact_u_tight_klin: e(Δt) / e(Δt/2) / order | rational_u_tight_start3d: e(Δt) / e(Δt/2) / order | exact_u_tight_start3d: e(Δt) / e(Δt/2) / order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.89 × (1.002e-05) | 0.002 | 1.05e-09 / 7.82e-12 / 7.07 | 1.05e-09 / 7.82e-12 / 7.07 | 1.06e-09 / 7.76e-12 / 7.09 | 1.74e-11 / 3.71e-12 / 2.23 | 1.74e-11 / 3.71e-12 / 2.23 | 1.60e-11 / 3.63e-12 / 2.14 | 1.03e-11 / 7.12e-13 / 3.85 | 1.04e-11 / 7.22e-13 / 3.85 | 7.81e-13 / 5.15e-14 / 3.92 | 7.73e-13 / 5.20e-14 / 3.89 | pending | pending |
| 8 | 3.54 × (4.006e-05) | 0.007 | 1.86e-09 / 4.50e-09 / -1.27 | 1.88e-09 / 4.48e-09 / -1.25 | 2.05e-09 / 4.48e-09 / -1.13 | 1.77e-09 / 1.62e-10 / 3.45 | 1.77e-09 / 1.62e-10 / 3.45 | 1.94e-09 / 1.73e-10 / 3.49 | 1.63e-09 / 1.41e-10 / 3.53 | 1.71e-09 / 1.46e-10 / 3.55 | 1.48e-10 / 1.17e-11 / 3.66 | 1.54e-10 / 1.20e-11 / 3.69 | 1.79e-09 / 1.74e-10 / 3.36 | 1.96e-09 / 1.85e-10 / 3.40 |
| 34 | 15.05 × (1.703e-04) | 0.028 | 1.03e-07 / 2.03e-08 / 2.34 | 1.20e-07 / 2.13e-08 / 2.49 | 1.30e-07 / 2.37e-08 / 2.46 | 1.11e-07 / 1.82e-08 / 2.61 | 1.11e-07 / 1.82e-08 / 2.61 | 1.36e-07 / 2.10e-08 / 2.70 | 1.60e-07 / 1.91e-08 / 3.06 | 1.70e-07 / 2.02e-08 / 3.07 | 1.51e-08 / 1.91e-09 / 2.98 | 1.60e-08 / 2.02e-09 / 2.99 | 1.11e-07 / 1.82e-08 / 2.61 | 1.37e-07 / 2.11e-08 / 2.70 |
| 150 | 66.40 × (7.512e-04) | 0.125 | 4.65e-06 / 6.53e-07 / 2.83 | 4.27e-06 / 6.57e-07 / 2.70 | 4.04e-06 / 6.67e-07 / 2.60 | 4.31e-06 / 6.64e-07 / 2.70 | 4.31e-06 / 6.64e-07 / 2.70 | 4.08e-06 / 6.71e-07 / 2.60 | 5.70e-06 / 1.27e-06 / 2.17 | 5.84e-06 / 1.33e-06 / 2.14 | 4.17e-07 / 1.11e-07 / 1.91 | 4.16e-07 / 1.14e-07 / 1.86 | pending | pending |
| 600 | 265.60 × (3.005e-03) | 0.500 | 4.47e-05 / 1.59e-05 / 1.49 | 4.44e-05 / 1.57e-05 / 1.50 | 3.74e-05 / 1.37e-05 / 1.45 | pending | pending | pending | pending | pending | pending | pending | pending | pending |

Ladder slope over |x| (fixed 20 steps; order = slope − 1):

| arm | 2→8 | 8→34 | 34→150 | 150→600 |
|---|---|---|---|---|
| rational | -0.59 | 1.78 | 1.56 | 0.63 |
| rational_u | -0.58 | 1.87 | 1.41 | 0.69 |
| exact_u | -0.52 | 1.87 | 1.32 | 0.60 |
| rational_tight | - | - | - | - |
| rational_u_tight | - | - | - | - |
| exact_u_tight | - | - | - | - |
| rational_u_tight_kconst | 2.65 | 2.17 | 1.41 | - |
| exact_u_tight_kconst | 2.68 | 2.18 | 1.38 | - |
| rational_u_tight_klin | 2.78 | 2.20 | 1.24 | - |
| exact_u_tight_klin | 2.82 | 2.21 | 1.19 | - |
| rational_u_tight_start3d | - | 1.86 | - | - |
| exact_u_tight_start3d | - | 1.93 | - | - |

Cost and solver (20-step march at Δt): f calls raw / wall s / clauses; reference self-error, RK3 h/4 error:

| \|x\|max | rational | rational_u | exact_u | rational_tight | rational_u_tight | exact_u_tight | rational_u_tight_kconst | exact_u_tight_kconst | rational_u_tight_klin | exact_u_tight_klin | rational_u_tight_start3d | exact_u_tight_start3d | ref self-err (RK4 h/16 vs h/32) | RK3 h/4 err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 281 / 1 / {'S0_rel1e-6': 17, 'E1': 3} | 281 / 17 / {'S0_rel1e-6': 17, 'E1': 3} | 281 / 33 / {'E1': 3, 'S0_rel1e-6': 17} | 921 / 7 / {'tight_floor': 17, 'tight_1e-10': 3} | 671 / 54 / {'tight_1e-10': 17, 'tight_floor': 3} | 691 / 584 / {'tight_1e-10': 17, 'tight_floor': 3} | 451 / 78 / {'tight_1e-10': 20} | 461 / 115 / {'tight_1e-10': 20} | 481 / 87 / {'tight_1e-10': 20} | 481 / 146 / {'tight_1e-10': 20} | - | - | 1.4e-15 | 3.1e-11 |
| 8 | 383 / 2 / {'E1': 20} | 383 / 29 / {'E1': 20} | 383 / 33 / {'E1': 20} | 10981 / 232 / {'tight_floor': 20} | 1205 / 77 / {'tight_floor': 20} | 1205 / 155 / {'tight_floor': 20} | 841 / 110 / {'tight_floor': 20} | 805 / 112 / {'tight_floor': 20} | 869 / 103 / {'tight_floor': 20} | 911 / 162 / {'tight_floor': 20} | 1217 / 101 / {'tight_floor': 20} | 1229 / 156 / {'tight_floor': 20} | 2.5e-15 | 3.7e-11 |
| 34 | 359 / 2 / {'E1': 20} | 353 / 43 / {'E1': 20} | 355 / 46 / {'E1': 20} | 14467 / 301 / {'tight_floor': 20} | 1703 / 114 / {'tight_floor': 20} | 1743 / 272 / {'tight_floor': 20} | 1219 / 87 / {'tight_floor': 20} | 1259 / 74 / {'tight_floor': 20} | 735 / 142 / {'tight_1e-10': 20} | 753 / 183 / {'tight_1e-10': 20} | 1691 / 188 / {'tight_floor': 20} | 1715 / 279 / {'tight_floor': 20} | 4.4e-15 | 1.2e-12 |
| 150 | 429 / 4 / {'E1': 20} | 383 / 47 / {'E1': 20} | 429 / 54 / {'E1': 20} | 27677 / 414 / {'tight_floor': 20} | 2777 / 203 / {'tight_floor': 20} | 2663 / 339 / {'tight_floor': 20} | 2317 / 245 / {'tight_floor': 20} | 2541 / 369 / {'tight_floor': 20} | 2529 / 317 / {'tight_floor': 20} | 2451 / 338 / {'tight_floor': 20} | - | - | 1.0e-14 | 1.7e-13 |
| 600 | 657 / 82 / {'FAIL_floor_gt_1e-3': 1, 'E1': 19} | 493 / 110 / {'E1': 20} | 521 / 167 / {'E1': 20} | - | - | - | - | - | - | - | - | - | 1.7e-14 | 9.0e-13 |

## 1D heated pulse (E13 'pulse': p = 0.6 (1 + 0.5 exp(-(d/0.05)^2)), rho = 1, u = 0)

κ0 = 0.7071, h_RK3 = 1.2020e-05 (heat-limited; h_ac = 5.7468e-03), |λ(L_EE)|max = 1.8793e+05 at u_0.

Arms: **rational** = running weights, production form, adopted solver; **rational_u** = running weights, unmultiplied form (form check), adopted solver; **exact_u** = EXACT phi-weights (dense matrix functions), unmultiplied form, adopted solver; **krylov_u** = exact weights through the Krylov code of A4 (3D code path check), adopted solver; **rational_tight** = running weights, tight solve (floor-limited, tau_in 1e-8); **rational_u_tight** = running weights, unmultiplied, tight solve; **exact_u_tight** = exact weights, tight solve; **rational_u_tight_kconst** = DIAGNOSTIC constant kappa = kap0 Tmax^3 (kappa(T) nonlinearity removed), running, tight; **exact_u_tight_kconst** = DIAGNOSTIC constant kappa, exact weights, tight; **rational_u_tight_klin** = DIAGNOSTIC LINEAR heat (constant kappa and T = E/(rho0 c_v) in the heat term: L exact, N = flow only), running weights, tight; **exact_u_tight_klin** = DIAGNOSTIC LINEAR heat, exact weights, tight; **rational_u_tight_start3d** = DIAGNOSTIC start interval as in 3D (RK3 at h_RK3), running, tight; **exact_u_tight_start3d** = DIAGNOSTIC start as in 3D, exact weights, tight

| \|x\|max | Δt = M × h_RK3 (abs.) | ac. CFL | rational: e(Δt) / e(Δt/2) / order | rational_u: e(Δt) / e(Δt/2) / order | exact_u: e(Δt) / e(Δt/2) / order | krylov_u: e(Δt) / e(Δt/2) / order | rational_tight: e(Δt) / e(Δt/2) / order | rational_u_tight: e(Δt) / e(Δt/2) / order | exact_u_tight: e(Δt) / e(Δt/2) / order | rational_u_tight_kconst: e(Δt) / e(Δt/2) / order | exact_u_tight_kconst: e(Δt) / e(Δt/2) / order | rational_u_tight_klin: e(Δt) / e(Δt/2) / order | exact_u_tight_klin: e(Δt) / e(Δt/2) / order | rational_u_tight_start3d: e(Δt) / e(Δt/2) / order | exact_u_tight_start3d: e(Δt) / e(Δt/2) / order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.89 × (1.064e-05) | 0.002 | 3.67e-10 / 2.91e-11 / 3.65 | 3.66e-10 / 2.91e-11 / 3.65 | 3.46e-10 / 2.84e-11 / 3.60 | pending | 3.72e-10 / 3.04e-11 / 3.61 | 3.72e-10 / 3.04e-11 / 3.61 | 3.51e-10 / 2.98e-11 / 3.56 | 1.58e-11 / 9.89e-13 / 4.00 | 1.48e-11 / 1.02e-12 / 3.85 | 1.58e-11 / 9.88e-13 / 4.00 | 1.48e-11 / 1.02e-12 / 3.85 | pending | pending |
| 8 | 3.54 × (4.257e-05) | 0.007 | 1.31e-08 / 1.38e-09 / 3.25 | 1.31e-08 / 1.37e-09 / 3.25 | 1.43e-08 / 1.50e-09 / 3.25 | 1.43e-08 / 1.50e-09 / 3.25 | 1.30e-08 / 1.37e-09 / 3.25 | 1.30e-08 / 1.37e-09 / 3.25 | 1.42e-08 / 1.50e-09 / 3.25 | 2.83e-09 / 2.23e-10 / 3.66 | 2.94e-09 / 2.29e-10 / 3.69 | 2.83e-09 / 2.23e-10 / 3.66 | 2.94e-09 / 2.29e-10 / 3.69 | 1.27e-08 / 1.35e-09 / 3.23 | 1.40e-08 / 1.51e-09 / 3.20 |
| 34 | 15.05 × (1.809e-04) | 0.028 | 3.83e-07 / 7.47e-08 / 2.36 | 3.84e-07 / 7.71e-08 / 2.32 | 4.62e-07 / 9.32e-08 / 2.31 | 4.62e-07 / 9.32e-08 / 2.31 | 3.82e-07 / 7.44e-08 / 2.36 | 3.82e-07 / 7.44e-08 / 2.36 | 4.61e-07 / 9.02e-08 / 2.35 | 2.92e-07 / 3.72e-08 / 2.97 | 3.12e-07 / 3.95e-08 / 2.98 | 2.93e-07 / 3.73e-08 / 2.97 | 3.12e-07 / 3.96e-08 / 2.98 | 3.83e-07 / 7.47e-08 / 2.36 | 4.61e-07 / 9.06e-08 / 2.35 |
| 150 | 66.40 × (7.982e-04) | 0.125 | 6.53e-06 / 2.18e-06 / 1.58 | 6.52e-06 / 2.18e-06 / 1.58 | 7.71e-06 / 2.64e-06 / 1.54 | pending | 6.53e-06 / 2.18e-06 / 1.58 | 6.53e-06 / 2.18e-06 / 1.58 | 7.72e-06 / 2.65e-06 / 1.54 | 8.81e-06 / 2.46e-06 / 1.84 | 9.11e-06 / 2.59e-06 / 1.81 | 9.20e-06 / 2.63e-06 / 1.81 | 9.51e-06 / 2.77e-06 / 1.78 | pending | pending |
| 600 | 265.60 × (3.193e-03) | 0.500 | 5.34e-04 / 1.77e-05 / 4.91 | 5.39e-05 / 1.76e-05 / 1.61 | 5.97e-05 / 2.05e-05 / 1.54 | pending | 4.55e-05 / 1.77e-05 / 1.36 | 4.55e-05 / 1.77e-05 / 1.36 | 5.33e-05 / 2.07e-05 / 1.37 | pending | pending | pending | pending | pending | pending |

Ladder slope over |x| (fixed 20 steps; order = slope − 1):

| arm | 2→8 | 8→34 | 34→150 | 150→600 |
|---|---|---|---|---|
| rational | 1.58 | 1.33 | 0.91 | 2.18 |
| rational_u | 1.58 | 1.34 | 0.91 | 0.52 |
| exact_u | 1.69 | 1.40 | 0.90 | 0.48 |
| krylov_u | - | 1.40 | - | - |
| rational_tight | 1.57 | 1.33 | 0.91 | 0.40 |
| rational_u_tight | 1.57 | 1.33 | 0.91 | 0.40 |
| exact_u_tight | 1.67 | 1.40 | 0.90 | 0.39 |
| rational_u_tight_kconst | 2.74 | 2.21 | 1.29 | - |
| exact_u_tight_kconst | 2.82 | 2.22 | 1.27 | - |
| rational_u_tight_klin | 2.74 | 2.21 | 1.32 | - |
| exact_u_tight_klin | 2.82 | 2.22 | 1.30 | - |
| rational_u_tight_start3d | - | 1.35 | - | - |
| exact_u_tight_start3d | - | 1.42 | - | - |

Cost and solver (20-step march at Δt): f calls raw / wall s / clauses; reference self-error, RK3 h/4 error:

| \|x\|max | rational | rational_u | exact_u | krylov_u | rational_tight | rational_u_tight | exact_u_tight | rational_u_tight_kconst | exact_u_tight_kconst | rational_u_tight_klin | exact_u_tight_klin | rational_u_tight_start3d | exact_u_tight_start3d | ref self-err (RK4 h/16 vs h/32) | RK3 h/4 err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 361 / 2 / {'E1': 20} | 361 / 18 / {'E1': 20} | 361 / 32 / {'E1': 20} | - | 1369 / 10 / {'tight_floor': 20} | 1353 / 39 / {'tight_floor': 20} | 1323 / 79 / {'tight_floor': 20} | 787 / 88 / {'tight_floor': 20} | 823 / 128 / {'tight_floor': 20} | 799 / 100 / {'tight_floor': 20} | 787 / 159 / {'tight_floor': 20} | - | - | 2.2e-14 | 1.1e-09 |
| 8 | 361 / 2 / {'E1': 20} | 361 / 24 / {'E1': 20} | 361 / 33 / {'E1': 20} | 361 / 101 / {'E1': 20} | 2001 / 32 / {'tight_floor': 20} | 1949 / 94 / {'tight_floor': 20} | 1953 / 202 / {'tight_floor': 20} | 855 / 90 / {'tight_floor': 20} | 897 / 127 / {'tight_floor': 20} | 857 / 102 / {'tight_floor': 20} | 845 / 120 / {'tight_floor': 20} | 1881 / 127 / {'tight_floor': 20} | 1867 / 184 / {'tight_floor': 20} | 2.7e-15 | 9.7e-11 |
| 34 | 419 / 3 / {'E1': 20} | 369 / 43 / {'E1': 20} | 369 / 48 / {'E1': 20} | 369 / 157 / {'E1': 20} | 11459 / 341 / {'tight_floor': 20} | 2567 / 126 / {'tight_floor': 20} | 2687 / 243 / {'tight_floor': 20} | 5369 / 223 / {'tight_floor': 20} | 6275 / 330 / {'tight_floor': 20} | 3593 / 328 / {'tight_floor': 20} | 3611 / 279 / {'tight_floor': 20} | 2611 / 246 / {'tight_floor': 20} | 2673 / 305 / {'tight_floor': 20} | 6.3e-15 | 1.1e-11 |
| 150 | 467 / 4 / {'E1': 20} | 377 / 35 / {'E1': 20} | 385 / 49 / {'E1': 20} | - | 21009 / 322 / {'tight_floor': 20} | 13789 / 220 / {'tight_floor': 20} | 14977 / 715 / {'tight_floor': 20} | 16581 / 920 / {'tight_floor': 20} | 18551 / 1237 / {'tight_floor': 20} | 13417 / 902 / {'tight_floor': 20} | 13367 / 887 / {'tight_floor': 20} | - | - | 9.9e-15 | 1.5e-13 |
| 600 | 719 / 45 / {'FAIL_floor_gt_1e-3': 4, 'E1': 16} | 541 / 86 / {'E1': 19, 'FAIL_floor_gt_1e-3': 1} | 525 / 150 / {'FAIL_floor_gt_1e-3': 1, 'E1': 19} | - | 33989 / 1474 / {'tight_floor': 20} | 29615 / 1758 / {'tight_floor': 20} | 29001 / 2091 / {'tight_floor': 20} | - | - | - | - | - | - | 1.4e-14 | 9.1e-12 |

## Scalar model (Prothero–Robinson: u' = λL u + λN u + g(t), exact u = cos(ωt), λL = −1e4)

| set | λN | x=2: e20 / pair order | x=8: e20 / pair order | x=34: e20 / pair order | x=150: e20 / pair order | x=600: e20 / pair order |
|---|---|---|---|---|---|---|
| running_omega1 | 0.0 | 1.94e-08 / 3.12 | 1.92e-06 / 1.99 | 3.25e-05 / 0.61 | 1.92e-04 / 0.10 | 6.36e-04 / 0.02 |
| running_omega1 | 0.3j | 1.94e-08 / 3.12 | 1.92e-06 / 1.99 | 3.25e-05 / 0.61 | 1.92e-04 / 0.10 | 6.36e-04 / 0.02 |
| exact_omega1 | 0.0 | 1.11e-16 / - | 4.44e-16 / - | 1.68e-14 / 2.24 | 3.47e-13 / 2.05 | 2.02e-12 / 2.08 |
| exact_omega1 | 0.3j | 3.33e-16 / 1.58 | 3.33e-16 / 15.58 | 1.68e-14 / 2.24 | 3.47e-13 / 2.05 | 2.02e-12 / 2.08 |
| running_omega10 | 0.0 | 1.94e-06 / 3.12 | 1.91e-04 / 1.99 | 3.00e-03 / 0.62 | 4.56e-04 / 1.21 | 1.78e-03 / 1.15 |
| running_omega10 | 0.3j | 1.94e-06 / 3.12 | 1.91e-04 / 1.99 | 3.00e-03 / 0.62 | 4.56e-04 / 1.21 | 1.78e-03 / 1.15 |
| exact_omega10 | 0.0 | 6.21e-14 / 3.84 | 5.60e-12 / 2.99 | 1.29e-10 / 2.22 | 3.62e-09 / 2.04 | 5.54e-08 / 1.93 |
| exact_omega10 | 0.3j | 6.21e-14 / 3.84 | 5.60e-12 / 2.99 | 1.29e-10 / 2.22 | 3.62e-09 / 2.04 | 5.54e-08 / 1.93 |


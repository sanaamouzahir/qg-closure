# Stage 1 — start candidates on the S family (one change against Stage 0 = ramp)

Built by `code/S/s_stage1.py` from `results/S/entries`. r = e_cand / e_oracle at the common end time; p_start = ln[(e_cand − e_oracle)(M2) / (e_cand − e_oracle)(M1)] / ln(M2/M1) over adjacent completed rungs (ruling 6). Start f = f of the start (ramp: ts1 history + ramp steps; oracle: 0 by J3).

## Second-order term: start or every step? (converged solve, base window)

- TGVL_128, start ramp: errors 2× 1.92e-12, 5× 1.68e-11, 10× 1.31e-10; pair orders 2→5 2.37; 5→10 2.96; fit A M² + B M⁴: A = 4.58e-13, B = 8.52e-15 (misfit 2.4 %); M² share at 2× 95 %, at 10× 35 %
- TGVL_128, start oracle: errors 2× 2.05e-12, 5× 1.98e-11, 10× 1.27e-10; pair orders 2→5 2.47; 5→10 2.68; fit A M² + B M⁴: A = 6.26e-13, B = 6.4e-15 (misfit 27.1 %); M² share at 2× 122 %, at 10× 49 %
- TGVL_128, start hermite: errors 2× 2.19e-12, 5× 3.19e-11, 10× 2.82e-10; pair orders 2→5 2.92; 5→10 3.14; fit A M² + B M⁴: A = 7.52e-13, B = 2.07e-14 (misfit 52.2 %); M² share at 2× 137 %, at 10× 27 %
- TGVL_64, start ramp: errors 2× 1.28e-10, 5× 1.25e-09, 10× 9.21e-09; pair orders 2→5 2.49; 5→10 2.88; fit A M² + B M⁴: A = 3.59e-11, B = 5.61e-13 (misfit 18.9 %); M² share at 2× 112 %, at 10× 39 %
- TGVL_64, start oracle: errors 2× 1.30e-10, 5× 1.26e-09, 10× 8.18e-09; pair orders 2→5 2.47; 5→10 2.70; fit A M² + B M⁴: A = 3.94e-11, B = 4.24e-13 (misfit 25.9 %); M² share at 2× 121 %, at 10× 48 %
- TGVL_64, start hermite: errors 2× 1.35e-10, 5× 1.64e-09, 10× 1.24e-08; pair orders 2→5 2.73; 5→10 2.91; fit A M² + B M⁴: A = 4.57e-11, B = 7.82e-13 (misfit 44.6 %); M² share at 2× 135 %, at 10× 37 %
- TGVm_64, start ramp: errors 2× 3.74e-11, 5× 6.86e-10, 10× 6.90e-09; pair orders 2→5 3.17; 5→10 3.33; fit A M² + B M⁴: A = 1.33e-11, B = 5.57e-13 (misfit 66.3 %); M² share at 2× 142 %, at 10× 19 %
- TGVm_64, start oracle: errors 2× 7.22e-12, 5× 2.14e-10, 10× 3.42e-09; pair orders 2→5 3.70; 5→10 4.00; fit A M² + B M⁴: A = 2.78e-14, B = 3.42e-13 (misfit 22.7 %); M² share at 2× 2 %, at 10× 0 %
- TGVm_64, start hermite: errors 2× 7.24e-12, 5× 2.15e-10, 10× 3.45e-09; pair orders 2→5 3.70; 5→10 4.00; fit A M² + B M⁴: A = -1.33e-14, B = 3.45e-13 (misfit 24.5 %); M² share at 2× -1 %, at 10× -0 %
- KHr_64, start ramp: errors 2× 5.13e-09, 5× 3.57e-08, 10× 1.66e-07; pair orders 2→5 2.12; 5→10 2.21; fit A M² + B M⁴: A = 1.35e-09, B = 3.07e-12 (misfit 6.2 %); M² share at 2× 105 %, at 10× 81 %
- KHr_64, start oracle: errors 2× 5.13e-09, 5× 3.56e-08, 10× 1.62e-07; pair orders 2→5 2.11; 5→10 2.19; fit A M² + B M⁴: A = 1.35e-09, B = 2.67e-12 (misfit 6.4 %); M² share at 2× 106 %, at 10× 84 %
- KHr_64, start hermite: errors 2× 5.13e-09, 5× 3.55e-08, 10× 1.61e-07; pair orders 2→5 2.11; 5→10 2.18; fit A M² + B M⁴: A = 1.35e-09, B = 2.58e-12 (misfit 6.5 %); M² share at 2× 106 %, at 10× 84 %
- KHm_64, start ramp: errors 2× 4.45e-08, 5× 1.96e-07, 10× 6.15e-07; pair orders 2→5 1.62; 5→10 1.65; fit A M² + B M⁴: A = 8.54e-09, B = -2.4e-11 (misfit 24.0 %); M² share at 2× 77 %, at 10× 139 %
- KHm_64, start oracle: errors 2× 4.44e-08, 5× 1.96e-07, 10× 6.12e-07; pair orders 2→5 1.62; 5→10 1.64; fit A M² + B M⁴: A = 8.55e-09, B = -2.42e-11 (misfit 24.0 %); M² share at 2× 77 %, at 10× 140 %
- KHm_64, start hermite: errors 2× 4.44e-08, 5× 1.96e-07, 10× 6.13e-07; pair orders 2→5 1.62; 5→10 1.64; fit A M² + B M⁴: A = 8.55e-09, B = -2.42e-11 (misfit 24.0 %); M² share at 2× 77 %, at 10× 140 %
- SLABprm_64, start ramp: errors 2× 1.20e-04, 5× 5.29e-04, 10× 8.65e-04; pair orders 2→5 1.62; 5→10 0.71; fit A M² + B M⁴: A = 2.55e-05, B = -1.69e-07 (misfit 17.2 %); M² share at 2× 85 %, at 10× 295 %
- SLABprm_64, start oracle: errors 2× 1.20e-04, 5× 5.29e-04, 10× 6.05e-04; pair orders 2→5 1.62; 5→10 0.20; fit A M² + B M⁴: A = 2.64e-05, B = -2.03e-07 (misfit 14.9 %); M² share at 2× 88 %, at 10× 436 %
- SLABprm_64, start hermite: errors 2× 1.20e-04, 5× 5.29e-04, 10× 1.13e-03; pair orders 2→5 1.62; 5→10 1.10; fit A M² + B M⁴: A = 2.47e-05, B = -1.34e-07 (misfit 19.6 %); M² share at 2× 82 %, at 10× 218 %

## Taylor–Green 128³ — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 1.92e-12 / 0.936 / 42 / 5216 / 555 | ok / 2.05e-12 / 1 / 0 / 5174 / 550 | ok / 2.19e-12 / 1.07 / 28 / 5202 / 551 | — | — |
| 5 | ok / 1.68e-11 / 0.848 / 54 / 2628 / 295 | ok / 1.98e-11 / 1 / 0 / 2574 / 289 | ok / 3.19e-11 / 1.62 / 30 / 2604 / 294 | — | — |
| 10 | ok / 1.31e-10 / 1.03 / 62 / 1458 / 177 | ok / 1.27e-10 / 1 / 0 / 1396 / 170 | ok / 2.82e-10 / 2.23 / 40 / 1436 / 176 | — | — |
p_start ramp: 2→5 n/a (e_cand ≤ e_oracle); 5→10 n/a (e_cand ≤ e_oracle)
p_start hermite: 2→5 4.86; 5→10 3.67

## Taylor–Green 128³ — UPWIND5, production, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 1.53e-10 / 1 / 30 / 2816 / 294 | ok / 1.53e-10 / 1 / 0 / 2786 / 293 | — | — | — |
| 5 | ok / 3.08e-11 / 0.967 / 30 / 1666 / 182 | ok / 3.18e-11 / 1 / 0 / 1636 / 181 | — | — | — |
| 10 | ok / 1.33e-10 / — / 46 / 1050 / 125 | — | — | — | — |
| 20 | ok / 1.61e-09 / — / 70 / 672 / 86.8 | — | — | — | — |
| 40 | ok / 4.27e-08 / — / 102 / 590 / 85.8 | — | — | — | — |
| 80 | ok / 2.58e-07 / — / 144 / 476 / 77.5 | — | — | — | — |
| 120 | ok / 7.14e-07 / — / 174 / 614 / 111 | — | — | — | — |
| 150 | ok / 9.43e-07 / — / 228 / 828 / 150 | — | — | — | — |
| 200 | ok / 1.62e-06 / — / 260 / 1676 / 320 | — | — | — | — |
p_start ramp: 2→5 n/a (e_cand ≤ e_oracle)

## Taylor–Green 64³ — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 1.28e-10 / 0.984 / 54 / 2658 / 49.1 | ok / 1.30e-10 / 1 / 0 / 2604 / 48.2 | ok / 1.35e-10 / 1.03 / 28 / 2632 / 49.4 | — | — |
| 5 | ok / 1.25e-09 / 0.998 / 62 / 1412 / 28.4 | ok / 1.26e-09 / 1 / 0 / 1350 / 27.1 | ok / 1.64e-09 / 1.31 / 36 / 1386 / 28.3 | — | — |
| 10 | ok / 9.21e-09 / 1.13 / 86 / 1114 / 25.1 | ok / 8.18e-09 / 1 / 0 / 1028 / 23.1 | ok / 1.24e-08 / 1.51 / 50 / 1076 / 24.7 | — | — |
p_start ramp: 2→5 n/a (e_cand ≤ e_oracle); 5→10 n/a (e_cand ≤ e_oracle)
p_start hermite: 2→5 4.85; 5→10 3.44

## Taylor–Green P3 64³ — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 3.74e-11 / 5.18 / 42 / 4982 / 90.6 | ok / 7.22e-12 / 1 / 0 / 4940 / 89.7 | ok / 7.24e-12 / 1 / 22 / 4962 / 91.8 | — | — |
| 5 | ok / 6.86e-10 / 3.21 / 54 / 2390 / 47.1 | ok / 2.14e-10 / 1 / 0 / 2336 / 46.2 | ok / 2.15e-10 / 1 / 32 / 2368 / 47.6 | — | — |
| 10 | ok / 6.90e-09 / 2.02 / 66 / 1474 / 30.7 | ok / 3.42e-09 / 1 / 0 / 1408 / 30 | ok / 3.45e-09 / 1.01 / 36 / 1444 / 30.9 | — | — |
p_start ramp: 2→5 3.00; 5→10 2.88
p_start hermite: 2→5 4.29; 5→10 4.91

## Kelvin–Helmholtz 64³, lowest stiffness — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 5.13e-09 / 1 / 58 / 6116 / 114 | ok / 5.13e-09 / 1 / 0 / 6058 / 113 | ok / 5.13e-09 / 1 / 32 / 6090 / 117 | — | — |
| 5 | ok / 3.57e-08 / 1 / 66 / 3460 / 72.1 | ok / 3.56e-08 / 1 / 0 / 3394 / 70.8 | ok / 3.55e-08 / 0.999 / 42 / 3436 / 72.6 | — | — |
| 10 | ok / 1.66e-07 / 1.02 / 84 / 2640 / 61.7 | ok / 1.62e-07 / 1 / 0 / 2558 / 59.6 | ok / 1.61e-07 / 0.995 / 62 / 2620 / 63 | — | — |
p_start ramp: 2→5 4.83; 5→10 4.46
p_start hermite: 2→5 n/a (e_cand ≤ e_oracle); 5→10 n/a (e_cand ≤ e_oracle)

## Kelvin–Helmholtz 64³, lowest stiffness — WENO5Z, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | failed_step / 9.63e-09 / — / 76 / 270 / 5.2 | failed_step / — / — / 0 / 194 / 3.53 | — | — | — |
| 5 | failed_step / 2.26e-08 / — / 134 / 330 / 7.51 | failed_step / — / — / 0 / 198 / 4.41 | — | — | — |
| 10 | failed_start / — / — / 142 / 142 / 2.6 | failed_step / — / — / 0 / 91 / 2.51 | — | — | — |

## Kelvin–Helmholtz 64³, largest Mach — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 4.45e-08 / 1 / 54 / 6436 / 117 | ok / 4.44e-08 / 1 / 0 / 6382 / 117 | ok / 4.44e-08 / 1 / 28 / 6410 / 120 | — | — |
| 5 | ok / 1.96e-07 / 1 / 62 / 2496 / 47.2 | ok / 1.96e-07 / 1 / 0 / 2434 / 46.7 | ok / 1.96e-07 / 1 / 38 / 2472 / 48.5 | — | — |
| 10 | ok / 6.15e-07 / 1 / 78 / 1770 / 36.9 | ok / 6.12e-07 / 1 / 0 / 1692 / 35.4 | ok / 6.13e-07 / 1 / 44 / 1736 / 37 | — | — |
p_start ramp: 2→5 5.05; 5→10 5.09
p_start hermite: 2→5 n/a (e_cand ≤ e_oracle); 5→10 8.44

## Kelvin–Helmholtz 64³, largest Mach — WENO5Z, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | failed_step / 9.41e-08 / — / 84 / 1014 / 20.8 | failed_step / — / — / 0 / 908 / 18.6 | — | — | — |
| 5 | failed_step / 1.01e-07 / — / 98 / 434 / 10.1 | failed_step / — / — / 0 / 336 / 7.73 | — | — | — |
| 10 | failed_step / 9.50e-08 / — / 130 / 314 / 7.03 | — | — | — | — |

## slab with pressure 64³ — UPWIND5, converged solve, base window

| M | ramp: status / error / r / start f / f / wall | oracle: status / error / r / start f / f / wall | hermite: status / error / r / start f / f / wall | ts1: status / error / r / start f / f / wall | ts2: status / error / r / start f / f / wall |
|---|---|---|---|---|---|
| 2 | ok / 1.20e-04 / 1 / 54 / 5352 / 97.5 | ok / 1.20e-04 / 1 / 0 / 5302 / 96.3 | ok / 1.20e-04 / 1 / 28 / 5324 / 99.3 | — | — |
| 5 | ok / 5.29e-04 / 1 / 64 / 3594 / 69.3 | ok / 5.29e-04 / 1 / 0 / 3522 / 67.8 | ok / 5.29e-04 / 1 / 46 / 3592 / 70.7 | — | — |
| 10 | ok / 8.65e-04 / 1.43 / 114 / 2644 / 54.3 | ok / 6.05e-04 / 1 / 0 / 2544 / 52.4 | ok / 1.13e-03 / 1.87 / 88 / 2646 / 55.4 | — | — |
p_start ramp: 2→5 n/a (e_cand ≤ e_oracle); 5→10 n/a (e_cand ≤ e_oracle)
p_start hermite: 2→5 n/a (e_cand ≤ e_oracle); 5→10 n/a (e_cand ≤ e_oracle)


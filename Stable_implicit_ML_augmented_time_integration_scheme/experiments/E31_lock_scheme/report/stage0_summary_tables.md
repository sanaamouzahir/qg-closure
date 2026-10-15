## Table A — largest admissible Δt (summary)

| case | arm | ours: ceiling M (Δt, steps) | ours: next rung failing (clause) | acoustic CFL at ceiling | ours: lower rungs failing | RK3 ceiling | split ceiling (own max) |
|---|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 2250× (0.0063, 5) | 2600× (step 3: FAIL_floor_gt_1e-3) | 0.699 | — | 3× (lower bound) | 1800× (own max 6750.0× nonfinite) |
| Q1a_128 | linear upwind-5 | 540× (0.0125, 6) | 675× (step 2: cap_hit) | 1.03 | 10×, 20× | 3× (lower bound) | 400× (own max 450.0×) |
| Q1a_128 | WENO5-Z | none ≥ 5 steps | — | — | — | 3× (lower bound) | 400× (own max 450.0×) |
| HOT_64 | linear upwind-5 | 2000× (6.46e-05, 30) | 2450× (step 3: cap_hit) | 0.00516 | — | 3× (lower bound) | 9600× (own max 93000.0× nonfinite) |
| TGVL_128 | linear upwind-5 | 200× (0.0204, 5) | 245× (step 2: cap_hit) | 3.56 | — | 2× (2.5× fails) | 40× (own max 50.0×, 50.0×) |
| TGVL_64 | linear upwind-5 | 98× (0.04, 5) | 120× (step 2: cap_hit) | 3.46 | — | 2× (2.5× fails) | 20× (own max 25.0×, 25.0×) |
| TGVm_64 | linear upwind-5 | 122× (0.0333, 8) | 150× (step 8: FAIL_floor_gt_1e-3) | 3.03 | — | 2.5× (3× fails) | 20× (own max 36.4×, 36.4×) |
| KHr_64 | linear upwind-5 | 61× (0.0234, 5) | 100× (step 2: cap_hit) | 3.03 | — | 2× (2.5× fails) | 10× (own max 18.2×) |
| KHr_64 | WENO5-Z | 1× (0.000383, 399) | 1.4× (step 76: cap_hit) | 0.0497 | — | 2× (2.5× fails) | 10× (own max 18.2×) |
| KHm_64 | linear upwind-5 | 173× (0.0195, 5) | 200× (step 2: FAIL_floor_gt_1e-3) | 2.7 | — | 2× (2.5× fails) | 50× (own max 57.1×, 57.1×) |
| KHm_64 | WENO5-Z | 2× (0.000226, 199) | 3.2× (step 16: FAIL_floor_gt_1e-3) | 0.0312 | — | 2× (2.5× fails) | 50× (own max 57.1×, 57.1×) |
| SLABprm_64 | linear upwind-5 | 20× (0.0246, 19) | 32× (step 4: nonfinite) | 0.844 | — | 3× (lower bound) | 20× (own max 22.2×) |
| SLABprm_64 | WENO5-Z | none ≥ 5 steps | — | — | — | 3× (lower bound) | 20× (own max 22.2×) |
| BLOBcm_64 | linear upwind-5 | 62× (0.00911, 5) | 75× (step 2: nonfinite_before_solve) | 1.47 | — | 2.5× (3× fails) | 20× (own max 36.4×) |
| BLOBcm_64 | WENO5-Z | none ≥ 5 steps | 1× (step 32: FAIL_floor_gt_1e-3) | — | — | 2.5× (3× fails) | 20× (own max 36.4×) |
| B2_64 | linear upwind-5 | none ≥ 5 steps | 1× (step 12: FAIL_floor_gt_1e-3) | — | — | 3× (lower bound) | 5× (own max 10.5×) |
| B2_64 | WENO5-Z | none ≥ 5 steps | 1× (step 201: FAIL_floor_gt_1e-3) | — | — | 3× (lower bound) | 5× (own max 10.5×) |
| BLOBcm_128 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |
| BLOBcm_128 | WENO5-Z | none ≥ 5 steps | — | — | — | pending | pending |
| KHr_128 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |
| B2_128 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |
| H1_64 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |
| Q1a_64 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |
| HOT_128 | linear upwind-5 | none ≥ 5 steps | — | — | — | pending | pending |

## Table B — order (summary)

| case | arm | e_ref at T | ours production pair orders | ours converged-solve pair orders | split pair orders | RK3 h/2→h, h→2h |
|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 2.29e-08 (h/8 bar; p -0.44) | 10→20 0.98; 20→50 1.00; 50→90 1.02 | — | 10→20 0.99; 20→50 1.10; 50→90 1.31 | h/2→h 0.79; h→2h 0.93 |
| Q1a_128 | linear upwind-5 | 1.62e-07 (h/8 bar; p -0.13) | 50→90 0.95 | — | 10→20 1.03; 20→50 0.95; 50→90 1.09 | h/2→h 0.93; h→2h 0.93 |
| Q1a_128 | WENO5-Z | 3.07e-11 (p 1.34) | — | — | 10→20 2.00; 20→50 2.00; 50→90 2.00 | h/2→h 1.82; h→2h 1.94 |
| TGVL_128 | linear upwind-5 | 6.52e-14 (p 2.99) | 2→5 -1.75; 5→10 2.11; 10→20 3.60 | 2→5 2.37; 5→10 2.96 | 2→5 1.83; 5→10 1.96; 10→20 1.94 | h/2→h 3.16; h→2h 3.02 |
| TGVL_64 | linear upwind-5 | 2.8e-12 (p 3.00) | 2→5 2.54; 5→10 2.80; 10→20 3.60 | 2→5 2.49; 5→10 2.88 | 2→5 2.00; 5→10 1.97; 10→20 1.93 | h/2→h 3.17; h→2h 3.03 |
| TGVm_64 | linear upwind-5 | 4.42e-12 (p 3.00) | 1→2 3.24; 2→5 1.35; 5→10 3.34 | 2→5 3.17; 5→10 3.33 | 1→2 2.16; 2→5 2.01; 5→10 2.02 | h/2→h 3.17; h→2h 3.02 |
| KHr_64 | linear upwind-5 | 3.93e-11 (p 2.90) | 1→2 2.17; 2→5 1.79; 5→10 2.21 | 2→5 2.12; 5→10 2.21 | 1→2 2.18; 2→5 2.04; 5→10 2.08 | h/2→h 3.08; h→2h 3.00 |
| KHr_64 | WENO5-Z | 4.49e-09 (h/8 bar; p 0.45) | — | — | 1→2 2.06; 2→5 1.99; 5→10 1.96 | h/2→h 1.24; h→2h 1.62 |
| KHm_64 | linear upwind-5 | 2.99e-10 (p 1.97) | 1→2 2.04; 2→5 1.62; 5→10 1.65 | 2→5 1.62; 5→10 1.65 | 1→2 2.00; 2→5 2.01; 5→10 2.00 | h/2→h 2.30; h→2h 2.71 |
| KHm_64 | WENO5-Z | 1.8e-07 (p 0.83) | 1→2 1.52 | — | 1→2 1.84; 2→5 1.93; 5→10 2.00 | h/2→h 1.47; h→2h 1.42 |
| SLABprm_64 | linear upwind-5 | 3.24e-06 (h/8 bar; p -0.20) | 1→2 1.47; 2→5 1.62; 5→10 0.71 | 2→5 1.62; 5→10 0.71 | 1→2 1.78; 2→5 0.73; 5→10 2.51 | h/2→h 0.90; h→2h 1.79 |
| SLABprm_64 | WENO5-Z | 1.1e-06 (h/8 bar; p -1.68) | — | — | 1→2 1.51; 2→5 2.42; 5→10 2.85 | h/2→h 0.39; h→2h 1.50 |
| BLOBcm_64 | linear upwind-5 | 2.91e-10 (p 3.00) | 1→2 1.92; 2→5 2.64; 5→10 3.81 | 2→5 2.64; 5→10 3.81 | 1→2 2.05; 2→5 2.11; 5→10 2.20 | h/2→h 3.17; h→2h 3.02 |
| BLOBcm_64 | WENO5-Z | 9.84e-09 (p 0.91) | — | — | 1→2 2.02; 2→5 2.04; 5→10 2.12 | h/2→h 1.52; h→2h 2.20 |
| B2_64 | linear upwind-5 | 2.21e-05 (h/8 bar; p 0.17) | — | — | 1→2 1.11; 2→5 2.97 | h/2→h 1.09; h→2h 1.12 |
| B2_64 | WENO5-Z | 1.21e-07 (p 2.47) | — | — | 1→2 3.04; 2→5 2.29 | h/2→h 2.71; h→2h 3.04 |
| BLOBcm_128 | linear upwind-5 | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |
| BLOBcm_128 | WENO5-Z | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |
| KHr_128 | linear upwind-5 | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |
| B2_128 | linear upwind-5 | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |
| H1_64 | linear upwind-5 | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |
| Q1a_64 | linear upwind-5 | pending (RK3 h and/or h/2 entry not yet recorded) | — | — | — | — |

## Table C — cost and error (summary)

| case | arm | ours error at T (best / at ceiling) | RK3 at h: error, f | split at lowest rung: error, f | ours f at the split's error, ratio | C2: ours error at RK3's f / at the split's f | C2: split error at our f (each of our cells: M → split e / ours e) | C3 one-step at the lowest common M: ours / split / RK3 |
|---|---|---|---|---|---|---|---|---|
| H1_128 | linear upwind-5 | 1.58e-06 at 10× / 0.00031 at 2250× | 8.42e-08, 27000 | 10×: 8.24e-07, 2700 | outside the curve | out / 3.66e-06 | 10→out; 20→out; 50→0.22; 90→0.22; 450→0.172; 1000→0.0843; 1500→0.112; 2250→0.0407 | 10×: 1.36e-08 / 7.39e-09 / 1.28e-10 |
| Q1a_128 | linear upwind-5 | 5.75e-05 at 50× / 0.000572 at 540× | 6.36e-07, 8100 | 10×: 6.02e-06, 810 | outside the curve | out / out | 50→0.185; 90→0.16; 300→0.0628; 540→0.0357 | 10×: 3.35e-07 / 4.22e-07 / 4.45e-08 |
| Q1a_128 | WENO5-Z | — | 1.67e-10, 8100 | 10×: 1.97e-07, 810 | outside the curve | out / out | — | — |
| TGVL_128 | linear upwind-5 | 3.08e-11 at 5× / 1.62e-06 at 200× | 4.06e-12, 1200 | 2×: 1.48e-08, 600 | 615, 1.03 | 8.71e-11 / 2.8e-08 | 2→out; 5→out; 10→out; 20→out; 40→0.357; 80→0.0876; 200→out | 2×: 2.21e-12 / 8.44e-10 / 1.2e-13 |
| TGVL_64 | linear upwind-5 | 1.29e-10 at 2× / — at 98× | 1.75e-10, 600 | 2×: 1.78e-07, 300 | 411, 1.37 | 1.51e-08 / out | 2→out; 5→out; 10→out; 20→out; 40→out | 2×: 1.73e-11 / 1.82e-08 / 6.51e-12 |
| TGVm_64 | linear upwind-5 | 2.1e-11 at 1× / — at 122× | 2.79e-10, 1200 | 1×: 8.25e-08, 1200 | 713, 0.59 | 4.67e-09 / 4.67e-09 | 1→out; 2→out; 5→out; 10→13.8; 20→4.32; 50→0.2; 100→out | 1×: 9.64e-14 / 5.24e-10 / 9.25e-13 |
| KHr_64 | linear upwind-5 | 1.54e-09 at 1× / — at 61× | 2.15e-09, 1200 | 1×: 1.26e-07, 1200 | 1227, 1.02 | 1.35e-07 / 1.35e-07 | 1→out; 2→out; 5→out; 10→0.879; 20→0.164; 50→out | 1×: 3.21e-11 / 7.85e-09 / 3.11e-11 |
| KHr_64 | WENO5-Z | 8.4e-08 at 1× / 8.4e-08 at 1× | 2.67e-08, 1200 | 1×: 2.16e-07, 1200 | outside the curve | out / out | 1→out | 1×: 2.78e-09 / 1.15e-08 / 2.55e-10 |
| KHm_64 | linear upwind-5 | 1.08e-08 at 1× / — at 173× | 4.32e-09, 1200 | 1×: 8.94e-07, 1200 | 633, 0.53 | 2.65e-07 / 2.65e-07 | 1→out; 2→out; 5→out; 10→3.44; 20→3.83; 50→0.274; 100→0.0127 | 1×: 9.11e-13 / 2.36e-08 / 5.36e-11 |
| KHm_64 | WENO5-Z | 1.23e-06 at 1× / 3.52e-06 at 2× | 3.85e-07, 1200 | 1×: 7.4e-07, 1200 | outside the curve | out / out | 1→out; 2→out | 1×: 1.49e-09 / 3.32e-08 / 8.62e-10 |
| SLABprm_64 | linear upwind-5 | 4.35e-05 at 1× / 0.000389 at 20× | 1.47e-05, 1200 | 1×: 1.47e-05, 1200 | outside the curve | 0.000614 / 0.000614 | 1→out; 2→out; 5→out; 10→0.0254; 20→0.0869 | 1×: 3.42e-10 / 1.56e-08 / 1.58e-08 |
| SLABprm_64 | WENO5-Z | — | 3.37e-06, 1200 | 1×: 3.36e-06, 1200 | outside the curve | out / out | — | — |
| BLOBcm_64 | linear upwind-5 | 1.25e-09 at 1× / — at 62× | 1.83e-08, 1200 | 1×: 6.67e-07, 1200 | 761, 0.63 | 1.07e-07 / 1.07e-07 | 1→out; 2→out; 5→out; 10→2.41; 20→0.393; 50→0.0113 | 1×: 1.87e-10 / 3.29e-08 / 8.07e-10 |
| BLOBcm_64 | WENO5-Z | — | 2.47e-08, 1200 | 1×: 4.75e-07, 1200 | outside the curve | out / out | — | 1×: 1.95e-08 / 6e-08 / 1.89e-08 |
| B2_64 | linear upwind-5 | — | 0.000108, 1200 | 1×: 0.000108, 1200 | outside the curve | out / out | — | 1×: 2.06e-05 / 5.2e-06 / 5.2e-06 |
| B2_64 | WENO5-Z | — | 3.61e-06, 1200 | 1×: 3.59e-06, 1200 | outside the curve | out / out | — | 1×: 9.81e-07 / 4.05e-07 / 4.05e-07 |
| BLOBcm_128 | linear upwind-5 | — | pending | pending | — | out / out | — | — |
| BLOBcm_128 | WENO5-Z | — | pending | pending | — | out / out | — | — |
| KHr_128 | linear upwind-5 | — | pending | pending | — | out / out | — | — |
| B2_128 | linear upwind-5 | — | pending | pending | — | out / out | — | — |
| H1_64 | linear upwind-5 | — | pending | pending | — | out / out | — | — |
| Q1a_64 | linear upwind-5 | — | pending | pending | — | out / out | — | — |

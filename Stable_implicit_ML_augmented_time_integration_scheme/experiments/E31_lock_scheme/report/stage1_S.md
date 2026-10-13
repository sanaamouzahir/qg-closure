# Stage 1 — start candidates on the S family (one change against Stage 0 = ramp)

Built by `code/S/s_stage1.py` from `results/S/entries`. r = e_cand / e_oracle at the common end time; p_start = ln[(e_cand − e_oracle)(M2) / (e_cand − e_oracle)(M1)] / ln(M2/M1) over adjacent completed rungs (ruling 6). Start f = f of the start (ramp: ts1 history + ramp steps; oracle: 0 by J3).

## Second-order term: start or every step? (converged solve, base window)

- TGVL_128, start ramp: errors 2× 1.92e-12, 5× 1.68e-11, 10× 1.31e-10; pair orders 2→5 2.37; 5→10 2.96; fit A M² + B M⁴: A = 4.58e-13, B = 8.52e-15 (misfit 2.4 %); M² share at 2× 95 %, at 10× 35 %
- TGVL_64, start ramp: errors 2× 1.28e-10, 5× 1.25e-09, 10× 9.21e-09; pair orders 2→5 2.49; 5→10 2.88; fit A M² + B M⁴: A = 3.59e-11, B = 5.61e-13 (misfit 18.9 %); M² share at 2× 112 %, at 10× 39 %
- TGVm_64, start ramp: errors 2× 3.74e-11, 5× 6.86e-10, 10× 6.90e-09; pair orders 2→5 3.17; 5→10 3.33; fit A M² + B M⁴: A = 1.33e-11, B = 5.57e-13 (misfit 66.3 %); M² share at 2× 142 %, at 10× 19 %
- KHr_64, start ramp: errors 2× 5.13e-09, 5× 3.57e-08, 10× 1.66e-07; pair orders 2→5 2.12; 5→10 2.21; fit A M² + B M⁴: A = 1.35e-09, B = 3.07e-12 (misfit 6.2 %); M² share at 2× 105 %, at 10× 81 %
- KHm_64, start ramp: errors 2× 4.45e-08, 5× 1.96e-07, 10× 6.15e-07; pair orders 2→5 1.62; 5→10 1.65; fit A M² + B M⁴: A = 8.54e-09, B = -2.4e-11 (misfit 24.0 %); M² share at 2× 77 %, at 10× 139 %
- SLABprm_64, start ramp: errors 2× 1.20e-04, 5× 5.29e-04, 10× 8.65e-04; pair orders 2→5 1.62; 5→10 0.71; fit A M² + B M⁴: A = 2.55e-05, B = -1.69e-07 (misfit 17.2 %); M² share at 2× 85 %, at 10× 295 %


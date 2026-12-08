# Newton-Krylov pilot, steps 0-1 (nk_pilot_20261022)

DEPARTURE: Newton-Krylov inside the three-step step departs from the 22 Oct 'no Newton anywhere' rule; Sanaa approved it for this pilot only.

The three-step scheme under the 1-D data-lane rules with its inner iteration as chord Newton-Krylov (full Jacobian frozen at u_n, one heat L at the predictor, GCRO(10) with the kept space, inner tolerance 3e-3, heat-only preconditioner = E^-1 with 2 multigrid cycles per pole, stop E1 + guard 1e-3 + stall2g). dt = M h_RK3, error = scheme norm against the RK3 h/4 reference at T. Wall per h unit = timed wall / (T / h_RK3); RK3 = RK3 at h_RK3 on the same window. Actions = converged E^-1 actions (predictor, estimate, start and sub-steps); preconditioner applies are counted apart. Taylor-Green is in the TEST split.

| case | M (eff) | acoustic CFL | status | sub-step fallbacks | NK iterations/step | vectors/iteration (mean, max) | median NK contraction | E^-1 actions/step | pc applies/step | tangents/step | error at T | wall/h (s) | RK3 wall/h (s) | ratio | peak GPU GB | data files, GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KHr_64 | 20 (20) | 0.98 | ok | 0 | 2 | 10.2, 11 | 0.00849 | 2.14 | 20.4 | 45 | 9.21e-07 | 0.0582 | 0.0187 | 3.11 | 1.79 | 7, 1.84 |
| KHr_64 | 30 (28.57) | 1.40 | ok | 0 | 2 | 17.1, 18 | 0.0161 | 2.25 | 34.2 | 72.8 | 3.46e-06 | 0.0656 | 0.0187 | 3.51 | 2.08 | 4, 1.05 |
| KHr_64 | 40 (40) | 1.96 | ok | 0 | 2 | 34.8, 36 | 0.0272 | 2.5 | 69.5 | 144 | 9.23e-06 | 0.0854 | 0.0187 | 4.57 | 2.75 | 2, 0.524 |
| TGVL_64 | 20 (20) | 0.71 | ok | 0 | 2 | 7, 7 | 0.00497 | 2.14 | 14 | 32.1 | 4.67e-08 | 0.041 | 0.0187 | 2.19 | 1.64 | 7, 1.84 |
| TGVL_64 | 30 (28.57) | 1.01 | ok | 0 | 2 | 10.4, 11 | 0.00768 | 2.25 | 20.8 | 45.8 | 2.07e-07 | 0.0372 | 0.0187 | 1.99 | 1.77 | 4, 1.05 |
| TGVL_64 | 40 (40) | 1.41 | ok | 0 | 2 | 16.5, 17 | 0.0121 | 2.5 | 33 | 70.5 | 6.02e-07 | 0.0458 | 0.0187 | 2.45 | 2.02 | 2, 0.524 |

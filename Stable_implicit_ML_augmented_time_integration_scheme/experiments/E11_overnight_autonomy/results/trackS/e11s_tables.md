## Taylor-Green 128^3, kappa0/100

Reference: compensated (Kahan) SSP-RK3 marches at h/16, h/8, h/4, h/2 from the start state.
Richardson = h/8 extrapolated against h/4 (p = 3); Kahan h/16 = the plain h/16 march.  h_RK3 = 1.020e-04; max|lambda(L)| (Arnoldi 40, heat Jacobian, start and end) = 1.136e+02.
max|dt lambda(L)| at M = 1, 2, 4, 8: 0.0116, 0.0232, 0.0463, 0.0927

Reference's own error, scheme norm | t0 + 64h | t0+9h | t0+10h | t0+12h | t0+16h
|---|---|---|---|---|---|
| h/8 march error, |h/8 - h/4|/7 | 6.451e-13 | 2.508e-14 | 3.679e-14 | 3.813e-14 | 3.616e-14 |
| Richardson error, |R(8,4) - R(4,2)| | 7.834e-12 | 3.214e-13 | 3.548e-13 | 3.518e-13 | 3.310e-13 |
| Kahan h/16 error, |h/16 - h/8|/7 | 2.288e-13 | 1.031e-14 | 1.224e-14 | 1.229e-14 | 1.171e-14 |
| |Kahan h/16 - Richardson| | 1.013e-12 | 9.424e-14 | 9.481e-14 | 9.211e-14 | 8.870e-14 |

Global error at t0 + 64h vs Richardson | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 9.801e-11 | 2.188e-10 | 6.608e-10 | 3.213e-09 | 1.16 / 1.59 / 2.28 |
| new scheme, FD slope | 1.869e-10 | 7.797e-10 | 1.997e-09 | 5.265e-09 | 2.06 / 1.36 / 1.40 |
| new scheme, EX slope | 1.862e-10 | 7.786e-10 | 1.994e-09 | 5.260e-09 | 2.06 / 1.36 / 1.40 |

Global error at t0 + 64h vs Kahan h/16 | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 9.780e-11 | 2.198e-10 | 6.615e-10 | 3.214e-09 | 1.17 / 1.59 / 2.28 |
| new scheme, FD slope | 1.874e-10 | 7.801e-10 | 1.998e-09 | 5.266e-09 | 2.06 / 1.36 / 1.40 |
| new scheme, EX slope | 1.867e-10 | 7.790e-10 | 1.994e-09 | 5.261e-09 | 2.06 / 1.36 / 1.40 |

New-scheme solver stats (global runs) | M | status | passes mean | capped | stalled | non-finite | max final |G|/|G0|
|---|---|---|---|---|---|---|---|
| FD | 1 | ok | 3.175e+00 | 0 | 0 | 0 | 9.675e-10 |
| FD | 2 | ok | 3.935e+00 | 0 | 0 | 0 | 9.258e-10 |
| FD | 4 | ok | 5.067e+00 | 0 | 0 | 0 | 9.723e-10 |
| FD | 8 | ok | 6.857e+00 | 0 | 0 | 0 | 8.943e-10 |
| EX | 1 | ok | 3.175e+00 | 0 | 0 | 0 | 9.676e-10 |
| EX | 2 | ok | 5.387e+00 | 1 | 0 | 0 | 1.108e-08 |
| EX | 4 | ok | 5.067e+00 | 0 | 0 | 0 | 9.805e-10 |
| EX | 8 | ok | 6.857e+00 | 0 | 0 | 0 | 8.909e-10 |

One-step error from t0 + 8h vs Richardson | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 6.448e-13 | 1.120e-11 | 6.401e-11 | 9.970e-10 | 4.12 / 2.51 / 3.96 |
| new scheme, FD slope | 2.294e-12 | 1.459e-11 | 8.855e-11 | 6.405e-10 | 2.67 / 2.60 / 2.85 |
| new scheme, EX slope | 2.309e-12 | 1.475e-11 | 8.867e-11 | 6.410e-10 | 2.68 / 2.59 / 2.85 |

One-step error from t0 + 8h vs Kahan h/16 | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 6.411e-13 | 1.122e-11 | 6.401e-11 | 9.970e-10 | 4.13 / 2.51 / 3.96 |
| new scheme, FD slope | 2.310e-12 | 1.458e-11 | 8.857e-11 | 6.405e-10 | 2.66 / 2.60 / 2.85 |
| new scheme, EX slope | 2.325e-12 | 1.474e-11 | 8.869e-11 | 6.410e-10 | 2.66 / 2.59 / 2.85 |

one-step FD passes: M=1: 3, M=2: 6, M=4: 5, M=8: 6
one-step EX passes: M=1: 3, M=2: 6, M=4: 5, M=8: 6

## weak heater 128^3, kappa0/100, linear-weight reconstruction

Setup read-back: {"status": "ok", "error": null, "setup_original": "WENO5-Z", "parsed_setup_reconstruction_stencil": "UPWIND5", "live_convective_solver_stencil": "UPWIND5", "reconstruction_variable": "CHAR-PRIMITIVE", "jvp_rule": "stock_jvp", "rel_l2_f_linear_vs_wenoz": 0.1885252877832936, "jvp_vs_central_fd_rel_l2": 3.508597969716852e-07}

Reference: compensated (Kahan) SSP-RK3 marches at h/16, h/8, h/4, h/2 from the start state.
Richardson = h/8 extrapolated against h/4 (p = 3); Kahan h/16 = the plain h/16 march.  h_RK3 = 2.310e-05; max|lambda(L)| (Arnoldi 40, heat Jacobian, start and end) = 5.537e+02.
max|dt lambda(L)| at M = 1, 2, 4, 8: 0.0128, 0.0256, 0.0512, 0.1023

Reference's own error, scheme norm | t0 + 64h | t0+65h | t0+66h | t0+68h | t0+72h
|---|---|---|---|---|---|
| h/8 march error, |h/8 - h/4|/7 | 2.823e-09 | 2.832e-09 | 2.831e-09 | 3.101e-09 | 3.131e-09 |
| Richardson error, |R(8,4) - R(4,2)| | 2.328e-08 | 2.337e-08 | 2.337e-08 | 2.581e-08 | 2.593e-08 |
| Kahan h/16 error, |h/16 - h/8|/7 | 1.736e-09 | 1.736e-09 | 1.736e-09 | 1.748e-09 | 1.762e-09 |
| |Kahan h/16 - Richardson| | 1.392e-08 | 1.392e-08 | 1.392e-08 | 1.392e-08 | 1.395e-08 |

Global error at t0 + 64h vs Richardson | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 6.745e-08 | 1.369e-07 | 2.964e-07 | 6.507e-07 | 1.02 / 1.11 / 1.13 |
| new scheme, EX slope | 1.449e-07 | 3.685e-07 | 7.458e-07 | 1.359e-06 | 1.35 / 1.02 / 0.87 |

Global error at t0 + 64h vs Kahan h/16 | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 7.243e-08 | 1.381e-07 | 3.002e-07 | 6.459e-07 | 0.93 / 1.12 / 1.11 |
| new scheme, EX slope | 1.461e-07 | 3.686e-07 | 7.413e-07 | 1.353e-06 | 1.34 / 1.01 / 0.87 |

New-scheme solver stats (global runs) | M | status | passes mean | capped | stalled | non-finite | max final |G|/|G0|
|---|---|---|---|---|---|---|---|
| EX | 1 | ok | 2.016e+00 | 0 | 0 | 0 | 3.897e-10 |
| EX | 2 | ok | 2.548e+00 | 0 | 0 | 0 | 1.196e-10 |
| EX | 4 | ok | 3.000e+00 | 0 | 0 | 0 | 6.067e-11 |
| EX | 8 | ok | 2.857e+00 | 0 | 0 | 0 | 5.557e-10 |

One-step error from t0 + 64h vs Richardson | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 5.743e-09 | 7.294e-09 | 7.854e-08 | 3.751e-07 | 0.34 / 3.43 / 2.26 |
| new scheme, EX slope | 6.156e-09 | 6.682e-09 | 3.278e-07 | 4.429e-07 | 0.12 / 5.62 / 0.43 |

One-step error from t0 + 64h vs Kahan h/16 | M=1 | M=2 | M=4 | M=8 | slopes
|---|---|---|---|---|---|
| RK3 alone | 1.504e-08 | 1.573e-08 | 7.955e-08 | 3.754e-07 | 0.06 / 2.34 / 2.24 |
| new scheme, EX slope | 1.540e-08 | 1.576e-08 | 3.279e-07 | 4.420e-07 | 0.03 / 4.38 / 0.43 |

one-step EX passes: M=1: 2, M=2: 2, M=4: 3, M=8: 3


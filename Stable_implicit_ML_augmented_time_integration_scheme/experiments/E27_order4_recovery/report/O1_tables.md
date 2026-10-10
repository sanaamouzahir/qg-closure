# E27 lane O1 — candidate weight sets in the 3D cell (Taylor–Green 128³, linear weights)

Cell = E27 A4: Δx = 1/128, h_RK3 = 1.0200e-4, t0 = 1.2000250, window 400 h_RK3; scheme = E26 'gt' (adopted) with ONE change, the weight set (applied cheaply: production Horner form; preconditioner factors follow the denominator: real 6c factor per real pole, one complex 6c solve per pole pair). Error = scheme norm vs E17's RK3 h/4 reference at 400 h. Order = log2(e(20×)/e(10×)). f raw = counted f calls (scheme steps + RK3 start); wall = measured seconds (steps + start).

| arm | what | 10× err (1.020e-3, 39 steps) | 20× err (2.040e-3, 19 steps) | order | f raw 10× / 20× | wall s 10× / 20× | clauses 10× ; 20× | passes / inner its 10× ; 20× | prec. solves real+cplx (CG its) 20× |
|---|---|---|---|---|---|---|---|---|---|
| rat | running rational weights (A4; E26 'gt') | 2.751e-09 | 1.484e-08 | 2.43 | 977 / 667 | 79 / 56 | {'E1': 2, 'S0_rel1e-6': 37} ; {'E1': 3, 'S0_rel1e-6': 16} | 117 / 316 ; 57 / 226 | 5 real per apply (production) |
| kex | exact phi-weights by Krylov (A4) | 1.575e-10 | 1.596e-09 | 3.34 | 1029 / 771 | 353 / 400 | {'E1': 13, 'S0_rel1e-6': 26} ; {'E1': 19} | 114 / 345 ; 56 / 279 | 5 real per apply (production) |
| r2_4443 | E27 B2 Route 2 focus (2 complex pole pairs + 1 real pole), numerator degrees (4,4,4,3), per-weight minimax objective (relative error, floor  | 1.385e-10 | 1.674e-09 | 3.60 | 1039 / 663 | 94 / 62 | {'E1': 25, 'S0_rel1e-6': 14} ; {'S0_rel1e-6': 11, 'E1': 8} | 117 / 347 ; 57 / 224 | 470+940 (3065+7243) |
| pe_run | polynomial-exact family (E D_J == 0 as polynomials, J = 0..3, + x->0 values) with the RUNNING denominator E = (1 - gamma x)^5 (production pr | 1.422e-10 | 1.777e-09 | 3.64 | 987 / 665 | 79 / 55 | {'S0_rel1e-6': 33, 'E1': 6} ; {'E1': 5, 'S0_rel1e-6': 14} | 117 / 321 ; 57 / 225 | 2370+0 (17582+0) |
| pe_r2 | polynomial-exact family with the Route-2 4443 denominator (2 complex pole pairs + 1 real); P = T4(E e^x) as r2_4443; residual 2.5e-16 rank 2 | 1.290e-10 | 1.590e-09 | 3.62 | 1039 / 663 | 94 / 62 | {'E1': 25, 'S0_rel1e-6': 14} ; {'S0_rel1e-6': 11, 'E1': 8} | 117 / 347 ; 57 / 224 | 470+940 (3065+7242) |
| pe_pfloor | polynomial-exact family (E D_J == 0, J = 0..3, x->0 values) with the denominator that minimises sup|P/E - e^x| on [-2000,0] (2 complex pairs | 1.289e-10 | 1.627e-09 | 3.66 | 1039 / 667 | 94 / 63 | {'E1': 24, 'S0_rel1e-6': 15} ; {'E1': 5, 'S0_rel1e-6': 14} | 117 / 347 ; 57 / 226 | 476+952 (3121+7331) |

Errors along the window (every 40 h):

| arm | M | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rat | 10 | 1.60e-09 | 2.17e-09 | 2.19e-09 | 2.58e-09 | 2.88e-09 | 2.87e-09 | 2.83e-09 | 2.84e-09 | 2.81e-09 | 2.75e-09 |
| rat | 20 | 4.62e-09 | 9.40e-09 | 9.86e-09 | 1.11e-08 | 1.33e-08 | 1.41e-08 | 1.42e-08 | 1.45e-08 | 1.48e-08 | 1.48e-08 |
| kex | 10 | 3.39e-10 | 2.01e-10 | 2.64e-10 | 2.59e-10 | 2.36e-10 | 2.08e-10 | 1.83e-10 | 1.69e-10 | 1.62e-10 | 1.58e-10 |
| kex | 20 | 9.60e-10 | 1.00e-09 | 1.26e-09 | 1.41e-09 | 1.49e-09 | 1.56e-09 | 1.60e-09 | 1.61e-09 | 1.60e-09 | 1.60e-09 |
| r2_4443 | 10 | 3.38e-10 | 2.02e-10 | 2.03e-10 | 2.09e-10 | 1.87e-10 | 1.67e-10 | 1.55e-10 | 1.50e-10 | 1.45e-10 | 1.39e-10 |
| r2_4443 | 20 | 1.00e-09 | 1.02e-09 | 1.31e-09 | 1.50e-09 | 1.58e-09 | 1.66e-09 | 1.69e-09 | 1.70e-09 | 1.69e-09 | 1.67e-09 |
| pe_run | 10 | 3.24e-10 | 1.93e-10 | 1.88e-10 | 1.95e-10 | 1.77e-10 | 1.61e-10 | 1.52e-10 | 1.50e-10 | 1.48e-10 | 1.42e-10 |
| pe_run | 20 | 9.66e-10 | 1.06e-09 | 1.33e-09 | 1.43e-09 | 1.47e-09 | 1.88e-09 | 1.91e-09 | 1.83e-09 | 1.84e-09 | 1.78e-09 |
| pe_r2 | 10 | 3.41e-10 | 2.04e-10 | 1.99e-10 | 2.06e-10 | 1.84e-10 | 1.61e-10 | 1.46e-10 | 1.41e-10 | 1.36e-10 | 1.29e-10 |
| pe_r2 | 20 | 1.01e-09 | 1.01e-09 | 1.27e-09 | 1.44e-09 | 1.52e-09 | 1.59e-09 | 1.61e-09 | 1.62e-09 | 1.61e-09 | 1.59e-09 |
| pe_pfloor | 10 | 3.41e-10 | 2.04e-10 | 1.99e-10 | 2.06e-10 | 1.84e-10 | 1.61e-10 | 1.46e-10 | 1.41e-10 | 1.36e-10 | 1.29e-10 |
| pe_pfloor | 20 | 9.70e-10 | 1.00e-09 | 1.28e-09 | 1.42e-09 | 1.49e-09 | 1.71e-09 | 1.71e-09 | 1.69e-09 | 1.66e-09 | 1.63e-09 |

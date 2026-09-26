# BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6

**P3 physics variety, family BLOBS, kappa0 try 3 of 3 (lane `BLOB_k3`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6`, `BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa3.6e-2T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 1.0e-1 * T**3` (kappa0 = 1.0e-1) |
| geometry (run.json) | `planar_x` |
| horizon | t_end = 1.0: 2 domain crossings 1/W = 0.5 (W = Ms c1 = 2) |
| outputs | save_dt = 0.025; slice plane z = 0.5 |
| reference T0 (run.json) | 1.0 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125 (T2 = 2.078125, shock speed W = 2)
    H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256
    b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 5,  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)
    T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)
    rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0

## Deviations from P3_SPEC (flagged)
- SUPERSEDED by the cold-cloud family BLOBS_SHOCK_Ms2_Tb0.2_rhob5 (P3_DESIGN sec. 7); this hot-blob (Tb5) try is kept as an extra labelled try (not selected).
- The left face of the shocked slab is a Riemann problem whose exact solution is two weak rarefactions, NOT a second shock (P3_SPEC wording 'driving two shocks'; P3_DESIGN 1.4).

## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 1.171875e-06 (heat_cp) | 2.3292e-03 | 1.1719e-06 | 7.0313e-07 | 20.93 | 3463.3 |
| 64^3 | 2.929688e-07 (heat_cp) | 1.1646e-03 | 2.9297e-07 | 1.7578e-07 | 5.232 | 6926.7 |
| 128^3 | 7.324219e-08 (heat_cp) | 5.8231e-04 | 7.3242e-08 | 4.3945e-08 | 1.308 | 13853.3 |

t = 0 max local Mach 0.780.

## Result: SUPERSEDED - no 64^3 run
The hot blobs evaporate (max T < 3 at t = 9.4e-4 / 3.0e-4 / 1.1e-4) long before the shock reaches blob 1 (t ~ 0.03).
The cold-cloud family replaces them (P3_DESIGN sec. 7).

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t1.0`](runs/N32_t1.0/README.md) | 32^3 | 1.0 | 32^3 scan done to t = 1.0000 (ok); selection PASS = False (in_band 0.975, moves True, steps128_est 123520) |

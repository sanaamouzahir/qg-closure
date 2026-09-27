# KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6

**P3 physics variety, family KH, kappa0 try 2 of 3 (lane `KH_k2`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6`, `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 3e-3 * T**3` (kappa0 = 3e-3) |
| geometry (run.json) | `shear_y` |
| horizon | t_end = 2.0: 2 crossing times L/dU = 1 (linear growth rate ~5 for k = 4 pi) |
| outputs | save_dt = 0.05; slice plane z = 0.5 |
| reference T0 (run.json) | 1.0 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03
    u = dU (s - 1/2),  dU = 1;  T = Tc + (Th - Tc) s,  Tc = 1,  Th = 4;  p = p0 = 0.6;  rho = p0/(R T)
    v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y-0.25)^2/(2 sigma^2)) + exp(-(y-0.75)^2/(2 sigma^2))],  A = 0.01,  sigma = 0.05;  w = 0


## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 9.536748e-05 (heat_cp) | 2.4038e-03 | 9.5367e-05 | 5.7220e-05 | 26.16 | 43.7 |
| 64^3 | 2.384187e-05 (heat_cp) | 1.2019e-03 | 2.3842e-05 | 1.4305e-05 | 6.539 | 87.4 |
| 128^3 | 5.960467e-06 (heat_cp) | 6.0096e-04 | 5.9605e-06 | 3.5763e-06 | 1.635 | 174.8 |

t = 0 max local Mach 0.500.

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.976-2.072 (40/40); theta 19/19, theta_T 19/19 within 10% (t <= 1).

## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 3e-3 (KH_k2) -> N64_t2.0, N128_t2.0.

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t2.0`](runs/N32_t2.0/README.md) | 32^3 | 2.0 | done to t = 2.00039 (ok); §2 test PASS |
| `N64_t2.0` | 64^3 | 2.0 | done to t = 2.00018 (ok); §2 test PASS |
| `N128_t2.0` | 128^3 | 2.0 | done to t = 2.00006 (ok) |

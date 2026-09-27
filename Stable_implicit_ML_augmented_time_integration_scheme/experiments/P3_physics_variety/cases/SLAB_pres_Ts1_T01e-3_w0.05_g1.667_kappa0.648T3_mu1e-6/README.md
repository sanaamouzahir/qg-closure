# SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6

**P3 physics variety, family SLAB_pres, kappa0 try 2 of 3 (lane `SLABp_k2`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6`, `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 0.648 * T**3` (kappa0 = 0.648) |
| geometry (run.json) | `planar_x` |
| horizon | t_end = 1.0: t = 1.0: planar-blast estimate puts the two shocks' meeting at x = 0 near t ~ 1.1 |
| outputs | save_dt = 0.04; slice plane z = 0.5 |
| reference T0 (run.json) | 0.001 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    pressurized: rho = 1 uniform,  p = R T,  v = 0


## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 1.130792e-04 (heat_cp) | 5.2087e-03 | 1.1308e-04 | 6.7847e-05 | 104.6 | 92.1 |
| 64^3 | 2.825878e-05 (heat_cp) | 2.6042e-03 | 2.8259e-05 | 1.6955e-05 | 26.16 | 184.3 |
| 128^3 | 7.064435e-06 (heat_cp) | 1.3021e-03 | 7.0644e-06 | 4.2387e-06 | 6.539 | 368.6 |

t = 0 max local Mach 0.000.

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3 (t_end 0.72)
G1 ratio of ratios 1.978-1.996 (18/18); x_T 18/18, x_s 18/18, binned <rho> 18/18, binned <T> 18/18.
Interpolation/flux limiter counts 0 at 64^3 and 128^3 (at 32^3 the limiter fires only at the shock collision at x = 0
for t > 0.72, after this t_end).

## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 0.648 (SLABp_k2). The two shocks meet at x = 0 at t ~ 0.76-0.80 (32^3), so the 64^3/128^3 runs
use t_end = 0.72 (run N64_t0.72; 19 outputs).

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t1.0`](runs/N32_t1.0/README.md) | 32^3 | 1.0 | done to t = 1.00536 (ok); §2 test PASS |
| `N64_t0.72` | 64^3 | 0.72 | done to t = 0.72043 (ok); §2 test PASS |
| `N128_t0.72` | 128^3 | 0.72 | done to t = 0.72003 (ok) |

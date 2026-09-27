# TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6

**P3 physics variety, family TGV, kappa0 try 2 of 3 (lane `TGV_k2`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6`, `TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 0.05 * T**3` (kappa0 = 0.05) |
| geometry (run.json) | `periodic_3d` |
| horizon | t_end = 4.5: 9.9 t_c, t_c = L/V0 = 1/(2 pi 0.35) = 0.4547 (covers the TGV dissipation peak t/t_c ~ 9) |
| outputs | save_dt = 0.15; slice plane z = 0.5 |
| reference T0 (run.json) | 1.0 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35
    p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
    T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)

## Deviations from P3_SPEC (flagged)
- V0 = 0.35 instead of the spec's 'Mach ~0.1-0.3' (P3_DESIGN 1.1): with c(Tbar) = 1 the t = 0 max local Mach is ~0.36, needed for the pre-registered moves criterion (max Mach >= 0.3 after the start).

## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 3.169729e-04 (heat_cp) | 4.0874e-03 | 3.1697e-04 | 1.9018e-04 | 75.32 | 23.2 |
| 64^3 | 7.821655e-05 (heat_cp) | 2.0397e-03 | 7.8217e-05 | 4.6930e-05 | 18.79 | 46.9 |
| 128^3 | 1.949032e-05 (heat_cp) | 1.0195e-03 | 1.9490e-05 | 1.1694e-05 | 4.694 | 94.0 |

t = 0 max local Mach 0.359.

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.915-2.114 (30/30 in [1.7, 2.3]); c8_T 30/30, c8_rho 30/30, E_kin/E_kin0 (t <= 2 t_c = 0.909)
6/6 within 10%.

## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 0.05 (TGV_k2) -> N64_t4.5, N128_t4.5.

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t4.5`](runs/N32_t4.5/README.md) | 32^3 | 4.5 | done to t = 4.50132 (ok); §2 test PASS |
| `N64_t4.5` | 64^3 | 4.5 | done to t = 4.50017 (ok); §2 test PASS |
| `N128_t4.5` | 128^3 | 4.5 | done to t = 4.50007 (ok) |

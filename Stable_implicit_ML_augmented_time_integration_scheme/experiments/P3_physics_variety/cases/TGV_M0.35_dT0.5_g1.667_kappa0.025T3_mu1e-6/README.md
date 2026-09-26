# TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6

**P3 physics variety, family TGV, kappa0 try 1 of 3 (lane `TGV_k1`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6`, `TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 0.025 * T**3` (kappa0 = 0.025) |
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
| 32^3 | 6.339457e-04 (heat_cp) | 4.0874e-03 | 6.3395e-04 | 3.8037e-04 | 75.32 | 11.6 |
| 64^3 | 1.564331e-04 (heat_cp) | 2.0397e-03 | 1.5643e-04 | 9.3860e-05 | 18.79 | 23.4 |
| 128^3 | 3.898065e-05 (heat_cp) | 1.0195e-03 | 3.8981e-05 | 2.3388e-05 | 4.694 | 47.0 |

t = 0 max local Mach 0.359.

## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 0.05 (TGV_k2) -> N64_t4.5.

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t4.5`](runs/N32_t4.5/README.md) | 32^3 | 4.5 | 32^3 scan done to t = 4.5018 (ok); selection PASS = True (in_band 0.933, moves True, steps128_est 26912) |

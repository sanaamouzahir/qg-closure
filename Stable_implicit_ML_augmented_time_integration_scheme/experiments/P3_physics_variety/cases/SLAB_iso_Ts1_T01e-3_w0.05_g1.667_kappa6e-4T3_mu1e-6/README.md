# SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6

**P3 physics variety, family SLAB_iso, kappa0 try 3 of 3 (lane `SLABi_k3`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6`, `SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 6e-4 * T**3` (kappa0 = 6e-4) |
| geometry (run.json) | `planar_x` |
| horizon | t_end = 1.0: t = 1.0: planar-blast estimate puts the two shocks' meeting at x = 0 near t ~ 1.1 |
| outputs | save_dt = 0.04; slice plane z = 0.5 |
| reference T0 (run.json) | 0.001 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    isobaric: p = p0 = R rho0 T0 = 6e-4 uniform,  rho = p0/(R T),  v = 0


## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 1.221439e-04 (heat_cp) | 5.2087e-03 | 1.2214e-04 | 7.3286e-05 | 0.1046 | 85.3 |
| 64^3 | 3.052011e-05 (heat_cp) | 2.6042e-03 | 3.0520e-05 | 1.8312e-05 | 0.02616 | 170.7 |
| 128^3 | 7.629654e-06 (heat_cp) | 1.3021e-03 | 7.6297e-06 | 4.5778e-06 | 0.00654 | 341.3 |

t = 0 max local Mach 0.000.

## Result: NEGATIVE (coordinator, 2026-09-26) - no 64^3 run
All three kappa0 tries fail the pre-registered ratio band at 32^3: in_band = 0.040 for each (ratio64_est falls from
17 / 57 / 171 at t = 0 to a median of 0.75 / 0.81 / 0.92). No shock forms: x_s is null at every output, because the
plane-averaged pressure never reaches 2 p_bg. The thermal front stalls at x_T = 0.043 / 0.038 / 0.033. Max Mach
(t > 0) is 0.127 / 0.208 / 0.316. The pressurized variant (SLAB_pres) is the slab case.

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t1.0`](runs/N32_t1.0/README.md) | 32^3 | 1.0 | 32^3 scan done to t = 1.0092 (ok); selection PASS = False (in_band 0.040, moves True, steps128_est 2880) |

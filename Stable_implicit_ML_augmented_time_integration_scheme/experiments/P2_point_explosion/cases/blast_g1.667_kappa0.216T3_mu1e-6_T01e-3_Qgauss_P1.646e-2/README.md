# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2

**Name decoded.** blast, gamma 1.667, kappa = 0.216 T^3, mu = 1e-6, ambient T_0 = 1e-3, steady Gaussian energy source of discrete power P = 1.646e-2.

**Convention.** R = 1/gamma in every P2 case (here R = 0.6), so the hot-spot sound speed is c_s = sqrt(gamma R T_s) = 1 (T_s = 1). R is not part of the case name.

## Parameters (read from the case JSONs in each run's `setup/`)
| | |
|---|---|
| gamma | 1.6666666666666667 |
| R (specific gas constant) | 0.6 |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | `lambda x, y, z, t: 8.36 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)` (steady total-energy source, discrete power P = 1.6458342e-2) |
| domain | periodic unit box [0,1]^3 |

Numerics (all P2 runs): JAX-Fluids 819edcd TGV setup (RK3, CFL 0.5, WENO5-Z / HLLC), float64, positivity NASA flux limiter + interpolation limiter, positivity logging on every RK stage; `active_forcings: {"is_custom_forcing": true}`.

**Old lane id(s):** `Q10`, `Q10_128` (old path, pre-2026-09-25: `experiments/P2_point_explosion/<lane>/`).

## Runs
| run | old lane | N | end_time | first dt | headline |
|---|---|---|---|---|---|
| [`N64_t1.2`](runs/N64_t1.2/README.md) | `Q10` | 64^3 | 1.2 | 8.477106e-5 | 63405 steps, heat-bound; ratio 563 at t = 1.2; limiter active from t = 1.175 |
| [`N128_t1.1`](runs/N128_t1.1/README.md) | `Q10_128` | 128^3 | 1.1 | 2.1192763e-5 | 218977 steps (2 segments), heat-bound; ratio 1074 at t = 1.1 (x1.99 vs 64^3) |

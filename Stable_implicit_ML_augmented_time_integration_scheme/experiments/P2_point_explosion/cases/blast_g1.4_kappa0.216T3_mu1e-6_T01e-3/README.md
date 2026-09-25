# blast_g1.4_kappa0.216T3_mu1e-6_T01e-3

**Name decoded.** blast, gamma 1.4, kappa = 0.216 T^3, mu = 1e-6, ambient T_0 = 1e-3.

**Convention.** R = 1/gamma in every P2 case (here R = 0.7142857142857143), so the hot-spot sound speed is c_s = sqrt(gamma R T_s) = 1 (T_s = 1). R is not part of the case name.

## Parameters (read from the case JSONs in each run's `setup/`)
| | |
|---|---|
| gamma | 1.4 |
| R (specific gas constant) | 0.7142857142857143 |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| domain | periodic unit box [0,1]^3 |

Numerics (all P2 runs): JAX-Fluids 819edcd TGV setup (RK3, CFL 0.5, WENO5-Z / HLLC), float64, positivity NASA flux limiter + interpolation limiter, positivity logging on every RK stage.

**Old lane id(s):** `C3_g140` (old path, pre-2026-09-25: `experiments/P2_point_explosion/<lane>/`).

## Runs
| run | old lane | N | end_time | first dt | headline |
|---|---|---|---|---|---|
| [`N64_t1.2`](runs/N64_t1.2/README.md) | `C3_g140` | 64^3 | 1.2 | 1.412851e-4 | 853 steps, heat-bound; ratio 31.0 -> 3.37 |

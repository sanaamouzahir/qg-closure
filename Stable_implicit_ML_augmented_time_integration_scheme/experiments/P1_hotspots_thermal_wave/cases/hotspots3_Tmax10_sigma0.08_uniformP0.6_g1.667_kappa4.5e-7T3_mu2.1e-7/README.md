# hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7

**Name decoded.** 3 Gaussian hot spots (T_max 10, sigma 0.08), uniform pressure 0.6 (rho = 1/T), gamma 1.667 (5/3), kappa = 4.5e-7 T^3, mu = 2.1e-7.

## Parameters (read from the case JSONs in each run's `setup/`)
| | |
|---|---|
| gamma | 1.6666666666666667 |
| R (specific gas constant) | 0.6 |
| conductivity | `lambda T: 4.5e-7 * T**3` |
| viscosity mu | 2.1e-07 |
| initial state | rho = 1/T at t = 0, uniform p = 0.6; T = 1 + 9 sum of 3 Gaussians (sigma 0.08, T_max 10) |
| source Q | none |
| domain | periodic unit box [0,1]^3 |

Numerics: JAX-Fluids 819edcd TGV setup (RK3, CFL 0.5, WENO5-Z / HLLC), float64, positivity off.

**Old lane id(s):** `k0` (old path, pre-2026-09-25: `experiments/P1_thermal_wave_pilot/<lane>/`).

## Runs
| run | old lane | N | end_time | first dt | headline |
|---|---|---|---|---|---|
| [`N64_t2.0`](runs/N64_t2.0/README.md) | `k0` | 64^3 | 2.0 | 8.2485e-4 | 2109 steps, acoustic-bound; t_f 3.49 ms |
| [`N128_t2.0`](runs/N128_t2.0/README.md) | `k0` | 128^3 | 2.0 | 4.1178e-4 | 4218 steps, acoustic-bound; t_f 30.5 ms |

Lane k0's code/ and setup/ are duplicated into both runs (ruling 2026-09-25); see the run READMEs.

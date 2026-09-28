# BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6

**P3 physics variety, family BLOBS_cold, kappa0 try 1 of 3 (lane `BLOBc_k1`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6`, `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6`.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3 |
| conductivity | `lambda T: 2.5e-2 * T**3` (kappa0 = 2.5e-2) |
| geometry (run.json) | `planar_x` |
| horizon | t_end = 1.0: 2 domain crossings 1/W = 0.5 (W = Ms c1 = 2); shock reaches cloud 1 (x = 0.37) at t = 0.035 |
| outputs | save_dt = 0.025; slice plane z = 0.5 |
| reference T0 (run.json) | 1.0 |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
    ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125 (T2 = 2.078125, shock speed W = 2)
    H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256
    b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 0.2 (cold dense clouds, rho_b = 5),  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)
    T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)  (clouds isobaric with the ambient)
    rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0

## Deviations from P3_SPEC (flagged)
- Cold dense clouds (Tb = 0.2, rho_b = 5) replace the hot blobs per the coordinator ruling of 2026-09-26 (P3_DESIGN sec. 7): the hot blobs evaporate before the shock arrives at criterion-meeting kappa0.
- The left face of the shocked slab is a Riemann problem whose exact solution is two weak rarefactions, NOT a second shock (P3_SPEC wording 'driving two shocks').

## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
| 32^3 | 7.461536e-04 (heat_cp) | 2.8671e-03 | 7.4615e-04 | 4.4769e-04 | 104.6 | 5.4 |
| 64^3 | 1.865384e-04 (heat_cp) | 1.4336e-03 | 1.8654e-04 | 1.1192e-04 | 26.16 | 10.9 |
| 128^3 | 4.663460e-05 (heat_cp) | 7.1678e-04 | 4.6635e-05 | 2.7981e-05 | 6.539 | 21.8 |

t = 0 max local Mach 0.780.

## FINAL VERDICT: 128^3 grid test FAIL (coordinator ruling 2026-09-26: the FAIL stands; no re-windowing; no E3 hand-off)
| gate (P3_DESIGN §3/§7) | result |
|---|---|
| G1 ratio of ratios in [1.7, 2.3] | 39/40, PASS |
| G2 x_s (t < 0.35) | 13/13, PASS |
| G2 binned <p> | 40/40, PASS |
| G2 V_cold = V(T < 0.6) | 29/40 = 0.725, FAIL |
| G2 M_cold = M(T < 0.6) | 28/40 = 0.70, FAIL |

Cloud half-life (M_cold down to 50%) is converged: 0.126 / 0.128 / 0.130 at 32^3 / 64^3 / 128^3. The full-evaporation
time (first output with M_cold = 0) is NOT converged: 0.35 / 0.475 / 0.50. The erosion tail after t ~ 0.15 is
resolution-dependent (128^3 keeps more cold mass).

### 256^3 check (Sanaa 2026-09-26 "run 256"): 128 vs 256 on t <= 0.6, same gates -> FAIL
| gate | result (pass/n, paired outputs 0 < t <= 0.6) |
|---|---|
| G1 ratio of ratios in [1.7, 2.3] | 24/24, PASS (1.942-2.186) |
| G2 x_s (t < 0.35) | 13/13, PASS |
| G2 binned <p> | 24/24, PASS (L1 rel <= 0.005) |
| G2 V_cold | 19/24 = 0.792, FAIL (1 null at t = 0.5, 4 both-zero) |
| G2 M_cold | 18/24 = 0.750, FAIL (1 null at t = 0.5, 4 both-zero) |

M_cold agrees within 6.3% (128 vs 256) up to t = 0.35 and differs by 11-67% in the tail t = 0.375-0.475. Half-life
t50 = 0.128 / 0.130 / 0.132 (64 / 128 / 256; differences grow, observed order p < 0, no Richardson extrapolate).
Time of last cold gas, interpolated at M_cold < 1e-3 M_cold(0): 0.453 / 0.483 / 0.493, p = 1.62, extrapolate 0.497;
first output with M_cold = 0: 0.475 / 0.500 / 0.525 (quantised by save_dt 0.025).
256^3: 77,566 steps (restart chain, 6 segments, bitwise seams), 1.09 s/step, heat_cp binding at every step,
limiters 0, |mass_rel| 4.5e-12, |E_total_rel| 4.3e-12.

## Result (32^3 scans; coordinator selection 2026-09-26)
All three tries pass the §2 rule (in_band 1.0); the rule and the coordinator pick kappa0 = 2.5e-2 (BLOBc_k1) ->
N64_t1.0, N128_t1.0. Deployed by the coordinator with Sanaa's direct approval after the pre-flight equivalence check.

## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`N32_t1.0`](runs/N32_t1.0/README.md) | 32^3 | 1.0 | done to t = 1.00018 (ok); §2 test PASS |
| `N64_t1.0` | 64^3 | 1.0 | done to t = 1.00000 (ok); §2 test PASS |
| `N128_t1.0` | 128^3 | 1.0 | done to t = 1.00002 (ok) |
| `N256_t0.6` | 256^3 | 0.6 | done to t = 0.60000 (ok; restart chain, 6 segments, bitwise seams); 128 vs 256 grid test FAIL (V_cold 19/24, M_cold 18/24) |

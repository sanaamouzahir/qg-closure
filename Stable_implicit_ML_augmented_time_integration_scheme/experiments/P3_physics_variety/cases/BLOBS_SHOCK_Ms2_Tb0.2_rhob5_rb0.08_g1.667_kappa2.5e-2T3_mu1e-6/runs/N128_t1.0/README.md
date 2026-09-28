# BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 / N128_t1.0

| | |
|---|---|
| case | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6` ([case README](../../README.md)) |
| run | `N128_t1.0`: N = 128^3, end_time 1.0, save_dt 0.025 |
| lane | `BLOBc_k1` (family BLOBS_cold, try 1) |
| conductivity | `lambda T: 2.5e-2 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_BLOBc_k1_128.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125 (T2 = 2.078125, shock speed W = 2)
    H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256
    b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 0.2 (cold dense clouds, rho_b = 5),  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)
    T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)  (clouds isobaric with the ambient)
    rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0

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

**Purpose.** 128^3 grid test (P3_DESIGN §3): compare_grid.py vs ../N64_* -- G1 ratio of ratios in [1.7, 2.3] at >= 80% of outputs, G2 the case's centre/interface quantities within 10%.

**Expected first dt (128^3, numpy IC).** 4.663460e-05 (heat_cp).

**Jobs.** run128 24061609; diag128 + compare_grid 24066674

**Status.** done to t = 1.00002 (ok)

**Headline numbers.** 28386 steps; wall 137.5 ms/step; ratio64 t0 10.88, min 12.42, median 15.32, max 19.89, end 12.78 (ratio64 = (64/N) x ratio128; ratio128 = 2 x these); in_band 1.0; max Mach (t>0) 1.152, at end 0.636; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 28386}; limiters (interp, flux) 0, 0; |mass_rel| max 1.6e-12, |E_total_rel| max 1.6e-12; first dt 4.663460e-05 (rel vs formula 3.5e-15); failed checks 0; GRID TEST 64 vs 128: FAIL (G1_ratio_of_ratios_in_[1.7,2.3]: 39/40, G2_x_s_within_10pct: 13/13, G2_V_cold_within_10pct: 29/40, G2_M_cold_within_10pct: 28/40, G2_bin_p_L1rel_within_10pct: 40/40)

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_BLOBc_k1_{run128,diag128}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary, compare_grid_64_128.*),
  `plots/`, `logs/`.

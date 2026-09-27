# KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6 / N128_t2.0

| | |
|---|---|
| case | `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6` ([case README](../../README.md)) |
| run | `N128_t2.0`: N = 128^3, end_time 2.0, save_dt 0.05 |
| lane | `KH_k2` (family KH, try 2) |
| conductivity | `lambda T: 3e-3 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_KH_k2_128.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03
    u = dU (s - 1/2),  dU = 1;  T = Tc + (Th - Tc) s,  Tc = 1,  Th = 4;  p = p0 = 0.6;  rho = p0/(R T)
    v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y-0.25)^2/(2 sigma^2)) + exp(-(y-0.75)^2/(2 sigma^2))],  A = 0.01,  sigma = 0.05;  w = 0

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.976-2.072 (40/40); theta 19/19, theta_T 19/19 within 10% (t <= 1).

**Purpose.** 128^3 grid test (P3_DESIGN §3): compare_grid.py vs ../N64_* -- G1 ratio of ratios in [1.7, 2.3] at >= 80% of outputs, G2 the case's centre/interface quantities within 10%.

**Expected first dt (128^3, numpy IC).** 5.960467e-06 (heat_cp).

**Jobs.** run128 24045905; diag128 + compare_grid 24057030

**Status.** done to t = 2.00006 (ok)

**Headline numbers.** 50925 steps; wall 137.7 ms/step; ratio64 t0 87.38, min 6.88, median 9.97, max 56.55, end 7.23 (ratio64 = (64/N) x ratio128; ratio128 = 2 x these); in_band 1.0; max Mach (t>0) 0.578, at end 0.578; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 50925}; limiters (interp, flux) 0, 0; |mass_rel| max 2.9e-12, |E_total_rel| max 3.0e-12; first dt 5.960467e-06 (rel vs formula 9.9e-16); failed checks 0; GRID TEST 64 vs 128: PASS (G1_ratio_of_ratios_in_[1.7,2.3]: 40/40, G2_theta_within_10pct: 19/19, G2_theta_T_within_10pct: 19/19)

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_KH_k2_{run128,diag128}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary, compare_grid_64_128.*),
  `plots/`, `logs/`.

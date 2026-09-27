# TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6 / N128_t4.5

| | |
|---|---|
| case | `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6` ([case README](../../README.md)) |
| run | `N128_t4.5`: N = 128^3, end_time 4.5, save_dt 0.15 |
| lane | `TGV_k2` (family TGV, try 2) |
| conductivity | `lambda T: 0.05 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_TGV_k2_128.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35
    p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
    T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.915-2.114 (30/30 in [1.7, 2.3]); c8_T 30/30, c8_rho 30/30, E_kin/E_kin0 (t <= 2 t_c = 0.909)
6/6 within 10%.

**Purpose.** 128^3 grid test (P3_DESIGN §3): compare_grid.py vs ../N64_* -- G1 ratio of ratios in [1.7, 2.3] at >= 80% of outputs, G2 the case's centre/interface quantities within 10%.

**Expected first dt (128^3, numpy IC).** 1.949032e-05 (heat_cp).

**Jobs.** run128 24035744; diag128 + compare_grid 24046210 (24045904 superseded: pairing bug)

**Status.** done to t = 4.50007 (ok)

**Headline numbers.** 52750 steps; wall 137.3 ms/step; ratio64 t0 47.00, min 9.36, median 10.38, max 18.34, end 10.61 (ratio64 = (64/N) x ratio128; ratio128 = 2 x these); in_band 1.0; max Mach (t>0) 0.482, at end 0.370; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 52750}; limiters (interp, flux) 0, 0; |mass_rel| max 3.1e-12, |E_total_rel| max 3.2e-12; first dt 1.949032e-05 (rel vs formula 1.4e-15); failed checks 0; GRID TEST 64 vs 128: PASS (G1_ratio_of_ratios_in_[1.7,2.3]: 30/30, G2_c8_T_within_10pct: 30/30, G2_c8_rho_within_10pct: 30/30, G2_E_kin_over_E_kin0_within_10pct: 6/6)

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_TGV_k2_{run128,diag128}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary, compare_grid_64_128.*),
  `plots/`, `logs/`.

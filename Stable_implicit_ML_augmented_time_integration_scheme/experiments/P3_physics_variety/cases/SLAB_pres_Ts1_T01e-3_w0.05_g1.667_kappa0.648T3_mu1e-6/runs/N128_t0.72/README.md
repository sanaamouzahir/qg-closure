# SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6 / N128_t0.72

| | |
|---|---|
| case | `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6` ([case README](../../README.md)) |
| run | `N128_t0.72`: N = 128^3, end_time 0.72, save_dt 0.04 |
| lane | `SLABp_k2` (family SLAB_pres, try 2) |
| conductivity | `lambda T: 0.648 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_SLABp_k2_128.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    pressurized: rho = 1 uniform,  p = R T,  v = 0

## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3 (t_end 0.72)
G1 ratio of ratios 1.978-1.996 (18/18); x_T 18/18, x_s 18/18, binned <rho> 18/18, binned <T> 18/18.
Interpolation/flux limiter counts 0 at 64^3 and 128^3 (at 32^3 the limiter fires only at the shock collision at x = 0
for t > 0.72, after this t_end).

**Purpose.** 128^3 grid test (P3_DESIGN §3): compare_grid.py vs ../N64_* -- G1 ratio of ratios in [1.7, 2.3] at >= 80% of outputs, G2 the case's centre/interface quantities within 10%.

**Expected first dt (128^3, numpy IC).** 7.064435e-06 (heat_cp).

**Jobs.** run128 24057270; diag128 + compare_grid 24059351; limiter map 24059352

**Status.** done to t = 0.72003 (ok)

**Headline numbers.** 5393 steps; wall 143.5 ms/step; ratio64 t0 184.32, min 7.81, median 9.20, max 29.85, end 7.81 (ratio64 = (64/N) x ratio128; ratio128 = 2 x these); in_band 1.0; max Mach (t>0) 1.280, at end 1.280; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 5393}; limiters (interp, flux) 0, 0; |mass_rel| max 1.8e-13, |E_total_rel| max 3.0e-13; first dt 7.064435e-06 (rel vs formula 6.0e-16); failed checks 0; GRID TEST 64 vs 128: PASS (G1_ratio_of_ratios_in_[1.7,2.3]: 18/18, G2_x_T_within_10pct: 18/18, G2_x_s_within_10pct: 18/18, G2_bin_rho_L1rel_within_10pct: 18/18, G2_bin_T_L1rel_within_10pct: 18/18)

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_SLABp_k2_{run128,diag128}.slurm + limmap slurms`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary, compare_grid_64_128.*),
  `plots/`, `logs/`.

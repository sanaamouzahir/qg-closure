# TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6 / N32_t4.5

| | |
|---|---|
| case | `TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6` ([case README](../../README.md)) |
| run | `N32_t4.5`: N = 32^3 kappa0 scan, end_time 4.5, save_dt 0.15 |
| lane | `TGV_k1` (family TGV, try 1) |
| conductivity | `lambda T: 0.025 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_TGV_k1_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35
    p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
    T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** 6.339457e-04 (heat_cp); 64^3 1.564331e-04; 128^3 3.898065e-05.

**Jobs.** pre-flight 24030338 (CPU, family job, ALL_PASS); 32^3 scan 24030661 (L40S, family job); diagnostics 24031538 (CPU)

**Status.** 32^3 scan done to t = 4.5018 (ok); selection PASS = True (in_band 0.933, moves True, steps128_est 26912)

**Headline numbers.** 1682 steps; ratio64_est t0 23.20, min 4.97, median 5.26, max 11.69, end 5.63; max Mach (t>0) 0.430, at end 0.233; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 1682}; |mass_rel| max 9.9e-14, |E_total_rel| max 1.0e-13; limiter counts (interp, flux) 0, 0; failed consistency checks 0

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_TGV_k1_{preflight,scan32,diag}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.

# TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6 / N32_t4.5

| | |
|---|---|
| case | `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6` ([case README](../../README.md)) |
| run | `N32_t4.5`: N = 32^3 kappa0 scan, end_time 4.5, save_dt 0.15 |
| lane | `TGV_k2` (family TGV, try 2) |
| conductivity | `lambda T: 0.05 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_TGV_k2_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35
    p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
    T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** 3.169729e-04 (heat_cp); 64^3 7.821655e-05; 128^3 1.949032e-05.

**Jobs.** pre-flight 24030338 (CPU, family job, ALL_PASS); 32^3 scan 24030661 (L40S, family job); diagnostics 24031539 (CPU)

**Status.** 32^3 scan done to t = 4.5013 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 50128)

**Headline numbers.** 3133 steps; ratio64_est t0 46.39, min 9.62, median 10.41, max 18.29, end 11.23; max Mach (t>0) 0.452, at end 0.235; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 3133}; |mass_rel| max 1.8e-13, |E_total_rel| max 1.9e-13; limiter counts (interp, flux) 0, 0; failed consistency checks 0

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_TGV_k2_{preflight,scan32,diag}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.

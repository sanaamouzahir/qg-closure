# SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6 / N32_t1.0

| | |
|---|---|
| case | `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6` ([case README](../../README.md)) |
| run | `N32_t1.0`: N = 32^3 kappa0 scan, end_time 1.0, save_dt 0.04 |
| lane | `SLABp_k2` (family SLAB_pres, try 2) |
| conductivity | `lambda T: 0.648 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_SLABp_k2_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    pressurized: rho = 1 uniform,  p = R T,  v = 0

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** 1.130792e-04 (heat_cp); 64^3 2.825878e-05; 128^3 7.064435e-06.

**Jobs.** pre-flight 24030340 (CPU, family job, ALL_PASS); 32^3 scan 24032031 (L40S, family job); diagnostics 24032415 (CPU)

**Status.** 32^3 scan done to t = 1.0054 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 6880)

**Headline numbers.** 430 steps; ratio64_est t0 184.25, min 7.74, median 9.10, max 33.11, end 7.74; max Mach (t>0) 1.220, at end 0.990; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 430}; |mass_rel| max 2.0e-14, |E_total_rel| max 2.4e-14; limiter counts (interp, flux) 290816, 0; failed consistency checks 0

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_SLABp_k2_{preflight,scan32,diag}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.

# SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6 / N32_t1.0

| | |
|---|---|
| case | `SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6` ([case README](../../README.md)) |
| run | `N32_t1.0`: N = 32^3 kappa0 scan, end_time 1.0, save_dt 0.04 |
| lane | `SLABi_k2` (family SLAB_iso, try 2) |
| conductivity | `lambda T: 2e-4 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_SLABi_k2_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    isobaric: p = p0 = R rho0 T0 = 6e-4 uniform,  rho = p0/(R T),  v = 0

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** 3.664316e-04 (heat_cp); 64^3 9.156033e-05; 128^3 2.288896e-05.

**Jobs.** pre-flight 24030339 (CPU, family job, ALL_PASS); 32^3 scan 24031541 (L40S, family job); diagnostics 24032029 (CPU)

**Status.** 32^3 scan done to t = 1.0094 (ok); selection PASS = False (in_band 0.040, moves False, steps128_est 2544)

**Headline numbers.** 159 steps; ratio64_est t0 56.86, min 0.46, median 0.81, max 10.90, end 0.46; max Mach (t>0) 0.208, at end 0.017; binding (steps) {'acoustic': 98, 'viscous': 0, 'heat_cp': 61}; |mass_rel| max 6.2e-15, |E_total_rel| max 6.7e-15; limiter counts (interp, flux) 45056, 0; failed consistency checks 0

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_SLABi_k2_{preflight,scan32,diag}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.

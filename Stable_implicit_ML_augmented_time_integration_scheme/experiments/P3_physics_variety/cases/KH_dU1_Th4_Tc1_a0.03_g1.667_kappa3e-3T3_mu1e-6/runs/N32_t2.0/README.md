# KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6 / N32_t2.0

| | |
|---|---|
| case | `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6` ([case README](../../README.md)) |
| run | `N32_t2.0`: N = 32^3 kappa0 scan, end_time 2.0, save_dt 0.05 |
| lane | `KH_k2` (family KH, try 2) |
| conductivity | `lambda T: 3e-3 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_KH_k2_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03
    u = dU (s - 1/2),  dU = 1;  T = Tc + (Th - Tc) s,  Tc = 1,  Th = 4;  p = p0 = 0.6;  rho = p0/(R T)
    v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y-0.25)^2/(2 sigma^2)) + exp(-(y-0.75)^2/(2 sigma^2))],  A = 0.01,  sigma = 0.05;  w = 0

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** 9.536748e-05 (heat_cp); 64^3 2.384187e-05; 128^3 5.960467e-06.

**Jobs.** pre-flight 24030341; scan 24032418; diag 24032836

**Status.** done to t = 2.00039 (ok); §2 test PASS

**Headline numbers.** 3128 steps; wall 7.5 ms/step; ratio64_est t0 87.38, min 6.77, median 10.08, max 56.71, end 6.77; in_band 1.0; max Mach (t>0) 0.533, at end 0.451; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 3128}; limiters (interp, flux) 0, 0; |mass_rel| max 1.8e-13, |E_total_rel| max 1.9e-13; first dt 9.536748e-05 (rel vs formula 8.5e-16); failed checks 0

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_KH_k2_{preflight,scan32,diag}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.

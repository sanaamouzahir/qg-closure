# KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6 / N64_t2.0

| | |
|---|---|
| case | `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6` ([case README](../../README.md)) |
| run | `N64_t2.0`: N = 64^3, end_time 2.0, save_dt 0.05 |
| lane | `KH_k2` (family KH, try 2) |
| conductivity | `lambda T: 3e-3 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_KH_k2_64.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03
    u = dU (s - 1/2),  dU = 1;  T = Tc + (Th - Tc) s,  Tc = 1,  Th = 4;  p = p0 = 0.6;  rho = p0/(R T)
    v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y-0.25)^2/(2 sigma^2)) + exp(-(y-0.75)^2/(2 sigma^2))],  A = 0.01,  sigma = 0.05;  w = 0


**Purpose.** 64^3 production run of the selected kappa0: the pre-registered §2 test is repeated with the actual ratio64.

**Expected first dt (64^3, numpy IC).** 2.384187e-05 (heat_cp).

**Jobs.** run64 24034598; diag64 24035178

**Status.** done to t = 2.00018 (ok); §2 test PASS

**Headline numbers.** 12626 steps; wall 19.9 ms/step; ratio64 t0 87.38, min 6.81, median 10.00, max 56.56, end 6.98; in_band 1.0; max Mach (t>0) 0.541, at end 0.539; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 12626}; limiters (interp, flux) 0, 0; |mass_rel| max 7.3e-13, |E_total_rel| max 7.5e-13; first dt 2.384187e-05 (rel vs formula 4.3e-16); failed checks 0

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_KH_k2_{run64,diag64}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary),
  `plots/`, `logs/`.

# TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6 / N64_t4.5

| | |
|---|---|
| case | `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6` ([case README](../../README.md)) |
| run | `N64_t4.5`: N = 64^3, end_time 4.5, save_dt 0.15 |
| lane | `TGV_k2` (family TGV, try 2) |
| conductivity | `lambda T: 0.05 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_TGV_k2_64.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35
    p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
    T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)


**Purpose.** 64^3 production run of the selected kappa0: the pre-registered §2 test is repeated with the actual ratio64.

**Expected first dt (64^3, numpy IC).** 7.821655e-05 (heat_cp).

**Jobs.** run64 24034046 (L40S); diag64 24034596

**Status.** done to t = 4.50017 (ok); §2 test PASS

**Headline numbers.** 12844 steps; wall 20.1 ms/step; ratio64 t0 46.88, min 9.44, median 10.42, max 18.33, end 10.85; in_band 1.0; max Mach (t>0) 0.456, at end 0.276; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 12844}; limiters (interp, flux) 0, 0; |mass_rel| max 7.6e-13, |E_total_rel| max 7.8e-13; first dt 7.821655e-05 (rel vs formula 1.4e-15); failed checks 0

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_TGV_k2_{run64,diag64}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary),
  `plots/`, `logs/`.

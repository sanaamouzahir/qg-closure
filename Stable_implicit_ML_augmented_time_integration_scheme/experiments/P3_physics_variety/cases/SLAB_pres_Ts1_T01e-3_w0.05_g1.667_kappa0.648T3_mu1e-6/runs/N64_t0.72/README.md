# SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6 / N64_t0.72

| | |
|---|---|
| case | `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6` ([case README](../../README.md)) |
| run | `N64_t0.72`: N = 64^3, end_time 0.72, save_dt 0.04 |
| lane | `SLABp_k2` (family SLAB_pres, try 2) |
| conductivity | `lambda T: 0.648 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_SLABp_k2_64.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128
    T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3
    pressurized: rho = 1 uniform,  p = R T,  v = 0


**Purpose.** 64^3 production run of the selected kappa0: the pre-registered §2 test is repeated with the actual ratio64.

**Expected first dt (64^3, numpy IC).** 2.825878e-05 (heat_cp).

**Jobs.** run64 24035179; diag64 24035314; limiter map 24035317 (64^3), 24035741 (32^3 scan)

**Status.** done to t = 0.72043 (ok); §2 test PASS

**Headline numbers.** 1358 steps; wall 21.1 ms/step; ratio64 t0 184.31, min 7.90, median 9.24, max 29.91, end 7.90; in_band 1.0; max Mach (t>0) 1.253, at end 1.253; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 1358}; limiters (interp, flux) 0, 0; |mass_rel| max 5.1e-14, |E_total_rel| max 7.3e-14; first dt 2.825878e-05 (rel vs formula 9.6e-16); failed checks 0

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_SLABp_k2_{run64,diag64}.slurm + limmap slurms`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary),
  `plots/`, `logs/`.

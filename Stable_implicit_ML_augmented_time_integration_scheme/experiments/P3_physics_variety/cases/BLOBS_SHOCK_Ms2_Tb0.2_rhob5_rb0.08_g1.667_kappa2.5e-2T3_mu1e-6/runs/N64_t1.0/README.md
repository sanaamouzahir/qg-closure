# BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 / N64_t1.0

| | |
|---|---|
| case | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6` ([case README](../../README.md)) |
| run | `N64_t1.0`: N = 64^3, end_time 1.0, save_dt 0.025 |
| lane | `BLOBc_k1` (family BLOBS_cold, try 1) |
| conductivity | `lambda T: 2.5e-2 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_BLOBc_k1_64.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125 (T2 = 2.078125, shock speed W = 2)
    H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256
    b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 0.2 (cold dense clouds, rho_b = 5),  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)
    T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)  (clouds isobaric with the ambient)
    rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0


**Purpose.** 64^3 production run of the selected kappa0: the pre-registered §2 test is repeated with the actual ratio64.

**Expected first dt (64^3, numpy IC).** 1.865384e-04 (heat_cp).

**Jobs.** run64 24060890 (L40S); diag64 24061484

**Status.** done to t = 1.00000 (ok); §2 test PASS

**Headline numbers.** 6707 steps; wall 22.4 ms/step; ratio64 t0 10.88, min 12.19, median 14.30, max 18.90, end 13.01; in_band 1.0; max Mach (t>0) 0.887, at end 0.587; binding (steps) {'acoustic': 0, 'viscous': 0, 'heat_cp': 6707}; limiters (interp, flux) 0, 0; |mass_rel| max 3.8e-13, |E_total_rel| max 3.7e-13; first dt 1.865384e-04 (rel vs formula 3.6e-15); failed checks 0

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_BLOBc_k1_{run64,diag64}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary),
  `plots/`, `logs/`.

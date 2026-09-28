# BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 / N256_t0.6

| | |
|---|---|
| case | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6` ([case README](../../README.md)) |
| run | `N256_t0.6`: N = 256^3, end_time 0.6, save_dt 0.025 |
| lane | `BLOBc_k1` (family BLOBS_cold, try 1) |
| conductivity | `lambda T: 2.5e-2 * T**3` |
| viscosity mu | 1e-06 (constant) |
| case JSON | `setup/case_BLOBc_k1_256.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
    ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125 (T2 = 2.078125, shock speed W = 2)
    H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256
    b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 0.2 (cold dense clouds, rho_b = 5),  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)
    T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)  (clouds isobaric with the ambient)
    rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0


**Purpose.** 256^3 check (Sanaa 2026-09-26: "run 256"): compare_grid.py 128 vs 256 on t <= 0.6 with the SAME pre-registered gates (G1 ratio of ratios; G2 x_s t < 0.35, V_cold, M_cold, binned <p>); no re-windowing.  HORIZON DEVIATION: t_end = 0.6 instead of the design 1.0 (full cloud evaporation at t = 0.475 / 0.50 on 64^3 / 128^3).  Restart-chained (run_chain.py, P2 Q10_128 pattern), 6 h slots with the 5.5 h wall guard.  DATA LOCATION: output/ and snapshots/ are symlinks to ORCD POOL /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/{output,snapshots} (HOME quota 189.7/200 GB; coordinator approval); setup/, tables/ (chain_status.json), logs/ stay in HOME.

**Expected first dt (256^3, numpy IC).** 1.165865e-05 (heat_cp).

**Jobs.** restart test 24069189; memory probe 24069193; pool test 24069497; link 1 24069551 (died on HOME quota at t = 0.0264); stitch check 24074166; chain 24074196-24074200 (24074201 spare); diag256 + compare_grid 24160071

**Status.** done to t = 0.60000 (ok; restart chain, 6 segments, bitwise seams); 128 vs 256 grid test FAIL (V_cold 19/24, M_cold 18/24)

**Headline numbers.** 77,566 steps; 1.09 s/step; ratio256 t0 43.51, min 43.51, max 80.41, t_end 77.22 (ratio64-equivalent median 17.13); max Mach (t>0) 1.231, at end 0.644; binding heat_cp at all steps; limiters (interp, flux) 0, 0; |mass_rel| 4.5e-12, |E_total_rel| 4.3e-12; first dt 1.165865e-05 (rel vs formula 3.3e-15); failed checks 0; output/ and snapshots/ on POOL /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`P3_BLOBc_k1_{rt,mem256,pooltest,chain256,diag256}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary),
  `plots/`, `logs/`.

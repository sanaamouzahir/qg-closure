# P3 physics variety — new cases with different physics (nonlinear conduction, low viscosity)

Spec [`spec/P3_SPEC.md`](spec/P3_SPEC.md) (Sanaa, 2026-09-26); design [`spec/P3_DESIGN.md`](spec/P3_DESIGN.md) (supervisor).
Common: periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; mu = 1e-6 (constant); kappa = kappa0 T^3.  Numerics as P2 (JAX-Fluids 819edcd, numerical_setup.json byte-identical to P2).

## Layout
- `shared_code/` master copies of the P3 sources (every run's `code/` holds byte copies) + local tools
  (`make_p3_tree.py`, `make_p3_readmes.py`, `check_p3_local.py`; not deployed).
- `family_jobs/` one CPU pre-flight job and one GPU 32^3 scan job per family (3 tries each, sequential), `deploy_all.sh`,
  `status.json` (job ids / status), logs on ORCD in `family_jobs/logs/`.
- `cases/<case>/README.md`, `cases/<case>/runs/N32_t<t_end>/` (kappa0 scan run).  The chosen try gets `N64_t<t_end>` and,
  if it passes, `N128_t<t_end>`.
- `family_plots/{png,pdf,json}/` (later phase).

## Family index (32^3 kappa0 scans; ratio64 at t = 0 from the numpy IC)
| family | case | lane | kappa0 | ratio64 (t=0) | first dt 32^3 (binding) | status |
|---|---|---|---|---|---|---|
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6/README.md) | `TGV_k1` | 0.025 | 23.4 | 6.339e-04 (heat_cp) | 32^3 scan done to t = 4.5018 (ok); selection PASS = True (in_band 0.933, moves True, steps128_est 26912) |
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/README.md) | `TGV_k2` | 0.05 | 46.9 | 3.170e-04 (heat_cp) | 32^3 scan done to t = 4.5013 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 50128) |
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6/README.md) | `TGV_k3` | 0.1 | 93.8 | 1.585e-04 (heat_cp) | 32^3 scan done to t = 4.5006 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 96832) |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6/README.md) | `SLABi_k1` | 6e-5 | 17.1 | 1.221e-03 (heat_cp) | 32^3 scan done to t = 1.0017 (ok); selection PASS = False (in_band 0.040, moves False, steps128_est 2384) |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6/README.md) | `SLABi_k2` | 2e-4 | 56.9 | 3.664e-04 (heat_cp) | 32^3 scan done to t = 1.0094 (ok); selection PASS = False (in_band 0.040, moves False, steps128_est 2544) |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6/README.md) | `SLABi_k3` | 6e-4 | 170.7 | 1.221e-04 (heat_cp) | 32^3 scan done to t = 1.0092 (ok); selection PASS = False (in_band 0.040, moves True, steps128_est 2880) |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6/README.md) | `SLABp_k1` | 0.216 | 61.4 | 3.392e-04 (heat_cp) | 32^3 scan done to t = 1.0057 (ok); selection PASS = True (in_band 0.880, moves True, steps128_est 4192) |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/README.md) | `SLABp_k2` | 0.648 | 184.3 | 1.131e-04 (heat_cp) | 32^3 scan done to t = 1.0054 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 6880) |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6/README.md) | `SLABp_k3` | 1.944 | 552.9 | 3.769e-05 (heat_cp) | 32^3 scan done to t = 1.0017 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 10976) |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6/README.md) | `KH_k1` | 1e-3 | 29.1 | 2.861e-04 (heat_cp) | 32^3 scan done to t = 2.0006 (ok); selection PASS = True (in_band 0.750, moves True, steps128_est 31296) |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/README.md) | `KH_k2` | 3e-3 | 87.4 | 9.537e-05 (heat_cp) | 32^3 scan done to t = 2.0004 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 50048) |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6/README.md) | `KH_k3` | 9e-3 | 262.1 | 3.179e-05 (heat_cp) | 32^3 scan done to t = 2.0007 (ok); selection PASS = True (in_band 0.975, moves True, steps128_est 80688) |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6/README.md) | `BLOB_k1` | 1.2e-2 | 831.2 | 9.766e-06 (heat_cp) | 32^3 scan done to t = 1.0003 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 16640) |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa3.6e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa3.6e-2T3_mu1e-6/README.md) | `BLOB_k2` | 3.6e-2 | 2493.6 | 3.255e-06 (heat_cp) | 32^3 scan done to t = 1.0000 (ok); selection PASS = True (in_band 1.000, moves True, steps128_est 46944) |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6/README.md) | `BLOB_k3` | 1.0e-1 | 6926.7 | 1.172e-06 (heat_cp) | 32^3 scan done to t = 1.0000 (ok); selection PASS = False (in_band 0.975, moves True, steps128_est 123520) |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/README.md) | `BLOBc_k1` | 2.5e-2 | 10.9 | 7.462e-04 (heat_cp) | built; not yet run |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6/README.md) | `BLOBc_k2` | 5.0e-2 | 21.8 | 3.731e-04 (heat_cp) | built; not yet run |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6/README.md) | `BLOBc_k3` | 1.0e-1 | 43.5 | 1.865e-04 (heat_cp) | built; not yet run |

## kappa0 selection (P3_DESIGN sec. 2; the supervisor makes the final choice)
- TGV: pick TGV_k2 (kappa0 0.05): passes, in_band 1.000
- SLAB_iso: NO try passes; largest in_band SLABi_k1 (0.040) -> 64^3 only if it moves (moves = False)
- SLAB_pres: pick SLABp_k2 (kappa0 0.648): passes, in_band 1.000
- KH: pick KH_k2 (kappa0 0.003): passes, in_band 1.000
- BLOBS: pick BLOB_k1 (kappa0 0.012): passes, in_band 1.000
- BLOBS_cold: built locally (3 tries, all local checks pass); NOT deployed or run: the ORCD redeploy was denied by the permission classifier (awaiting the user)

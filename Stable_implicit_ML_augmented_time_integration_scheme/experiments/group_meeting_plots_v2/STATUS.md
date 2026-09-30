# group_meeting_plots_v2 — STATUS

Updated 2026-09-30 13:03 (ORCD).  Folders: `<case>__<run>/` = frames*/ (PNG only), animation*.mp4 (2 fps), convergence/ (PNG), json/.
Frame count per animation in parentheses.  Data: 're-run' = denser-save re-run (save_dt = t_end/60, same set-up), 'archived' = the run's own outputs.

| prio | run | folder | plan | re-run state | data used | animations (frames) | conv. PNG | state |
|---|---|---|---|---|---|---|---|---|
| 1 | KH_k2 | `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6__N128_t2.0` | archived outputs kept (41) | - | archived 41 outputs | 2d (41), 3d (41), 3d_surface_Q (41) | 6 | done |
| 1 | KH_k2 | `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6__N64_t2.0` | archived outputs kept (41) | - | archived 41 outputs | 2d (41), 3d (41), 3d_surface_Q (41) | 4 | done |
| 1 | Q1 | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3__N128_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 1 | Q1 | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 1 | Q10 | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2__N128_t1.1` | denser-save re-run | complete, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 1 | Q10 | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 1 | TGV_k2 | `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6__N128_t4.5` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_Q (61) | 5 | done |
| 1 | TGV_k2 | `TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6__N64_t4.5` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_Q (61) | 4 | done |
| 1 | baseline blast (C3) | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3__N128_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 1 | baseline blast (C3) | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 4 | done |
| 1 | baseline blast (C3) | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3__N64_t2.5` | archived outputs kept (51) | - | archived 51 outputs | 2d (51), 3d (51), 3d_surface_T (51), 3d_surface_rho (51), collapse (51) | 6 | done |
| 2 | BLOBc_k1 | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N128_t1.0` | archived outputs kept (41) | - | archived 41 outputs | 2d (41), 3d (41), 3d_surface_rho (41) | 9 | done |
| 2 | BLOBc_k1 | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N256_t0.6` | denser-save re-run | chain segment 2, 14 outputs | - | - | 9 | re-run in progress |
| 2 | BLOBc_k1 | `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N64_t1.0` | archived outputs kept (41) | - | archived 41 outputs | 2d (41), 3d (41), 3d_surface_rho (41) | 9 | done |
| 2 | G125 | `blast_g1.25_kappa0.216T3_mu1e-6_T01e-3__N128_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 2 | G125 | `blast_g1.25_kappa0.216T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 2 | K1 | `blast_g1.667_kappa0.216T1_mu1e-6_T01e-3__N128_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 2 | K1 | `blast_g1.667_kappa0.216T1_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 6 | done |
| 2 | S (no conduction) | `blast_g1.667_kappa0_mu1e-6_T01e-3__N128_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_rho (61), collapse (61) | 5 | done |
| 2 | S (no conduction) | `blast_g1.667_kappa0_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_rho (61), collapse (61) | 4 | done |
| 2 | SLABp_k2 | `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6__N128_t0.72` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_p (61) | 6 | done |
| 2 | SLABp_k2 | `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6__N64_t0.72` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_p (61) | 4 | done |
| 3 | C03 | `blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3__N64_t1.2` | denser-save re-run | prepared, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | C03m | `blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | prepared, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | C30 | `blast_g1.667_kappa2.16T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | C3_T0 | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-4__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | C3v | `blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 4 | done |
| 3 | G125_b3 | `blast_g1.25_kappa0.768T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | G140 | `blast_g1.4_kappa0.216T3_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | K0 | `blast_g1.667_kappa0.216const_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 2 | done |
| 3 | K1_30 | `blast_g1.667_kappa2.16T1_mu1e-6_T01e-3__N64_t1.2` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61), 3d_surface_rho (61), collapse (61) | 0 | done |
| 3 | P1 10k0 | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7__N64_t2.0` | denser-save re-run | prepared, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61) | 0 | done |
| 3 | P1 k0 | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7__N128_t2.0` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61) | 6 | done |
| 3 | P1 k0 | `hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7__N64_t2.0` | denser-save re-run | ok, 61 outputs | re-run 61 outputs | 2d (61), 3d (61), 3d_surface_T (61) | 4 | done |

Queue (7 jobs): 24376572 p3_BLOBc_k1_diag256 PENDING, 24376816 gmv2_BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.66 PENDING, 24376570 p3_BLOBc_k1_chain256 PENDING, 24376568 p3_BLOBc_k1_chain256 PENDING, 24376567 p3_BLOBc_k1_chain256 PENDING, 24376566 p3_BLOBc_k1_chain256 PENDING, 24376565 p3_BLOBc_k1_chain256 RUNNING

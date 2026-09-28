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
- `family_plots/{png,pdf,json}/` P3 family figures.
- Runplots (runs' `plots/`): released for P3 after the runplots regression jobs 24039712 and 24040516; produced by the
  runplots agent.

## Final status per family (coordinator rulings 2026-09-26; verdict log: spec/P3_DESIGN.md section 8)
| family | status |
|---|---|
| TGV | TGV_k2: grid test PASS, ready for E3 |
| SLAB_iso | negative result (fails the ratio band at all tries; no shock) |
| SLAB_pres | SLABp_k2 (t_end 0.72): grid test PASS, ready for E3 |
| KH | KH_k2: grid test PASS, ready for E3 |
| BLOBS | superseded by BLOBS_cold (hot blobs evaporate before the shock) |
| BLOBS_cold | BLOBc_k1: 128^3 grid test FAIL; 256^3 check (128 vs 256, t <= 0.6) also FAIL (V_cold 19/24, M_cold 18/24; cloud-mass tail not converged); no E3 hand-off |

## Family index (32^3 kappa0 scans; ratio64 at t = 0 from the numpy IC)
| family | case | lane | kappa0 | ratio64 (t=0) | first dt 32^3 (binding) | status |
|---|---|---|---|---|---|---|
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6/README.md) | `TGV_k1` | 0.025 | 23.4 | 6.339e-04 (heat_cp) | done to t = 4.50178 (ok); §2 test PASS |
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/README.md) | `TGV_k2` | 0.05 | 46.9 | 3.170e-04 (heat_cp) | done to t = 4.50132 (ok); §2 test PASS |
| TGV | [`TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6`](cases/TGV_M0.35_dT0.5_g1.667_kappa0.1T3_mu1e-6/README.md) | `TGV_k3` | 0.1 | 93.8 | 1.585e-04 (heat_cp) | done to t = 4.50061 (ok); §2 test PASS |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6/README.md) | `SLABi_k1` | 6e-5 | 17.1 | 1.221e-03 (heat_cp) | done to t = 1.00175 (ok); §2 test FAIL |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa2e-4T3_mu1e-6/README.md) | `SLABi_k2` | 2e-4 | 56.9 | 3.664e-04 (heat_cp) | done to t = 1.00938 (ok); §2 test FAIL |
| SLAB_iso | [`SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6`](cases/SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-4T3_mu1e-6/README.md) | `SLABi_k3` | 6e-4 | 170.7 | 1.221e-04 (heat_cp) | done to t = 1.00916 (ok); §2 test FAIL |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6/README.md) | `SLABp_k1` | 0.216 | 61.4 | 3.392e-04 (heat_cp) | done to t = 1.00568 (ok); §2 test PASS |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/README.md) | `SLABp_k2` | 0.648 | 184.3 | 1.131e-04 (heat_cp) | done to t = 1.00536 (ok); §2 test PASS |
| SLAB_pres | [`SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6`](cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6/README.md) | `SLABp_k3` | 1.944 | 552.9 | 3.769e-05 (heat_cp) | done to t = 1.00169 (ok); §2 test PASS |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6/README.md) | `KH_k1` | 1e-3 | 29.1 | 2.861e-04 (heat_cp) | done to t = 2.00056 (ok); §2 test PASS |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/README.md) | `KH_k2` | 3e-3 | 87.4 | 9.537e-05 (heat_cp) | done to t = 2.00039 (ok); §2 test PASS |
| KH | [`KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6`](cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa9e-3T3_mu1e-6/README.md) | `KH_k3` | 9e-3 | 262.1 | 3.179e-05 (heat_cp) | done to t = 2.00066 (ok); §2 test PASS |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6/README.md) | `BLOB_k1` | 1.2e-2 | 831.2 | 9.766e-06 (heat_cp) | done to t = 1.00029 (ok); §2 test PASS |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa3.6e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa3.6e-2T3_mu1e-6/README.md) | `BLOB_k2` | 3.6e-2 | 2493.6 | 3.255e-06 (heat_cp) | done to t = 1.00002 (ok); §2 test PASS |
| BLOBS | [`BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6/README.md) | `BLOB_k3` | 1.0e-1 | 6926.7 | 1.172e-06 (heat_cp) | done to t = 1.00005 (ok); §2 test FAIL |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/README.md) | `BLOBc_k1` | 2.5e-2 | 10.9 | 7.462e-04 (heat_cp) | done to t = 1.00018 (ok); §2 test PASS |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6/README.md) | `BLOBc_k2` | 5.0e-2 | 21.8 | 3.731e-04 (heat_cp) | done to t = 1.00024 (ok); §2 test PASS |
| BLOBS_cold | [`BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6`](cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6/README.md) | `BLOBc_k3` | 1.0e-1 | 43.5 | 1.865e-04 (heat_cp) | done to t = 1.00017 (ok); §2 test PASS |

## kappa0 selection (P3_DESIGN sec. 2; the supervisor makes the final choice)
- TGV: pick TGV_k2 (kappa0 0.05): passes, in_band 1.000
- SLAB_iso: NO try passes; largest in_band SLABi_k1 (0.040) -> 64^3 only if it moves (moves = False)
- SLAB_pres: pick SLABp_k2 (kappa0 0.648): passes, in_band 1.000
- KH: pick KH_k2 (kappa0 0.003): passes, in_band 1.000
- BLOBS: pick BLOB_k1 (kappa0 0.012): passes, in_band 1.000
- BLOBS_cold: BLOBc_k1: 128^3 grid test FAIL; 256^3 check (128 vs 256) FAIL on V_cold 19/24 and M_cold 18/24; the FAIL stands
- grid_tests: TGV_k2, KH_k2, SLABp_k2: 128^3 grid test PASS (P3 case ready for E3); coordinator accepted

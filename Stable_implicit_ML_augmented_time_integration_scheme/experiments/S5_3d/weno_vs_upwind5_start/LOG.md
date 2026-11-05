# WENO5-Z vs upwind-5 in the start region (5 Nov 2026)

Why: Sanaa, "WENO is known to destroy the order". The KH / TGV / heater start states u0 are WENO5-Z lane states; every
S5 run integrates the upwind-5 f. Stored data cover only the KH state gap (E31 references KHr_64 and KHr_64_wz, both
RK3 h/4 from the same u0, every h_RK3 to 400); nothing stored gives f_WENO vs f_UP5 along the trajectory, the TGV or
heater gap, or the RK3 one-step error with WENO5-Z near t0. Hence this job (code/wvu.py docstring = the design).

- Cases KHr_64, TGVL_64, H1_64, Q1a_64 (the hot bump starts from an analytic rest state: f_UP5(u0) = f_WZ(u0) to 3e-18,
  stored REF__HOT_64 recon_info; not a WENO state, left out).
- Per (case, reconstruction): RK3 at h_RK3, c = 0..100, u and f saved every h_RK3; local error of one RK3 step vs
  8 steps at h/8 at every c. Then each f on the other trajectory. Report md/WVU.md with STOP-type consistency checks
  (u_W(0) = u_U(0); f mismatch at u0 = the stored E31 value 8.8e-2 / 3.6e-2 / 0.175 / 0.174; WENO context f(u0) =
  stored lane f; UP5 c 0 local error vs the audit's 8.34e-9 / 4.79e-9).
- One GPU job, 8 parallel processes on one L40S, limit 1 h.

## D1. Deploy, dry run, submission
- Commit 6bdc6940 deployed (safe wrapper only) to ~/s5_trees/6bdc6940: DEPLOY OK 378 files. Dry run rc 0 (7 sha gates,
  21 main-chain modules, k_comp + e6 gates, stored references present, import walk PASS, test_wvu 3/3).
- squeue: one GPU job of ours (ol2_3d 28025536). SUBMITTED job 28026140 (wvu_3d, one L40S, --exclude=node3006, 1 h).
  Output ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/weno_vs_upwind5_start/run_wvu1
  (md/WVU.md); states in ~/orcd/scratch/wvu_run_wvu1.

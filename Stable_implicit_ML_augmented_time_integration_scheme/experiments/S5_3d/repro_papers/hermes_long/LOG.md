# HERMES truth cases run to the papers' end times: LOG

Spec: `experiments/spec/REPRO_3D_HERMES_truth_long_spec.md` v1 (16 Nov 15:14), sha256 50d0207c78c30a6b...
Code: `experiments/S5_3d/repro_papers/hermes_long/` (new files only; branch repro-papers-20261115).

## Conflict found and Sanaa's rulings (16 Nov)
- **Conflict (reported to main before any code):** spec 1.1 names the truth `case.json` + `numerical_setup.json`
  (JAX-Fluids RK3 / WENO5-Z / HLLC), but the stored truth (truth_small 28861221, grid_study / truth_run, commit
  4a180575) used ARK3 (ARS(3,4,3)) with the heat part implicit via GMRES (S5_SOLVE_TOL 1e-12), LINEAR UPWIND-5
  (run_info: setup_original WENO5-Z, flag UPWIND5), the smooth Rusanov flux with d frozen (TGV 0.09821241365715326,
  KH 0.13150288086955494) and a fixed nested dt schedule (64^3 dt_win TGV 4.250e-3, KH 2.906e-3). Rule 2
  (round-off equality) is only possible with that operator; the JAX-Fluids numerics would also be heat-CFL bound
  (~2e-5 at 256^3: ~450k TGV / ~840k KH steps).
- **Ruling 1:** run OUR HERMES operator (the truth's), not the numerical_setup.json numerics.
- **Ruling 2:** end times TGV t* = 20 (t = 9.0946), KH t = 5 (parameters HL_TGV_TSTAR_END, HL_KH_T_END).
- **Ruling 3:** no round-off truth to match: rule 2 is INFORMATION only (overlap with the stored truth scalars).
  The schedule is free: constant dt per grid, dt = dt_out / ceil(dt_out / dt_win(N)) <= the truth window dt, so
  every output (0.01 grid; spectra, plane, snapshot times) is hit exactly from t = 0.
- **Ruling 4:** time reference = the same grid at dt/4 (HT4, HK4 at 128^3) instead of the spec's CFL 0.25 runs;
  space reference = the 256^3 run.
- **Ruling 5 (scope):** save the union of everything saved in the 15-16 Nov repro campaigns and the truth
  convergence campaign, plus spec 4; NO paper comparison in post (our own numbers only), keep grid / time
  convergence and the stored-truth overlap (information).

## Rule 1
`case.json` and `numerical_setup.json` are NOT edited at all: grid_study.build writes them from the P3 setup exactly
as for the truth (the end time is a driver parameter; JAX-Fluids' end_time / save_dt are not read by grid_study).
Each run's run_info.json records `truth_build_info.case_file_sha256` / `numerical_setup_sha256`; the smoke test
checks them against the truth runs' run_info.json (TGV_N64_dtx1).

## Plan
| run | case | N | dt rule | dt | dt / truth window dt | steps |
|---|---|---|---|---|---|---|
| HT1 | TGV | 256 | dt_out/5 | 9.0946e-4 | 0.856 | 10000 |
| HT2 | TGV | 128 | dt_out/3 | 1.5158e-3 | 0.713 | 6000 |
| HT3 | TGV | 64 | dt_out/2 | 2.2736e-3 | 0.535 | 4000 |
| HT4 | TGV | 128 | (dt_out/3)/4 | 3.7894e-4 | 0.178 | 24000 |
| HK1 | KH | 256 | dt_out/14 | 7.1429e-4 | 0.983 | 7000 |
| HK2 | KH | 128 | dt_out/7 | 1.4286e-3 | 0.983 | 3500 |
| HK3 | KH | 64 | dt_out/4 | 2.5000e-3 | 0.860 | 2000 |
| HK4 | KH | 128 | (dt_out/7)/4 | 3.5714e-4 | 0.246 | 14000 |
dt_out = 0.01 L/V0 = 4.5473e-3 (TGV), 0.01 (KH). (Exact values in each run's run_info.json "plan".)

## Saved (union; spec 4 + 15-16 Nov repro + truth convergence campaign)
- Our files: `HTGV_<run>_scalars.csv` (paper units + `_dim` raw + truth-convention `*_c2_dim`), `_spectra.csv`
  (+ E_T; velocity spectra / V0^2 and `_dim`), `_planes.npz` (HT1, HT2), `_snap64.npz` (rho, u, v, w, p, T; raw);
  `HKH_<run>_scalars.csv`, `_spectra.csv`, `_spectra_transverse.csv` (t = 2.37, 5), `_sf.csv` (HK1, HK2),
  `_fields.npz` (rho, T faces; rho, T, v, |omega| mid-planes), `_snap64.npz`; `_truth_compare.csv` (rule 2 info).
- The truth campaign's own recorders, imported unchanged (sha-checked): rec_steps Tier 1/2 EVERY step ->
  `steps.npz`; grid_study scalars -> `truth_scalars.json` and grid_study spectra + rec_fields Tier 3 ->
  `truth_spectra.npz` at the truth samples (every dt* = 0.1 TGV, dt = 0.05 KH: 201 / 101 samples);
  `tier3_static.npz`, `solves.json` (GMRES iterations per shifted solve), `manifest.json` (truth_manifest).
- Every run: case.json, numerical_setup.json, run_info.json (commits, shas, plan, env), DONE.json (or FAILED.json
  + `_scalars_partial.csv` on a guard stop: the spec-2 KH stability rule).

## Deviations
1. Numerics = the truth operator, not the numerical_setup.json text (ruling 1).
2. Time-step check = dt/4 at 128^3, not CFL 0.25 (ruling 4).
3. Rule 2 information only; compared quantities interpolated (constant dt vs the truth's nested schedule).
4. No Tier 4 full 3-D states (the truth saved full states and 64^3 / 128^3 restrictions): spec 1.5 allows only the
   64^3 block averages, which are saved at every snapshot time.
5. Truth-recorder sample cadence: every dt* = 0.1 (TGV) / dt = 0.05 (KH); the truth used ~150 samples per
   (shorter) run. Its every-step Tier 1/2 stream is kept every step.
6. The truth's post-run CSVs (params_*, predictions_*, k_resolved_*) are products of truth_predictions run on the
   saved steps.npz / truth_spectra.npz; not regenerated in the job (can be run on the delivered files).
7. Job A asks for 2 H200 (two 256^3 runs, one per GPU) instead of truth_big's 3.
8. Snapshots in raw units (TGV paper units: divide u, v, w by V0; noted in the file).

## Entries (newest last)

# MANIFEST — S-after (TO_LANE_025 section 4: the card profile and the fits on the records after a fire)

Folder: `experiments/S5_3d/hermes_j4_20261130/`. New files only: `j4_af.py`, `j4_af.slurm`, `test_j4_af.py`, this file. No existing file is edited (`j4_prof.py` is used as cleared; the profile line of `j4_sc.slurm` stays, unused).
Job script: `j4_af.slurm`. Output: `$NIGHT/af` only.
Read in place, never written: `$NIGHT/sx/sx3/<case>_N<n>/step*.npz` and `records.csv` (the six rung folders; the `_smoke` folders are not read), `$NIGHT/j4a/cf/W/A-L1.npz`, `$NIGHT/j4a/cf/W/LIN5.npz`, `$NIGHT/lin/lin_W.npz`.

| Item of TO_LANE_025 section 4 | File : function | Notes |
|---|---|---|
| Step 1: the card profile, its failure does not stop step 2 | `j4_af.slurm` (line `timeout -k 15 600 … j4_prof.py … \|\| echo`) | `j4_prof.py` as cleared → `done/prof_card.json`. A separate process; jax is used only there |
| Step 2: task AF on the job's CPUs | `j4_af.slurm` → `j4_af.py:main` | numpy only; 12 worker processes over the files, one BLAS thread each |
| Records: every `step*.npz` of the six S-X3 folders, read with `j4_sx.load_after_fire` | `j4_af.py:list_files`, `do_file` | `j4_sx.load_after_fire` exists and is used as it is: per file the fire pass (j = 0), one pass after (j = 1), two passes after (j = 2), with u_j, d_tight_j, d_(k−1), D_(k−1), e_j |
| Target e_j = u* − u_j − d_tight_j | `j4_sx.load_after_fire` (field `e`) | the README's definition |
| Inputs over max\|d_k\| per field | `j4_af.py:do_file` | d_k = d_tight_j (as S-record formed `r_lin`), d_(k−1) = the deployed update of the previous pass, D_(k−1) = the update applied there (d + c). Channels 0–4, 5–9, 10–14 of j4_cf's superset |
| AF-0: J4a's `A-L1` and `LIN5` applied as they are | `j4_af.py:load_af0`, `r_of` | c = σ max\|d_k\| (W x) with x = d_k, d_(k−1); also the ladder's fit a (rows `AF-0_ladder_fit_a`) |
| AF-1 (d_k, d_(k−1)), AF-2 (d_k, D_(k−1)), AF-3 (all three): offsets 0, ±1; fitted on j = 1, on j = 2, on j = 1 and 2 | `j4_af.py:FITS`, `FIT_SETS`, `task_of` | 70, 70, 105 features per field; names `AF-1_j1`, `AF-1_j2`, `AF-1_j12`, … |
| AF-4: as AF-3 on the 19 offsets of `LIN5`, j = 1 and 2 | same | 285 features per field; name `AF-4_j12` |
| Recipe of `j4_cf` | `j4_af.py:fit` (the accumulation of `j4_cf.fit_chunk` for the `max` scaling), `j4_cf.feats`, `j4_cf.a_cols`, `j4_cf.solve` | 20,000 seeded points per record, weight 1/‖e‖_S², output scale max\|d_k\|, normal equations per field, condition number in `af_fits.csv`, SVD above 1e10 (`svd` column); σ = rms of e / max\|d_k\| per field over the fit records, stored with W |
| Score: r per record on the rung left out (6 folds) and on the case left out (2 folds) | `j4_af.py:folds`, `run_fits`, `r_of` (`j4_cf.gram_full`, `j4_cf.quad_res`: the full-field Gram) | every record is scored once per fold type by the fit that did not see its rung / its case; the fit on every record ("none (in sample)") is given beside them |
| Per pass label: n, median, quartiles, share r ≥ 1, mean saving ln(1/r)/ln(1/q̂), ρ against AF-0 with the bootstrap interval | `j4_af.py:stats`, `saving`, `tables`; `j4_common.boot_median` | ρ against J4a's `A-L1` (`rho_AL1_*`) and against J4a's `LIN5` (`rho_LIN5_*`), per record, median and 95 % interval. Rows for all records, per case and per rung (`scope`) |
| Check, gating | `j4_af.py:check`, `main` | the ladder's W (fit a) applied by S-record's own route (`t1_geom.apply_full` on `t1_geom.feat_fields`) against `r_lin` of every row of the six `records.csv`: \|r − r_lin\| ≤ 1e-6 × max(1, r_lin), rows and file records one to one, labels equal. If not: `report/af_check.csv`, `done/af_check_FAILED.json`, exit 5, no fit and no table. A second test follows: the full-field quadratic form against the direct application, 1e-6 |
| Limits stated in the report | `j4_af.py:LIMITS` → `report/af_info.json` | 88 and 18 records; `KHr_64` N = 215 has two attempts; float32 updates; no held-out case; the seed rule of the fit points |
| Output | `j4_af.py:main`, `save_w` | `report/af_table.csv`, `report/af_records.csv` (one row per record, fit and fold type), `report/af_fits.csv` (one row per fit and fold: training counts, condition number, SVD, W file), `report/af_check.csv`, `report/af_info.json`, `W/<fit>.npz` for every fit and every fold (j4_cf's format plus the input channels), `done/DONE` |
| Job | `j4_af.slurm` | `mit_normal_gpu`, one L40S, 16 CPUs, 64 GB, 30 minutes, `--no-requeue`, the 14-node exclude list, `RCS_NO_POOL=1` and `trace_pool.py --fail`, tree check (`HN_TREE` against `COMMIT.txt`), STOP if the S-X3 folder or a W file is missing, unit tests first (`test_j4_af.py`, `test_j4_prof.py`) |

## Limits and assumptions

1. The check compares numbers S-record formed from float64 fields with numbers rebuilt from files that hold float32 updates. On the synthetic set (grid 12³, float64 truth stored as float32) the deviation is 1.6e-8, so 1e-6 is expected to hold; it has not been tried on the real files. If it fails, the job stops as ordered and `af_check.csv` gives every deviation.
2. The tolerance is read as 1e-6 × max(1, r_lin): absolute below r = 1, relative above (r is about 4 one pass after a fire).
3. The fit points of a record are drawn with `default_rng([20261124, index])`, index = position of the record in the sorted list (3 × file index + j): j4_cf's rule with this list's own index, because these records have no lin_fit index.
4. AF-0 is not a fit, so it has no fold: each record once (`leave` = "none (no fit)").
5. The job script does not run the staged-inputs sha check of the solver jobs: nothing staged is read (no pricing, no solver run).
6. `--no-requeue` is written explicitly so that the scheduler does not requeue the job by itself.
7. `j4_af.py` imports `j4_sx` (for `load_after_fire`), which imports `hn_inloop` and the job modules at import; no jax and no solver run follow from it.

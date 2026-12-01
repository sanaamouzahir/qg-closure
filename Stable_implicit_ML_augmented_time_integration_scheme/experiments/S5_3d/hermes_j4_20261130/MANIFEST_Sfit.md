# MANIFEST — S-fit (TO_LANE_057 §3, TO_LANE_058 §3–4) — PRELIMINARY (built without ORCD)

New files only. No existing file is edited.

| File | What |
|---|---|
| `j4_sf_entry.py` | Child entry. Extends `j4_sc.STENCILS` (+R-1, C-2) and `j4_sc5.STENCILS5` / `NB` / `SHA` (+C-1) in memory, then calls the children's own `main()`. Guards: C-2 sha256 == `C2_SHA`; R-1 sha256 == the one in `NIGHT/sfit/done/r1_fit.json`; C-1 through `j4_sc5.load_stencil5` against `C1_SHA`. Exit 2 on another file. |
| `j4_sf.py` | Driver. Steps: `fit`, `offline`, `check1`, `time`, `all`, `tables`, `plan`. |
| `j4_sf.slurm` | Copy of `j4_ss.slurm`, adapted. 1 L40S, 4 h, requeue, the 14-node exclude list. Checks the tree, A-L1 (084780b8…), and C-1 / C-2 against the pinned constants. Checks the inputs. Refuses to write into a folder it reads. Contains no MAIN, D, POOLR, SCR, LAD or IL2_GUARD. |
| `test_j4_sf.py` | 7 laptop tests (see TESTS). |

## Order inside the job
1. **fit** (CPU, numpy)
   - Universe: CF2's sources (`af/cf2/report/cf2_info.json`) + D1's `d1/prep/{first,later}/{KHk0p048_64,TGVk0p4_64}`. The D1 cases are read as FIT through `d1_score.with_roles`.
   - Seed index: `d1/index/merged`.
   - Held-out guard, gating: no H case, no V step, no prep split other than 'fit'. The H cases must be present in the universe.
   - Counts, gating: must equal EXPECTED (2,505 + 181 + 126 + 193 + 127 = 3,132).
   - Reproduction, gating, done before R-1 is fitted: `j4_cf.fit_all` with A-L1's own list. Must give max|W1 − W1(J4a)| / max|W1(J4a)| ≤ 1e-12 and the same n as J4a.
   - Then R-1 → `W/R-1.npz` (`save_fits` format). Its sha256 goes into `done/r1_fit.json`.
2. **offline** (record only)
   - Applies to A-L1, R-1, C-1, C-2, C-3 and C-5.
   - Scored on every V/H record with CF2's path (`score_all`, channels 10–14 skipped). The per-field r is appended (`j4_cf._out` extended in-process).
   - A10 rows vs A-L1, plus per-field medians.
   - sx3 records through `j4_af`'s reader and check. The C-5 weight set there = the rung's stored-record tercile, or "not computed".
   - Cross-checks (recorded): A-L1 vs J4a's `rec/A-L1.csv`; C-x vs CF2's `rec/`; A-L1 sx3 vs S-after's `af_records.csv`.
3. **check1** (jax CPU, gating): the child maps == `apply_direct` on 9 stored records, to 1e-12.
4. **Smoke**
   - S-cheap's two identity pairs.
   - F1/F2/F3 run 3 steps on KHr_64 N 203.
   - C-1 fires: the nd/w checks of S-c5's check 2.
   - Then timing (R-1, C-2 roll form; C-1 S-map; N2) and the price check.
5. **Runs:** 60. F1 R-1 on 28 rungs; F2 C-1 and F3 C-2 on 16 rungs (14 KH + TGVk0p252_64 N 156, 165). ALT, gate 0.4, exit rule ON.
6. **Tables** `report/sf_table.csv`
   - Rows per rung: HERM, AA1 (j2r2), C2 (sc), K1, K2 (sc5) read; then F1–F3.
   - Columns: C/HERM, C/AA1, C/C2, each with its ε ratio; steps redone in pieces; rejected by number of fires; fires/step; median of the largest rate after a fire; the `j4_ss.stop_stats` columns.
   - Also `sf_fire_counts.csv` and `sf_status.json`.

## ORCD constants still OPEN (`j4_sf.orcd_open()`; `all` exits 2 while any is open)
- `j4_sf_entry.C2_SHA`: None. The sha256 of `$NIGHT/af/cf2/W/C-2.npz` has not been read.
- `j4_sf_entry.C1_SHA = c5e4cd96…`: from the laptop copy. **To confirm on ORCD.**
- `j4_sf.D1_PREP_RUN = d1/prep/{it}/{case}` and `D1_MERGED_INDEX = d1/index/merged`: taken from D1's json files and from `d1_job.py`. Not listed on ORCD.
- `j4_sf.REF_PATHS`: j2r2, sc, sc5 tables, cf2_info, af_records, sx/sx3. Taken from code defaults. Not listed on ORCD.

## Size and runtime — ESTIMATE, NOT MEASURED
| Item | Estimate |
|---|---|
| fit | 2 passes over ~2.5k / 3.1k records, 14 workers: ~15 min |
| offline | 1 score pass over the V/H records + sx3: ~30 min |
| smoke + timing | ~20 min |
| 60 runs | ~1.25–1.5 h (S-stop's 84 were estimated at 1.5–2 h) |
| Total | ~2.5–3 h of the 4 h, with requeue |
| Output | csv/json plus one W file (~3 KB). score_parts json < 50 MB |

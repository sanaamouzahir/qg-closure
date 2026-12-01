# MANIFEST — S-after + CF2 (TO_LANE_028 section 3: the best cheap stencil, a third step of the S-after job)

Folder: `experiments/S5_3d/hermes_j4_20261130/`. New files only: `j4_cf2.py`, `test_j4_cf2.py`, `j4_afcf2.slurm`, this file. No existing file is edited: `j4_af.slurm` (S-after as cleared on 84a14225) stays as it is, so the cleared job can still go in unchanged.
Job script: `j4_afcf2.slurm` = `j4_af.slurm` + step 3 + `--time=01:00:00` + one done marker per step. Output: `$NIGHT/af` only (CF2 in `$NIGHT/af/cf2`).
Read in place, never written: J4a's records (Test 2 `run_2` = first gate-open, `$NIGHT/j1/later`, `$NIGHT/j4a/later8` = later), arm A `data_r0/record_index.csv` (seed index of the fit points), `$NIGHT/j4a/cf/{W,rec,fit_info.json}`, `$NIGHT/j4a/score/rec/B_s0.csv`, `$NIGHT/j4a/taskp/taskp.csv`; for steps 1–2 the same as `j4_af.slurm`.

| Item of TO_LANE_028 section 3 | File : function | Notes |
|---|---|---|
| Same records, sets V and H, scoring, verdict rule as J4a's closed forms, k-bins | `j4_cf2.py:run` → `j4_cf.fit_all`, `j4_cf.score_all` / `score_chunk`, `j4_cf.rec_rows`, `j4_common.cell_rows` | imported as they are; universe = `j4_data.load` of the same sources as `j4a.sources` (`j4_cf2.sources`, the same rule) |
| Feature set A-L1 (d_k, d_(k−1), offsets 0, ±1; 70 per field) | `j4_cf2.AL1` = `j4_cf.cols(range(10), offs_of((1,)))` | J4a's A-L1 columns |
| C-1 S-norm scaling (as S-L3) | task `C-1`: `a_in = s_out = "S"` | `j4_cf.scales` |
| C-2 L_log by reweighting (as L-L3) | task `C-2`: `j4_cf.irls(..., "log")` from `C-0` (A-L1 refitted here) | per-record Grams at fit_chunk's own 20,000 points (`keep_chunk`), the A-L1 block; with the `max` scaling the state is L-L3's |
| C-3 S-norm and L_log | task `C-3`: irls from `C-1` | input factor folded into the Gram (G = a S a, Xe = a Xe), output scale per field as `s` of `irls` |
| C-4 three stencils by acoustic-CFL tercile (I-G4's edges) | task `C-4`: `binf` = `j4_cf.tasks(...)["I-G4"]["binf"]` | the edges recomputed by j4_cf's own code; compared with J4a's `fit_info.json` (`cf2_check.json: I-G4_edges`) |
| C-5 C-4 with S-norm and L_log | `C-5ls` (S-norm, normal equations per tercile) → `C-5` (irls per tercile) | `C-5ls` scored and reported too |
| C-6 fitted on k = 2 only; on k ≥ 3 only; each scored on its own k-bin and on the other | tasks `C-6k2`, `C-6k3` | both scored on every V/H record; the k-bin rows (k=2, k=3, k≥4) give own and other |
| C-7 with d_(k−2) (as I-L5: later records with a partner), plain and with S-norm + L_log | `C-7a`; `C-7bls` → `C-7b` | 105 features; fitted and scored only on later records with a k − 1 partner (`only`) |
| ρ against LIN5, A-L1, B seed 0 per record | `j4_cf2.report_rows` | LIN5 and A-L1 = J4a's W files re-scored here; B_s0 = `j4a/score/rec/B_s0.csv`. Each task's A10 rows appear three times, column `reference` |
| A10 columns, H pooled and per held-out case, both bands, both iterations, per k-bin | `j4_common.cell_rows` → `report/cf2_results.csv` (`RESULT_COLS`) | V rows too (per FIT case and pooled) |
| No held-out record in any fit | `j4_cf2.check_fit_sets` (gating) | every fit filter is `j4_cf._fit()` (set `fit`, FIT cases) and-ed with the task's change |
| Output `$NIGHT/af/cf2/` | `j4_cf2.py` | `W/`, `fit_info.json`, `rec/<task>.csv`, `score_parts/`, `report/cf2_results.csv`, `report/cf2_info.json`, `report/cf2_check.json`, `done/DONE` |
| Third step, time limit 1 h | `j4_afcf2.slurm` | 16 CPUs, 64 GB, one L40S, `--no-requeue`; CF2 with 14 workers |

## Checks (gating: exit 5, `done/cf2_check_FAILED.json`, no table)
1. No record with set ≠ `fit` or a case outside FIT5 in any fit.
2. J4a's `LIN5` and `A-L1` W files re-scored here reproduce `j4a/cf/rec/{LIN5,A-L1}.csv` r on every V and H record to 1e-8 (the csv holds 10 digits), same record count.
3. The kept per-record Grams (the L_log input) give C-0's normal-equation W to 1e-6 relative (proves the same sampled points as `fit_chunk`).
Reported only: max |W(C-0) − W(J4a A-L1)| relative; I-G4 edges here against J4a's.

## Speed
Channels 10–14 (u − u_s) are used by no CF2 task. The scoring Gram skips them (`j4_cf._groups` filtered in this process and its forked workers, restored after). The blocks of the other channels are computed by `j4_cf.gram_full` unchanged; check 2 shows the result is J4a's to the digit. Expected cost from J4a's logs (fit pass 3,191 CPU-s; score ≈ 16,500 CPU-s for 15/20 channels): fit ≈ 4 min, score ≈ 10–15 min at 14 workers.

## Limits and assumptions
1. Price column: C-0 … C-6 carry A-L1's task-P price (same 70-feature map; the per-record scalars and the tercile choice are not timed). C-7 (105 features) is not timed. See FROM_LANE_030 on what task P's prices mean.
2. L_log as L-L3: r of a record in the reweighting is on its 20,000 sampled points (j4_cf.irls); the scores are on the full field.
3. If S-after (84a14225) runs first, this job skips steps 1 and 2 by their done markers and runs only step 3.
4. ρ against B_s0 uses the csv as it stands when the job reads it (sha256 logged).

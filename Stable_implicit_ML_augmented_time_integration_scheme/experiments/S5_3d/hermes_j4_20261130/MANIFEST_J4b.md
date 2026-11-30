# MANIFEST — J4b (TO_LANE_012 A6, the J4b column; TO_LANE_013; TO_LANE_014)

Folder: `experiments/S5_3d/hermes_j4_20261130/` (new files only; J4a's modules are shared). Job script `j4b.slurm` → driver `j4b.py`.
Output: `$NIGHT/j4b` (`SMOKE_ONLY=1` → `$NIGHT/j4b_smoke`). Reads only: `j1/` (later records, T1 / T2 checkpoints), `j1b/` (T1 seed 0), `j4a/` (cf/, later8/, score/, taskp/), `lin/`, Test 2's run_2.

| Item | File : function |
|---|---|
| L-T4 (N2 alone, L_E, four old FIT cases, first gate-open, cosine over 20,000, resumed from a COPY of j1's T2 seed 0 state; step 0 if absent) | `j4_model.py:TRAININGS["L-T4"]`, `N2OLD`; copy `j4b.py:copy_states`; resume of hn_train's state `j4_train.py:main` (`fmt != "j4"` branch) |
| checkpoints at 5,000 / 10,000 / 15,000 / 20,000 (new files) | `j4_train.py:main` (`cfg["ckpts"]` → `nets/<name>@<step>`), plus `params_step<N>.pkl` at every validation (TO_LANE_013 ruling 1) |
| L-T1, L-T2, L-T3 (tier 1), L-T5, L-T6 (tier 2): B with another loss / δ | `j4_model.py:TRAININGS`, `loss_of` |
| L-T7 (TO_LANE_014 change 5): N2 alone, L_E, records / cases / schedule of A-T0; pair = A-T0 of J4a | `j4_model.py:TRAININGS["L-T7"]`; reference read from `j4a/score/rec/A-T0.csv` (`j4_tables.py:train_rows`, `ref_dir`) |
| seed-1 pair (tier 2) | `TRAININGS["L-T4s1E"]`, `["L-T4s1log"]` |
| L-T4 starts at once; the rows that need J4a's files wait for them | `j4b.py:run` (`ready`, `lin_ready`), `j4_drv.py:run_queue` (`ready`) |
| scoring: L-T4 at the four steps, T1 seed 0 at step 1,000 and at its end, T2 seed 0 at 1,000, seed-1 pair | `j4b.py:pairs`, `score_new` → `j4_score.py` (`--net`, `--state`) |
| V of the four old cases + H for L-T4 and its pairs | `j4b.py:report` (`OLD4`), `j4_common.py:cell_rows` (`cases`) |
| T1 seed 0 at 5,000 / 10,000 / 15,000: log numbers only, flagged PENDING SANAA RULING | `j4b.py:report` (`PENDING`), `j4_tables.py:rows_log` |
| TO_LANE_014 change 2: T1 seed 0 at its end by `k_bin`, median ‖c‖_S/‖e‖_S by `k_bin` | rows `T1_s0@end` of `report/j4b_results.csv`: columns `k_bin`, `c_over_e_median` (`j4_score.py`, `cell_rows`) |
| TO_LANE_014 change 6: L-T4 against T1 by `k_bin`, verdict read on k = 2 only, said in the report | `j4b.py:report` (`K2` note in `verdict_note`: "THE VERDICT ROW" / "NOT the verdict row") |
| "no conclusion from one seed" (ρ median in [1/1.3, 1.3]) | `j4b.py:report` |
| references of L-T1 … L-T6 = B seed 0 of J4a | `j4_tables.py:train_rows` (`ref_dir = j4a/score/rec`); ρ empty and said so until it exists |
| smoke stage (F1 first on L-T4 and L-T1, 20 steps + validation of every training, F2 / F3 / F4, M2 / M3), SMOKE_ONLY | `j4b.py:smoke`, `j4_drv.py`, `j4a.py:smoke_results` |
| tiers / 4d | `j4_drv.py:together`, `run_queue` |
| requeue | `j4b.slurm`, `j4_train.py` signal checkpoint |

Trainings of J4b: 9 processes (L-T4, L-T1, L-T2, L-T3, L-T7; L-T5, L-T6, L-T4s1E, L-T4s1log).

## Deviations and limits

1. "CPU of J4b: score …" is done by `j4_score.py` on the card (seconds per network), not on the CPUs.
2. T1 seed 0 "at its end" = the kept network of J1′ (`j1b/train/nets/T1_s0`, best step 20,000), read through its hn_train manifest.
3. T2 seed 0 at step 1,000 is also scored (the start of L-T4), against T1 seed 0 at step 1,000.
4. The rows on B and L-T7 wait for J4a's LIN5 file / TGVk0p8_64 later records (polled every 10 s; `j4_drv.py:run_queue`, `idle_limit_s`). If nothing runs and they are still missing after 12 h in total (`--wait-h`; the clock `done/waiting_since.txt` survives a requeue), those rows are named "not started", no DONE is written and the job ends rc 9.
5. The stand-in W of the smoke stage (lin_fit's fit b) is used only when J4a's LIN5 does not exist yet; it is never used by a real training.

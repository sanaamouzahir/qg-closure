# MANIFEST — J4a (TO_LANE_012 Part A; TO_LANE_013 rulings)

Folder: `experiments/S5_3d/hermes_j4_20261130/` (all files new). Existing code is imported, never edited:
`hermes_night_20261129` (hn_common, hn_data, hn_nets, hn_train, lin_fit, hn_inloop), `test2_net_first_gate_20261125`
(t2_core, t2_prep), `test1_geometry_20261124/t1_geom.py`, `v2_trainer_20261122`, `ml3d/g7/models.py`.

Job script: `j4a.slurm` → driver `j4a.py`. Output: `$NIGHT/j4a` (or `$NIGHT/$J4_SUB`; `SMOKE_ONLY=1` → `$NIGHT/j4a_smoke`).

## Rules of A1–A3

| Rule | File : function | Notes |
|---|---|---|
| A1 jobs, `--time=04:00:00`, requeue at 3 h 50 min | `j4a.slurm` (`--signal=B:USR1@600`, `stop_requeue`), `j4_train.py:_on_term` + the `STOP` branch of the loop | every training writes `state.pkl` at its current step on the signal and exits 0; the script requeues until `done/DONE` |
| A1 short training (4,000 steps, cosine 2e-3 → 2e-5 over 4,000, validation + checkpoint every 500) | `j4_model.py:BASE`, `j4_train.py:lr_at`, `main` | |
| A1 no 6 h cap | `j4_train.py:main` loop `while step < steps` | no wall test anywhere |
| TO_LANE_013 ruling 1: parameters kept at every validation step | `j4_train.py:main` → `<name>/params_step<N>.pkl` | new file per step, never overwritten |
| A1 tiers | `j4_model.py:TRAININGS[...]["tier"]`, `of_job`; `j4_drv.py:run_queue`; `j4a.py:run` (`on_tier`, `tick`, `report`) | tier 1 scored and `report/j4a_results.csv` written as soon as tier 1 ended; later tiers added to the same csv |
| A1 smoke stage, exit on failure | `j4a.py:smoke` (rc 4), `j4_drv.py:f1`, `smoke_trainings`, `f4`, `m2` | smoke-only mode: `j4a.py:run` (`--smoke-only`) + `smoke_results` → `<sub>/smoke/results/` |
| A1 storage | csv, logs, networks, `later8/` (TGVk0p8_64 records) | no state dumps |
| F1 | `j4_train.py:main` (`--profile`), `j4_drv.py:f1` → `report/f1_shares.csv`, `.json` | parts: read, host, to_device, stencil, fwd_bwd, optimiser, logging; FIRST stage of the job |
| F2 | `j4_shm.py:build`, `j4_data.py:ShmStore`, `j4a.py:ensure_shm` | records of the FIT cases in `/dev/shm` (x19 float32 exact copy, t float32); size report + memory check first (`mem_available`); built whenever it fits (F3 lives in it); `f2_needed_by_rule` (`j4_drv.py:f2_needed`) records the 30 % rule |
| F3 | `j4_shm.py:wx`, `ShmStore.wx`, `j4_model.py:Batcher.host`, `correction` (`bt["wx"]`) | stored W x of LIN5 for frozen-W rows with the standard scaling; A-T4 (W trained), A-T5, S-T1..3 evaluate their stencil in the step |
| F4 | `j4_drv.py:f4` | 20 step losses of B, relative 1e-5, plain vs F2 vs F2+F3; a failing one is not used and the smoke record says so |
| M1 | `j4a.slurm` (`XLA_PYTHON_CLIENT_PREALLOCATE=false`) | |
| M2 | `j4_train.py:main` (`--bench`), `j4_drv.py:m2` → `report/m2_m3.json` | peak memory of every training (its 20-step smoke); total steps/s with 1, 2, 4, 8, 12, 16 processes, 60 s each |
| M3 | `j4_drv.py:m2` (`processes`), `run_queue` | largest total steps/s with n × peak × 1.2 ≤ 0.92 × card; no cap of 9 |
| M4 | `j4_drv.py:mps_start`, `mps_stop`; `j4a.slurm:cleanup` | detected on the compute node; used only if a jax probe runs under it; recorded in `done/m4_<segment>.json` |
| M5 | not built (allowed, not required) | |
| M6 | `j4a.py:smoke`, `run` | F1, each M2 count and task P run with nothing else on the card |
| M7 | `j4_cf.py` (`--workers`), `j4a.py:run` | fits: all CPUs but one; scoring during the trainings: `max(2, CPUs − processes − 1)` workers; the card is not used by the closed forms |

## A4 — data, baseline, first steps

| Item | File : function |
|---|---|
| roles FIT5 / V / H / sealed | `j4_common.py:FIT5, HSET, is_sealed, set_of`; `j4_data.py:load` (sealed prep files never opened) |
| LIN5 (190 features, 20,000 points, seed 20261124, weight 1/‖e‖²) | `j4_cf.py:tasks` ("LIN5"), `fit_chunk`, `solve`; point draw `j4_data.py:seed_index` |
| B | `j4_model.py:BASE`, `correction`, `loss_of`, `init_n2`; `j4_train.py` |
| step 1 identity | `j4_cf.py:identity` (rc 6); references `IDENT` = 0.0632 / 0.0939 |
| step 2 TGVk0p8_64 records | `j4a.py:prep8` → `j4_prep8.py:main` (size report, > 20 GB rc 7) → `t2_prep.py case` (unchanged) |
| step 3 LIN5 next to the four-case fit | `j4_cf.py:fit` (tasks "LIN5", "LIN4b"); `j4a.py:report` → `report/lin5_vs_lin4.csv` |
| step 4 task P | `j4_taskp.py:timing`, `price` |
| F1 file gate before the trainings | `j4a.py:run` (polls `done/f1_reported.ok` every 60 s) |

## A5 — closed-form tasks (`j4_cf.py`)

All tasks are rows of `tasks()`; fits in `fit_all` / `fit_chunk`; scoring in `score_all` / `score_chunk` (`gram_full`, `quad_res`); condition numbers and the SVD rule in `solve`.

| Task | Where |
|---|---|
| I-L1, I-L2, I-L3 | `tasks`: `cols(D_CH…)`, `L5COLS`, `cols(range(15), OFF19)` |
| I-L4 (950) | `tasks` (`prod=True`), product Gram in `fit_chunk`, applied by `apply_direct` |
| I-L5 | `tasks` (`only=has`), `j4_data.py:partners`, d_(k−2) in `_fields`; counts in `tasks.json:il5` |
| I-G1 … I-G5 | `tasks` (`binf`, `nb`), `_g1`, `_tercile`; one W per bin (`keys_of`) |
| piece flag / log2(Δt/Δt_s) counts | `save_fits` → `fit_info.json:_records` |
| A-L0 … A-L5 | `tasks` (`offs_of`) |
| A-L6 | `tasks` (`cols_f`) |
| A-F, A-AA | `tasks` (`direct`), `score_chunk` |
| S-L1 … S-L4 | `tasks` (`a_in`, `s_out`), `scales`, `a_cols`; σ refit in `fit_all` (`ss / nc`) |
| L-L1, L-L2 | `tasks` (`wt`), `fit_chunk` |
| L-L3, L-L4 | `irls` (L logged every iteration, step halved if L rises) |
| D-L1 … D-L4 | `tasks` (fit subsets, `report` filters) |

## A6 — trainings of J4a (`j4_model.py:TRAININGS`, trainer `j4_train.py`)

B_s0, B_s1, B_s2, I-T1 … I-T5 (`nin`), A-T0 (`net="N2"`), A-T1 / A-T2 (`widths`), A-T3 (`dils`), A-T4 (`w_frozen=False`), A-T5 (`wkey="A-L1"`), D-T1 (`records="first"`), S-T1 … S-T3 (`scale`, `wkey`). Layer spec built in `spec_of` (models.py not edited).

## A7 — task P

`j4_taskp.py`: maps in `timing` (`roll_fn`, `conv_fn`, `conv_kernels`); price rule in `price` (`hn_inloop.J8.price8`, ratio × N2 price + 1 axpy); column `price_per_fire`; `j4_tables.py:price_cf`, `price_train` attach it to the rows.

## A8 — scoring

| Item | File : function |
|---|---|
| sets, split, bands, per-cell numbers, sav | `j4_common.py:cell_rows`, `band8`, `sav_of` |
| ρ, bootstrap (1,000, fixed seed), verdict | `j4_common.py:boot_median`, `verdict`, `cell_rows` (H pooled, first; 0.6–1 primary, 0.4–0.6 beside) |
| high-wavenumber shares, both cuts (ruling 6) | closed forms: `j4_cf.py:gram_full`, `_out`; networks: `j4_score.py:main` (`shares`); `j4_common.py:HW_CUTS`, `hw_mask` |
| networks on V and H | `j4_score.py` |
| records with q̃ < 0.4 | no bin of I-G1 (counted: `fit_info.json:_records`, `score_info.json`); they are in band 0.2–0.4 of every other row |

## A10 — report columns

`j4_common.py:A10_COLS` (the A10 columns, in order), then `EXTRA_COLS` (quarter-cut shares, per-field shares, reference, n_rho, notes). Rows: `j4_tables.py:rows_cf`, `train_rows`, `rows_log` (old-log rows, two numbers only); block order in `write`.

## Tests (laptop, synthetic 10³ records, real modules)

`test_j4_cf.py`, `test_j4_train.py`, `test_j4a.py` (`j4_synth.py` builds the data).

## Deviations and limits

1. Closed forms read the prepared memmaps (x19 float32), not the raw npz: the identity of step 1 is the check that this reproduces lin_fit (on the synthetic test W equals lin_fit's W_b to 3e-8).
2. L-L3 / L-L4: r of a record inside the reweighting is the ratio on its 20,000 sampled points; the scores use the full field.
3. High-wavenumber share of a cell = median over its records of the per-record share.
4. F2 is built whenever it fits, not only above 30 %: the stored W x (F3) needs it. The 30 % outcome is recorded.
5. Prices of A-T1, A-T2, A-T3 are sums of the measured stencil and network times (task P times those parts separately); I-L1, I-L3, I-L4, I-L5 have no timed map.
6. D-L1 is scored on the V steps of the case left out (as lin_fit's fit c was reported).
7. M5 not built.

## Added after TO_LANE_013 (4d) and TO_LANE_014

| Change | File : function |
|---|---|
| TO_LANE_013 4d: all tiers together if steps per second still rise at the largest measured count and memory allows | `j4_drv.py:together`; `j4a.py:run` → `report/processes.json` |
| TO_LANE_014 change 1: every row also split by pass index (`k_bin` = all, k=2, k=3, k>=4), same metrics | `j4_common.py:K_BINS`, `k_bin_of`, `cell_rows` (column `k_bin`, first of the extra columns) |
| TO_LANE_014 change 3: I-T6 = B without the pass-index channel (25 inputs), tier 1 | `j4_model.py:TRAININGS["I-T6"]`, `NO_K`, `PASS_K` (= channel 23) |
| TO_LANE_014 change 4: A-T0n = N2 alone without the pass-index channel, tier 2; reference A-T0 | `j4_model.py:TRAININGS["A-T0n"]` |
| ‖c‖_S/‖e‖_S per record (networks) | `j4_score.py:main` (`c_over_e`), `cell_rows` (`c_over_e_median`) |

Trainings of J4a: 20 processes (B × 3 seeds, I-T1 … I-T6, A-T0, A-T0n, A-T1 … A-T5, S-T1 … S-T3, D-T1). TO_LANE_012 listed 18 (TO_LANE_014 counts them as 17 + 2 = 19).

## F2 memory and M6 (lane questions, 30 Nov)

- `/dev/shm` counts against the job's memory limit on Slurm. `j4_shm.py:build` checks, before writing anything, bytes needed (records + one W x) ≤ min(`MemAvailable`, `SLURM_MEM_PER_NODE`) − `--reserve-gb` (56 GB in `j4a.py`, for the training processes) and ≤ the free space of `/dev/shm`. With `--mem=180G` (193 GB) the limit is about 137 GB; the FIT5 records are about 90–100 GB. If it does not fit, nothing is written, `report/f2_size_*.json` says `used: false`, and the trainings read the memmaps. `--mem` is not raised.
- The measured read share is reported either way: `report/f1_shares.csv` (parts `read`, `to_device`) and `smoke.json:f2_needed_by_rule`.
- Option not built: an on-card float16 / float32 cache of only the records each training draws (cheaper than the RAM copy; float16 would have to pass F4).
- M6: `j4a.py:smoke` runs F1 (two profiles, one after the other), then the closed forms on 200 records (CPU), the smoke trainings, the F4 runs (one at a time), and M2 (each process count alone: `j4_drv.py:m2` waits for all processes of a count before the next). Nothing else of the job uses the card during F1, an M2 count or task P. In SMOKE_ONLY mode `report/f1_shares.csv` / `.json` are the first files written (only the MPS probe, a 64 × 64 product, runs before).

## TO_LANE_015 (verdict)

| Change | File : function |
|---|---|
| verdict given first in band 0.4–0.6 (primary), then in 0.6–1; both stay | `j4_common.py:VERDICT_BANDS`, `cell_rows` (`verdict`, `verdict_note`) |
| a task is "better" only if better in 0.4–0.6 and not worse in 0.6–1 | `j4_common.py:task_verdict`; column `verdict_task`, written on the task's 0.4–0.6 row (H pooled, first gate-open), per `k_bin` |

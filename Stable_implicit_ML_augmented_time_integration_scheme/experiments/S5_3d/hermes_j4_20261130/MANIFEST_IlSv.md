# MANIFEST — IL-SV, the solver retest of in-loop training round 1 (3 Dec 2026)

Sanaa wants in-loop HERMES vs HERM vs Anderson numbers and approved the two recommended maps (FROM_LANE_103).
Spec FROM_LANE_097 section (d). Same solver setup as S-net (job 31354338, commit c4eeca81). New files only; no
existing file is edited. S-net's entry and driver are imported, not copied.

| File | What |
|---|---|
| `j4_ilsv_entry.py` | Child entry. Binds in memory `j4_sc.STENCILS` (+NPO-LS, NPO-X, FX-P, F-PO), `j4_sc.load_stencil`, `j4_sc.StencilCorr` (-> `Dispatch`: S-net's `NetCorr` for the network names, `FpoCorr` for F-PO, S-cheap's own `StencilCorr` for FX-P) and, for the `ss` child, `j4_ss.parser`'s `--stencil` choices (restored after). `j4_snet_entry`'s names are not rebound. Map files guarded by sha256 (exit 2). |
| `j4_ilsv.py` | Driver: `all`, `memgate`, `time`, `tables`, `plan`. |
| `j4_ilsv.slurm` | Copy of `j4_snet.slurm`, adapted. `mit_normal_gpu,mit_preemptable`, 1 L40S, 3:15, requeue, USR1 600 s, the 14-node exclude list. Copies both maps to `$NIGHT/ilsv/W/` and checks source and copy. Writes only `$NIGHT/$ILSV_SUB` (default `ilsv`). |
| `test_j4_ilsv.py` | 9 tests; (8) = one real input per source (the two map files, one real in-loop record). |

## Maps

| Name | What | File (under NIGHT, read only) | sha256 |
|---|---|---|---|
| NPO-LS | network trained on HERM + in-loop data: N-PO seed 0 = F-X frozen + MLP 70→32→32→5, L_log | `il_r1_b/train/LS_s0/params_final.pkl` | `48ceba22…` (LS_s0 DONE.json file_sha256) |
| F-PO | linear map refit on HERM + in-loop data (R-1's 3,132 + cap_t3), A-L1's form, sigma 1 | `il_r1_b/W/F-PO.npz` | `43b69b80…` (sha256sum on ORCD, 3 Dec) |

Seed 0 = the median seed by pooled held-out ρ (S-net's rule; FROM_LANE_103).

## Arms (ALT, gate 0.4, exit rule ON, 28 rungs) — 112 runs

| Arm | Map | Stop test | Child |
|---|---|---|---|
| NPO | NPO-LS | present | `j4_sc.run_child` (entry `sc`) |
| NPOT3 | NPO-LS | T3 | `j4_ss.run_child` (entry `ss`) |
| FPO | F-PO | present | `j4_sc.run_child` |
| FPOT3 | F-PO | T3 | `j4_ss.run_child` |

References read, never rerun: HERM, AA1, C2, A3, NET, NETT3 — all from S-net's `snet_2/report/sn_table.csv`
(sha256 `0e2eda5f…` pinned).

## Order inside the job
1. Guards: both maps (source + copy), S-net's table, output folder.
2. Memory gate (exit 6): 5 fire programs at 5 × 64³.
3. Smoke on KHr_64 N 203, 3 steps (exit 5): FXP vs NPOX identity (`j4_snet.near_identity`); NPO / NPOT3 / FPO / FPOT3 with `--check`; T3 runs also `j4_sf.t3_check`.
4. Timing alone on the card (`j4_taskp.med`): NPO-LS, F-PO, NPO-X, FX-P, network alone, A-L1, N2; price check on the smoke runs.
5. 112 runs. 6. Tables: `il_table.csv`, `il_fire_counts.csv`, `il_equal_error.csv` (six targets, ten methods), `il_status.json` (with row identities).

## Pricing
Every fire is charged in the ledger as `j4_sc.charge_of(7)`; `j4_sc.fire_price` removes that and adds the measured
fire: (t_fire / t_N2) × the case's N2 price + 1 axpy.

## Time
S-net: 56 runs, 62.5 min elapsed. 112 runs ≈ 125 min + 2 smoke runs and the real-input test ≈ 130 min × 1.5 ≈ 3:15.

## Pinned from ORCD (3 Dec 2026)
- `FPO_SHA` = sha256sum of `$NIGHT/il_r1_b/W/F-PO.npz` (43b69b80…); `NPO_SHA` confirmed by sha256sum of `$NIGHT/il_r1_b/train/LS_s0/params_final.pkl` (48ceba22…).
- Real inputs for test (8) fetched sha256-checked to `Downloads\solver_job_results_20261130\ILSV_real_inputs_20261203` (the two maps, F-X.npz, cap_t3 KHr_64 N 215 step00000.npz + its run's csv / json).

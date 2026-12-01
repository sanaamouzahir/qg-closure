# MANIFEST — job D1 (TO_LANE_032 + rulings TO_LANE_033), 30 Nov 2026

Records for four more 3-D cases, in order of value: **KHk0p048_64, TGVk0p4_64, TGC_64, KHk0p024_64**.
Job script `d1.slurm` → driver `d1_job.py all`. Output: `$NIGHT/d1` (`SMOKE_ONLY=1` → `$NIGHT/d1_smoke`; `D1_SUB` → another folder).
Nothing existing on ORCD is written, moved or deleted. No existing file of the repository is edited.

## 1. Files

| File | New / copied | Reads | Writes |
|---|---|---|---|
| `hermes_d1_20261130/d1_job.py` | new | the inputs of section 2; the existing modules by import (`v2_job`, `v2_stageb`, `v2_budget`, `bn_aprime`, `bn_census`, `bn_census_join`, `bn_lock_run`, `bn_khk`, `j4_drv.host_cap`, `j4_data.seed_index`, `j4_common`) | only `$NIGHT/d1/…` (section 4) |
| `hermes_d1_20261130/d1_entry.py` | new | — | — (child entry of TGC_64: adds `TGC_64` to `bn_lock_run.WP_CASES` in memory, then runs the script) |
| `hermes_d1_20261130/d1_score.py` | new | the smoke prep folders, `$NIGHT/j4a/cf/W/LIN5.npz`, `run_2/prep/*.csv` (header), the smoke census rows | `smoke/identity.json`, `smoke/lin5_records.csv` |
| `hermes_d1_20261130/d1.slurm` | new (must be committed executable, mode 100755, like `j4a.slurm`) | env `NIGHT`, `S5_CODE_ROOT`, `D1_TREE`, `V2_GEN_FREE_GB` | `$NIGHT/d1/log`, `done` |
| `hermes_d1_20261130/test_d1.py` | new | synthetic inputs only (temp folder) | temp folder, removed |
| `hermes_d1_20261130/MANIFEST_D1.md` | new | | |
| `nn2_inloop1/benign_v1/bn_khk.py` | copied unchanged from commit 4a395840 (branch `khk6-lock-20261121`) | | |
| `nn2_inloop1/benign_v1/bn_config_khk.json` | copied unchanged from commit 4a395840 | | |

Git blob hashes of the two copied files (`git rev-parse 4a395840:<path>` and `git hash-object --no-filters <copy>`; equal):

| File | Blob at 4a395840 | Blob of the copy in this worktree |
|---|---|---|
| `bn_khk.py` | 5204f97bfe7857d6617818a106986fa072cc617b | 5204f97bfe7857d6617818a106986fa072cc617b |
| `bn_config_khk.json` | d7e0e0ff0728fecadf24ff55f7b58aa43eb3636c | d7e0e0ff0728fecadf24ff55f7b58aa43eb3636c |

`bn_config_v2.json` has the same blob on both branches (43d9e20013ce13941257a7f67c152a82dc0ec60f). Neither copied file existed on `hermes-night-20261129` before.

## 2. Inputs on ORCD (read only)

| What | Path |
|---|---|
| arm A census (TGVk0p4_64: 2,382 rows, split `TEST`) | `/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/census_v2_steps.csv` |
| khk6 census (KHk0p048_64, KHk0p024_64: 2,939 rows each, split `NEW`) | `/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/census/steps.csv` |
| case roots, KH cases | `inloop1/khk6_1/{cases,ref_out,ref_work,tables/<case>__main.json}` |
| case roots, TGVk0p4_64 | `inloop1/cs16/run_1/…` (already in `bn_config_v2.json`) |
| case roots, TGC_64 | `hermlocked3d/run_1/{cases,ref_out,ref_work}`, `inputs/v2/TGC_64.json` |
| arm A record index | `v2_trainer/armA/data_r0/record_index.csv` |
| prep column reference | `test2_net_first_gate/run_2/prep/*.csv` (first file, sorted) |
| ladder stencil | `$NIGHT/j4a/cf/W/LIN5.npz` |
| census run folders (cost table only) | `inloop1/khk6_1/runs`, `inloop1/benign_v1/aprime_1/runs` |

Both census files have the same 22 columns (header read on ORCD, 30 Nov).

## 3. Configuration

The D1 config is written by the stage phase to `$NIGHT/d1/inputs/d1_config.json` (+ `.sha256`); it is `d1_job.build_config()` = `bn_config_khk.json` + the changes below. `python -B d1_job.py config --night $NIGHT` prints it. The old configs are not edited.

### 3.1 `bn_config_khk.json` against the configuration of the arm-A census (TO_LANE_033 point 1)

The arm-A census is stage A′ (`inloop1/benign_v1/aprime_1/provenance.json`: config `bn_config_v2.json`, sha256 `9a48004c…f3c1`). The KH census is khk6 (`inloop1/khk6_1/provenance.json`: config `bn_config_khk.json`, sha256 `987d7a82…83c3`).

| Key | `bn_config_v2.json` | `bn_config_khk.json` |
|---|---|---|
| `khk` | absent | the block of the six new KH cases (labels, κ₀, reference ladder, build settings, split label `NEW`) |

That is the only differing key (computed by `d1_job.config_diff`; every other key, among them `gate`, `classes`, `classes_alt17`, `twin`, `floor_over_nu`, `pass_cap`, `a_prime` (lock6, lock code shas), `stage_c`, `stage_d`, is equal). No scheme key differs. The stage phase repeats this comparison on the cluster, writes `inputs/config_differences.json`, and refuses (rc 2) if any key other than `khk` differs.

### 3.2 The D1 config against `bn_config_khk.json`

| Key | `bn_config_khk.json` | D1 config | Why |
|---|---|---|---|
| `a_prime.case_roots.KHk0p048_64`, `.KHk0p024_64` | absent | khk6_1's `cases`, `ref_out`, `ref_work`, `tables/<case>__main.json` | `bn_aprime.case_env` reads the roots here (khk6 passed them by its own task env) |
| `a_prime.case_roots.TGC_64` | absent | `hermlocked3d/run_1/{cases,ref_out,ref_work}`, `inputs/v2/TGC_64.json` | as `hl_job.run_env` |
| `quotas.fit_per_case_per_round.M / S / L` | 150 / 200 / 150 | 75 / 100 / 75 | half FIT quotas (TO_LANE_033 section 1) |
| `stage_b.min_distinct_steps_per_cell` | 100 | 50 | same ruling (see 3.3) |
| `d1` | absent | cases, census sources, quota, budget, sizes, smoke, prep, TGC settings | this job |

Any other difference makes the stage refuse (rc 2). The stage also checks: twin `quintic_lock6`, `use_nn1` false (`bn_lock_run.check_config`), the seven lock code files by sha (`bn_aprime.lock_code_ok`; true on this tree, checked on the laptop).

### 3.3 Half FIT quotas — how, and what it is not

- `bn_select.select_steps` draws per (case, class) cell, pooled over the rungs, round-robin over the three time-thirds. Steps needed per FIT cell = max(⌈quota / 2 records per step⌉, `min_distinct_steps_per_cell`). At full quota this is 100 steps for every class (M 150, S 200, L 150, E 150 records).
- Halved, as settings: M 75, S 100, L 75 (config), E 75, 50 distinct steps per cell (config).
- **The E quota is not a config key.** It is the module constant `v2_stageb.E_QUOTA = 150`. D1 sets it to 75 in memory, in the driver process, around the selection (`d1_job.quota_setting`), and restores it. No file is edited. The derived config written next to the selection (`sel/cfg_v2_stageb.json`) shows 75 and `v2_stageb.index` reads its quotas from that file.
- The halved draw of a cell is the first half of the full draw (same seed, same order): tested.
- **Per rung the count is about half, not exactly ⌈half⌉.** The existing selection has no per-rung quota. On the test census (4 rungs) the FIT steps per rung are (full, half) = (95, 50), (100, 50), (115, 57), (90, 43). Every census rung is kept. An exact per-rung rule would be new selection code.
- The SELECT-tail quota (`quotas.select`, 17 records per case and class) is not a FIT quota and is unchanged.

### 3.4 Settings chosen by the code writer (to be ruled on)

| Setting | Value | Reason |
|---|---|---|
| Reserve outside the generation cap | 12 GB per case × 4 + 5 GB = 53 GB (`D1_RESERVE_GB` overrides) | `v2_budget` counts `run/data*` only; the prepared memmaps (about 9.9 GB per case at half quota) are written later |
| Generation share | (budget − reserve) / 4 per case = 31.75 GB at 180 GB | point 6: a dropped case leaves its share unused |
| `j4_prep8 --max-gb` | 15 GB per case (first + later together) | J4a used 20 for a full-quota case |
| Prep processes | 3 per card, memory fraction 0.25 | `t2_run.py --prep-per-card 3 --prep-mf 0.25` |
| TGC census beside the generation | 3 census processes; needs ≥ 3 generation processes left | 12 runs, 4 rounds |
| Smoke rung rule | smallest rung of KHk0p048_64 whose selected steps with n < 80 hold a first and a later record in both step sets | the prep plan cannot create an empty memmap |
| `HL_PRICE_TABLE` for the two KH cases | set (khk6's own runs had none) | read only by `hl_driver.provenance` |
| TGC_64 3-step run | rung 123, 3 steps, memory fraction 0.085 | stage A′'s smoke settings |

## 4. What the job does, and where it writes

| Step | Output under `$NIGHT/d1` | Existing code used |
|---|---|---|
| stage | `inputs/` (config, sha, `census_base_steps.csv`, `INPUTS_SHA256.json`, `config_differences.json`, `split_relabel.json`) | `bn_lock_run.check_config`, `bn_aprime.lock_code_ok`, `case_inputs` |
| smoke | `smoke/` (`sel_full`, `run/sel`, `run/data_s`, `prep/first`, `prep/later`, `identity.json`, `lin5_records.csv`), `report/smoke_*.csv` | `v2_stageb.select`, `gen` (child), `index`; `j4_prep8.py`; `t2_prep.py case`; `j4_cf` |
| select | `inputs/census_v2_steps.csv`, `run/census_v2_steps.csv`, `run/sel/`, `report/selection_first_k.csv` | `v2_job.phase("B_select")` |
| gen | `run_bsmoke/`, `run/done/B_smoke.json`, `run/data_d1/{steps,recs,index_parts,gen_stat,twin}`, `run/gen_budget.json` | `v2_job.phase("B_smoke")`, `v2_job.pack` |
| census of TGC_64 | `census_tgc/{smoke,runs,joined,census}` | `bn_lock_run` (child), `bn_aprime.run_checks`, `bn_census_join.join_one`, `bn_census.tables`, `bn_aprime.budget_rows` |
| index | `run/data_d1/record_index.csv`, `quotas_case_class.csv`, `checks_stageB.json`, `run/deliver/precision_audit.csv` | `v2_stageb.index`, `audit` |
| prep | `prep/first/<case>/`, `prep/later/<case>/` | `j4_prep8.py`, `t2_prep.py case` |
| merge | `index/record_index_d1.csv`, `record_index_merged.csv`, `merged/record_index.csv`, `record_index_merged_roots.csv`, `merge_check.json` | `j4_data.seed_index` |
| report | `report/` (section 9) | — |

Markers: `done/<phase>.json`, `done/<step>_<case>.json` (select, gen, index, prep first / later, counts), `done/phase_<phase>.json` (wall per segment), `done/DONE`. A requeue resumes: the pool's own task markers, `gen_stat` files (`v2_job.stat_ok`), prep csvs.

Exit codes: 0 done; 2 stage refused; 4 a step failed for every case; 5 smoke gate; 6 a check failed or no `V2_GEN_FREE_GB`; 8 stopped by the byte budget (index, prep and report are still made for the complete cases; no `DONE`; a resubmit resumes).

## 5. Decisions the order asked for

**Census copy (point 3).** Selection runs on a copy that holds only the D1 cases, with `split` = `FIT` and the census's own label in the new last column `split_orig` (`NEW` for the KH cases and TGC_64, `TEST` for TGVk0p4_64). The copy lives only in `$NIGHT/d1` (`inputs/`, `run/`, `smoke/run/`, `run_bsmoke/`). `FIT` there is a quota label: `bn_select` draws nothing for `TEST` and has no rule for `NEW` (tested: the original label draws 0 steps). The readers use `csv.DictReader` by column name, so the extra column is tolerated. The role of the cases is not decided here. `j4_common.role_of` stays the only authority on roles; it does not know any of the four cases and stops on them (tested), so no existing J4 code can put them in a fit. `d1_score.py` replaces `role_of` in its own process, for the named cases only, to label steps fit / V in its table.

**Does the draw of a case depend on the other cases in the census?** No. `select_steps` seeds each cell with `sub_seed(seed, case, split, class)` and pools by case; `netoff_passes` seeds per (case, rung, n) and counts its quota per (case, split, class); the tail cut is per (case, rung); `cell_quota` reads the config only. Tested: KHk0p048_64 alone gives the same steps and passes as inside the four-case copy. The job uses this twice: the smoke selects KHk0p048_64 alone, and TGC_64 is selected after the others; both times the identity with the earlier selection is checked (`done/select.json`: `smoke_selection_identical`, `earlier_selection_identical`; a mismatch is rc 6).

**First gate-open pass without the Test-1 join (point 4).** `bn_select.netoff_passes` takes the census row's `gate_open_ks` (gate-open passes: full step, k ≥ 2, plain rate in (0.4, 2.5], not the stopping pass), drops those with |d_k| below `stage_c.min_d_over_floor` = 2 floors, labels the first remaining one `pick = first` and one seeded random other `pick = random`, and writes `sel/selected_passes_netoff.csv`. `j4_prep8.py --which first` keeps the records whose (case, rung, n, k) has `pick = first`; `--which later` keeps `random`. So the first gate-open record is the first entry of `gate_open_ks` that has at least 2 floors. The smoke stage checks this for every record of the smoke rung (gating, `identity.json` → `gate_first_k`): `d1_score.py` calls `bn_select.netoff_passes` (imported) on the record's census row and requires the prep csv's k to equal its pick, for first and for later records. It also reports how many first records sit at `gate_open_ks[0]` itself.

**Which columns of `test1_records.csv` `t2_prep plan` uses.** `first_gate_open` (rows with the value `True`) and the key of `t2_core.key_of`: `case`, `N`, `step`, `k`. The join is a presence check (every planned record must have a Test-1 first gate-open row, and the counts must be equal); no Test-1 value enters the memmaps or the prep csv. D1 skips it: `j4_prep8.py` plans one case with `t2_core.plan_rows` (the same row builder) and `t2_prep.py case` then fills the memmaps unchanged, as J4a did for `j4a/later8`.

**Record index for later trainings (order item c).**
- `index/record_index_d1.csv`: the new rows of the cases whose generation is complete.
- `index/record_index_merged.csv`: arm A's file byte for byte, then the new rows under arm A's header. `index/merged/record_index.csv` is a copy under the name `j4_data.seed_index(<folder>)` reads.
- `j4_data.seed_index` numbers the records in file order (a counter over the non-sealed cases; 10⁶ + row number for TGVk0p8_64). Old rows first and unchanged ⇒ every old record keeps its index. The merge phase checks this on the real files (`merge_check.json`: `seed_index_moved` must be 0, new indices unique and disjoint; else rc 6). Tested on a synthetic index, with the counter-example (new rows first moves the old indices).
- `rec_file` / `step_file` are relative paths. Rows of arm A resolve under `v2_trainer/armA/data_r0`; new rows under `$NIGHT/d1/run/data_d1`. `index/record_index_merged_roots.csv` gives the folder of every rid. A later training that reads arrays through the merged file needs that mapping.
- `run/data_d1/record_index.csv` (written by `v2_stageb.index`) holds the parts of every generation task that wrote one, also of a case that is not complete.

**Index checks.** `v2_stageb.index`'s own verdict fails for D1 because `pass_criteria_test.cases` of the config lists TGVk0p4_64 (C10 "test case records"). D1's gate keeps C9 and the other C10 entries (a step in two splits, duplicate arrays) and lists the TGVk0p4_64 entry; such a record of a case outside D1 still gates.

**B_smoke.** `v2_job`'s B_smoke picks one step of each class F / M / S / L / E and fails if a class has no candidate. D1 runs it in `run_bsmoke/` on the census without TGC_64 and reads it as: every task rc 0 and every class that has a candidate labelled. A class with no candidate in these cases is reported. The packing caps use the larger of its peak and the smoke rung's peak.

**Memory rule (TO_LANE_016 item 1).** Process counts go through `j4_drv.host_cap` (n × largest child host memory × 1.2 + 8 GB ≤ `SLURM_MEM_PER_NODE`; no RAM copy here). The child memory is `getrusage(RUSAGE_CHILDREN)` of the driver, kept in `done/rss.json`. Card: `hl_job.caps` (cap = 1.8 × smoke peak), ≤ 9 processes, 0.9 of the card.

## 6. TGC_64 (order item g)

**Decision: TGC_64 is in the job.** It runs through the existing scripts without editing any file.

| Question | Finding (code read) |
|---|---|
| Different case path | yes: `hermlocked3d/run_1` (added to the D1 config's `a_prime.case_roots`) |
| Different conductivity routine | **no.** `cases/TGC_64/setup.json`: "conduction-dominated Taylor-Green (TGVL, kappa0 1.242 T^3)", `kappa0` 1.242. It is the TGVL setup with ljc's calibrated coefficient. The κ₀ cases use the same law κ₀ T³ (`cs_case.FLOWS`: "kappa0 %r T^3"). `v2_ops3d.Ops3D` reads `sch.fields.kappa` for all of them. Stage compares `setup.json`'s κ₀ with the config's 1.242 |
| What stops it as written | `bn_lock_run.run` sends a case to `hl_driver.run` only if it is in `bn_lock_run.WP_CASES = ("TGVL_64", "KHr_64")`; other labels go to `hl_job10.run_cs` (cs_case labels). `hl_driver.CASES7` already has `TGC_64` (`new=True`, wired from `LTJ_CASE_ROOT`) with arm `herm_lock6` |
| How D1 gets it through | `d1_entry.py`: every TGC_64 child (`bn_lock_run.py run`, `v2_stageb.py gen`, `t2_prep.py case`) starts through it; it adds `TGC_64` to `WP_CASES` in memory, the mechanism `bn_khk.py entry` uses for `cs_case.CASES`. The census tables replace `bn_census.cases_of` / `rungs_of` in memory, as `bn_khk.tables` does |
| Not verified on the card | this route has never run. First use: the 3-step run of TGC_64 (rung 123) |
| If it fails | 3-step run not accepted, a census rung missing / aborted, a table check failing, or stage inputs not ok ⇒ TGC_64 is dropped with its reason in `done/census_tgc.json`; the other three go on; its budget share stays unused. `D1_TGC=0` at launch drops it by choice. TGC_64 is not among B_smoke's candidates, so it cannot stop the others there |

Census of TGC_64: plain lock6 HERM at the TGV rungs 123 130 138 147 156 165 175 184 200 220 260 520, split label `NEW` (relabelled `FIT` in the copy). It runs as a second pool (3 processes) beside the generation of the other cases when the card rule (both pools' caps within 0.9 of the card, ≤ 9 processes) and the host rule leave at least 3 generation processes; otherwise after the generation. Then TGC_64 is selected and generated.

## 7. Disk budget and size (TO_LANE_033 section 1)

- `V2_GEN_FREE_GB` = the disk budget of D1 in GB = min(180, free − 150). Required: `d1.slurm` and `d1_job.py all` refuse without it. It is absolute (what D1 already wrote counts), so a resubmit with the same number does not write more.
- Generation allowance under `run/data*` = (budget − reserve) × (selected cases) / 4. `v2_budget`'s cap is "bytes now + (`V2_GEN_FREE_GB` − `V2_GEN_MARGIN_GB`)", so the job computes `V2_GEN_MARGIN_GB` = budget − (allowance − bytes now) before each pack. A task that would cross the cap stops cleanly (exit 8).
- Size check, printed by `dry` and written to `done/select.json` from the selection's own counts before any array:

| Per case at half quota (TO_LANE_033's 325 records, 195 steps; sizes of FROM_LANE_035) | GB |
|---|---|
| generation: 325 × 52.4 MB + 195 × 94.4 MB | 35.4 |
| prep: 325 × 30.4 MB | 9.9 |
| per case | 45.3 |
| four cases | 181.3 |

At a budget of 180 GB the generation share is 31.75 GB per case, below the 35.4 GB estimate. If the real counts match the estimate, each case's last tasks are stopped by the cap and no case is complete. This needs a ruling before submission (section 11).

## 8. Smoke stage (order item d)

One rung of KHk0p048_64 (rule in 3.4), selection → generation → index → prep first and later → `d1_score.py`. Gating, in `smoke/identity.json` (failure: exit 5, nothing else starts):

| Gate | Check |
|---|---|
| a | header of each prep csv == header of the first csv of `run_2/prep` (same names, same order); also compared with `t2_prep.PREP_COLS` |
| b | r of LIN5 finite on every record: `j4_cf.load_fits`, `_init`, `score_chunk` (imported; no arithmetic copied). `j4_cf`'s own consistency stop (|e|_S from the memmap against the prep csv, 1e-8) counts as a failure |
| c | k of every first / later record == `bn_select.netoff_passes`' pick on its census row (section 5) |

Reported, not gating: median r and share r ≥ 1 per iteration; `report/smoke_record_counts_by_iter_k_band.csv`, `report/smoke_first_gate_open_k_share.csv`.

`d1_score.py` builds LIN5's task entry itself (190 columns, scales `max`, checked against what the W file records) because `j4_cf.tasks` cannot be called for these cases (its random subsets need fit records of the FIT5 cases).

## 9. Report (TO_LANE_032 step 5, TO_LANE_033 section 4)

| File | Content | When |
|---|---|---|
| `report/selection_first_k.csv` | per case and set: planned first gate-open records at k = 2, 3, ≥ 4 and the share at k ≥ 3 (from the selection) | after select, before any array |
| `report/smoke_record_counts_by_iter_k_band.csv`, `smoke_first_gate_open_k_share.csv` | the smoke rung | after the smoke |
| `report/record_counts_by_iter_k_band.csv` | FROM_LANE_034's columns: case, iteration, set, k_bin, band_0.4-0.6, band_0.6-1, band_other, total, laptop_copy_dir | rewritten each time a case's two preps are done, and at the end |
| `report/first_gate_open_k_share.csv` | per case: first gate-open records at k = 2, 3, ≥ 4, share at k ≥ 3, from the selection and from the prepared records | same |
| `report/cost_census.csv` | per case and rung, the stored counters of the census run's `summary.json`: `n_rhs_passes`, `n_krylov_passes`, `n_rhs_steps`, passes, steps, walls | end |
| `report/cost_gen.csv` | per task: `gen_stat` fields, the twin march's stored counters, the pool's rc lines | end |
| `report/cost_prep.csv` | per case and iteration: records, walls | end |
| `report/walls.csv`, `report/report.json` | wall per phase and segment; state per case; what is not recorded | end |

Not recorded, said in the files: the label solves of the generation (u*, d_tight, FD-map residual) store no right-hand-side counter; the prep stores none. Nothing is priced (the lock runs' rule: V2 pricing is a later CPU step). Raw numbers only.

Set = fit for step n % 5 ≠ 0, V for n % 5 = 0; band from `q_k`: 0.4 ≤ q < 0.6, 0.6 ≤ q < 1, other (`j4_common.band8`); k-bin by `j4_common.k_bin_of`.

## 10. Tests

`python test_d1.py` (CPU, synthetic, temp folder). Passes on the laptop (Windows python 3.12) and under WSL. It covers: config and its differences; census copy relabel; selection independence; half quotas; the TGC_64 routing and drop paths; the smoke flow; select; B_smoke reading; generation commands (KH through `bn_khk.py entry`), order, per-case markers, budget stop and resume; TGC_64's census beside the generation and its budget share; index gate; prep resume and per-case count table; merged index and `seed_index`; report counts against a hand-made table; the three smoke gates; the driver's order.

Stand-ins, in the test only: `v2_job.pack`, the `t2_prep case` child, the generation child of the smoke, `bn_aprime.case_inputs`, the census pool. **Never run anywhere:** the generation, prep and census children on the card; `tgc_smoke`, `tgc_tables`, the real `B_smoke`; `d1.slurm`.

## 11. Open points for a ruling

1. Budget arithmetic of section 7: at 180 GB the per-case generation share (31.75 GB) is below the estimate (35.4 GB).
2. Half quotas are per (case, class) cell; per rung they are about half, not ⌈half⌉ (3.3).
3. The E quota is halved by an in-memory module constant, not by a config key (3.3).
4. `min_distinct_steps_per_cell` 100 → 50 is what actually halves the steps (3.3).
5. TGC_64 is kept by an in-memory routing that has never run on the card (section 6).
6. The settings of 3.4.

## 12. Launch

Before submission: read the free space, set the budget, stamp the tree. Template (the lane's own submit conventions apply):

```
sbatch --export=ALL,NIGHT=/orcd/scratch/orcd/010/sanaamz/hermes_night_20261129,S5_CODE_ROOT=<stamped tree>,D1_TREE=<its full commit>,V2_GEN_FREE_GB=<min(180, free - 150)> \
       -o $NIGHT/slurm/d1_%j.out <stamped tree>/experiments/S5_3d/hermes_d1_20261130/d1.slurm
```

Plan without launching: `V2_GEN_FREE_GB=<budget> python -B d1_job.py dry --night $NIGHT`.

# MANIFEST — job AFG: after-fire records from the stored steps (TO_LANE_038, 1 Dec 2026)

Folder: `experiments/S5_3d/hermes_afg_20261201/`. New files only: `afg.py`, `afg.slurm`, `test_afg.py`, `TESTS.txt`, this file. No existing file is edited. Built on tree `3d9c3b0f` (branch `hermes-night-20261129`). Not committed, not deployed, not submitted.

Output: `$NIGHT/afg` only (`NIGHT=/orcd/scratch/orcd/010/sanaamz/hermes_night_20261129`).
Read in place, never written: `/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/data_r0` (`record_index.csv`, `steps/`, `recs/`), `/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2` (`prep/<case>.csv`, `plan.json`), `$NIGHT/j4a/cf/W/A-L1.npz`, `$NIGHT/j4a/cf/rec/A-L1.csv`, the staged case roots named by `nn2_inloop1/benign_v1/bn_config_v2.json` (scheme builds). Paths are those of `t2_job.slurm` (lines 32, 75) and `j4_afcf2.slurm` (lines 37–38); the three inputs were listed on ORCD on 1 Dec (A-L1.npz 4,196 bytes; A-L1.csv 2,047 lines; run_2 prep csvs 2,757 rows in all).

## 1. What is imported, not copied

| Piece | Imported from | Used in |
|---|---|---|
| pass map on the stored history | `v2_unroll.phi_forward`, `v2_unroll.scheme_constants` | `afg.Engine.phi` |
| scheme build, one per case | `v2_train.case_scheme` (before jax), `v2_ops3d.Ops3D` | `afg.Engine.__init__` |
| channels | `v2_unroll.pass_inputs` with `t2_core.RAW_META`, the call of `t2_prep.one_record` lines 110–113 | `afg.t2_channels` |
| pass-rate input | `v2_unroll.g7_q_in` | `afg.Engine.q_in` |
| corrector | `j4_cf.load_fits` (W × sigma), `j4_cf.cols`, `j4_cf.scales`, `j4_cf.apply_direct` | `afg.Corrector` |
| target, norms, split | `t2_core.nrm`, `mean_floor`, `split_of`, `write_csv`, `load_scalars`; `t2_prep.PREP_COLS`, `CHK_TOL`, `load_cfg` | `afg.stage_of`, `prep_row`, `report` |
| consistency rule of check c | `j4_cf._ne_check`, `j4_cf.NE_TOL` | `afg.c_check` |
| roles, sets, sealed cases | `j4_common.role_of`, `set_of`, `is_sealed` | `afg.guard_case`, `read_inputs` |
| process count | `j4_drv.host_cap`, `card`, `ncpu`, `CARD_USE`, `MEM_HEADROOM` | `afg.n_procs` |
| case environment of a child | `v2_job.env_of` (as `t2_run.env_case`) | `afg.env_case` |

## 2. Order requirement → file : function

| TO_LANE_038 | Where | Notes |
|---|---|---|
| §2 fire: c on (d_k, d_(k−1)); r at the fire | `afg.after_fire`, `afg.stage_of`, `afg.Corrector.apply` | c is applied to the stored-channel values (float32 of d / max\|d_k\|), as `j4_cf._fields` reads them |
| §2 j = 1 record | `afg.after_fire` | u = u_k + d_upd + c; d by `phi_forward`; d_prev = d_upd; D_prev = d_upd + c |
| §2 j = 2 record | `afg.after_fire` | u = u_(k+1) + d_(k+1); d_prev = D_prev = d_(k+1) |
| §2 same residual, channels and scalings as `t2_prep` | `afg.t2_channels`, `afg.prep_row` | d_k = `d_tight` of the record file (what `t2_prep.one_record` line 100 reads). Target t = e / max\|d\| per field |
| §2 corrector is a parameter; path and sha in every csv | `--corrector`, `afg.Corrector`; columns `corrector`, `corrector_sha256` | default `$NIGHT/j4a/cf/W/A-L1.npz`; `none` gives c = 0 |
| §2 scalars | `report/afg_scalars.csv` (`afg.SCAL_COLS`) | \|e\|_S at fire / j1 / j2, `rate_j1`, `rate_j2`, `q_k`, `qhat` (prep's and recomputed), `r_fire`, `r_j1`, `r_j2` |
| §3 scalars for all 2,757; arrays by rank | `afg.select` | rank in n per (case, rung); after2 rank % 2 = 0; after1 rank % 8 = 0 |
| §3 disk rule | `afg.size_check`, called in `afg.plan` before any write | refusal = exit 7, no array and no plan file |
| §3 sets | `afg.read_inputs` (`j4_common.set_of`), split column = Test 2's fit / held | H cases produced, labelled H |
| §3 sealed cases not read | `afg.guard_case`, `afg.guard_path`, `afg.read_inputs` | a sealed prep csv is skipped by name before it is opened |
| §4 a | `afg.after_fire` (columns `a_*`), gate in `afg.do_rung` | see §3 below |
| §4 b | `afg.after_fire` (`b_dev`), gate in `afg.do_rung`; completeness in `afg.report` | \|r − r_ref\| ≤ 1e-6 × max(1, r_ref); every "first" row of the file must be met |
| §4 c | `afg.c_check` (read back from the files), `afg.report` (`t2_core.load_scalars`) | finite; \|e\|_S from memmap against the csv to 1e-8 |
| §4 d | `report/afg_medians_d.csv` | per case, the six S-X3 rungs, the three sets; beside 0.165 / 4.37 / 0.34 |
| §4 e | `report/afg_bands_e.csv` | all records, and the after2 array records |
| §5 code, output | this folder; `$NIGHT/afg` | |
| §5 smoke | `afg.pick_smoke`, `afg.run_all`, `afg.case_cmd` | one S-X3 rung of TGVk0p2_64 and one of KHr_64, chosen at plan time as the rung with stored pass k + 1 pairs and rows of A-L1.csv; the two children wait for `done/smoke_go.json` |
| §5 size | `afg.slurm` | one L40S, `mit_normal_gpu`, 2 h, 16 CPUs, 96 GB, requeue, the 14-node exclude list |
| §5 requeue | `afg.marker`, `afg.plan` | marker per (case, rung); memmaps opened `r+`, never recreated; rows fixed by the plan |
| §5 processes per card | `afg.n_procs` → `report/processes.json` | n ≤ CPUs − 2; n × device peak × 1.2 ≤ 0.92 × card; n × host rss × 1.2 + 8 GB ≤ job memory. Peaks measured on the smoke children |

## 3. Choices and deviations (for the FROM_LANE)

| # | Point | What the code does | Why |
|---|---|---|---|
| 1 | Update at the fire | `--update dep` (default): u_(k+1) = u_k + d_dep_k + c. `--update tight` uses d_tight_k | The stored record at pass k + 1 is the twin's iterate u_k + D_k with D_k the deployed update (`v2_rec.py` 51–52, `v2_stageb.py` 541). Check a can hold only with the deployed update. The order writes u_k + d_k + c with d_k "the residual t2_prep puts in the channels" = d_tight; the two differ by C7 (below 2 % of d, `v2_stageb.py` line 21) |
| 2 | Channels and target | always d_tight (stored at the fire, recomputed by `phi_forward` at j = 1, 2) | as `t2_prep` |
| 3 | d_prev of after1 | d_upd (= d_dep_k by default); D_prev = d_upd + c | stored-record meaning: previous pass's deployed update and applied update; the same as `j4_af.py`'s after-fire inputs |
| 4 | After2 | d_prev = D_prev = d_tight_(k+1) | only the tight residual exists there |
| 5 | Check a, tolerance on d | gate (default, the order as written; set at lead review): \|Δu\| / \|u\| ≤ 1e-10 and \|Δd\| / \|d\| ≤ 1e-10. \|Δd\| / \|u\| is also reported. `--a-d-scale u` gates on \|Δd\| / \|u\| instead; `--tol-a-d` changes the number | d is about 1e-7 of u, so a recomputation from inputs that differ by one rounding of u gives \|Δd\| / \|d\| ≈ 1e-9: the literal gate passes only if the plain path is bit-identical to the stored one (the lead's requirement: bit for bit before any fire). If the smoke fails only on this gate, the deviation numbers in `done/smoke_<case>.json` decide; **needs a ruling then** |
| 6 | Check a, both updates | `a_dev_u_dep` and `a_dev_u_tight` are written for every pair | shows which update the twin used, without a second run |
| 7 | Pass-rate input of an after record | j = 1: q_gate = \|d − d_prev + D_prev\|_S / \|D_prev\|_S, `g7_q_in(k+1, 1, q_gate, True)`; j = 2: q_gate = \|d\|_S / \|D_prev\|_S, `prev_net` False | the rule of `v2_unroll.forward` lines 404–405 and 424 for a pass after a net pass. `t2_prep` has only the net-off form |
| 8 | Column `q_k` of the after prep csvs | = q_gate of that pass. The plain-map rates of the order are `rate_j1` = \|d_(k+1)\|_S / \|d_tight_k\|_S and `rate_j2` in the scalars csv | `record_index.q_phi` is the gate rate for in-loop records (`v2_stageb.py` 558) |
| 9 | Record ids | `<case>\|<rung>\|<n>\|<k+j>\|after<j>\|0`; column `src_rid` = the first gate-open record | new ids; `j4_data.seed_index` will not know them (a later fit must give its own seeds) |
| 10 | Extra gates beside a, b, c | prob.w = step w (1e-14); raw constants of the fire against the stored ch19–21 (1e-9); \|e\|_S of the fire against run_2's prep csv (1e-8); a selected record must have finite states | `t2_prep`'s own checks; the last one keeps the memmap rows complete |
| 11 | Disk rule on a requeue | (free − (55 GB − bytes already on disk)) ≥ 50 GB | at the first start it is the rule as written |
| 12 | Smoke rungs | chosen by the plan among the six S-X3 rungs, not fixed by name | a rung with no pair or no A-L1.csv row would make the smoke empty; then the plan stops (exit 2) |
| 13 | Folder log | `afg.slurm` creates `$NIGHT/afg/log` and `done` before the size rule | only logs; no array or plan file |
| 14 | A failed gate after the smoke | the child stops, no further case starts, running cases finish, exit 5, partial report, no `DONE` | |

## 4. Answer to TO_LANE_038 section 6

- **One scheme per case is the existing practice.** `t2_prep.case` builds one scheme (`t2_prep.py` 189; `v2_train.case_scheme` line 167 takes `cfg["selection"]["ladder"][0]` = 123 for every case) and one `Ops3D` (194), then uses it for every record of every rung (197). Each record takes h, dt, S_u, w from its own step file (`t2_prep.py` 101–102).
- **What `Ops3D` holds** (`v2_ops3d.py` 34–42): f, the Jacobian product, the linear-operator factory, the stop-norm weights w, the conductivity field function, gamma, dx. None takes Δt. h is an argument of every solve (55–58).
- **How Δt of the record's rung enters `phi_forward`**: only as h, read from the step file (`v2_unroll.py` 143–152; `y_of` 131–140). dt itself enters only channel 25 = round(log2(dt / h)).
- **Evidence already stored**: `t2_prep` checks prob.w against the step w (104–106) and the raw constants (h, largest conductivity, wave speeds) against values written at generation by each rung's own scheme (117–119; `v2_stageb.scalars` 617–627). run_2 passed on all 2,757 records (`run_2/prep/KHr_64.json`: written 436, bad []).
- **Not proved by reading**: that nothing inside the problem object keeps a Δt-dependent cache. Check a tests it: the stored d_tight at pass k + 1 came from the rung's own scheme.

## 5. Estimate

| Item | Number | Source |
|---|---|---|
| Records | 2,757 (7 cases, 80 rungs) | `run_2/prep/*.csv` row counts on ORCD, 1 Dec |
| Arrays | after2 1,402; after1 380; in all 1,782 | selection rule applied to the laptop copy `Downloads/J4_inventory_20261130/run2_first/*.csv` (same row counts) |
| Rows per file | after2 fit 1,119 / held 283; after1 fit 290 / held 90 | same |
| Disk | 1,782 × 30,408,704 bytes = **54.19 GB** (limit 55 GB) | 64³ × (19 × 4 + 5 × 8) bytes |
| Free space | 232 T | `df` of `/orcd/scratch/orcd/010`, 1 Dec |
| Scheme build | 269–322 s per case, three at once; 49 s alone with a warm cache | `run_2/log/prep_<case>.log` ("scheme built in … s") |
| Load + one channel call + one row write | 0.29–0.36 s per record | same logs: (total − build) / records |
| One pass map | 0.123 s (forward of 2 / 4 / 8 passes = 0.247 / 0.495 / 0.985 s, alone on the card) | `v2_trainer/armA/smokeC/smoke_C.json` |
| One corrector application | 0.45 s (70 columns, 64³, one thread) | measured on the laptop with `j4_cf.apply_direct`, 1 Dec |
| Device peak per process | 2.6 GB | `data_r0/gen_stat/TGVk0p2_64_N0156.json` `peak_bytes` |
| Per record | about 2.5 s (0.3 load + 2 to 3 pass maps + 3 channel calls + 3 corrector applications + norms) | sum of the rows above; estimate |
| Process time | 2,757 × 2.5 s ≈ 1.9 h + 7 builds | estimate |
| Wall | 35–45 min with 7 processes (largest case 436 records ≈ 18–25 min, two build waves of 5 min, tests and report); 2 h limit, requeue-safe | estimate |
| Card time | **about 0.7 card-hours** (upper bound 1.2) | estimate |

The job writes its measured times to `report/timing.json` and the process count to `report/processes.json`.

## 6. Tests

`python -B test_afg.py` (CPU, synthetic 10³, temp folder, removed at the end). `TESTS.txt` holds both runs: WSL (`~/venvs/u1wsl`, jax 0.11.2 on CPU): ALL OK, 12 of 12; laptop Windows python (no jax): ALL OK, test 12 skipped.

| # | Covers |
|---|---|
| 1 | selection ranks and rows; sealed case not read; real-count size arithmetic |
| 2 | size rule; refusal writes nothing and starts no child |
| 3 | dry run writes nothing |
| 4 | sealed case, sealed path, unknown case refused |
| 5 | algebra with a linear pass map: c = 0 with the deployed update reproduces the stored pass k + 1 record exactly; the tight update does not; states, targets, d_prev, rates, gate rate for both updates; r at the fire against an independent route (`t1_geom.apply_full`) |
| 6 | whole job: smoke first, all rungs, checks a, b, c; r at the fire against `j4_cf`'s own score file to 4.7e-11 |
| 7 | memmap layout = Test 2's; `j4_data.load` and its store read every record; `j4_cf._ne_check` passes; r at j = 1, 2 reproduced from the stored channels |
| 8 | tables d and e recounted |
| 9 | requeue: one rung redone, no memmap created, other rows identical; a different update in the same folder refused |
| 10 | a failing smoke stops the job (exit 5); a wrong per-record file fails check b |
| 11 | process-count rule |
| 12 | (jax) `afg.t2_channels` equals `t2_prep.one_record`'s x19 bit for bit |

Stand-ins, in the test only: the engine (linear pass map, numpy channels), the child launcher (threads), `v2_job.env_of`. **Never run anywhere:** `afg.Engine` (real scheme build and `phi_forward`), `afg.env_case`, `afg.slurm`.

## 7. Launch

```
sbatch --export=ALL,NIGHT=/orcd/scratch/orcd/010/sanaamz/hermes_night_20261129,S5_CODE_ROOT=<stamped tree>,AFG_TREE=<its full commit> \
       -o $NIGHT/slurm/afg_%j.out <stamped tree>/experiments/S5_3d/hermes_afg_20261201/afg.slurm
```

Optional: `AFG_UPDATE=tight`, `AFG_CORRECTOR=<cf>/W/<task>.npz`, `AFG_NPROC=<n>`, `AFG_SUB=<folder>`, `AFG_ARGS="--a-d-scale u"`.
Plan without launching (inside a job, never on the login node): `python -B afg.py dry --night $NIGHT`.
`afg.slurm` must be committed executable (`git add --chmod=+x`), as `d1.slurm`.

## 8. Open points

1. Check a on d: which scale (deviation 5). The smoke reports all three numbers within about 10 minutes of the start.
2. Update at the fire: deployed (default) or tight (deviation 1).
3. 54.19 GB of 55 GB: 0.81 GB of room. Any added record class needs a new budget.
4. The real engine has not run. The first run of `afg.Engine` is the job's own smoke.
5. Seven processes share one card without the multi-process service. Per-process device cap = 0.92 / 7 of the card (about 6 GB) against a measured 2.6 GB. `AFG_NPROC` lowers the count.

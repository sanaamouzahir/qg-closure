# S2 — datacoder, 2026-10-18 (laptop only, no submissions)

Files edited, all owned by me:
- `scripts/orcd_generate.sbatch`
- `HighOrderIntegration/ml/training/datasets.py`: `generate_setting`, `generate`, `generate_index`, `qc`, CLI; new `array_plan`, `_progressions`, `count_on_disk`
- `HighOrderIntegration/ml/validation/leak_audit.py`
- `HighOrderIntegration/paths.py`: legacy root only
- `README.md`: one new subsection, "Generating records on ORCD"
- `HighOrderIntegration/integrators/sanaa/rhem2.py` `step()`: the rejected-step record fix (Sanaa ruling; the coordinator's two hand edits)
- `specs/DECISIONS.md`: 9 appended lines
- new `tests/test_data_pipeline.py` (6 tests) and `tests/test_records_rejected.py` (2 tests)

Not touched: `clean()` rules, grids, `rhem3.py` (e.g. `ncorr=0`). Generator θ stays 0.1 (ruled intended) and is now recorded as `meta.theta_gen`.

Tests: **49 passed, 13 skipped in 562.18s** (the 13 skips are the trainer's JAX tests: jax is not installed on the laptop). That is 37 original + 8 mine + the other agents' tests (`python tests/run_tests.py`, HOI_ROOT = 8.3 short scratch path, log `<scratch>\hoi_datacoder\s2_tests.log`).
The new file also passes under the no-pytest fallback runner, as on ORCD (5 `-k` runs, all ok).

## Fixed defects (symptom → cause → fix → path)
1. **Failed runs could never be retried.**
   - Symptom: a resubmit skipped failed runs forever.
   - Cause: the skip was keyed on `meta.json` existence (datasets.py:25, old).
   - Fix: `retry_failed` / `--retry-failed` reruns runs with `finished=false`. Finished runs are never rerun.
     `meta.attempt` and `meta.previous_fails` keep the history, and stale `records.npz` is removed before the retry.
     The job passes `--retry-failed` by default; `RETRY_FAILED=0` turns it off.
   - Path: `datasets.py` `generate_setting`. Test: `test_failed_run_records_message_and_retries_only_on_flag`.
2. **No fail message.**
   - Cause: `err` was built and then dropped (old line 28).
   - Fix: `meta['fail']` = `ExceptionType: message` (≤ 200 chars). A run that ends with `advance` returning None or a
     non-finite state gets an explicit message; `''` when finished. `qc` prints every failed label with its message.
   - Path: `datasets.py`.
3. **`qc` crashed on T7.**
   - Cause: `run_label(eq, Nt='tol')`, and the expected count came from `splits.size`, which counts tolerances.
   - Fix: 'tol' settings are listed as "no records by design" and the expected count covers constant-step runs only.
     An unreadable `meta.json` counts as failed instead of crashing.
   - Path: `datasets.py` `qc`. Test: `test_qc_and_count_on_groups_without_records`.
4. **`datasets count` loaded the whole split** (out of memory on train).
   - Fix: new `count_on_disk` reads `meta.json` only.
5. **The on-disk audit passed on nothing** (lesson L026).
   - Cause: `return []` when DATA was missing, with no print.
   - Fix: it now FAILS loudly (`ON-DISK AUDIT FAILED: <root>: data root does not exist | holds no run folder`, exit 1) when
     the root is missing or empty. Stray files are skipped instead of crashing `listdir`.
   - Path: `leak_audit.py`. Test: `test_on_disk_audit_fails_on_missing_or_empty_data`.
   - Verified by CLI: an empty root gives exit 1; 10 real folders give exit 0.
6. **Windows print crash.**
   - Cause: `'∩'` at `leak_audit.py:17` cannot be encoded on a cp1252 console.
   - Fix: ASCII `&`.
7. **Legacy splits tripped the strict audit** (480 shared labels, B report D6).
   - Fix: `paths.DATA_LEGACY` (env `HOI_DATA_LEGACY`, default `$HOI_ROOT/data_legacy`) and `paths.data_root(split)`.
     `data_dir` routes `legacy_*` there, so generate, load, `load_many`, `qc` and count follow automatically.
   - The audit stays strict: each root is checked on its own, and a `legacy_*` folder inside the main root FAILS.
   - The sbatch file refuses `HOI_DATA_LEGACY` equal to the main data root.
   - Tests: `test_on_disk_audit_legacy_root_apart`, `test_legacy_splits_route_to_legacy_root`.
8. **`orcd_generate.sbatch` problems**, fixed one by one:
   - **Partition:** `mit_normal`.
   - **Venv:** `VENV` defaults to the ORCD JAX venv; the script stops with a clear error if `bin/activate` is missing.
   - **HOI_ROOT:** defaults to `/home/sanaamz/scratch/HighOrderIntegration`; refused when empty or `/`.
   - **logs:** created by the submit mode before `sbatch`.
   - **Array range** now comes from the split itself.
     - Submit mode (`bash scripts/orcd_generate.sbatch`, outside Slurm) calls `datasets array_plan SPLIT`.
     - Chunks hold ≤ 400 tasks, because MaxSubmitJobs = 500 and every array task counts.
     - A task runs index `OFFSET + STRIDE*k`, so indices always equal `splits.settings` positions.
     - It is plan-only unless `CHUNK=<n>|all`; `DRY_RUN=1` prints the sbatch lines.
   - **Memory:** 8G for M = 1024, 4G for the rest (spec C.3), set per chunk.
   - **T3 / T6:** refused unless `ALLOW_PARKED=1`; T7 is refused (it has no records).
   - **Exports:** `--export=ALL,...` carries SPLIT, OFFSET, STRIDE, VENV, HOI_ROOT, HOI_DATA_LEGACY and RETRY_FAILED explicitly.
   - Test: `test_array_plan_covers_split_once`, plus dry runs, all with the expected outcome:
     no venv → rc 2; `HOI_ROOT=/` → rc 2; T3 → refused; T7 → refused; legacy root = data root → refused;
     train plan and T5 `CHUNK=all` printed.
   - TASK mode was run locally with faked Slurm variables on T2 index 1: 10 runs, 280 records, `fail=''`, `attempt 1`.
     Then `qc T2` showed 10/60, `count T2` 280, and `--on-disk` exited 0.

## Chunk plans (`python -m HighOrderIntegration.ml.training.datasets array_plan <split>`)
| split | chunks | detail |
|---|---|---|
| train | 10 | chunks 0–7 at 4G (stride 5, 400 + 178 tasks per residue 0–3); 8–9 at 8G (M = 1024: indices 4, 9, …, 2889) |
| val | 1 | 24 tasks |
| T1 | 1 | 26 tasks |
| T2 | 1 | 6 tasks |
| T5 | 1 | 36 tasks |

The launcher submits train one chunk at a time, after the previous one has drained, because MaxSubmit counts pending
tasks too.

## Test-group records recipe (ruling 2)
From the repo root on the ORCD login node:
```
SPLIT=T1 CHUNK=all bash scripts/orcd_generate.sbatch
SPLIT=T2 CHUNK=all bash scripts/orcd_generate.sbatch
SPLIT=T5 CHUNK=all bash scripts/orcd_generate.sbatch
```
- Generator `rHEM3` (the `generate_index` default): exact components, no nets.
- The records go to `$HOI_ROOT/data/T1|T2|T5`. They share no run label with train, val or each other (B report), so the
  on-disk audit stays green.
- After the jobs: `qc T1|T2|T5` and `leak_audit --on-disk`.

## Rejected-step records (Sanaa ruling: bug, fixed)
- **Fix.** Two hand edits in `rhem2.py` `step()`:
  - line 267 remembers `len(record)` before `_step_core`;
  - line 273, after the `except ... pass`, deletes everything appended since.
- **Why only rejected steps are affected.** That line is reached only on rejection. The accepted path returns at line 270
  (finite, norm guard, admissible). The substep redo (`_one_step`) appends no records.
- **Test.** `tests/test_records_rejected.py` passes.
  - Steep Burgers κ0 = 0.1, a = 0.95, Nt = 8: `ninadm` = 5, so 5 bad records before the fix and 0 after. Matches Sanaa's numbers.
  - F1 M = 128, Nt = 16: 13 records, unchanged.
- **`theta_gen`** is written to every `meta.json` (0.1 for rHEM3, `rhem3.py:52`).

**Legacy record counts after the fix.**
- Method: regenerated locally with the fix, under the separate legacy root
  (`<scratch>\hoi_datacoder\s2\data_legacy`, script `<scratch>\dc_tools\legacy_regen.py`).
  Pre-fix = post-fix + `counters.ninadm` of finished runs: each inadmissible rejection left exactly one record before the fix.

| split | runs | finished | runs with rejections | records pre-fix | records post-fix | dropped |
|---|---|---|---|---|---|---|
| legacy_train_small | 120 | 120 | 0 | 2616 | 2616 | 0 |
| legacy_train_small2 | 270 | 270 | 0 | 9234 | 9234 | 0 |
| legacy_burgers_small | 50 | 50 | 6 | 1057 | 1048 | 9 |
| legacy_val_clean | 60 | 60 | 0 | 1680 | 1680 | 0 |
| legacy_burgers_val | 30 | 30 | 3 | 814 | 808 | 6 |

- Only the Burgers splits are touched: 15 records, 1.4 % / 0.7 % of each split.
- On the first pass, 8 runs failed with `MemoryError` (laptop paging file exhausted: six agents running at once). One
  `generate <split> --retry-failed` re-ran exactly those 8 (attempt 2) and all finished. This is the retry path working
  as intended.
- The 18 Oct pickles cannot be compared directly here, since that data is not in this folder; the verifier reconciles
  against `results/legacy_18oct/ml/log_data_*.txt`.

## Zero-record runs (benchmarker's probe: F4 and F3 sin-decay at Nt 4, 8)
**Verdict: expected behaviour of the production step, not caused by the fix. It is a data-coverage finding.**

- **Cause, with file:line.**
  - A run of Nt steps has Nt − 3 constant steps after the ramp start (the start builds levels up to 3·dt; pilot: Nt=4 → 1 record).
  - If every one of those steps is rejected and redone by substeps (`rhem2.py:274-280`), the run finishes with 0 records.
  - The rejection is `RuntimeError('first step: corrections did not contract')` (`rhem3.py:196-197`). On a first step,
    `solve_from(uP, fb or first_est)` (`rhem3.py:193`) turns any slow functional correction into `_PredFallback`
    (`rhem3.py:147`).
  - A redo resets `e_prev = None` (`rhem2.py:279`), so the next step is again a first step: in the probe,
    `nfirstest == nsubfb` on every affected run.
  - Physical reason: on the convective families the functional (Picard) corrections need h·‖J − L‖ (the convection CFL)
    small (Proposition W). At Nt = 4–8, T = 1–2, M = 128, that CFL is ≈ 5–10.
- **Not the fix.** These rejections are exceptions (`ninadm` = 0 for sin-decay), which never left a record, before or
  after the fix (`<scratch>\dc_tools\zero_rec_probe.py`).
- **How many: M = 128 count of every train run with Nt ≤ 12** (`zero_rec_count.py 128 F1,F2,F3,F4,F6 12 1`; log
  `<scratch>\hoi_datacoder\zero_count128_small.log`). Format: runs / empty / records written vs Nt − 3 possible.

  | family, ladder, Nt | runs | empty | records / possible |
  |---|---|---|---|
  | F1 and F2, all coarse Nt | — | 0 | 100 % written |
  | F3 sindecay A4 | 32 | 28 | 4 / 32 |
  | F3 sindecay A8 | 32 | 24 | 32 / 160 |
  | F3 smooth A4 | 32 | 29 | 3 / 32 |
  | F3 smooth A8 | 32 | 8 | 91 / 160 |
  | F3 smooth B6 | 24 | 24 | 0 / 72 |
  | F3 smooth B12 | 24 | 1 | 61 / 216 |
  | F3 steep A4 | 64 | 64 | 0 / 64 |
  | F3 steep A8 | 64 | 38 | 107 / 320 |
  | F4 A4 | 48 | 48 | 0 / 48 |
  | F4 A8 | 48 | 46 | 6 / 240 |
  | F4 B6 | 2 | 2 | 0 / 6 |
  | F4 B12 | 2 | 2 | 0 / 18 |
  | F6 A4 | 64 | 29 | 35 / 64 |
  | F6 A8 | 64 | 19 | 193 / 320 |

  - Total at M = 128: **362 empty runs of 1,156**, 0 failed.
  - All M: the convection CFL ∝ h/dx grows with M, so each larger M is expected to lose at least as many. Estimate
    ≈ 1,500–1,800 empty runs of 14,450, about 11–12 %. That is not measured; the ORCD pilot counts it with
    `qc` (`empty` column).
  - Loss of possible records from the coarse steps alone, at M = 128: F3 ≈ 4 %, F4 ≈ 5 %, F6 ≈ 2 %. Larger Nt lose a
    few more; e.g. F3 sindecay a = 1.5 at Nt = 16 is also empty.
- **QC rule.** Empty runs do NOT count toward the "> 2 % dropped" stop rule. That rule counts `clean()` drops among the
  records that were written, and an empty run writes none.
  - Before this fix `qc` showed them as plain "done".
  - Now `qc` counts them as done but lists them as **empty**, per (family, M) and by label.
  - It also prints, per family, "records X of Y possible (Nt − 3 per finished run); Z steps rejected and redone by
    substeps", so the shortfall is visible next to the 2 % rule.
- **Consequence.** In F3/F4/F6, the coarse (family, M, Nt) buckets of the D.3 balance table will be empty or thin. This
  is likely part of the trainer's balanced-subsample shortfall. Whether that is acceptable, or whether the first-step
  rule after a redo (`rhem2.py:279` + `rhem3.py:193-197`) should change, is a question for Sanaa. I changed nothing.

## Chunk interface = benchmarker's
- A task runs `OFFSET + STRIDE·SLURM_ARRAY_TASK_ID`, with STRIDE defaulting to 1.
- A manual `SPLIT=val OFFSET=0 sbatch --array=0-23 --mem=4G scripts/orcd_generate.sbatch` is therefore the same
  interface as `scripts/orcd_benchmark.sbatch` / `benchmark/group.py` (OFFSET + array id).
- The submit mode only adds STRIDE = 5 on train, to keep the 8G M = 1024 tasks in their own chunks.

## Open / for others
- **Retry and determinism.** A deterministic scheme failure will fail again on every resubmit. The cost is one setting's
  time per resubmit. `qc` lists these runs and they belong in the C report as findings.
- **`clean()`** still does not test u > 0. This is moot now that rejected steps leave no record.
- **For Sanaa:** the zero-record coverage gap in F3/F4/F6 (above).
- **No code stamp.** `meta.json` still has no code sha (lesson L017); it is waiting on the git-tracking ruling.
- **Stale README line.** The README Quick start still says "37 tests"; the suite now has 62 collected (49 run here).
- **Other owners' scripts.** `orcd_train.sbatch` / `orcd_benchmark.sbatch` need the same VENV/HOI_ROOT guards (trainer and
  benchmarker own them). `orcd_train` should call `leak_audit --on-disk`, which now fails on an empty root.

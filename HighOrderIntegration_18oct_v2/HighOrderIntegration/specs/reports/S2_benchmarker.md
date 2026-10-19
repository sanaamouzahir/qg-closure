# Stage 2 report — benchmarker, 2026-10-18

Laptop only. No submissions, no commits. cwd = repo root `HighOrderIntegration/`. Outputs in
`<scratch>\hoi_benchmarker` (`<scratch>` = `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-HighOrderIntegration-18oct-v2\ef504f8c-40f7-472b-93eb-f90be56f28a3\scratchpad`);
helper scripts in `<scratch>\bm_scripts\` (hoi.py sets `HOI_ROOT=\\?\<scratch>\hoi_benchmarker`, see B report); originals of
every edited file in `<scratch>\bm_scripts\orig\`.

tests: `46 passed in 1440.67s (0:24:00)` (`python tests/run_tests.py`, pytest path, after my edits; includes my 3 new `test_row[SANAA5-ML-clean_N16_*]`; the suite has since grown to 62 collected with other agents' new test files ; their non-regression files re-run after my edits: `tests/test_data_pipeline.py test_models_jax.py test_records_rejected.py test_splits_and_naming.py` → `12 passed, 13 skipped in 155.00s` — the skips are in test_models_jax.py, no JAX on the laptop)

## Files changed (owned files only)
| file | change |
|---|---|
| `HighOrderIntegration/benchmark/group.py` | **NEW** — replaces the sbatch heredoc (and run_group.sh's logic): `count`, `list`, `run <index>`, `all` |
| `scripts/orcd_benchmark.sbatch` | rewritten: `mit_normal`, VENV, HOI_ROOT default + `/` refusal, OFFSET + array index, calls group.py |
| `HighOrderIntegration/benchmark/compare.py` | 3-D column, steady 3-D, wall beside cost, `[stab]`/`[floor]` markers, several refs, T in the setting key |
| `HighOrderIntegration/ml/validation/evaluate.py` | (family, M, Nt) keys, finite guards + `skipped` column, shape-built loader, channel subset, comma splits, `--out` CSV |
| `HighOrderIntegration/integrators/registry.py` | 2 new keys appended after the dict (no existing line touched; `PRODUCTION` unchanged) |
| `tests/test_regression.py` | 3 new `SANAA5-ML-clean` rows appended to `ROWS` (existing rows unchanged) |
| `specs/DECISIONS.md` | 3 lines appended (2 registry keys, the ladder definition) |
| `specs/reports/B_reading_benchmarker.md` | line numbers corrected (my first version took some from a multi-file `cat -n`) |

No change to `io/records.py`, `benchmark/protocols.py`, `benchmark/cost.py`, `benchmark/run.py`, `scripts/run_group.sh`.

## Fixed defects (symptom -> cause -> fix -> path)
1. **Benchmark array size.** `--array=0-99` fixed; T5 × 8 schemes = 288 pairs → 188 silently not run, T2 = 48 → tasks
   48-99 crash. Cause: hard-coded range. Fix: array always given on the command line from
   `python3 -m HighOrderIntegration.benchmark.group count <G> "<schemes>"`; `#SBATCH --array=0-0` placeholder; index =
   `OFFSET + SLURM_ARRAY_TASK_ID` (chunks ≤ 400 for MaxSubmitJobs = 500, usage in the header); an out-of-range index exits 1
   with the pair count. [scripts/orcd_benchmark.sbatch, benchmark/group.py]
2. **Benchmark ladder.** `ladder(Nmin=lad[0], Nmax=lad[-1])` doubled from 4: the interleaved 6/12/24/48/96 never ran and
   LADDER_ALL groups stopped at Nt = 64. Fix: `group.run_pair` runs the setting's own splits.py ladder, ascending, one
   `protocols.run_one` per Nt (frozen rules unchanged), the protocol's FLOOR stop rule kept. Resumable: an existing row
   file is read, not rerun. Logged in DECISIONS.md (protocols.py docstring still says "doubling": ratification asked).
   [benchmark/group.py]
3. **Venv / root / partition.** No venv activation, `<CPU_PARTITION>` placeholder, `HOI_ROOT=$SCRATCH/...` with
   `$SCRATCH` unset → `/HighOrderIntegration` (S2_launcher.md). Fix: `VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}`
   sourced; `--partition=mit_normal`; `HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}`, refused if
   `realpath -m` gives `/` or empty; `set -euo pipefail`; GROUP/SCHEMES required; unknown scheme exits 1 before any run.
   [scripts/orcd_benchmark.sbatch]
4. **Heredoc payload** (L017) → module `benchmark/group.py`, linted and importable. [benchmark/group.py]
5. **No 3-D currency, no wall time in tables.** compare.py printed only `cost` (1-D). Fix: per target C1d, C3d, steady1d,
   steady3d, wall_s; speed-up in both currencies against each ref (`refs` = comma list). Wall is measured seconds at the
   same target, labelled "recorded beside the cost, never used as a cost". [benchmark/compare.py]
6. **3-D steady cost not reconstructable.** `cost_start` is in the 1-D currency (base.py:97). Fix without touching
   protocols.py / io/records.py: `group.run_one_counted` wraps the registry constructor for the one call, snapshots `nMAC`
   at the end of `practical_start`, and adds two row fields: `nMAC_start` and
   `cost_start3d = cost_start − 2·nMAC_start/(30n) + 2·nMAC_start/(3000n)`. `write_row` writes every key, so no records.py
   change was needed. compare.py: `steady3d = max(cost3d − cost_start3d, 1)·N/nsteps`; for rows without the field
   (benchmark.run CLI) it uses `cost_start` only when `nMAC = 0` (currencies coincide), else '—'. One-step schemes have no
   `practical_start` call in the ramp (base.py:87-93) and no ML → 0. Measured: SANAA5-ML-clean F1 M=64 Nt=8:
   `nMAC_start = 0`, `cost_start3d = cost_start = 816.8` (ML MACs only in `_step_core`, rhem3.py:118/220).
   [benchmark/group.py, benchmark/compare.py]
7. **`*` read as a stability limit.** cost.py's 'stability-limited' = "coarsest stable ladder point meets the target".
   Fix (compare.py only; cost.py untouched): `[stab]` when a coarser step of the same ladder ran and failed, `[floor]`
   when no coarser step was run (the ladder's coarsest step sets the cost — SANAA's usual case); legend in the table
   header; markers also on the speed-up line for either scheme. [benchmark/compare.py]
8. **Settings merged across T.** Key now `physics__N<M>_t<T>`. [benchmark/compare.py]
9. **NaN-truthy cell formatter** (`if not v`, L016) → `_fin(v)` (None / non-finite → '—'). [benchmark/compare.py]
10. **evaluate.py grouped by (family, Nt).** Now (family, M, Nt); M from the record label (`parse_label(...)['N']`,
    datasets.py:32 puts `label` in record_fields), fallback `un.size`. [ml/validation/evaluate.py]
11. **No finite guard** (verifier D10). Non-finite feature / target / prediction (estimator), channel / sQ / ratio
    (predictor) → record skipped and counted in a `skipped` column; an empty cell is NaN with count 0, never a NaN mean
    over good records. [ml/validation/evaluate.py]
12. **Own predictor loader** (3 archs, all 10 channels; estimator hard-coded 9-16-16-1). Fix: `load_net(name)` builds a
    `models.Net` from the saved parameter shapes (Dense for 2-D W, Conv1dP for 3-D W; tanh hidden, linear output — the
    stacks rhem3.py:28-32 builds), checks every shape (no silent `zip` truncation in `Net.load`), and the predictor uses
    `meta['channels']`. No shared loader exists in models.py (not my file); this one is architecture-agnostic.
    [ml/validation/evaluate.py]
13. **No SANAA5-ML-clean reference rows** for D.5.3. Added 3 rows (heater, hot spot, S1, Nt = 16; err to full precision →
    1e-6 relative tolerance; cost to 0.1 f-eq, checked within 1.0 by the existing assert). [tests/test_regression.py]

## Proofs
**evaluate.py before/after on the shipped nets** (`python <scratch>\bm_scripts\eval_before_after.py`: original file
imported from `orig/` vs the edited one, same cleaned records = `data_legacy/legacy_val_clean` + a `val` probe of F3/F4/F6 at
Nt 4, 8, all M = 128, generated with rHEM3 on the laptop). Max |after − before| over every cell:

**max |after − before| over all cells of all four nets (estimator3, estimator3_clean, predictor3_small_h3, predictor3_small_h3_clean): 0.000e+00** — 31 records (F1 12, F2 4, F3 11, F6 4); the two 18 Oct nets give the same zero difference (full file: `<scratch>\hoi_benchmarker\eval_before_after.md`). F4 and F3-sindecay probe runs finished with 0 records at Nt 4, 8 (see discrepancies).

### estimator3_clean

| family | M | Nt | rms before | max before | count before | rms after | max after | count after | skipped after | max abs diff |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 128 | 4 | 0.207996 | 0.299597 | 3 | 0.207996 | 0.299597 | 3 | 0 | 0.0e+00 |
| F1 | 128 | 6 | 0.126873 | 0.339185 | 9 | 0.126873 | 0.339185 | 9 | 0 | 0.0e+00 |
| F2 | 128 | 4 | 0.0590798 | 0.0590798 | 1 | 0.0590798 | 0.0590798 | 1 | 0 | 0.0e+00 |
| F2 | 128 | 6 | 0.0343544 | 0.0496138 | 3 | 0.0343544 | 0.0496138 | 3 | 0 | 0.0e+00 |
| F3 | 128 | 8 | 0.24581 | 0.373176 | 11 | 0.24581 | 0.373176 | 11 | 0 | 0.0e+00 |
| F6 | 128 | 8 | 0.0274495 | 0.0438675 | 4 | 0.0274495 | 0.0438675 | 4 | 0 | 0.0e+00 |

### predictor3_small_h3_clean

| family | M | Nt | median ML/rat before | max ML/rat before | median quintic/rat before | count before | median ML/rat after | max ML/rat after | median quintic/rat after | count after | skipped after | max abs diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 128 | 4 | 0.997461 | 1.04711 | 6.14902 | 3 | 0.997461 | 1.04711 | 6.14902 | 3 | 0 | 0.0e+00 |
| F1 | 128 | 6 | 1.08485 | 5.92617 | 5.61129 | 9 | 1.08485 | 5.92617 | 5.61129 | 9 | 0 | 0.0e+00 |
| F2 | 128 | 4 | 3.13134 | 3.13134 | 12.6789 | 1 | 3.13134 | 3.13134 | 12.6789 | 1 | 0 | 0.0e+00 |
| F2 | 128 | 6 | 3.17681 | 3.33244 | 12.0961 | 3 | 3.17681 | 3.33244 | 12.0961 | 3 | 0 | 0.0e+00 |
| F3 | 128 | 8 | 0.683027 | 1.06305 | 1.96497 | 11 | 0.683027 | 1.06305 | 1.96497 | 11 | 0 | 0.0e+00 |
| F6 | 128 | 8 | 0.660717 | 0.764454 | 0.60491 | 4 | 0.660717 | 0.764454 | 0.60491 | 4 | 0 | 0.0e+00 |



**Loader on every arch the scheme accepts** (`<scratch>\bm_scripts\eval_loader_check.py`; random weights saved in the
numpy format to a scratch HOI_MODELS; forward on random (3, 10, 64) input):
```
tiny2 : max|eval - scheme| = 0.0e+00, max|eval - saved| = 0.0e+00
tiny  : max|eval - scheme| = 0.0e+00, max|eval - saved| = 0.0e+00
small : max|eval - scheme| = 0.0e+00, max|eval - saved| = 0.0e+00
small3: max|eval - scheme| = 0.0e+00, max|eval - saved| = 0.0e+00
mid   : max|eval - scheme| = 0.0e+00, max|eval - saved| = 0.0e+00
predictor guard: {('F1', 64, 8): (55.33, 55.33, 29.00, 1, 1)}   # one good + one record with inf -> count 1, skipped 1
estimator guard: {('F1', 64, 8): (3.699, 3.699, 1, 1)}           # one good + one with NaN alpha -> count 1, skipped 1
```
("scheme" = the net `RHEM3(..., pred='ml3', pred_model=...)` builds; the old evaluate.py would have raised KeyError on
small3 / mid.)

**group.py + compare.py smoke** (`<scratch>\bm_scripts\smoke_group.py`, group SMOKE, F1 M=64, ladder 4, 6, 8; schemes
SANAA5-ML-clean, ARK3, BDF4): rows written, second ARK3 pass reads all three rows ("kept"), direct `run_one` Nt=8 gives the
same err/cost as the group row (err 2.183785790e-04, C 1119.17, C3d 1065.54, cost_start 816.8). Row fields:
`ARK3 cost 230 cost3d 230 cost_start 115 nMAC_start 0 cost_start3d 115`; `SANAA5-ML-clean ... 1119.17 1065.54 816.8 0 816.8,
nMAC 52000`. Pair counts with 8 schemes: T0 72, T1 208, T2 48, T5 288, T6 48, val 192.
sbatch dry run (bash, fake venv, laptop): out-of-range OFFSET → group.py exit 1 "index … out of range: … 12 pairs";
`HOI_ROOT=/` → "refusing", exit 2; GROUP unset → exit 1; unknown scheme → exit 1. (The dry run created an empty
`logs/` in the repo; removed.)

## Registry keys (DECISIONS.md lines appended 17:40)
```python
REGISTRY['SANAA5-ML-jaxlegacy'] = ... est_model='estimator3_jaxlegacy', pred_model='jaxlegacy'   # models/estimator3_jaxlegacy, models/predictor3_jaxlegacy
REGISTRY['SANAA5-ML-v2']        = ... est_model='estimator3_v2',        pred_model='v2'          # models/estimator3_v2, models/predictor3_v2
```
All other options = `SANAA5-ML-clean` (hybrid, L_at iterate, est_check 32, first_step estimate, E1 0.2).
**Trainer coordination:** S2_trainer.md does not exist yet; names follow `orcd_train.sbatch` (`estimator3_${NAME}`,
`predictor3_${NAME}`) with NAME = `jaxlegacy` / `v2`. The trainer must save to those folders and write predictor meta
`arch` ∈ {tiny2, tiny, small, small3, mid}, `channels`, `macs_per_point`; estimator meta `mu`, `sd`, `macs`
(rhem3.py:24-33). Constructing either key before its nets exist raises FileNotFoundError at scheme construction (no
silent fallback).

## Discrepancies logged (not fixed: not my files / pending)
- **"within 1 %" (DECISIONS.md:14, REVIEW_18OCT.md row 7, README):** row-wise at Nt = 16, SANAA5-ML-clean vs SANAA5-ML is
  **+3.5 % cost / −3.1 % err on S1** (1750.62 vs 1691.82; 1.5606e-06 vs 1.6100e-06), +1.3 % cost on the hot spot
  (1485.72 vs 1466.22), heater identical cost, −0.14 % err. True for cost-at-error tables at best, not row by row. Not
  edited.
- **test_regression.py:2 docstring says "cost within 0.1 f-eq"; the assert is `<= 1.0` (:23).** Not changed; the new
  rows inherit the 1.0 tolerance.
- protocols.py docstring describes the doubling ladder; group benchmarks now use the splits ladder (DECISIONS line,
  ratification needed). `scripts/run_group.sh` (not mine) still doubles — use `python -m HighOrderIntegration.benchmark.group all <G> "<schemes>"` instead.
- `[floor]` vs `[stab]` lives in compare.py only; cost.py's label string 'stability-limited' is unchanged (cost.py is not
  in my file list).
- Windows only: `os.makedirs` cannot recurse through a `\\?\` root (needs the parent dirs pre-created). Linux unaffected.
- evaluate.py's finite guard does not catch the trainer's sQ-floor risk (finite but huge channels at s_Q = 1e-300): a
  uniform synthetic record gives ratio 55 (above). A magnitude filter would be a declared change; not done.
- Probe generation (rHEM3, M = 128, Nt 4 and 8): F4 r3 a1.45 and F3 sindecay m2.5 finished with **0 records** at both Nt; every F3/F4/F6 Nt = 4 run had 0 records (F1/F2 Nt = 4: 1 record each — one scheme step after the 3-level start). Datacoder's domain (records of substep-fallback / rejected steps); flagged, not investigated.
- The `estimator3` and `estimator3_clean` before/after columns are identical — consistent with the trainer's finding that
  the two weight files are bitwise equal.

## Next stage (benchmarker)
Commands on ORCD (after trainer delivers nets and datacoder delivers records):
`python3 -m HighOrderIntegration.ml.validation.evaluate val --estimator estimator3_v2 --predictor predictor3_v2 --out <HOI_ROOT>/results/tables/eval_val_v2.csv` (and T1, T2, T5; T3 parked, T6 excluded);
benchmark: `N=$(python3 -m HighOrderIntegration.benchmark.group count T1 "$SCHEMES")` → sbatch per header usage; tables:
`python3 -m HighOrderIntegration.benchmark.compare T1 SANAA5-ML-v2 ARK3,ROS3P,BDF4,ETDRK4,EXPRB43,SDIRK3,SANAA5-ML-clean`.

## Follow-up (Sanaa ruling: per-setting ladders ratified)
- specs/DECISIONS.md:39 (one line, 18:30, not duplicated): RATIFIED — a setting's benchmark ladder is its own splits.py
  ladder (A, B or ALL + group extras), ascending, FLOOR stop rule; supersedes the doubling description in
  benchmark/protocols.py, which stays frozen and unedited.
- scripts/run_group.sh now calls `python3 -m HighOrderIntegration.benchmark.group all <G> "<schemes>"` (or `run <G>
  "<schemes>" <index>`): one ladder code path for the serial and the array job. `bash -n` OK.
- Full suite, every agent's tests (62 collected): `49 passed, 13 skipped in 553.23s (0:09:13)` — the 13 skips are
  `tests\test_models_jax.py:17: jax not installed` (laptop). Log: <scratch>\hoi_benchmarker\tests_s2c.log.

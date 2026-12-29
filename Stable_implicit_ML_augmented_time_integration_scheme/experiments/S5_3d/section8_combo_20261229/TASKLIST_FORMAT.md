# Task-list format of the combo job (section8_combo_20261229)

One job, one L40S, many parallel tasks. The pool driver `s8_combo.py` reads every task-list file, merges them, and runs the
tasks in parallel. A new campaign joins the job by adding ONE file (and merging the branch that holds its code). Nothing
else changes.

## 1. Files

- Folder: `experiments/S5_3d/section8_combo_20261229/tasks/` (in the deployed tree). The driver also writes the lists it
  generates for the built-in campaigns (L_ref Phase B, Phase C, cheaper, Stage 4) into `<COMBO ROOT>/tasks/` at plan time,
  in this same format.
- Name: `tasks_<NN>_<campaign>.txt`
  - `<NN>`: two digits, the priority group. Lower runs first. The built-in lists use 10 to 60. SPEC_2 uses **90**
    (`tasks_90_spec2.txt`): the end of the list.
  - `<campaign>`: letters, digits, `-`; unique. The task id in all records is `<campaign>:<task_name>`.
- Inside a file, the line order is the start order (after dependencies). Tasks of a lower NN always start before tasks
  of a higher NN when a slot frees.

## 2. Lines

```
# comment                                   (ignored; blank lines too)
#@ ROOT <path>                              campaign output root; absolute, or relative to the combo ROOT. Required, once.
#@ ENV KEY=VAL [KEY=VAL ...]                environment for EVERY task of this file (e.g. S8_CHEAP=on S8_PRICE_FPAIR=on)
<task_name> [KEY=VAL ...] <entry> <args...>
```

- `<task_name>`: letters, digits, `_ . -`; unique in the file.
- `KEY=VAL` tokens: every token right after the name that matches `[A-Z][A-Z0-9_]*=...`. The first token that does not
  match is the entry. No spaces and no commas inside a value (`;` separates list items).
- `<entry>`: a python file, path relative to `S5_CODE_ROOT` (the deployed tree), e.g.
  `experiments/S5_3d/section8_20261228/s8_cheap.py`. Run as `<venv python> -B <S5_CODE_ROOT>/<entry> <args...>`, cwd
  `S5_CODE_ROOT`, stdout + stderr appended to `<ROOT>/log/<task_name>.log`.
- `<args...>`: passed as given, after these placeholders are replaced:

| Placeholder | Value |
|---|---|
| `{ROOT}` | the campaign root (`#@ ROOT`) |
| `{OUT}` | the task's output folder (key `OUT`, made absolute) |
| `{CODE}` | `S5_CODE_ROOT` |
| `{PRICES}` | the campaign's price folder: `{ROOT}/prices` for the start set, `<COMBO ROOT>/prices_end/<campaign>` for the end-of-job set |
| `{REFDIR}` | the Stage 3 reference folder (`.../section8_stage3_20261228/run_2_L0mu/ref`, read only) |
| `{SET}` | `start` or `end` (price tasks only) |

### Keys the driver reads (all other KEY=VAL go into the task's environment)

| Key | Meaning | Default |
|---|---|---|
| `OUT=<dir>` | the task's output folder, relative to `{ROOT}` (or absolute) | **required** |
| `DONE=<p>[;<p>...]` | done markers, relative to `{OUT}` | `end.json` |
| `AFTER=<name>[;<name>...]` | start only after these tasks are done (`<name>` in the same file, or `<campaign>:<name>`) | none |
| `EST=<s>` | wall seconds ALONE on the card (for the deadline fit and the estimate) | 600 |
| `LANE=2d\|3d` | 2-D tasks share the many 2-D lanes; 3-D tasks get the few 3-D lanes and more GPU memory | `2d` |
| `PHASE=price` | a price task: run in Phase 0, one at a time, alone on the card, at the job start AND again at the job end (`{PRICES}` / `{SET}` change) | a pool task |

## 3. Done marker, resume, failure

- A task is done when ALL its done markers exist (default `{OUT}/end.json`). Done tasks are skipped on every segment
  start (resume after a requeue).
- The entry must write its done marker LAST, only for a terminal result, and must never overwrite an existing one.
- A task that exits without its marker (crash) is retried in a later segment; after 2 such failures it is given up, and
  the tasks that come `AFTER` it are skipped. Both are listed in `<COMBO ROOT>/done/pool_*.json`.
- Before a rerun, a task folder that has files but no done marker is COPIED to `<COMBO ROOT>/partial/` (never deleted or
  moved).
- Deadline: the driver exports `S8_DEADLINE` (job end - 15 min, epoch s). A task should stop cleanly before it (exit code
  4, no marker). At job end - 8 min the driver sends SIGTERM to tasks still running. A task is not started unless
  `1.5 x 1.5 x EST` fits before the deadline (except in the first 10 min of a segment).

## 4. Ladders (sequential rungs)

- A ladder is ONE task. Its entry runs the rungs in order and applies the stop rule itself (as `s8_cheap.py ladder` does).
  Its done marker is the file the ladder writes when it stops, e.g. `DONE=ladders/K2_H1.json`. Each rung writes its own
  `end.json` in its own folder, so a ladder cut by the deadline resumes at its first rung without `end.json`.
- Ladders run in parallel with each other. Rungs of one ladder never run in parallel.
- Rungs as separate tasks are also possible: chain them with `AFTER=`; then the entry of a rung must itself read the
  ladder's state and, if the ladder has stopped, write its `end.json` with status `not_run_ladder_stop` and exit 0.

## 5. Environment the driver gives every task

- The common block of the section 8 jobs: `il2_env.sh` (S5_SOLVE_TOL = 1e-12, deterministic XLA ops), `JAX_ENABLE_X64=1`,
  `RCS_NO_POOL=1`, `PYTHONFAULTHANDLER=1`; `S5_CODE_ROOT`.
- `IL_DATA_ROOT={ROOT}/il_data`, `JAX_COMPILATION_CACHE_DIR={ROOT}/jax_cache`.
- `S8_COEF` (Stage 3 `inputs/coefficients_stage2.json`), `S8_HERM_OPTS_JSON` (`inputs/herm_scheme_options.json`),
  `S8_REFDIR` (= `{REFDIR}`), `S8_COEF_SRC` / `S8_COEF_SHA256` (Stage 2 `report/coefficients.json`); all read only.
- `S8_COMBO_ROOT`, `S8_COMBO_CAMPAIGN_ROOT` (= `{ROOT}`), `S8_COMBO_TASK_OUT` (= `{OUT}`), `S8_COMBO_PRICES`
  (= `{PRICES}`), `S8_DEADLINE`.
- Pinning: `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, `XLA_FLAGS` += `--xla_cpu_multi_thread_eigen=false
  intra_op_parallelism_threads=1`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `XLA_PYTHON_CLIENT_MEM_FRACTION` = 0.04 (2-D
  lane, 1.8 GB) or 0.12 (3-D lane, 5.5 GB); 0.5 for price tasks (alone).
- Then the file's `#@ ENV` values, then the task's own `KEY=VAL` values (later wins).
- Not set unless a list sets it: `S8_LREF`, `S8_PART`, `S8_CHEAP`, `S8_PRICE_FPAIR`, `S8_CHEAP_PRICES`, `S8_PRICES_DIR`.

## 6. Records the driver adds

- `combo_stamp.json` beside every new `end.json` under `{OUT}`: GPU model, node, job, segment, width, `wall_shared=1`
  ("C uses the Phase 0 alone prices, never this wall").
- `<COMBO ROOT>/log/pool_rc.jsonl`: per task rc, wall, peak host RSS, peak GPU memory.
- Work C must come from the Phase 0 prices (`{PRICES}`), never from a wall measured in the pool.

## 7. Example (SPEC_2 style)

```
#@ ROOT /orcd/scratch/orcd/010/sanaamz/herm_partI_cheaper_20261229/spec2_run_1
#@ ENV S8_CHEAP=on S8_PRICE_FPAIR=on S8_CHEAP_PRICES={ROOT}/prices
price_K2 OUT=prices DONE=prices.json PHASE=price EST=240 experiments/S5_3d/section8_20261228/s8_cheap.py price --case K2 --out {PRICES}/..
A4_B1 OUT=tests/A4_B1 DONE=T3.json EST=150 experiments/S5_3d/section8_20261228/s8_cheap.py t3 --arm B1 --out {OUT} --root {ROOT}
K2_B1 OUT=ladders DONE=K2_B1.json AFTER=A4_B1 EST=3000 experiments/S5_3d/section8_20261228/s8_cheap.py ladder --case K2 --arm B1 --out {ROOT}
```

(`#@ ENV` values may use `{ROOT}`.)

# Task-list format of the combo job (section8_combo_20261229)

One job, one L40S, many parallel tasks. The pool driver `s8_combo.py` reads every task-list file, merges them, and runs the
tasks in parallel. A new campaign joins the job by adding ONE file (and merging the branch that holds its code). Nothing
else changes.

## 1. Files

- Folder: `experiments/S5_3d/section8_combo_20261229/tasks/` (in the deployed tree). The driver also writes the lists it
  generates (SPEC_3_rev2 grid, Phase B leftovers, re-pricing) into `<COMBO ROOT>/tasks/` at each segment start, in this
  same format (an existing list file is never rewritten).
- Name: `tasks_<NN>_<campaign>.txt`
  - `<NN>`: two digits, the priority group. Lower runs first. SPEC_3_rev2 section 4 order: 15 gridprep (prices, K4 case
    + reference, test gates), 20 G1+G2 on K2 then K1, 30 G1+G2 on K4 then K3, 40 G3, 50 G4+G5 HERM(3,1) and G6, 60 G4+G5
    new members, 70 Phase B leftovers, 80 re-pricing, 95 budget reruns (appended after the pool). (29 Dec revision: the
    SPEC_2 runs are grid cells now; no separate 90 list.)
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
| `{PROOT}` | price tasks: `{ROOT}` for the start set, `<COMBO ROOT>/prices_end/<campaign>` for the end-of-job set (other tasks: `{ROOT}`) |
| `{PRICES}` | `{PROOT}/prices` |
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
| `PHASE=price` | a price task: run in Phase 0, one at a time, alone on the card, at the job start AND again at the job end (`{PROOT}` / `{PRICES}` / `{SET}` change; `OUT` is relative to `{PROOT}`) | a pool task |
| `PHASE=alone` | run in Phase 0 at the job start only, one at a time, alone on the card (case data, references, tests) | a pool task |
| `GATE=1` | a test: its first DONE marker is a json that must hold `"ok": true`; done but not ok = FAILED, and every task that comes `AFTER` it is skipped and listed | off |
| `PCOPY=<f>[;<f>...]` | price tasks: files copied (never moved) from `{ROOT}` into the end-set `{PROOT}` before the end run (e.g. a plan.json the entry needs) | none |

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
price_K2 OUT=prices DONE=prices.json PHASE=price EST=240 experiments/S5_3d/section8_20261228/s8_cheap.py price --case K2 --out {PROOT}
A4_B1 OUT=tests/A4_B1 DONE=T3.json EST=150 experiments/S5_3d/section8_20261228/s8_cheap.py t3 --arm B1 --out {OUT} --root {ROOT}
K2_B1 OUT=ladders DONE=K2_B1.json AFTER=A4_B1 EST=3000 experiments/S5_3d/section8_20261228/s8_cheap.py ladder --case K2 --arm B1 --out {ROOT}
```

(`#@ ENV` values may use `{ROOT}`.)

## 8. Switches in the combo ROOT (29 Dec, SPEC_3_rev2)

- `ROOT/TREE_NEXT.txt`: the full sha each NEW segment runs (`s5_trees/<sha8>`). Written by the submit script; rewritten by
  main ONLY after a guarded deploy (DEPLOY OK) and a tree check of a newer merged tree. Finished tasks are skipped, and
  the start prices stay valid across segments (the end set re-measures them).
- `ROOT/GRID_ON`: the SPEC_3_rev2 grid groups switched on, e.g. `20 30` (15 gridprep comes with any group). Main adds a
  group only after its code is merged on the combo branch, its gates pass, the bit-identity tests pass on the merged tree
  and the tree is deployed. Each segment re-reads it; existing list files are never rewritten.
  30 Dec (the laptop tests move to the cluster): group 66 = the G7 gates (`tasks_66_g7gates.txt`: partial fractions +
  L_lambda0 solves, A4, the L_ref A3 identity pair, the locked identity pair, HERM(3,1)/RL pre OFF bit-identical to
  9d3b20cd; s8_locked.py grid-test + s8_g7gates.py pair), loaded with 65 or on its own; every group-65 ladder is AFTER all
  five (a failed or given-up gate skips them, listed). Group 67 = the q measurement (`tasks_67_qfix.txt`, s8_qfix.py;
  ROOT `qfix`), independent. 65 / 66 / 67 are OFF until listed here.
- `ROOT/EXPECT_MORE`: present = code still pending. When no task is left, the segment writes interim tables and ends
  WITHOUT requeue (no idle segments); main resubmits `--resume` after the next deploy. Main removes the file when the
  grid is complete; the next segment with no task left then runs the end price set and the final post.

## 9. Grid entry contract (s8_combo_grid.py; the member / rule-set / L_lock agents implement it)

```
<ENTRY> grid-ladder --name NAME --case K1|K2|K3|K4 --scheme HERM31|HERM33|HERM44|HERM71|SBDF4|SBDF5|AdamsPade5_i|ARK4|ARK5|ETDRK4
                    --lin Lref|LD|Llock|Lfrozen --rules RL|R1|R2|none --tol TOL --budget B --rungs B12|C18|S3 --out ROOT
<ENTRY> grid-run    (the same flags; --rungs C<courant>: ONE rung, for the budget reruns) -> {OUT}/end.json
<ENTRY> grid-test --test spec|partA|rl_coef|a4_LD|frozen|pf --out DIR   -> DIR/test.json {"ok": ...}
```

- `ENTRY` default `experiments/S5_3d/section8_20261228/s8_cheap.py` (env `S8_GRID_ENTRY` at list time changes it).
- Rungs: B12 = the 12 Phase B rungs 0.16 ... 9.6 (N >= 8); C18 = the 10 Stage 3 rungs + 0.9 ... 9.6 (N >= 8); S3 = the
  10 Stage 3 rungs 0.028 ... 0.6 (N >= 20; K4 uses K2's). Stop rule of SPEC.md section 4.
- Every rung -> `ROOT/runs/NAME_C<courant>/end.json` (terminal; never overwritten). A rung that would pass the 20-min
  cap (`S8_CHEAP_MAX_RUN_S`) is skipped and recorded.
- When the ladder stops -> `ROOT/ladders/NAME.json` with `rungs: [{courant, status, budget_rejections, ...}]`. The driver's
  `budget` step reads `budget_rejections` and appends `tasks_95_budget.txt` (grid-run at B = 40 and 80).
- Exit 0 = stopped (done), 4 = deadline (resume), other = failure (retried once, then given up).
- Env given: `S8_CHEAP=on S8_PRICE_FPAIR=on S8_CHEAP_PRICES={ROOT}/prices S8_CHEAP_MAX_RUN_S=1200 S8_BLOCK_ALG=auto`
  (`pre` iff `S8_COMBO_GATES/partA/test.json` is ok, else `off`) `S8_COMBO_GATES={ROOT}/tests`.
- Gates: spec (SPEC.md tests on the card), partA (SPEC_2 A-T1..A-T4), rl_coef (SPEC_3 2.2 check of the HERM(3,1)
  coefficients), a4_LD (SPEC_2 Part B A4 on L_D), frozen (SPEC_3 G4 bit-identity of the predictor), pf (SPEC_3 2.5:
  partial fractions to 1e-13, A4 on L_lock for the new members).


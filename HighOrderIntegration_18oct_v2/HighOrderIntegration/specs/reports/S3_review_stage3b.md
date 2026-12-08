# S3 review, stage 3b: `git diff 7cc405a6 673d8444 -- HighOrderIntegration_18oct_v2`

Reviewer, fresh context, 2026-10-19. The diff has 44 files from 9 commits (LF, datacoder, trainer, benchmarker, plotter). Rulings: TEAM_BRIEF_stage3b_RULINGS_19oct.md, R1 to R9. Paths are relative to `HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/` unless they start with `tests/`, `scripts/` or `specs/`.

How it was checked: I read the code of every pass-1 hunk, plus protocols.py, test_campaign.py, the qc code in datasets.py, aposteriori.py, refcache.py, cost.py, group.py and the generate and train sbatch scripts. I checked that the record test groups share no setting (T1/T2/T3/T5/T6, using the jx venv). I read the trainer's laptop R1 logs (scratchpad `trainer_stage3b/acc_r1/{est,pred}.log`). I did not rerun the test suite.

## PASS 1: the code the acceptance marker hashes (ml/**, io/**, paths.py, coefficients.py). No HIGH; the acceptance run may start.

- **R1 curve rule** (`ml/training/acceptance_jax.py:204`): implemented exactly.
  - Onset is the first epoch where the CONTROL gap, max(train, val), exceeds 1e-12 (`:214`).
  - (a) Before onset, the numpy-JAX gap must be <= 1e-12 on both curves.
  - (b) From onset on, each curve's gap must be <= max(10 x control gap of the same curve, 1e-12).
  - The control is trained by the gate itself (`fixed_epoch`): `_ulp` (`:232`) applies np.nextafter to the gate's own `mj.init`, which is a flat list of float64 arrays, so that is valid. It uses the same data and the same batch-order generator as the JAX run, for both nets. The control is never read from outside.
  - NaN: one non-finite value fails the run; if no value is finite it raises, so no JSON is written and `mark` fails.
  - Bypass: none found. `compare` accepts the curves only when epochs == 50, tol == 1e-12 and the rule string equals `CURVE_RULE`. `mark` needs all three reports passed under the current fingerprint. `--no-gate` is still legacy-only.
  - The marker records onset, final gap and control gap, as R1 requires.
  - Laptop evidence: est onset None, max gap 4e-15, PASS. pred onset 21, max ratio after onset 0.21, PASS.
- **Test-data gate** (`ml/training/datasets.py:34`, `assert_role`): correct.
  - It covers `load`, `load_many`, `iter_records` (including the folders of `select`) and `load_for_training`.
  - It catches test groups by name and by path (realpath and normcase under DATA/test).
  - `load_for_training` refuses `role='eval'`. Only `evaluate.py:79` uses `role='eval'`. The tests cover a mixed list like `val,T1` and the path form.
  - The record test groups share no setting with each other, so the on-disk label audit cannot raise a false alarm.
- **Ablation filters**: early stopping cannot see test data, or M = 1024 under the `EXCLUDE_M` ablation.
  - `exclude_M` drops records before the subsample (`datasets.py:383`), and the same filter is applied to val (`train_estimator_jax.py:55`, `train_predictor_jax.py:41`).
  - `--families` restricts val in the same way.
- **paths.results_dir** (`paths.py:30`): it is the single builder of result paths. It checks the stage, the extension and the sub-folders. There are no stale one-argument callers. The marker stays in HOI_MODELS; the D5 reports move to results/training/{json,csv}/D5. Old D5 files in models/ are ignored, so the acceptance must be rerun, as planned.
- **P1-MED-a, ops** (`acceptance_jax.py:55`): the fingerprint hashes ALL of ml/**, including ml/validation/plots.py, aposteriori.py and evaluate.py. Any later edit there, even to plotting code, invalidates the marker. Freeze ml/** from the acceptance commit until training is launched.
- **P1-MED-b** (`datasets.py:48`, plus the `scripts/orcd_generate.sbatch` guard): T1/T2/T3/T5/T6 records can now be generated, and T3 uses the pre-v5 Banded back-end. R9 says test records must use v5 code, and only after Sanaa's data-done decision. This does not affect acceptance, which uses legacy data at M <= 1024 on Krylov. The supervisor must not submit any test-group split before v5 and R9.
- **P1-LOW-a**: with `FAMILIES=F1`, val is F1 only. The ablation's manifest val score is then not comparable with v2's. Compare ablations with evaluate.py per family.

## PASS 2: the rest

- **protocols.py (fd38f368): path routing only, LOW.** These are the only changes:
  - the `ladder` docstring paths;
  - `save_limit` builds its directory with `paths.results_dir('testing','json','limits',group)` instead of `os.path.join(paths.RESULTS,'limits',group)`;
  - `save_row` uses `paths.rows_dir(group)` instead of `paths.results_dir(group)`.

  No rule, number or logic changed. This still breaks the letter of R5 ("protocols.py is not touched again"). It was needed because the signature of `paths.results_dir` changed, so the supervisor should log the exception in DECISIONS.md. Do not revert.
- **tests/test_campaign.py, LOW.**
  - The benchmarker (d04c32fd) replaced the `'wall' in t` assertion with `'| wall |' not in t and '| dt_max | dt_stable_rung |' in t`. That follows R6 and M1 and checks more than before, not less.
  - The plotter (fd38f368) changed only the figure file paths to the R7 layout. Neither commit weakened a check, but neither file is the editor's own. Log it.
- **QC R3/R3b** (`datasets.py:200-250`): correct.
  - Any empty run in F1/F2 is a STOP.
  - At Nt >= 16, an empty run is allowed only in F3/F4, with nsubfb == nfirstest == nsteps, and a finer rung with records. Anything else is a STOP.
  - At Nt < 16, a finer rung must hold records. "Any finer rung" is a logged Sanaa ruling (DECISIONS.md:82).
  - A failed finer rung counts as 'none', so it is a STOP. The reason is derived from the counters when meta has none. The table is per (family, M, Nt). The full list is written to TSV.
  - **MED** (`datasets.py:280`): the `qc` exit code is non-zero only on STOP. Failed runs, missing runs and 'pending' verdicts all exit 0. Exit 0 does not mean the QC is green; the gate must also require failed == missing == 0 and no 'pending'.
- **Lane 4 (`ml/validation/aposteriori.py`)**
  - Metric definitions are sound:
    - err is rel L2 vs Radau at T, and inf when unstable;
    - d_final is normalised by ‖u_noML‖, and NaN when either run failed;
    - est is |log10(e_ML / e_exact)| over every ML-estimated step, from the est_check=1 twin, which does not move the trajectory (`rhem3.py:222` only appends to e_check);
    - every reduction filters non-finite values (L016 clean).
  - SANAA5-noML is the same option set with no network (the registry diff checks it; rhem3 defaults are est 'exact').
  - **MED (R9)**: `aposteriori.py:41` hard-codes KrylovRational, and `:83` writes predefined currencies (`c.cost(r_heat=...)`). R9 says lane 4 runs only on v5 code (banded + v5 cost measurement), with costs only through PRICES/reprice. Do not launch it as committed.
  - **LOW (L004 population)**:
    - `:63` silently skips non-finite predictor re-evaluations; count them in a `pred_skipped` column.
    - `:67` `pred_used` relies on bitwise equality of a recomputed uQ. It works today (dry-run counts > 0) but is fragile; a `used` flag in the record would be better.
- **Other changes, all LOW**:
  - refcache install refuses a cache whose meta differs (spec, n, T, rtol, atol, u0 sha, scipy/numpy versions). Good.
  - `cost.dt_max` is now the one reader of the bisected limit (fixes M1). The limit is kept on resumed pairs (fixes L2). `WALL_REPORTED=False` (R6). All correct.
  - T6 inexact-L records are allowed for evaluation only, and `leak_audit.audit` fails if train/val hold inexact L. This matches the logged Sanaa ruling.

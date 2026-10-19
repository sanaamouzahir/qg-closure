# Stage 2 report — trainer, 2026-10-18

The JAX port (spec D.1) is written and tested on the laptop (CPU jax). No ORCD use, no sbatch, no git.
- **Env.** System python 3.12 (numpy 2.5.1) for the numpy runs. For JAX, a scratch venv `<scratchpad>\jx` made with `--system-site-packages` (uv is not installed), with `jax[cpu]==0.11.2` (same version as the ORCD venv).
- **Path workaround.** It is created and called through the 8.3 path `C:\Users\mouza\AppData\Local\Temp\claude\C-A3E8~1\EF504F~1\SCRATC~1\jx`; the long path breaks pip on MAX_PATH.
- **Optimiser.** optax is not used: Adam is hand-written, so the code needs no API newer than the ORCD venv's.
- **Outputs.** Everything goes to `HOI_ROOT=<scratchpad>\hoi_trainer`. Nothing is written into the repo's `models/`, `data/` or `results/`.

```
tests: 62 passed in 1001.71s (0:16:41)   [jax venv: python tests/run_tests.py; <HOI_ROOT>\tests_s2_jax.log]
       (system python without jax: 49 passed, 13 skipped — the 13 are test_models_jax.py; benchmarker's run, S2_benchmarker.md:168)
```

## Files (all mine; only `datasets.py` is shared, and there I only appended)
| file | what |
|---|---|
| `HighOrderIntegration/ml/models_jax.py` (new) | Architectures (estimator; tiny2, tiny, small, small3, mid, medium, dilated, tiny5, linear) as layer specs. Also: `init` (numpy `default_rng`, bit-identical to models.py), `forward` (`x@W+b`; conv = wrap-pad + VALID `lax.conv_general_dilated`, no flip, rhs_dilation), `save`/`load` (numpy pickle format, strict count/shape/finite checks), hand-written Adam with **coupled** L2 on all arrays, and `fit` (the numpy loop). x64 is on at import. |
| `ml/training/train_estimator_jax.py` (new) | CLI = numpy + `--max-records K`, `--balance redistribute\|equal`, `--seed`, `--epochs`, `--numpy-perm`; comma splits. |
| `ml/training/train_predictor_jax.py` (new) | CLI = numpy + `--max-records`, `--balance`, `--seed`, `--epochs`; comma splits. |
| `ml/training/acceptance_jax.py` (new) | D.5 checks: `roundtrip`, `seeds`, `compare`, `mark` (writes `D5_ACCEPTED.json`), `check-marker`. |
| `ml/training/datasets.py` (APPENDED only, after the `__main__` block, CRLF kept) | `iter_records`, `bucket_of`, `balanced_subsample` + `SUBSAMPLE_POLICIES`, `load_for_training`, `by_folder`. |
| `scripts/orcd_train.sbatch` (rewritten) | Two modes, MODE=accept and MODE=train (see below). |
| `tests/test_models_jax.py` (new) | Round-trip for all 10 archs, init identity, Adam step identity, subsample policies. |

## Must-match behaviours — where each is done
- **Coupled L2, not adamw.** `g += wd·p` on every array, including biases (`models_jax.make_step`). Checked against `models.Adam` over 3 steps: max |Δp| < 1e-12 (`test_adam_step_matches_numpy`).
- **LR drop after epoch index 80, counted in epochs.** `lr *= 0.3` comes after the early-stop break. Adam's t is not reset (`models_jax.fit`).
- **Predictor val metric.** It is the unweighted mean over resolution groups of each group's MSE (`fit`: `np.mean(group_mse(...))`). The manifest also stores `val_mse_per_n`.
- **ewom=0.3 passed explicitly.** `build(recs, ewom=0.3)` in `train_estimator_jax.load_xy`. Features and targets come only from the numpy `build()` functions (lesson L004).
- **The numpy estimator's fixed shuffle seed.** `--numpy-perm` permutes with `default_rng(0)` whatever the seed, as numpy `train()` does (no `seed=` passed). The default is permutations from `--seed`; the manifest records `perm_seed`. The predictor uses one Generator(seed) for init and then every permutation, as numpy does.
- **Parameter order and transposes.**
  - Params are a flat list `[W1,b1,…]`, never a dict.
  - Dense W is (in,out); conv W is (cout,cin,k).
  - `check_params` raises on any count or shape mismatch, so nothing is silently broadcast.
- **No jax arrays in the pickle.** `save` converts with `np.array(..., float64)`. The test loads the file in a subprocess with `sys.modules['jax']=None`.
- **Finite-loss guard.** `np.isfinite` on every batch loss and on the val loss raises `NonFiniteLoss` with the epoch and batch. The predictor also aborts before training if any field has non-finite channels or targets; it does not filter them (filtering would be a behaviour change).
- **s_Q floor identical to numpy.** It is numpy's `pred_channels3` (1e-300), called unchanged via `train_predictor.build`. The manifest stores `target_absmax`.
- **Short last batch.** It is its own Adam step with its own mean. Val MSE is computed exactly in chunks (sum/count).
- **Per-epoch best-weights checkpoint.**
  - On each improvement, `weights.pkl` and a `manifest.json` with `complete: false` and `best_epoch` are written.
  - The final manifest has `complete: true`, `epochs_run`, `best_epoch` and `adam_steps`.
  - `history.json` holds the per-epoch (train, val) MSE.
- **Manifest fields.**
  - The numpy fields: name, kind, train, val, families, n_train, n_val, val_rms_log, val_max_log, macs, date.
  - For the predictor: size, val_residual_rms, macs_per_point.
  - Plus: `framework: jax`, jax_version, x64, seed, perm_seed, `subsample` (K, policy, seed, n_available, n_selected, n_buckets, pass-1 stats), `balance` (realised available/taken per bucket), val_info, optimiser settings, the leak-audit line and `git` {hash, tracked, dirty}.
  - Today `tracked: false`: the folder is not under git yet.
  - The estimator also reports `val_rms_log_clipped` (the inference clip); the acceptance metric stays the unclipped one.
- **Leak check inside the trainers.** A definition-level audit of the train/val splits plus every T group runs first; any overlap stops training.

## iter_records / balanced_subsample
- **`iter_records(split, families, per_setting, keys, clean_records, select, stats)`**
  - Streams one run folder at a time, in `load_many` order (splits as given, families and folders sorted).
  - Reads only folders whose meta says `finished: true` (L025), and reads each npz key **once** (`read_records` decompresses per record, 63× slower — B report D12).
  - Applies `clean()` per folder.
  - Adds M from `meta['M']` (never `un.size`; F5 is M+1), plus `split`, `_folder` and `_idx`.
- **`load_for_training`** works in two passes when K is given: an index of the clean records (reading un, um, u1 only), then `balanced_subsample`, then a stream of only the chosen records. Val is never subsampled.
- **`balanced_subsample(records, K, seed, policy)`**
  - Buckets are (family, M, Nt).
  - It is seeded and independent of input order: candidates are sorted inside each bucket by (split, label, _idx). This is checked by test.
  - The policy is pluggable: `'redistribute'` (**default**, ruling 18 Oct), `'equal'`, or any callable `(avail, K, rng) → {bucket: n}`.
- **Records each policy gives** (nominal train grid, Nt−3 records per run, 225 buckets, 390,030 records; `<scratchpad>\trainer_scripts\policy_counts.py`):

| K | equal | redistribute |
|---|---|---|
| 1e5 | 73,122 (95 buckets give all they have; max 445 per bucket) | 100,000 (115 buckets give all they have; max 661) |
| 3e4 | 26,149 | 30,000 |

- **End-to-end check** on legacy data, K=3000:
  - estimator, redistribute: n_selected 3000 of 12,898 over 25 buckets;
  - predictor, equal: 2354.
  - Manifests are complete and the balance tables are present (`<HOI_ROOT>\subs\*\manifest.json`).

## orcd_train.sbatch
- **Settings.** Partition `mit_normal_gpu`, `--gres=gpu:l40s:1` (override on the sbatch command line), 05:50:00, 8 CPUs, 64G. Thread variables are set to 1.
- **VENV** defaults to `/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env`. The script refuses to start without `bin/activate`.
- **Path defaults.** `HOI_ROOT=/home/sanaamz/scratch/HighOrderIntegration` ($SCRATCH is unset on ORCD), `HOI_DATA_LEGACY=$HOI_ROOT/data_legacy`, `HOI_MODELS=$SLURM_SUBMIT_DIR/models` (where the registry reads).
- **`MODE=train` (default).**
  - It runs `leak_audit --on-disk`; on failure it exits 3. The datacoder's audit now fails on an empty or missing root.
  - It then runs `acceptance_jax check-marker`; it exits 3 unless `$HOI_MODELS/D5_ACCEPTED.json` says `accepted: true`.
  - Only then does it train `estimator3_${NAME}` / `predictor3_${NAME}` (NAME=v2) with `--max-records 100000 --balance redistribute`.
- **`MODE=accept`.**
  - It runs the round-trip test, the 5-seed numpy runs (CPU, in parallel), the 5-seed JAX runs, and the compare step.
  - It trains `estimator3_jaxlegacy` / `predictor3_jaxlegacy` (seed 0) on the legacy root.
  - It never writes the marker. That needs `acceptance_jax mark --d53 <json>` after D.5.3. `mark` requires:
    - round-trip passed;
    - seed spread passed;
    - a D.5.3 JSON with `"pass": true` (benchmarker; **the file format is my proposal and still needs agreeing with the benchmarker**);
    - definition + on-disk audits green with a non-empty data root.
- **Save names.** `estimator3_jaxlegacy` / `predictor3_jaxlegacy` (they load as `SANAA5-ML-jaxlegacy`) and `estimator3_v2` / `predictor3_v2` (they load as `SANAA5-ML-v2`). Both match the benchmarker's registry keys (S2_benchmarker.md:128–133).
- **Checks.** `bash -n` OK, LF line endings.

## Tests run
**1. Round-trip** (`acceptance_jax roundtrip` → `<HOI_ROOT>\acc\D5_roundtrip.json`; the same checks run as pytest). `models_jax.save` → `models.Net.load` → numpy forward vs JAX forward. Random weights and biases, 100 inputs, n = 37: **PASS for all 10 architectures**.

| arch | max abs diff |
|---|---|
| estimator | 1.1e-15 |
| tiny2 | 1.0e-15 |
| tiny | 1.8e-15 |
| small | 1.8e-15 |
| small3 | 3.1e-15 |
| mid | 2.0e-15 |
| medium | 5.3e-15 |
| dilated | 2.6e-15 |
| tiny5 | 2.7e-15 |
| linear | 5.3e-15 |

The pickle loads with jax blocked.

**2. Same seed, numpy vs JAX, 2 epochs** (pre-fix legacy data; this test does not depend on the fix). Inputs are identical (`np.array_equal` True for X, Y, Xv, Yv and for the predictor groups), as are the init and the permutations. Script `<scratchpad>\trainer_scripts\same_seed.py`, log `<HOI_ROOT>\same_seed.log`:

| net, epoch | numpy train / val | JAX train / val | rel diff |
|---|---|---|---|
| estimator 0 | 1.214347096523e-01 / 2.493619154332e-02 | identical to 12 digits | 6e-16 / 1e-16 |
| estimator 1 | 3.681100775985e-02 / 1.460517679072e-02 | identical | 2e-16 / 4e-16 |
| predictor 0 | 1.909622432866e-02 / 8.153436652780e-03 | identical | 2e-16 / 2e-16 |
| predictor 1 | 1.011494434556e-02 / 5.057362771449e-03 | identical | 5e-16 / 0 |

Max |Δparam| after 2 epochs: 3.9e-16 (estimator) and 7.2e-16 (predictor). Over the **full** 400-epoch runs the estimator stays the same to 1e-14 for every seed (table below).

**3. Data: post-fix legacy regeneration** (rhem2.py:273 `# training records: accepted steps only`). Written to the fresh root `<HOI_ROOT>\dfix` (8 m 06 s, 4 workers, 0 FAILED; `<HOI_ROOT>\gen_fix.log`). The counts match the datacoder's reference exactly.

| split | before fix (my B-stage regen, `<HOI_ROOT>\data`) | after fix (`dfix`) | 18 Oct bench1d |
|---|---|---|---|
| legacy_train_small | 2,616 | 2,616 | 2,616 |
| legacy_train_small2 | 9,234 | 9,234 | 9,442 |
| legacy_burgers_small | 1,057 | **1,048** (−9) | 1,114 |
| legacy_val_clean | 1,680 | 1,680 | 1,738 |
| legacy_burgers_val | 814 | **808** (−6) | 850 |

After `clean()`: train 12,898 (pre-fix 12,903), val 2,488 (pre-fix 2,493).

**4. D.5.2 seed spread — ruling 18 Oct** (same post-fix data for both frameworks; JAX estimator with `--numpy-perm`; `<HOI_ROOT>\acc\D5_seeds_*.json`, `D5_seedspread.json`):

| seed | estimator numpy | estimator JAX | predictor numpy | predictor JAX (best epoch / epochs run) |
|---|---|---|---|---|
| 0 | 0.044142662317506 | 0.044142662317506 | 0.0384651 | 0.0384335 (374 / 400) |
| 1 | 0.039481561175480 | 0.039481561175480 | 0.0387521 | **0.0392721** (140 / 191) |
| 2 | 0.041782872439340 | 0.041782872439340 | 0.0380846 | 0.0380925 (299 / 350) |
| 3 | 0.040419608790612 | 0.040419608790612 | 0.0374659 | 0.0374659 (396 / 400) |
| 4 | 0.050065255982005 | 0.050065255982005 | 0.0385310 | 0.0384774 (230 / 281) |
| mean, σ_numpy (ddof 1) | 0.04318, 0.00418 | 0.04318 | 0.03826, 0.00050 | 0.03835 |
| band [min−σ, max+σ] | [0.0353, 0.0543] | all 5 inside | [0.03696, 0.03926] | seed 1 = 0.03927 is OUTSIDE (by 0.000015) |
| rule (2σ on mean; every seed in band) | | **PASS** | | **FAIL** (mean diff 0.00009 ≤ 2σ = 0.00101 holds; the band check fails on seed 1) |

Reading of the result (no verdict change by me; the rule is Sanaa's):
- **Estimator.** The JAX runs equal the numpy runs **to 1e-14 for every seed**, over 138–389 epochs of training. The port is exact.
- **Predictor.** JAX and numpy have the same inputs, init and permutations, and agree to ≤ 7e-16 after 2 epochs (test 2). Over 400 epochs the convolution's summation order (lax.conv vs np.einsum) moves the trajectories apart at round-off level. Early stopping then picks different epochs, so the final values differ by 1e-8 to 5e-4.
- **Why seed 1 fails.** In JAX it stopped at epoch 191 (best epoch 140), on a val plateau. Its value 0.03927 is 0.000015 above the band. The band is narrow because the numpy predictor spread is tiny (σ = 0.00050), about the size of this early-stopping jitter.
- **What this suggests.** The failure is rounding-driven early-stopping noise, not a port defect.
- **Options for Sanaa.** (a) Accept as is. (b) More seeds. (c) Compare at a fixed epoch budget. (d) Keep FAIL and investigate further.
- No marker is written while this stands (`acceptance_jax mark` refuses).

**5. Legacy nets through the JAX port** (`<HOI_ROOT>\models_jaxlegacy\{estimator3_jaxlegacy, predictor3_jaxlegacy}`, seed 0, post-fix data):
- Estimator: val rms log 0.0441 (best epoch 168); predictor: residual rms 0.0384 (best epoch 374).
- Smoke test of `SANAA5-ML-jaxlegacy` on heater N16 (`HOI_MODELS=` that folder): err 1.7062e-05, cost 1333.02, no fallbacks.
- For comparison, `-clean` is 1.7140e-05 / 1333.02 (verifier's baseline). The formal D.5.3 check belongs to the benchmarker.

## Defects fixed (symptom → cause → fix → path)
- **Windows MAX_PATH breaks pip.** pip could not install jax into the long-path scratch venv (OSError). Cause: MAX_PATH (LongPathsEnabled=0). Fix: create the venv via the 8.3 short path. Laptop only.
- **One worker's MemoryError killed the whole pool.** The first seed pools died with MemoryError (16 GB laptop shared by six agents; numpy `read_records` copies a lot), and one worker's error lost the whole pool. Fix: `acceptance_jax._one` returns an error row instead of raising. `seeds` resumes from finished manifests: rerun the same command and only the missing seeds run (`acceptance_jax.py`).
- **Seeds killed mid-flight by the session restart** were rerun cleanly: incomplete JAX manifests (`complete: false`) are not reused.

## Open items
- **D.5.3 result format.** The marker needs a D.5.3 result JSON with `"pass": true`. The benchmarker must write it; the format is my proposal (`acceptance_jax.mark`).
- **Git hash.** It is recorded, but `tracked: false` until the folder is committed (approved for after stage 2).
- **Slow numpy predictor.** The numpy predictor costs ~15–60 min per seed on this laptop, depending on load; JAX on CPU costs ~20 min. On ORCD, MODE=accept runs both inside 05:50 (numpy seeds in parallel on the 8 CPUs).
- **Mixed line endings in `datasets.py`.** It has CRLF endings, and my appended block was converted to CRLF to match.

## Gate fixes (S3 review, specs/reports/S3_reviewer.md)
The acceptance rule is unchanged and no seeds were re-run. The predictor verdict is still pending Sanaa.

- **A1 (HIGH) — the seed set is exact.**
  - `verdict` returns FAIL unless the numpy and JAX seed sets are both exactly `SEEDS = (0,1,2,3,4)` and every value is finite (`acceptance_jax.py`).
  - `compare` passes the seed-keyed dicts, and `seeds` refuses `--seeds`, so the set is pre-registered.
  - Tests: `verdict([0.040,0.041],[0.0405])` FAILS, as do a missing JAX seed, mismatched seed keys, a NaN, and an out-of-band value (`test_verdict_requires_the_preregistered_seed_set`).
- **A2 (HIGH) — the marker is bound.**
  - `D5_ACCEPTED.json` stores `fingerprint` = {sha256 over the code the trainers depend on (`ml/**`, `io/**`, `paths.py`, `integrators/sanaa/coefficients.py`, CRLF normalised), the git commit (enforced once tracked), the data roots `DATA` / `DATA_LEGACY`, the record count of each of the 5 legacy splits and their sha256}, plus `models` (the HOI_MODELS path) and `model_names` (jaxlegacy + v2).
  - `check-marker` recomputes all of these and refuses on any mismatch.
  - `mark` additionally refuses round-trip and seed-spread files whose fingerprint differs from the current one, and refuses if the jaxlegacy nets are missing.
  - The marker path is fixed (`$HOI_MODELS/D5_ACCEPTED.json`). The sbatch exits 2 if `MARKER` is set, and `check-marker --marker` is gone.
  - The fingerprint code (incl. `git_info`) moved into numpy-only `acceptance_jax.py`, so `mark` / `check-marker` run without jax.
  - Test: `test_marker_is_bound_to_code_data_and_models` (tampered code sha, counts sha, data root, models path, or `accepted:false` are each refused).
- **A3 (MEDIUM) — the gate runs inside the trainers.**
  - Both `*_jax` mains call `acceptance_jax.gate()` at startup: the on-disk audit must be green and the marker valid, else SystemExit.
  - `--no-gate` is accepted only when every train and val split is `legacy_*`, and it is recorded in the manifest (`gate`).
  - The acceptance seed runs and the sbatch jaxlegacy runs pass `--no-gate`.
  - Verified: a legacy run without the flag is refused (on-disk audit), and `--train train --no-gate` is refused (test `test_no_gate_only_for_legacy_runs`).
- **A4 (MEDIUM) — reuse checks provenance.** `_done` reuses a seed only if its `acc_provenance.json` (fingerprint + n_train, written after each run) matches the current fingerprint and the manifest; otherwise the seed is retrained.
  - **Consequence for today's runs.** The seed runs above predate the provenance files, so `compare` now also reports "D5_seeds_*.json: no fingerprint recorded" and is FAIL on provenance.
  - **What it needs to go green.** A fresh `MODE=accept` (or `seeds` rerun) is needed before any marker. The values themselves are unchanged (`<HOI_ROOT>\acc\D5_seedspread.json`).
- **A5 (MEDIUM) — two-resolution test.** `test_two_resolution_groups_match_numpy_loop` builds a synthetic set with groups n = 24, 16 (first-appearance order, 27 and 25 fields) and val groups of 3 and 11 fields.
  - It runs `fit` against a verbatim copy of `train_predictor.main`'s loop for 2 epochs on the same seed.
  - Train and val history agree to 1e-12 relative, the group order is checked, and the val value is asserted to differ from the pooled MSE.
- **A6 (MEDIUM) — MODE=accept fails loudly.** It now exits 1 when `compare` fails (any error before that also stops it via `set -e`). It also runs `roundtrip --file` on the two trained jaxlegacy nets.
- **A7 (LOW) — trained files are round-tripped.** `roundtrip --file <weights.pkl> --arch <a>` checks a trained file through `Net.load` plus the scheme's meta contract. Result: `estimator3_jaxlegacy` PASS 8.9e-16, `predictor3_jaxlegacy` PASS 1.3e-15.
- **A9 (LOW) — standardisation is declared.** The estimator manifest has a `standardisation` field: mu/sd are fitted on the training records actually used (after the subsample).
- **Not done.**
  - A8 (`iter_records` vs `load_many` array identity as a CI test) needs data on disk. It is covered by `same_seed.py`, which shows `np.array_equal` True.
  - A10 (numpy predictor best-epoch log) is in a file I don't own (train_predictor.py).
- **Tests.** In the jax venv: `tests/test_models_jax.py` 18 passed; full suite **66 passed** (239 s; `<HOI_ROOT>\tests_s3_jax.log`). System python without jax: test_models_jax.py 4 passed, 14 skipped.

## Stage 3 (P1′, ruling 18 Oct evening)
**1. Fixed-epoch comparison (laptop, post-fix legacy data `<HOI_ROOT>\dfix`, seed 0, 50 epochs, no early stopping).**
- Set-up: same init and batch order; each framework loads the data through its own path, and the inputs are identical (`np.array_equal`).
- Command: `acceptance_jax fixed-epoch est|pred`. CSV: `<HOI_ROOT>\acc\D5_fixed_epoch_{est,pred}.csv`; summary: `D5_fixed_epoch.json`.

| net | max rel diff, train | max rel diff, val | tol | result |
|---|---|---|---|---|
| estimator | 1.1e-15 | 3.9e-15 | 1e-10 | **PASS** (every epoch) |
| predictor | 9.5e-09 | 5.6e-08 | 1e-10 | **FAIL**: first epoch over tol = 29 (val 3.3e-10) |

Predictor growth of the relative val gap, per epoch (CSV): ≤1.3e-15 up to epoch 15 → 6.1e-14 (20) → 3.6e-12 (25) → 1.8e-11 (27) → 3.3e-10 (29) → 2.5e-09 (35) → 3.2e-09 (45) → 5.6e-08 (49). That is about 10× per 1–2 epochs over epochs 20–30, then slower.

**Control** (diagnostic, not a change to the rule; `<scratchpad>\trainer_scripts\ulp_control.py`, log `<HOI_ROOT>\ulp_control.log`):
- JAX was run against JAX with the init moved by **one ulp** (`np.nextafter`), same data, same batch order.
- That gap grows with the same shape and is **~5× larger** than the numpy-vs-JAX gap (val: 2.8e-13 at epoch 20, 1.6e-09 at 29, 2.6e-07 at 49).
- So the predictor's training dynamics amplify any 1e-16 perturbation past 1e-10 by epoch ~29, even within one framework.
- Implication: the 1e-10-at-every-epoch criterion over 50 epochs cannot be met by any two implementations whose summation order differs (XLA conv vs `np.einsum`).
- This is a finding to report, not a pass. Per the stop rule this lane stops here; no training on the ensemble.

**Lockstep job, prepared and NOT submitted.**
- Files: `HighOrderIntegration/ml/training/lockstep_jax.py` (adapted from the reviewer's `lockstep_pred.py`) and `scripts/orcd_lockstep.sbatch`.
- Settings: CPU `mit_normal`, 8G, 06:00, the ORCD venv, `JAX_PLATFORMS=cpu`, HOI_DATA_LEGACY.
- What it records:
  - After EVERY Adam step: max |param_numpy − param_jax| and the one-ulp JAX control gap.
  - Per epoch: the three val MSEs.
  - It asserts that the three permutation streams are equal.
- Laptop smoke run, 2 epochs: max |Δparam| 6.7e-16 (np–jax) and 1.8e-15 (control) (`<HOI_ROOT>\lockstep_smoke.json`).
- Submit with `SEED=0 EPOCHS=50 sbatch scripts/orcd_lockstep.sbatch` (launcher, after the supervisor's go).

**2. New D.5 rule in `acceptance_jax.py`.**
- **The rule.** `d5_rule(v, curves_ok)` passes iff the fixed-epoch curves match (exactly 50 epochs at tol 1e-10, inputs identical, finite) AND `|Δmean| ≤ 2σ_numpy` over the exact seed set 0–4 with finite values (the A1 protections stay).
  - A JAX seed outside [min−σ, max+σ] is then accepted and flagged `band_exception`.
  - `compare` writes the flag and the list `band_exceptions`; `mark` copies the excepted seeds and band into the marker (`band_exceptions`).
  - `mark` also requires `D5_fixed_epoch.json` to have passed and to carry the current fingerprint.
- **Protections kept.** A1–A6 are kept: the marker is bound, the gate runs in the trainers, reuse checks provenance, and accept mode fails loudly.
- **MODE=accept** runs `fixed-epoch est` and `fixed-epoch pred` after the round-trip, and exits 1 on a curve FAIL (the message points to the lockstep run).
- **Current state** (`<HOI_ROOT>\acc\D5_seedspread.json`):
  - estimator: curves match → PASS on the rule;
  - predictor: curves FAIL → rule FAIL.
  - The provenance problems (seed files that predate fingerprints; code changed since the fixed-epoch run) also block any marker until a fresh `MODE=accept` run.
- **Tests:** `test_d5_rule_curves_and_mean` (with the real 18 Oct predictor values: band exception accepted when curves match, refused without matching curves, refused on the mean, refused on a wrong seed set) and `test_fixed_epoch_curves_estimator_tiny`.

**3. A10.** `train_predictor.py` (now mine): the loop moved, with its arithmetic unchanged, into `fit_loop(net, G, Gv, rng, epochs, patience, ...)`.
- `patience=None` means a fixed epoch budget.
- It returns the best val, best epoch and per-epoch history; `main` writes `best_epoch` and `epochs_run` into the manifest plus `history.json`, and prints "best epoch …".
- Unchanged arithmetic shown by: the fixed-epoch predictor curves vs JAX agree to ≤1.3e-15 for the first 15 epochs, and the A5 test compares JAX against a verbatim copy of the old loop.

**4. Git / DECISIONS.** `git log` shows no merge-agent commit 2 yet (head 65b46a36), so DECISIONS.md is untouched. Pending line, to append after commit 2:
- 2026-10-18 trainer (Sanaa ruling, evening): D.5.2 = fixed-epoch curves match (50 epochs, same seed and batch order, ≤1e-10 relative at every epoch, train and val) AND the 5-seed early-stopped |Δmean| ≤ 2σ_numpy; a seed outside [min−σ, max+σ] is accepted when the curves match and is recorded in the marker [HighOrderIntegration/ml/training/acceptance_jax.py].

**5. Tests.** Full suite in the jax venv: **68 passed** (211 s; `<HOI_ROOT>\tests_p1_jax.log`).

New files: `ml/training/lockstep_jax.py`, `scripts/orcd_lockstep.sbatch`. Edited: `acceptance_jax.py`, `models_jax.py` (`patience=None`), `train_predictor.py`, `scripts/orcd_train.sbatch`, `tests/test_models_jax.py`. Nothing was committed.

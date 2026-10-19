# S3 review of the JAX port — reviewer, 2026-10-18

I reviewed the code read-only, against my 15-item checklist (`B_reading_reviewer.md`) and the coordinator's five focus points. I edited nothing except this file.

**Runs.**
- My HOI_ROOT is the short path `...\SCRATC~1\HOI_RE~1`. My one experiment was the lockstep numpy-vs-JAX predictor (`<scratchpad>\hoi_reviewer\scripts\lockstep_pred.py`, venv `...\SCRATC~1\jx`).
- **Claude Code killed that run while it was still loading data** (the laptop was low on memory, with six agents sharing 16 GB). It produced no epoch output, and I did not restart it.
- The verdict-logic probe below is a pure-function call and needs no data.

## Verdict
No port defect found. Two **HIGH** issues remain, both in the acceptance logic: the 5-seed rule is not enforced (A1), and the marker is not tied to the code version (A2). The predictor FAIL is plausibly round-off-driven early-stopping jitter, but that is inferred from the code and existing results, not measured (P1).

## Findings, by severity

### HIGH
- **A1 — `verdict` does not enforce "5 seeds per framework", and does not match seed sets** (`acceptance_jax.py:87`, `:98-99`).
  - It needs only `len(a) >= 2` numpy seeds and `len(b) >= 1` JAX seeds, and `compare` takes `list(values())` with no check that the numpy and JAX seed sets are equal.
  - Probe result: `verdict([0.040,0.041],[0.0405])` → **passed=True**.
  - So a run with crashed or missing seeds can produce a green `D5_seedspread.json` and then the marker.
  - Fix: require `sorted(nv) == sorted(jv) == [0..4]`.
- **A2 — The marker is not bound to anything it certifies** (`acceptance_jax.py:105-130`, `orcd_train.sbatch:40,60`).
  - `check_marker` accepts any JSON with `"accepted": true`. It does not compare `git`, `data`, `models` or the date with the current run.
  - `mark` reads `D5_roundtrip.json` / `D5_seedspread.json` / the D.5.3 file without checking that they come from the current code or data root.
  - `MARKER=` is a user-settable path (`sbatch:40`), which is an explicit bypass: point it at any file.
  - A stale marker left in `HOI_MODELS` from an older code version unlocks `MODE=train` for new code.
  - Fix: have `check_marker` require `marker.git.hash == git_info().hash` and `marker.data == paths.DATA`, and drop the env override or log it loudly. The folder is untracked (`git.tracked: false`), so a content hash of `ml/*.py` is needed until the commit.

### MEDIUM
- **A3 — The gate lives only in the sbatch** (`orcd_train.sbatch:59-60`). Running `python -m ...train_estimator_jax estimator3_v2 --train train` or `train_predictor_jax` directly checks neither the on-disk audit nor the marker. The in-trainer `leak_check` is definition-level only (`train_estimator_jax.py:29-37`). This is acceptable if documented; better, call the marker check inside `main` when `train_split` contains non-legacy splits.
- **A4 — `_done` reuses old manifests without checking provenance** (`acceptance_jax.py:46-52`).
  - A numpy manifest is reused if it merely exists. There is no `complete` flag for numpy (it is written at the end, so that part is safe), no data-root check, and no n_train/date check.
  - `seeds` then stamps `data_root=paths.DATA_LEGACY` of the *current* call onto the reused rows (`:83`). The `compare` data-root guard (`:97`) therefore cannot detect reuse from another root. The trainer kept pre-fix runs in another root (`hoi_trainer\data`).
  - Today all reused rows have n_train 12,898, which equals the post-fix count. So the current result is clean, but by luck of layout, not by check.
- **A5 — Acceptance on legacy data cannot test the multi-resolution code path.**
  - The legacy data have a single group, n=128 (`np_pred.log`: `[128] cells`).
  - So the per-M unweighted val mean, the group order, and per-group permutation interleaving are **never compared against numpy** before the v2 run, where val has M=128 and M=512.
  - `fit` implements them correctly by reading (`models_jax.py:158-169`; it matches `train_predictor.py:180-185`).
  - Recommend a 2-epoch same-seed numpy-vs-JAX test on a synthetic two-resolution set (it is small, and runs as a pytest).
- **A6 — `MODE=accept` exits 0 when compare FAILs** (`orcd_train.sbatch:54-55`), so Slurm reports success on a failed acceptance. The marker is still blocked (`mark` refuses), so this is a reporting risk only; the launcher must read `D5_seedspread.json`.

### LOW
- **A7 — The round-trip test uses random weights only** (`acceptance_jax.py:34-44`, `test_models_jax.py:27-44`).
  - That is correct and independent: JAX forward in memory vs `save` → disk → `models.Net.load` (net built with a different seed) → numpy forward, with type/shape/count asserts. This satisfies L008.
  - But the trained files (`*_jaxlegacy`, `*_v2`) are not put through `Net.load` plus the rhem3 meta contract (`arch`/`channels`/`macs_per_point`/`mu`/`sd`) by a check.
  - The only coverage is the heater smoke run of `SANAA5-ML-jaxlegacy`. Add `roundtrip --file <weights.pkl>`.
- **A8 — There are no tests of `verdict`/`mark`/`check_marker`, and no test that `iter_records` gives the same arrays as `load_many`** (the latter is claimed via a script, `same_seed.py`, not CI). A1 would have been caught by a 3-line test.
- **A9 — `mu`/`sd` are fitted on the subsample** (`train_estimator_jax.py:59`). That is the right choice, but the manifest does not say so (it shows only `subsample`). One word in the manifest would fix it.
- **A10 — The numpy predictor script logs neither its best epoch nor its history**, so numpy-vs-JAX stopping epochs cannot be compared after the fact. P1 needs this.

## Checklist items (B report) — status
| # | item | status | where |
|---|---|---|---|
| 1 | flat list order, (in,out)/(cout,cin,k), strict count/shape | OK | `models_jax.py:36-41,73-80` |
| 2 | round-trip vs numpy `Net.load` from disk; loads without jax | OK (random weights; see A7) | `acceptance_jax.py:29-44`, `test_models_jax.py:41-44` |
| 3 | float64 / x64 | OK, x64 on at import | `models_jax.py:13`, `save` casts to float64 at `:53,86` |
| 4 | periodic pad + VALID conv, no flip, dilation `r*dil` | OK (1e-15) | `models_jax.py:55-59` |
| 5 | init numpy-identical | OK (test) | `models_jax.py:43-50`, `test_models_jax.py:46-50` |
| 6 | coupled L2 on all arrays, eps outside sqrt | OK (not adamw) | `models_jax.py:116-120` |
| 7 | LR ×0.3 after epoch index 80, after the break, t not reset | OK | `models_jax.py:177-179` |
| 8 | early stop `< best−1e-12`, patience 40/50, best restored | OK | `models_jax.py:172-177,180` |
| 9 | per-batch mean, short last batch own step; **per-M unweighted val** | OK by reading; untested on >1 group (A5) | `models_jax.py:110-111,160-169` |
| 10 | seeding: est perm seed 0 via `--numpy-perm`; pred one Generator | OK, declared in manifest | `train_estimator_jax.py:61-62`, `train_predictor_jax.py:132,144` |
| 11 | **ewom=0.3** explicit; finite guard; s_Q floor unchanged | OK | `train_estimator_jax.py:48`, `train_predictor_jax.py:118-121`, `models_jax.py:164-170` |
| 12 | streaming per folder, sorted, `finished` only, npz key read once | OK | `datasets.py` `iter_records` (appended block) |
| 13 | balance seeded, order-independent, redistribution, realised table | OK (test) | `balanced_subsample`, `_alloc_redistribute`; `balance` → manifest `:67`/`:137` |
| 14 | manifest fields + framework/subsample/balance/seed/git, `complete` stamp | OK (git untracked) | `train_*_jax.py` `man` |
| 15 | names `predictor3_<tag>` / `estimator3_<tag>` | OK | `orcd_train.sbatch:51-52,62-63` |

**Notes on the checklist rows.**
- **Row 11, ewom:** `train_estimator.build` already defaults to ewom=0.3, and the explicit argument is belt-and-braces.
- **Row 11, finite guard:** it is checked per epoch, not per batch, but a NaN can never be checkpointed because `check_params` refuses non-finite params.
- **Rows 12–13, streaming and balance:**
  - Pass 1 keeps only metadata per record.
  - Pass 2 re-reads only the selected folders.
  - The selected features are then held in memory, which is inherent to the trainers.
  - Val is not subsampled.

## Streaming and balance (focus 4)
- `iter_records` never holds more than one folder's arrays, and the 2-pass `load_for_training` stores only `(kind,M,N,label,split,_folder,_idx)` per record in pass 1.
- The redistribution draws everything from one `default_rng(seed)`: first the allocation remainders, then the picks bucket by bucket in sorted order. Inside each bucket the candidates are sorted by (split,label,_idx), so the result is reproducible and independent of input order (tested: `test_models_jax.py:77-79`).
- `balance` holds the realised {available, taken} per bucket. The subsample also writes `n_selected` and `n_available`.

## Gate (focus 3)
- `set -euo pipefail`. `leak_audit --on-disk` exits 1 on any finding, including an empty or missing data root and a split under the wrong root. Then `check-marker` exits 1 unless `accepted: true`. Both are `|| exit 3`.
- Remaining bypasses: `MARKER=<any file>` (A2), a stale marker (A2), and running the trainers directly (A3).

## Predictor acceptance FAIL (focus 5)
- **Reproduced:** `verdict(...)` gives band [0.036961, 0.039257]; JAX seed 1 = 0.0392721 is outside by 1.5e-5; mean diff 8.9e-5 ≤ 2σ = 1.0e-3.
- **Every candidate port difference is excluded by code or evidence:**
  - **Padding:** round-trip 1.8e-15 for `small` on random weights and biases.
  - **Order of the per-M val mean:** the legacy data are one group (n=128), so there is nothing to order.
  - **Shuffle order:** one Generator, the same draws (init then per-epoch `permutation`), and identical to 7e-16 after 2 epochs.
  - **LR drop, patience, improvement test, Adam:** these are the *same* `fit`/`make_step` code that reproduces the numpy **estimator to 1e-14 on all 5 seeds over 138–400 epochs**.
- **The only predictor-specific arithmetic** is the conv forward and its autodiff backward (XLA conv vs `np.einsum` + `np.roll`), which differ in summation order at 1e-16.
- **This is consistent with chaotic round-off growth:**
  - **Seed 3 agrees to 7 digits** (0.0374659 both, best epoch 396), and seed 2 differs by 8e-6. A systematic defect would shift every seed, and would show within the first 2 epochs.
  - The JAX val curve is noisy: seed 1 is 0.001570 at epoch 100 and 0.001754 at epoch 110, about 10% between epochs (`hoi_trainer\acc\acc_jax_pred_s1\history.json`). So the stopping epoch is sensitive to any perturbation.
  - The band (σ = 0.0005, 1.3%) is narrower than that per-epoch noise.
- **Conclusion:** plausible; I found no real port difference.
- **Not measured:** how fast the numpy/JAX gap grows epoch by epoch (my lockstep run was killed, as above), and numpy's own seed-1 best epoch (A10).
- **To close it:** run `lockstep_pred.py 1 200 <out>` on an ORCD CPU node (~4 GB, numpy+jax). It logs val_np, val_jax and max|Δparam| per epoch, which shows directly whether the gap grows smoothly from 1e-16 (benign) or jumps at a given epoch (bug).
- The decision among the trainer's options (a)–(d) stays Sanaa's.

Lessons that bear on this review:
- L008 (cross-boundary asserts): met by the round-trip.
- L025 / L026 (stamps; guards must not default to pass): A2, A4.
- L009 (single metric source): the val metric is one function, `group_mse`, used for both training and the manifest. OK.

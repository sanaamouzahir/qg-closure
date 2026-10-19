# Reading report — reviewer, 2026-10-18

Run from `<root>\HighOrderIntegration` (the repo dir that holds the package). Output isolation:
`HOI_ROOT=C:\Users\mouza\AppData\Local\Temp\claude\C-A3E8~1\EF504F~1\SCRATC~1\HOI_RE~1` (the 8.3 short form of
`<scratchpad>\hoi_reviewer`; the long form breaks: see D1). Python 3.12.10, numpy 2.5.1, scipy 1.18.0. pytest was installed, so it was used.

tests: `37 passed in 1221.42s (0:20:21)` (`python tests/run_tests.py`; log `<scratchpad>\hoi_reviewer\tests.log`)

B.2 one-run lines (`python -m HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" <scheme> 16`):
```
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 1.008061504766515e-06, "cost": 1237.7466666666667, "nsteps": 13, "stable": true}
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 2.8102058341283623e-05, "cost": 460.0, "nsteps": 15, "stable": true}
```
(first line SANAA5-ML-clean, second ARK3. Rows: `$HOI_ROOT\results\rows\B\…__SANAA5-ML-clean.csv`, `…__ARK3.csv`.)

B.3 per-step counts of SANAA5-ML on F1 M=128 Nt=64 (start excluded: counters snapshot when `practical_start` returns; 61 steady
steps after 9 ramp substeps). Command: `PYTHONPATH=. python <scratchpad>\hoi_reviewer\scripts\b3_counters.py SANAA5-ML 64`. The
plain CLI equivalent (start included) is `python -m HighOrderIntegration.benchmark.run one B "F1:M=128" SANAA5-ML 64`, which gives err 2.441e-08, cost 2820.7.
nf 2.344, nJ 2.131, nL 6.656, nS 3.443, nMAC 24 614 per step (= 192.3 MAC/pt); npicard 1.098/step, nLrefresh 0, npredfb 0,
nmloff 0, nsubfb 0. **solves/step = 3.443, which matches 3.44** (`results/legacy_18oct/ml/ML_RESULTS.md:269`: 2.3 / 2.1 / 6.7 / 3.44 / 192 / 1.10).
Itemised: 210 solves = 67 corrections × 3 + 3 (rational predictor on the first steady step, e_prev=None) + 3 (first-step
estimate, `nfirstest`=1) + 3 (one `est_check` at `_nest`=32; only 1 check in 61 steps). nMAC itemised exactly: 60×180×128 (CNN,
first step rational) + 61×(416 + 12·128) = 1 501 472. See D2 on the REVIEW formula.

B.3 stability scan (b) x=-1.0: `max|z| = 1.00737`, x=-2.0: `max|z| = 1.00000` (`python theory/stability_scan_hem3.py`, 2 m 32 s;
also (a) x=-1.0 0.6250; (d) x=0, s=i: 1.00186).

B.4 Theorem D‴ domain: covers the **order-4 two-step member with the cubic denominator E_{−1/32}**. For **every complex z_L with Re z_L ≤ 0** (the whole
closed left half-plane) and **every z_N with Re(z_L+z_N) ≤ 0**, both roots satisfy |ζ| ≤ 1, with equality only at z_L+z_N = 0
(`theory/SUM_STABILITY_PROOF.md:135`; also proved at e = −1/40, −0.03276, −1/24, −1/16, −1/8, and marginal at −1/48, :146). D′ is the same
statement for real z_L only (:73). Why order 5 has no such theorem: at z_L = 0, HEM3 reduces to Enright's k=3 formula, a 3-step method of order 5.
By Daniel–Moore (a Dahlquist-type barrier) it cannot be A-stable in z_N, and its angle is A(87.88°) (:164; `HEM3_NOTE.md:37`). The scan above shows
max|z| > 1 for x ≥ −1.5 when Re s > 0. The fact is a pocket up to x ≈ −1.8, not a half-plane theorem.

B.5 leak audit line: `leak audit: train / val / test are disjoint (train:2890, val:24, T0:9, T1:26, T2:6, T3:6, T4:5, T5:36, T6:6, T7:3)` (exit 0;
the same with `--on-disk`, which exists already at `leak_audit.py:21-42`. The on-disk part is vacuous because the data dir is empty). Train settings/runs:
`train settings 2890 runs 14450 records on disk 0`; `val settings 24 runs 240 records on disk 0` (`datasets count train|val`).
Targets: estimator y = log10(e_sharp / e_b), with e_b = 0.3·h·‖α‖ recomputed by `est_features` (equal to the record's `e_bound`, which I checked on an F1 M=64 run).
Predictor: (u_{n+1} − u_Q)/s_Q per cell, with s_Q = max|u_Q − u_H| = O(h⁴) and u_Q's error O(h⁶). So the target is O(h²) → 0 on resolved steps
and O(1) on stiff steps: it is bounded uniformly in h, never large. Records: 17 fields (`datasets.py:18`) + kind/N/label from meta. They exist only for steady
steps: Nt−3 records per run (the ramp writes none).

Discrepancies / questions (file:line):
- **D1** Windows MAX_PATH: with `HOI_ROOT=<long scratchpad path>` every row write fails (`io/records.py:260`, FileNotFoundError). LongPathsEnabled=0
  on this laptop. Workaround: the 8.3 short path. Other agents on Windows will hit this.
- **D2** `REVIEW_18OCT.md` §6 formula "3.44 = 1.10 × 3 + 3/32" evaluates to 3.394, not 3.44. The 3.44 (measured 3.443) also contains the first steady
  step's rational predictor + first estimate (6/61) and one check per 61 steps instead of 3/32. The formula is the asymptotic rate, and the label is wrong (lesson L003).
- **D3** On-disk audit will fail by construction. The legacy splits re-use ensemble labels: train∩legacy_train_small 24, ∩legacy_train_small2 54,
  ∩legacy_burgers_small 8, val∩legacy_val_clean 2, val∩legacy_burgers_val 1 setting (`leak_audit train val legacy_*`, exit 1). `audit_on_disk`
  (`leak_audit.py:32`) flags any label under two split folders. C.3 generates the legacy splits into the same `data/`, so the gated
  `orcd_train.sbatch` (ruling 4) will refuse to train. The overlaps are same-role overlaps (train/train, val/val), not leaks. Either exempt `legacy_*`
  or give them a separate HOI_DATA, and log the choice in DECISIONS.md. No legacy-val ∩ ensemble-train overlap was found.
- **D4** The leak-reporting path crashes on a cp1252 console: `print(... '∩' ...)` at `leak_audit.py:17` raises UnicodeEncodeError. The exit code is still non-zero,
  but the offending labels are never printed. Needs `PYTHONIOENCODING=utf-8` (ORCD is UTF-8, so the problem is laptop-only).
- **D5** D.5.3 compares against "the `SANAA5-ML-clean` rows" of `tests/test_regression.py`, but that file has only `SANAA5-ML` rows (:8,:15,:16). The clean
  baseline must be generated first. Also, the docstring (:1-2) says "cost within 0.1 f-eq", but the code allows 1.0 (:26) (lesson L014).
- **D6** Spec C.2 estimates "≈ 650k records". The grid gives 390 030 (Σ (Nt−3) over 14 450 runs, before `clean`), with F1 158k, F2 79k, F3 90k, F4 28k, F6 35k.
- **D7** D.3 sets "K ≈ 10⁵, equal quota per bucket". There are 225 (family, M, Nt) buckets → quota 444. 95 buckets hold less (e.g. F4 Nt=6: 6 records per M),
  so the realised K is ≈ 73 100 unless the unused quota is redistributed. The spec does not say whether to redistribute.
- **D8** The spec (D.1/D.4.1) says the numpy scripts load one split each. In fact `datasets.load_many` (`datasets.py:58`) already splits `--train a,b,c` on commas.
- **D9** The numpy scripts have no `--seed` on the CLI (`train_estimator.py:37`, `train_predictor.py:63`). In the estimator, the batch permutation always uses seed 0:
  `train()` is called without `seed=` (`train_estimator.py:26` → `models.py:73`). Only the init follows `main(seed)`.
- **D10** The shipped manifests (`models/*_clean/manifest.json`: member, status, meta, n_params) do not match what the scripts write (n_train, n_val, families,
  macs, date). Neither has a seed or git hash. `HighOrderIntegration_18oct_v2/` is **untracked** in the enclosing git repo (`git status` shows `?? ./`),
  so a "git hash" in the manifest would not identify this code (lesson L017).
- **D11** `rhem3.py:231` hard-codes `ncorr=0` in every record (rhem2.py:626 counts it). The record field is dead.
- **D12** `paths.MODELS` defaults to `PKG_ROOT/models` (`paths.py:6`), not `HOI_ROOT/models`. Setting HOI_ROOT does **not** isolate model writes, so any trainer run
  writes into the repo's `models/` unless `HOI_MODELS` is set.
- **D13** `evaluate.py` groups by (kind, N) only (:13, :25), with no M. D.6 asks for per (family, M, Nt). Records carry no M field: it comes from `un.size` or the label.
- **D14** pytest leaves `.pytest_cache/` in the repo (`HighOrderIntegration/.pytest_cache`), a write outside the report. Harmless, but noted.

## Role notes (reviewer: what a faithful JAX port must get right)

**Contract with the scheme (load side, `rhem3.py:19-33`, `:115-122`, `:217-221`)**
- Estimator: `Net([Dense(9,16),Dense(16,16),Dense(16,1,'none')]).load(path)`. The meta needs `mu` and `sd` as **numpy float64 (9,)** (used as
  `(feats-mu)/sd`) and `macs` (int 416). Predictor: the meta needs `arch` ∈ {tiny2, tiny, small, small3, mid} as an exact string, `channels` as a list of
  length cin (`len(None)` crashes), and `macs_per_point` (180 for small). `meta.get('arch','tiny2')` silently defaults (lesson L026).
- At inference: `e = e_b·10^min(0, out)` (`rhem3.py:221`; evaluate applies the same clip at :211), and the predictor gives `uP = uQ + sQ·net(ch[channels])`. A guard then follows, with the
  `_PredFallback` and an ML-off window of 8 steps after ≥4 fallbacks in 8 (`:203-205`). The training loss is **unclipped** MSE. If y > 0 (e_sharp > e_b, possible for
  non-real spectra: F3/F4/F6), the clip caps the estimate. Measure the fraction with y > 0 per family on the ensemble.
- The predictor sees whatever `_diffusivity(un)` returns. For F5 (T5) the field is M+1 long, and the conv wraps the p0 slot (1e-12) into the
  periodic neighbourhood of T_0 and T_{M−1}.

**Checklist for the port (each item names the failure it prevents)**
1. *Weight layout*: Dense W is (in,out) with `x@W+b`. Conv W is (cout,cin,k). The order is `[W1,b1,W2,b2,…]` as an explicit list. jax `tree_flatten` of a dict sorts keys
   (W1,W2,…,b1,…), which gives the wrong order. A Dense 16×16 transpose is **silent** in `load` (same shape). `load` uses `zip`, which truncates silently, and `p[...]=q`
   broadcasts and casts. Require: param count is checked, shapes are equal, not just broadcastable.
2. *Round-trip test (D.5.1)*: compare the JAX forward with the **numpy `models.Net` forward of the loaded pickle** (not JAX vs JAX). Use random non-symmetric
   weights (not the init), random non-periodic-looking inputs, n ≥ 16, and both nets plus tiny2/tiny/small. Also check that the pickle unpickles **without jax
   installed**: save `np.asarray(x, np.float64)`, never jax Arrays.
3. *Float precision*: the records are float64. JAX defaults to float32, so require `jax_enable_x64`, or a declared f32 choice with the round-trip test still
   at 1e-6 on the f64 numpy side. Features stay numpy f64 (`features.py`).
4. *Conv padding*: periodic. Output p uses `x[p+o−r]` for tap o (cross-correlation, no flip; `models.py:6-9`). The correct form is `jnp.pad(mode='wrap')` + `lax.conv_general_dilated`
   'VALID' with ('NCH','OIH','NCH'). `jnp.roll` sign errors flip the kernel, and 'SAME' zero-pads (wrong only at the edges). Item 2 catches both.
5. *Init*: N(0,1)·sqrt(1/fan_in), with fan_in = nin for Dense and cin·k for Conv; biases are zero. The JAX RNG differs from numpy, so the acceptance is statistical (±0.010 / ±0.005).
6. *Optimiser*: Adam (β 0.9/0.999, eps 1e-8 outside the sqrt, standard bias correction) with **coupled L2** `g += wd·p` on **all** params incl. biases
   (`models.py:61`). `optax.adamw` is decoupled, which is wrong. Use `chain(add_decayed_weights(1e-6), adam(lr))`.
7. *LR drop*: `opt.lr *= 0.3` runs at the end of epoch index 80 (`models.py:88`, `train_predictor.py:191`). So 81 epochs run at 2e-3 and the rest at 6e-4. The drop sits after the
   early-stop break, and Adam's t is not reset. optax schedules count update steps, not epochs (the predictor's steps per epoch = Σ_groups ⌈n_g/32⌉).
8. *Early stopping and best-weight restore*: improvement means `vl < best − 1e-12` (absolute). Break when `bad ≥ patience` (40 for the MLP, 50 for the CNN), max 400 epochs. Copy the best params
   (not references; JAX is immutable, so this is fine) and restore them after the loop. The reported metric is the best val, not the last.
9. *Losses*: per-batch `mean(diff²)` over all elements, so each batch has equal weight, including a short last batch. Padding or `drop_last` under jit changes this,
   so a mask must divide by the real count. Estimator val = pooled MSE over all val records. **Predictor val = unweighted mean over resolution groups of
   the per-group MSE** (`train_predictor.py:185`). Ensemble val has M=128 and M=512 with 3 360 records each. `val_residual_rms = sqrt(best)`. A pooled metric changes
   both early stopping and the 0.045 number (lesson L009).
10. *Batching by n*: groups run sequentially in dict insertion order, with a shuffle inside each group, batch 32 fields. One `rng` serves both init and the permutations. In the
    estimator, the permutation seed is 0 regardless of `seed` (D9). The port should seed both from `--seed` and say so in the manifest.
11. *Features*: call `est_features(..., ewom=0.3)` **explicitly**. The default `ewom=None` uses the order-4 filter's 7/48 (`features.py:19`), which shifts feature 0
    and the target by log10(0.3·48/7) = 0.313 without any error. Standardise with the population std (ddof=0) + 1e-12, on the training set only (after the subsample: declare this).
    Estimator filter: `e_sharp` must be finite and > 0, `e_bound` > 0, and the features finite. Predictor: there is **no finiteness filter**, and `sQ` is floored at 1e-300,
    so assert finite targets (lesson L018).
12. *Streaming (`iter_records`)*: one folder at a time, in `sorted` order (`os.listdir` order depends on the filesystem; seed reproducibility needs sorting).
    Read a run only if `meta.json` says `finished` and `records.npz` exists. `read_records` indexes `z[k][i]` per record, which **re-decompresses the whole array
    on every access** (numpy NpzFile does not cache: O(records × keys) per run), and it never closes the npz. Read each key once.
13. *Balanced subsample*: the bucket is (kind, M from `un.size` or the label, N). It must be seeded and independent of iteration order (two-pass count→sample, or a per-bucket
    reservoir). Decide on redistributing unused quota (D7). `clean()` comes **before** the subsample (spec C.4). Say whether val is subsampled (I recommend no:
    6 720 records).
14. *Manifest*: the numpy fields (estimator: name, kind, train, val, families, n_train, n_val, val_rms_log, val_max_log, macs, date; predictor:
    name, kind='predictor3', size, train, val, families, n_train, n_val, val_residual_rms, macs_per_point, date) plus framework='jax', subsample,
    balance (the realised table), seed, git hash (D10), epochs run, best epoch, and the lr-drop epoch. Weights go only to `HOI_MODELS` (D12).
15. *Naming*: the registry loads `predictor3_{pred_model}` and `est_model` verbatim, so `SANAA5-ML-jaxlegacy` needs `pred_model='<tag>'` such that
    `models/predictor3_<tag>/weights.pkl` exists.

**Open risks**: the on-disk audit fails by construction (D3) and will block the gated sbatch; the K realised is ≈ 73k, not 1e5 (D7); y>0 records under the
clip on convective families; F5 p0-slot wrap at T5; legacy-reproduction targets (0.079/0.045) were produced by bench1d code that is not in this
package (only the manifests exist). That makes statistical agreement the only test available.

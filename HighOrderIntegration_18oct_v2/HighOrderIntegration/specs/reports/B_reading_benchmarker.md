# Reading report — benchmarker, 2026-10-18
tests: `37 passed in 1202.69s (0:20:02)`  (pytest path of `python tests/run_tests.py`, run from `HighOrderIntegration/` repo root; laptop, Python 3.12.10, numpy 2.5.1, scipy 1.18.0)

B.2 one-run lines (`python -m HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" <scheme> 16`, rows in `<HOI_ROOT>/results/rows/B/`):
```
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 1.008061504766515e-06, "cost": 1237.7466666666667, "nsteps": 13, "stable": true}   # SANAA5-ML-clean
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 2.8102058341283623e-05, "cost": 460.0, "nsteps": 15, "stable": true}                # ARK3
```
Invocation note: with `HOI_ROOT` = the scratchpad folder the row path exceeds Windows MAX_PATH (260) and `write_row` raises
`FileNotFoundError` (io/records.py:23-25). Worked around with the `\\?\` long-path prefix set inside a launcher
(`<scratchpad>/bm_scripts/hoi.py`; the shell mangles the prefix, so it is set in Python) plus the rows dir created up front
(`os.makedirs` cannot recurse through `\\?\`). Exact command:
`python <scratchpad>/bm_scripts/hoi.py HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" SANAA5-ML-clean 16` (cwd = repo root).
Linux/ORCD is not affected.

B.3 per-step counts of SANAA5-ML on F1 M=128 Nt=64 (`python <scratchpad>/bm_scripts/b3_counts.py SANAA5-ML SANAA5-ML-clean ARK3`,
cwd = repo root; protocol = ramp start, counters snapshotted after `practical_start`, per step = (total − start)/nsteps, nsteps = 61):
- nf = 2.344, nJ = 2.131, nL = 6.656, nS = 3.443, nMAC = 24,614/step = 192.3 MAC/pt; corrections (npicard) = 1.098/step;
  npredfb = 0, nsubfb = 0, nLrefresh 9 (all in the start), nfirstest = 1.
- solves/step = **3.443** → matches 3.44 (REVIEW_18OCT.md:10) and ML_RESULTS.md:269 (2.3 / 2.1 / 6.7 / 3.44 / 192 / 1.10).
- per-step cost: 1-D 37.84, 3-D 25.14 (ML_RESULTS.md:269: 37.8 / 25.1). Totals: err 2.4414e-08, C = 2820.7, C3d = 2046.5,
  cost_start = 512.7. Identity check: steady per-step (2820.7 − 512.7)/61 = 37.84 = cost.py `steady_rows` rate. ✓
- SANAA5-ML-clean: identical counters, err 2.4367e-08 (−0.19 %). ARK3 same setting: err 1.7221e-06, C = 1564.0 (= test_regression.py:11).
- Reconciliation (lesson L003): the stated formula 1.10 × 3 + 3/32 = **3.39**, not 3.44. Measured 210 solves = 70 actions:
  67 corrections + 1 first-step exact estimate (`nfirstest`, rhem3.py:128-132) + est_check actions (every 32nd step).
  3 × 1.098 + 3/32 + 3/61 = 3.437 → 3.44. The REVIEW formula omits the first-step estimate action; the number is right,
  its derivation is not.

B.3 stability scan (b) x=-1.0: `max|z| = 1.00737`, x=-2.0: `max|z| = 1.00000` (`python theory/stability_scan_hem3.py`, 45 s).
(a) x=-1.0 for reference: 0.6250; (d) x=-1,s=1: 0.9999999999999989; x=0,s=i: 1.0018609362430244.

B.4 Theorem D‴ domain (theory/SUM_STABILITY_PROOF.md:135): rHEM₂ with the cubic denominator E = E_{−1/32}
(= `E_DEG3_RATIONAL` [1, −11/16, 5/24, −1/32], coefficients.py:30, the production `rHEM2-E3`); **every complex z_L with
Re z_L ≤ 0** (whole closed half-plane, not a wedge) and **every z_N with Re(z_L + z_N) ≤ 0** (so Re z_N > 0 is admitted when
L over-damps); both roots |ζ| ≤ 1, equality only at z_L + z_N = 0. Works because the cubic's locus coefficients are affine
in z_L (Lemma 5, :129) → a positive-real statement in s. Order-5 member: none, and none is possible — the three-step
order-5 formula cannot be A-stable in N (Dahlquist barrier, HEM3_NOTE.md:37); the corrected scan shows |ζ| > 1 at
Re(x+s) < 0: pocket |x| < 0.1 for Re s ≤ 0 and up to x ≈ −1.8 when Re s > 0 (scan (b): 1.057 at x = −0.05, 1.0074 at
x = −1.0, 1.00001 at −1.8). Its denominator Padé(2,3) also has x-coefficients that are not affine (cubic for degree 5,
:129), so the D‴ argument does not transfer. The order-5 member has a numerical certificate on the stiff regime only.

B.5 leak audit line: `leak audit: train / val / test are disjoint (train:2890, val:24, T0:9, T1:26, T2:6, T3:6, T4:5, T5:36, T6:6, T7:3)` (exit 0; same with `--on-disk`, see discrepancy 6);
train settings/runs: `train settings 2890 runs 14450 records on disk 0` (`datasets count train`); val 24 / 240;
T0 9/120, T1 26/260, T2 6/60, T3 6/72, T5 36/360, T6 6/60 (`datasets count <group>`).

## Discrepancies / questions (file:line)
(Line numbers corrected in stage 2: the first version took some of them from a multi-file `cat -n`, which numbers across files.)
1. **tests/test_regression.py:7-17 has no SANAA5-ML-clean rows** and no "T0" rows as such: 9 rows on 3 settings
   (heater, hot spot, S1 — 3 of the 9 T0 settings), SANAA5-ML pinned at Nt=16 (+ 6 competitor rows). Spec D.5.3 asks
   jaxlegacy "within 5 % of the SANAA5-ML-clean rows". No such reference exists in the repo. I generated it (below); it must
   be recorded (DECISIONS.md / test) before D.5.3 is run, else the 5 % gate has no fixed denominator.
2. tests/test_regression.py:2 docstring "cost within 0.1 f-eq"; the assert is `<= 1.0` (:23). The 0.02 err tolerance applies
   to the 3-digit rows (:21). Comment is a claim (L014).
3. REVIEW_18OCT.md:10 "3.44 = 1.10 × 3 + 3/32": arithmetic gives 3.39; missing the first-step estimate (see B.3). Also it
   cites "counters reconstruction in ML_RESULTS.md" — ML_RESULTS.md has only the table row (:269), no reconstruction.
4. theory/HEM3_NOTE.md:34-36 still states the superseded certificate ("every x ≤ −0.1 stable, max|ζ| = 0.9875; pocket
   |x| < 0.08"). The corrected scan (stability_scan_hem3.py:1-7, test_stability.py) admits Re s > 0 and finds the pocket to
   x ≈ −1.8. DECISIONS.md:15 says the certificate was replaced; the note was not updated.
5. io/naming.py:5-6 examples `kappa5e-2T0.7`, `kappa1e-2T0` — `fmt` produces `kappa0.05T0.7` (observed label above) and
   `kappa0.01T0` (fmt switches to scientific only below 1e-2, :18). Docstring only; labels are self-consistent.
6. ml/validation/leak_audit.py:26 — `audit_on_disk` returns "no leak" silently when `paths.DATA` does not exist (no line
   printed, exit 0). With a wrong `HOI_DATA`/`HOI_ROOT` the D.5.4 on-disk gate passes vacuously (lesson L026). Should fail
   or print "0 folders".
7. ml/validation/evaluate.py:19 groups by (family, Nt) only — D.6 asks per (family, M, Nt). M is recoverable from
   `r['label']` (record_fields, datasets.py:32) via `parse_label`.
8. ml/validation/evaluate.py:24-26 duplicates the predictor loader of rhem3.py:25-33 but supports only tiny2/tiny/small
   (not small3/mid) and feeds all 10 channels (`cin = 10`, `ch[None]`) instead of `ch[meta['channels']]`. Same for the
   estimator: hard-coded 9-16-16-1. Two loaders = two definitions (L009). Fine for the shipped nets (all 10 channels,
   'small'); a v2 net with a channel subset or another arch evaluates wrongly or crashes.
9. integrators/sanaa/rhem3.py:28-33 — an unknown `meta['arch']` leaves `net` unbound (NameError at :33). The JAX trainer must
   write `arch` ∈ {tiny2, tiny, small, small3, mid}, `channels`, `macs_per_point` (predictor) and `mu, sd, macs`
   (estimator); otherwise the registry entry fails at construction.
10. Data scheme vs deployed scheme: `rHEM3` (registry.py:28) runs with the default θ = E1 = 0.1 (rhem3.py:52), the ML
    entries with E1 = 0.2 (registry.py:31-32). B.3 of the spec states θ = 0.2 for the corrections loop: true for SANAA5-ML
    only. The records are off-policy in θ too (accepted-state distribution is tighter than at deploy). Also the record field
    `ncorr` is hard-coded 0 (rhem3.py:231).
11. scripts/orcd_benchmark.sbatch:6 `--array=0-99` is fixed: pairs = settings × schemes (T5: 36 × 10 = 360 → 260 pairs
    silently not run; T2: 6 × 10 = 60 → tasks 60-99 die with IndexError). `ladder(Nmin=lad[0], Nmax=lad[-1])` (:17) doubles
    from 4, so the interleaved 6/12/24/48/96 of LADDER_ALL are never run and T1/T2/T4-T6 ladders stop at Nt = 64 (lad[-1] =
    96): 1e-8 cells will often read "—".
12. benchmark/run.py:29 ladder default Nmax = 2**13; protocols.py:65 default 2**15. The SUMMARY's 10⁻⁸ ladders were capped
    (ML_RESULTS.md:309) — "—" in SUMMARY.md (e.g. :168, :183) is the cap, not a failure.
13. benchmark/compare.py:24-25 — only the 1-D `cost` key; no 3-D column (A.2's "25 vs 23 f-eq" claim is in the 3-D
    currency), no wall time (A.6: "wall time recorded beside it"). `steady_rows` (cost.py:23-30) only rescales `cost`;
    `cost_start` is stored in the 1-D currency (base.py:97), so a 3-D steady cost cannot be formed from the rows as written.
14. benchmark/cost.py:14-15 labels 'stability-limited' whenever the coarsest *stable* ladder point meets the target. For
    SANAA (never stability-limited up to the T/4 cap) the `*` means "ladder floor Nmin reached", not stability
    (e.g. SUMMARY.md:9 `1,128*`). compare.py:29 also stars the speed-up only when the *reference* is starred.
15. benchmark/compare.py:14 groups rows by physics + M; T is in the label tail, not in `physics`, so two runs of one setting
    at different T would be merged. Not an issue for the current grids (T fixed per family) — note for T7/longer runs.
16. A.2 vs SUMMARY.md: "1–5× over ARK3 at 128 cells" — at M = 128 the table has 0.15–0.95× cells (heater 1e-6 0.95×,
    hot spot 1e-3 0.28×, :18, :33); A.2 states those losses separately ("parity or loss ... on short transients"), so the
    1–5× range is for the stiff S1–S4 + 1e-8 cells. "3–21× on refined grids": hot spot M = 256 at 1e-3 is 0.84× (:214).
    Wording, not numbers.
17. specs/DECISIONS.md:14 "benchmark results unchanged within 1 %" (clean retrain): row-wise at Nt = 16 the S1 row moves
    +3.5 % in cost and −3.1 % in err, the hot spot +1.3 % in cost (baseline table below). Probably true of the
    cost-at-error tables; not true row by row — matters for the row-wise 5 % gate of D.5.3.

## Baseline for D.5.3 (SANAA5-ML-clean on the test_regression SANAA5-ML settings)
(`python <scratchpad>/bm_scripts/t0_baseline.py`, cwd = repo root, same call as `test_regression.test_row`; output
`<scratchpad>/hoi_benchmarker/t0_baseline.jsonl`)

| scheme | setting | Nt | err | C (1-D) | C (3-D) | nsteps | nS | npredfb | nsubfb | Δerr/err vs pinned SANAA5-ML | ΔC vs pinned |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SANAA5-ML | heater | 16 | 1.716391e-05 | 1333.02 | 1177.37 | 13 | 168 | 0 | 0 | +4.22e-10 | +0.02 |
| SANAA5-ML | hotspot | 16 | 1.465214e-06 | 1466.22 | 1310.57 | 13 | 189 | 0 | 0 | -3.26e-03 | +0.22 |
| SANAA5-ML | S1 | 16 | 1.610040e-06 | 1691.82 | 1536.17 | 13 | 222 | 0 | 0 | +2.47e-05 | -0.18 |
| **SANAA5-ML-clean** | heater | 16 | 1.714004e-05 | 1333.02 | 1177.37 | 13 | 168 | 0 | 0 | -1.39e-03 | +0.02 |
| **SANAA5-ML-clean** | hotspot | 16 | 1.464753e-06 | 1485.72 | 1330.07 | 13 | 192 | 0 | 0 | -3.57e-03 | +19.72 |
| **SANAA5-ML-clean** | S1 | 16 | 1.560584e-06 | 1750.62 | 1594.97 | 13 | 231 | 0 | 0 | -3.07e-02 | +58.62 |

SANAA5-ML reproduces its pinned rows (hot spot / S1 against 3-digit values). **The -clean rows are the D.5.3 denominator.**
Consistency note: -clean vs the 18 Oct nets differs by +3.5 % cost / −3.1 % err on S1 and +1.3 % cost on the hot spot at
Nt = 16 (+3 / +9 solves = one more correction-action); DECISIONS.md:14 says "unchanged within 1 %" — that holds for the
cost-at-error tables, not row by row. So clean-vs-legacy retraining alone already spends ~3.5 % of the 5 % budget on S1:
a JAX reproduction that is as different from -clean as -clean is from SANAA5-ML could fail the row-wise gate.

## Role notes (benchmarker)
**Adding `SANAA5-ML-jaxlegacy` / `SANAA5-ML-v2` without touching frozen entries.**
- Model resolution: `est_model=<name>` → `models/<name>/weights.pkl`; `pred_model=<tag>` → `models/predictor3_<tag>/weights.pkl`
  (rhem3.py:24-27, paths.py:7). `MODELS` = `HOI_MODELS` or **the repo `models/`** — not under `HOI_ROOT` (paths.py:6), so
  `HOI_ROOT=$SCRATCH/...` on ORCD still loads nets from the repo; trainer writes there too (orcd_train.sbatch).
- Entry = a copy of the `SANAA5-ML-clean` line (registry.py:32) with only the two model names changed, appended as new keys
  (not inside `PRODUCTION`, registry.py:63, which stays as is):
  ```python
  'SANAA5-ML-jaxlegacy': lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3_jaxlegacy', pred='ml3', pred_model='jaxlegacy', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
  'SANAA5-ML-v2':        lambda p, **kw: RHEM3(p, solver='hybrid', est='ml', est_model='estimator3_v2',        pred='ml3', pred_model='v2',        L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw),
  ```
  i.e. nets `models/estimator3_jaxlegacy`, `models/predictor3_jaxlegacy` (to agree with trainer) and `models/estimator3_v2`,
  `models/predictor3_v2` (orcd_train.sbatch default names). No refactor of existing lines, one DECISIONS.md line each
  (ruling 5). The registry file is the right home (not a runtime `REGISTRY[...] = ...` patch): orcd_benchmark.sbatch,
  run_group.sh and `benchmark.run` look the name up in the module dict, so a side-module patch is invisible to them.
- Guard proposal (for the supervisor, not done): a test that pins the source text of every `PRODUCTION` entry
  (sha of `inspect.getsource` lines) so an accidental edit fails CI; the regression rows already pin SANAA5-ML numerically.
- Precondition checks before any ladder: both weight files exist; predictor meta has `arch` ∈ rhem3's list, `channels`,
  `macs_per_point`; estimator meta `mu, sd, macs`; a one-run smoke (`benchmark.run one`) on heater N16 compared with
  SANAA5-ML-clean.

**The 5 % `jaxlegacy` check (D.5.3).** Rows: the three SANAA5-ML settings of test_regression.py (heater, hot spot, S1;
Nt = 16) with `SANAA5-ML-clean` as the denominator (baseline table above); criterion |err_jax/err_clean − 1| ≤ 0.05 and
|C_jax/C_clean − 1| ≤ 0.05 per row, reported per row (no pooling). Proposed extension on ORCD: the full T0 ladders (9
settings, Nt = 4…1024) for both entries, so the 5 % also holds at the coarse steps where the predictor guard / fallback
fire and at fine steps where the estimator sets the stop rule. Note -clean vs SANAA5-ML differ by 0.2 % on F1 Nt = 64
(B.3), so 5 % is loose for err but cost is a step-count quantity: one extra correction in 13 steps ≈ 3 solves ≈ +15 f-eq
(~1 %) — a fallback on one step can move cost by >5 %; report npredfb / nsubfb / nmloff beside each row.

**Tables I will produce** (per group; no pooled or averaged numbers, rule 18).
1. D.6 evaluation (evaluate.py on val, T1, T2, T3, T5, T6): one row per (family, M, Nt) — estimator rms / max log10 error,
   count; predictor median and max ‖u^ML − u₁‖/‖u^rat − u₁‖, median quintic ratio, count; rows for `estimator3_clean` /
   `predictor3_small_h3_clean` beside `*_v2` (does the new net beat the legacy one on the same records?). Needs the M key
   (discrepancy 7).
2. Benchmark (compare per group): one block per setting = (physics, M); rows = SANAA5-ML-v2, SANAA5-ML-clean, rHEM3 and
   the PRODUCTION competitors ARK3, ETDRK4, EXPRB43, ROS3P, SDIRK3, BDF4 (+ SANAA-ML, rHEM2-E3); columns C@1e-3/1e-6/1e-8
   total and steady, **1-D and 3-D currency**, Δt_max, wall at the cost-at-error point, flags (rejected_regime,
   npredfb/nsteps, nmloff); speed-up of v2 over each competitor (not ARK3 only) and over -clean; `*` split into
   "stability-limited (competitor)" vs "ladder floor (ours)". Then a family × M matrix of the v2/ARK3 ratio per target
   (one cell per setting, the transfer map across M = 128…4096). Requires extending compare.py (not frozen) — the cost
   model itself (cost.py formula, protocols.py) untouched.

**Open risks.**
- Windows MAX_PATH for row/record paths under deep HOI_ROOTs (laptop only).
- orcd_benchmark.sbatch array size and ladder (discrepancy 11) — fix before the first benchmark submission or rows are
  silently missing; compute `--array=0-$((n_settings*n_schemes-1))` per group.
- On-disk leak audit vacuous when DATA missing (6).
- evaluate.py ≠ scheme loader (8): an M- or channel-subset v2 net needs evaluate.py updated in the same change.
- 3-D currency and steady cost not derivable from rows (13); headline claims (A.2) are in the 3-D currency.
- Runtime: SANAA5-ML on F1 M=128 Nt=64 ≈ 70 s on the laptop (b3_counts: 3 runs 3m35s); test suite 20 min. A T0 ladder
  to Nt = 1024 per scheme is ~20 min at M=128; M = 2048/4096 (T3) with dense L will be far slower (dense LU ∝ M³) —
  budget the 12 h limit per (setting, scheme) task.
- Lessons that bear: L003 (3.44 identity), L009 (two model loaders), L014 (docstring claims 2, 4, 5), L016 (`_fmt`
  `if not v` passes NaN cost; compare `not (a and b)`), L022 (read_rows casts by string heuristic — guarded by try, OK),
  L025/L026 (on-disk audit), L029.

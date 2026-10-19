# S3 review — v4 merge diff (b2dadf0c..7cc405a6)

Reviewer, fresh context, 2026-10-19. Scope: `git diff b2dadf0c 7cc405a6 -- HighOrderIntegration_18oct_v2` (27 files). Paths below are relative to `HighOrderIntegration_18oct_v2/HighOrderIntegration/`. The package is `HighOrderIntegration/` inside it.
Read: TEAM_BRIEF_stage3_AUTONOMY.md, TEAM_BRIEF_stage3b_RULINGS_19oct.md, S3_merge.md, S3_reviewer.md, the v4 patch (`scratchpad/v4_additions/.../v3_to_v4.patch`).
Checks run: a code read of every code hunk. Python sanity (jx venv): `campaign_ladder()` and `pairs()` counts. Grep for numpy-2 aliases and NaN-truthiness patterns. I did not rerun the 98-test suite.

## Verdict: no HIGH. Nothing blocks ORCD acceptance (P3/P4) or the T0campaign reproduction gate (P5).

## 1. Were the agents' edits kept?
Yes. The diff does not touch `rhem2.py` (rejected-record fix at :273 present), `datasets.py` (qc / iter_records / balanced_subsample / array_plan present), `paths.py` (data_root, DATA_LEGACY present), `leak_audit.py`, `acceptance_jax.py`, `lockstep_jax.py`, `orcd_lockstep.sbatch`, `orcd_train.sbatch`, the JAX trainers, or `evaluate.py`. All are in the 7cc405a6 tree.
- `integrators/registry.py`: the `SANAA5-ML-jaxlegacy` and `SANAA5-ML-v2` keys are kept. `ARK3-NI` is in PRODUCTION. FIGURE_SET is added.
- The sbatch OFFSET chunking is intact. Only the usage text changed.
- `datasets.py:39` still pins `KrylovRational`. The new `HOI_BACKEND=banded` default does not reach record generation, so training data is unchanged.

## 2. CAMPAIGN_LADDER, dt_max, dense-phi cut
- `benchmark/group.py:60-64` gives Nt = 4, 8, ..., 32768 (14 rungs, checked). It stops when err <= FLOOR (1e-9) with at least two stable points (`:88`). `run_pair` ignores the splits ladder for every constant-step group, which matches ruling 2. The 'tol' adaptive branch is unchanged. Neither `compare` nor `figures` reads splits ladders. Correct.
- dt_max: `stability_limit` (protocols.py:122) bisects with integer Nt between the largest unstable rung and the coarsest stable rung, up to 8 halvings. `_read_row` now returns N and dt, so a resumed pair can be bisected. Correct.
- Pair counts: T0campaign 9x9 = 81. T3sweep 29x9 - 14x2 = 233. Both checked.
- Dense-phi cut (ETDRK4/EXPRB43 not run above M = 512): this is not an unauthorised fairness change. It is the 18 Oct 18:55 decision (DECISIONS.md:52, "Sanaa + Claude"), and the compare header and the figure docstring state it. protocols.py has no per-scheme M rule. It does not affect T0campaign (M <= 256). Caveat: no claim at M >= 1024 may be read as "beats the exponential schemes".

## 3. Currencies
- `cost` = `c.cost()` (r_heat 5) is C_5. `cost1d` = `c.cost(r_heat=1)` is C_1. `cost3d` uses r_heat 5 with ML at 3000 flops per f-point. `wall` is the measured time. Labels: $C_5$, $C_1$, $t_{\mathrm{wall}}$. All match Sanaa's definitions (solve = 5 f vs 1 f).
- `cost_start1d` (integrators/base.py:104) is taken at the same moment as `cost_start`, from the same counters, with r_heat = 1. It is exact in both start paths (ramp and practical_start). It is NaN when a run fails before its start ends, and `steady_rows` then drops the row instead of guessing. The test checks that (cost_start - cost_start1d) is a multiple of 4. Correct.
- ARK3-NI is charged fairly on the default back-end: Banded inherits Krylov's GMRES `newton_solve` with jmv. The dense `_jac_stiff` (n tangents) is only reached on DenseExact.

## 4. Frozen protocols.py: stiffness_number returns None
Justified and safe. v4 guessed `k0*u^3` when an equation has no `diffusivity` attribute. Every family on F-D and the campaign groups (F1, F2, F5) has `diffusivity`, so no campaign row changes. The only reader is `figures.py:211`, which is guarded by `_fin`. None is written to the CSV as '' and stays '' on read. The test suite passes.
Process: this change goes beyond the v4 code. It is logged in DECISIONS.md:73, but under the brief's stop rule (any frozen-file change beyond v4 or the rulings) it needs Sanaa's ratification. LOW.

## 5. Bug fixes: all verified correct
- `\tfrac` and `\big` are gone from the titles. A test parses every title in mathtext.
- F-S table: `largest_stable` (stability_regions.py:766-769) returns the last stable point; NaN counts as unstable. Checked by hand: SSPRK3 at z_L = -1 gives 1.51 (= 2.51 - 1); at z_L = -10 it gives 0.
- NaN guards: `_nan` and `_blank` replace the truthiness tests. `cost_at` returns `(None, 'invalid')` on a non-finite value.
- LAPACK: `gbtrf` and `gbtrs` info are both checked.
- `fig_D` raises `FileNotFoundError` when the limits file is missing; `_groups` refuses runs at several T.
- L016 (NaN truthiness, min/max with NaN): no `v if v else` patterns remain in benchmark/. Every min and max runs over finite, filtered values (`_fin` or `r['err'] > 0`), and `cost_at` returns 'invalid' before `min(met)`. Clean.
- L021 (numpy-2 aliases): no `np.trapz`, `float_`, `complex_`, `in1d`, `row_stack`, `product`, `NaN`/`Inf` aliases or `msort` in any added file. Clean.

## Findings
**MED**
- M1 `benchmark/compare.py:66`: the `dt_max` column is the largest stable *ladder* dt. F-D (figures.py `_dt_max`) uses the *bisected* limit from `results/limits/`. The table and the figure will print different dt_max for the same pair. Fix: read the limits JSON, or rename the column `dt_stable_rung`.
- M2 `integrators/linear/banded.py:25`: `band_structure` runs `np.nonzero` over the dense n x n matrix on every factorisation, and L is still formed dense. That costs O(M^2) per factor and per step. At M = 2048-4096 the `wall` column measures dense formation and scanning, not O(M bw^2) solves. Counted costs are unaffected. Label wall as "dense-L harness" in T3sweep captions, or cache the band structure per equation.
- M3 `scripts/orcd_benchmark.sbatch:6` (12 h): T3sweep M = 4096 runs the ladder to 2^15 if a scheme plateaus above 1e-9, plus up to 8 bisection runs, plus the dense-Jacobian Radau reference. Size the time limit before launch. This is the same as the merge report's open item, confirmed. T3sweep waits for the v2 nets anyway.

**LOW**
- L1 `benchmark/group.py:18`: the docstring says "protocols.py is not changed", but v4 changed it. This is an L014 comment claim; fix the wording.
- L2 `benchmark/group.py:89`: a fully resumed pair (all rows kept) re-runs the bisection every time. Store the limit and skip if the file exists.
- L3 `benchmark/protocols.py:120`: `json.dump(..., open(path, 'w'))` leaves the file handle open. Use `with`.
- L4 `benchmark/cost.py:23`: if any stable row lacks `cost1d` (for example old rows mixed into a group directory), the whole cell becomes '—'. This is intended strictness, but keep new campaign groups free of pre-merge rows.
- L5 `scripts/orcd_generate.sbatch:60`: R2 (19 Oct) now allows T-group records. The `T3*` guard still blocks T3 records unless ALLOW_PARKED=1. That is acceptable until the datacoder states T3 feasibility, but the comment "never records" now applies only to T0campaign and T3sweep.
- L6 protocols.py:81: the stiffness_number process point (section 4). Separately, diff4 sigma uses 4 kappa/dx^2 instead of 16/3 (the merge report's open item). Affects T4 only.
- L7 `integrators/competitors/imex.py:883`: the ARK3NI docstring says "preconditioner solves = nS". That holds on Krylov and Banded only. On DenseExact the Jacobian is dense (n J per Newton iteration). Say so.

Not in this diff: the trainer's new D.5 acceptance change (earlier review findings A1 and A2) is not committed yet (the working tree is clean apart from S3_merge.md). Review it when it lands.

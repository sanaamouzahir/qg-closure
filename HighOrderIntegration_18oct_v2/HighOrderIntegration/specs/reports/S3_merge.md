# S3 — merge agent: v4 additions into the repo (commit 2)

Date: 2026-10-19. Git root `C:\Users\mouza\Downloads\qg-closure`, branch `e1-land`.
Commit 1 = `b2dadf0c` "HOI v3 tree as of 18 Oct (pre-v4 merge)" (supervisor, Sanaa-authorised); recorded in `specs/DECISIONS.md` (2026-10-19 13:40 merge).
Commit 2 = `7cc405a6` "HOI v4 merge (git apply v3_to_v4.patch + hand-merge)", pushed to origin e1-land (b2dadf0c..7cc405a6); 27 files, all under HighOrderIntegration_18oct_v2/. (This hash line was added after the commit; it is uncommitted.) "HOI v4 merge (git apply v3_to_v4.patch + hand-merge)".

## 1. Patch result

Command (from the git root):

    git hash-object -w <v3 zip>/{benchmark/compare.py, integrators/registry.py, specs/DECISIONS.md}   # base blobs 85e5293, 28da381, 89b6b1d
    git apply --3way --directory=HighOrderIntegration_18oct_v2/HighOrderIntegration v3_to_v4.patch

- The base blobs of the three agent-edited files were not in the object store (the repo never held v3 itself). They were written from `scratchpad\v3_baseline\` (hashes equal the patch's `index` lines), so the 3-way could run. No CRLF / whitespace option was needed; files were written LF and git normalises (`core.autocrlf=true`).
- 22 files: 20 applied cleanly (6 new: `benchmark/figures.py`, `benchmark/stability_regions.py`, `integrators/linear/banded.py`, `specs/PLOT_CONVENTIONS_TEST.md`, `specs/sample_figures_mock.py`, `tests/test_campaign.py`).
- `integrators/registry.py`: 3-way auto-merge, no conflict. The agents' `SANAA5-ML-jaxlegacy` and `SANAA5-ML-v2` keys are kept; v4's `ARK3NI` import, `'ARK3-NI'` key, `PRODUCTION += 'ARK3-NI'` and `FIGURE_SET` are in. **ARK3-NI is in PRODUCTION** (ruling 2).
- 2 conflicts, hand-merged (section 2). The `samples_real/` folder of the zip was not copied (not part of the patch).

## 2. Conflicts and resolutions

| file | conflict | resolution |
|---|---|---|
| `specs/DECISIONS.md` | ours = 16 agent lines (17:31–19:00) after "15:50 (Sanaa)"; theirs = v4's 17:25, 18:55, 19:40 sections at the same place | both kept, agents' lines first, v4's three sections after them verbatim (append-only). 17:25 duplicates the 18:05 datacoder lines; kept for the record. Merge lines appended at the end. |
| `benchmark/compare.py` | ours = agents' rewrite (T in the setting key, `[stab]`/`[floor]`, `cost3d` + exact `steady3d`, wall beside, several refs, `_fin` guards, utf-8); theirs = v4 minimal edit (`key=` per currency, one file per currency, back-end in header, no T, `if not v` guards) | agents' file as base, with v4's intent: back-end in the header, the C_1 currency `cost1d`, Sanaa's column names. One table per group (`results/tables/<group>.md`), one line per (scheme, target): `cost`, `cost1d`, `cost3d`, `steady(cost)`, `steady(cost1d)`, `steady(cost3d)`, `wall`, `dt_max`; speed-ups per ref in all three counted currencies. The steady logic moved into `cost.steady_rows(rows, key)` (one source, L009). v4's three-file split dropped: the ruling names *columns* `cost`, `cost1d`, `wall`, and wall must never stand alone. |

Semantic conflicts resolved during the merge (no text conflict):

| item | agents' state | v4 | resolution |
|---|---|---|---|
| benchmark ladder | `group.py` ran each setting's splits ladder literally (18:30 ruling) | `CAMPAIGN_LADDER = (4, 2**15)` meant (Nmin, Nmax) for doubling; `group.py` would have run Nt = 4 and 32768 only | ruling 2: `group.py` runs the doubling ladder 4, 8, ..., 2^15 with the FLOOR stop for every constant-step benchmark; splits ladders are not used by benchmarks. `group.campaign_ladder()` |
| dt_max for F-D | `group.py` wrote no limits | `figures._dt_max` read `results/limits/` or silently fell back to the coarsest rung | `group.py` bisects (`protocols.stability_limit`) and writes `protocols.save_limit` after each ladder; `fig_D` refuses a missing file |
| exponential schemes | no guard | "run only to M = 512" (18:55), no code | `group.pairs` drops ETDRK4/EXPRB43 x M > 512 |
| steady C_1 | — | `steady_rows` scaled `cost1d` by the C_5 start fraction (approximate) | exact: `Integrator.advance` records `c.cost_start1d`; `group.py` writes row field `cost_start1d`; rows without it are dropped from the steady C_1 cell |
| park guard | `orcd_generate.sbatch` refused `T3|T6` exactly | new groups `T3sweep`, `T0campaign` | pattern `T0campaign|T3*|T6*` (benchmark-only groups never generate records) |
| sbatch usage text | examples on T1/T5 | — | examples on `T0campaign` / `T3sweep`, ARK3-NI in SCHEMES; `run_group.sh` comment updated |

Kept untouched (checked present after the merge): `rhem2.py` rejected-record fix (line 273), `datasets.py` (meta / qc / iter_records / balanced_subsample), `paths.py` data_root / DATA_LEGACY, `leak_audit.py`, `orcd_train.sbatch`, JAX trainers, `acceptance_jax.py`, lockstep files, `evaluate.py`.

## 3. Bug fixes (symptom -> cause -> fix -> path)

1. F3/F4/F5 figure titles crash at savefig -> `\tfrac` and `\big[...\big]` are not matplotlib mathtext -> `\frac{1}{2}`, `\frac{T}{p_0c_p}`, plain brackets; new test renders every family's full title -> `benchmark/figures.py` (EQ), `tests/test_campaign.py::test_every_family_title_parses_in_mathtext`.
2. F-S table "largest stable |z_N|" = 0.02001 for SSPRK3 at z_L = -10, where SSPRK3 is unstable at z_N = 0 -> `axis_extents` returned the FIRST UNSTABLE scan point, the scan skipped z_N = 0, and NaN rho counted as stable -> returns the last point of the stable run from z_N = 0 (0.0 if unstable at 0; inf = stable over the whole 8|z_L| scan, printed ">= 8|z_L| (scan end)"); NaN = unstable -> `benchmark/stability_regions.py`, `figures.py` (table text), test `test_fs_table_reports_largest_stable_not_first_unstable` (SSPRK3 z_L=-10 -> 0; z_L=-1 -> 1.51).
3. `figures` NaN truthiness (`v if v else np.nan`, `d if d else ''`) -> NaN is truthy, plotted/written as a number -> `_nan` / `_blank` finite guards -> `figures.py`.
4. `fig_D` silent fallback to the coarsest stable rung when no limits file exists (labelled dt_max) -> raises `FileNotFoundError`; the tiny-group test now stores limits through the real path -> `figures.py`, `tests/test_campaign.py`.
5. `figures._groups` merged runs of one setting at two T -> refuses (ValueError) -> `figures.py`.
6. `cost_at` on a NaN / non-positive value -> log() of NaN / ValueError -> returns `(None, 'invalid')` -> `benchmark/cost.py`.
7. `protocols.stiffness_number` silent `kappa = k0 u^3` guess for equations without `diffusivity` (e.g. Acoustics1D has dx) -> returns None (sigma undefined) -> `benchmark/protocols.py` (frozen; v4 code only, fairness rules unchanged; DECISIONS line).
8. `banded.py` ignored LAPACK `gbtrs` info -> raises `LinAlgError` -> `integrators/linear/banded.py`.
9. Comment claims (L014): `tests/test_banded.py` / `tests/test_figures.py` do not exist -> `tests/test_campaign.py`; "O(M)" back-end -> "O(M bw^2) per solve, L still formed dense" -> `banded.py`, `stability_regions.py`, `protocols.py`.
- numpy >= 2: no `np.trapz`/`np.float_`/`in1d`/... in any added code (grep).

Labels: `cost.CURRENCIES` = `C_5`, `C_1`, `t_{\mathrm{wall}}` (+ `cost3d`); figure y-labels are `$C_5$`, `$C_1$`, `$t_{\mathrm{wall}}$`.

## 4. Tests and leak audit

`python tests/run_tests.py` (jax venv `scratchpad\jx`, python 3.12.10, numpy 2.5.1, scipy 1.18.0, matplotlib 3.11.1, jax 0.11.2; HOI_ROOT / HOI_MODELS = `scratchpad\hm`, models copied from the repo): **98 passed, 0 failed, 0 skipped** in 373 s (log `scratchpad\hm	ests_merge.log`). test_campaign.py alone: 30 passed (v4's 24 + 6 new merge tests). The 3 warnings are overflow inside deliberately unstable runs of the tiny figure group.

Leak audit (in-memory, `python -m HighOrderIntegration.ml.validation.leak_audit`): `leak audit: train / val / test are disjoint (train:2890, val:24, T0:9, T0campaign:9, T1:26, T2:6, T3:6, T3sweep:29, T4:5, T5:36, T6:6, T7:3)` — GREEN. The on-disk audit needs the ORCD data roots (P3/P8).

No T-group records generated. No benchmark run. No data written into the repo.

## 5. Open items (not done here)

- `protocols.stiffness_number` uses 4 kappa/dx^2 for diff4 too (Gershgorin bound there is 16/3 kappa/dx^2): sigma mislabelled on diff4 variants (T4); not on T0campaign / T3sweep. Frozen file, needs a decision.
- `orcd_benchmark.sbatch` time limit 12 h per pair; T3sweep at M = 4096 with Nt up to 2^15 plus bisection may exceed it (benchmarker to size before launch).
- AGENT_SPEC E.3 group names (`T0_M128`, ...) vs splits names `T0campaign`/`T3sweep`; E.5 observed-order table, F-M slope column, F-S A(alpha) not implemented (merge plan D11).
- Reference-solution cache for M >= 2048 (AGENT_SPEC E.1) does not exist yet (P5 task).

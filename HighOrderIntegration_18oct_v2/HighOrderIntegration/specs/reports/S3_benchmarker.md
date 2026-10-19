# S3 — benchmarker: G.2.4 reproduction gate (T0campaign), T3sweep split, reference cache

Date 2026-10-19. `<sp>` = `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-HighOrderIntegration-18oct-v2\ef504f8c-40f7-472b-93eb-f90be56f28a3\scratchpad`.
Code: ORCD deploy `~/hoi_v2_2c94232f` (commit 2c94232f = 7cc405a6 + .gitattributes + 2 reports, LF). Back-end Banded (default).
Rows: ORCD `/home/sanaamz/scratch/HighOrderIntegration/results/rows/T0campaign/` (941 CSV, one per run); limits `.../results/limits/T0campaign/` (108 JSON); laptop copy `<sp>\hoi_benchmarker\s3f\rows\T0campaign\`.

## Verdict: G.2.4 FAILS on the per-row rule. Lane STOPPED. Whole campaign NOT launched.
- Job 26381362 (`scripts/orcd_benchmark.sbatch`, mit_normal, `--array=0-107%50`, `--time=09:30:00`): 108/108 COMPLETED, 0 tracebacks (`<sp>\hoi_benchmarker\s3f\sacct.txt`). The first submit, 26381048, was cancelled because its 12 h limit overlaps the `monthly_maint` reservation (2026-10-20 00:00-21:00). It was resubmitted with a 9.5 h limit (command-line change only).
- Schemes (12): SANAA5-ML, SANAA5-ML-clean, SANAA-ML, rHEM3 (18 Oct nets), ARK3, ARK3-NI, ETDRK4, EXPRB43, ROS3P, SDIRK3, BDF4, SSPRK3. Settings: the 9 T0 settings, CAMPAIGN ladder 4*2^k.
- 18 Oct reference rows: `results/legacy_18oct/`.
  - heater / hot spot: `rows_ref_{heater,hotspot}_128.csv`, `rows_clean_*128.csv`, `rows_ml_*128.csv`, `rows_mlclean_*128.csv`.
  - Burgers: `rows_clean_burgers_*.csv`, `rows_ml_burgers_*.csv`, `rows_mlclean_burgers_*.csv`.
  - S1-S4: `rows_stiff_S*.csv`, `rows_mlclean_S*.csv`.
  - No key appears twice with different values across these files. `rows_heater128.csv` and `rows_hotspot128.csv` are the older exact-start rows; they are not used.
  - Map: F1 M128 = heater128, F2 M128 = hotspot128, F3 smooth/steep k0 0.2 = burgers_smooth/steep, F3 smooth k0 0.02 = burgers_conv, F1 S150 = S1, F1 k0 10 = S2, F2 A5 k0 3 = S3, F1 M256 k0 3 = S4.
- Match rule: the stable flag is equal; |d err| <= 1e-6 err (both inf counts as equal); |d cost (C_5)| <= 1 f-eq. Wall is not compared (M2).
- All 941 rows: **87 MATCH bitwise, 507 MATCH, 187 MISMATCH, 160 with no 18 Oct row.** The 160: ARK3-NI 87 (new scheme), SSPRK3 57, and 16 rungs past the end of the 18 Oct ladders.
- Full per-(setting, family, M, scheme, Nt) table of all 941 rows: `specs/reports/S3_benchmarker_G24_table.md` (+ `.csv`). Script: `<sp>\bm_scripts\g24_compare.py`.
- The narrow G.1/G.2.4 check passes: the 11 rows of `tests/test_regression.py` (heater Nt16 for SANAA5-ML, -clean, SANAA-ML, ROS3P, ETDRK4, BDF4; heater ARK3 Nt64; hot spot and S1 SANAA5-ML/-clean Nt16) all MATCH on ORCD.

## The 187 mismatches by class (each row is listed in the table file, verdict MISMATCH)
| class | rows | schemes | size |
|---|---|---|---|
| A. Newton-GMRES count flips: err <= 1e-6 rel, cost differs | 93 | SDIRK3 61, BDF4 32 | d cost up to 594 f-eq (S3 BDF4 Nt4096: 210840 vs 210246) |
| B. cost and err both move | 22 | SANAA5-ML 6, -clean 5, SANAA-ML 5, rHEM3 2, SDIRK3/BDF4 4 | err up to 13 % (burgers_conv Nt4: SANAA-ML 6.08e-7 vs 5.37e-7; SANAA5-ML/-clean/rHEM3 5.48e-7 vs 6.15e-7); d cost up to -136 (burgers_conv SANAA5-ML Nt64) |
| C. err < 1e-8 differs, cost equal | 57 | all | rel d err 1e-6 to 2e-4. Radau rtol 1e-12 noise is ~1 % of a 1e-10 error |
| D. err >= 1e-8 differs, cost equal | 10 | SANAA-ML 6, SANAA5-ML, -clean, rHEM3, ARK3 | e.g. burgers_conv SANAA-ML Nt128: 1.809e-9 vs 1.806e-9 |
| E. both unstable, cost to blow-up differs | 5 | ARK3 2, ROS3P 2, SSPRK3 1 | d cost <= 23 |

Laptop A/B: same code, Banded vs Krylov (`<sp>\hoi_benchmarker\s3f\g24_ab_laptop.txt`, script `<sp>\bm_scripts\g24_ab.py`).
- SDIRK3/BDF4: Banded == Krylov in every digit and count on the laptop. heater SDIRK3 Nt4: laptop 8310 (= 18 Oct), ORCD 8304. heater BDF4 Nt8: laptop and ORCD 2706, 18 Oct 2688. Class A is machine round-off flipping GMRES counts. It is not caused by the back-end.
- SANAA5-ML burgers_conv Nt4: Banded err 5.499e-7, cost 3599.0 (nS 510, nL 1310). Krylov err 6.152e-7, cost 3577.5 (nS 507, nL 1301; Krylov cost = 18 Oct). Nt64: Banded 5656.0 vs Krylov 5578.0. **The back-end changes SANAA's counted cost on Burgers.** So E.3's "rows identical across back-ends" fails here. This belongs to the R6/v5 guard (Sanaa's fix); I did not touch it.
- S1 SANAA5-ML Nt4: Banded and Krylov both give 2867.72 (= ORCD); 18 Oct has 2887.32. This comes from a code or machine change since 18 Oct, not from the back-end.
- Reading: SANAA's discrete choices (estimator check, L refresh, substep fallback) and the GMRES stop counts react to round-off. Digit-level agreement across machines cannot hold for those rows. Relaxing G.2.4 is a supervisor/Sanaa decision; the rule is unchanged.

## Per-pair wall on ORCD (T0campaign; M = 128, S4 M = 256), seconds incl. bisection (`sacct.txt`)
| setting | SANAA5-ML | -clean | SANAA-ML | rHEM3 | ARK3 | ARK3-NI | ETDRK4 | EXPRB43 | ROS3P | SDIRK3 | BDF4 | SSPRK3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heater128 | 5 | 5 | 5 | 5 | 5 | 16 | 55 | 73 | 8 | 12 | 6 | 10 |
| hotspot128 | 7 | 8 | 11 | 8 | 10 | 33 | 138 | 193 | 14 | 31 | 23 | 5 |
| burgers_smooth | 5 | 5 | 5 | 5 | 5 | 7 | 16 | 22 | 9 | 10 | 5 | 5 |
| burgers_steep | 9 | 9 | 12 | 9 | 13 | 40 | 90 | 217 | 50 | 57 | 15 | 7 |
| burgers_conv | 4 | 5 | 5 | 4 | 4 | 7 | 21 | 20 | 9 | 18 | 5 | 3 |
| S1 | 5 | 5 | 7 | 5 | 5 | 20 | 65 | 88 | 6 | 14 | 6 | 24 |
| S2 | 3 | 3 | 4 | 4 | 5 | 17 | 33 | 84 | 5 | 11 | 5 | 23 |
| S3 | 16 | 16 | 34 | 20 | 29 | 114 | long | long | 98 | 100 | 68 | 10 |
| S4 (M256) | 4 | 4 | 5 | 5 | 6 | 23 | 252 | long | 7 | 16 | 5 | 5 |
"long" = the 3 longest tasks; exact ElapsedRaw values are in `sacct.txt`.

## (a) T3sweep split: PREPARED, NOT SUBMITTED (R5: every job < 12 h)
- 233 pairs, 9 schemes (the sbatch usage line: SANAA5-ML-v2, SANAA5-ML-clean, ARK3, ARK3-NI, ETDRK4, EXPRB43, ROS3P, SDIRK3, BDF4). FIGURE_SET also contains SANAA5-ML and SSPRK3; the supervisor should decide whether to add them.
- Pair indices by M (from `group list T3sweep`):
  - M128 `0-8,48-56,96-104,144-152,192-200`
  - M256 `9-17,57-65,105-113,153-161,201-209`
  - M512 `18-26,66-74,114-122,162-170,210-218`
  - M1024 `27-33,75-81,123-129,171-177,219-225`
  - M2048 `34-40,82-88,130-136,178-184,226-232`
  - M4096 `41-47,89-95,137-143,185-191`
- Estimate: per-step work today is O(M^2) (dense L formed, plus an `np.nonzero` band scan per factorisation; M2). So pair time ~= T0 time x (M/128)^2.
- The slowest non-phi T0 pairs are on the F2 A5 k0 3 physics (S3 row): ARK3-NI 114 s, SDIRK3 100 s, ROS3P 98 s, BDF4 68 s.

| M | factor | slowest pair (S3 physics) | F1 heater pairs | plan |
|---|---|---|---|---|
| 128-512 | 1-16 | <= 0.5 h; ETDRK4/EXPRB43 at 512 several h | minutes | one array, 12 h |
| 1024 | 64 | ARK3-NI ~2 h | <= 20 min | one array, 12 h |
| 2048 | 256 | ARK3-NI ~8 h | <= 1.2 h | after the ref cache: array + one `afterany` continuation on the same indices (finished rungs are kept) |
| 4096 | 1024 | ARK3-NI ~32 h; SDIRK3, ROS3P ~28 h; BDF4 ~19 h | <= 4.5 h | NOT schedulable. The finest rung alone is ~16 h > 12 h, and chaining cannot split a rung. Wait for v5 (removes the O(M^2) part), or measure with a pilot first |

- Pilot (not written as a job yet): time Nt 4 and 8 per scheme at M 2048/4096 on F2 A5 k0 3, into a scratch `HOI_RESULTS`. This replaces the extrapolation.
- Also: the maintenance window (2026-10-20 00:00-21:00) blocks any job whose limit crosses it.

## (b) Reference cache for M >= 2048: PREPARED, NOT SUBMITTED (review before run)
- NEW, uncommitted: `HighOrderIntegration/benchmark/refcache.py`.
  - `list` / `build` over the 9 T3sweep settings with M >= 2048: F1, F2, F1-S150, F2-A5 at 2048 and 4096; F5 at 2048.
  - It calls the same `Equation.reference()` (Radau rtol 1e-12, atol 1e-13).
  - It pickles the OdeSolution with meta: spec, n, T, rtol, atol, u0 sha256, scipy/numpy versions, nfev/njev/nlu, wall. The write is atomic.
  - `install(eq)` refuses a file whose meta does not match.
- NEW, uncommitted: `scripts/orcd_refcache.sbatch`: mit_normal, 8 cpus (dense LU threads), 32 G, 12 h, one task per setting. Run a pilot on one M=2048 index first.
- EDIT, uncommitted: `benchmark/group.py`, 2 lines: `run_pair` calls `refcache.install(eq)` (no-op when no file exists).
- Laptop proof (output `<sp>\..\tasks\butu3sxq5.output`), F1 and F5 at M128:
  - cached vs fresh `ref_at`: max diff 0.0 at t = 0, 0.37T, T;
  - sigma identical; the ARK3 Nt16 row is identical;
  - a file for the wrong setting is refused (`spec` mismatch);
  - Radau at M128 takes 22 s (F1: 2079 steps, njev 6, nlu 24).
- Caveats: the pickle is bound to the scipy version (checked in meta). Size ~ steps x n x 3 x 8 B, about 200 MB at M4096.

## Coordinator questions
- One CSV per run: yes, `results/rows/<group>/<label>__<scheme>.csv`. **But a rerun does NOT overwrite.** `group.run_pair` reads an existing row file ("kept") and skips that run.
  - For the v5 wall rerun at M >= 512: move those files aside or use a fresh `HOI_RESULTS`, or apply P4.
- `wall` still appears in `compare.py` (column, :60) and `figures.py` (:233, currency loop). R6 forbids that until v5: see P3.

## Proposed patches (NOT applied)
- P1 (M1) `compare.py:66`: `dt_max` becomes the bisected limit from `results/limits/<group>/<physics>__N<M>__<scheme>.json`.
  - Move `figures._dt_max` (figures.py:185) into `cost.py` as the one reader both use.
  - Keep the ladder value as `dt_stable_rung`, and print `capped`.
- P2 (L2) `group.py:89`: skip `stability_limit` when the limits JSON exists and every rung was kept.
- P3 (R6): drop the `wall` column at `compare.py:60`; loop only over `('cost','cost1d')` at `figures.py:233`. Put both behind `WALL_REPORTED = False` until v5.
- P4 (R6 rerun) `group.py`: env `HOI_RERUN_MMIN=512` reruns and overwrites rows with M >= 512.
- Nothing proposed for the banded / Banded / step files (R6).

## Update 19 Oct evening: approved patches applied (P1-P4, refcache; Sanaa R8 G.2.4 rule recorded, gate NOT rerun)
- P1 `benchmark/cost.py`: `limit_path` + `dt_max(group, rows, scheme, missing)`, the one reader of `results/limits/`; `figures._dt_max` calls it (missing -> FileNotFoundError, as before); `compare.py` prints `dt_max` (bisected, '(cap)' marker, '—' without a file) and `dt_stable_rung` beside it.
- P2 `benchmark/group.py`: a pair whose rungs were all kept and whose limits file exists does not redo the bisection.
- P3 `cost.WALL_REPORTED = False`: no `wall` column in compare.py; `figures.make_all` plots `cost`, `cost1d` only; `fig_M`/`fig_E` refuse `wall` (ValueError) until v5.
- P4 `HOI_RERUN_MMIN=<M>`: rungs of settings with M >= <M> are rerun and overwritten, bisection redone.
- refcache: `benchmark/refcache.py`, `scripts/orcd_refcache.sbatch`, hook in `group.run_pair`. NOT submitted (reviewer first).
- Tests: `tests/test_benchmark_s3.py` (5 new) + `tests/test_campaign.py:170` assertion updated (no wall column; dt_max + dt_stable_rung). Full suite, jax venv: `113 passed in 1615 s` (log `<sp>\hoi_benchmarker\s3f\tests_s3.log`).
- Campaign PARKED (R8). Prepared, not run: `<sp>\bm_scripts\sanaa_burgers_backend_ab.py` (laptop banded vs Krylov side by side on the 23 SANAA-family Burgers mismatch rows; 4 values already measured are in `<sp>\hoi_benchmarker\s3f\g24_ab_laptop.txt`).

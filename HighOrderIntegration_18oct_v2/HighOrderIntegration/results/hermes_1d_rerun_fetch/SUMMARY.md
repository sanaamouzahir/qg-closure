# HERM 1-D rerun against eight comparators: full report

HERM is plain Picard: the fixed-point iteration u_{k+1} = Φ(u_k) of the linearly implicit exponential scheme, with no neural network. (The JSON files still call it `HERMES`; the plots label it HERM.)

Job: mseas SGE job 1904765, run folder `run_2026-11-03_2217_rules_g7_20261024_halves`. It finished with exit 0, and every stage marker is present: refs, hermes, comparators, prices, plots, assemble. Fetched read-only on 4 Nov 2026 into this folder:
- `json/…/RUN/`: 52 case files, one per (case, grid M), with every HERM rung and every comparator run.
- `png/…/RUN/`: 14 plot folders with their captions.
- `log/…/job_1904765/hermes_job.log`.
- `csv/…/raw_runs_and_work/RUN/`: ASSEMBLE_SUMMARY.json, search/ (412 equal-error searches, each with a budget file), prices/ (30 price tables, as csv and json, plus price_stage_log.json) and stage_markers/.

The bulk runs/ and references/ folders (2.1 GB) were not fetched. Every number below was read from those files. Nothing was re-simulated.

**Setup.**
- Scheme rules: g7_20261024 (+ a NaN guard, bit-identical while every rate is finite).
- Fallback: halves. A failed step is redone as Δt/2 + Δt/2, and a failed piece is halved again, down to depth 4. There is no ramp.
- Reference: Radau IIA on the semi-discrete system, rtol 1e-12.
- Errors are relative, at the final time T, over all M grid points.
- Cost convention `hermes_1d_v1_counts_x_prices_nofeat_nobk_est_counted_start_excluded`:
  - cost = Σ (exact operation count × measured unit price) / (price of one f), in f-equivalents (f-eq), per (case family, M), on the same node (ibfdr-compute-0-2).
  - Feature builds and bookkeeping (norms, secants, stop tests) are excluded.
  - The error estimates are counted.
  - **The headline cost excludes the start.** The start is reported in its own column. The comparators' start, which is the ramp of their first step, is excluded the same way.
- Wall: 1 discarded warm-up + the median of 3 timed runs. A bisection probe was run once (wall_single). The wall is the whole run, start included.
- M is always the number of grid points.

**Equal error, exact.** For every HERM rung and every comparator, N* is the smallest whole comparator step count whose stable error at T is ≤ the HERM error. N* and N* − 1 are both measured. Nothing is interpolated. The ratio is the HERM cost / the comparator cost at N*, both without the start. Section (c) is the one exception: it reproduces the cost-vs-M plots, which interpolate.

## Contents
- 0. Headline
- 1. How to read every column
- 2. Integrity checks and three cross-checks against the raw json
- 3. Plot folders
- 4. Per (case, M): every HERM rung and every equal-error pair (52 sections)
- (a) Ranking of HERM's best cells
- (b) Every cell where HERM loses
- (c) Cost against M at fixed error
- (d) Cost against wall
- (e) Comparison with the old g7 inventory
- (f) Cases that failed or broke
- (g) Insights

## 0. Headline

- **Scope.** 52 (case, M) cells, 361 HERM rungs (303 ok, 58 rejected by the fallback), and 8 comparators. That gives 2,860 equal-error pairs per norm. Of these, 2,362 are exact L2 pairs at ok HERM rungs.
- **Win rate.** HERM is cheaper in 2,111 of those 2,362 pairs and loses 251.
  - Losses by comparator (losing pairs / exact pairs): ARK3 82/303, SSPRK3 77/280, ARK3-NI 32/303, BDF4 24/300, ROS3P 12/303, ETDRK4 12/291, EXPRB43 9/279, SDIRK3 3/303.
- **Lowest ratios.** The lowest ratios, 1.2e-4 to 1e-3, are all against SSPRK3, the explicit RK3, on the heater, hot-spot and transport cases.
  - All of them are on HERM's coarsest rungs, Nt = 4 or 8.
  - On those rungs the start covers 3 of the 4 (or 8) steps, so the start-excluded cost counts only 1 (or 5) steps.
  - SSPRK3 is held at N* by its explicit stability limit there.
  - Put the start back and drop the rungs where the start covers ≥ 25 % of the steps. HERM then still wins 1,739 of 1,920 pairs. The best ratios become 2.2e-3 (against SSPRK3) and 0.012 (against an implicit comparator limited by accuracy, BDF4).
- **Old inventory.** The old g7 inventory numbers are **confirmed**. 110 of the 143 matching (case, M, comparator) cells agree within 1.5×, 26 are more favourable to HERM, 7 are less favourable, and **no winner flips**.
  - Example: heater n = 3, M 2048, against ETDRK4. Old 0.0453. New exact ratio per rung 0.0087 to 0.058 (median 0.041; 0.059 with the start).
- **Wall against cost.** The wall agrees less well with the cost than the cost model assumes.
  - In 540 of the 2,362 pairs, HERM is cheaper in f-eq but slower in wall time.
  - Per priced f-eq, HERM's timed run is slower than the comparators', by about 1.2–1.3× at M ≤ 512 and about 4–5× at M ≥ 1024 (median over pairs; used as a diagnostic, full table in (d)).

## 1. How to read every column

**HERM rung table** (one row per HERM run at one Δt):
- **Nt**: number of main time steps over [0, T].
- **Δt** = T / Nt.
- **Δt/h_RK3**: Δt divided by h_RK3. h_RK3 = T / N_min, where N_min is the smallest whole step count at which explicit SSPRK3 is stable (error ≤ 10 at T), found by integer bisection. It is blank when SSPRK3 is unstable up to its cap N = 262,144. It measures how far past the explicit stability limit the step is.
- **err L2 / err Linf**: relative error at T against the reference, ‖u_N(T) − u(T)‖ / ‖u(T)‖, in the 2-norm and the max norm.
- **cost f-eq (no start)**: the headline cost. It is the sum of (exact count × unit price) over every operation after the start, divided by the price of one f evaluation. It counts every attempt, rejected ones included, every fallback piece, and the error estimates. It leaves out feature builds and bookkeeping (norms, secants, stop tests). The components (main, pass, newton, einv, est, pred) add up to it to 1e-9; this was checked on every row.
- **start f-eq**: the cost of the start phase. This is the one-step start that builds the history the multistep formula needs. It is kept out of the headline.
- **total f-eq** = headline + start.
- **start share: steps / cost**: the fraction of the Nt steps covered by the start (json `start_fraction`), then the start's fraction of the total cost.
  - **flag** marks rungs where the start covers ≥ 25 % of the steps (json `start_dominated`). On these rungs the start-excluded cost drops a large part of the time window.
  - Example: at Nt = 4 the start spans 3 steps and the headline counts 1 step.
- **f count (all / after start)**: raw number of right-hand-side evaluations f, over the whole run and after the start.
- **E⁻¹ actions (all / after start)**: one action = one real + one complex shifted banded solve (the partial fractions of the Padé (2,3) denominator). It is counted as the number of complex solves.
- **fallbacks**: main steps that failed and were redone as Δt/2 + Δt/2.
- **passes/step** = (all passes − start passes) / main steps.
- **q**: the measured contraction rate of the fixed-point iteration on that rung. Near 0 means fast convergence; near 1 means slow.
- **wall s**: measured wall time of the whole run, start included (median of 3 after 1 warm-up, single-threaded, one of 16 concurrent workers).
- **status**: ok, or rejected_regime (stable, but every main step was redone by the fallback, so the rung does not measure HERM at that Δt).

**Equal-error pair table** (one row per HERM rung × comparator; L2 norm unless stated):
- **outcome**:
  - **exact**: N* meets the HERM error and N* − 1 misses it, both measured.
  - **exact (N*−1 unstable)**: N* − 1 blew up, so the comparator is pinned at N* by its stability limit, not by accuracy.
  - **nm**: the search flagged the error as not monotone near N* (N* − 2 also meets, or a larger stable N misses again). N* is still the first measured crossing.
  - **ladder floor**: the comparator already meets the error at its coarsest run, N = 4. Then N* ≤ 4 and the ratio is a lower bound (shown "≥").
  - **not reached**: the comparator's ladder hit its step-count cap before reaching the error. There is no ratio.
  - **unit budget**: never happened. Each search had a 24 h budget; the largest use was 51 % (SSPRK3, transport n = 3, M 2048).
- **N*, N*−1**: the two comparator step counts.
- **comp err L2 at N* / at N*−1**: their measured errors.
- **comp cost at N* / at N*−1**: their costs in f-eq, without the start, same convention.
- **cost ratio** = HERM cost / comparator cost at N*. Below 1 means HERM is cheaper.
- **wall ratio** = HERM wall / comparator wall at N*. The comparator wall is the timed median, or the single probe wall if N* was only a probe.
- **Linf N*, Linf cost ratio**: the same search in the max norm.
- **(rung rejected)**: the HERM rung was rejected by the fallback. Its pairs are listed but used nowhere else.

## 2. Integrity checks (all passed) and three cross-checks against the raw json

Automatic checks over every row (361 HERM rows, 5,720 equal-error records, every comparator row):
- The cost components sum to the headline cost (relative 1e-9): 0 violations.
- Headline + start = total: 0 violations.
- Δt = T/Nt: 0 violations.
- The stored HERM error equals the rung's error: 0 violations.
- The comparator error stored at N* equals that run's own error: 0 violations.
- N* meets the error, and N* − 1 misses it or is unstable: 0 violations. There are 62 records where N* − 1 is unstable.
- Runs at the same N (timed and probe) have identical cost: 0 violations.
- The search/ files equal the records embedded in the case json: 5,720 of 5,720.
- ASSEMBLE_SUMMARY: 0 unpriced rows.

Three rows checked by hand (raw json values, arithmetic done by hand):
1. **Heater n = 3, M 2048, HERM Nt 64 against ETDRK4.**
   - HERM err L2 3.0291e-8, cost 4324.70 f-eq. Components 776.23 + 278.01 + 2660.93 + 41.88 + 447.70 + 119.96 = 4324.71 ✓. Start 473.74, total 4798.44 ✓.
   - ETDRK4 N* = 101: err 3.0093e-8 ≤ 3.0291e-8 ✓, cost 105,414.9. N* − 1 = 100: err 3.1460e-8 > HERM ✓.
   - Ratio 4324.70 / 105,414.9 = 0.0410 ✓ (table 0.041). Wall 5.854 / 32.18 = 0.182 ✓.
2. **Heater n = 0.7, M 2048, HERM Nt 4 against SSPRK3** (rank 1).
   - HERM cost 78.216, start 516.59 (87 % of the total 594.81), wall 0.9687 s.
   - SSPRK3 N* = 204,727: err 5.577e-5 ≤ 8.374e-5 ✓, cost 630,561. N* − 1: err 1.527e-4 ✓.
   - Ratio 78.216 / 630,561 = 1.24e-4 ✓. With the start, 594.81 / 630,577 = 9.43e-4 ✓. Wall 0.9687 / 192.03 = 5.04e-3 ✓.
   - h_RK3 gives N_min = 174,286, so SSPRK3 sits at 1.17 × its stability limit.
3. **Buckley-Leverett T = 0.25, M 256, HERM Nt 10 against ARK3** (a loss).
   - HERM err 3.9276e-5, cost 2652.53. Components 402.75 + 22.55 + 1261.06 + 55.04 + 902.66 + 8.47 = 2652.53 ✓.
   - ARK3 N* = 23: err 3.5008e-5 ✓, cost 245.13. N* − 1 = 22: err 4.0325e-5 > HERM ✓.
   - Ratio 2652.53 / 245.13 = 10.82 ✓ (table 10.8). Wall 0.9858 / 0.08206 = 12.0 ✓.
   - The search/ file records for all three match the embedded record exactly.

## 3. Plot folders

Under `png/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/run_2026-11-03_2217_rules_g7_20261024_halves/`, each folder has a `hermes/` subfolder with the PNGs and `captions.txt`. The index is `manifest_hermes_plots.csv` (554 entries).

| folder | PNGs | what it shows |
|---|---|---|
| cost_vs_error_base_only | 52 | HERM cost against error, one per (case, M) |
| cost_vs_error_vs_comparators | 52 | the same, with the comparators |
| cost_vs_error_ladder_with_fallback_rungs | 52 | every stable rung, fallback rungs marked |
| cost_breakdown | 52 | HERM cost components per rung (stacked, sum = 1; bookkeeping above 1 in grey) |
| cost_vs_M_at_equal_error_vs_comparators | 31 | cost at ε against M (17 at ε = 1e-6, 13 at 1e-8, 1 at 1e-3) |
| cost_at_equal_error_vs_q | 1 | cost at equal error against the measured q |
| order_of_accuracy_base_only | 52 | HERM error against Δt and the fitted order |
| order_of_accuracy_vs_comparators | 52 | the same, with the comparators |
| largest_stable_step_base_only | 52 | HERM's largest stable Δt |
| largest_stable_step_vs_comparators | 52 | the same, with the comparators |
| passes_per_step_base_only | 52 | passes per step per rung |
| passes_per_step_vs_q | 1 | passes per step against q |
| fallbacks_base_only | 52 | fallback count per rung |
| fallbacks_vs_q | 1 | fallbacks against q |

## 4. Per (case, M): every HERM rung and every equal-error pair

Sorted by case, then M. Case names in words (the json file name is given in each section).

### Cubic-flux transport, M = 256
Final time T = 0.35. h_RK3 = 0.0875. File `cubic_flux_transport__cubicflux__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0875 | 1 | 3.05e-07 | 7.39e-07 | 140 | 196.9 | 336.9 | 75% / 58% **flag** | 59 / 21 | 49 / 21 | 1 | 19 | 0.772 | 0.11 | rejected_regime |
| 6 | 0.0583 | 0.667 | 4.66e-07 | 1.33e-06 | 638 | 165.1 | 803.2 | 50% / 21% **flag** | 120 / 88 | 110 / 89 | 2 | 27.7 | 0.723 | 0.279 | rejected_regime |
| 8 | 0.0437 | 0.5 | 3.44e-07 | 1.12e-06 | 298.6 | 149.5 | 448.2 | 38% / 33% **flag** | 66 / 40 | 61 / 45 | 0 | 6.8 | 0.345 | 0.174 | ok |
| 12 | 0.0292 | 0.333 | 5.11e-08 | 1.68e-07 | 398.9 | 141.5 | 540.3 | 25% / 26% **flag** | 78 / 53 | 77 / 62 | 0 | 4.78 | 0.202 | 0.207 | ok |
| 16 | 0.0219 | 0.25 | 1.24e-08 | 4e-08 | 491.7 | 141.5 | 633.1 | 19% / 22% | 90 / 65 | 93 / 78 | 0 | 3.92 | 0.141 | 0.218 | ok |
| 32 | 0.0109 | 0.125 | 4.72e-10 | 1.57e-09 | 677.5 | 133.4 | 810.9 | 9.4% / 16% | 112 / 88 | 131 / 117 | 0 | 2 | 0.0601 | 0.283 | ok |
| 128 | 0.00273 | 0.0312 | 2.5e-11 | 5.41e-11 | 1978 | 93.04 | 2071 | 2.3% / 4.5% | 270 / 251 | 385 / 376 | 0 | 1 | – | 0.764 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 25 | 24 | 3.02e-07 | 3.42e-07 | 264.6 | 253.6 | 0.529 | 1.23 | 27 | 0.488 |
| 4 (rung rejected) | ARK3-NI | exact | 25 | 24 | 3.02e-07 | 3.42e-07 | 780.7 | 748.2 | 0.179 | 0.356 | 27 | 0.165 |
| 4 (rung rejected) | SDIRK3 | exact | 30 | 29 | 2.85e-07 | 3.15e-07 | 2895 | 2815 | 0.0483 | 0.119 | 29 | 0.0497 |
| 4 (rung rejected) | SSPRK3 | exact | 39 | 38 | 1.6e-07 | 5.93e-07 | 115.8 | 112.7 | 1.21 | 3.94 | 39 | 1.21 |
| 4 (rung rejected) | ETDRK4 | exact | 12 | 11 | 2.99e-07 | 4.22e-07 | 1122 | 1041 | 0.125 | 0.248 | 13 | 0.116 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.48e-07 | 5.1e-07 | 653 | 565.8 | 0.214 | 0.348 | 7 | 0.199 |
| 4 (rung rejected) | ROS3P | exact | 45 | 44 | 2.98e-07 | 3.19e-07 | 1689 | 1661 | 0.0829 | 0.206 | 44 | 0.0843 |
| 4 (rung rejected) | BDF4 | exact | 31 | 30 | 2.89e-07 | 3.28e-07 | 830.7 | 830.9 | 0.168 | 0.405 | 32 | 0.165 |
| 6 (rung rejected) | ARK3 | exact | 22 | 21 | 4.45e-07 | 5.12e-07 | 231.6 | 220.5 | 2.76 | 3.5 | 22 | 2.76 |
| 6 (rung rejected) | ARK3-NI | exact | 22 | 21 | 4.45e-07 | 5.12e-07 | 683.1 | 650.6 | 0.934 | 1.01 | 22 | 0.934 |
| 6 (rung rejected) | SDIRK3 | exact | 26 | 25 | 4.35e-07 | 4.89e-07 | 2598 | 2515 | 0.246 | 0.326 | 24 | 0.262 |
| 6 (rung rejected) | SSPRK3 | exact | 39 | 38 | 1.6e-07 | 5.93e-07 | 115.8 | 112.7 | 5.51 | 10 | 39 | 5.51 |
| 6 (rung rejected) | ETDRK4 | exact | 11 | 10 | 4.22e-07 | 6.15e-07 | 1041 | 959.4 | 0.613 | 0.672 | 11 | 0.613 |
| 6 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.48e-07 | 5.1e-07 | 653 | 565.8 | 0.977 | 0.883 | 6 | 0.977 |
| 6 (rung rejected) | ROS3P | exact | 39 | 38 | 4.56e-07 | 4.93e-07 | 1549 | 1508 | 0.412 | 0.559 | 36 | 0.442 |
| 6 (rung rejected) | BDF4 | exact | 28 | 27 | 4.29e-07 | 4.95e-07 | 973.2 | 1244 | 0.656 | 0.878 | 27 | 0.513 |
| 8 | ARK3 | exact | 24 | 23 | 3.42e-07 | 3.89e-07 | 253.6 | 242.6 | 1.18 | 2.26 | 23 | 1.23 |
| 8 | ARK3-NI | exact | 24 | 23 | 3.42e-07 | 3.89e-07 | 748.2 | 715.6 | 0.399 | 0.608 | 23 | 0.417 |
| 8 | SDIRK3 | exact | 29 | 28 | 3.15e-07 | 3.49e-07 | 2815 | 2752 | 0.106 | 0.19 | 25 | 0.119 |
| 8 | SSPRK3 | exact | 39 | 38 | 1.6e-07 | 5.93e-07 | 115.8 | 112.7 | 2.58 | 6.26 | 39 | 2.58 |
| 8 | ETDRK4 | exact | 12 | 11 | 2.99e-07 | 4.22e-07 | 1122 | 1041 | 0.266 | 0.394 | 12 | 0.266 |
| 8 | EXPRB43 | exact | 6 | 5 | 2.48e-07 | 5.1e-07 | 653 | 565.8 | 0.457 | 0.552 | 6 | 0.457 |
| 8 | ROS3P | exact | 43 | 42 | 3.42e-07 | 3.66e-07 | 1635 | 1614 | 0.183 | 0.335 | 38 | 0.198 |
| 8 | BDF4 | exact | 30 | 29 | 3.28e-07 | 3.75e-07 | 830.9 | 889.1 | 0.359 | 0.642 | 29 | 0.336 |
| 12 | ARK3 | exact | 46 | 45 | 4.81e-08 | 5.14e-08 | 496.2 | 485.2 | 0.804 | 1.37 | 43 | 0.861 |
| 12 | ARK3-NI | exact | 46 | 45 | 4.81e-08 | 5.14e-08 | 1464 | 1431 | 0.272 | 0.393 | 43 | 0.292 |
| 12 | SDIRK3 | exact | 54 | 53 | 4.95e-08 | 5.23e-08 | 4802 | 4724 | 0.0831 | 0.141 | 48 | 0.0925 |
| 12 | SSPRK3 | exact | 57 | 56 | 5.03e-08 | 5.3e-08 | 170.6 | 167.6 | 2.34 | 5.29 | 51 | 2.62 |
| 12 | ETDRK4 | exact | 19 | 18 | 4.82e-08 | 5.97e-08 | 1642 | 1564 | 0.243 | 0.355 | 19 | 0.243 |
| 12 | EXPRB43 | exact | 9 | 8 | 4.97e-08 | 7.94e-08 | 834 | 785.3 | 0.478 | 0.644 | 9 | 0.478 |
| 12 | ROS3P | exact | 82 | 81 | 4.98e-08 | 5.17e-08 | 2730 | 2707 | 0.146 | 0.246 | 72 | 0.156 |
| 12 | BDF4 | exact | 49 | 48 | 4.8e-08 | 5.21e-08 | 1221 | 1198 | 0.327 | 0.518 | 46 | 0.345 |
| 16 | ARK3 | exact | 73 | 72 | 1.2e-08 | 1.25e-08 | 793.9 | 782.9 | 0.619 | 0.945 | 69 | 0.656 |
| 16 | ARK3-NI | exact | 73 | 72 | 1.2e-08 | 1.25e-08 | 2342 | 2310 | 0.21 | 0.275 | 69 | 0.222 |
| 16 | SDIRK3 | exact | 86 | 85 | 1.23e-08 | 1.28e-08 | 6848 | 6796 | 0.0718 | 0.105 | 77 | 0.0777 |
| 16 | SSPRK3 | exact | 92 | 91 | 1.2e-08 | 1.24e-08 | 277.3 | 274.2 | 1.77 | 4.32 | 82 | 1.99 |
| 16 | ETDRK4 | exact | 27 | 26 | 1.19e-08 | 1.38e-08 | 2255 | 2174 | 0.218 | 0.289 | 27 | 0.218 |
| 16 | EXPRB43 | exact | 13 | 12 | 1.15e-08 | 1.58e-08 | 1154 | 1103 | 0.426 | 0.452 | 13 | 0.426 |
| 16 | ROS3P | exact | 131 | 130 | 1.23e-08 | 1.26e-08 | 4110 | 4078 | 0.12 | 0.177 | 116 | 0.135 |
| 16 | BDF4 | exact | 70 | 69 | 1.17e-08 | 1.24e-08 | 1632 | 1615 | 0.301 | 0.455 | 66 | 0.316 |
| 32 | ARK3 | exact | 215 | 214 | 4.68e-10 | 4.74e-10 | 2360 | 2349 | 0.287 | 0.469 | 202 | 0.306 |
| 32 | ARK3-NI | exact | 215 | 214 | 4.68e-10 | 4.74e-10 | 6961 | 6929 | 0.0973 | 0.126 | 202 | 0.104 |
| 32 | SDIRK3 | exact | 256 | 255 | 4.7e-10 | 4.76e-10 | 1.535e+04 | 1.529e+04 | 0.0441 | 0.0619 | 225 | 0.0501 |
| 32 | SSPRK3 | exact | 271 | 270 | 4.69e-10 | 4.74e-10 | 822.7 | 819.6 | 0.824 | 1.99 | 240 | 0.93 |
| 32 | ETDRK4 | exact | 61 | 60 | 4.59e-10 | 4.9e-10 | 4825 | 4747 | 0.14 | 0.191 | 60 | 0.143 |
| 32 | EXPRB43 | exact | 29 | 28 | 4.66e-10 | 5.36e-10 | 2110 | 2082 | 0.321 | 0.439 | 30 | 0.314 |
| 32 | ROS3P | exact | 389 | 388 | 4.71e-10 | 4.75e-10 | 1.059e+04 | 1.056e+04 | 0.064 | 0.0874 | 341 | 0.073 |
| 32 | BDF4 | exact | 158 | 157 | 4.62e-10 | 4.74e-10 | 3363 | 3347 | 0.201 | 0.291 | 150 | 0.21 |
| 128 | ARK3 | exact | 571 | 570 | 2.49e-11 | 2.51e-11 | 6285 | 6274 | 0.315 | 0.481 | 619 | 0.29 |
| 128 | ARK3-NI | exact | 571 | 570 | 2.49e-11 | 2.51e-11 | 1.854e+04 | 1.851e+04 | 0.107 | 0.129 | 619 | 0.0984 |
| 128 | SDIRK3 | exact | 682 | 681 | 2.49e-11 | 2.5e-11 | 3.801e+04 | 3.795e+04 | 0.052 | 0.0664 | 690 | 0.0514 |
| 128 | SSPRK3 | exact | 720 | 719 | 2.5e-11 | 2.51e-11 | 2191 | 2188 | 0.903 | 2.24 | 736 | 0.883 |
| 128 | ETDRK4 | exact | 127 | 126 | 2.45e-11 | 2.53e-11 | 9915 | 9839 | 0.199 | 0.261 | 139 | 0.183 |
| 128 | EXPRB43 | exact | 61 | 60 | 2.39e-11 | 2.55e-11 | 3732 | 3670 | 0.53 | 0.711 | 68 | 0.475 |
| 128 | ROS3P | exact | 1191 | 1190 | 2.5e-11 | 2.5e-11 | 2.757e+04 | 2.756e+04 | 0.0717 | 0.092 | 1213 | 0.0706 |
| 128 | BDF4 | exact | 329 | 328 | 2.49e-11 | 2.52e-11 | 6803 | 6782 | 0.291 | 0.385 | 348 | 0.275 |

### Cubic-flux transport, M = 1024
Final time T = 0.35. h_RK3 = 0.0005691. File `cubic_flux_transport__cubicflux__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0875 | 154 | 4.76e-07 | 1.32e-06 | 331.6 | 455.8 | 787.4 | 75% / 58% **flag** | 104 / 42 | 94 / 42 | 1 | 40 | 0.743 | 1.03 | rejected_regime |
| 6 | 0.0583 | 102 | 1.28e-07 | 4.39e-07 | 1037 | 335.4 | 1372 | 50% / 24% **flag** | 136 / 96 | 124 / 96 | 3 | 30 | 0.895 | 1.61 | rejected_regime |
| 8 | 0.0437 | 76.9 | 2.96e-07 | 9.66e-07 | 3251 | 310.5 | 3561 | 38% / 8.7% **flag** | 289 / 254 | 282 / 258 | 1 | 49.2 | 0.93 | 2.14 | ok |
| 12 | 0.0292 | 51.2 | 4.99e-08 | 1.61e-07 | 818.6 | 261.9 | 1081 | 25% / 24% **flag** | 92 / 63 | 91 / 72 | 0 | 5.89 | 0.237 | 1.47 | ok |
| 16 | 0.0219 | 38.4 | 1.24e-08 | 4.02e-08 | 888.7 | 227.1 | 1116 | 19% / 20% | 93 / 68 | 96 / 81 | 0 | 4.15 | 0.145 | 1.73 | ok |
| 32 | 0.0109 | 19.2 | 4.72e-10 | 1.58e-09 | 1169 | 213.4 | 1382 | 9.4% / 15% | 112 / 88 | 131 / 117 | 0 | 2 | 0.0601 | 2.84 | ok |
| 128 | 0.00273 | 4.8 | 2.5e-11 | 5.42e-11 | 3406 | 145.1 | 3551 | 2.3% / 4.1% | 270 / 251 | 385 / 376 | 0 | 1 | – | 9.66 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 22 | 21 | 4.45e-07 | 5.12e-07 | 348.7 | 332.1 | 0.951 | 8.2 | 22 | 0.951 |
| 4 (rung rejected) | ARK3-NI | exact | 22 | 21 | 4.45e-07 | 5.12e-07 | 1140 | 1085 | 0.291 | 2.37 | 22 | 0.291 |
| 4 (rung rejected) | SDIRK3 | exact | 26 | 25 | 4.35e-07 | 4.89e-07 | 3345 | 3228 | 0.0991 | 0.867 | 24 | 0.106 |
| 4 (rung rejected) | SSPRK3 | exact | 618 | 617 | 6.24e-08 | 0.000178 | 1888 | 1885 | 0.176 | 2.77 | 618 | 0.176 |
| 4 (rung rejected) | ETDRK4 | exact | 11 | 10 | 4.23e-07 | 6.16e-07 | 1513 | 1397 | 0.219 | 1.67 | 11 | 0.219 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.49e-07 | 5.11e-07 | 1011 | 879.5 | 0.328 | 2.04 | 6 | 0.328 |
| 4 (rung rejected) | ROS3P | exact | 39 | 38 | 4.57e-07 | 4.93e-07 | 2085 | 2030 | 0.159 | 1.46 | 36 | 0.171 |
| 4 (rung rejected) | BDF4 | exact | 28 | 27 | 4.29e-07 | 4.94e-07 | 1307 | 1587 | 0.254 | 2.56 | 28 | 0.254 |
| 6 (rung rejected) | ARK3 | exact | 34 | 33 | 1.2e-07 | 1.31e-07 | 548 | 531.4 | 1.89 | 8.82 | 32 | 2.01 |
| 6 (rung rejected) | ARK3-NI | exact | 34 | 33 | 1.2e-07 | 1.31e-07 | 1791 | 1736 | 0.579 | 2.54 | 32 | 0.616 |
| 6 (rung rejected) | SDIRK3 | exact | 40 | 39 | 1.21e-07 | 1.31e-07 | 4727 | 4620 | 0.219 | 0.999 | 35 | 0.246 |
| 6 (rung rejected) | SSPRK3 | exact | 618 | 617 | 6.24e-08 | 0.000178 | 1888 | 1885 | 0.549 | 4.34 | 618 | 0.549 |
| 6 (rung rejected) | ETDRK4 | exact | 15 | 14 | 1.23e-07 | 1.62e-07 | 1928 | 1848 | 0.538 | 2.16 | 15 | 0.538 |
| 6 (rung rejected) | EXPRB43 | exact | 8 | 7 | 7.94e-08 | 1.35e-07 | 1303 | 1157 | 0.796 | 2.88 | 8 | 0.796 |
| 6 (rung rejected) | ROS3P | exact | 60 | 59 | 1.27e-07 | 1.33e-07 | 2899 | 2850 | 0.358 | 1.69 | 52 | 0.405 |
| 6 (rung rejected) | BDF4 | exact | 39 | 38 | 1.18e-07 | 1.3e-07 | 1377 | 1344 | 0.753 | 3.61 | 36 | 0.807 |
| 8 | ARK3 | exact | 26 | 25 | 2.69e-07 | 3.02e-07 | 415.2 | 398.6 | 7.83 | 14.9 | 24 | 8.51 |
| 8 | ARK3-NI | exact | 26 | 25 | 2.69e-07 | 3.02e-07 | 1357 | 1302 | 2.4 | 4.3 | 24 | 2.6 |
| 8 | SDIRK3 | exact | 30 | 29 | 2.85e-07 | 3.15e-07 | 3715 | 3622 | 0.875 | 1.65 | 27 | 0.938 |
| 8 | SSPRK3 | exact | 618 | 617 | 6.24e-08 | 0.000178 | 1888 | 1885 | 1.72 | 5.78 | 618 | 1.72 |
| 8 | ETDRK4 | exact | 13 | 12 | 2.18e-07 | 2.99e-07 | 1731 | 1622 | 1.88 | 3.14 | 12 | 2 |
| 8 | EXPRB43 | exact | 6 | 5 | 2.49e-07 | 5.11e-07 | 1011 | 879.5 | 3.21 | 4.25 | 6 | 3.21 |
| 8 | ROS3P | exact | 46 | 45 | 2.79e-07 | 2.98e-07 | 2323 | 2286 | 1.4 | 2.74 | 40 | 1.52 |
| 8 | BDF4 | exact | 31 | 30 | 2.89e-07 | 3.28e-07 | 1137 | 1161 | 2.86 | 6.29 | 30 | 2.8 |
| 12 | ARK3 | exact | 46 | 45 | 4.82e-08 | 5.15e-08 | 747.3 | 730.7 | 1.1 | 6.17 | 44 | 1.15 |
| 12 | ARK3-NI | exact | 46 | 45 | 4.82e-08 | 5.15e-08 | 2442 | 2388 | 0.335 | 1.76 | 44 | 0.351 |
| 12 | SDIRK3 | exact | 54 | 53 | 4.95e-08 | 5.23e-08 | 6117 | 6060 | 0.134 | 0.717 | 48 | 0.146 |
| 12 | SSPRK3 | exact | 620 | 619 | 3.21e-10 | 6.79e-08 | 1895 | 1891 | 0.432 | 3.74 | 620 | 0.432 |
| 12 | ETDRK4 | exact | 19 | 18 | 4.82e-08 | 5.98e-08 | 2387 | 2265 | 0.343 | 1.67 | 19 | 0.343 |
| 12 | EXPRB43 | exact | 9 | 8 | 4.97e-08 | 7.94e-08 | 1439 | 1303 | 0.569 | 2.43 | 10 | 0.523 |
| 12 | ROS3P | exact | 82 | 81 | 4.98e-08 | 5.17e-08 | 3738 | 3706 | 0.219 | 1.2 | 73 | 0.231 |
| 12 | BDF4 | exact | 49 | 48 | 4.8e-08 | 5.21e-08 | 1691 | 1658 | 0.484 | 2.84 | 47 | 0.5 |
| 16 | ARK3 | exact | 73 | 72 | 1.2e-08 | 1.25e-08 | 1196 | 1179 | 0.743 | 4.73 | 69 | 0.787 |
| 16 | ARK3-NI | exact | 73 | 72 | 1.2e-08 | 1.25e-08 | 3907 | 3853 | 0.227 | 1.35 | 69 | 0.241 |
| 16 | SDIRK3 | exact | 86 | 85 | 1.23e-08 | 1.28e-08 | 9435 | 9322 | 0.0942 | 0.56 | 76 | 0.107 |
| 16 | SSPRK3 | exact | 620 | 619 | 3.21e-10 | 6.79e-08 | 1895 | 1891 | 0.469 | 4.42 | 620 | 0.469 |
| 16 | ETDRK4 | exact | 27 | 26 | 1.19e-08 | 1.38e-08 | 3280 | 3162 | 0.271 | 1.5 | 27 | 0.271 |
| 16 | EXPRB43 | exact | 13 | 12 | 1.15e-08 | 1.58e-08 | 1934 | 1829 | 0.46 | 2.37 | 13 | 0.46 |
| 16 | ROS3P | exact | 131 | 130 | 1.23e-08 | 1.26e-08 | 5664 | 5620 | 0.157 | 0.951 | 116 | 0.177 |
| 16 | BDF4 | exact | 70 | 69 | 1.17e-08 | 1.24e-08 | 2286 | 2258 | 0.389 | 2.5 | 66 | 0.408 |
| 32 | ARK3 | exact | 215 | 214 | 4.68e-10 | 4.75e-10 | 3554 | 3537 | 0.329 | 3 | 202 | 0.35 |
| 32 | ARK3-NI | exact | 215 | 214 | 4.68e-10 | 4.75e-10 | 1.161e+04 | 1.156e+04 | 0.101 | 0.776 | 202 | 0.107 |
| 32 | SDIRK3 | exact | 256 | 255 | 4.7e-10 | 4.76e-10 | 2.127e+04 | 2.119e+04 | 0.0549 | 0.414 | 224 | 0.0627 |
| 32 | SSPRK3 | exact | 620 | 619 | 3.21e-10 | 6.79e-08 | 1895 | 1891 | 0.617 | 7.24 | 620 | 0.617 |
| 32 | ETDRK4 | exact | 61 | 60 | 4.59e-10 | 4.91e-10 | 7000 | 6867 | 0.167 | 1.23 | 60 | 0.17 |
| 32 | EXPRB43 | exact | 29 | 28 | 4.67e-10 | 5.37e-10 | 3821 | 3690 | 0.306 | 2.28 | 30 | 0.296 |
| 32 | ROS3P | exact | 389 | 388 | 4.71e-10 | 4.75e-10 | 1.481e+04 | 1.477e+04 | 0.0789 | 0.603 | 341 | 0.0901 |
| 32 | BDF4 | exact | 158 | 157 | 4.62e-10 | 4.74e-10 | 5059 | 5030 | 0.231 | 1.81 | 150 | 0.241 |
| 128 | ARK3 | exact | 571 | 570 | 2.49e-11 | 2.51e-11 | 9466 | 9449 | 0.36 | 3.86 | 619 | 0.332 |
| 128 | ARK3-NI | exact | 571 | 570 | 2.49e-11 | 2.51e-11 | 3.093e+04 | 3.088e+04 | 0.11 | 1.01 | 619 | 0.102 |
| 128 | SDIRK3 | exact | 682 | 681 | 2.49e-11 | 2.5e-11 | 5.303e+04 | 5.295e+04 | 0.0642 | 0.57 | 689 | 0.0636 |
| 128 | SSPRK3 | exact | 720 | 719 | 2.5e-11 | 2.51e-11 | 2201 | 2198 | 1.55 | 22.6 | 736 | 1.51 |
| 128 | ETDRK4 | exact | 127 | 126 | 2.45e-11 | 2.53e-11 | 1.432e+04 | 1.421e+04 | 0.238 | 2.11 | 139 | 0.219 |
| 128 | EXPRB43 | exact | 61 | 60 | 2.39e-11 | 2.55e-11 | 7913 | 7770 | 0.43 | 4.11 | 68 | 0.385 |
| 128 | ROS3P | exact | 1190 | 1189 | 2.5e-11 | 2.5e-11 | 3.925e+04 | 3.923e+04 | 0.0868 | 0.772 | 1213 | 0.0853 |
| 128 | BDF4 | exact | 329 | 328 | 2.49e-11 | 2.52e-11 | 1.03e+04 | 1.027e+04 | 0.331 | 3.02 | 348 | 0.313 |

### Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 256
Final time T = 0.3. h_RK3 = 0.0001112. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_0p7__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 675 | 8.38e-05 | 8.85e-05 | 54.37 | 381.8 | 436.2 | 75% / 88% **flag** | 40 / 4 | 36 / 5 | 0 | 2 | 0.0147 | 0.0909 | ok |
| 8 | 0.0375 | 337 | 8.65e-06 | 7.91e-06 | 240.5 | 364.8 | 605.4 | 38% / 60% **flag** | 49 / 16 | 49 / 21 | 0 | 2 | 0.0101 | 0.145 | ok |
| 16 | 0.0187 | 169 | 5.97e-07 | 4.32e-07 | 612.8 | 336.6 | 949.4 | 19% / 35% | 68 / 40 | 76 / 53 | 0 | 2 | 0.00493 | 0.225 | ok |
| 32 | 0.00937 | 84.3 | 2.88e-08 | 2.06e-08 | 1357 | 338.8 | 1696 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0019 | 0.356 | ok |
| 64 | 0.00469 | 42.2 | 1.14e-09 | 8.53e-10 | 2327 | 338.8 | 2666 | 4.7% / 13% | 177 / 149 | 234 / 210 | 0 | 1.43 | 0.000846 | 0.578 | ok |
| 128 | 0.00234 | 21.1 | 4.06e-11 | 3.11e-11 | 4147 | 338.8 | 4486 | 2.3% / 7.6% | 291 / 263 | 412 / 388 | 0 | 1.1 | 0.00036 | 1.06 | ok |
| 256 | 0.00117 | 10.5 | 1.55e-12 | 1.19e-12 | 8040 | 338.8 | 8378 | 1.2% / 4% | 536 / 508 | 785 / 761 | 0 | 1 | 2.24e-05 | 1.74 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 12 | 11 | 7.03e-05 | 8.79e-05 | 210.4 | 191.3 | 0.258 | 1.78 | 11 | 0.284 |
| 4 | ARK3-NI | exact | 12 | 11 | 6.88e-05 | 8.62e-05 | 2047 | 1899 | 0.0266 | 0.184 | 11 | 0.0286 |
| 4 | SDIRK3 | exact | 12 | 11 | 6.78e-05 | 8.46e-05 | 1791 | 1666 | 0.0304 | 0.222 | 11 | 0.0326 |
| 4 | SSPRK3 | exact | 3007 | 3006 | 1.26e-05 | 9.52e-05 | 9324 | 9321 | 0.00583 | 0.0853 | 3007 | 0.00583 |
| 4 | ETDRK4 | ladder floor | 4 | – | 5.77e-05 | – | 3174 | – | ≥ 0.0171 | ≥ 0.129 | 4 | ≥ 0.0171 |
| 4 | EXPRB43 | exact | 5 | 4 | 7.38e-05 | 0.000162 | 2662 | 2013 | 0.0204 | 0.175 | 5 | 0.0204 |
| 4 | ROS3P | exact | 14 | 13 | 8.18e-05 | 9.98e-05 | 324.2 | 299.2 | 0.168 | 0.986 | 14 | 0.168 |
| 4 | BDF4 | exact | 21 | 20 | 8.32e-05 | 9.89e-05 | 962.9 | 915.8 | 0.0565 | 0.517 | 20 | 0.0594 |
| 8 | ARK3 | exact | 27 | 26 | 7.8e-06 | 8.67e-06 | 497.4 | 478.3 | 0.484 | 1.49 | 26 | 0.503 |
| 8 | ARK3-NI | exact | 26 | 25 | 8.49e-06 | 9.48e-06 | 3824 | 3789 | 0.0629 | 0.183 | 26 | 0.0629 |
| 8 | SDIRK3 | exact | 26 | 25 | 8.43e-06 | 9.41e-06 | 3176 | 3088 | 0.0757 | 0.228 | 25 | 0.0779 |
| 8 | SSPRK3 | exact | 3013 | 3012 | 1.81e-06 | 1.57e-05 | 9342 | 9339 | 0.0257 | 0.139 | 3013 | 0.0257 |
| 8 | ETDRK4 | exact | 8 | 7 | 6.17e-06 | 9.57e-06 | 8075 | 6726 | 0.0298 | 0.123 | 8 | 0.0298 |
| 8 | EXPRB43 | exact | 9 | 8 | 8.63e-06 | 1.34e-05 | 5448 | 4648 | 0.0441 | 0.183 | 10 | 0.0401 |
| 8 | ROS3P | exact | 32 | 31 | 8.21e-06 | 8.99e-06 | 773 | 748.1 | 0.311 | 0.784 | 32 | 0.311 |
| 8 | BDF4 | exact | 39 | 38 | 8.6e-06 | 9.48e-06 | 1708 | 1674 | 0.141 | 0.503 | 38 | 0.144 |
| 16 | ARK3 | exact | 67 | 66 | 5.75e-07 | 6e-07 | 1263 | 1244 | 0.485 | 1.09 | 70 | 0.464 |
| 16 | ARK3-NI | exact | 66 | 65 | 5.88e-07 | 6.15e-07 | 7247 | 7135 | 0.0846 | 0.157 | 71 | 0.0786 |
| 16 | SDIRK3 | exact | 66 | 65 | 5.83e-07 | 6.1e-07 | 5620 | 5559 | 0.109 | 0.183 | 69 | 0.106 |
| 16 | SSPRK3 | exact nm | 3020 | 3019 | 1.01e-07 | 6.44e-07 | 9364 | 9361 | 0.0654 | 0.216 | 3018 | 0.0655 |
| 16 | ETDRK4 | exact | 16 | 15 | 5.53e-07 | 6.98e-07 | 1.702e+04 | 1.595e+04 | 0.036 | 0.107 | 16 | 0.036 |
| 16 | EXPRB43 | exact | 19 | 18 | 4.98e-07 | 6.14e-07 | 1.15e+04 | 1.101e+04 | 0.0533 | 0.16 | 20 | 0.0505 |
| 16 | ROS3P | exact | 79 | 78 | 5.96e-07 | 6.19e-07 | 1945 | 1920 | 0.315 | 0.596 | 87 | 0.286 |
| 16 | BDF4 | exact | 79 | 78 | 5.81e-07 | 6.1e-07 | 2959 | 2938 | 0.207 | 0.435 | 80 | 0.205 |
| 32 | ARK3 | exact | 185 | 184 | 2.88e-08 | 2.92e-08 | 3520 | 3501 | 0.386 | 0.679 | 198 | 0.36 |
| 32 | ARK3-NI | exact | 184 | 183 | 2.86e-08 | 2.91e-08 | 1.86e+04 | 1.849e+04 | 0.073 | 0.0993 | 199 | 0.0678 |
| 32 | SDIRK3 | exact | 183 | 182 | 2.88e-08 | 2.93e-08 | 1.343e+04 | 1.336e+04 | 0.101 | 0.136 | 192 | 0.0966 |
| 32 | SSPRK3 | exact nm | 3018 | 3017 | 7.63e-09 | 1.1e-06 | 9358 | 9355 | 0.145 | 0.339 | 3018 | 0.145 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.66e-08 | 2.96e-08 | 3.397e+04 | 3.327e+04 | 0.04 | 0.0914 | 37 | 0.0393 |
| 32 | EXPRB43 | exact | 40 | 39 | 2.7e-08 | 2.99e-08 | 2.04e+04 | 2.005e+04 | 0.0665 | 0.148 | 43 | 0.0628 |
| 32 | ROS3P | exact | 220 | 219 | 2.87e-08 | 2.91e-08 | 5461 | 5436 | 0.249 | 0.346 | 242 | 0.226 |
| 32 | BDF4 | exact | 171 | 170 | 2.83e-08 | 2.9e-08 | 4601 | 4581 | 0.295 | 0.439 | 174 | 0.291 |
| 64 | ARK3 | exact | 546 | 545 | 1.14e-09 | 1.15e-09 | 1.043e+04 | 1.041e+04 | 0.223 | 0.386 | 577 | 0.211 |
| 64 | ARK3-NI | exact | 543 | 542 | 1.14e-09 | 1.14e-09 | 5.373e+04 | 5.363e+04 | 0.0433 | 0.0578 | 580 | 0.0406 |
| 64 | SDIRK3 | exact | 541 | 540 | 1.14e-09 | 1.14e-09 | 3.31e+04 | 3.305e+04 | 0.0703 | 0.0893 | 557 | 0.0685 |
| 64 | SSPRK3 | exact nm | 3038 | 3037 | 7.35e-10 | 2.29e-09 | 9420 | 9417 | 0.247 | 0.552 | 3040 | 0.247 |
| 64 | ETDRK4 | exact | 81 | 80 | 1.14e-09 | 1.2e-09 | 4.974e+04 | 4.956e+04 | 0.0468 | 0.102 | 83 | 0.0459 |
| 64 | EXPRB43 | exact | 89 | 88 | 1.14e-09 | 1.19e-09 | 3.365e+04 | 3.321e+04 | 0.0691 | 0.15 | 94 | 0.0666 |
| 64 | ROS3P | exact | 648 | 647 | 1.14e-09 | 1.14e-09 | 1.613e+04 | 1.611e+04 | 0.144 | 0.187 | 700 | 0.133 |
| 64 | BDF4 | exact | 385 | 384 | 1.14e-09 | 1.15e-09 | 9732 | 9707 | 0.239 | 0.333 | 389 | 0.237 |
| 128 | ARK3 | exact | 1665 | 1664 | 4.05e-11 | 4.06e-11 | 3.183e+04 | 3.181e+04 | 0.13 | 0.235 | 1746 | 0.124 |
| 128 | ARK3-NI | exact | 1653 | 1652 | 4.05e-11 | 4.06e-11 | 1.1729e+05 | 1.1722e+05 | 0.0354 | 0.051 | 1756 | 0.0333 |
| 128 | SDIRK3 | exact | 1647 | 1646 | 4.05e-11 | 4.06e-11 | 9.364e+04 | 9.356e+04 | 0.0443 | 0.0586 | 1682 | 0.0434 |
| 128 | SSPRK3 | exact | 3047 | 3046 | 4.76e-12 | 6.86e-11 | 9448 | 9445 | 0.439 | 1.01 | 3047 | 0.439 |
| 128 | ETDRK4 | exact | 189 | 188 | 4.01e-11 | 4.1e-11 | 8.398e+04 | 8.376e+04 | 0.0494 | 0.112 | 192 | 0.0489 |
| 128 | EXPRB43 | exact | 206 | 205 | 4.02e-11 | 4.1e-11 | 5.764e+04 | 5.733e+04 | 0.0719 | 0.158 | 216 | 0.0694 |
| 128 | ROS3P | exact | 1973 | 1972 | 4.06e-11 | 4.06e-11 | 4.918e+04 | 4.915e+04 | 0.0843 | 0.118 | 2114 | 0.0787 |
| 128 | BDF4 | exact | 890 | 889 | 4.06e-11 | 4.07e-11 | 2.158e+04 | 2.155e+04 | 0.192 | 0.264 | 892 | 0.192 |
| 256 | ARK3 | exact | 4932 | 4931 | 1.54e-12 | 1.57e-12 | 9.433e+04 | 9.432e+04 | 0.0852 | 0.131 | 5211 | 0.0807 |
| 256 | ARK3-NI | exact | 4909 | 4908 | 1.54e-12 | 1.55e-12 | 3.4845e+05 | 3.4838e+05 | 0.0231 | 0.0283 | 5211 | 0.0217 |
| 256 | SDIRK3 | exact | 4891 | 4890 | 1.48e-12 | 1.55e-12 | 2.5964e+05 | 2.5963e+05 | 0.031 | 0.0352 | 4973 | 0.0305 |
| 256 | SSPRK3 | exact | 4409 | 4408 | 1.54e-12 | 1.55e-12 | 1.367e+04 | 1.367e+04 | 0.588 | 1.15 | 4903 | 0.529 |
| 256 | ETDRK4 | exact | 429 | 428 | 1.54e-12 | 1.56e-12 | 1.3915e+05 | 1.3888e+05 | 0.0578 | 0.111 | 435 | 0.0574 |
| 256 | EXPRB43 | exact | 467 | 466 | 1.54e-12 | 1.55e-12 | 1.0040e+05 | 1.0014e+05 | 0.0801 | 0.147 | 487 | 0.0774 |
| 256 | ROS3P | exact nm | 5845 | 5844 | 1.54e-12 | 1.56e-12 | 1.4573e+05 | 1.4571e+05 | 0.0552 | 0.0654 | 6263 | 0.0515 |
| 256 | BDF4 | exact | 2017 | 2016 | 1.55e-12 | 1.55e-12 | 4.873e+04 | 4.87e+04 | 0.165 | 0.205 | 2017 | 0.165 |

### Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 512
Final time T = 0.3. h_RK3 = 2.763e-05. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_0p7__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 2.71e+03 | 8.37e-05 | 8.86e-05 | 62.91 | 431.4 | 494.3 | 75% / 87% **flag** | 40 / 4 | 36 / 5 | 0 | 2 | 0.0147 | 0.143 | ok |
| 8 | 0.0375 | 1.36e+03 | 8.65e-06 | 7.91e-06 | 281.3 | 413.8 | 695.1 | 38% / 60% **flag** | 49 / 16 | 49 / 21 | 0 | 2 | 0.0101 | 0.19 | ok |
| 16 | 0.0187 | 679 | 5.97e-07 | 4.32e-07 | 718.2 | 384.5 | 1103 | 19% / 35% | 68 / 40 | 76 / 53 | 0 | 2 | 0.00493 | 0.29 | ok |
| 32 | 0.00937 | 339 | 2.88e-08 | 2.06e-08 | 1592 | 386.8 | 1979 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0019 | 0.484 | ok |
| 64 | 0.00469 | 170 | 1.14e-09 | 8.53e-10 | 2726 | 386.8 | 3113 | 4.7% / 12% | 177 / 149 | 234 / 210 | 0 | 1.43 | 0.000848 | 0.833 | ok |
| 128 | 0.00234 | 84.8 | 4.07e-11 | 3.12e-11 | 4854 | 386.8 | 5241 | 2.3% / 7.4% | 291 / 263 | 412 / 388 | 0 | 1.1 | 0.000362 | 1.23 | ok |
| 256 | 0.00117 | 42.4 | 1.55e-12 | 1.2e-12 | 9409 | 386.8 | 9795 | 1.2% / 3.9% | 536 / 508 | 785 / 761 | 0 | 1 | 2.24e-05 | 2.26 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 40 | 39 | 7.68e-05 | 0.000504 | 837.9 | 816.5 | 0.0751 | 0.785 | 42 | 0.0714 |
| 4 | ARK3-NI | exact | 12 | 11 | 6.88e-05 | 8.62e-05 | 2143 | 1987 | 0.0294 | 0.223 | 11 | 0.0317 |
| 4 | SDIRK3 | exact | 12 | 11 | 6.78e-05 | 8.46e-05 | 1851 | 1718 | 0.034 | 0.272 | 11 | 0.0366 |
| 4 | SSPRK3 | exact nm | 12465 | 12464 | 8.11e-05 | 8.96e-05 | 3.862e+04 | 3.862e+04 | 0.00163 | 0.0251 | 12474 | 0.00163 |
| 4 | ETDRK4 | ladder floor | 4 | – | 5.78e-05 | – | 2941 | – | ≥ 0.0214 | ≥ 0.181 | 4 | ≥ 0.0214 |
| 4 | EXPRB43 | exact | 5 | 4 | 7.38e-05 | 0.000162 | 2531 | 1836 | 0.0249 | 0.227 | 5 | 0.0249 |
| 4 | ROS3P | exact | 14 | 13 | 8.18e-05 | 9.98e-05 | 371.2 | 342.6 | 0.169 | 1.09 | 14 | 0.169 |
| 4 | BDF4 | exact | 21 | 20 | 8.32e-05 | 9.89e-05 | 1021 | 977.3 | 0.0616 | 0.655 | 20 | 0.0644 |
| 8 | ARK3 | exact | 42 | 41 | 8.05e-06 | 3.66e-05 | 880.9 | 859.4 | 0.319 | 0.951 | 43 | 0.312 |
| 8 | ARK3-NI | exact | 26 | 25 | 8.49e-06 | 9.48e-06 | 4102 | 4039 | 0.0686 | 0.187 | 26 | 0.0686 |
| 8 | SDIRK3 | exact | 26 | 25 | 8.43e-06 | 9.41e-06 | 3331 | 3247 | 0.0844 | 0.233 | 26 | 0.0844 |
| 8 | SSPRK3 | exact | 12482 | 12481 | 5.21e-06 | 9.67e-06 | 3.868e+04 | 3.867e+04 | 0.00727 | 0.0334 | 12474 | 0.00728 |
| 8 | ETDRK4 | exact | 8 | 7 | 6.17e-06 | 9.57e-06 | 7498 | 6244 | 0.0375 | 0.145 | 8 | 0.0375 |
| 8 | EXPRB43 | exact | 9 | 8 | 8.63e-06 | 1.34e-05 | 5201 | 4446 | 0.0541 | 0.205 | 10 | 0.0479 |
| 8 | ROS3P | exact | 32 | 31 | 8.21e-06 | 8.99e-06 | 885.1 | 856.5 | 0.318 | 0.707 | 32 | 0.318 |
| 8 | BDF4 | exact | 39 | 38 | 8.6e-06 | 9.48e-06 | 1855 | 1807 | 0.152 | 0.521 | 38 | 0.156 |
| 16 | ARK3 | exact | 67 | 66 | 5.75e-07 | 6e-07 | 1418 | 1397 | 0.506 | 0.967 | 70 | 0.484 |
| 16 | ARK3-NI | exact | 66 | 65 | 5.88e-07 | 6.15e-07 | 7965 | 7841 | 0.0902 | 0.152 | 71 | 0.0838 |
| 16 | SDIRK3 | exact | 66 | 65 | 5.83e-07 | 6.1e-07 | 5998 | 5939 | 0.12 | 0.2 | 69 | 0.116 |
| 16 | SSPRK3 | exact | 12484 | 12483 | 3.73e-07 | 0.148 | 3.868e+04 | 3.868e+04 | 0.0186 | 0.0516 | 12499 | 0.0185 |
| 16 | ETDRK4 | exact | 16 | 15 | 5.53e-07 | 6.98e-07 | 1.585e+04 | 1.481e+04 | 0.0453 | 0.124 | 16 | 0.0453 |
| 16 | EXPRB43 | exact | 19 | 18 | 4.98e-07 | 6.15e-07 | 1.102e+04 | 1.045e+04 | 0.0652 | 0.173 | 20 | 0.0625 |
| 16 | ROS3P | exact | 79 | 78 | 5.96e-07 | 6.19e-07 | 2227 | 2198 | 0.323 | 0.556 | 87 | 0.293 |
| 16 | BDF4 | exact | 79 | 78 | 5.81e-07 | 6.1e-07 | 3221 | 3193 | 0.223 | 0.439 | 80 | 0.221 |
| 32 | ARK3 | exact | 185 | 184 | 2.88e-08 | 2.92e-08 | 3953 | 3932 | 0.403 | 0.676 | 198 | 0.376 |
| 32 | ARK3-NI | exact | 184 | 183 | 2.86e-08 | 2.91e-08 | 2.187e+04 | 2.176e+04 | 0.0728 | 0.0972 | 199 | 0.0671 |
| 32 | SDIRK3 | exact | 183 | 182 | 2.88e-08 | 2.93e-08 | 1.451e+04 | 1.444e+04 | 0.11 | 0.143 | 192 | 0.105 |
| 32 | SSPRK3 | exact | 12505 | 12504 | 2.61e-08 | 3.28e-08 | 3.875e+04 | 3.874e+04 | 0.0411 | 0.0851 | 12509 | 0.0411 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.66e-08 | 2.96e-08 | 3.184e+04 | 3.129e+04 | 0.05 | 0.11 | 37 | 0.049 |
| 32 | EXPRB43 | exact | 40 | 39 | 2.7e-08 | 2.99e-08 | 1.996e+04 | 1.977e+04 | 0.0797 | 0.166 | 43 | 0.0754 |
| 32 | ROS3P | exact | 220 | 219 | 2.87e-08 | 2.91e-08 | 6253 | 6224 | 0.255 | 0.345 | 242 | 0.231 |
| 32 | BDF4 | exact | 171 | 170 | 2.83e-08 | 2.9e-08 | 5134 | 5105 | 0.31 | 0.457 | 174 | 0.306 |
| 64 | ARK3 | exact | 546 | 545 | 1.14e-09 | 1.15e-09 | 1.171e+04 | 1.169e+04 | 0.233 | 0.414 | 577 | 0.22 |
| 64 | ARK3-NI | exact | 543 | 542 | 1.14e-09 | 1.14e-09 | 6.008e+04 | 5.997e+04 | 0.0454 | 0.0625 | 580 | 0.0425 |
| 64 | SDIRK3 | exact | 541 | 540 | 1.14e-09 | 1.14e-09 | 3.609e+04 | 3.602e+04 | 0.0755 | 0.1 | 557 | 0.0736 |
| 64 | SSPRK3 | exact | 12520 | 12519 | 1.63e-10 | 2.17e-09 | 3.879e+04 | 3.879e+04 | 0.0703 | 0.15 | 12520 | 0.0703 |
| 64 | ETDRK4 | exact | 81 | 80 | 1.14e-09 | 1.2e-09 | 4.766e+04 | 4.737e+04 | 0.0572 | 0.127 | 83 | 0.0564 |
| 64 | EXPRB43 | exact | 89 | 88 | 1.14e-09 | 1.19e-09 | 3.506e+04 | 3.474e+04 | 0.0777 | 0.164 | 94 | 0.0748 |
| 64 | ROS3P | exact | 648 | 647 | 1.14e-09 | 1.15e-09 | 1.847e+04 | 1.844e+04 | 0.148 | 0.208 | 700 | 0.137 |
| 64 | BDF4 | exact | 385 | 384 | 1.14e-09 | 1.15e-09 | 1.091e+04 | 1.089e+04 | 0.25 | 0.371 | 389 | 0.247 |
| 128 | ARK3 | exact | 1663 | 1662 | 4.07e-11 | 4.07e-11 | 3.571e+04 | 3.569e+04 | 0.136 | 0.2 | 1744 | 0.13 |
| 128 | ARK3-NI | exact | 1651 | 1650 | 4.07e-11 | 4.08e-11 | 1.3509e+05 | 1.3501e+05 | 0.0359 | 0.0441 | 1754 | 0.0338 |
| 128 | SDIRK3 | exact | 1645 | 1644 | 4.07e-11 | 4.07e-11 | 1.0225e+05 | 1.0219e+05 | 0.0475 | 0.0525 | 1680 | 0.0465 |
| 128 | SSPRK3 | exact | 12551 | 12550 | 1.76e-11 | 7.21e-11 | 3.889e+04 | 3.889e+04 | 0.125 | 0.216 | 12556 | 0.125 |
| 128 | ETDRK4 | exact | 189 | 188 | 4.01e-11 | 4.1e-11 | 8.033e+04 | 8.004e+04 | 0.0604 | 0.111 | 191 | 0.06 |
| 128 | EXPRB43 | exact | 206 | 205 | 4.02e-11 | 4.1e-11 | 6.167e+04 | 6.146e+04 | 0.0787 | 0.137 | 215 | 0.0758 |
| 128 | ROS3P | exact | 1971 | 1970 | 4.07e-11 | 4.08e-11 | 5.624e+04 | 5.622e+04 | 0.0863 | 0.101 | 2111 | 0.0806 |
| 128 | BDF4 | exact | 890 | 889 | 4.06e-11 | 4.07e-11 | 2.426e+04 | 2.423e+04 | 0.2 | 0.243 | 891 | 0.2 |
| 256 | ARK3 | exact | 4948 | 4947 | 1.46e-12 | 1.55e-12 | 1.0629e+05 | 1.0627e+05 | 0.0885 | 0.127 | 5215 | 0.084 |
| 256 | ARK3-NI | exact | 4909 | 4908 | 1.54e-12 | 1.55e-12 | 4.0183e+05 | 4.0175e+05 | 0.0234 | 0.0279 | 5211 | 0.0221 |
| 256 | SDIRK3 | exact | 4885 | 4884 | 1.51e-12 | 1.56e-12 | 2.9777e+05 | 2.9772e+05 | 0.0316 | 0.0334 | 4970 | 0.0311 |
| 256 | SSPRK3 | exact | 12568 | 12567 | 1.16e-12 | 1.61e-12 | 3.894e+04 | 3.894e+04 | 0.242 | 0.403 | 12577 | 0.241 |
| 256 | ETDRK4 | exact | 428 | 427 | 1.55e-12 | 1.57e-12 | 1.3815e+05 | 1.3786e+05 | 0.0681 | 0.117 | 435 | 0.0675 |
| 256 | EXPRB43 | exact | 466 | 465 | 1.55e-12 | 1.56e-12 | 1.3459e+05 | 1.3443e+05 | 0.0699 | 0.118 | 487 | 0.0667 |
| 256 | ROS3P | exact nm | 5849 | 5848 | 1.53e-12 | 1.56e-12 | 1.6696e+05 | 1.6693e+05 | 0.0564 | 0.0636 | 6260 | 0.0527 |
| 256 | BDF4 | exact | 2016 | 2015 | 1.55e-12 | 1.55e-12 | 5.515e+04 | 5.512e+04 | 0.171 | 0.198 | 2015 | 0.171 |

### Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 1024
Final time T = 0.3. h_RK3 = 6.891e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_0p7__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 1.09e+04 | 8.37e-05 | 8.86e-05 | 70.91 | 475.6 | 546.5 | 75% / 87% **flag** | 40 / 4 | 36 / 5 | 0 | 2 | 0.0147 | 0.855 | ok |
| 8 | 0.0375 | 5.44e+03 | 8.65e-06 | 7.91e-06 | 322.6 | 458.5 | 781.1 | 38% / 59% **flag** | 49 / 16 | 49 / 21 | 0 | 2 | 0.0101 | 1.17 | ok |
| 16 | 0.0187 | 2.72e+03 | 5.97e-07 | 4.32e-07 | 826.1 | 430 | 1256 | 19% / 34% | 68 / 40 | 76 / 53 | 0 | 2 | 0.00493 | 1.85 | ok |
| 32 | 0.00937 | 1.36e+03 | 2.88e-08 | 2.06e-08 | 1833 | 432.4 | 2265 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.00191 | 3.1 | ok |
| 64 | 0.00469 | 680 | 1.14e-09 | 8.52e-10 | 3138 | 432.4 | 3570 | 4.7% / 12% | 177 / 149 | 234 / 210 | 0 | 1.43 | 0.000849 | 5.57 | ok |
| 128 | 0.00234 | 340 | 4.04e-11 | 3.1e-11 | 5585 | 432.4 | 6017 | 2.3% / 7.2% | 291 / 263 | 412 / 388 | 0 | 1.1 | 0.000362 | 10.5 | ok |
| 256 | 0.00117 | 170 | 1.43e-12 | 1.02e-12 | 1.082e+04 | 432.4 | 1.126e+04 | 1.2% / 3.8% | 536 / 508 | 785 / 761 | 0 | 1 | 2.26e-05 | 20.4 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 99 | 98 | 1.21e-05 | – | 2382 | 1798 | 0.0298 | 1.34 | 99 | 0.0298 |
| 4 | ARK3-NI | exact | 12 | 11 | 6.88e-05 | 8.62e-05 | 2331 | 2165 | 0.0304 | 0.974 | 11 | 0.0328 |
| 4 | SDIRK3 | exact | 12 | 11 | 6.78e-05 | 8.46e-05 | 1749 | 1619 | 0.0405 | 1.24 | 11 | 0.0438 |
| 4 | SSPRK3 | exact | 50729 | 50728 | 6.46e-05 | 0.000223 | 1.5677e+05 | 1.5677e+05 | 0.000452 | 0.028 | 50744 | 0.000452 |
| 4 | ETDRK4 | ladder floor | 4 | – | 5.78e-05 | – | 2633 | – | ≥ 0.0269 | ≥ 0.915 | 4 | ≥ 0.0269 |
| 4 | EXPRB43 | exact | 5 | 4 | 7.38e-05 | 0.000162 | 2278 | 1711 | 0.0311 | 1.12 | 5 | 0.0311 |
| 4 | ROS3P | exact | 14 | 13 | 8.18e-05 | 9.98e-05 | 399.2 | 368.5 | 0.178 | 4.61 | 14 | 0.178 |
| 4 | BDF4 | exact | 21 | 20 | 8.32e-05 | 9.89e-05 | 995.5 | 952.1 | 0.0712 | 3 | 20 | 0.0745 |
| 8 | ARK3 | exact | 100 | 99 | 3.36e-06 | 1.21e-05 | 2406 | 2382 | 0.134 | 1.89 | 101 | 0.133 |
| 8 | ARK3-NI | exact | 26 | 25 | 8.49e-06 | 9.48e-06 | 4460 | 4386 | 0.0723 | 0.825 | 26 | 0.0723 |
| 8 | SDIRK3 | exact | 26 | 25 | 8.43e-06 | 9.41e-06 | 3181 | 3103 | 0.101 | 1.08 | 26 | 0.101 |
| 8 | SSPRK3 | exact | 50760 | 50759 | 1.59e-06 | 2.22e-05 | 1.5687e+05 | 1.5686e+05 | 0.00206 | 0.0387 | 50760 | 0.00206 |
| 8 | ETDRK4 | exact | 8 | 7 | 6.18e-06 | 9.57e-06 | 6641 | 5533 | 0.0486 | 0.743 | 8 | 0.0486 |
| 8 | EXPRB43 | exact | 9 | 8 | 8.63e-06 | 1.34e-05 | 4679 | 4016 | 0.0689 | 1.05 | 10 | 0.061 |
| 8 | ROS3P | exact | 32 | 31 | 8.21e-06 | 8.99e-06 | 951.9 | 921.2 | 0.339 | 3.75 | 32 | 0.339 |
| 8 | BDF4 | exact | 39 | 38 | 8.6e-06 | 9.48e-06 | 1852 | 1805 | 0.174 | 2.35 | 38 | 0.179 |
| 16 | ARK3 | exact | 102 | 101 | 1.76e-07 | 8.57e-07 | 2454 | 2430 | 0.337 | 2.86 | 102 | 0.337 |
| 16 | ARK3-NI | exact | 66 | 65 | 5.88e-07 | 6.15e-07 | 8829 | 8693 | 0.0936 | 0.685 | 71 | 0.0869 |
| 16 | SDIRK3 | exact | 66 | 65 | 5.83e-07 | 6.1e-07 | 5853 | 5779 | 0.141 | 0.928 | 69 | 0.137 |
| 16 | SSPRK3 | exact nm | 50806 | 50805 | 2.12e-07 | 6.74e-07 | 1.5701e+05 | 1.5700e+05 | 0.00526 | 0.0608 | 50812 | 0.00526 |
| 16 | ETDRK4 | exact | 16 | 15 | 5.53e-07 | 6.98e-07 | 1.404e+04 | 1.312e+04 | 0.0588 | 0.658 | 16 | 0.0588 |
| 16 | EXPRB43 | exact | 19 | 18 | 4.98e-07 | 6.15e-07 | 9942 | 9419 | 0.0831 | 0.893 | 20 | 0.0794 |
| 16 | ROS3P | exact | 79 | 78 | 5.96e-07 | 6.19e-07 | 2395 | 2364 | 0.345 | 2.56 | 87 | 0.313 |
| 16 | BDF4 | exact | 79 | 78 | 5.81e-07 | 6.1e-07 | 3238 | 3204 | 0.255 | 2.1 | 80 | 0.253 |
| 32 | ARK3 | exact | 185 | 184 | 2.88e-08 | 2.92e-08 | 4471 | 4447 | 0.41 | 2.79 | 198 | 0.383 |
| 32 | ARK3-NI | exact | 184 | 183 | 2.86e-08 | 2.91e-08 | 2.447e+04 | 2.434e+04 | 0.0749 | 0.446 | 199 | 0.0693 |
| 32 | SDIRK3 | exact | 183 | 182 | 2.88e-08 | 2.93e-08 | 1.469e+04 | 1.46e+04 | 0.125 | 0.686 | 192 | 0.119 |
| 32 | SSPRK3 | exact | 50828 | 50827 | 6.92e-09 | 3.15e-08 | 1.5708e+05 | 1.5707e+05 | 0.0117 | 0.102 | 50832 | 0.0117 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.66e-08 | 2.96e-08 | 2.896e+04 | 2.828e+04 | 0.0633 | 0.574 | 37 | 0.0623 |
| 32 | EXPRB43 | exact | 40 | 39 | 2.7e-08 | 2.99e-08 | 1.904e+04 | 1.871e+04 | 0.0963 | 0.825 | 43 | 0.09 |
| 32 | ROS3P | exact | 220 | 219 | 2.87e-08 | 2.91e-08 | 6724 | 6694 | 0.273 | 1.62 | 242 | 0.248 |
| 32 | BDF4 | exact | 171 | 170 | 2.83e-08 | 2.9e-08 | 5330 | 5310 | 0.344 | 2.11 | 174 | 0.339 |
| 64 | ARK3 | exact | 546 | 545 | 1.14e-09 | 1.15e-09 | 1.324e+04 | 1.322e+04 | 0.237 | 1.78 | 577 | 0.224 |
| 64 | ARK3-NI | exact | 543 | 542 | 1.14e-09 | 1.14e-09 | 6.732e+04 | 6.72e+04 | 0.0466 | 0.297 | 580 | 0.0437 |
| 64 | SDIRK3 | exact | 541 | 540 | 1.14e-09 | 1.14e-09 | 3.618e+04 | 3.612e+04 | 0.0867 | 0.505 | 557 | 0.0845 |
| 64 | SSPRK3 | exact | 50856 | 50855 | 1.19e-10 | 5.22e-09 | 1.5716e+05 | 1.5716e+05 | 0.02 | 0.186 | 50856 | 0.02 |
| 64 | ETDRK4 | exact | 81 | 80 | 1.14e-09 | 1.2e-09 | 4.469e+04 | 4.439e+04 | 0.0702 | 0.673 | 83 | 0.0693 |
| 64 | EXPRB43 | exact | 89 | 88 | 1.14e-09 | 1.19e-09 | 3.516e+04 | 3.483e+04 | 0.0893 | 0.813 | 94 | 0.0861 |
| 64 | ROS3P | exact | 648 | 647 | 1.14e-09 | 1.15e-09 | 1.987e+04 | 1.984e+04 | 0.158 | 1.02 | 700 | 0.146 |
| 64 | BDF4 | exact | 385 | 384 | 1.14e-09 | 1.15e-09 | 1.143e+04 | 1.14e+04 | 0.275 | 1.81 | 389 | 0.272 |
| 128 | ARK3 | exact | 1668 | 1667 | 4.03e-11 | 4.04e-11 | 4.051e+04 | 4.049e+04 | 0.138 | 1.13 | 1749 | 0.131 |
| 128 | ARK3-NI | exact | 1656 | 1655 | 4.03e-11 | 4.04e-11 | 1.5522e+05 | 1.5513e+05 | 0.036 | 0.259 | 1759 | 0.0339 |
| 128 | SDIRK3 | exact | 1649 | 1648 | 4.04e-11 | 4.04e-11 | 1.0314e+05 | 1.0307e+05 | 0.0542 | 0.333 | 1685 | 0.053 |
| 128 | SSPRK3 | exact | 50914 | 50913 | 3.63e-12 | 4.37e-11 | 1.5734e+05 | 1.5734e+05 | 0.0355 | 0.344 | 50914 | 0.0355 |
| 128 | ETDRK4 | exact | 189 | 188 | 4.01e-11 | 4.1e-11 | 7.523e+04 | 7.502e+04 | 0.0742 | 0.753 | 192 | 0.0734 |
| 128 | EXPRB43 | exact | 206 | 205 | 4.03e-11 | 4.1e-11 | 6.606e+04 | 6.582e+04 | 0.0845 | 0.81 | 216 | 0.0804 |
| 128 | ROS3P | exact | 1977 | 1976 | 4.03e-11 | 4.04e-11 | 6.067e+04 | 6.064e+04 | 0.092 | 0.636 | 2117 | 0.086 |
| 128 | BDF4 | exact | 892 | 891 | 4.02e-11 | 4.04e-11 | 2.571e+04 | 2.568e+04 | 0.217 | 1.29 | 893 | 0.217 |
| 256 | ARK3 | exact | 5062 | 5061 | 1.43e-12 | 1.45e-12 | 1.2299e+05 | 1.2297e+05 | 0.088 | 0.698 | 5513 | 0.0808 |
| 256 | ARK3-NI | exact nm | 5045 | 5044 | 1.43e-12 | 1.43e-12 | 4.7307e+05 | 4.7297e+05 | 0.0229 | 0.166 | 5524 | 0.0209 |
| 256 | SDIRK3 | exact nm | 5002 | 5001 | 1.36e-12 | 1.45e-12 | 3.1224e+05 | 3.1220e+05 | 0.0347 | 0.213 | 5262 | 0.033 |
| 256 | SSPRK3 | exact | 50956 | 50955 | 1.04e-12 | 3.06e-12 | 1.5747e+05 | 1.5747e+05 | 0.0687 | 0.669 | 51005 | 0.0687 |
| 256 | ETDRK4 | exact | 436 | 435 | 1.43e-12 | 1.46e-12 | 1.3687e+05 | 1.3674e+05 | 0.0791 | 0.807 | 452 | 0.0769 |
| 256 | EXPRB43 | exact | 476 | 475 | 1.43e-12 | 1.43e-12 | 1.6057e+05 | 1.6091e+05 | 0.0674 | 0.671 | 506 | 0.0631 |
| 256 | ROS3P | exact | 6013 | 6012 | 1.4e-12 | 1.44e-12 | 1.8460e+05 | 1.8457e+05 | 0.0586 | 0.399 | 6604 | 0.0534 |
| 256 | BDF4 | exact nm | 2058 | 2057 | 1.42e-12 | 1.44e-12 | 5.947e+04 | 5.943e+04 | 0.182 | 1.17 | 2096 | 0.179 |

### Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 2048
Final time T = 0.3. h_RK3 = 1.721e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_0p7__M2048.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: SSPRK3.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 4.36e+04 | 8.37e-05 | 8.86e-05 | 78.22 | 516.6 | 594.8 | 75% / 87% **flag** | 40 / 4 | 37 / 5 | 0 | 2 | 0.0147 | 0.969 | ok |
| 8 | 0.0375 | 2.18e+04 | 8.65e-06 | 7.91e-06 | 361.3 | 516.8 | 878.1 | 38% / 59% **flag** | 49 / 16 | 49 / 21 | 0 | 2 | 0.0101 | 1.31 | ok |
| 16 | 0.0187 | 1.09e+04 | 5.97e-07 | 4.32e-07 | 927.5 | 471.4 | 1399 | 19% / 34% | 68 / 40 | 76 / 53 | 0 | 2 | 0.00493 | 1.97 | ok |
| 32 | 0.00937 | 5.45e+03 | 2.88e-08 | 2.06e-08 | 2060 | 473.7 | 2534 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.00191 | 3.93 | ok |
| 64 | 0.00469 | 2.72e+03 | 1.14e-09 | 8.54e-10 | 3524 | 473.7 | 3998 | 4.7% / 12% | 177 / 149 | 234 / 210 | 0 | 1.43 | 0.000849 | 6.09 | ok |
| 128 | 0.00234 | 1.36e+03 | 4.19e-11 | 3.24e-11 | 6270 | 473.7 | 6743 | 2.3% / 7% | 291 / 263 | 412 / 388 | 0 | 1.1 | 0.000362 | 11.1 | ok |
| 256 | 0.00117 | 681 | 4.16e-13 | 3.31e-13 | 1.215e+04 | 473.7 | 1.262e+04 | 1.2% / 3.8% | 536 / 508 | 785 / 761 | 0 | 1 | 2.21e-05 | 21.3 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 231 | 230 | 1.48e-08 | – | 6202 | 2903 | 0.0126 | 0.413 | 231 | 0.0126 |
| 4 | ARK3-NI | exact | 12 | 11 | 6.88e-05 | 8.62e-05 | 2457 | 2276 | 0.0318 | 0.689 | 11 | 0.0344 |
| 4 | SDIRK3 | exact | 12 | 11 | 6.78e-05 | 8.46e-05 | 1767 | 1633 | 0.0443 | 0.861 | 11 | 0.0479 |
| 4 | SSPRK3 | exact | 204727 | 204726 | 5.58e-05 | 0.000153 | 6.3056e+05 | 6.3056e+05 | 0.000124 | 0.00504 | 204736 | 0.000124 |
| 4 | ETDRK4 | ladder floor | 4 | – | 5.78e-05 | – | 2159 | – | ≥ 0.0362 | ≥ 0.714 | 4 | ≥ 0.0362 |
| 4 | EXPRB43 | exact | 5 | 4 | 7.38e-05 | 0.000162 | 1863 | 1376 | 0.042 | 0.849 | 5 | 0.042 |
| 4 | ROS3P | exact | 14 | 13 | 8.18e-05 | 9.98e-05 | 436.8 | 403.2 | 0.179 | 3.17 | 14 | 0.179 |
| 4 | BDF4 | exact | 21 | 20 | 8.32e-05 | 9.89e-05 | 1059 | 1007 | 0.0739 | 2.32 | 20 | 0.0777 |
| 8 | ARK3 | exact (N*−1 unstable) | 231 | 230 | 1.48e-08 | – | 6202 | 2903 | 0.0583 | 0.56 | 231 | 0.0583 |
| 8 | ARK3-NI | exact | 26 | 25 | 8.49e-06 | 9.48e-06 | 4738 | 4652 | 0.0763 | 0.568 | 26 | 0.0763 |
| 8 | SDIRK3 | exact | 26 | 25 | 8.43e-06 | 9.41e-06 | 3231 | 3151 | 0.112 | 0.744 | 26 | 0.112 |
| 8 | SSPRK3 | exact nm | 204736 | 204735 | 4.56e-06 | 3e-05 | 6.3059e+05 | 6.3059e+05 | 0.000573 | 0.00693 | 204804 | 0.000573 |
| 8 | ETDRK4 | exact | 8 | 7 | 6.18e-06 | 9.57e-06 | 5152 | 4407 | 0.0701 | 0.603 | 8 | 0.0701 |
| 8 | EXPRB43 | exact | 9 | 8 | 8.63e-06 | 1.34e-05 | 3666 | 3143 | 0.0986 | 0.784 | 10 | 0.0876 |
| 8 | ROS3P | exact | 32 | 31 | 8.21e-06 | 8.99e-06 | 1042 | 1008 | 0.347 | 2.39 | 32 | 0.347 |
| 8 | BDF4 | exact | 39 | 38 | 8.6e-06 | 9.48e-06 | 1937 | 1888 | 0.187 | 1.69 | 38 | 0.191 |
| 16 | ARK3 | exact (N*−1 unstable) | 231 | 230 | 1.48e-08 | – | 6202 | 2903 | 0.15 | 0.838 | 231 | 0.15 |
| 16 | ARK3-NI | exact | 66 | 65 | 5.88e-07 | 6.15e-07 | 9582 | 9435 | 0.0968 | 0.435 | 71 | 0.0899 |
| 16 | SDIRK3 | exact | 66 | 65 | 5.83e-07 | 6.1e-07 | 6083 | 6004 | 0.152 | 0.586 | 69 | 0.148 |
| 16 | SSPRK3 | exact nm | 204808 | 204807 | 4.52e-07 | 1.59e-06 | 6.3081e+05 | 6.3081e+05 | 0.00147 | 0.0106 | 204852 | 0.00147 |
| 16 | ETDRK4 | exact | 16 | 15 | 5.53e-07 | 6.98e-07 | 1.095e+04 | 1.031e+04 | 0.0847 | 0.503 | 16 | 0.0847 |
| 16 | EXPRB43 | exact | 19 | 18 | 4.98e-07 | 6.15e-07 | 7829 | 7519 | 0.118 | 0.66 | 20 | 0.113 |
| 16 | ROS3P | exact | 79 | 78 | 5.96e-07 | 6.19e-07 | 2621 | 2587 | 0.354 | 1.57 | 87 | 0.321 |
| 16 | BDF4 | exact | 79 | 78 | 5.81e-07 | 6.1e-07 | 3432 | 3406 | 0.27 | 1.27 | 80 | 0.268 |
| 32 | ARK3 | exact (N*−1 unstable) | 231 | 230 | 1.48e-08 | – | 6202 | 2903 | 0.332 | 1.67 | 231 | 0.332 |
| 32 | ARK3-NI | exact | 184 | 183 | 2.86e-08 | 2.91e-08 | 2.668e+04 | 2.653e+04 | 0.0772 | 0.356 | 199 | 0.0714 |
| 32 | SDIRK3 | exact | 183 | 182 | 2.88e-08 | 2.93e-08 | 1.59e+04 | 1.581e+04 | 0.13 | 0.502 | 192 | 0.124 |
| 32 | SSPRK3 | exact | 204882 | 204881 | 1.59e-08 | 6.76e-08 | 6.3104e+05 | 6.3104e+05 | 0.00326 | 0.0213 | 204889 | 0.00326 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.66e-08 | 2.96e-08 | 2.276e+04 | 2.232e+04 | 0.0905 | 0.507 | 37 | 0.0887 |
| 32 | EXPRB43 | exact | 40 | 39 | 2.7e-08 | 2.99e-08 | 1.589e+04 | 1.556e+04 | 0.13 | 0.681 | 43 | 0.12 |
| 32 | ROS3P | exact | 220 | 219 | 2.87e-08 | 2.91e-08 | 7358 | 7324 | 0.28 | 1.18 | 242 | 0.254 |
| 32 | BDF4 | exact | 171 | 170 | 2.83e-08 | 2.9e-08 | 5796 | 5763 | 0.355 | 1.6 | 174 | 0.351 |
| 64 | ARK3 | exact | 546 | 545 | 1.14e-09 | 1.15e-09 | 1.469e+04 | 1.467e+04 | 0.24 | 1.14 | 576 | 0.227 |
| 64 | ARK3-NI | exact | 542 | 541 | 1.14e-09 | 1.15e-09 | 7.368e+04 | 7.355e+04 | 0.0478 | 0.212 | 580 | 0.0447 |
| 64 | SDIRK3 | exact | 540 | 539 | 1.14e-09 | 1.15e-09 | 3.835e+04 | 3.83e+04 | 0.0919 | 0.321 | 557 | 0.0896 |
| 64 | SSPRK3 | exact | 204958 | 204957 | 6.52e-10 | 2.46e-09 | 6.3127e+05 | 6.3127e+05 | 0.00558 | 0.0331 | 204999 | 0.00558 |
| 64 | ETDRK4 | exact | 81 | 80 | 1.14e-09 | 1.2e-09 | 3.724e+04 | 3.695e+04 | 0.0946 | 0.481 | 83 | 0.0933 |
| 64 | EXPRB43 | exact | 89 | 88 | 1.14e-09 | 1.19e-09 | 2.941e+04 | 2.912e+04 | 0.12 | 0.571 | 94 | 0.114 |
| 64 | ROS3P | exact | 648 | 647 | 1.14e-09 | 1.15e-09 | 2.174e+04 | 2.17e+04 | 0.162 | 0.633 | 700 | 0.15 |
| 64 | BDF4 | exact | 385 | 384 | 1.14e-09 | 1.15e-09 | 1.248e+04 | 1.244e+04 | 0.282 | 1.18 | 388 | 0.28 |
| 128 | ARK3 | exact | 1647 | 1646 | 4.19e-11 | 4.19e-11 | 4.438e+04 | 4.435e+04 | 0.141 | 0.731 | 1722 | 0.135 |
| 128 | ARK3-NI | exact | 1635 | 1634 | 4.19e-11 | 4.2e-11 | 1.7209e+05 | 1.7198e+05 | 0.0364 | 0.175 | 1732 | 0.0344 |
| 128 | SDIRK3 | exact | 1629 | 1628 | 4.19e-11 | 4.19e-11 | 1.0745e+05 | 1.0739e+05 | 0.0583 | 0.211 | 1659 | 0.0573 |
| 128 | SSPRK3 | exact nm | 205072 | 205071 | 2.13e-11 | 6.05e-11 | 6.3162e+05 | 6.3162e+05 | 0.00993 | 0.0653 | 205001 | 0.00993 |
| 128 | ETDRK4 | exact | 187 | 186 | 4.18e-11 | 4.28e-11 | 6.218e+04 | 6.183e+04 | 0.101 | 0.535 | 190 | 0.0997 |
| 128 | EXPRB43 | exact | 204 | 203 | 4.18e-11 | 4.27e-11 | 5.857e+04 | 5.843e+04 | 0.107 | 0.53 | 213 | 0.102 |
| 128 | ROS3P | exact | 1952 | 1951 | 4.19e-11 | 4.2e-11 | 6.555e+04 | 6.551e+04 | 0.0956 | 0.389 | 2085 | 0.0895 |
| 128 | BDF4 | exact | 883 | 882 | 4.19e-11 | 4.2e-11 | 2.794e+04 | 2.791e+04 | 0.224 | 0.845 | 882 | 0.225 |
| 256 | ARK3 | exact | 7610 | 7609 | 4.03e-13 | 4.27e-13 | 2.0516e+05 | 2.0514e+05 | 0.0592 | 0.262 | 7695 | 0.0586 |
| 256 | ARK3-NI | exact nm | 7513 | 7512 | 3.94e-13 | 4.21e-13 | 7.9113e+05 | 7.9102e+05 | 0.0154 | 0.07 | 7519 | 0.0153 |
| 256 | SDIRK3 | exact nm | 7587 | 7586 | 4.13e-13 | 4.18e-13 | 4.9461e+05 | 4.9456e+05 | 0.0246 | 0.0925 | 7656 | 0.0244 |
| 256 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 256 | ETDRK4 | exact nm | 593 | 592 | 4.14e-13 | 4.31e-13 | 1.5216e+05 | 1.5205e+05 | 0.0798 | 0.406 | 601 | 0.0792 |
| 256 | EXPRB43 | exact | 648 | 647 | 4.12e-13 | 4.52e-13 | 2.1279e+05 | 2.1261e+05 | 0.0571 | 0.299 | 669 | 0.055 |
| 256 | ROS3P | exact | 8785 | 8784 | 4.09e-13 | 4.6e-13 | 2.9512e+05 | 2.9508e+05 | 0.0412 | 0.162 | 9461 | 0.0382 |
| 256 | BDF4 | exact nm | 2818 | 2817 | 4.15e-13 | 4.2e-13 | 8.935e+04 | 8.932e+04 | 0.136 | 0.417 | 2795 | 0.137 |

### Heated rod (nonlinear conduction with switched-on source), n = 1, M = 256
Final time T = 0.3. h_RK3 = 8.425e-05. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_1__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 890 | 0.00016 | 0.000213 | 54.37 | 404.4 | 458.8 | 75% / 88% **flag** | 44 / 4 | 40 / 5 | 0 | 2 | 0.0239 | 0.0811 | ok |
| 8 | 0.0375 | 445 | 1.14e-05 | 1.66e-05 | 240.5 | 376.2 | 616.7 | 38% / 61% **flag** | 51 / 16 | 51 / 21 | 0 | 2 | 0.0172 | 0.11 | ok |
| 16 | 0.0187 | 223 | 6.46e-07 | 7.58e-07 | 612.8 | 342.2 | 955 | 19% / 36% | 69 / 40 | 77 / 53 | 0 | 2 | 0.00898 | 0.175 | ok |
| 32 | 0.00937 | 111 | 2.95e-08 | 2.72e-08 | 1357 | 338.8 | 1696 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.00369 | 0.317 | ok |
| 64 | 0.00469 | 55.6 | 1.14e-09 | 8.79e-10 | 2846 | 338.8 | 3185 | 4.7% / 11% | 212 / 184 | 269 / 245 | 0 | 2 | 0.00126 | 0.545 | ok |
| 128 | 0.00234 | 27.8 | 4.02e-11 | 2.98e-11 | 4206 | 338.8 | 4545 | 2.3% / 7.5% | 295 / 267 | 416 / 392 | 0 | 1.13 | 0.000517 | 0.785 | ok |
| 256 | 0.00117 | 13.9 | 1.53e-12 | 1.14e-12 | 8069 | 338.8 | 8408 | 1.2% / 4% | 538 / 510 | 787 / 763 | 0 | 1.01 | 3.77e-05 | 1.47 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 19 | 18 | 0.00013 | 0.000302 | 344.4 | 325.2 | 0.158 | 1.33 | 21 | 0.142 |
| 4 | ARK3-NI | exact | 9 | 8 | 0.000136 | 0.000182 | 1777 | 1606 | 0.0306 | 0.221 | 8 | 0.0338 |
| 4 | SDIRK3 | exact | 9 | 8 | 0.000138 | 0.000184 | 1650 | 1494 | 0.033 | 0.242 | 7 | 0.0394 |
| 4 | SSPRK3 | exact nm | 4741 | 4740 | 0.000127 | 0.000382 | 1.47e+04 | 1.47e+04 | 0.0037 | 0.0732 | 4739 | 0.0037 |
| 4 | ETDRK4 | ladder floor | 4 | – | 0.00013 | – | 3659 | – | ≥ 0.0149 | ≥ 0.106 | 4 | ≥ 0.0149 |
| 4 | EXPRB43 | exact | 5 | 4 | 0.000124 | 0.000294 | 2969 | 2146 | 0.0183 | 0.139 | 5 | 0.0183 |
| 4 | ROS3P | exact | 12 | 11 | 0.000142 | 0.000179 | 274.3 | 249.4 | 0.198 | 1.28 | 12 | 0.198 |
| 4 | BDF4 | exact | 18 | 17 | 0.000138 | 0.000168 | 941.7 | 908.7 | 0.0577 | 0.541 | 15 | 0.0636 |
| 8 | ARK3 | exact | 24 | 23 | 1.07e-05 | 1.34e-05 | 440 | 420.9 | 0.547 | 1.47 | 24 | 0.547 |
| 8 | ARK3-NI | exact | 24 | 23 | 1.02e-05 | 1.15e-05 | 4120 | 3939 | 0.0584 | 0.152 | 19 | 0.0731 |
| 8 | SDIRK3 | exact | 24 | 23 | 1.04e-05 | 1.17e-05 | 3293 | 3198 | 0.073 | 0.192 | 19 | 0.0866 |
| 8 | SSPRK3 | exact | 4747 | 4746 | 1.04e-05 | 5.68e-05 | 1.472e+04 | 1.472e+04 | 0.0163 | 0.0994 | 4749 | 0.0163 |
| 8 | ETDRK4 | exact | 8 | 7 | 7.72e-06 | 1.27e-05 | 8896 | 7395 | 0.027 | 0.0866 | 8 | 0.027 |
| 8 | EXPRB43 | exact | 10 | 9 | 8.11e-06 | 1.23e-05 | 6502 | 5880 | 0.037 | 0.122 | 9 | 0.0409 |
| 8 | ROS3P | exact | 30 | 29 | 1.13e-05 | 1.25e-05 | 723.2 | 698.2 | 0.333 | 0.741 | 29 | 0.344 |
| 8 | BDF4 | exact | 36 | 35 | 1.12e-05 | 1.24e-05 | 1699 | 1664 | 0.142 | 0.397 | 31 | 0.16 |
| 16 | ARK3 | exact | 64 | 63 | 6.46e-07 | 6.76e-07 | 1205 | 1186 | 0.508 | 0.98 | 57 | 0.572 |
| 16 | ARK3-NI | exact | 64 | 63 | 6.19e-07 | 6.48e-07 | 7807 | 7724 | 0.0785 | 0.137 | 55 | 0.0911 |
| 16 | SDIRK3 | exact | 64 | 63 | 6.3e-07 | 6.6e-07 | 6047 | 6008 | 0.101 | 0.171 | 56 | 0.11 |
| 16 | SSPRK3 | exact | 4750 | 4749 | 2.54e-07 | 1.55e-06 | 1.473e+04 | 1.473e+04 | 0.0416 | 0.16 | 4750 | 0.0416 |
| 16 | ETDRK4 | exact | 16 | 15 | 6.14e-07 | 7.8e-07 | 2.005e+04 | 1.866e+04 | 0.0306 | 0.0725 | 15 | 0.0328 |
| 16 | EXPRB43 | exact | 19 | 18 | 6.42e-07 | 7.95e-07 | 1.195e+04 | 1.141e+04 | 0.0513 | 0.121 | 19 | 0.0513 |
| 16 | ROS3P | exact | 81 | 80 | 6.38e-07 | 6.62e-07 | 1995 | 1970 | 0.307 | 0.52 | 82 | 0.303 |
| 16 | BDF4 | exact | 77 | 76 | 6.2e-07 | 6.53e-07 | 3312 | 3281 | 0.185 | 0.343 | 69 | 0.203 |
| 32 | ARK3 | exact | 183 | 182 | 2.93e-08 | 2.98e-08 | 3482 | 3463 | 0.39 | 0.607 | 175 | 0.408 |
| 32 | ARK3-NI | exact | 180 | 179 | 2.94e-08 | 2.99e-08 | 1.989e+04 | 1.977e+04 | 0.0682 | 0.0996 | 171 | 0.072 |
| 32 | SDIRK3 | exact | 181 | 180 | 2.94e-08 | 2.99e-08 | 1.355e+04 | 1.347e+04 | 0.1 | 0.138 | 171 | 0.105 |
| 32 | SSPRK3 | exact | 4769 | 4768 | 2.09e-08 | 5.94e-08 | 1.479e+04 | 1.479e+04 | 0.0918 | 0.28 | 4771 | 0.0917 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.87e-08 | 3.2e-08 | 4.319e+04 | 4.189e+04 | 0.0314 | 0.065 | 34 | 0.0331 |
| 32 | EXPRB43 | exact | 42 | 41 | 2.75e-08 | 3.03e-08 | 2.304e+04 | 2.252e+04 | 0.0589 | 0.119 | 42 | 0.0589 |
| 32 | ROS3P | exact | 229 | 228 | 2.95e-08 | 2.99e-08 | 5686 | 5661 | 0.239 | 0.344 | 252 | 0.217 |
| 32 | BDF4 | exact | 168 | 167 | 2.94e-08 | 3.01e-08 | 4982 | 4966 | 0.272 | 0.421 | 162 | 0.277 |
| 64 | ARK3 | exact | 544 | 543 | 1.14e-09 | 1.15e-09 | 1.039e+04 | 1.037e+04 | 0.274 | 0.417 | 554 | 0.269 |
| 64 | ARK3-NI | exact | 536 | 535 | 1.14e-09 | 1.14e-09 | 5.323e+04 | 5.313e+04 | 0.0535 | 0.0631 | 547 | 0.0524 |
| 64 | SDIRK3 | exact | 538 | 537 | 1.14e-09 | 1.15e-09 | 3.518e+04 | 3.515e+04 | 0.0809 | 0.093 | 539 | 0.0809 |
| 64 | SSPRK3 | exact nm | 4789 | 4788 | 6.95e-10 | 1.25e-09 | 1.485e+04 | 1.485e+04 | 0.192 | 0.482 | 4796 | 0.191 |
| 64 | ETDRK4 | exact | 83 | 82 | 1.11e-09 | 1.16e-09 | 6.712e+04 | 6.675e+04 | 0.0424 | 0.0731 | 83 | 0.0424 |
| 64 | EXPRB43 | exact | 94 | 93 | 1.11e-09 | 1.16e-09 | 3.79e+04 | 3.749e+04 | 0.0751 | 0.127 | 96 | 0.0737 |
| 64 | ROS3P | exact | 681 | 680 | 1.14e-09 | 1.15e-09 | 1.696e+04 | 1.693e+04 | 0.168 | 0.201 | 794 | 0.144 |
| 64 | BDF4 | exact | 382 | 381 | 1.14e-09 | 1.15e-09 | 9995 | 9969 | 0.285 | 0.356 | 384 | 0.283 |
| 128 | ARK3 | exact | 1664 | 1663 | 4.01e-11 | 4.02e-11 | 3.181e+04 | 3.18e+04 | 0.132 | 0.199 | 1716 | 0.128 |
| 128 | ARK3-NI | exact | 1638 | 1637 | 4.02e-11 | 4.02e-11 | 1.4751e+05 | 1.4744e+05 | 0.0285 | 0.0332 | 1701 | 0.0286 |
| 128 | SDIRK3 | exact | 1645 | 1644 | 4.02e-11 | 4.03e-11 | 9.357e+04 | 9.353e+04 | 0.045 | 0.0507 | 1669 | 0.0443 |
| 128 | SSPRK3 | exact nm | 4809 | 4808 | 3.31e-12 | 0.263 | 1.491e+04 | 1.491e+04 | 0.282 | 0.644 | 4806 | 0.282 |
| 128 | ETDRK4 | exact | 192 | 191 | 4.02e-11 | 4.1e-11 | 9.484e+04 | 9.493e+04 | 0.0444 | 0.0747 | 194 | 0.0444 |
| 128 | EXPRB43 | exact | 216 | 215 | 4e-11 | 4.07e-11 | 6.639e+04 | 6.621e+04 | 0.0634 | 0.103 | 221 | 0.062 |
| 128 | ROS3P | exact | 2081 | 2080 | 4.02e-11 | 4.02e-11 | 5.187e+04 | 5.184e+04 | 0.0811 | 0.0956 | 2459 | 0.0686 |
| 128 | BDF4 | exact | 885 | 884 | 4.02e-11 | 4.03e-11 | 2.138e+04 | 2.135e+04 | 0.197 | 0.236 | 899 | 0.194 |
| 256 | ARK3 | exact | 4952 | 4951 | 1.49e-12 | 1.53e-12 | 9.472e+04 | 9.47e+04 | 0.0852 | 0.126 | 5031 | 0.0839 |
| 256 | ARK3-NI | exact | 4871 | 4870 | 1.5e-12 | 1.53e-12 | 3.4575e+05 | 3.4568e+05 | 0.0233 | 0.0285 | 5077 | 0.0224 |
| 256 | SDIRK3 | exact | 4891 | 4890 | 1.47e-12 | 1.53e-12 | 2.6693e+05 | 2.6683e+05 | 0.0302 | 0.0324 | 4891 | 0.0302 |
| 256 | SSPRK3 | exact | 4821 | 4820 | 1.48e-12 | 2.09e-12 | 1.495e+04 | 1.495e+04 | 0.54 | 1.32 | 6068 | 0.429 |
| 256 | ETDRK4 | exact | 436 | 435 | 1.52e-12 | 1.53e-12 | 1.5798e+05 | 1.5777e+05 | 0.0511 | 0.0844 | 440 | 0.0507 |
| 256 | EXPRB43 | exact | 489 | 488 | 1.53e-12 | 1.54e-12 | 1.1498e+05 | 1.1487e+05 | 0.0702 | 0.11 | 497 | 0.0691 |
| 256 | ROS3P | exact | 6193 | 6192 | 1.52e-12 | 1.53e-12 | 1.5441e+05 | 1.5438e+05 | 0.0523 | 0.0604 | 7283 | 0.0444 |
| 256 | BDF4 | exact | 2009 | 2008 | 1.52e-12 | 1.54e-12 | 4.856e+04 | 4.854e+04 | 0.166 | 0.198 | 2031 | 0.164 |

### Heated rod (nonlinear conduction with switched-on source), n = 1, M = 512
Final time T = 0.3. h_RK3 = 1.86e-05. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_1__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 4.03e+03 | 0.00016 | 0.000213 | 62.91 | 454.8 | 517.7 | 75% / 88% **flag** | 44 / 4 | 40 / 5 | 0 | 2 | 0.0239 | 0.0966 | ok |
| 8 | 0.0375 | 2.02e+03 | 1.14e-05 | 1.66e-05 | 281.3 | 425.5 | 706.9 | 38% / 60% **flag** | 51 / 16 | 51 / 21 | 0 | 2 | 0.0172 | 0.134 | ok |
| 16 | 0.0187 | 1.01e+03 | 6.46e-07 | 7.58e-07 | 718.2 | 390.4 | 1109 | 19% / 35% | 69 / 40 | 77 / 53 | 0 | 2 | 0.00898 | 0.216 | ok |
| 32 | 0.00937 | 504 | 2.95e-08 | 2.72e-08 | 1592 | 386.8 | 1979 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0037 | 0.394 | ok |
| 64 | 0.00469 | 252 | 1.14e-09 | 8.79e-10 | 3339 | 386.8 | 3726 | 4.7% / 10% | 212 / 184 | 269 / 245 | 0 | 2 | 0.00126 | 0.678 | ok |
| 128 | 0.00234 | 126 | 4.02e-11 | 2.97e-11 | 4924 | 386.8 | 5311 | 2.3% / 7.3% | 295 / 267 | 416 / 392 | 0 | 1.13 | 0.000518 | 0.977 | ok |
| 256 | 0.00117 | 63 | 1.69e-12 | 1.29e-12 | 9444 | 386.8 | 9830 | 1.2% / 3.9% | 538 / 510 | 787 / 763 | 0 | 1.01 | 3.78e-05 | 1.83 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 61 | 60 | 7.76e-05 | 0.000358 | 1289 | 1268 | 0.0488 | 0.458 | 62 | 0.048 |
| 4 | ARK3-NI | exact | 9 | 8 | 0.000136 | 0.000182 | 1830 | 1653 | 0.0344 | 0.22 | 8 | 0.0381 |
| 4 | SDIRK3 | exact | 9 | 8 | 0.000138 | 0.000184 | 1684 | 1517 | 0.0373 | 0.245 | 7 | 0.0451 |
| 4 | SSPRK3 | exact nm | 19625 | 19624 | 8.67e-05 | 0.000258 | 6.081e+04 | 6.081e+04 | 0.00103 | 0.0186 | 19626 | 0.00103 |
| 4 | ETDRK4 | ladder floor | 4 | – | 0.000131 | – | 3402 | – | ≥ 0.0185 | ≥ 0.113 | 4 | ≥ 0.0185 |
| 4 | EXPRB43 | exact | 5 | 4 | 0.000124 | 0.000294 | 2788 | 2025 | 0.0226 | 0.148 | 5 | 0.0226 |
| 4 | ROS3P | exact | 12 | 11 | 0.000142 | 0.000179 | 314.1 | 285.5 | 0.2 | 1.08 | 12 | 0.2 |
| 4 | BDF4 | exact | 18 | 17 | 0.000138 | 0.000168 | 984.6 | 958.5 | 0.0639 | 0.537 | 15 | 0.0709 |
| 8 | ARK3 | exact | 63 | 62 | 2.38e-06 | 4.4e-05 | 1332 | 1311 | 0.211 | 0.616 | 63 | 0.211 |
| 8 | ARK3-NI | exact | 24 | 23 | 1.02e-05 | 1.15e-05 | 4344 | 4141 | 0.0648 | 0.155 | 19 | 0.0813 |
| 8 | SDIRK3 | exact | 24 | 23 | 1.04e-05 | 1.17e-05 | 3467 | 3355 | 0.0811 | 0.197 | 19 | 0.0971 |
| 8 | SSPRK3 | exact | 19638 | 19637 | 8.41e-06 | 4.2e-05 | 6.085e+04 | 6.085e+04 | 0.00462 | 0.026 | 19643 | 0.00462 |
| 8 | ETDRK4 | exact | 8 | 7 | 7.72e-06 | 1.27e-05 | 8080 | 6913 | 0.0348 | 0.0971 | 8 | 0.0348 |
| 8 | EXPRB43 | exact | 10 | 9 | 8.11e-06 | 1.23e-05 | 6519 | 5806 | 0.0432 | 0.125 | 9 | 0.0485 |
| 8 | ROS3P | exact | 30 | 29 | 1.13e-05 | 1.25e-05 | 828 | 799.4 | 0.34 | 0.713 | 29 | 0.352 |
| 8 | BDF4 | exact | 36 | 35 | 1.12e-05 | 1.24e-05 | 1809 | 1768 | 0.156 | 0.442 | 31 | 0.177 |
| 16 | ARK3 | exact | 65 | 64 | 6.38e-07 | 1.24e-06 | 1375 | 1354 | 0.522 | 0.959 | 66 | 0.514 |
| 16 | ARK3-NI | exact | 64 | 63 | 6.19e-07 | 6.48e-07 | 8567 | 8457 | 0.0838 | 0.137 | 55 | 0.0982 |
| 16 | SDIRK3 | exact | 64 | 63 | 6.3e-07 | 6.6e-07 | 6437 | 6364 | 0.112 | 0.177 | 56 | 0.122 |
| 16 | SSPRK3 | exact nm | 19663 | 19662 | 5.3e-07 | 9.12e-07 | 6.093e+04 | 6.093e+04 | 0.0118 | 0.0421 | 19666 | 0.0118 |
| 16 | ETDRK4 | exact | 16 | 15 | 6.15e-07 | 7.8e-07 | 1.858e+04 | 1.727e+04 | 0.0387 | 0.0802 | 15 | 0.0416 |
| 16 | EXPRB43 | exact | 19 | 18 | 6.42e-07 | 7.95e-07 | 1.173e+04 | 1.131e+04 | 0.0612 | 0.124 | 19 | 0.0612 |
| 16 | ROS3P | exact | 81 | 80 | 6.38e-07 | 6.62e-07 | 2284 | 2255 | 0.314 | 0.482 | 82 | 0.311 |
| 16 | BDF4 | exact | 77 | 76 | 6.2e-07 | 6.53e-07 | 3600 | 3563 | 0.199 | 0.351 | 69 | 0.219 |
| 32 | ARK3 | exact | 183 | 182 | 2.93e-08 | 2.98e-08 | 3910 | 3889 | 0.407 | 0.73 | 175 | 0.426 |
| 32 | ARK3-NI | exact | 180 | 179 | 2.94e-08 | 2.99e-08 | 2.192e+04 | 2.178e+04 | 0.0726 | 0.101 | 172 | 0.0763 |
| 32 | SDIRK3 | exact | 181 | 180 | 2.94e-08 | 2.99e-08 | 1.457e+04 | 1.45e+04 | 0.109 | 0.144 | 171 | 0.115 |
| 32 | SSPRK3 | exact | 19681 | 19680 | 1.08e-08 | 4.33e-08 | 6.098e+04 | 6.098e+04 | 0.0261 | 0.0775 | 19687 | 0.0261 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.87e-08 | 3.2e-08 | 4.026e+04 | 3.943e+04 | 0.0395 | 0.0718 | 34 | 0.0415 |
| 32 | EXPRB43 | exact | 42 | 41 | 2.75e-08 | 3.03e-08 | 2.369e+04 | 2.377e+04 | 0.0672 | 0.116 | 42 | 0.0672 |
| 32 | ROS3P | exact | 229 | 228 | 2.95e-08 | 2.99e-08 | 6510 | 6481 | 0.245 | 0.335 | 252 | 0.222 |
| 32 | BDF4 | exact | 168 | 167 | 2.94e-08 | 3.01e-08 | 5550 | 5532 | 0.287 | 0.42 | 162 | 0.292 |
| 64 | ARK3 | exact | 544 | 543 | 1.14e-09 | 1.15e-09 | 1.167e+04 | 1.165e+04 | 0.286 | 0.428 | 554 | 0.281 |
| 64 | ARK3-NI | exact | 536 | 535 | 1.14e-09 | 1.14e-09 | 6.066e+04 | 6.062e+04 | 0.0551 | 0.0633 | 547 | 0.0541 |
| 64 | SDIRK3 | exact | 538 | 537 | 1.14e-09 | 1.15e-09 | 3.828e+04 | 3.823e+04 | 0.0872 | 0.0946 | 539 | 0.0872 |
| 64 | SSPRK3 | exact | 19707 | 19706 | 9.35e-12 | 1.84e-09 | 6.106e+04 | 6.106e+04 | 0.0547 | 0.133 | 19707 | 0.0547 |
| 64 | ETDRK4 | exact | 83 | 82 | 1.11e-09 | 1.16e-09 | 6.429e+04 | 6.383e+04 | 0.0519 | 0.0778 | 83 | 0.0519 |
| 64 | EXPRB43 | exact | 94 | 93 | 1.11e-09 | 1.16e-09 | 4.069e+04 | 4.037e+04 | 0.0821 | 0.117 | 96 | 0.0816 |
| 64 | ROS3P | exact | 681 | 680 | 1.14e-09 | 1.15e-09 | 1.941e+04 | 1.939e+04 | 0.172 | 0.196 | 794 | 0.147 |
| 64 | BDF4 | exact | 382 | 381 | 1.14e-09 | 1.15e-09 | 1.117e+04 | 1.114e+04 | 0.299 | 0.359 | 384 | 0.298 |
| 128 | ARK3 | exact | 1664 | 1663 | 4.01e-11 | 4.02e-11 | 3.573e+04 | 3.571e+04 | 0.138 | 0.203 | 1716 | 0.134 |
| 128 | ARK3-NI | exact | 1638 | 1637 | 4.02e-11 | 4.02e-11 | 1.6685e+05 | 1.6677e+05 | 0.0295 | 0.0332 | 1702 | 0.0294 |
| 128 | SDIRK3 | exact | 1646 | 1645 | 4.01e-11 | 4.02e-11 | 1.0234e+05 | 1.0227e+05 | 0.0481 | 0.0513 | 1670 | 0.0474 |
| 128 | SSPRK3 | exact nm | 19707 | 19706 | 9.35e-12 | 1.84e-09 | 6.106e+04 | 6.106e+04 | 0.0806 | 0.191 | 19707 | 0.0806 |
| 128 | ETDRK4 | exact | 192 | 191 | 4.02e-11 | 4.1e-11 | 9.396e+04 | 9.389e+04 | 0.0524 | 0.0764 | 194 | 0.0524 |
| 128 | EXPRB43 | exact | 216 | 215 | 4e-11 | 4.07e-11 | 6.874e+04 | 6.843e+04 | 0.0716 | 0.0993 | 221 | 0.0704 |
| 128 | ROS3P | exact | 2081 | 2080 | 4.02e-11 | 4.02e-11 | 5.938e+04 | 5.936e+04 | 0.0829 | 0.0935 | 2460 | 0.0701 |
| 128 | BDF4 | exact | 885 | 884 | 4.02e-11 | 4.03e-11 | 2.412e+04 | 2.409e+04 | 0.204 | 0.239 | 899 | 0.201 |
| 256 | ARK3 | exact nm | 4771 | 4770 | 1.67e-12 | 1.71e-12 | 1.0249e+05 | 1.0246e+05 | 0.0921 | 0.13 | 4802 | 0.0916 |
| 256 | ARK3-NI | exact | 4704 | 4703 | 1.66e-12 | 1.7e-12 | 3.8505e+05 | 3.8496e+05 | 0.0245 | 0.0295 | 4878 | 0.0237 |
| 256 | SDIRK3 | exact | 4721 | 4720 | 1.64e-12 | 1.71e-12 | 2.9340e+05 | 2.9332e+05 | 0.0322 | 0.0336 | 4721 | 0.0322 |
| 256 | SSPRK3 | exact | 19774 | 19773 | 7.82e-13 | 3.94e-12 | 6.127e+04 | 6.127e+04 | 0.154 | 0.358 | 19774 | 0.154 |
| 256 | ETDRK4 | exact | 425 | 424 | 1.68e-12 | 1.7e-12 | 1.5156e+05 | 1.5131e+05 | 0.0623 | 0.0882 | 427 | 0.0621 |
| 256 | EXPRB43 | exact | 477 | 476 | 1.68e-12 | 1.7e-12 | 1.3953e+05 | 1.3945e+05 | 0.0677 | 0.0929 | 482 | 0.0667 |
| 256 | ROS3P | exact | 5983 | 5982 | 1.63e-12 | 1.7e-12 | 1.7079e+05 | 1.7076e+05 | 0.0553 | 0.0608 | 6994 | 0.0473 |
| 256 | BDF4 | exact | 1960 | 1959 | 1.68e-12 | 1.7e-12 | 5.362e+04 | 5.359e+04 | 0.176 | 0.201 | 1974 | 0.175 |

### Heated rod (nonlinear conduction with switched-on source), n = 1, M = 1024
Final time T = 0.3. h_RK3 = 4.806e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_1__M1024.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: SSPRK3.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 1.56e+04 | 0.00016 | 0.000213 | 70.91 | 685.1 | 756 | 75% / 91% **flag** | 55 / 4 | 50 / 5 | 0 | 2 | 0.0239 | 0.929 | ok |
| 8 | 0.0375 | 7.8e+03 | 1.14e-05 | 1.66e-05 | 322.6 | 469.9 | 792.5 | 38% / 59% **flag** | 51 / 16 | 51 / 21 | 0 | 2 | 0.0172 | 1.02 | ok |
| 16 | 0.0187 | 3.9e+03 | 6.46e-07 | 7.58e-07 | 826.1 | 435.7 | 1262 | 19% / 35% | 69 / 40 | 77 / 53 | 0 | 2 | 0.00898 | 1.61 | ok |
| 32 | 0.00937 | 1.95e+03 | 2.95e-08 | 2.72e-08 | 1833 | 432.4 | 2265 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0037 | 2.85 | ok |
| 64 | 0.00469 | 975 | 1.14e-09 | 8.79e-10 | 3847 | 432.4 | 4279 | 4.7% / 10% | 212 / 184 | 269 / 245 | 0 | 2 | 0.00126 | 5.34 | ok |
| 128 | 0.00234 | 488 | 3.98e-11 | 2.94e-11 | 5666 | 432.4 | 6098 | 2.3% / 7.1% | 295 / 267 | 416 / 392 | 0 | 1.13 | 0.000518 | 10.8 | ok |
| 256 | 0.00117 | 244 | 1.38e-12 | 1.06e-12 | 1.086e+04 | 432.4 | 1.13e+04 | 1.2% / 3.8% | 538 / 510 | 787 / 763 | 0 | 1.01 | 3.78e-05 | 19.3 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 142 | 141 | 8.28e-08 | – | 3427 | 2066 | 0.0207 | 1.63 | 142 | 0.0207 |
| 4 | ARK3-NI | exact | 9 | 8 | 0.000136 | 0.000182 | 1941 | 1747 | 0.0365 | 1.7 | 8 | 0.0406 |
| 4 | SDIRK3 | exact | 9 | 8 | 0.000138 | 0.000184 | 1567 | 1406 | 0.0452 | 1.99 | 7 | 0.0551 |
| 4 | SSPRK3 | exact | 79810 | 79809 | 0.00013 | 0.000182 | 2.4664e+05 | 2.4664e+05 | 0.000287 | 0.0392 | 79830 | 0.000287 |
| 4 | ETDRK4 | ladder floor | 4 | – | 0.000131 | – | 3055 | – | ≥ 0.0232 | ≥ 0.921 | 4 | ≥ 0.0232 |
| 4 | EXPRB43 | exact | 5 | 4 | 0.000124 | 0.000294 | 2575 | 1868 | 0.0275 | 1.15 | 5 | 0.0275 |
| 4 | ROS3P | exact | 12 | 11 | 0.000142 | 0.000179 | 337.8 | 307.1 | 0.21 | 8.33 | 12 | 0.21 |
| 4 | BDF4 | exact | 18 | 17 | 0.000138 | 0.000168 | 948 | 920.3 | 0.0748 | 4.3 | 15 | 0.0836 |
| 8 | ARK3 | exact (N*−1 unstable) | 142 | 141 | 8.28e-08 | – | 3427 | 2066 | 0.0942 | 1.8 | 142 | 0.0942 |
| 8 | ARK3-NI | exact | 24 | 23 | 1.02e-05 | 1.15e-05 | 4680 | 4464 | 0.0689 | 0.94 | 19 | 0.0856 |
| 8 | SDIRK3 | exact | 24 | 23 | 1.04e-05 | 1.17e-05 | 3294 | 3193 | 0.098 | 1.25 | 19 | 0.118 |
| 8 | SSPRK3 | exact | 79848 | 79847 | 4.01e-06 | 1.24e-05 | 2.4676e+05 | 2.4676e+05 | 0.00131 | 0.0428 | 79848 | 0.00131 |
| 8 | ETDRK4 | exact | 8 | 7 | 7.72e-06 | 1.27e-05 | 7251 | 6055 | 0.0445 | 0.619 | 8 | 0.0445 |
| 8 | EXPRB43 | exact | 10 | 9 | 8.11e-06 | 1.23e-05 | 5788 | 5386 | 0.0557 | 0.786 | 9 | 0.0599 |
| 8 | ROS3P | exact | 30 | 29 | 1.13e-05 | 1.25e-05 | 890.5 | 859.7 | 0.362 | 4.4 | 29 | 0.375 |
| 8 | BDF4 | exact | 36 | 35 | 1.12e-05 | 1.24e-05 | 1793 | 1748 | 0.18 | 2.75 | 31 | 0.206 |
| 16 | ARK3 | exact (N*−1 unstable) | 142 | 141 | 8.28e-08 | – | 3427 | 2066 | 0.241 | 2.83 | 142 | 0.241 |
| 16 | ARK3-NI | exact | 64 | 63 | 6.19e-07 | 6.48e-07 | 9438 | 9310 | 0.0875 | 0.802 | 55 | 0.103 |
| 16 | SDIRK3 | exact | 64 | 63 | 6.3e-07 | 6.6e-07 | 6229 | 6153 | 0.133 | 1.11 | 56 | 0.145 |
| 16 | SSPRK3 | exact | 79898 | 79897 | 4.21e-07 | 7.21e-07 | 2.4691e+05 | 2.4691e+05 | 0.00335 | 0.0696 | 79899 | 0.00335 |
| 16 | ETDRK4 | exact | 16 | 15 | 6.15e-07 | 7.8e-07 | 1.649e+04 | 1.533e+04 | 0.0501 | 0.506 | 15 | 0.0539 |
| 16 | EXPRB43 | exact | 19 | 18 | 6.42e-07 | 7.95e-07 | 1.132e+04 | 1.067e+04 | 0.073 | 0.693 | 19 | 0.073 |
| 16 | ROS3P | exact | 81 | 80 | 6.38e-07 | 6.62e-07 | 2456 | 2426 | 0.336 | 3.01 | 82 | 0.332 |
| 16 | BDF4 | exact | 77 | 76 | 6.2e-07 | 6.53e-07 | 3583 | 3543 | 0.231 | 2.15 | 69 | 0.254 |
| 32 | ARK3 | exact | 183 | 182 | 2.93e-08 | 2.98e-08 | 4423 | 4399 | 0.414 | 3.91 | 175 | 0.433 |
| 32 | ARK3-NI | exact | 180 | 179 | 2.94e-08 | 2.99e-08 | 2.432e+04 | 2.416e+04 | 0.0754 | 0.571 | 171 | 0.0797 |
| 32 | SDIRK3 | exact | 181 | 180 | 2.94e-08 | 2.99e-08 | 1.467e+04 | 1.459e+04 | 0.125 | 0.852 | 171 | 0.131 |
| 32 | SSPRK3 | exact | 79941 | 79940 | 5.36e-09 | 4.75e-08 | 2.4705e+05 | 2.4704e+05 | 0.00742 | 0.122 | 79941 | 0.00742 |
| 32 | ETDRK4 | exact | 36 | 35 | 2.87e-08 | 3.2e-08 | 3.602e+04 | 3.518e+04 | 0.0509 | 0.432 | 34 | 0.0535 |
| 32 | EXPRB43 | exact | 42 | 41 | 2.75e-08 | 3.03e-08 | 2.263e+04 | 2.246e+04 | 0.081 | 0.638 | 42 | 0.081 |
| 32 | ROS3P | exact | 229 | 228 | 2.95e-08 | 2.99e-08 | 7001 | 6970 | 0.262 | 1.93 | 252 | 0.238 |
| 32 | BDF4 | exact | 168 | 167 | 2.94e-08 | 3.01e-08 | 5706 | 5694 | 0.321 | 2.44 | 162 | 0.328 |
| 64 | ARK3 | exact | 544 | 543 | 1.14e-09 | 1.15e-09 | 1.32e+04 | 1.317e+04 | 0.292 | 2.54 | 554 | 0.286 |
| 64 | ARK3-NI | exact | 536 | 535 | 1.14e-09 | 1.14e-09 | 6.821e+04 | 6.81e+04 | 0.0564 | 0.386 | 547 | 0.0554 |
| 64 | SDIRK3 | exact | 538 | 537 | 1.14e-09 | 1.15e-09 | 3.932e+04 | 3.927e+04 | 0.0978 | 0.598 | 539 | 0.0978 |
| 64 | SSPRK3 | exact nm | 79977 | 79976 | 9.77e-10 | 3.33e-09 | 2.4716e+05 | 2.4715e+05 | 0.0156 | 0.231 | 79975 | 0.0156 |
| 64 | ETDRK4 | exact | 83 | 82 | 1.11e-09 | 1.16e-09 | 5.826e+04 | 5.788e+04 | 0.066 | 0.507 | 83 | 0.066 |
| 64 | EXPRB43 | exact | 94 | 93 | 1.11e-09 | 1.16e-09 | 3.89e+04 | 3.853e+04 | 0.0989 | 0.698 | 96 | 0.097 |
| 64 | ROS3P | exact | 681 | 680 | 1.14e-09 | 1.15e-09 | 2.088e+04 | 2.085e+04 | 0.184 | 1.23 | 795 | 0.158 |
| 64 | BDF4 | exact | 382 | 381 | 1.14e-09 | 1.15e-09 | 1.164e+04 | 1.161e+04 | 0.331 | 2.26 | 384 | 0.329 |
| 128 | ARK3 | exact | 1670 | 1669 | 3.97e-11 | 3.98e-11 | 4.056e+04 | 4.053e+04 | 0.14 | 1.65 | 1722 | 0.135 |
| 128 | ARK3-NI | exact | 1644 | 1643 | 3.97e-11 | 3.98e-11 | 1.8896e+05 | 1.8886e+05 | 0.03 | 0.286 | 1708 | 0.0299 |
| 128 | SDIRK3 | exact | 1651 | 1650 | 3.97e-11 | 3.98e-11 | 1.0326e+05 | 1.0319e+05 | 0.0549 | 0.464 | 1676 | 0.0541 |
| 128 | SSPRK3 | exact nm | 79975 | 79974 | 2.88e-11 | 1.1e-09 | 2.4715e+05 | 2.4715e+05 | 0.0229 | 0.466 | 80069 | 0.0229 |
| 128 | ETDRK4 | exact | 193 | 192 | 3.94e-11 | 4.02e-11 | 8.993e+04 | 8.957e+04 | 0.063 | 0.666 | 195 | 0.0627 |
| 128 | EXPRB43 | exact | 217 | 216 | 3.92e-11 | 4e-11 | 6.776e+04 | 6.756e+04 | 0.0836 | 0.801 | 222 | 0.0815 |
| 128 | ROS3P | exact | 2089 | 2088 | 3.97e-11 | 3.98e-11 | 6.411e+04 | 6.408e+04 | 0.0884 | 0.813 | 2470 | 0.0747 |
| 128 | BDF4 | exact | 888 | 887 | 3.96e-11 | 3.98e-11 | 2.559e+04 | 2.556e+04 | 0.221 | 2.08 | 901 | 0.218 |
| 256 | ARK3 | exact | 5108 | 5107 | 1.31e-12 | 1.39e-12 | 1.2411e+05 | 1.2408e+05 | 0.0875 | 0.971 | 5108 | 0.0875 |
| 256 | ARK3-NI | exact | 5010 | 5009 | 1.33e-12 | 1.41e-12 | 4.6978e+05 | 4.6969e+05 | 0.0231 | 0.219 | 5200 | 0.0223 |
| 256 | SDIRK3 | exact nm | 5061 | 5060 | 1.38e-12 | 1.39e-12 | 3.1644e+05 | 3.1638e+05 | 0.0343 | 0.269 | 5059 | 0.0343 |
| 256 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 256 | ETDRK4 | exact | 447 | 446 | 1.38e-12 | 1.4e-12 | 1.6021e+05 | 1.6000e+05 | 0.0678 | 0.675 | 449 | 0.0676 |
| 256 | EXPRB43 | exact | 502 | 501 | 1.37e-12 | 1.39e-12 | 1.6284e+05 | 1.6209e+05 | 0.0667 | 0.615 | 507 | 0.0659 |
| 256 | ROS3P | exact | 6381 | 6380 | 1.34e-12 | 1.4e-12 | 1.9590e+05 | 1.9587e+05 | 0.0555 | 0.478 | 7480 | 0.0473 |
| 256 | BDF4 | exact | 2056 | 2055 | 1.38e-12 | 1.39e-12 | 5.94e+04 | 5.938e+04 | 0.183 | 1.61 | 2069 | 0.182 |

### Heated rod (nonlinear conduction with switched-on source), n = 1, M = 2048
Final time T = 0.3. h_RK3 = 1.222e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_1__M2048.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: SSPRK3.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 6.14e+04 | 0.00016 | 0.000213 | 78.22 | 556.6 | 634.8 | 75% / 88% **flag** | 44 / 4 | 41 / 5 | 0 | 2 | 0.0239 | 0.793 | ok |
| 8 | 0.0375 | 3.07e+04 | 1.14e-05 | 1.66e-05 | 361.3 | 511.2 | 872.6 | 38% / 59% **flag** | 51 / 16 | 52 / 21 | 0 | 2 | 0.0172 | 1.15 | ok |
| 16 | 0.0187 | 1.53e+04 | 6.46e-07 | 7.58e-07 | 927.5 | 482.1 | 1410 | 19% / 34% | 70 / 40 | 78 / 53 | 0 | 2 | 0.00898 | 1.78 | ok |
| 32 | 0.00937 | 7.67e+03 | 2.95e-08 | 2.72e-08 | 2060 | 473.7 | 2534 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0037 | 3.09 | ok |
| 64 | 0.00469 | 3.84e+03 | 1.14e-09 | 8.8e-10 | 4325 | 473.7 | 4798 | 4.7% / 9.9% | 212 / 184 | 269 / 245 | 0 | 2 | 0.00126 | 5.74 | ok |
| 128 | 0.00234 | 1.92e+03 | 4.26e-11 | 3.19e-11 | 6361 | 473.7 | 6835 | 2.3% / 6.9% | 295 / 267 | 416 / 392 | 0 | 1.13 | 0.000518 | 10.4 | ok |
| 256 | 0.00117 | 959 | 2.94e-12 | 2.81e-12 | 1.219e+04 | 473.7 | 1.267e+04 | 1.2% / 3.7% | 538 / 510 | 787 / 763 | 0 | 1.01 | 3.8e-05 | 20.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 317 | 316 | 5.72e-09 | – | 8520 | 4071 | 0.00918 | 0.422 | 317 | 0.00918 |
| 4 | ARK3-NI | exact | 9 | 8 | 0.000136 | 0.000182 | 2010 | 1805 | 0.0389 | 0.954 | 8 | 0.0433 |
| 4 | SDIRK3 | exact | 9 | 8 | 0.000138 | 0.000184 | 1564 | 1392 | 0.05 | 1.18 | 7 | 0.0612 |
| 4 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 4 | ETDRK4 | ladder floor | 4 | – | 0.000131 | – | 2367 | – | ≥ 0.033 | ≥ 0.575 | 4 | ≥ 0.033 |
| 4 | EXPRB43 | exact | 5 | 4 | 0.000124 | 0.000294 | 2074 | 1508 | 0.0377 | 0.689 | 5 | 0.0377 |
| 4 | ROS3P | exact | 12 | 11 | 0.000142 | 0.000179 | 369.6 | 336 | 0.212 | 5.17 | 12 | 0.212 |
| 4 | BDF4 | exact | 18 | 17 | 0.000138 | 0.000168 | 973.7 | 941.3 | 0.0803 | 2.73 | 15 | 0.0904 |
| 8 | ARK3 | exact (N*−1 unstable) | 317 | 316 | 5.72e-09 | – | 8520 | 4071 | 0.0424 | 0.612 | 317 | 0.0424 |
| 8 | ARK3-NI | exact | 24 | 23 | 1.02e-05 | 1.15e-05 | 4926 | 4696 | 0.0733 | 0.659 | 19 | 0.0911 |
| 8 | SDIRK3 | exact | 24 | 23 | 1.04e-05 | 1.17e-05 | 3340 | 3236 | 0.108 | 0.967 | 19 | 0.13 |
| 8 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 8 | ETDRK4 | exact | 8 | 7 | 7.72e-06 | 1.27e-05 | 5754 | 4900 | 0.0628 | 0.507 | 8 | 0.0628 |
| 8 | EXPRB43 | exact | 10 | 9 | 8.11e-06 | 1.23e-05 | 4931 | 4216 | 0.0733 | 0.579 | 9 | 0.0857 |
| 8 | ROS3P | exact | 30 | 29 | 1.13e-05 | 1.25e-05 | 974.3 | 940.7 | 0.371 | 3.53 | 29 | 0.384 |
| 8 | BDF4 | exact | 36 | 35 | 1.12e-05 | 1.24e-05 | 1874 | 1834 | 0.193 | 2.05 | 31 | 0.22 |
| 16 | ARK3 | exact (N*−1 unstable) | 317 | 316 | 5.72e-09 | – | 8520 | 4071 | 0.109 | 0.945 | 317 | 0.109 |
| 16 | ARK3-NI | exact | 64 | 63 | 6.19e-07 | 6.48e-07 | 1.018e+04 | 1.003e+04 | 0.0912 | 0.578 | 55 | 0.107 |
| 16 | SDIRK3 | exact | 64 | 63 | 6.3e-07 | 6.6e-07 | 6431 | 6338 | 0.144 | 0.812 | 56 | 0.159 |
| 16 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 16 | ETDRK4 | exact | 16 | 15 | 6.15e-07 | 7.8e-07 | 1.278e+04 | 1.191e+04 | 0.0726 | 0.415 | 15 | 0.0779 |
| 16 | EXPRB43 | exact | 19 | 18 | 6.42e-07 | 7.95e-07 | 9367 | 8829 | 0.099 | 0.515 | 19 | 0.099 |
| 16 | ROS3P | exact | 81 | 80 | 6.38e-07 | 6.62e-07 | 2688 | 2654 | 0.345 | 2.4 | 82 | 0.341 |
| 16 | BDF4 | exact | 77 | 76 | 6.2e-07 | 6.53e-07 | 3765 | 3719 | 0.246 | 1.57 | 69 | 0.272 |
| 32 | ARK3 | exact (N*−1 unstable) | 317 | 316 | 5.72e-09 | – | 8520 | 4071 | 0.242 | 1.64 | 317 | 0.242 |
| 32 | ARK3-NI | exact | 180 | 179 | 2.94e-08 | 2.99e-08 | 2.64e+04 | 2.624e+04 | 0.078 | 0.399 | 171 | 0.0824 |
| 32 | SDIRK3 | exact | 181 | 180 | 2.94e-08 | 2.99e-08 | 1.576e+04 | 1.567e+04 | 0.131 | 0.595 | 171 | 0.138 |
| 32 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 32 | ETDRK4 | exact | 36 | 35 | 2.87e-08 | 3.2e-08 | 2.799e+04 | 2.739e+04 | 0.0736 | 0.345 | 34 | 0.0774 |
| 32 | EXPRB43 | exact | 42 | 41 | 2.75e-08 | 3.03e-08 | 1.845e+04 | 1.816e+04 | 0.112 | 0.473 | 42 | 0.112 |
| 32 | ROS3P | exact | 229 | 228 | 2.95e-08 | 2.99e-08 | 7660 | 7627 | 0.269 | 1.55 | 252 | 0.244 |
| 32 | BDF4 | exact | 168 | 167 | 2.94e-08 | 3.01e-08 | 6146 | 6124 | 0.335 | 1.71 | 162 | 0.343 |
| 64 | ARK3 | exact | 544 | 543 | 1.14e-09 | 1.15e-09 | 1.464e+04 | 1.461e+04 | 0.295 | 1.79 | 554 | 0.29 |
| 64 | ARK3-NI | exact | 536 | 535 | 1.14e-09 | 1.14e-09 | 7.465e+04 | 7.451e+04 | 0.0579 | 0.263 | 547 | 0.0569 |
| 64 | SDIRK3 | exact | 538 | 537 | 1.14e-09 | 1.15e-09 | 4.235e+04 | 4.228e+04 | 0.102 | 0.415 | 539 | 0.102 |
| 64 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 64 | ETDRK4 | exact | 83 | 82 | 1.11e-09 | 1.16e-09 | 4.63e+04 | 4.61e+04 | 0.0934 | 0.39 | 83 | 0.0934 |
| 64 | EXPRB43 | exact | 94 | 93 | 1.11e-09 | 1.16e-09 | 3.289e+04 | 3.241e+04 | 0.131 | 0.458 | 96 | 0.132 |
| 64 | ROS3P | exact | 681 | 680 | 1.14e-09 | 1.15e-09 | 2.285e+04 | 2.281e+04 | 0.189 | 0.959 | 794 | 0.162 |
| 64 | BDF4 | exact | 382 | 381 | 1.14e-09 | 1.15e-09 | 1.266e+04 | 1.263e+04 | 0.342 | 1.57 | 384 | 0.34 |
| 128 | ARK3 | exact | 1632 | 1631 | 4.26e-11 | 4.26e-11 | 4.398e+04 | 4.395e+04 | 0.145 | 1.09 | 1676 | 0.141 |
| 128 | ARK3-NI | exact | 1606 | 1605 | 4.26e-11 | 4.27e-11 | 2.0447e+05 | 2.0435e+05 | 0.0311 | 0.176 | 1662 | 0.0303 |
| 128 | SDIRK3 | exact | 1614 | 1613 | 4.25e-11 | 4.26e-11 | 1.0645e+05 | 1.0639e+05 | 0.0598 | 0.306 | 1630 | 0.0592 |
| 128 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 128 | ETDRK4 | exact | 190 | 189 | 4.19e-11 | 4.28e-11 | 7.402e+04 | 7.376e+04 | 0.0859 | 0.432 | 191 | 0.0858 |
| 128 | EXPRB43 | exact | 213 | 212 | 4.23e-11 | 4.31e-11 | 5.895e+04 | 5.853e+04 | 0.108 | 0.458 | 217 | 0.106 |
| 128 | ROS3P | exact | 2041 | 2040 | 4.26e-11 | 4.27e-11 | 6.854e+04 | 6.85e+04 | 0.0928 | 0.588 | 2403 | 0.0788 |
| 128 | BDF4 | exact | 872 | 871 | 4.26e-11 | 4.28e-11 | 2.757e+04 | 2.754e+04 | 0.231 | 1.31 | 883 | 0.228 |
| 256 | ARK3 | exact nm | 3979 | 3978 | 2.94e-12 | 2.95e-12 | 1.0726e+05 | 1.0723e+05 | 0.114 | 0.826 | 3758 | 0.12 |
| 256 | ARK3-NI | exact nm | 3920 | 3919 | 2.94e-12 | 2.94e-12 | 4.1273e+05 | 4.1263e+05 | 0.0295 | 0.177 | 3755 | 0.0308 |
| 256 | SDIRK3 | exact | 3936 | 3935 | 2.94e-12 | 2.94e-12 | 2.5954e+05 | 2.5947e+05 | 0.047 | 0.271 | 3663 | 0.0505 |
| 256 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 256 | ETDRK4 | exact | 371 | 370 | 2.89e-12 | 2.97e-12 | 1.1508e+05 | 1.1486e+05 | 0.106 | 0.556 | 351 | 0.11 |
| 256 | EXPRB43 | exact | 416 | 415 | 2.91e-12 | 2.94e-12 | 1.1855e+05 | 1.1825e+05 | 0.103 | 0.484 | 397 | 0.108 |
| 256 | ROS3P | exact | 4973 | 4972 | 2.91e-12 | 2.94e-12 | 1.6705e+05 | 1.6701e+05 | 0.073 | 0.462 | 5402 | 0.0672 |
| 256 | BDF4 | exact | 1707 | 1706 | 2.92e-12 | 2.94e-12 | 5.409e+04 | 5.406e+04 | 0.225 | 1.28 | 1621 | 0.237 |

### Heated rod (nonlinear conduction with switched-on source), n = 3, M = 256
Final time T = 0.3. h_RK3 = 8.329e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_3__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 9e+03 | 0.00149 | 0.00394 | 54.37 | 551.1 | 605.4 | 75% / 91% **flag** | 59 / 4 | 59 / 5 | 0 | 2 | 0.239 | 0.0951 | ok |
| 8 | 0.0375 | 4.5e+03 | 5.54e-05 | 0.000184 | 299.9 | 469.3 | 769.2 | 38% / 61% **flag** | 64 / 20 | 64 / 25 | 0 | 2.8 | 0.0834 | 0.14 | ok |
| 16 | 0.0187 | 2.25e+03 | 2.85e-05 | 0.000102 | 701.9 | 364.8 | 1067 | 19% / 34% | 79 / 46 | 87 / 59 | 0 | 2.46 | 0.046 | 0.183 | ok |
| 32 | 0.00937 | 1.13e+03 | 1.3e-06 | 4.78e-06 | 1357 | 338.8 | 1696 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0251 | 0.293 | ok |
| 64 | 0.00469 | 563 | 3.03e-08 | 7.74e-08 | 2846 | 338.8 | 3185 | 4.7% / 11% | 212 / 184 | 269 / 245 | 0 | 2 | 0.0106 | 0.546 | ok |
| 128 | 0.00234 | 281 | 8.54e-10 | 2.24e-09 | 5810 | 338.8 | 6149 | 2.3% / 5.5% | 403 / 375 | 524 / 500 | 0 | 1.99 | 0.0039 | 1.06 | ok |
| 256 | 0.00117 | 141 | 2.63e-11 | 7.26e-11 | 1.163e+04 | 338.8 | 1.197e+04 | 1.2% / 2.8% | 778 / 750 | 1027 / 1003 | 0 | 1.96 | 0.00127 | 2.1 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 100 | 99 | 0.000231 | 0.00245 | 1894 | 1875 | 0.0287 | 0.34 | 100 | 0.0287 |
| 4 | ARK3-NI | exact | 5 | 4 | 0.0014 | 0.00188 | 4474 | 4793 | 0.0122 | 0.131 | 4 | ≥ 0.0113 |
| 4 | SDIRK3 | exact | 5 | 4 | 0.00149 | 0.00202 | 3157 | 2831 | 0.0172 | 0.169 | 4 | ≥ 0.0192 |
| 4 | SSPRK3 | exact | 36046 | 36045 | 0.00113 | 0.00226 | 1.1180e+05 | 1.1180e+05 | 0.000486 | 0.00896 | 36046 | 0.000486 |
| 4 | ETDRK4 | exact | 9 | 8 | 0.000486 | 0.00157 | 1.392e+04 | 1.241e+04 | 0.00391 | 0.0487 | 9 | 0.00391 |
| 4 | EXPRB43 | exact | 8 | 7 | 0.000532 | 0.00154 | 7573 | 6201 | 0.00718 | 0.0845 | 8 | 0.00718 |
| 4 | ROS3P | exact | 12 | 11 | 0.00139 | 0.00158 | 274.3 | 249.4 | 0.198 | 1.33 | 14 | 0.168 |
| 4 | BDF4 | exact | 14 | 13 | 0.00114 | 0.00151 | 1714 | 1810 | 0.0317 | 0.393 | 15 | 0.0301 |
| 8 | ARK3 | exact | 102 | 101 | 4.94e-05 | 0.000151 | 1932 | 1913 | 0.155 | 0.533 | 102 | 0.155 |
| 8 | ARK3-NI | exact | 19 | 18 | 4.87e-05 | 5.73e-05 | 6104 | 5944 | 0.0491 | 0.139 | 17 | 0.0518 |
| 8 | SDIRK3 | exact | 19 | 18 | 5e-05 | 5.89e-05 | 4922 | 4854 | 0.0609 | 0.161 | 17 | 0.0625 |
| 8 | SSPRK3 | exact | 36096 | 36095 | 5.45e-05 | 6.16e-05 | 1.1196e+05 | 1.1195e+05 | 0.00268 | 0.013 | 36097 | 0.00268 |
| 8 | ETDRK4 | exact | 19 | 18 | 4.78e-05 | 5.85e-05 | 3.148e+04 | 3.051e+04 | 0.00953 | 0.0371 | 20 | 0.00879 |
| 8 | EXPRB43 | exact | 17 | 16 | 5.44e-05 | 6.32e-05 | 1.596e+04 | 1.548e+04 | 0.0188 | 0.071 | 19 | 0.0167 |
| 8 | ROS3P | exact | 38 | 37 | 5.38e-05 | 5.83e-05 | 922.7 | 897.7 | 0.325 | 0.751 | 39 | 0.316 |
| 8 | BDF4 | exact | 31 | 30 | 5.23e-05 | 5.7e-05 | 2961 | 2904 | 0.101 | 0.335 | 28 | 0.107 |
| 16 | ARK3 | exact | 103 | 102 | 4.68e-06 | 4.94e-05 | 1951 | 1932 | 0.36 | 0.687 | 103 | 0.36 |
| 16 | ARK3-NI | exact | 23 | 22 | 2.74e-05 | 3.13e-05 | 6413 | 6483 | 0.109 | 0.173 | 20 | 0.111 |
| 16 | SDIRK3 | exact | 23 | 22 | 2.82e-05 | 3.22e-05 | 5344 | 5187 | 0.131 | 0.216 | 20 | 0.141 |
| 16 | SSPRK3 | exact | 36098 | 36097 | 2.34e-05 | 3.89e-05 | 1.1196e+05 | 1.1196e+05 | 0.00627 | 0.0169 | 36098 | 0.00627 |
| 16 | ETDRK4 | exact | 22 | 21 | 2.67e-05 | 3.23e-05 | 3.725e+04 | 3.575e+04 | 0.0188 | 0.0421 | 24 | 0.0174 |
| 16 | EXPRB43 | exact | 22 | 21 | 2.55e-05 | 2.96e-05 | 2.052e+04 | 1.984e+04 | 0.0342 | 0.075 | 23 | 0.0328 |
| 16 | ROS3P | exact | 48 | 47 | 2.69e-05 | 2.87e-05 | 1172 | 1147 | 0.599 | 0.814 | 47 | 0.612 |
| 16 | BDF4 | exact | 38 | 37 | 2.83e-05 | 3.09e-05 | 3210 | 3227 | 0.219 | 0.351 | 34 | 0.219 |
| 32 | ARK3 | exact | 105 | 104 | 7.42e-07 | 1.69e-06 | 1990 | 1970 | 0.682 | 1.08 | 104 | 0.689 |
| 32 | ARK3-NI | exact | 65 | 64 | 1.27e-06 | 1.33e-06 | 1.21e+04 | 1.198e+04 | 0.112 | 0.146 | 50 | 0.138 |
| 32 | SDIRK3 | exact | 65 | 64 | 1.3e-06 | 1.36e-06 | 9753 | 9653 | 0.139 | 0.188 | 50 | 0.16 |
| 32 | SSPRK3 | exact nm | 36099 | 36098 | 9.18e-07 | 2.34e-05 | 1.1197e+05 | 1.1196e+05 | 0.0121 | 0.0271 | 36099 | 0.0121 |
| 32 | ETDRK4 | exact | 44 | 43 | 1.26e-06 | 1.4e-06 | 7.729e+04 | 7.492e+04 | 0.0176 | 0.0339 | 47 | 0.0164 |
| 32 | EXPRB43 | exact | 49 | 48 | 1.21e-06 | 1.31e-06 | 4.082e+04 | 4.014e+04 | 0.0333 | 0.0642 | 51 | 0.0317 |
| 32 | ROS3P | exact | 136 | 135 | 1.29e-06 | 1.31e-06 | 3366 | 3342 | 0.403 | 0.519 | 130 | 0.422 |
| 32 | BDF4 | exact | 87 | 86 | 1.25e-06 | 1.31e-06 | 4781 | 4727 | 0.284 | 0.408 | 77 | 0.304 |
| 64 | ARK3 | exact | 311 | 310 | 3.02e-08 | 3.05e-08 | 5931 | 5911 | 0.48 | 0.692 | 357 | 0.418 |
| 64 | ARK3-NI | exact | 233 | 232 | 3.03e-08 | 3.07e-08 | 2.824e+04 | 2.812e+04 | 0.101 | 0.12 | 206 | 0.114 |
| 64 | SDIRK3 | exact | 235 | 234 | 3e-08 | 3.04e-08 | 2.037e+04 | 2.03e+04 | 0.14 | 0.161 | 206 | 0.157 |
| 64 | SSPRK3 | exact | 36198 | 36197 | 1.03e-09 | 3.05e-08 | 1.1227e+05 | 1.1227e+05 | 0.0254 | 0.0499 | 36198 | 0.0254 |
| 64 | ETDRK4 | exact | 101 | 100 | 2.99e-08 | 3.12e-08 | 1.6024e+05 | 1.5897e+05 | 0.0178 | 0.0312 | 115 | 0.0161 |
| 64 | EXPRB43 | exact | 119 | 118 | 2.97e-08 | 3.07e-08 | 7.951e+04 | 7.948e+04 | 0.0358 | 0.0602 | 136 | 0.0321 |
| 64 | ROS3P | exact | 486 | 485 | 3.02e-08 | 3.04e-08 | 1.209e+04 | 1.207e+04 | 0.235 | 0.274 | 519 | 0.22 |
| 64 | BDF4 | exact | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.003e+04 | 9997 | 0.284 | 0.352 | 207 | 0.3 |
| 128 | ARK3 | exact | 1059 | 1058 | 8.52e-10 | 8.54e-10 | 2.024e+04 | 2.022e+04 | 0.287 | 0.397 | 1204 | 0.252 |
| 128 | ARK3-NI | exact | 787 | 786 | 8.53e-10 | 8.56e-10 | 8.584e+04 | 8.574e+04 | 0.0677 | 0.0762 | 687 | 0.0773 |
| 128 | SDIRK3 | exact | 791 | 790 | 8.52e-10 | 8.55e-10 | 5.774e+04 | 5.765e+04 | 0.101 | 0.109 | 693 | 0.112 |
| 128 | SSPRK3 | exact | 36232 | 36231 | 2.66e-10 | 1.09e-09 | 1.1238e+05 | 1.1238e+05 | 0.0517 | 0.105 | 36232 | 0.0517 |
| 128 | ETDRK4 | exact | 228 | 227 | 8.52e-10 | 8.69e-10 | 2.8127e+05 | 2.8024e+05 | 0.0207 | 0.0347 | 257 | 0.0199 |
| 128 | EXPRB43 | exact | 280 | 279 | 8.43e-10 | 8.56e-10 | 1.3453e+05 | 1.3413e+05 | 0.0432 | 0.0686 | 317 | 0.0387 |
| 128 | ROS3P | exact | 1609 | 1608 | 8.54e-10 | 8.56e-10 | 4.01e+04 | 4.007e+04 | 0.145 | 0.163 | 1696 | 0.137 |
| 128 | BDF4 | exact | 532 | 531 | 8.51e-10 | 8.58e-10 | 1.502e+04 | 1.499e+04 | 0.387 | 0.465 | 490 | 0.419 |
| 256 | ARK3 | exact | 3427 | 3426 | 2.63e-11 | 2.63e-11 | 6.554e+04 | 6.552e+04 | 0.177 | 0.245 | 3834 | 0.159 |
| 256 | ARK3-NI | exact | 2545 | 2544 | 2.62e-11 | 2.63e-11 | 2.4607e+05 | 2.4598e+05 | 0.0473 | 0.0526 | 2223 | 0.0536 |
| 256 | SDIRK3 | exact | 2555 | 2554 | 2.62e-11 | 2.63e-11 | 1.4555e+05 | 1.4548e+05 | 0.0799 | 0.0834 | 2248 | 0.09 |
| 256 | SSPRK3 | exact | 36287 | 36286 | 9.33e-12 | 5.48e-11 | 1.1255e+05 | 1.1255e+05 | 0.103 | 0.208 | 36287 | 0.103 |
| 256 | ETDRK4 | exact | 523 | 522 | 2.62e-11 | 2.64e-11 | 4.1293e+05 | 4.1247e+05 | 0.0282 | 0.0462 | 570 | 0.0271 |
| 256 | EXPRB43 | exact | 654 | 653 | 2.62e-11 | 2.64e-11 | 2.4902e+05 | 2.4856e+05 | 0.0467 | 0.0738 | 731 | 0.0441 |
| 256 | ROS3P | exact | 5151 | 5150 | 2.63e-11 | 2.63e-11 | 1.2843e+05 | 1.2840e+05 | 0.0906 | 0.101 | 5330 | 0.0875 |
| 256 | BDF4 | exact | 1266 | 1265 | 2.62e-11 | 2.63e-11 | 3.31e+04 | 3.307e+04 | 0.351 | 0.406 | 1142 | 0.389 |

### Heated rod (nonlinear conduction with switched-on source), n = 3, M = 512
Final time T = 0.3. h_RK3 = 2.037e-06. File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_3__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | 3.68e+04 | 0.00149 | 0.00396 | 62.91 | 616.5 | 679.4 | 75% / 91% **flag** | 59 / 4 | 59 / 5 | 0 | 2 | 0.239 | 0.131 | ok |
| 8 | 0.0375 | 1.84e+04 | 5.52e-05 | 0.000184 | 351.4 | 530 | 881.4 | 38% / 60% **flag** | 64 / 20 | 64 / 25 | 0 | 2.8 | 0.0834 | 0.172 | ok |
| 16 | 0.0187 | 9.21e+03 | 2.86e-05 | 0.000103 | 823.3 | 413.8 | 1237 | 19% / 33% | 79 / 46 | 87 / 59 | 0 | 2.46 | 0.046 | 0.225 | ok |
| 32 | 0.00937 | 4.6e+03 | 1.3e-06 | 4.79e-06 | 1592 | 386.8 | 1979 | 9.4% / 20% | 116 / 88 | 141 / 117 | 0 | 2 | 0.025 | 0.371 | ok |
| 64 | 0.00469 | 2.3e+03 | 3.03e-08 | 7.73e-08 | 3339 | 386.8 | 3726 | 4.7% / 10% | 212 / 184 | 269 / 245 | 0 | 2 | 0.0106 | 0.698 | ok |
| 128 | 0.00234 | 1.15e+03 | 8.54e-10 | 2.24e-09 | 6817 | 386.8 | 7204 | 2.3% / 5.4% | 403 / 375 | 524 / 500 | 0 | 1.99 | 0.00392 | 1.34 | ok |
| 256 | 0.00117 | 575 | 2.63e-11 | 7.26e-11 | 1.365e+04 | 386.8 | 1.404e+04 | 1.2% / 2.8% | 778 / 750 | 1027 / 1003 | 0 | 1.96 | 0.00128 | 2.59 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 220 | 219 | 1.66e-06 | – | 4705 | 3309 | 0.0134 | 0.187 | 220 | 0.0134 |
| 4 | ARK3-NI | exact | 5 | 4 | 0.0014 | 0.00188 | 4239 | 4990 | 0.0148 | 0.145 | 4 | ≥ 0.0126 |
| 4 | SDIRK3 | exact | 5 | 4 | 0.00149 | 0.00202 | 2947 | 2609 | 0.0213 | 0.203 | 4 | ≥ 0.0241 |
| 4 | SSPRK3 | exact nm | 147372 | 147371 | 0.00145 | 0.00181 | 4.5667e+05 | 4.5667e+05 | 0.000138 | 0.00203 | 147365 | 0.000138 |
| 4 | ETDRK4 | exact | 9 | 8 | 0.000489 | 0.00158 | 1.357e+04 | 1.179e+04 | 0.00464 | 0.059 | 9 | 0.00464 |
| 4 | EXPRB43 | exact | 8 | 7 | 0.000532 | 0.00154 | 7180 | 6188 | 0.00876 | 0.104 | 8 | 0.00876 |
| 4 | ROS3P | exact | 12 | 11 | 0.00139 | 0.00158 | 314.1 | 285.5 | 0.2 | 1.42 | 14 | 0.169 |
| 4 | BDF4 | exact | 14 | 13 | 0.00115 | 0.00151 | 1699 | 1780 | 0.037 | 0.495 | 15 | 0.0352 |
| 8 | ARK3 | exact (N*−1 unstable) | 220 | 219 | 1.66e-06 | – | 4705 | 3309 | 0.0747 | 0.245 | 220 | 0.0747 |
| 8 | ARK3-NI | exact | 19 | 18 | 4.87e-05 | 5.73e-05 | 6065 | 5910 | 0.0579 | 0.142 | 17 | 0.061 |
| 8 | SDIRK3 | exact | 19 | 18 | 5e-05 | 5.89e-05 | 4917 | 4857 | 0.0715 | 0.187 | 17 | 0.0735 |
| 8 | SSPRK3 | exact nm | 147415 | 147414 | 2e-05 | 7.83e-05 | 4.5681e+05 | 4.5680e+05 | 0.000769 | 0.00323 | 147413 | 0.000769 |
| 8 | ETDRK4 | exact | 19 | 18 | 4.81e-05 | 5.89e-05 | 3.014e+04 | 2.894e+04 | 0.0117 | 0.0398 | 21 | 0.0104 |
| 8 | EXPRB43 | exact | 17 | 16 | 5.49e-05 | 6.38e-05 | 1.565e+04 | 1.475e+04 | 0.0225 | 0.076 | 19 | 0.0198 |
| 8 | ROS3P | exact | 38 | 37 | 5.38e-05 | 5.83e-05 | 1056 | 1028 | 0.333 | 0.72 | 39 | 0.324 |
| 8 | BDF4 | exact | 31 | 30 | 5.24e-05 | 5.71e-05 | 3034 | 2952 | 0.116 | 0.351 | 28 | 0.123 |
| 16 | ARK3 | exact (N*−1 unstable) | 220 | 219 | 1.66e-06 | – | 4705 | 3309 | 0.175 | 0.321 | 220 | 0.175 |
| 16 | ARK3-NI | exact | 23 | 22 | 2.74e-05 | 3.13e-05 | 6474 | 6496 | 0.127 | 0.173 | 20 | 0.132 |
| 16 | SDIRK3 | exact | 23 | 22 | 2.82e-05 | 3.22e-05 | 5382 | 5251 | 0.153 | 0.225 | 20 | 0.165 |
| 16 | SSPRK3 | exact nm | 147413 | 147412 | 2.54e-05 | 0.000108 | 4.5680e+05 | 4.5680e+05 | 0.0018 | 0.0043 | 147415 | 0.0018 |
| 16 | ETDRK4 | exact | 22 | 21 | 2.69e-05 | 3.25e-05 | 3.56e+04 | 3.365e+04 | 0.0231 | 0.0448 | 24 | 0.0215 |
| 16 | EXPRB43 | exact | 22 | 21 | 2.57e-05 | 2.98e-05 | 1.959e+04 | 1.871e+04 | 0.042 | 0.0807 | 23 | 0.0411 |
| 16 | ROS3P | exact | 48 | 47 | 2.7e-05 | 2.87e-05 | 1342 | 1313 | 0.614 | 0.789 | 47 | 0.627 |
| 16 | BDF4 | exact | 38 | 37 | 2.83e-05 | 3.09e-05 | 3327 | 3332 | 0.247 | 0.417 | 34 | 0.252 |
| 32 | ARK3 | exact | 222 | 221 | 2.54e-07 | 2.49e-06 | 4748 | 4727 | 0.335 | 0.524 | 222 | 0.335 |
| 32 | ARK3-NI | exact | 65 | 64 | 1.27e-06 | 1.33e-06 | 1.284e+04 | 1.267e+04 | 0.124 | 0.147 | 50 | 0.156 |
| 32 | SDIRK3 | exact | 65 | 64 | 1.3e-06 | 1.36e-06 | 1.016e+04 | 1.004e+04 | 0.157 | 0.199 | 50 | 0.181 |
| 32 | SSPRK3 | exact | 147515 | 147514 | 6.64e-07 | 1.93e-06 | 4.5712e+05 | 4.5711e+05 | 0.00348 | 0.00694 | 147515 | 0.00348 |
| 32 | ETDRK4 | exact | 44 | 43 | 1.27e-06 | 1.41e-06 | 7.189e+04 | 6.983e+04 | 0.0221 | 0.0381 | 47 | 0.0205 |
| 32 | EXPRB43 | exact | 49 | 48 | 1.22e-06 | 1.32e-06 | 3.934e+04 | 3.843e+04 | 0.0405 | 0.0695 | 51 | 0.0393 |
| 32 | ROS3P | exact | 136 | 135 | 1.29e-06 | 1.31e-06 | 3854 | 3826 | 0.413 | 0.516 | 130 | 0.432 |
| 32 | BDF4 | exact | 87 | 86 | 1.25e-06 | 1.31e-06 | 5037 | 4977 | 0.316 | 0.433 | 77 | 0.338 |
| 64 | ARK3 | exact | 312 | 311 | 3.01e-08 | 3.04e-08 | 6682 | 6661 | 0.5 | 0.707 | 359 | 0.434 |
| 64 | ARK3-NI | exact | 234 | 233 | 2.99e-08 | 3.03e-08 | 3.077e+04 | 3.064e+04 | 0.109 | 0.121 | 207 | 0.123 |
| 64 | SDIRK3 | exact | 235 | 234 | 3.01e-08 | 3.04e-08 | 2.169e+04 | 2.16e+04 | 0.154 | 0.171 | 207 | 0.172 |
| 64 | SSPRK3 | exact nm | 147599 | 147598 | 2.79e-08 | 3.59e-08 | 4.5738e+05 | 4.5737e+05 | 0.0073 | 0.0132 | 147593 | 0.0073 |
| 64 | ETDRK4 | exact | 101 | 100 | 3e-08 | 3.14e-08 | 1.5183e+05 | 1.5097e+05 | 0.022 | 0.0342 | 116 | 0.0199 |
| 64 | EXPRB43 | exact | 119 | 118 | 2.99e-08 | 3.1e-08 | 7.841e+04 | 7.786e+04 | 0.0426 | 0.0639 | 136 | 0.0389 |
| 64 | ROS3P | exact | 486 | 485 | 3.02e-08 | 3.04e-08 | 1.385e+04 | 1.382e+04 | 0.241 | 0.276 | 520 | 0.225 |
| 64 | BDF4 | exact | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.077e+04 | 1.073e+04 | 0.31 | 0.371 | 207 | 0.326 |
| 128 | ARK3 | exact | 1061 | 1060 | 8.53e-10 | 8.56e-10 | 2.277e+04 | 2.275e+04 | 0.299 | 0.404 | 1211 | 0.262 |
| 128 | ARK3-NI | exact | 788 | 787 | 8.52e-10 | 8.55e-10 | 9.477e+04 | 9.464e+04 | 0.0719 | 0.0758 | 688 | 0.0822 |
| 128 | SDIRK3 | exact | 791 | 790 | 8.54e-10 | 8.57e-10 | 6.353e+04 | 6.343e+04 | 0.107 | 0.111 | 694 | 0.12 |
| 128 | SSPRK3 | exact nm | 147608 | 147607 | 6.97e-10 | 2.9e-08 | 4.5740e+05 | 4.5740e+05 | 0.0149 | 0.0256 | 147717 | 0.0149 |
| 128 | ETDRK4 | exact | 229 | 228 | 8.4e-10 | 8.56e-10 | 2.6712e+05 | 2.6673e+05 | 0.0255 | 0.0371 | 257 | 0.0245 |
| 128 | EXPRB43 | exact | 280 | 279 | 8.49e-10 | 8.62e-10 | 1.4613e+05 | 1.4585e+05 | 0.0466 | 0.0651 | 318 | 0.0425 |
| 128 | ROS3P | exact | 1609 | 1608 | 8.54e-10 | 8.56e-10 | 4.591e+04 | 4.588e+04 | 0.148 | 0.159 | 1697 | 0.141 |
| 128 | BDF4 | exact | 532 | 531 | 8.51e-10 | 8.58e-10 | 1.664e+04 | 1.661e+04 | 0.41 | 0.468 | 490 | 0.441 |
| 256 | ARK3 | exact | 3436 | 3435 | 2.63e-11 | 2.63e-11 | 7.38e+04 | 7.378e+04 | 0.185 | 0.244 | 3857 | 0.165 |
| 256 | ARK3-NI | exact | 2548 | 2547 | 2.63e-11 | 2.63e-11 | 2.7606e+05 | 2.7595e+05 | 0.0494 | 0.0513 | 2232 | 0.0535 |
| 256 | SDIRK3 | exact | 2558 | 2557 | 2.62e-11 | 2.63e-11 | 1.5916e+05 | 1.5910e+05 | 0.0858 | 0.0842 | 2256 | 0.0964 |
| 256 | SSPRK3 | exact nm | 147849 | 147848 | 1.86e-11 | 3.71e-11 | 4.5815e+05 | 4.5815e+05 | 0.0298 | 0.0501 | 147850 | 0.0298 |
| 256 | ETDRK4 | exact | 524 | 523 | 2.61e-11 | 2.63e-11 | 4.0009e+05 | 3.9987e+05 | 0.0341 | 0.0475 | 571 | 0.0325 |
| 256 | EXPRB43 | exact | 655 | 654 | 2.62e-11 | 2.64e-11 | 2.7688e+05 | 2.7642e+05 | 0.0493 | 0.0665 | 733 | 0.0469 |
| 256 | ROS3P | exact | 5152 | 5151 | 2.63e-11 | 2.63e-11 | 1.4706e+05 | 1.4703e+05 | 0.0928 | 0.0959 | 5335 | 0.0896 |
| 256 | BDF4 | exact | 1266 | 1265 | 2.63e-11 | 2.63e-11 | 3.7e+04 | 3.697e+04 | 0.369 | 0.406 | 1142 | 0.409 |

### Heated rod (nonlinear conduction with switched-on source), n = 3, M = 1024
Final time T = 0.3. h_RK3 = none (explicit RK3 unstable up to its cap N = 262 144). File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_3__M1024.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: SSPRK3.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | – | 0.00149 | 0.00396 | 70.91 | 672 | 742.9 | 75% / 90% **flag** | 59 / 4 | 59 / 5 | 0 | 2 | 0.239 | 0.845 | ok |
| 8 | 0.0375 | – | 5.52e-05 | 0.000184 | 403.7 | 584.2 | 987.8 | 38% / 59% **flag** | 64 / 20 | 64 / 25 | 0 | 2.8 | 0.0834 | 1.12 | ok |
| 16 | 0.0187 | – | 2.86e-05 | 0.000103 | 947.7 | 458.5 | 1406 | 19% / 33% | 79 / 46 | 87 / 59 | 0 | 2.46 | 0.046 | 1.85 | ok |
| 32 | 0.00937 | – | 1.3e-06 | 4.8e-06 | 1833 | 432.4 | 2265 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.025 | 3.08 | ok |
| 64 | 0.00469 | – | 3.03e-08 | 7.72e-08 | 3847 | 432.4 | 4279 | 4.7% / 10% | 212 / 184 | 269 / 245 | 0 | 2 | 0.0106 | 5.43 | ok |
| 128 | 0.00234 | – | 8.55e-10 | 2.25e-09 | 7854 | 432.4 | 8287 | 2.3% / 5.2% | 403 / 375 | 524 / 500 | 0 | 1.99 | 0.00392 | 10.7 | ok |
| 256 | 0.00117 | – | 2.67e-11 | 7.53e-11 | 1.573e+04 | 432.4 | 1.616e+04 | 1.2% / 2.7% | 778 / 750 | 1027 / 1003 | 0 | 1.96 | 0.00129 | 21 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 471 | 470 | 9.17e-09 | – | 1.142e+04 | 6440 | 0.00621 | 0.419 | 471 | 0.00621 |
| 4 | ARK3-NI | exact | 5 | 4 | 0.0014 | 0.00188 | 4317 | 4819 | 0.0164 | 0.685 | 4 | ≥ 0.0147 |
| 4 | SDIRK3 | exact | 5 | 4 | 0.00149 | 0.00202 | 2614 | 2315 | 0.0271 | 1.09 | 4 | ≥ 0.0306 |
| 4 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 4 | ETDRK4 | exact | 9 | 8 | 0.00049 | 0.00158 | 1.188e+04 | 1.034e+04 | 0.00597 | 0.334 | 9 | 0.00597 |
| 4 | EXPRB43 | exact | 8 | 7 | 0.000532 | 0.00154 | 6533 | 5488 | 0.0109 | 0.573 | 8 | 0.0109 |
| 4 | ROS3P | exact | 12 | 11 | 0.00139 | 0.00158 | 337.8 | 307.1 | 0.21 | 7.29 | 14 | 0.178 |
| 4 | BDF4 | exact | 14 | 13 | 0.00115 | 0.00151 | 1552 | 1622 | 0.0457 | 2.65 | 15 | 0.0428 |
| 8 | ARK3 | exact (N*−1 unstable) | 471 | 470 | 9.17e-09 | – | 1.142e+04 | 6440 | 0.0353 | 0.557 | 471 | 0.0353 |
| 8 | ARK3-NI | exact | 19 | 18 | 4.86e-05 | 5.73e-05 | 6323 | 6122 | 0.0638 | 0.751 | 17 | 0.0674 |
| 8 | SDIRK3 | exact | 19 | 18 | 5e-05 | 5.89e-05 | 4507 | 4452 | 0.0896 | 1.02 | 17 | 0.0923 |
| 8 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 8 | ETDRK4 | exact | 19 | 18 | 4.82e-05 | 5.9e-05 | 2.674e+04 | 2.551e+04 | 0.0151 | 0.231 | 21 | 0.0136 |
| 8 | EXPRB43 | exact | 17 | 16 | 5.5e-05 | 6.4e-05 | 1.396e+04 | 1.326e+04 | 0.0289 | 0.431 | 19 | 0.0254 |
| 8 | ROS3P | exact | 38 | 37 | 5.39e-05 | 5.83e-05 | 1136 | 1105 | 0.355 | 3.93 | 39 | 0.346 |
| 8 | BDF4 | exact | 31 | 30 | 5.24e-05 | 5.71e-05 | 2832 | 2754 | 0.143 | 1.89 | 28 | 0.151 |
| 16 | ARK3 | exact (N*−1 unstable) | 471 | 470 | 9.17e-09 | – | 1.142e+04 | 6440 | 0.083 | 0.917 | 471 | 0.083 |
| 16 | ARK3-NI | exact | 23 | 22 | 2.74e-05 | 3.13e-05 | 6783 | 6806 | 0.14 | 1.17 | 20 | 0.146 |
| 16 | SDIRK3 | exact | 23 | 22 | 2.81e-05 | 3.22e-05 | 4957 | 4833 | 0.191 | 1.54 | 20 | 0.207 |
| 16 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 16 | ETDRK4 | exact | 22 | 21 | 2.69e-05 | 3.26e-05 | 3.166e+04 | 2.976e+04 | 0.0299 | 0.327 | 24 | 0.0282 |
| 16 | EXPRB43 | exact | 22 | 21 | 2.58e-05 | 2.99e-05 | 1.738e+04 | 1.722e+04 | 0.0545 | 0.585 | 23 | 0.0526 |
| 16 | ROS3P | exact | 48 | 47 | 2.7e-05 | 2.87e-05 | 1443 | 1412 | 0.657 | 5.39 | 47 | 0.671 |
| 16 | BDF4 | exact | 38 | 37 | 2.83e-05 | 3.09e-05 | 3138 | 3135 | 0.302 | 2.74 | 34 | 0.309 |
| 32 | ARK3 | exact (N*−1 unstable) | 471 | 470 | 9.17e-09 | – | 1.142e+04 | 6440 | 0.16 | 1.53 | 471 | 0.16 |
| 32 | ARK3-NI | exact | 65 | 64 | 1.27e-06 | 1.33e-06 | 1.397e+04 | 1.376e+04 | 0.131 | 0.977 | 50 | 0.168 |
| 32 | SDIRK3 | exact | 65 | 64 | 1.3e-06 | 1.36e-06 | 9593 | 9484 | 0.191 | 1.36 | 50 | 0.222 |
| 32 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 32 | ETDRK4 | exact | 44 | 43 | 1.28e-06 | 1.41e-06 | 6.4e+04 | 6.2e+04 | 0.0286 | 0.28 | 47 | 0.0265 |
| 32 | EXPRB43 | exact | 49 | 48 | 1.22e-06 | 1.33e-06 | 3.675e+04 | 3.563e+04 | 0.0499 | 0.469 | 51 | 0.0484 |
| 32 | ROS3P | exact | 136 | 135 | 1.29e-06 | 1.31e-06 | 4145 | 4115 | 0.442 | 3.36 | 130 | 0.463 |
| 32 | BDF4 | exact | 87 | 86 | 1.25e-06 | 1.31e-06 | 4899 | 4840 | 0.374 | 2.91 | 77 | 0.402 |
| 64 | ARK3 | exact (N*−1 unstable) | 471 | 470 | 9.17e-09 | – | 1.142e+04 | 6440 | 0.337 | 2.69 | 471 | 0.337 |
| 64 | ARK3-NI | exact | 234 | 233 | 2.99e-08 | 3.03e-08 | 3.386e+04 | 3.371e+04 | 0.114 | 0.747 | 207 | 0.128 |
| 64 | SDIRK3 | exact | 235 | 234 | 3.01e-08 | 3.04e-08 | 2.117e+04 | 2.108e+04 | 0.182 | 1.09 | 207 | 0.204 |
| 64 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 64 | ETDRK4 | exact | 101 | 100 | 3.01e-08 | 3.14e-08 | 1.3630e+05 | 1.3577e+05 | 0.0282 | 0.234 | 116 | 0.0257 |
| 64 | EXPRB43 | exact | 119 | 118 | 2.99e-08 | 3.1e-08 | 7.472e+04 | 7.397e+04 | 0.0515 | 0.394 | 136 | 0.0469 |
| 64 | ROS3P | exact | 486 | 485 | 3.02e-08 | 3.04e-08 | 1.489e+04 | 1.486e+04 | 0.258 | 1.69 | 520 | 0.241 |
| 64 | BDF4 | exact | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.065e+04 | 1.061e+04 | 0.361 | 2.36 | 207 | 0.38 |
| 128 | ARK3 | exact | 1062 | 1061 | 8.52e-10 | 8.55e-10 | 2.578e+04 | 2.576e+04 | 0.305 | 2.41 | 1212 | 0.267 |
| 128 | ARK3-NI | exact | 788 | 787 | 8.52e-10 | 8.56e-10 | 1.0524e+05 | 1.0511e+05 | 0.0746 | 0.478 | 687 | 0.0854 |
| 128 | SDIRK3 | exact | 791 | 790 | 8.55e-10 | 8.58e-10 | 6.617e+04 | 6.607e+04 | 0.119 | 0.689 | 694 | 0.136 |
| 128 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 128 | ETDRK4 | exact | 229 | 228 | 8.41e-10 | 8.57e-10 | 2.4186e+05 | 2.4178e+05 | 0.0325 | 0.255 | 257 | 0.031 |
| 128 | EXPRB43 | exact | 280 | 279 | 8.5e-10 | 8.63e-10 | 1.4497e+05 | 1.4430e+05 | 0.0542 | 0.396 | 318 | 0.0488 |
| 128 | ROS3P | exact | 1609 | 1608 | 8.54e-10 | 8.56e-10 | 4.937e+04 | 4.934e+04 | 0.159 | 1.02 | 1696 | 0.151 |
| 128 | BDF4 | exact | 532 | 531 | 8.51e-10 | 8.58e-10 | 1.717e+04 | 1.714e+04 | 0.457 | 2.98 | 490 | 0.492 |
| 256 | ARK3 | exact | 3421 | 3420 | 2.66e-11 | 2.67e-11 | 8.311e+04 | 8.309e+04 | 0.189 | 1.46 | 3816 | 0.17 |
| 256 | ARK3-NI | exact | 2536 | 2535 | 2.66e-11 | 2.67e-11 | 3.0839e+05 | 3.0828e+05 | 0.051 | 0.322 | 2207 | 0.0553 |
| 256 | SDIRK3 | exact | 2545 | 2544 | 2.66e-11 | 2.67e-11 | 1.6243e+05 | 1.6242e+05 | 0.0968 | 0.546 | 2230 | 0.108 |
| 256 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 256 | ETDRK4 | exact | 522 | 521 | 2.65e-11 | 2.67e-11 | 3.7980e+05 | 3.7963e+05 | 0.0414 | 0.31 | 567 | 0.0401 |
| 256 | EXPRB43 | exact | 653 | 652 | 2.66e-11 | 2.68e-11 | 2.7387e+05 | 2.7330e+05 | 0.0574 | 0.41 | 728 | 0.0534 |
| 256 | ROS3P | exact | 5126 | 5125 | 2.66e-11 | 2.67e-11 | 1.5736e+05 | 1.5733e+05 | 0.0999 | 0.625 | 5271 | 0.0972 |
| 256 | BDF4 | exact | 1262 | 1261 | 2.66e-11 | 2.67e-11 | 3.86e+04 | 3.856e+04 | 0.407 | 2.59 | 1132 | 0.454 |

### Heated rod (nonlinear conduction with switched-on source), n = 3, M = 2048
Final time T = 0.3. h_RK3 = none (explicit RK3 unstable up to its cap N = 262 144). File `test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_3__M2048.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: SSPRK3.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.075 | – | 0.00149 | 0.00396 | 78.22 | 718.2 | 796.5 | 75% / 90% **flag** | 59 / 4 | 59 / 5 | 0 | 2 | 0.239 | 0.864 | ok |
| 8 | 0.0375 | – | 5.52e-05 | 0.000184 | 452.8 | 926 | 1379 | 38% / 67% **flag** | 78 / 20 | 78 / 25 | 0 | 2.8 | 0.0834 | 1.56 | ok |
| 16 | 0.0187 | – | 2.86e-05 | 0.000103 | 1065 | 500.5 | 1565 | 19% / 32% | 79 / 46 | 88 / 59 | 0 | 2.46 | 0.046 | 1.86 | ok |
| 32 | 0.00937 | – | 1.3e-06 | 4.8e-06 | 2060 | 473.7 | 2534 | 9.4% / 19% | 116 / 88 | 141 / 117 | 0 | 2 | 0.025 | 3.15 | ok |
| 64 | 0.00469 | – | 3.03e-08 | 7.72e-08 | 4325 | 473.7 | 4798 | 4.7% / 9.9% | 212 / 184 | 269 / 245 | 0 | 2 | 0.0106 | 5.85 | ok |
| 128 | 0.00234 | – | 8.54e-10 | 2.24e-09 | 8831 | 473.7 | 9305 | 2.3% / 5.1% | 403 / 375 | 524 / 500 | 0 | 1.99 | 0.00392 | 11.2 | ok |
| 256 | 0.00117 | – | 2.78e-11 | 6.77e-11 | 1.768e+04 | 473.7 | 1.816e+04 | 1.2% / 2.6% | 778 / 750 | 1027 / 1003 | 0 | 1.96 | 0.00129 | 22.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 983 | 982 | 1.07e-09 | – | 2.648e+04 | 1.381e+04 | 0.00295 | 0.136 | 983 | 0.00295 |
| 4 | ARK3-NI | exact | 5 | 4 | 0.0014 | 0.00188 | 4034 | 4519 | 0.0194 | 0.59 | 4 | ≥ 0.0173 |
| 4 | SDIRK3 | exact | 5 | 4 | 0.00149 | 0.00202 | 2443 | 2146 | 0.032 | 0.797 | 4 | ≥ 0.0364 |
| 4 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 4 | ETDRK4 | exact | 9 | 8 | 0.00049 | 0.00158 | 9028 | 7967 | 0.00866 | 0.255 | 9 | 0.00866 |
| 4 | EXPRB43 | exact | 8 | 7 | 0.000532 | 0.00154 | 5165 | 4005 | 0.0151 | 0.401 | 8 | 0.0151 |
| 4 | ROS3P | exact | 12 | 11 | 0.00139 | 0.00158 | 369.6 | 336 | 0.212 | 4.51 | 14 | 0.179 |
| 4 | BDF4 | exact | 14 | 13 | 0.00115 | 0.00151 | 1520 | 1580 | 0.0515 | 1.89 | 15 | 0.0482 |
| 8 | ARK3 | exact (N*−1 unstable) | 983 | 982 | 1.07e-09 | – | 2.648e+04 | 1.381e+04 | 0.0171 | 0.245 | 983 | 0.0171 |
| 8 | ARK3-NI | exact | 19 | 18 | 4.86e-05 | 5.73e-05 | 6388 | 6184 | 0.0709 | 0.774 | 17 | 0.075 |
| 8 | SDIRK3 | exact | 19 | 18 | 5e-05 | 5.89e-05 | 4431 | 4362 | 0.102 | 0.959 | 17 | 0.106 |
| 8 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 8 | ETDRK4 | exact | 19 | 18 | 4.82e-05 | 5.9e-05 | 2.092e+04 | 1.98e+04 | 0.0216 | 0.233 | 21 | 0.0194 |
| 8 | EXPRB43 | exact | 17 | 16 | 5.5e-05 | 6.4e-05 | 1.091e+04 | 1.062e+04 | 0.0415 | 0.414 | 19 | 0.0365 |
| 8 | ROS3P | exact | 38 | 37 | 5.39e-05 | 5.83e-05 | 1243 | 1209 | 0.364 | 3.3 | 39 | 0.355 |
| 8 | BDF4 | exact | 31 | 30 | 5.24e-05 | 5.71e-05 | 2828 | 2751 | 0.16 | 1.9 | 28 | 0.17 |
| 16 | ARK3 | exact (N*−1 unstable) | 983 | 982 | 1.07e-09 | – | 2.648e+04 | 1.381e+04 | 0.0402 | 0.292 | 983 | 0.0402 |
| 16 | ARK3-NI | exact | 23 | 22 | 2.74e-05 | 3.13e-05 | 6908 | 6916 | 0.154 | 0.85 | 20 | 0.162 |
| 16 | SDIRK3 | exact | 23 | 22 | 2.81e-05 | 3.22e-05 | 4892 | 4759 | 0.218 | 1.05 | 20 | 0.237 |
| 16 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 16 | ETDRK4 | exact | 22 | 21 | 2.7e-05 | 3.26e-05 | 2.444e+04 | 2.336e+04 | 0.0436 | 0.24 | 24 | 0.0409 |
| 16 | EXPRB43 | exact | 22 | 21 | 2.58e-05 | 2.99e-05 | 1.363e+04 | 1.344e+04 | 0.0781 | 0.407 | 23 | 0.0757 |
| 16 | ROS3P | exact | 48 | 47 | 2.7e-05 | 2.87e-05 | 1579 | 1545 | 0.674 | 3.17 | 47 | 0.689 |
| 16 | BDF4 | exact | 38 | 37 | 2.83e-05 | 3.09e-05 | 3154 | 3150 | 0.338 | 2.06 | 34 | 0.348 |
| 32 | ARK3 | exact (N*−1 unstable) | 983 | 982 | 1.07e-09 | – | 2.648e+04 | 1.381e+04 | 0.0778 | 0.494 | 983 | 0.0778 |
| 32 | ARK3-NI | exact | 65 | 64 | 1.27e-06 | 1.33e-06 | 1.47e+04 | 1.447e+04 | 0.14 | 0.719 | 50 | 0.181 |
| 32 | SDIRK3 | exact | 65 | 64 | 1.3e-06 | 1.36e-06 | 9672 | 9550 | 0.213 | 0.864 | 50 | 0.249 |
| 32 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 32 | ETDRK4 | exact | 44 | 43 | 1.28e-06 | 1.42e-06 | 5.007e+04 | 4.806e+04 | 0.0411 | 0.205 | 47 | 0.0385 |
| 32 | EXPRB43 | exact | 49 | 48 | 1.22e-06 | 1.33e-06 | 2.902e+04 | 2.858e+04 | 0.071 | 0.322 | 51 | 0.069 |
| 32 | ROS3P | exact | 136 | 135 | 1.29e-06 | 1.31e-06 | 4536 | 4502 | 0.454 | 2 | 130 | 0.475 |
| 32 | BDF4 | exact | 87 | 86 | 1.25e-06 | 1.31e-06 | 5074 | 5013 | 0.406 | 2.15 | 77 | 0.438 |
| 64 | ARK3 | exact (N*−1 unstable) | 983 | 982 | 1.07e-09 | – | 2.648e+04 | 1.381e+04 | 0.163 | 0.92 | 983 | 0.163 |
| 64 | ARK3-NI | exact | 234 | 233 | 2.99e-08 | 3.03e-08 | 3.654e+04 | 3.639e+04 | 0.118 | 0.567 | 207 | 0.134 |
| 64 | SDIRK3 | exact | 235 | 234 | 3.01e-08 | 3.04e-08 | 2.189e+04 | 2.181e+04 | 0.198 | 0.765 | 207 | 0.222 |
| 64 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 64 | ETDRK4 | exact | 101 | 100 | 3.01e-08 | 3.15e-08 | 1.0541e+05 | 1.0498e+05 | 0.041 | 0.182 | 116 | 0.037 |
| 64 | EXPRB43 | exact | 119 | 118 | 3e-08 | 3.1e-08 | 6.102e+04 | 6.064e+04 | 0.0709 | 0.283 | 136 | 0.064 |
| 64 | ROS3P | exact | 486 | 485 | 3.02e-08 | 3.04e-08 | 1.629e+04 | 1.626e+04 | 0.265 | 1.06 | 520 | 0.248 |
| 64 | BDF4 | exact | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.116e+04 | 1.113e+04 | 0.388 | 1.86 | 207 | 0.408 |
| 128 | ARK3 | exact | 1062 | 1061 | 8.53e-10 | 8.55e-10 | 2.861e+04 | 2.858e+04 | 0.309 | 1.63 | 1214 | 0.27 |
| 128 | ARK3-NI | exact | 788 | 787 | 8.53e-10 | 8.56e-10 | 1.1442e+05 | 1.1427e+05 | 0.0772 | 0.356 | 688 | 0.0882 |
| 128 | SDIRK3 | exact | 792 | 791 | 8.52e-10 | 8.55e-10 | 6.943e+04 | 6.935e+04 | 0.127 | 0.464 | 695 | 0.145 |
| 128 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 128 | ETDRK4 | exact | 229 | 228 | 8.41e-10 | 8.57e-10 | 1.9377e+05 | 1.9307e+05 | 0.0456 | 0.181 | 258 | 0.0424 |
| 128 | EXPRB43 | exact | 280 | 279 | 8.51e-10 | 8.63e-10 | 1.1825e+05 | 1.1778e+05 | 0.0747 | 0.261 | 318 | 0.0672 |
| 128 | ROS3P | exact | 1610 | 1609 | 8.53e-10 | 8.54e-10 | 5.406e+04 | 5.402e+04 | 0.163 | 0.62 | 1698 | 0.155 |
| 128 | BDF4 | exact | 532 | 531 | 8.51e-10 | 8.58e-10 | 1.858e+04 | 1.854e+04 | 0.475 | 2.2 | 490 | 0.512 |
| 256 | ARK3 | exact | 3374 | 3373 | 2.78e-11 | 2.78e-11 | 9.095e+04 | 9.092e+04 | 0.194 | 1.01 | 3956 | 0.166 |
| 256 | ARK3-NI | exact | 2501 | 2500 | 2.78e-11 | 2.78e-11 | 3.3413e+05 | 3.3401e+05 | 0.0529 | 0.245 | 2287 | 0.0554 |
| 256 | SDIRK3 | exact | 2510 | 2509 | 2.78e-11 | 2.78e-11 | 1.7040e+05 | 1.7038e+05 | 0.104 | 0.37 | 2312 | 0.111 |
| 256 | SSPRK3 | not reached | – | – | – | – | – | – | – | – | – | – |
| 256 | ETDRK4 | exact | 517 | 516 | 2.76e-11 | 2.78e-11 | 3.0691e+05 | 3.0651e+05 | 0.0576 | 0.234 | 580 | 0.0552 |
| 256 | EXPRB43 | exact | 647 | 646 | 2.76e-11 | 2.78e-11 | 2.3755e+05 | 2.3727e+05 | 0.0744 | 0.275 | 747 | 0.0656 |
| 256 | ROS3P | exact | 5055 | 5054 | 2.78e-11 | 2.78e-11 | 1.6980e+05 | 1.6977e+05 | 0.104 | 0.391 | 5459 | 0.0964 |
| 256 | BDF4 | exact | 1249 | 1248 | 2.77e-11 | 2.78e-11 | 4.189e+04 | 4.188e+04 | 0.422 | 1.93 | 1163 | 0.454 |

### Hot spot spreading by nonlinear conduction, n = 1, M = 256
Final time T = 0.1. h_RK3 = 0.0001148. File `test_group_1__hotspot__A_3p2__width_0p45__kappa0_1p1__n_exp_1__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.025 | 218 | 1.28e-05 | 1.84e-05 | 48.66 | 330.5 | 379.1 | 75% / 87% **flag** | 38 / 4 | 33 / 5 | 0 | 2 | 0.00313 | 0.0693 | ok |
| 8 | 0.0125 | 109 | 6.47e-07 | 1.01e-06 | 222.8 | 312.9 | 535.7 | 38% / 58% **flag** | 47 / 16 | 44 / 21 | 0 | 2 | 0.00237 | 0.101 | ok |
| 16 | 0.00625 | 54.4 | 1.09e-07 | 1.68e-07 | 474.3 | 302 | 776.2 | 19% / 39% | 62 / 33 | 66 / 46 | 0 | 1.46 | 0.00217 | 0.146 | ok |
| 32 | 0.00313 | 27.2 | 1.52e-08 | 2.31e-08 | 963.3 | 295.4 | 1259 | 9.4% / 23% | 94 / 66 | 113 / 95 | 0 | 1.24 | 0.0016 | 0.24 | ok |
| 64 | 0.00156 | 13.6 | 1.57e-09 | 2.34e-09 | 1914 | 295.4 | 2209 | 4.7% / 13% | 158 / 130 | 209 / 191 | 0 | 1.11 | 0.000968 | 0.394 | ok |
| 128 | 0.000781 | 6.8 | 1.17e-10 | 1.73e-10 | 3815 | 264.9 | 4080 | 2.3% / 6.5% | 284 / 258 | 399 / 383 | 0 | 1.06 | 0.000515 | 0.729 | ok |
| 256 | 0.000391 | 3.4 | 6.59e-12 | 9.92e-12 | 7617 | 249.7 | 7866 | 1.2% / 3.2% | 539 / 514 | 782 / 767 | 0 | 1.03 | 0.000264 | 1.42 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 13 | 12 | 1.16e-05 | 1.44e-05 | 234 | 214.5 | 0.208 | 1.55 | 13 | 0.208 |
| 4 | ARK3-NI | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1347 | 1240 | 0.0361 | 0.211 | 13 | 0.0361 |
| 4 | SDIRK3 | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1413 | 1324 | 0.0344 | 0.202 | 13 | 0.0344 |
| 4 | SSPRK3 | exact | 941 | 940 | 5.03e-06 | 5.41e-05 | 2915 | 2912 | 0.0167 | 0.299 | 941 | 0.0167 |
| 4 | ETDRK4 | ladder floor | 4 | – | 2.96e-06 | – | 4737 | – | ≥ 0.0103 | ≥ 0.0619 | 4 | ≥ 0.0103 |
| 4 | EXPRB43 | ladder floor | 4 | – | 4.21e-06 | – | 3726 | – | ≥ 0.0131 | ≥ 0.082 | 4 | ≥ 0.0131 |
| 4 | ROS3P | exact | 20 | 19 | 1.13e-05 | 1.31e-05 | 427.4 | 404.9 | 0.114 | 0.686 | 19 | 0.12 |
| 4 | BDF4 | exact | 24 | 23 | 1.2e-05 | 1.37e-05 | 894.9 | 850.2 | 0.0544 | 0.42 | 26 | 0.0503 |
| 8 | ARK3 | exact | 37 | 36 | 6.29e-07 | 6.8e-07 | 701.9 | 682.4 | 0.317 | 1.04 | 37 | 0.317 |
| 8 | ARK3-NI | exact | 38 | 37 | 6.23e-07 | 6.72e-07 | 3693 | 3603 | 0.0603 | 0.158 | 38 | 0.0603 |
| 8 | SDIRK3 | exact | 38 | 37 | 6.23e-07 | 6.72e-07 | 3077 | 3005 | 0.0724 | 0.162 | 38 | 0.0724 |
| 8 | SSPRK3 | exact | 945 | 944 | 2.52e-08 | 3.65e-06 | 2927 | 2924 | 0.0761 | 0.442 | 945 | 0.0761 |
| 8 | ETDRK4 | exact | 7 | 6 | 4.66e-07 | 7.43e-07 | 8417 | 7414 | 0.0265 | 0.0771 | 7 | 0.0265 |
| 8 | EXPRB43 | exact | 7 | 6 | 6.18e-07 | 1.04e-06 | 6838 | 6038 | 0.0326 | 0.101 | 7 | 0.0326 |
| 8 | ROS3P | exact | 55 | 54 | 6.42e-07 | 6.77e-07 | 1215 | 1192 | 0.183 | 0.406 | 53 | 0.19 |
| 8 | BDF4 | exact | 61 | 60 | 6.28e-07 | 6.63e-07 | 1846 | 1826 | 0.121 | 0.325 | 62 | 0.119 |
| 16 | ARK3 | exact | 69 | 68 | 1.07e-07 | 1.11e-07 | 1326 | 1306 | 0.358 | 0.766 | 69 | 0.358 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.06e-07 | 1.1e-07 | 6606 | 6538 | 0.0718 | 0.135 | 72 | 0.071 |
| 16 | SDIRK3 | exact | 71 | 70 | 1.06e-07 | 1.1e-07 | 5081 | 5019 | 0.0933 | 0.15 | 72 | 0.0922 |
| 16 | SSPRK3 | exact | 945 | 944 | 2.52e-08 | 3.65e-06 | 2927 | 2924 | 0.162 | 0.641 | 945 | 0.162 |
| 16 | ETDRK4 | exact | 13 | 12 | 8.89e-08 | 1.09e-07 | 1.366e+04 | 1.31e+04 | 0.0347 | 0.0883 | 11 | 0.0385 |
| 16 | EXPRB43 | exact | 13 | 12 | 9e-08 | 1.14e-07 | 1.202e+04 | 1.152e+04 | 0.0395 | 0.112 | 13 | 0.0395 |
| 16 | ROS3P | exact | 102 | 101 | 1.07e-07 | 1.1e-07 | 2272 | 2249 | 0.209 | 0.361 | 96 | 0.222 |
| 16 | BDF4 | exact | 103 | 102 | 1.08e-07 | 1.11e-07 | 2786 | 2767 | 0.17 | 0.326 | 104 | 0.169 |
| 32 | ARK3 | exact | 136 | 135 | 1.49e-08 | 1.53e-08 | 2632 | 2613 | 0.366 | 0.729 | 137 | 0.363 |
| 32 | ARK3-NI | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 1.148e+04 | 1.141e+04 | 0.0839 | 0.138 | 143 | 0.0823 |
| 32 | SDIRK3 | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 9169 | 9111 | 0.105 | 0.141 | 143 | 0.104 |
| 32 | SSPRK3 | exact | 948 | 947 | 1.58e-09 | 1.21e-07 | 2937 | 2933 | 0.328 | 1.04 | 948 | 0.328 |
| 32 | ETDRK4 | exact | 25 | 24 | 1.49e-08 | 1.67e-08 | 1.91e+04 | 1.867e+04 | 0.0504 | 0.115 | 23 | 0.053 |
| 32 | EXPRB43 | exact | 24 | 23 | 1.5e-08 | 1.71e-08 | 1.758e+04 | 1.715e+04 | 0.0548 | 0.14 | 23 | 0.0562 |
| 32 | ROS3P | exact | 198 | 197 | 1.52e-08 | 1.54e-08 | 4431 | 4409 | 0.217 | 0.318 | 189 | 0.228 |
| 32 | BDF4 | exact | 180 | 179 | 1.5e-08 | 1.53e-08 | 4436 | 4416 | 0.217 | 0.328 | 181 | 0.216 |
| 64 | ARK3 | exact | 294 | 293 | 1.56e-09 | 1.57e-09 | 5713 | 5693 | 0.335 | 0.56 | 299 | 0.329 |
| 64 | ARK3-NI | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 2.309e+04 | 2.302e+04 | 0.0829 | 0.118 | 313 | 0.0804 |
| 64 | SDIRK3 | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 1.719e+04 | 1.714e+04 | 0.111 | 0.125 | 313 | 0.108 |
| 64 | SSPRK3 | exact | 949 | 948 | 9.97e-11 | 1.58e-09 | 2940 | 2937 | 0.651 | 1.89 | 949 | 0.651 |
| 64 | ETDRK4 | exact | 52 | 51 | 1.55e-09 | 1.65e-09 | 2.728e+04 | 2.705e+04 | 0.0702 | 0.136 | 50 | 0.0716 |
| 64 | EXPRB43 | exact | 50 | 49 | 1.52e-09 | 1.62e-09 | 2.345e+04 | 2.326e+04 | 0.0816 | 0.176 | 47 | 0.0841 |
| 64 | ROS3P | exact | 426 | 425 | 1.57e-09 | 1.58e-09 | 9559 | 9537 | 0.2 | 0.244 | 408 | 0.209 |
| 64 | BDF4 | exact | 332 | 331 | 1.56e-09 | 1.58e-09 | 7498 | 7475 | 0.255 | 0.327 | 334 | 0.254 |
| 128 | ARK3 | exact | 703 | 702 | 1.17e-10 | 1.18e-10 | 1.369e+04 | 1.367e+04 | 0.279 | 0.444 | 720 | 0.272 |
| 128 | ARK3-NI | exact | 727 | 726 | 1.17e-10 | 1.18e-10 | 5.36e+04 | 5.352e+04 | 0.0712 | 0.0932 | 754 | 0.0687 |
| 128 | SDIRK3 | exact | 727 | 726 | 1.17e-10 | 1.18e-10 | 3.852e+04 | 3.847e+04 | 0.099 | 0.104 | 754 | 0.0956 |
| 128 | SSPRK3 | exact | 949 | 948 | 9.97e-11 | 1.58e-09 | 2940 | 2937 | 1.3 | 3.49 | 949 | 1.3 |
| 128 | ETDRK4 | exact | 111 | 110 | 1.14e-10 | 1.18e-10 | 4.36e+04 | 4.332e+04 | 0.0875 | 0.16 | 107 | 0.0893 |
| 128 | EXPRB43 | exact | 106 | 105 | 1.15e-10 | 1.19e-10 | 3.516e+04 | 3.504e+04 | 0.109 | 0.219 | 102 | 0.111 |
| 128 | ROS3P | exact | 1016 | 1015 | 1.17e-10 | 1.18e-10 | 2.283e+04 | 2.281e+04 | 0.167 | 0.186 | 979 | 0.173 |
| 128 | BDF4 | exact | 655 | 654 | 1.17e-10 | 1.18e-10 | 1.439e+04 | 1.435e+04 | 0.265 | 0.308 | 660 | 0.264 |
| 256 | ARK3 | exact | 1843 | 1842 | 6.59e-12 | 6.6e-12 | 3.591e+04 | 3.589e+04 | 0.212 | 0.327 | 1878 | 0.208 |
| 256 | ARK3-NI | exact | 1909 | 1908 | 6.59e-12 | 6.6e-12 | 1.4017e+05 | 1.4009e+05 | 0.0543 | 0.0698 | 1966 | 0.0528 |
| 256 | SDIRK3 | exact | 1909 | 1908 | 6.59e-12 | 6.6e-12 | 9.448e+04 | 9.441e+04 | 0.0806 | 0.082 | 1966 | 0.0784 |
| 256 | SSPRK3 | exact | 2339 | 2338 | 6.59e-12 | 6.6e-12 | 7250 | 7247 | 1.05 | 2.4 | 2416 | 1.02 |
| 256 | ETDRK4 | exact | 241 | 240 | 6.52e-12 | 6.63e-12 | 7.361e+04 | 7.344e+04 | 0.103 | 0.18 | 233 | 0.106 |
| 256 | EXPRB43 | exact | 231 | 230 | 6.55e-12 | 6.66e-12 | 5.622e+04 | 5.6e+04 | 0.135 | 0.262 | 224 | 0.138 |
| 256 | ROS3P | exact | 2660 | 2659 | 6.59e-12 | 6.6e-12 | 5.981e+04 | 5.979e+04 | 0.127 | 0.139 | 2552 | 0.133 |
| 256 | BDF4 | exact | 1369 | 1368 | 6.58e-12 | 6.6e-12 | 2.906e+04 | 2.905e+04 | 0.262 | 0.301 | 1372 | 0.261 |

### Hot spot spreading by nonlinear conduction, n = 1, M = 512
Final time T = 0.1. h_RK3 = 2.497e-05. File `test_group_1__hotspot__A_3p2__width_0p45__kappa0_1p1__n_exp_1__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.025 | 1e+03 | 1.28e-05 | 1.85e-05 | 51.72 | 343.5 | 395.2 | 75% / 87% **flag** | 38 / 4 | 33 / 5 | 0 | 2 | 0.00313 | 0.0863 | ok |
| 8 | 0.0125 | 501 | 6.46e-07 | 1e-06 | 237.4 | 326.6 | 563.9 | 38% / 58% **flag** | 47 / 16 | 44 / 21 | 0 | 2 | 0.00237 | 0.124 | ok |
| 16 | 0.00625 | 250 | 1.09e-07 | 1.69e-07 | 504.7 | 316 | 820.8 | 19% / 39% | 62 / 33 | 66 / 46 | 0 | 1.46 | 0.00217 | 0.181 | ok |
| 32 | 0.00313 | 125 | 1.52e-08 | 2.31e-08 | 1025 | 309.7 | 1334 | 9.4% / 23% | 94 / 66 | 113 / 95 | 0 | 1.24 | 0.00161 | 0.301 | ok |
| 64 | 0.00156 | 62.6 | 1.58e-09 | 2.35e-09 | 2035 | 309.7 | 2345 | 4.7% / 13% | 158 / 130 | 209 / 191 | 0 | 1.11 | 0.000979 | 0.481 | ok |
| 128 | 0.000781 | 31.3 | 1.18e-10 | 1.74e-10 | 4055 | 277.7 | 4333 | 2.3% / 6.4% | 284 / 258 | 399 / 383 | 0 | 1.06 | 0.000521 | 0.892 | ok |
| 256 | 0.000391 | 15.6 | 6.66e-12 | 1e-11 | 8096 | 261.7 | 8358 | 1.2% / 3.1% | 539 / 514 | 782 / 767 | 0 | 1.03 | 0.000267 | 1.73 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 13 | 12 | 1.16e-05 | 1.44e-05 | 240.6 | 220.5 | 0.215 | 1.6 | 13 | 0.215 |
| 4 | ARK3-NI | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1376 | 1265 | 0.0376 | 0.215 | 13 | 0.0376 |
| 4 | SDIRK3 | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1515 | 1419 | 0.0341 | 0.217 | 13 | 0.0341 |
| 4 | SSPRK3 | exact | 4246 | 4245 | 2.04e-06 | 2e-05 | 1.311e+04 | 1.311e+04 | 0.00394 | 0.083 | 4246 | 0.00394 |
| 4 | ETDRK4 | ladder floor | 4 | – | 2.96e-06 | – | 3944 | – | ≥ 0.0131 | ≥ 0.0656 | 4 | ≥ 0.0131 |
| 4 | EXPRB43 | ladder floor | 4 | – | 4.22e-06 | – | 3245 | – | ≥ 0.0159 | ≥ 0.085 | 4 | ≥ 0.0159 |
| 4 | ROS3P | exact | 20 | 19 | 1.13e-05 | 1.31e-05 | 465.3 | 440.8 | 0.111 | 0.685 | 19 | 0.117 |
| 4 | BDF4 | exact | 24 | 23 | 1.2e-05 | 1.37e-05 | 961.7 | 921.8 | 0.0538 | 0.435 | 26 | 0.0497 |
| 8 | ARK3 | exact | 37 | 36 | 6.3e-07 | 6.8e-07 | 721.7 | 701.7 | 0.329 | 0.956 | 37 | 0.329 |
| 8 | ARK3-NI | exact | 38 | 37 | 6.23e-07 | 6.72e-07 | 3803 | 3711 | 0.0624 | 0.153 | 38 | 0.0624 |
| 8 | SDIRK3 | exact | 38 | 37 | 6.23e-07 | 6.72e-07 | 3306 | 3238 | 0.0718 | 0.171 | 38 | 0.0718 |
| 8 | SSPRK3 | exact | 4262 | 4261 | 1.55e-07 | 8.74e-07 | 1.316e+04 | 1.316e+04 | 0.018 | 0.12 | 4262 | 0.018 |
| 8 | ETDRK4 | exact | 7 | 6 | 4.66e-07 | 7.43e-07 | 6668 | 5944 | 0.0356 | 0.0815 | 7 | 0.0356 |
| 8 | EXPRB43 | exact | 7 | 6 | 6.2e-07 | 1.04e-06 | 5665 | 4785 | 0.0419 | 0.104 | 7 | 0.0419 |
| 8 | ROS3P | exact | 55 | 54 | 6.43e-07 | 6.78e-07 | 1323 | 1298 | 0.179 | 0.417 | 53 | 0.186 |
| 8 | BDF4 | exact | 61 | 60 | 6.29e-07 | 6.64e-07 | 2002 | 1988 | 0.119 | 0.328 | 62 | 0.117 |
| 16 | ARK3 | exact | 69 | 68 | 1.07e-07 | 1.11e-07 | 1363 | 1343 | 0.37 | 0.788 | 69 | 0.37 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 6850 | 6775 | 0.0737 | 0.132 | 72 | 0.0729 |
| 16 | SDIRK3 | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 5480 | 5410 | 0.0921 | 0.158 | 72 | 0.0911 |
| 16 | SSPRK3 | exact | 4270 | 4269 | 5.54e-08 | 1.69e-07 | 1.319e+04 | 1.318e+04 | 0.0383 | 0.174 | 4270 | 0.0383 |
| 16 | ETDRK4 | exact | 13 | 12 | 8.9e-08 | 1.1e-07 | 1.107e+04 | 1.053e+04 | 0.0456 | 0.093 | 11 | 0.0506 |
| 16 | EXPRB43 | exact | 13 | 12 | 9.03e-08 | 1.14e-07 | 9852 | 9405 | 0.0512 | 0.116 | 13 | 0.0512 |
| 16 | ROS3P | exact | 102 | 101 | 1.07e-07 | 1.1e-07 | 2474 | 2449 | 0.204 | 0.351 | 96 | 0.217 |
| 16 | BDF4 | exact | 103 | 102 | 1.08e-07 | 1.12e-07 | 3031 | 3018 | 0.167 | 0.318 | 104 | 0.165 |
| 32 | ARK3 | exact | 136 | 135 | 1.5e-08 | 1.53e-08 | 2706 | 2686 | 0.379 | 0.755 | 137 | 0.376 |
| 32 | ARK3-NI | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 1.197e+04 | 1.19e+04 | 0.0856 | 0.134 | 143 | 0.084 |
| 32 | SDIRK3 | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 9884 | 9831 | 0.104 | 0.149 | 143 | 0.102 |
| 32 | SSPRK3 | exact | 4272 | 4271 | 8.62e-10 | 2.37e-07 | 1.319e+04 | 1.319e+04 | 0.0777 | 0.296 | 4272 | 0.0777 |
| 32 | ETDRK4 | exact | 25 | 24 | 1.49e-08 | 1.68e-08 | 1.619e+04 | 1.587e+04 | 0.0633 | 0.117 | 23 | 0.0657 |
| 32 | EXPRB43 | exact | 24 | 23 | 1.51e-08 | 1.71e-08 | 1.465e+04 | 1.446e+04 | 0.0699 | 0.144 | 23 | 0.0709 |
| 32 | ROS3P | exact | 198 | 197 | 1.52e-08 | 1.54e-08 | 4825 | 4800 | 0.212 | 0.306 | 188 | 0.224 |
| 32 | BDF4 | exact | 180 | 179 | 1.5e-08 | 1.54e-08 | 4835 | 4818 | 0.212 | 0.334 | 181 | 0.211 |
| 64 | ARK3 | exact | 293 | 292 | 1.57e-09 | 1.59e-09 | 5854 | 5834 | 0.348 | 0.568 | 299 | 0.341 |
| 64 | ARK3-NI | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 2.406e+04 | 2.399e+04 | 0.0846 | 0.111 | 313 | 0.082 |
| 64 | SDIRK3 | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 1.857e+04 | 1.852e+04 | 0.11 | 0.128 | 313 | 0.107 |
| 64 | SSPRK3 | exact nm | 4272 | 4271 | 8.62e-10 | 2.37e-07 | 1.319e+04 | 1.319e+04 | 0.154 | 0.473 | 4272 | 0.154 |
| 64 | ETDRK4 | exact | 52 | 51 | 1.55e-09 | 1.65e-09 | 2.429e+04 | 2.413e+04 | 0.0838 | 0.129 | 50 | 0.0859 |
| 64 | EXPRB43 | exact | 50 | 49 | 1.53e-09 | 1.63e-09 | 2.16e+04 | 2.121e+04 | 0.0942 | 0.165 | 47 | 0.0977 |
| 64 | ROS3P | exact | 426 | 425 | 1.57e-09 | 1.58e-09 | 1.041e+04 | 1.038e+04 | 0.195 | 0.23 | 407 | 0.205 |
| 64 | BDF4 | exact | 332 | 331 | 1.57e-09 | 1.59e-09 | 8526 | 8500 | 0.239 | 0.3 | 335 | 0.237 |
| 128 | ARK3 | exact | 702 | 701 | 1.18e-10 | 1.18e-10 | 1.405e+04 | 1.403e+04 | 0.289 | 0.443 | 719 | 0.282 |
| 128 | ARK3-NI | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 5.589e+04 | 5.583e+04 | 0.0726 | 0.0923 | 752 | 0.0701 |
| 128 | SDIRK3 | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 4.136e+04 | 4.13e+04 | 0.098 | 0.106 | 752 | 0.0948 |
| 128 | SSPRK3 | exact | 4291 | 4290 | 1.4e-11 | 5.63e-10 | 1.325e+04 | 1.325e+04 | 0.306 | 0.853 | 4291 | 0.306 |
| 128 | ETDRK4 | exact | 111 | 110 | 1.15e-10 | 1.18e-10 | 3.983e+04 | 3.95e+04 | 0.102 | 0.149 | 107 | 0.105 |
| 128 | EXPRB43 | exact | 106 | 105 | 1.16e-10 | 1.2e-10 | 3.423e+04 | 3.391e+04 | 0.118 | 0.198 | 102 | 0.122 |
| 128 | ROS3P | exact | 1015 | 1014 | 1.18e-10 | 1.18e-10 | 2.483e+04 | 2.481e+04 | 0.163 | 0.181 | 978 | 0.169 |
| 128 | BDF4 | exact | 655 | 654 | 1.18e-10 | 1.18e-10 | 1.64e+04 | 1.638e+04 | 0.247 | 0.293 | 660 | 0.246 |
| 256 | ARK3 | exact | 1838 | 1837 | 6.65e-12 | 6.66e-12 | 3.683e+04 | 3.681e+04 | 0.22 | 0.327 | 1873 | 0.216 |
| 256 | ARK3-NI | exact | 1903 | 1902 | 6.66e-12 | 6.67e-12 | 1.4594e+05 | 1.4586e+05 | 0.0555 | 0.0676 | 1960 | 0.0539 |
| 256 | SDIRK3 | exact | 1903 | 1902 | 6.66e-12 | 6.67e-12 | 1.0517e+05 | 1.0513e+05 | 0.077 | 0.0807 | 1960 | 0.0748 |
| 256 | SSPRK3 | exact nm | 4302 | 4301 | 1.15e-12 | 2.32e-11 | 1.328e+04 | 1.328e+04 | 0.609 | 1.68 | 4300 | 0.61 |
| 256 | ETDRK4 | exact | 241 | 240 | 6.56e-12 | 6.67e-12 | 7.416e+04 | 7.376e+04 | 0.109 | 0.159 | 233 | 0.111 |
| 256 | EXPRB43 | exact | 231 | 230 | 6.6e-12 | 6.71e-12 | 6.396e+04 | 6.376e+04 | 0.127 | 0.208 | 224 | 0.13 |
| 256 | ROS3P | exact | 2652 | 2651 | 6.65e-12 | 6.66e-12 | 6.493e+04 | 6.49e+04 | 0.125 | 0.134 | 2545 | 0.13 |
| 256 | BDF4 | exact | 1367 | 1366 | 6.66e-12 | 6.68e-12 | 3.342e+04 | 3.34e+04 | 0.242 | 0.277 | 1370 | 0.242 |

### Hot spot spreading by nonlinear conduction, n = 1, M = 1024
Final time T = 0.1. h_RK3 = 5.739e-06. File `test_group_1__hotspot__A_3p2__width_0p45__kappa0_1p1__n_exp_1__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.025 | 4.36e+03 | 1.28e-05 | 1.86e-05 | 54.49 | 355.7 | 410.2 | 75% / 87% **flag** | 38 / 4 | 33 / 5 | 0 | 2 | 0.00313 | 0.857 | ok |
| 8 | 0.0125 | 2.18e+03 | 6.46e-07 | 1e-06 | 253.1 | 340 | 593.1 | 38% / 57% **flag** | 47 / 16 | 44 / 21 | 0 | 2 | 0.00238 | 1.08 | ok |
| 16 | 0.00625 | 1.09e+03 | 1.09e-07 | 1.69e-07 | 538.8 | 330.2 | 869 | 19% / 38% | 62 / 33 | 66 / 46 | 0 | 1.46 | 0.00217 | 1.61 | ok |
| 32 | 0.00313 | 545 | 1.53e-08 | 2.31e-08 | 1094 | 324.3 | 1418 | 9.4% / 23% | 94 / 66 | 113 / 95 | 0 | 1.24 | 0.00161 | 2.74 | ok |
| 64 | 0.00156 | 272 | 1.58e-09 | 2.35e-09 | 2173 | 324.3 | 2497 | 4.7% / 13% | 158 / 130 | 209 / 191 | 0 | 1.11 | 0.000982 | 5.11 | ok |
| 128 | 0.000781 | 136 | 1.18e-10 | 1.75e-10 | 4331 | 290.3 | 4621 | 2.3% / 6.3% | 284 / 258 | 399 / 383 | 0 | 1.06 | 0.000522 | 9.71 | ok |
| 256 | 0.000391 | 68.1 | 6.72e-12 | 1.02e-11 | 8647 | 273.4 | 8920 | 1.2% / 3.1% | 539 / 514 | 782 / 767 | 0 | 1.03 | 0.000268 | 19.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 26 | 25 | 7.19e-06 | 1.97e-05 | 519.4 | 498.6 | 0.105 | 6.63 | 27 | 0.101 |
| 4 | ARK3-NI | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1401 | 1286 | 0.0389 | 1.59 | 13 | 0.0389 |
| 4 | SDIRK3 | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1319 | 1236 | 0.0413 | 1.77 | 13 | 0.0413 |
| 4 | SSPRK3 | exact | 18136 | 18135 | 1.01e-05 | 1.6e-05 | 5.576e+04 | 5.576e+04 | 0.000977 | 0.174 | 18136 | 0.000977 |
| 4 | ETDRK4 | ladder floor | 4 | – | 2.96e-06 | – | 3062 | – | ≥ 0.0178 | ≥ 0.566 | 4 | ≥ 0.0178 |
| 4 | EXPRB43 | ladder floor | 4 | – | 4.23e-06 | – | 2526 | – | ≥ 0.0216 | ≥ 0.742 | 4 | ≥ 0.0216 |
| 4 | ROS3P | exact | 20 | 19 | 1.13e-05 | 1.31e-05 | 465.6 | 441.1 | 0.117 | 5.32 | 19 | 0.124 |
| 4 | BDF4 | exact | 24 | 23 | 1.2e-05 | 1.37e-05 | 866.9 | 829.5 | 0.0629 | 3.96 | 26 | 0.0581 |
| 8 | ARK3 | exact | 37 | 36 | 6.3e-07 | 6.8e-07 | 747.9 | 727.1 | 0.338 | 6.1 | 37 | 0.338 |
| 8 | ARK3-NI | exact | 38 | 37 | 6.24e-07 | 6.72e-07 | 3905 | 3805 | 0.0648 | 1.06 | 38 | 0.0648 |
| 8 | SDIRK3 | exact | 38 | 37 | 6.24e-07 | 6.72e-07 | 2950 | 2888 | 0.0858 | 1.21 | 38 | 0.0858 |
| 8 | SSPRK3 | exact nm | 18207 | 18206 | 2.86e-07 | 6.95e-07 | 5.598e+04 | 5.597e+04 | 0.00452 | 0.224 | 18205 | 0.00452 |
| 8 | ETDRK4 | exact | 7 | 6 | 4.67e-07 | 7.44e-07 | 5315 | 4697 | 0.0476 | 0.576 | 7 | 0.0476 |
| 8 | EXPRB43 | exact | 7 | 6 | 6.2e-07 | 1.04e-06 | 4411 | 3727 | 0.0574 | 0.789 | 7 | 0.0574 |
| 8 | ROS3P | exact | 55 | 54 | 6.43e-07 | 6.78e-07 | 1323 | 1299 | 0.191 | 2.99 | 53 | 0.199 |
| 8 | BDF4 | exact | 61 | 60 | 6.3e-07 | 6.65e-07 | 1866 | 1842 | 0.136 | 2.34 | 62 | 0.134 |
| 16 | ARK3 | exact | 69 | 68 | 1.07e-07 | 1.11e-07 | 1413 | 1392 | 0.381 | 5.37 | 69 | 0.381 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 7064 | 6982 | 0.0763 | 0.947 | 72 | 0.0754 |
| 16 | SDIRK3 | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 4957 | 4887 | 0.109 | 1.14 | 72 | 0.107 |
| 16 | SSPRK3 | exact | 18208 | 18207 | 4.21e-08 | 2.86e-07 | 5.598e+04 | 5.598e+04 | 0.00962 | 0.335 | 18208 | 0.00962 |
| 16 | ETDRK4 | exact | 13 | 12 | 8.91e-08 | 1.1e-07 | 9017 | 8461 | 0.0598 | 0.686 | 11 | 0.0674 |
| 16 | EXPRB43 | exact | 13 | 12 | 9.03e-08 | 1.14e-07 | 8014 | 7514 | 0.0672 | 0.867 | 13 | 0.0672 |
| 16 | ROS3P | exact | 102 | 101 | 1.07e-07 | 1.1e-07 | 2475 | 2451 | 0.218 | 2.48 | 96 | 0.231 |
| 16 | BDF4 | exact | 103 | 102 | 1.08e-07 | 1.12e-07 | 2865 | 2840 | 0.188 | 2.3 | 104 | 0.187 |
| 32 | ARK3 | exact | 136 | 135 | 1.5e-08 | 1.53e-08 | 2805 | 2784 | 0.39 | 4.96 | 137 | 0.387 |
| 32 | ARK3-NI | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 1.248e+04 | 1.241e+04 | 0.0877 | 0.956 | 143 | 0.086 |
| 32 | SDIRK3 | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 9039 | 8994 | 0.121 | 1.1 | 143 | 0.119 |
| 32 | SSPRK3 | exact | 18233 | 18232 | 2.96e-10 | 2.87e-08 | 5.606e+04 | 5.605e+04 | 0.0195 | 0.568 | 18233 | 0.0195 |
| 32 | ETDRK4 | exact | 25 | 24 | 1.49e-08 | 1.68e-08 | 1.355e+04 | 1.327e+04 | 0.0808 | 0.865 | 23 | 0.0833 |
| 32 | EXPRB43 | exact | 24 | 23 | 1.51e-08 | 1.71e-08 | 1.247e+04 | 1.21e+04 | 0.0877 | 1.07 | 23 | 0.0905 |
| 32 | ROS3P | exact | 198 | 197 | 1.52e-08 | 1.54e-08 | 4828 | 4803 | 0.227 | 2.22 | 188 | 0.239 |
| 32 | BDF4 | exact | 180 | 179 | 1.51e-08 | 1.54e-08 | 4629 | 4607 | 0.236 | 2.45 | 181 | 0.236 |
| 64 | ARK3 | exact | 293 | 292 | 1.57e-09 | 1.59e-09 | 6066 | 6045 | 0.358 | 4.43 | 299 | 0.351 |
| 64 | ARK3-NI | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 2.525e+04 | 2.518e+04 | 0.0861 | 0.914 | 312 | 0.0837 |
| 64 | SDIRK3 | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 1.722e+04 | 1.717e+04 | 0.126 | 1.1 | 312 | 0.123 |
| 64 | SSPRK3 | exact | 18233 | 18232 | 2.96e-10 | 2.87e-08 | 5.606e+04 | 5.605e+04 | 0.0388 | 1.06 | 18233 | 0.0388 |
| 64 | ETDRK4 | exact | 52 | 51 | 1.55e-09 | 1.66e-09 | 2.05e+04 | 2.016e+04 | 0.106 | 1.12 | 50 | 0.108 |
| 64 | EXPRB43 | exact | 50 | 49 | 1.53e-09 | 1.63e-09 | 1.816e+04 | 1.79e+04 | 0.12 | 1.42 | 47 | 0.124 |
| 64 | ROS3P | exact | 426 | 425 | 1.57e-09 | 1.58e-09 | 1.041e+04 | 1.039e+04 | 0.209 | 1.93 | 407 | 0.218 |
| 64 | BDF4 | exact | 332 | 331 | 1.57e-09 | 1.59e-09 | 8220 | 8195 | 0.264 | 2.55 | 335 | 0.262 |
| 128 | ARK3 | exact | 702 | 701 | 1.18e-10 | 1.18e-10 | 1.456e+04 | 1.454e+04 | 0.297 | 3.55 | 719 | 0.29 |
| 128 | ARK3-NI | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 5.884e+04 | 5.876e+04 | 0.0736 | 0.757 | 752 | 0.0711 |
| 128 | SDIRK3 | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 3.863e+04 | 3.858e+04 | 0.112 | 0.945 | 752 | 0.108 |
| 128 | SSPRK3 | exact | 18268 | 18267 | 5e-12 | 5.35e-10 | 5.616e+04 | 5.616e+04 | 0.0771 | 1.95 | 18268 | 0.0771 |
| 128 | ETDRK4 | exact | 111 | 110 | 1.15e-10 | 1.19e-10 | 3.542e+04 | 3.53e+04 | 0.122 | 1.25 | 107 | 0.126 |
| 128 | EXPRB43 | exact | 106 | 105 | 1.16e-10 | 1.2e-10 | 3.004e+04 | 2.979e+04 | 0.144 | 1.64 | 102 | 0.149 |
| 128 | ROS3P | exact | 1014 | 1013 | 1.18e-10 | 1.18e-10 | 2.482e+04 | 2.48e+04 | 0.174 | 1.54 | 977 | 0.181 |
| 128 | BDF4 | exact | 655 | 654 | 1.18e-10 | 1.18e-10 | 1.581e+04 | 1.578e+04 | 0.274 | 2.5 | 660 | 0.272 |
| 256 | ARK3 | exact | 1832 | 1831 | 6.72e-12 | 6.73e-12 | 3.804e+04 | 3.802e+04 | 0.227 | 2.67 | 1864 | 0.223 |
| 256 | ARK3-NI | exact | 1898 | 1897 | 6.71e-12 | 6.72e-12 | 1.5325e+05 | 1.5317e+05 | 0.0564 | 0.574 | 1951 | 0.0549 |
| 256 | SDIRK3 | exact | 1898 | 1897 | 6.71e-12 | 6.72e-12 | 9.88e+04 | 9.876e+04 | 0.0875 | 0.676 | 1951 | 0.0852 |
| 256 | SSPRK3 | exact nm | 18268 | 18267 | 5e-12 | 5.35e-10 | 5.616e+04 | 5.616e+04 | 0.154 | 3.84 | 18268 | 0.154 |
| 256 | ETDRK4 | exact | 240 | 239 | 6.68e-12 | 6.78e-12 | 7.106e+04 | 7.073e+04 | 0.122 | 1.25 | 232 | 0.126 |
| 256 | EXPRB43 | exact | 231 | 230 | 6.61e-12 | 6.72e-12 | 6.262e+04 | 6.244e+04 | 0.138 | 1.61 | 223 | 0.144 |
| 256 | ROS3P | exact | 2644 | 2643 | 6.72e-12 | 6.72e-12 | 6.477e+04 | 6.474e+04 | 0.134 | 1.17 | 2533 | 0.139 |
| 256 | BDF4 | exact | 1365 | 1364 | 6.71e-12 | 6.73e-12 | 3.268e+04 | 3.266e+04 | 0.265 | 2.37 | 1366 | 0.264 |

### Hot spot spreading by nonlinear conduction, n = 1, M = 2048
Final time T = 0.1. h_RK3 = 1.371e-06. File `test_group_1__hotspot__A_3p2__width_0p45__kappa0_1p1__n_exp_1__M2048.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.025 | 1.82e+04 | 1.28e-05 | 1.86e-05 | 52.99 | 339.9 | 392.9 | 75% / 87% **flag** | 38 / 4 | 33 / 5 | 0 | 2 | 0.00313 | 0.942 | ok |
| 8 | 0.0125 | 9.12e+03 | 6.46e-07 | 1e-06 | 246 | 325.8 | 571.9 | 38% / 57% **flag** | 47 / 16 | 44 / 21 | 0 | 2 | 0.00238 | 1.13 | ok |
| 16 | 0.00625 | 4.56e+03 | 1.09e-07 | 1.69e-07 | 523.1 | 317 | 840.2 | 19% / 38% | 62 / 33 | 66 / 46 | 0 | 1.46 | 0.00217 | 1.73 | ok |
| 32 | 0.00313 | 2.28e+03 | 1.53e-08 | 2.31e-08 | 1062 | 311.8 | 1374 | 9.4% / 23% | 94 / 66 | 113 / 95 | 0 | 1.24 | 0.00161 | 2.93 | ok |
| 64 | 0.00156 | 1.14e+03 | 1.58e-09 | 2.35e-09 | 2108 | 311.8 | 2420 | 4.7% / 13% | 158 / 130 | 209 / 191 | 0 | 1.11 | 0.000982 | 5.38 | ok |
| 128 | 0.000781 | 570 | 1.18e-10 | 1.74e-10 | 4200 | 279.2 | 4479 | 2.3% / 6.2% | 284 / 258 | 399 / 383 | 0 | 1.06 | 0.000523 | 10.3 | ok |
| 256 | 0.000391 | 285 | 6.32e-12 | 9.36e-12 | 8385 | 262.8 | 8648 | 1.2% / 3% | 539 / 514 | 782 / 767 | 0 | 1.03 | 0.000268 | 19.9 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact (N*−1 unstable) | 83 | 82 | 6.45e-08 | – | 1634 | 1295 | 0.0324 | 1.87 | 83 | 0.0324 |
| 4 | ARK3-NI | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1362 | 1250 | 0.0389 | 1.48 | 13 | 0.0389 |
| 4 | SDIRK3 | exact | 13 | 12 | 1.21e-05 | 1.51e-05 | 1282 | 1187 | 0.0413 | 1.48 | 13 | 0.0413 |
| 4 | SSPRK3 | exact nm | 74930 | 74929 | 1.27e-05 | 1.42e-05 | 2.2920e+05 | 2.2920e+05 | 0.000231 | 0.0379 | 74928 | 0.000231 |
| 4 | ETDRK4 | ladder floor | 4 | – | 2.96e-06 | – | 2041 | – | ≥ 0.026 | ≥ 0.464 | 4 | ≥ 0.026 |
| 4 | EXPRB43 | ladder floor | 4 | – | 4.23e-06 | – | 1607 | – | ≥ 0.033 | ≥ 0.621 | 4 | ≥ 0.033 |
| 4 | ROS3P | exact | 20 | 19 | 1.13e-05 | 1.31e-05 | 460.4 | 436.1 | 0.115 | 3.71 | 19 | 0.122 |
| 4 | BDF4 | exact | 24 | 23 | 1.2e-05 | 1.37e-05 | 839.9 | 803.7 | 0.0631 | 2.81 | 26 | 0.0582 |
| 8 | ARK3 | exact (N*−1 unstable) | 83 | 82 | 6.45e-08 | – | 1634 | 1295 | 0.151 | 2.24 | 83 | 0.151 |
| 8 | ARK3-NI | exact | 38 | 37 | 6.24e-07 | 6.72e-07 | 3807 | 3709 | 0.0646 | 0.796 | 38 | 0.0646 |
| 8 | SDIRK3 | exact | 38 | 37 | 6.24e-07 | 6.72e-07 | 2857 | 2795 | 0.0861 | 0.897 | 38 | 0.0861 |
| 8 | SSPRK3 | exact | 75355 | 75354 | 3.34e-08 | 1.08e-06 | 2.3050e+05 | 2.3050e+05 | 0.00107 | 0.0453 | 75355 | 0.00107 |
| 8 | ETDRK4 | exact | 7 | 6 | 4.67e-07 | 7.44e-07 | 3477 | 3094 | 0.0708 | 0.46 | 7 | 0.0708 |
| 8 | EXPRB43 | exact | 7 | 6 | 6.21e-07 | 1.04e-06 | 2755 | 2341 | 0.0893 | 0.63 | 7 | 0.0893 |
| 8 | ROS3P | exact | 55 | 54 | 6.43e-07 | 6.78e-07 | 1308 | 1284 | 0.188 | 1.81 | 53 | 0.195 |
| 8 | BDF4 | exact | 61 | 60 | 6.3e-07 | 6.65e-07 | 1821 | 1798 | 0.135 | 1.54 | 62 | 0.133 |
| 16 | ARK3 | exact (N*−1 unstable) | 83 | 82 | 6.45e-08 | – | 1634 | 1295 | 0.32 | 3.43 | 83 | 0.32 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 6884 | 6810 | 0.076 | 0.722 | 72 | 0.0751 |
| 16 | SDIRK3 | exact | 71 | 70 | 1.06e-07 | 1.11e-07 | 4811 | 4749 | 0.109 | 0.94 | 72 | 0.107 |
| 16 | SSPRK3 | exact nm | 75355 | 75354 | 3.34e-08 | 1.08e-06 | 2.3050e+05 | 2.3050e+05 | 0.00227 | 0.0694 | 75355 | 0.00227 |
| 16 | ETDRK4 | exact | 13 | 12 | 8.91e-08 | 1.1e-07 | 6006 | 5625 | 0.0871 | 0.526 | 11 | 0.0982 |
| 16 | EXPRB43 | exact | 13 | 12 | 9.04e-08 | 1.14e-07 | 5093 | 4813 | 0.103 | 0.688 | 13 | 0.103 |
| 16 | ROS3P | exact | 102 | 101 | 1.07e-07 | 1.1e-07 | 2447 | 2423 | 0.214 | 1.6 | 96 | 0.227 |
| 16 | BDF4 | exact | 103 | 102 | 1.08e-07 | 1.12e-07 | 2795 | 2768 | 0.187 | 1.56 | 104 | 0.186 |
| 32 | ARK3 | exact | 136 | 135 | 1.5e-08 | 1.53e-08 | 2690 | 2670 | 0.395 | 3.64 | 137 | 0.392 |
| 32 | ARK3-NI | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 1.219e+04 | 1.212e+04 | 0.0871 | 0.729 | 143 | 0.0854 |
| 32 | SDIRK3 | exact | 140 | 139 | 1.5e-08 | 1.53e-08 | 8841 | 8788 | 0.12 | 0.898 | 143 | 0.118 |
| 32 | SSPRK3 | exact | 75411 | 75410 | 8.11e-09 | 1.56e-07 | 2.3068e+05 | 2.3067e+05 | 0.0046 | 0.116 | 75411 | 0.0046 |
| 32 | ETDRK4 | exact | 25 | 24 | 1.49e-08 | 1.68e-08 | 9142 | 8967 | 0.116 | 0.646 | 23 | 0.121 |
| 32 | EXPRB43 | exact | 24 | 23 | 1.51e-08 | 1.71e-08 | 8051 | 7810 | 0.132 | 0.832 | 23 | 0.136 |
| 32 | ROS3P | exact | 198 | 197 | 1.52e-08 | 1.54e-08 | 4773 | 4749 | 0.222 | 1.44 | 188 | 0.234 |
| 32 | BDF4 | exact | 180 | 179 | 1.51e-08 | 1.54e-08 | 4526 | 4502 | 0.235 | 1.64 | 181 | 0.233 |
| 64 | ARK3 | exact | 293 | 292 | 1.57e-09 | 1.59e-09 | 5819 | 5799 | 0.362 | 3.13 | 299 | 0.355 |
| 64 | ARK3-NI | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 2.47e+04 | 2.462e+04 | 0.0853 | 0.681 | 312 | 0.083 |
| 64 | SDIRK3 | exact | 303 | 302 | 1.57e-09 | 1.58e-09 | 1.683e+04 | 1.678e+04 | 0.125 | 0.89 | 312 | 0.122 |
| 64 | SSPRK3 | exact | 75425 | 75424 | 1.56e-09 | 3.29e-08 | 2.3072e+05 | 2.3072e+05 | 0.00914 | 0.216 | 75425 | 0.00914 |
| 64 | ETDRK4 | exact | 52 | 51 | 1.56e-09 | 1.66e-09 | 1.423e+04 | 1.407e+04 | 0.148 | 0.821 | 50 | 0.152 |
| 64 | EXPRB43 | exact | 50 | 49 | 1.53e-09 | 1.63e-09 | 1.23e+04 | 1.214e+04 | 0.171 | 1.06 | 47 | 0.177 |
| 64 | ROS3P | exact | 426 | 425 | 1.57e-09 | 1.58e-09 | 1.03e+04 | 1.027e+04 | 0.205 | 1.18 | 407 | 0.214 |
| 64 | BDF4 | exact | 332 | 331 | 1.57e-09 | 1.59e-09 | 8058 | 8033 | 0.262 | 1.92 | 335 | 0.259 |
| 128 | ARK3 | exact | 702 | 701 | 1.18e-10 | 1.18e-10 | 1.397e+04 | 1.395e+04 | 0.301 | 2.53 | 720 | 0.293 |
| 128 | ARK3-NI | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 5.756e+04 | 5.748e+04 | 0.073 | 0.569 | 753 | 0.0704 |
| 128 | SDIRK3 | exact | 726 | 725 | 1.18e-10 | 1.18e-10 | 3.779e+04 | 3.774e+04 | 0.111 | 0.777 | 753 | 0.107 |
| 128 | SSPRK3 | exact nm | 75500 | 75499 | 1.51e-11 | 2.87e-10 | 2.3095e+05 | 2.3095e+05 | 0.0182 | 0.427 | 75498 | 0.0182 |
| 128 | ETDRK4 | exact | 111 | 110 | 1.15e-10 | 1.19e-10 | 2.467e+04 | 2.453e+04 | 0.17 | 0.931 | 107 | 0.175 |
| 128 | EXPRB43 | exact | 106 | 105 | 1.16e-10 | 1.2e-10 | 2.121e+04 | 2.108e+04 | 0.198 | 1.19 | 102 | 0.204 |
| 128 | ROS3P | exact | 1015 | 1014 | 1.18e-10 | 1.18e-10 | 2.457e+04 | 2.454e+04 | 0.171 | 1 | 979 | 0.177 |
| 128 | BDF4 | exact | 655 | 654 | 1.18e-10 | 1.18e-10 | 1.548e+04 | 1.545e+04 | 0.271 | 1.9 | 660 | 0.269 |
| 256 | ARK3 | exact | 1870 | 1869 | 6.32e-12 | 6.33e-12 | 3.724e+04 | 3.722e+04 | 0.225 | 1.67 | 1917 | 0.22 |
| 256 | ARK3-NI | exact | 1937 | 1936 | 6.32e-12 | 6.32e-12 | 1.5302e+05 | 1.5294e+05 | 0.0548 | 0.394 | 2006 | 0.0529 |
| 256 | SDIRK3 | exact | 1937 | 1936 | 6.31e-12 | 6.32e-12 | 9.867e+04 | 9.862e+04 | 0.085 | 0.53 | 2006 | 0.0821 |
| 256 | SSPRK3 | exact nm | 75568 | 75567 | 2.75e-12 | 7.74e-12 | 2.3116e+05 | 2.3115e+05 | 0.0363 | 0.807 | 75562 | 0.0363 |
| 256 | ETDRK4 | exact | 244 | 243 | 6.27e-12 | 6.37e-12 | 5.336e+04 | 5.316e+04 | 0.157 | 0.856 | 238 | 0.162 |
| 256 | EXPRB43 | exact | 234 | 233 | 6.3e-12 | 6.4e-12 | 4.715e+04 | 4.69e+04 | 0.178 | 1.08 | 228 | 0.183 |
| 256 | ROS3P | exact | 2698 | 2697 | 6.32e-12 | 6.33e-12 | 6.535e+04 | 6.532e+04 | 0.128 | 0.758 | 2605 | 0.133 |
| 256 | BDF4 | exact | 1386 | 1385 | 6.32e-12 | 6.34e-12 | 3.25e+04 | 3.248e+04 | 0.258 | 1.71 | 1395 | 0.256 |

### Viscous Burgers, decaying sine wave, M = 256
Final time T = 1. h_RK3 = 0.002315. File `test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: BDF4.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 108 | 2.27e-06 | 7.7e-06 | 853.8 | 2002 | 2856 | 75% / 70% **flag** | 684 / 203 | 659 / 199 | 1 | 195 | – | 0.947 | rejected_regime |
| 8 | 0.125 | 54 | 2.26e-06 | 7.69e-06 | 2083 | 668.6 | 2752 | 38% / 24% **flag** | 672 / 508 | 645 / 498 | 5 | 97.6 | 0.921 | 1 | rejected_regime |
| 16 | 0.0625 | 27 | 1.83e-06 | 6.51e-06 | 2772 | 181 | 2953 | 19% / 6.1% | 658 / 608 | 636 / 608 | 13 | 44.8 | 0.836 | 1.02 | rejected_regime |
| 32 | 0.0312 | 13.5 | 1.54e-06 | 5.39e-06 | 5275 | 137.1 | 5412 | 9.4% / 2.5% | 797 / 771 | 816 / 800 | 0 | 25.6 | 0.787 | 2.18 | ok |
| 64 | 0.0156 | 6.75 | 5.14e-08 | 1.84e-07 | 2380 | 129.7 | 2509 | 4.7% / 5.2% | 367 / 342 | 418 / 403 | 0 | 4.59 | 0.197 | 0.973 | ok |
| 128 | 0.00781 | 3.38 | 1.39e-09 | 4.96e-09 | 2952 | 122.3 | 3075 | 2.3% / 4% | 442 / 418 | 557 / 543 | 0 | 2.34 | 0.0711 | 1.21 | ok |
| 256 | 0.00391 | 1.69 | 8.73e-10 | 2.75e-09 | 3668 | 85.27 | 3753 | 1.2% / 2.3% | 526 / 507 | 769 / 760 | 0 | 1 | – | 1.5 | ok |
| 512 | 0.00195 | 0.844 | 2.84e-11 | 8.12e-11 | 7375 | 85.27 | 7461 | 0.59% / 1.1% | 1038 / 1019 | 1537 / 1528 | 0 | 1 | – | 3.01 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 813.7 | 803.2 | 1.05 | 3.77 | 81 | 1.02 |
| 4 (rung rejected) | ARK3-NI | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 2426 | 2395 | 0.352 | 1.13 | 81 | 0.343 |
| 4 (rung rejected) | SDIRK3 | exact | 101 | 100 | 2.26e-06 | 2.33e-06 | 9989 | 9931 | 0.0855 | 0.256 | 95 | 0.0893 |
| 4 (rung rejected) | SSPRK3 | exact | 436 | 435 | 7.02e-08 | 1.17e-05 | 1323 | 1320 | 0.645 | 4.05 | 436 | 0.645 |
| 4 (rung rejected) | ETDRK4 | exact | 51 | 50 | 2.19e-06 | 2.37e-06 | 7948 | 7835 | 0.107 | 0.466 | 52 | 0.106 |
| 4 (rung rejected) | EXPRB43 | exact | 24 | 23 | 2.07e-06 | 2.46e-06 | 6821 | 6869 | 0.125 | 0.62 | 25 | 0.126 |
| 4 (rung rejected) | ROS3P | exact | 158 | 157 | 2.26e-06 | 2.3e-06 | 6029 | 6008 | 0.142 | 0.484 | 149 | 0.146 |
| 4 (rung rejected) | BDF4 | exact | 103 | 102 | 2.25e-06 | 2.34e-06 | 4444 | 4461 | 0.192 | 0.69 | 104 | 0.192 |
| 8 (rung rejected) | ARK3 | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 813.7 | 803.2 | 2.56 | 3.99 | 81 | 2.5 |
| 8 (rung rejected) | ARK3-NI | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 2426 | 2395 | 0.859 | 1.19 | 81 | 0.837 |
| 8 (rung rejected) | SDIRK3 | exact | 101 | 100 | 2.26e-06 | 2.33e-06 | 9989 | 9931 | 0.209 | 0.271 | 95 | 0.218 |
| 8 (rung rejected) | SSPRK3 | exact | 436 | 435 | 7.02e-08 | 1.17e-05 | 1323 | 1320 | 1.57 | 4.29 | 436 | 1.57 |
| 8 (rung rejected) | ETDRK4 | exact | 51 | 50 | 2.19e-06 | 2.37e-06 | 7948 | 7835 | 0.262 | 0.494 | 52 | 0.259 |
| 8 (rung rejected) | EXPRB43 | exact | 24 | 23 | 2.07e-06 | 2.46e-06 | 6821 | 6869 | 0.305 | 0.657 | 25 | 0.306 |
| 8 (rung rejected) | ROS3P | exact | 158 | 157 | 2.26e-06 | 2.3e-06 | 6029 | 6008 | 0.346 | 0.512 | 149 | 0.357 |
| 8 (rung rejected) | BDF4 | exact | 103 | 102 | 2.25e-06 | 2.34e-06 | 4444 | 4461 | 0.469 | 0.731 | 104 | 0.47 |
| 16 (rung rejected) | ARK3 | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 876.3 | 865.8 | 3.16 | 3.8 | 85 | 3.16 |
| 16 (rung rejected) | ARK3-NI | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 2613 | 2582 | 1.06 | 1.13 | 85 | 1.06 |
| 16 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.053e+04 | 1.047e+04 | 0.263 | 0.262 | 100 | 0.279 |
| 16 (rung rejected) | SSPRK3 | exact | 436 | 435 | 7.02e-08 | 1.17e-05 | 1323 | 1320 | 2.09 | 4.35 | 436 | 2.09 |
| 16 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 8243 | 8156 | 0.336 | 0.483 | 55 | 0.332 |
| 16 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.75e-06 | 2.07e-06 | 6799 | 6821 | 0.408 | 0.669 | 26 | 0.406 |
| 16 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 6398 | 6368 | 0.433 | 0.502 | 158 | 0.46 |
| 16 (rung rejected) | BDF4 | exact | 109 | 108 | 1.8e-06 | 1.87e-06 | 4373 | 4376 | 0.634 | 0.751 | 108 | 0.633 |
| 32 | ARK3 | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 928.4 | 918 | 5.68 | 7.91 | 91 | 5.62 |
| 32 | ARK3-NI | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 2769 | 2738 | 1.91 | 2.29 | 91 | 1.88 |
| 32 | SDIRK3 | exact | 116 | 115 | 1.5e-06 | 1.54e-06 | 1.108e+04 | 1.1e+04 | 0.476 | 0.535 | 107 | 0.508 |
| 32 | SSPRK3 | exact | 436 | 435 | 7.02e-08 | 1.17e-05 | 1323 | 1320 | 3.99 | 9.31 | 436 | 3.99 |
| 32 | ETDRK4 | exact | 56 | 55 | 1.51e-06 | 1.62e-06 | 8461 | 8355 | 0.624 | 0.994 | 57 | 0.618 |
| 32 | EXPRB43 | exact | 26 | 25 | 1.49e-06 | 1.75e-06 | 6827 | 6799 | 0.773 | 1.42 | 27 | 0.76 |
| 32 | ROS3P | exact | 180 | 179 | 1.53e-06 | 1.56e-06 | 6696 | 6667 | 0.788 | 1.01 | 168 | 0.833 |
| 32 | BDF4 | exact | 114 | 113 | 1.51e-06 | 1.57e-06 | 4339 | 4340 | 1.22 | 1.62 | 114 | 1.22 |
| 64 | ARK3 | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 2806 | 2796 | 0.848 | 1.29 | 272 | 0.842 |
| 64 | ARK3-NI | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 8368 | 8337 | 0.284 | 0.353 | 272 | 0.282 |
| 64 | SDIRK3 | exact | 360 | 359 | 5.1e-08 | 5.14e-08 | 2.865e+04 | 2.857e+04 | 0.0831 | 0.0931 | 331 | 0.0899 |
| 64 | SSPRK3 | exact | 437 | 436 | 4.43e-08 | 7.02e-08 | 1326 | 1323 | 1.79 | 4.71 | 437 | 1.79 |
| 64 | ETDRK4 | exact | 131 | 130 | 4.99e-08 | 5.15e-08 | 1.535e+04 | 1.526e+04 | 0.155 | 0.248 | 132 | 0.154 |
| 64 | EXPRB43 | exact | 60 | 59 | 4.89e-08 | 5.24e-08 | 9089 | 9052 | 0.262 | 0.461 | 61 | 0.261 |
| 64 | ROS3P | exact | 563 | 562 | 5.13e-08 | 5.15e-08 | 1.676e+04 | 1.674e+04 | 0.142 | 0.179 | 522 | 0.151 |
| 64 | BDF4 | exact | 352 | 351 | 5.13e-08 | 5.15e-08 | 8004 | 7982 | 0.297 | 0.389 | 271 | 0.378 |
| 128 | ARK3 | exact | 892 | 891 | 1.39e-09 | 1.39e-09 | 9295 | 9284 | 0.318 | 0.491 | 900 | 0.315 |
| 128 | ARK3-NI | exact | 892 | 891 | 1.39e-09 | 1.39e-09 | 2.772e+04 | 2.769e+04 | 0.107 | 0.134 | 900 | 0.106 |
| 128 | SDIRK3 | exact | 1200 | 1199 | 1.38e-09 | 1.39e-09 | 6.9e+04 | 6.892e+04 | 0.0428 | 0.0543 | 1103 | 0.0462 |
| 128 | SSPRK3 | exact | 1377 | 1376 | 1.39e-09 | 1.39e-09 | 4186 | 4183 | 0.705 | 1.87 | 1301 | 0.747 |
| 128 | ETDRK4 | exact | 321 | 320 | 1.38e-09 | 1.4e-09 | 3.228e+04 | 3.22e+04 | 0.0915 | 0.149 | 326 | 0.0903 |
| 128 | EXPRB43 | exact | 145 | 144 | 1.39e-09 | 1.43e-09 | 1.561e+04 | 1.561e+04 | 0.189 | 0.335 | 148 | 0.188 |
| 128 | ROS3P | exact | 1878 | 1877 | 1.39e-09 | 1.39e-09 | 4.71e+04 | 4.707e+04 | 0.0627 | 0.0788 | 1743 | 0.0675 |
| 128 | BDF4 | exact | 11811 | 11810 | 1.39e-09 | 1.39e-09 | 1.9602e+05 | 1.9600e+05 | 0.0151 | 0.0193 | 3628 | 0.0437 |
| 256 | ARK3 | exact | 1041 | 1040 | 8.71e-10 | 8.73e-10 | 1.085e+04 | 1.084e+04 | 0.338 | 0.519 | 1095 | 0.321 |
| 256 | ARK3-NI | exact | 1041 | 1040 | 8.71e-10 | 8.73e-10 | 3.235e+04 | 3.232e+04 | 0.113 | 0.143 | 1095 | 0.108 |
| 256 | SDIRK3 | exact | 1400 | 1399 | 8.72e-10 | 8.74e-10 | 7.973e+04 | 7.967e+04 | 0.046 | 0.0594 | 1344 | 0.0478 |
| 256 | SSPRK3 | exact | 1607 | 1606 | 8.72e-10 | 8.74e-10 | 4886 | 4883 | 0.751 | 1.98 | 1584 | 0.762 |
| 256 | ETDRK4 | exact | 360 | 359 | 8.71e-10 | 8.8e-10 | 3.543e+04 | 3.536e+04 | 0.104 | 0.171 | 377 | 0.0999 |
| 256 | EXPRB43 | exact | 163 | 162 | 8.66e-10 | 8.88e-10 | 1.668e+04 | 1.659e+04 | 0.22 | 0.389 | 171 | 0.215 |
| 256 | ROS3P | exact | 2193 | 2192 | 8.72e-10 | 8.73e-10 | 5.5e+04 | 5.498e+04 | 0.0667 | 0.0854 | 2123 | 0.0689 |
| 256 | BDF4 | exact | 18783 | 18782 | 8.73e-10 | 8.73e-10 | 3.1175e+05 | 3.1174e+05 | 0.0118 | 0.0148 | 6556 | 0.0312 |
| 512 | ARK3 | exact | 3255 | 3254 | 2.83e-11 | 2.84e-11 | 3.394e+04 | 3.393e+04 | 0.217 | 0.333 | 3539 | 0.2 |
| 512 | ARK3-NI | exact | 3255 | 3254 | 2.83e-11 | 2.84e-11 | 1.0123e+05 | 1.0120e+05 | 0.0729 | 0.0915 | 3539 | 0.067 |
| 512 | SDIRK3 | exact | 4389 | 4388 | 2.84e-11 | 2.84e-11 | 2.1649e+05 | 2.1645e+05 | 0.0341 | 0.0432 | 4349 | 0.0344 |
| 512 | SSPRK3 | exact | 5036 | 5035 | 2.83e-11 | 2.84e-11 | 1.532e+04 | 1.531e+04 | 0.482 | 1.27 | 5124 | 0.473 |
| 512 | ETDRK4 | exact | 847 | 846 | 2.84e-11 | 2.85e-11 | 7.939e+04 | 7.93e+04 | 0.0929 | 0.154 | 908 | 0.0869 |
| 512 | EXPRB43 | exact | 382 | 381 | 2.84e-11 | 2.87e-11 | 2.924e+04 | 2.916e+04 | 0.252 | 0.441 | 411 | 0.239 |
| 512 | ROS3P | exact | 7760 | 7759 | 2.84e-11 | 2.84e-11 | 1.6518e+05 | 1.6516e+05 | 0.0447 | 0.0548 | 6842 | 0.0495 |
| 512 | BDF4 | not reached | – | – | – | – | – | – | – | – | – | – |

### Viscous Burgers, decaying sine wave, M = 512
Final time T = 1. h_RK3 = 0.0005981. File `test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: BDF4.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 418 | 2.26e-06 | 7.68e-06 | 819.5 | 1937 | 2756 | 75% / 70% **flag** | 616 / 181 | 591 / 177 | 1 | 173 | – | 1.07 | rejected_regime |
| 8 | 0.125 | 209 | 2.26e-06 | 7.67e-06 | 1981 | 618.6 | 2600 | 38% / 24% **flag** | 588 / 450 | 561 / 440 | 5 | 86 | 0.921 | 1.01 | rejected_regime |
| 16 | 0.0625 | 104 | 1.83e-06 | 6.48e-06 | 2633 | 232.6 | 2865 | 19% / 8.1% | 588 / 531 | 566 / 531 | 13 | 38.8 | 0.834 | 1.14 | rejected_regime |
| 32 | 0.0312 | 52.2 | 1.53e-06 | 5.33e-06 | 6050 | 185.4 | 6235 | 9.4% / 3% | 829 / 797 | 848 / 826 | 0 | 26.4 | 0.839 | 2.66 | ok |
| 64 | 0.0156 | 26.1 | 5.12e-08 | 1.84e-07 | 2627 | 139.3 | 2766 | 4.7% / 5% | 366 / 341 | 417 / 402 | 0 | 4.57 | 0.188 | 1.18 | ok |
| 128 | 0.00781 | 13.1 | 1.38e-09 | 4.97e-09 | 3270 | 131.3 | 3401 | 2.3% / 3.9% | 443 / 419 | 558 / 544 | 0 | 2.34 | 0.071 | 1.5 | ok |
| 256 | 0.00391 | 6.53 | 7.83e-10 | 2.44e-09 | 4261 | 90.86 | 4352 | 1.2% / 2.1% | 555 / 536 | 798 / 789 | 0 | 1.11 | 0.272 | 1.92 | ok |
| 512 | 0.00195 | 3.27 | 2.83e-11 | 8.03e-11 | 8127 | 90.86 | 8218 | 0.59% / 1.1% | 1038 / 1019 | 1537 / 1528 | 0 | 1 | – | 3.64 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 863.9 | 852.8 | 0.949 | 3.77 | 81 | 0.925 |
| 4 (rung rejected) | ARK3-NI | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 2718 | 2683 | 0.302 | 0.992 | 81 | 0.294 |
| 4 (rung rejected) | SDIRK3 | exact | 101 | 100 | 2.26e-06 | 2.33e-06 | 9636 | 9574 | 0.085 | 0.286 | 95 | 0.0891 |
| 4 (rung rejected) | SSPRK3 | exact | 1678 | 1677 | 6.08e-08 | 1.81e-05 | 5099 | 5096 | 0.161 | 1.22 | 1678 | 0.161 |
| 4 (rung rejected) | ETDRK4 | exact | 51 | 50 | 2.19e-06 | 2.37e-06 | 7095 | 6982 | 0.116 | 0.444 | 52 | 0.114 |
| 4 (rung rejected) | EXPRB43 | exact | 24 | 23 | 2.06e-06 | 2.46e-06 | 6705 | 6666 | 0.122 | 0.535 | 25 | 0.121 |
| 4 (rung rejected) | ROS3P | exact | 158 | 157 | 2.26e-06 | 2.3e-06 | 5940 | 5917 | 0.138 | 0.466 | 149 | 0.143 |
| 4 (rung rejected) | BDF4 | exact | 103 | 102 | 2.22e-06 | 2.31e-06 | 4231 | 4229 | 0.194 | 0.662 | 104 | 0.194 |
| 8 (rung rejected) | ARK3 | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 863.9 | 852.8 | 2.29 | 3.55 | 81 | 2.24 |
| 8 (rung rejected) | ARK3-NI | exact | 79 | 78 | 2.25e-06 | 2.34e-06 | 2718 | 2683 | 0.729 | 0.935 | 81 | 0.711 |
| 8 (rung rejected) | SDIRK3 | exact | 102 | 101 | 2.19e-06 | 2.26e-06 | 9711 | 9636 | 0.204 | 0.267 | 95 | 0.215 |
| 8 (rung rejected) | SSPRK3 | exact | 1678 | 1677 | 6.08e-08 | 1.81e-05 | 5099 | 5096 | 0.389 | 1.15 | 1678 | 0.389 |
| 8 (rung rejected) | ETDRK4 | exact | 51 | 50 | 2.19e-06 | 2.37e-06 | 7095 | 6982 | 0.279 | 0.419 | 52 | 0.276 |
| 8 (rung rejected) | EXPRB43 | exact | 24 | 23 | 2.06e-06 | 2.46e-06 | 6705 | 6666 | 0.295 | 0.504 | 25 | 0.293 |
| 8 (rung rejected) | ROS3P | exact | 158 | 157 | 2.26e-06 | 2.3e-06 | 5940 | 5917 | 0.334 | 0.439 | 149 | 0.345 |
| 8 (rung rejected) | BDF4 | exact | 103 | 102 | 2.22e-06 | 2.31e-06 | 4231 | 4229 | 0.468 | 0.624 | 104 | 0.47 |
| 16 (rung rejected) | ARK3 | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 930.4 | 919.3 | 2.83 | 3.21 | 86 | 2.8 |
| 16 (rung rejected) | ARK3-NI | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 2927 | 2892 | 0.9 | 0.991 | 86 | 0.889 |
| 16 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.02e+04 | 1.013e+04 | 0.258 | 0.288 | 101 | 0.273 |
| 16 (rung rejected) | SSPRK3 | exact | 1678 | 1677 | 6.08e-08 | 1.81e-05 | 5099 | 5096 | 0.516 | 1.3 | 1678 | 0.516 |
| 16 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 7371 | 7257 | 0.357 | 0.455 | 55 | 0.353 |
| 16 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 6752 | 6705 | 0.39 | 0.566 | 26 | 0.385 |
| 16 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 6309 | 6276 | 0.417 | 0.477 | 158 | 0.443 |
| 16 (rung rejected) | BDF4 | exact | 109 | 108 | 1.77e-06 | 1.84e-06 | 4240 | 4232 | 0.621 | 0.709 | 108 | 0.622 |
| 32 | ARK3 | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 985.7 | 974.7 | 6.14 | 8.31 | 91 | 6.07 |
| 32 | ARK3-NI | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 3101 | 3066 | 1.95 | 2.18 | 91 | 1.93 |
| 32 | SDIRK3 | exact | 116 | 115 | 1.5e-06 | 1.54e-06 | 1.074e+04 | 1.066e+04 | 0.563 | 0.64 | 107 | 0.602 |
| 32 | SSPRK3 | exact | 1678 | 1677 | 6.08e-08 | 1.81e-05 | 5099 | 5096 | 1.19 | 3.03 | 1678 | 1.19 |
| 32 | ETDRK4 | exact | 56 | 55 | 1.5e-06 | 1.62e-06 | 7551 | 7454 | 0.801 | 1.04 | 57 | 0.791 |
| 32 | EXPRB43 | exact | 26 | 25 | 1.48e-06 | 1.74e-06 | 6841 | 6752 | 0.884 | 1.32 | 27 | 0.883 |
| 32 | ROS3P | exact | 181 | 180 | 1.51e-06 | 1.53e-06 | 6638 | 6606 | 0.911 | 1.04 | 169 | 0.964 |
| 32 | BDF4 | exact | 114 | 113 | 1.48e-06 | 1.54e-06 | 4247 | 4244 | 1.42 | 1.65 | 114 | 1.42 |
| 64 | ARK3 | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 2979 | 2968 | 0.882 | 1.28 | 272 | 0.875 |
| 64 | ARK3-NI | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 9372 | 9338 | 0.28 | 0.333 | 272 | 0.278 |
| 64 | SDIRK3 | exact | 360 | 359 | 5.1e-08 | 5.14e-08 | 2.801e+04 | 2.794e+04 | 0.0938 | 0.11 | 331 | 0.102 |
| 64 | SSPRK3 | exact | 1679 | 1678 | 3.2e-09 | 6.08e-08 | 5102 | 5099 | 0.515 | 1.34 | 1679 | 0.515 |
| 64 | ETDRK4 | exact | 131 | 130 | 4.98e-08 | 5.14e-08 | 1.387e+04 | 1.378e+04 | 0.189 | 0.251 | 132 | 0.189 |
| 64 | EXPRB43 | exact | 60 | 59 | 4.89e-08 | 5.23e-08 | 8839 | 8751 | 0.297 | 0.435 | 61 | 0.294 |
| 64 | ROS3P | exact | 563 | 562 | 5.12e-08 | 5.15e-08 | 1.675e+04 | 1.673e+04 | 0.157 | 0.183 | 522 | 0.167 |
| 64 | BDF4 | exact | 272 | 271 | 5.06e-08 | 5.13e-08 | 6332 | 6310 | 0.415 | 0.488 | 265 | 0.424 |
| 128 | ARK3 | exact | 893 | 892 | 1.38e-09 | 1.39e-09 | 9879 | 9868 | 0.331 | 0.5 | 900 | 0.328 |
| 128 | ARK3-NI | exact | 893 | 892 | 1.38e-09 | 1.39e-09 | 3.108e+04 | 3.104e+04 | 0.105 | 0.13 | 900 | 0.104 |
| 128 | SDIRK3 | exact | 1200 | 1199 | 1.38e-09 | 1.39e-09 | 6.973e+04 | 6.967e+04 | 0.0469 | 0.0558 | 1103 | 0.0507 |
| 128 | SSPRK3 | exact | 1680 | 1679 | 7.65e-10 | 3.2e-09 | 5105 | 5102 | 0.641 | 1.7 | 1680 | 0.641 |
| 128 | ETDRK4 | exact | 321 | 320 | 1.38e-09 | 1.39e-09 | 2.937e+04 | 2.929e+04 | 0.111 | 0.151 | 325 | 0.11 |
| 128 | EXPRB43 | exact | 146 | 145 | 1.35e-09 | 1.38e-09 | 1.621e+04 | 1.615e+04 | 0.202 | 0.304 | 148 | 0.199 |
| 128 | ROS3P | exact | 1879 | 1878 | 1.38e-09 | 1.39e-09 | 4.76e+04 | 4.757e+04 | 0.0687 | 0.0812 | 1741 | 0.0741 |
| 128 | BDF4 | exact | 2958 | 2957 | 1.38e-09 | 1.38e-09 | 6.049e+04 | 6.047e+04 | 0.0541 | 0.0646 | 904 | 0.169 |
| 256 | ARK3 | exact | 1079 | 1078 | 7.82e-10 | 7.84e-10 | 1.194e+04 | 1.193e+04 | 0.357 | 0.523 | 1141 | 0.337 |
| 256 | ARK3-NI | exact | 1079 | 1078 | 7.82e-10 | 7.84e-10 | 3.756e+04 | 3.752e+04 | 0.113 | 0.136 | 1141 | 0.107 |
| 256 | SDIRK3 | exact | 1451 | 1450 | 7.83e-10 | 7.85e-10 | 8.378e+04 | 8.372e+04 | 0.0509 | 0.0606 | 1399 | 0.0527 |
| 256 | SSPRK3 | exact | 1680 | 1679 | 7.65e-10 | 3.2e-09 | 5105 | 5102 | 0.835 | 2.17 | 1681 | 0.834 |
| 256 | ETDRK4 | exact | 370 | 369 | 7.79e-10 | 7.88e-10 | 3.296e+04 | 3.291e+04 | 0.129 | 0.173 | 389 | 0.125 |
| 256 | EXPRB43 | exact | 168 | 167 | 7.66e-10 | 7.84e-10 | 1.807e+04 | 1.796e+04 | 0.236 | 0.352 | 176 | 0.228 |
| 256 | ROS3P | exact | 2273 | 2272 | 7.83e-10 | 7.84e-10 | 5.759e+04 | 5.756e+04 | 0.074 | 0.0858 | 2208 | 0.0762 |
| 256 | BDF4 | exact | 5233 | 5232 | 7.83e-10 | 7.83e-10 | 1.0421e+05 | 1.0421e+05 | 0.0409 | 0.0483 | 1843 | 0.111 |
| 512 | ARK3 | exact | 3259 | 3258 | 2.82e-11 | 2.83e-11 | 3.608e+04 | 3.607e+04 | 0.225 | 0.333 | 3554 | 0.207 |
| 512 | ARK3-NI | exact | 3259 | 3258 | 2.82e-11 | 2.83e-11 | 1.1351e+05 | 1.1348e+05 | 0.0716 | 0.0854 | 3554 | 0.0657 |
| 512 | SDIRK3 | exact | 4393 | 4392 | 2.83e-11 | 2.83e-11 | 2.2741e+05 | 2.2738e+05 | 0.0357 | 0.0418 | 4365 | 0.036 |
| 512 | SSPRK3 | exact | 5040 | 5039 | 2.82e-11 | 2.83e-11 | 1.532e+04 | 1.532e+04 | 0.53 | 1.38 | 5142 | 0.52 |
| 512 | ETDRK4 | exact | 848 | 847 | 2.82e-11 | 2.83e-11 | 7.117e+04 | 7.109e+04 | 0.114 | 0.134 | 912 | 0.107 |
| 512 | EXPRB43 | exact | 383 | 382 | 2.8e-11 | 2.83e-11 | 3.41e+04 | 3.402e+04 | 0.238 | 0.349 | 412 | 0.227 |
| 512 | ROS3P | exact | 7768 | 7767 | 2.82e-11 | 2.83e-11 | 1.6880e+05 | 1.6878e+05 | 0.0481 | 0.0547 | 6865 | 0.0534 |
| 512 | BDF4 | not reached | – | – | – | – | – | – | – | – | – | – |

### Viscous Burgers, decaying sine wave, M = 1024
Final time T = 1. h_RK3 = 0.000153. File `test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M1024.json`. ladder stopped at the step-count cap before meeting the smallest HERM error: BDF4.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 1.63e+03 | 2.02e-06 | 7.07e-06 | 940.6 | 2417 | 3358 | 75% / 72% **flag** | 648 / 178 | 622 / 174 | 1 | 170 | – | 4.76 | rejected_regime |
| 8 | 0.125 | 817 | 1.83e-06 | 6.49e-06 | 2260 | 1179 | 3439 | 38% / 34% **flag** | 688 / 440 | 659 / 430 | 5 | 84 | 0.921 | 4.95 | rejected_regime |
| 16 | 0.0625 | 409 | 1.83e-06 | 6.49e-06 | 3067 | 455.7 | 3523 | 19% / 13% | 638 / 531 | 616 / 531 | 13 | 38.8 | 0.834 | 4.72 | rejected_regime |
| 32 | 0.0312 | 204 | 1.53e-06 | 5.3e-06 | 7809 | 260.6 | 8070 | 9.4% / 3.2% | 898 / 851 | 913 / 878 | 2 | 28.2 | 0.817 | 6.62 | ok |
| 64 | 0.0156 | 102 | 5.13e-08 | 1.83e-07 | 3382 | 184.1 | 3566 | 4.7% / 5.2% | 393 / 362 | 444 / 423 | 0 | 4.92 | 0.209 | 6.32 | ok |
| 128 | 0.00781 | 51.1 | 1.38e-09 | 4.96e-09 | 4002 | 155.7 | 4158 | 2.3% / 3.7% | 447 / 423 | 562 / 548 | 0 | 2.38 | 0.0731 | 10.5 | ok |
| 256 | 0.00391 | 25.5 | 6.75e-10 | 2.11e-09 | 5471 | 116.9 | 5588 | 1.2% / 2.1% | 590 / 570 | 833 / 823 | 0 | 1.25 | 0.175 | 19.2 | ok |
| 512 | 0.00195 | 12.8 | 2.82e-11 | 8.04e-11 | 9836 | 107.2 | 9943 | 0.59% / 1.1% | 1038 / 1019 | 1537 / 1528 | 0 | 1 | – | 36.4 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 82 | 81 | 2e-06 | 2.08e-06 | 1017 | 1005 | 0.924 | 12.7 | 83 | 0.913 |
| 4 (rung rejected) | ARK3-NI | exact | 82 | 81 | 2e-06 | 2.08e-06 | 3367 | 3325 | 0.279 | 3.29 | 83 | 0.276 |
| 4 (rung rejected) | SDIRK3 | exact | 105 | 104 | 2.01e-06 | 2.07e-06 | 1.159e+04 | 1.152e+04 | 0.0812 | 1.05 | 98 | 0.0853 |
| 4 (rung rejected) | SSPRK3 | exact | 6543 | 6542 | 7.12e-07 | 0.000207 | 1.988e+04 | 1.988e+04 | 0.0473 | 1.23 | 6543 | 0.0473 |
| 4 (rung rejected) | ETDRK4 | exact | 53 | 52 | 1.88e-06 | 2.02e-06 | 6943 | 6826 | 0.135 | 1.56 | 53 | 0.135 |
| 4 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 6378 | 6335 | 0.147 | 1.9 | 25 | 0.147 |
| 4 (rung rejected) | ROS3P | exact | 164 | 163 | 2.02e-06 | 2.06e-06 | 7295 | 7262 | 0.129 | 1.67 | 154 | 0.135 |
| 4 (rung rejected) | BDF4 | exact | 106 | 105 | 1.97e-06 | 2.05e-06 | 5000 | 4997 | 0.188 | 2.44 | 106 | 0.188 |
| 8 (rung rejected) | ARK3 | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 1055 | 1043 | 2.14 | 12.7 | 86 | 2.12 |
| 8 (rung rejected) | ARK3-NI | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 3492 | 3450 | 0.647 | 3.32 | 86 | 0.64 |
| 8 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.189e+04 | 1.182e+04 | 0.19 | 1.06 | 101 | 0.2 |
| 8 (rung rejected) | SSPRK3 | exact | 6543 | 6542 | 7.12e-07 | 0.000207 | 1.988e+04 | 1.988e+04 | 0.114 | 1.28 | 6543 | 0.114 |
| 8 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 7026 | 6943 | 0.322 | 1.6 | 55 | 0.318 |
| 8 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 6378 | 6335 | 0.354 | 1.98 | 26 | 0.351 |
| 8 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 7520 | 7481 | 0.301 | 1.69 | 158 | 0.319 |
| 8 (rung rejected) | BDF4 | exact | 109 | 108 | 1.77e-06 | 1.83e-06 | 5018 | 5010 | 0.45 | 2.42 | 108 | 0.451 |
| 16 (rung rejected) | ARK3 | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 1055 | 1043 | 2.91 | 12.1 | 86 | 2.87 |
| 16 (rung rejected) | ARK3-NI | exact | 85 | 84 | 1.79e-06 | 1.85e-06 | 3492 | 3450 | 0.878 | 3.16 | 86 | 0.868 |
| 16 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.189e+04 | 1.182e+04 | 0.258 | 1.01 | 100 | 0.274 |
| 16 (rung rejected) | SSPRK3 | exact | 6543 | 6542 | 7.12e-07 | 0.000207 | 1.988e+04 | 1.988e+04 | 0.154 | 1.22 | 6543 | 0.154 |
| 16 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 7026 | 6943 | 0.437 | 1.53 | 54 | 0.437 |
| 16 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 6378 | 6335 | 0.481 | 1.89 | 26 | 0.476 |
| 16 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 7520 | 7481 | 0.408 | 1.61 | 158 | 0.433 |
| 16 (rung rejected) | BDF4 | exact | 108 | 107 | 1.83e-06 | 1.9e-06 | 5010 | 5000 | 0.612 | 2.4 | 108 | 0.612 |
| 32 | ARK3 | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 1118 | 1105 | 6.99 | 16.2 | 91 | 6.91 |
| 32 | ARK3-NI | exact | 90 | 89 | 1.49e-06 | 1.55e-06 | 3699 | 3658 | 2.11 | 4.2 | 91 | 2.09 |
| 32 | SDIRK3 | exact | 116 | 115 | 1.5e-06 | 1.54e-06 | 1.254e+04 | 1.244e+04 | 0.623 | 1.36 | 108 | 0.661 |
| 32 | SSPRK3 | exact | 6543 | 6542 | 7.12e-07 | 0.000207 | 1.988e+04 | 1.988e+04 | 0.393 | 1.71 | 6543 | 0.393 |
| 32 | ETDRK4 | exact | 56 | 55 | 1.5e-06 | 1.62e-06 | 7199 | 7098 | 1.08 | 1.89 | 57 | 1.07 |
| 32 | EXPRB43 | exact | 26 | 25 | 1.48e-06 | 1.74e-06 | 6444 | 6378 | 1.21 | 2.62 | 27 | 1.2 |
| 32 | ROS3P | exact | 181 | 180 | 1.51e-06 | 1.53e-06 | 7916 | 7877 | 0.986 | 2.15 | 169 | 1.04 |
| 32 | BDF4 | exact | 114 | 113 | 1.48e-06 | 1.53e-06 | 5055 | 5030 | 1.54 | 3.36 | 114 | 1.54 |
| 64 | ARK3 | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 3379 | 3366 | 1 | 5.29 | 273 | 0.99 |
| 64 | ARK3-NI | exact | 270 | 269 | 5.11e-08 | 5.17e-08 | 1.118e+04 | 1.114e+04 | 0.302 | 1.37 | 273 | 0.299 |
| 64 | SDIRK3 | exact | 360 | 359 | 5.09e-08 | 5.14e-08 | 3.301e+04 | 3.296e+04 | 0.102 | 0.493 | 331 | 0.11 |
| 64 | SSPRK3 | exact | 6544 | 6543 | 2.19e-09 | 7.12e-07 | 1.988e+04 | 1.988e+04 | 0.17 | 1.64 | 6544 | 0.17 |
| 64 | ETDRK4 | exact | 131 | 130 | 4.98e-08 | 5.14e-08 | 1.31e+04 | 1.304e+04 | 0.258 | 0.998 | 132 | 0.257 |
| 64 | EXPRB43 | exact | 60 | 59 | 4.88e-08 | 5.23e-08 | 9045 | 9002 | 0.374 | 1.76 | 61 | 0.37 |
| 64 | ROS3P | exact | 563 | 562 | 5.12e-08 | 5.15e-08 | 2.011e+04 | 2.008e+04 | 0.168 | 0.817 | 523 | 0.179 |
| 64 | BDF4 | exact | 266 | 265 | 5.1e-08 | 5.18e-08 | 7449 | 7428 | 0.454 | 2.17 | 264 | 0.457 |
| 128 | ARK3 | exact | 893 | 892 | 1.38e-09 | 1.39e-09 | 1.12e+04 | 1.119e+04 | 0.357 | 2.67 | 900 | 0.354 |
| 128 | ARK3-NI | exact | 893 | 892 | 1.38e-09 | 1.39e-09 | 3.708e+04 | 3.704e+04 | 0.108 | 0.694 | 900 | 0.107 |
| 128 | SDIRK3 | exact | 1201 | 1200 | 1.38e-09 | 1.38e-09 | 8.29e+04 | 8.283e+04 | 0.0483 | 0.324 | 1103 | 0.0522 |
| 128 | SSPRK3 | exact | 6546 | 6545 | 2.12e-11 | 2.97e-09 | 1.989e+04 | 1.988e+04 | 0.201 | 2.73 | 6546 | 0.201 |
| 128 | ETDRK4 | exact | 321 | 320 | 1.38e-09 | 1.39e-09 | 2.84e+04 | 2.832e+04 | 0.141 | 0.762 | 325 | 0.139 |
| 128 | EXPRB43 | exact | 146 | 145 | 1.35e-09 | 1.38e-09 | 1.784e+04 | 1.774e+04 | 0.224 | 1.52 | 148 | 0.222 |
| 128 | ROS3P | exact | 1880 | 1879 | 1.38e-09 | 1.38e-09 | 5.737e+04 | 5.734e+04 | 0.0698 | 0.46 | 1741 | 0.0753 |
| 128 | BDF4 | exact | 842 | 841 | 1.38e-09 | 1.38e-09 | 2.185e+04 | 2.183e+04 | 0.183 | 1.26 | 666 | 0.232 |
| 256 | ARK3 | exact | 1133 | 1132 | 6.75e-10 | 6.77e-10 | 1.422e+04 | 1.421e+04 | 0.385 | 3.79 | 1197 | 0.364 |
| 256 | ARK3-NI | exact | 1133 | 1132 | 6.75e-10 | 6.77e-10 | 4.705e+04 | 4.701e+04 | 0.116 | 0.991 | 1197 | 0.11 |
| 256 | SDIRK3 | exact | 1525 | 1524 | 6.74e-10 | 6.76e-10 | 1.0418e+05 | 1.0410e+05 | 0.0525 | 0.473 | 1468 | 0.0545 |
| 256 | SSPRK3 | exact | 6546 | 6545 | 2.12e-11 | 2.97e-09 | 1.989e+04 | 1.988e+04 | 0.275 | 4.98 | 6546 | 0.275 |
| 256 | ETDRK4 | exact | 384 | 383 | 6.71e-10 | 6.78e-10 | 3.301e+04 | 3.294e+04 | 0.166 | 1.2 | 403 | 0.159 |
| 256 | EXPRB43 | exact | 174 | 173 | 6.65e-10 | 6.8e-10 | 2.087e+04 | 2.077e+04 | 0.262 | 2.38 | 183 | 0.251 |
| 256 | ROS3P | exact | 2388 | 2387 | 6.75e-10 | 6.76e-10 | 7.288e+04 | 7.284e+04 | 0.0751 | 0.663 | 2317 | 0.0774 |
| 256 | BDF4 | exact | 1533 | 1532 | 6.75e-10 | 6.75e-10 | 3.923e+04 | 3.92e+04 | 0.139 | 1.25 | 845 | 0.25 |
| 512 | ARK3 | exact | 3260 | 3259 | 2.82e-11 | 2.82e-11 | 4.093e+04 | 4.092e+04 | 0.24 | 2.49 | 3551 | 0.221 |
| 512 | ARK3-NI | exact | 3260 | 3259 | 2.82e-11 | 2.82e-11 | 1.3547e+05 | 1.3543e+05 | 0.0726 | 0.643 | 3551 | 0.0667 |
| 512 | SDIRK3 | exact | 4394 | 4393 | 2.82e-11 | 2.82e-11 | 2.7189e+05 | 2.7183e+05 | 0.0362 | 0.341 | 4362 | 0.0364 |
| 512 | SSPRK3 | exact | 6546 | 6545 | 2.12e-11 | 2.97e-09 | 1.989e+04 | 1.988e+04 | 0.495 | 9.47 | 6547 | 0.494 |
| 512 | ETDRK4 | exact | 848 | 847 | 2.82e-11 | 2.83e-11 | 7.026e+04 | 7.018e+04 | 0.14 | 1.08 | 912 | 0.131 |
| 512 | EXPRB43 | exact | 383 | 382 | 2.8e-11 | 2.83e-11 | 4.486e+04 | 4.482e+04 | 0.219 | 2.16 | 411 | 0.204 |
| 512 | ROS3P | exact | 7768 | 7767 | 2.82e-11 | 2.83e-11 | 2.0378e+05 | 2.0375e+05 | 0.0483 | 0.445 | 6861 | 0.0535 |
| 512 | BDF4 | not reached | – | – | – | – | – | – | – | – | 13994 | 0.0318 |

### Viscous Burgers, decaying sine wave, M = 2048
Final time T = 1. h_RK3 = 3.878e-05. File `test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 6.45e+03 | 1.84e-06 | 6.51e-06 | 1040 | 2933 | 3973 | 75% / 74% **flag** | 707 / 178 | 680 / 174 | 1 | 170 | – | 5.61 | rejected_regime |
| 8 | 0.125 | 3.22e+03 | 1.83e-06 | 6.5e-06 | 2487 | 1429 | 3916 | 38% / 36% **flag** | 720 / 439 | 691 / 429 | 5 | 83.8 | 0.921 | 5.45 | rejected_regime |
| 16 | 0.0625 | 1.61e+03 | 1.83e-06 | 6.49e-06 | 3425 | 459.6 | 3885 | 19% / 12% | 621 / 527 | 600 / 527 | 13 | 38.5 | 0.834 | 5.11 | rejected_regime |
| 32 | 0.0312 | 806 | 1.53e-06 | 5.35e-06 | 8620 | 269 | 8889 | 9.4% / 3% | 841 / 798 | 861 / 827 | 1 | 26.4 | 0.853 | 7.54 | ok |
| 64 | 0.0156 | 403 | 5.04e-08 | 1.69e-07 | 4024 | 216.9 | 4241 | 4.7% / 5.1% | 399 / 368 | 451 / 429 | 0 | 5.02 | 0.209 | 6.8 | ok |
| 128 | 0.00781 | 201 | 2.07e-09 | 4.16e-09 | 4647 | 182.7 | 4830 | 2.3% / 3.8% | 445 / 420 | 562 / 545 | 0 | 2.35 | 0.0731 | 11.1 | ok |
| 256 | 0.00391 | 101 | 6.94e-10 | 2.21e-09 | 6304 | 167.2 | 6471 | 1.2% / 2.6% | 585 / 562 | 829 / 815 | 0 | 1.22 | 0.101 | 19.8 | ok |
| 512 | 0.00195 | 50.4 | 2.71e-11 | 8.47e-11 | 1.153e+04 | 143.6 | 1.167e+04 | 0.59% / 1.2% | 1044 / 1023 | 1543 / 1532 | 0 | 1.01 | 0.0637 | 38 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 143 | 142 | 1.23e-06 | 4.13e-06 | 1996 | 1982 | 0.521 | 6.03 | 144 | 0.517 |
| 4 (rung rejected) | ARK3-NI | exact | 142 | 141 | 1.16e-06 | 2.85e-06 | 6846 | 6797 | 0.152 | 1.41 | 143 | 0.151 |
| 4 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.21e+04 | 1.201e+04 | 0.0859 | 0.861 | 100 | 0.0916 |
| 4 (rung rejected) | SSPRK3 | exact | 25791 | 25790 | 2.38e-07 | 1.36e-05 | 7.833e+04 | 7.833e+04 | 0.0133 | 0.305 | 25791 | 0.0133 |
| 4 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 6110 | 6035 | 0.17 | 1.23 | 54 | 0.17 |
| 4 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 5715 | 5668 | 0.182 | 1.49 | 26 | 0.182 |
| 4 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 7802 | 7761 | 0.133 | 1.33 | 158 | 0.142 |
| 4 (rung rejected) | BDF4 | exact | 108 | 107 | 1.83e-06 | 1.9e-06 | 5157 | 5145 | 0.202 | 1.98 | 108 | 0.202 |
| 8 (rung rejected) | ARK3 | exact | 143 | 142 | 1.23e-06 | 4.13e-06 | 1996 | 1982 | 1.25 | 5.85 | 144 | 1.24 |
| 8 (rung rejected) | ARK3-NI | exact | 142 | 141 | 1.16e-06 | 2.85e-06 | 6846 | 6797 | 0.363 | 1.37 | 143 | 0.361 |
| 8 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.21e+04 | 1.201e+04 | 0.205 | 0.835 | 100 | 0.219 |
| 8 (rung rejected) | SSPRK3 | exact | 25791 | 25790 | 2.38e-07 | 1.36e-05 | 7.833e+04 | 7.833e+04 | 0.0318 | 0.296 | 25791 | 0.0318 |
| 8 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 6110 | 6035 | 0.407 | 1.19 | 54 | 0.407 |
| 8 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 5715 | 5668 | 0.435 | 1.45 | 26 | 0.436 |
| 8 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 7802 | 7761 | 0.319 | 1.29 | 158 | 0.339 |
| 8 (rung rejected) | BDF4 | exact | 108 | 107 | 1.83e-06 | 1.9e-06 | 5157 | 5145 | 0.482 | 1.92 | 108 | 0.482 |
| 16 (rung rejected) | ARK3 | exact | 143 | 142 | 1.23e-06 | 4.13e-06 | 1996 | 1982 | 1.72 | 5.49 | 144 | 1.7 |
| 16 (rung rejected) | ARK3-NI | exact | 142 | 141 | 1.16e-06 | 2.85e-06 | 6846 | 6797 | 0.5 | 1.29 | 143 | 0.497 |
| 16 (rung rejected) | SDIRK3 | exact | 109 | 108 | 1.8e-06 | 1.85e-06 | 1.21e+04 | 1.201e+04 | 0.283 | 0.784 | 101 | 0.3 |
| 16 (rung rejected) | SSPRK3 | exact | 25791 | 25790 | 2.38e-07 | 1.36e-05 | 7.833e+04 | 7.833e+04 | 0.0437 | 0.278 | 25791 | 0.0437 |
| 16 (rung rejected) | ETDRK4 | exact | 54 | 53 | 1.74e-06 | 1.88e-06 | 6110 | 6035 | 0.561 | 1.12 | 54 | 0.561 |
| 16 (rung rejected) | EXPRB43 | exact | 25 | 24 | 1.74e-06 | 2.06e-06 | 5715 | 5668 | 0.599 | 1.36 | 26 | 0.601 |
| 16 (rung rejected) | ROS3P | exact | 170 | 169 | 1.82e-06 | 1.85e-06 | 7802 | 7761 | 0.439 | 1.21 | 158 | 0.467 |
| 16 (rung rejected) | BDF4 | exact | 108 | 107 | 1.83e-06 | 1.9e-06 | 5157 | 5145 | 0.664 | 1.8 | 108 | 0.664 |
| 32 | ARK3 | exact | 143 | 142 | 1.23e-06 | 4.13e-06 | 1996 | 1982 | 4.32 | 8.1 | 144 | 4.29 |
| 32 | ARK3-NI | exact | 142 | 141 | 1.16e-06 | 2.85e-06 | 6846 | 6797 | 1.26 | 1.9 | 143 | 1.25 |
| 32 | SDIRK3 | exact | 116 | 115 | 1.5e-06 | 1.54e-06 | 1.279e+04 | 1.269e+04 | 0.674 | 1.09 | 107 | 0.723 |
| 32 | SSPRK3 | exact | 25791 | 25790 | 2.38e-07 | 1.36e-05 | 7.833e+04 | 7.833e+04 | 0.11 | 0.41 | 25791 | 0.11 |
| 32 | ETDRK4 | exact | 56 | 55 | 1.5e-06 | 1.62e-06 | 6255 | 6184 | 1.38 | 1.61 | 57 | 1.36 |
| 32 | EXPRB43 | exact | 26 | 25 | 1.48e-06 | 1.74e-06 | 5699 | 5715 | 1.51 | 1.97 | 27 | 1.5 |
| 32 | ROS3P | exact | 181 | 180 | 1.51e-06 | 1.53e-06 | 8219 | 8178 | 1.05 | 1.69 | 169 | 1.11 |
| 32 | BDF4 | exact | 114 | 113 | 1.48e-06 | 1.53e-06 | 5192 | 5194 | 1.66 | 2.63 | 113 | 1.66 |
| 64 | ARK3 | exact | 272 | 271 | 5e-08 | 5.06e-08 | 3808 | 3794 | 1.06 | 3.92 | 280 | 1.03 |
| 64 | ARK3-NI | exact | 272 | 271 | 5e-08 | 5.06e-08 | 1.316e+04 | 1.311e+04 | 0.306 | 0.907 | 280 | 0.297 |
| 64 | SDIRK3 | exact | 362 | 361 | 5.01e-08 | 5.05e-08 | 3.39e+04 | 3.38e+04 | 0.119 | 0.386 | 340 | 0.125 |
| 64 | SSPRK3 | exact | 25792 | 25791 | 6.19e-09 | 2.38e-07 | 7.834e+04 | 7.833e+04 | 0.0514 | 0.368 | 25792 | 0.0514 |
| 64 | ETDRK4 | exact | 131 | 130 | 4.98e-08 | 5.14e-08 | 1.181e+04 | 1.173e+04 | 0.341 | 0.776 | 135 | 0.333 |
| 64 | EXPRB43 | exact | 60 | 59 | 4.88e-08 | 5.23e-08 | 8523 | 8411 | 0.472 | 1.21 | 62 | 0.463 |
| 64 | ROS3P | exact | 566 | 565 | 5.04e-08 | 5.07e-08 | 2.123e+04 | 2.119e+04 | 0.19 | 0.592 | 537 | 0.198 |
| 64 | BDF4 | exact | 266 | 265 | 5.04e-08 | 5.12e-08 | 7863 | 7840 | 0.512 | 1.59 | 269 | 0.507 |
| 128 | ARK3 | exact | 781 | 780 | 2.07e-09 | 2.08e-09 | 1.096e+04 | 1.095e+04 | 0.424 | 2.24 | 955 | 0.347 |
| 128 | ARK3-NI | exact | 781 | 780 | 2.07e-09 | 2.08e-09 | 3.787e+04 | 3.782e+04 | 0.123 | 0.524 | 955 | 0.1 |
| 128 | SDIRK3 | exact | 1050 | 1049 | 2.06e-09 | 2.07e-09 | 7.62e+04 | 7.612e+04 | 0.061 | 0.291 | 1171 | 0.0552 |
| 128 | SSPRK3 | exact | 25793 | 25792 | 1.81e-10 | 6.19e-09 | 7.834e+04 | 7.834e+04 | 0.0593 | 0.598 | 25793 | 0.0593 |
| 128 | ETDRK4 | exact | 290 | 289 | 2.07e-09 | 2.09e-09 | 2.415e+04 | 2.407e+04 | 0.192 | 0.631 | 340 | 0.167 |
| 128 | EXPRB43 | exact | 132 | 131 | 2.02e-09 | 2.08e-09 | 1.634e+04 | 1.623e+04 | 0.284 | 1.07 | 154 | 0.246 |
| 128 | ROS3P | exact | 1643 | 1642 | 2.07e-09 | 2.07e-09 | 5.32e+04 | 5.317e+04 | 0.0873 | 0.386 | 1848 | 0.0777 |
| 128 | BDF4 | exact | 600 | 599 | 2.06e-09 | 2.07e-09 | 1.669e+04 | 1.667e+04 | 0.278 | 1.24 | 684 | 0.245 |
| 256 | ARK3 | exact | 1123 | 1122 | 6.94e-10 | 6.95e-10 | 1.577e+04 | 1.575e+04 | 0.4 | 2.65 | 1178 | 0.381 |
| 256 | ARK3-NI | exact | 1123 | 1122 | 6.94e-10 | 6.95e-10 | 5.448e+04 | 5.443e+04 | 0.116 | 0.632 | 1178 | 0.11 |
| 256 | SDIRK3 | exact | 1511 | 1510 | 6.93e-10 | 6.95e-10 | 1.0757e+05 | 1.0750e+05 | 0.0586 | 0.367 | 1445 | 0.0612 |
| 256 | SSPRK3 | exact | 25793 | 25792 | 1.81e-10 | 6.19e-09 | 7.834e+04 | 7.834e+04 | 0.0805 | 1.06 | 25793 | 0.0805 |
| 256 | ETDRK4 | exact | 381 | 380 | 6.93e-10 | 7e-10 | 3.079e+04 | 3.071e+04 | 0.205 | 0.896 | 398 | 0.197 |
| 256 | EXPRB43 | exact | 173 | 172 | 6.8e-10 | 6.96e-10 | 2.119e+04 | 2.108e+04 | 0.298 | 1.48 | 180 | 0.286 |
| 256 | ROS3P | exact | 2366 | 2365 | 6.94e-10 | 6.95e-10 | 7.663e+04 | 7.66e+04 | 0.0823 | 0.51 | 2280 | 0.0854 |
| 256 | BDF4 | exact | 815 | 814 | 6.94e-10 | 6.97e-10 | 2.258e+04 | 2.256e+04 | 0.279 | 1.63 | 804 | 0.283 |
| 512 | ARK3 | exact | 3304 | 3303 | 2.71e-11 | 2.71e-11 | 4.642e+04 | 4.64e+04 | 0.248 | 1.67 | 3491 | 0.235 |
| 512 | ARK3-NI | exact | 3304 | 3303 | 2.71e-11 | 2.71e-11 | 1.6037e+05 | 1.6032e+05 | 0.0719 | 0.408 | 3491 | 0.068 |
| 512 | SDIRK3 | exact | 4454 | 4453 | 2.71e-11 | 2.71e-11 | 2.8629e+05 | 2.8622e+05 | 0.0403 | 0.258 | 4288 | 0.0418 |
| 512 | SSPRK3 | exact | 25794 | 25793 | 1.57e-12 | 1.81e-10 | 7.834e+04 | 7.834e+04 | 0.147 | 2.04 | 25794 | 0.147 |
| 512 | ETDRK4 | exact | 859 | 858 | 2.69e-11 | 2.72e-11 | 6.397e+04 | 6.39e+04 | 0.18 | 0.808 | 905 | 0.17 |
| 512 | EXPRB43 | exact | 387 | 386 | 2.69e-11 | 2.71e-11 | 5.119e+04 | 5.103e+04 | 0.225 | 1.23 | 406 | 0.214 |
| 512 | ROS3P | exact | 7874 | 7873 | 2.71e-11 | 2.71e-11 | 2.2141e+05 | 2.2138e+05 | 0.0521 | 0.333 | 6723 | 0.0596 |
| 512 | BDF4 | exact nm | 9444 | 9443 | 2.71e-11 | 2.71e-11 | 2.3802e+05 | 2.3800e+05 | 0.0484 | 0.32 | 3321 | 0.133 |

### Viscous Burgers, steep shock, M = 512
Final time T = 1. h_RK3 = 0.0009009. File `burgers_steep_shock__burgers__case_steep__mean_1p1__amp_0p9__steep_3__kappa0_0p1__n_exp_0__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.0417 | 46.2 | 1.28e-06 | 4.47e-06 | 2722 | 186.2 | 2908 | 12% / 6.4% | 394 / 358 | 405 / 379 | 0 | 16 | 0.658 | 1.21 | ok |
| 32 | 0.0312 | 34.7 | 3.2e-07 | 1.14e-06 | 2305 | 161.5 | 2467 | 9.4% / 6.5% | 333 / 302 | 352 / 331 | 0 | 9.38 | 0.477 | 1.03 | ok |
| 48 | 0.0208 | 23.1 | 4.28e-08 | 1.6e-07 | 2530 | 147.4 | 2678 | 6.2% / 5.5% | 356 / 330 | 391 / 375 | 0 | 6.31 | 0.297 | 1.12 | ok |
| 64 | 0.0156 | 17.3 | 1.07e-08 | 3.9e-08 | 2763 | 139.3 | 2902 | 4.7% / 4.8% | 384 / 359 | 435 / 420 | 0 | 4.87 | 0.217 | 1.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | ARK3 | exact | 106 | 105 | 1.25e-06 | 1.28e-06 | 1163 | 1152 | 2.34 | 3.29 | 110 | 2.25 |
| 24 | ARK3-NI | exact | 106 | 105 | 1.25e-06 | 1.28e-06 | 3658 | 3624 | 0.744 | 0.852 | 110 | 0.717 |
| 24 | SDIRK3 | exact | 92 | 91 | 1.25e-06 | 1.29e-06 | 9001 | 8907 | 0.302 | 0.35 | 90 | 0.309 |
| 24 | SSPRK3 | exact | 1115 | 1114 | 2.71e-08 | 2.15e-06 | 3387 | 3384 | 0.804 | 2.07 | 1115 | 0.804 |
| 24 | ETDRK4 | exact | 51 | 50 | 1.24e-06 | 1.34e-06 | 1.202e+04 | 1.194e+04 | 0.227 | 0.315 | 52 | 0.226 |
| 24 | EXPRB43 | exact | 27 | 26 | 1.21e-06 | 1.41e-06 | 9718 | 9435 | 0.28 | 0.441 | 29 | 0.266 |
| 24 | ROS3P | exact | 147 | 146 | 1.26e-06 | 1.29e-06 | 5998 | 5957 | 0.454 | 0.526 | 145 | 0.46 |
| 24 | BDF4 | exact | 83 | 82 | 1.27e-06 | 1.33e-06 | 3846 | 3822 | 0.708 | 0.845 | 81 | 0.715 |
| 32 | ARK3 | exact | 168 | 167 | 3.15e-07 | 3.2e-07 | 1850 | 1839 | 1.25 | 1.82 | 174 | 1.2 |
| 32 | ARK3-NI | exact | 168 | 167 | 3.15e-07 | 3.2e-07 | 5819 | 5784 | 0.396 | 0.471 | 174 | 0.382 |
| 32 | SDIRK3 | exact | 146 | 145 | 3.18e-07 | 3.24e-07 | 1.314e+04 | 1.305e+04 | 0.175 | 0.206 | 142 | 0.18 |
| 32 | SSPRK3 | exact | 1115 | 1114 | 2.71e-08 | 2.15e-06 | 3387 | 3384 | 0.681 | 1.76 | 1115 | 0.681 |
| 32 | ETDRK4 | exact | 72 | 71 | 3.13e-07 | 3.3e-07 | 1.424e+04 | 1.412e+04 | 0.162 | 0.223 | 73 | 0.16 |
| 32 | EXPRB43 | exact | 38 | 37 | 2.95e-07 | 3.29e-07 | 1.031e+04 | 1.013e+04 | 0.224 | 0.35 | 39 | 0.221 |
| 32 | ROS3P | exact | 234 | 233 | 3.19e-07 | 3.23e-07 | 8610 | 8573 | 0.268 | 0.313 | 231 | 0.271 |
| 32 | BDF4 | exact | 118 | 117 | 3.14e-07 | 3.24e-07 | 5197 | 5158 | 0.444 | 0.54 | 113 | 0.462 |
| 48 | ARK3 | exact | 328 | 327 | 4.26e-08 | 4.3e-08 | 3622 | 3611 | 0.699 | 1.01 | 336 | 0.682 |
| 48 | ARK3-NI | exact | 328 | 327 | 4.26e-08 | 4.3e-08 | 1.139e+04 | 1.136e+04 | 0.222 | 0.261 | 336 | 0.217 |
| 48 | SDIRK3 | exact | 287 | 286 | 4.25e-08 | 4.29e-08 | 2.269e+04 | 2.261e+04 | 0.112 | 0.131 | 275 | 0.116 |
| 48 | SSPRK3 | exact | 1115 | 1114 | 2.71e-08 | 2.15e-06 | 3387 | 3384 | 0.747 | 1.92 | 1115 | 0.747 |
| 48 | ETDRK4 | exact | 119 | 118 | 4.2e-08 | 4.35e-08 | 1.852e+04 | 1.84e+04 | 0.137 | 0.188 | 120 | 0.136 |
| 48 | EXPRB43 | exact | 61 | 60 | 4.25e-08 | 4.55e-08 | 1.195e+04 | 1.175e+04 | 0.212 | 0.325 | 63 | 0.206 |
| 48 | ROS3P | exact | 460 | 459 | 4.28e-08 | 4.31e-08 | 1.496e+04 | 1.494e+04 | 0.169 | 0.196 | 447 | 0.171 |
| 48 | BDF4 | exact | 195 | 194 | 4.24e-08 | 4.33e-08 | 5123 | 5102 | 0.494 | 0.586 | 185 | 0.514 |
| 64 | ARK3 | exact | 521 | 520 | 1.07e-08 | 1.07e-08 | 5759 | 5748 | 0.48 | 0.692 | 538 | 0.465 |
| 64 | ARK3-NI | exact | 521 | 520 | 1.07e-08 | 1.07e-08 | 1.812e+04 | 1.808e+04 | 0.153 | 0.18 | 538 | 0.148 |
| 64 | SDIRK3 | exact | 456 | 455 | 1.07e-08 | 1.07e-08 | 3.331e+04 | 3.324e+04 | 0.0829 | 0.0954 | 441 | 0.0856 |
| 64 | SSPRK3 | exact | 1116 | 1115 | 2.63e-09 | 2.71e-08 | 3390 | 3387 | 0.815 | 2.03 | 1116 | 0.815 |
| 64 | ETDRK4 | exact | 168 | 167 | 1.06e-08 | 1.09e-08 | 2.365e+04 | 2.353e+04 | 0.117 | 0.158 | 171 | 0.115 |
| 64 | EXPRB43 | exact | 86 | 85 | 1.05e-08 | 1.1e-08 | 1.293e+04 | 1.278e+04 | 0.214 | 0.319 | 89 | 0.207 |
| 64 | ROS3P | exact | 732 | 731 | 1.07e-08 | 1.07e-08 | 2.126e+04 | 2.123e+04 | 0.13 | 0.147 | 717 | 0.133 |
| 64 | BDF4 | exact | 276 | 275 | 1.06e-08 | 1.08e-08 | 6738 | 6712 | 0.41 | 0.475 | 263 | 0.431 |

### Viscous Burgers, steep shock, M = 1024
Final time T = 1. h_RK3 = 0.00023. File `burgers_steep_shock__burgers__case_steep__mean_1p1__amp_0p9__steep_3__kappa0_0p1__n_exp_0__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.0417 | 181 | 1.28e-06 | 4.46e-06 | 3282 | 219.4 | 3501 | 12% / 6.3% | 391 / 355 | 402 / 376 | 0 | 15.9 | 0.657 | 3.51 | ok |
| 32 | 0.0312 | 136 | 3.2e-07 | 1.14e-06 | 2801 | 196.9 | 2998 | 9.4% / 6.6% | 335 / 302 | 354 / 331 | 0 | 9.38 | 0.476 | 3.79 | ok |
| 48 | 0.0208 | 90.6 | 4.29e-08 | 1.6e-07 | 3073 | 184.4 | 3258 | 6.2% / 5.7% | 359 / 330 | 394 / 375 | 0 | 6.31 | 0.297 | 5.16 | ok |
| 64 | 0.0156 | 67.9 | 1.07e-08 | 3.9e-08 | 3355 | 168.5 | 3523 | 4.7% / 4.8% | 385 / 359 | 436 / 420 | 0 | 4.87 | 0.217 | 6.19 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | ARK3 | exact | 106 | 105 | 1.25e-06 | 1.28e-06 | 1319 | 1306 | 2.49 | 7.33 | 110 | 2.4 |
| 24 | ARK3-NI | exact | 106 | 105 | 1.25e-06 | 1.28e-06 | 4365 | 4323 | 0.752 | 1.9 | 110 | 0.724 |
| 24 | SDIRK3 | exact | 92 | 91 | 1.25e-06 | 1.29e-06 | 1.058e+04 | 1.047e+04 | 0.31 | 0.798 | 90 | 0.317 |
| 24 | SSPRK3 | exact | 4353 | 4352 | 6.78e-08 | 0.000697 | 1.322e+04 | 1.322e+04 | 0.248 | 1.37 | 4353 | 0.248 |
| 24 | ETDRK4 | exact | 51 | 50 | 1.23e-06 | 1.34e-06 | 1.126e+04 | 1.116e+04 | 0.291 | 0.749 | 52 | 0.289 |
| 24 | EXPRB43 | exact | 27 | 26 | 1.2e-06 | 1.41e-06 | 9146 | 9444 | 0.359 | 1.02 | 29 | 0.346 |
| 24 | ROS3P | exact | 147 | 146 | 1.26e-06 | 1.29e-06 | 7123 | 7075 | 0.461 | 1.28 | 145 | 0.467 |
| 24 | BDF4 | exact | 83 | 82 | 1.27e-06 | 1.33e-06 | 4544 | 4492 | 0.722 | 2.08 | 81 | 0.739 |
| 32 | ARK3 | exact | 168 | 167 | 3.15e-07 | 3.21e-07 | 2098 | 2085 | 1.34 | 5.06 | 174 | 1.29 |
| 32 | ARK3-NI | exact | 168 | 167 | 3.15e-07 | 3.21e-07 | 6942 | 6900 | 0.404 | 1.32 | 174 | 0.39 |
| 32 | SDIRK3 | exact | 146 | 145 | 3.18e-07 | 3.24e-07 | 1.546e+04 | 1.537e+04 | 0.181 | 0.591 | 142 | 0.186 |
| 32 | SSPRK3 | exact nm | 4353 | 4352 | 6.78e-08 | 0.000697 | 1.322e+04 | 1.322e+04 | 0.212 | 1.48 | 4353 | 0.212 |
| 32 | ETDRK4 | exact | 72 | 71 | 3.12e-07 | 3.3e-07 | 1.347e+04 | 1.33e+04 | 0.208 | 0.675 | 73 | 0.206 |
| 32 | EXPRB43 | exact | 38 | 37 | 2.94e-07 | 3.28e-07 | 1.098e+04 | 1.093e+04 | 0.255 | 0.941 | 39 | 0.261 |
| 32 | ROS3P | exact | 234 | 233 | 3.19e-07 | 3.23e-07 | 1.027e+04 | 1.022e+04 | 0.273 | 0.961 | 231 | 0.276 |
| 32 | BDF4 | exact | 118 | 117 | 3.13e-07 | 3.24e-07 | 6137 | 6107 | 0.456 | 1.62 | 113 | 0.474 |
| 48 | ARK3 | exact | 328 | 327 | 4.26e-08 | 4.3e-08 | 4107 | 4095 | 0.748 | 3.55 | 336 | 0.73 |
| 48 | ARK3-NI | exact | 328 | 327 | 4.26e-08 | 4.3e-08 | 1.359e+04 | 1.355e+04 | 0.226 | 0.937 | 336 | 0.221 |
| 48 | SDIRK3 | exact | 286 | 285 | 4.29e-08 | 4.33e-08 | 2.669e+04 | 2.661e+04 | 0.115 | 0.464 | 275 | 0.119 |
| 48 | SSPRK3 | exact | 4355 | 4354 | 2.25e-10 | 4.18e-07 | 1.323e+04 | 1.323e+04 | 0.232 | 2.04 | 4355 | 0.232 |
| 48 | ETDRK4 | exact | 119 | 118 | 4.2e-08 | 4.35e-08 | 1.739e+04 | 1.731e+04 | 0.177 | 0.704 | 120 | 0.176 |
| 48 | EXPRB43 | exact | 61 | 60 | 4.25e-08 | 4.54e-08 | 1.2e+04 | 1.194e+04 | 0.256 | 1.14 | 63 | 0.269 |
| 48 | ROS3P | exact | 460 | 459 | 4.27e-08 | 4.3e-08 | 1.792e+04 | 1.79e+04 | 0.171 | 0.75 | 447 | 0.174 |
| 48 | BDF4 | exact | 195 | 194 | 4.23e-08 | 4.32e-08 | 6127 | 6104 | 0.502 | 2.2 | 185 | 0.522 |
| 64 | ARK3 | exact | 521 | 520 | 1.07e-08 | 1.07e-08 | 6532 | 6519 | 0.514 | 2.7 | 539 | 0.496 |
| 64 | ARK3-NI | exact | 521 | 520 | 1.07e-08 | 1.07e-08 | 2.161e+04 | 2.157e+04 | 0.155 | 0.706 | 539 | 0.15 |
| 64 | SDIRK3 | exact | 456 | 455 | 1.06e-08 | 1.07e-08 | 3.94e+04 | 3.932e+04 | 0.0851 | 0.373 | 441 | 0.0879 |
| 64 | SSPRK3 | exact | 4355 | 4354 | 2.25e-10 | 4.18e-07 | 1.323e+04 | 1.323e+04 | 0.254 | 2.44 | 4355 | 0.254 |
| 64 | ETDRK4 | exact | 168 | 167 | 1.06e-08 | 1.09e-08 | 2.318e+04 | 2.307e+04 | 0.145 | 0.647 | 171 | 0.143 |
| 64 | EXPRB43 | exact | 86 | 85 | 1.05e-08 | 1.1e-08 | 1.414e+04 | 1.403e+04 | 0.237 | 1.17 | 89 | 0.231 |
| 64 | ROS3P | exact | 732 | 731 | 1.07e-08 | 1.07e-08 | 2.554e+04 | 2.55e+04 | 0.131 | 0.616 | 717 | 0.134 |
| 64 | BDF4 | exact | 276 | 275 | 1.06e-08 | 1.07e-08 | 8075 | 8042 | 0.415 | 2.02 | 263 | 0.437 |

### Burgers with bistable reaction, two fronts, M = 256
Final time T = 2. h_RK3 = 0.003731. File `bistable_burgers_two_front_start__bistable__r_8__a_1p5__eps_0p05__kappa0_0p05__n_exp_1__T_2__ic_fronts__fw_0p25__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 0.0417 | 11.2 | 2.78e-05 | 0.00017 | 9340 | 258.2 | 9598 | 6.2% / 2.7% | 1311 / 1268 | 1346 / 1313 | 0 | 27.2 | 0.775 | 3.32 | ok |
| 64 | 0.0312 | 8.38 | 6.55e-06 | 4.11e-05 | 6655 | 178.3 | 6834 | 4.7% / 2.6% | 936 / 900 | 987 / 961 | 0 | 13.7 | 0.606 | 2.41 | ok |
| 80 | 0.025 | 6.7 | 2.13e-06 | 1.39e-05 | 6208 | 162.8 | 6370 | 3.8% / 2.6% | 868 / 837 | 935 / 914 | 0 | 9.86 | 0.495 | 2.23 | ok |
| 96 | 0.0208 | 5.58 | 8.54e-07 | 5.68e-06 | 6208 | 147.2 | 6355 | 3.1% / 2.3% | 861 / 835 | 944 / 928 | 0 | 7.97 | 0.415 | 2.29 | ok |
| 128 | 0.0156 | 4.19 | 2.02e-07 | 1.37e-06 | 6530 | 139.3 | 6670 | 2.3% / 2.1% | 900 / 875 | 1015 / 1000 | 0 | 5.99 | 0.311 | 2.3 | ok |
| 160 | 0.0125 | 3.35 | 6.58e-08 | 4.45e-07 | 7051 | 139.3 | 7190 | 1.9% / 1.9% | 967 / 942 | 1114 / 1099 | 0 | 4.99 | 0.246 | 2.51 | ok |
| 192 | 0.0104 | 2.79 | 2.59e-08 | 1.76e-07 | 8489 | 139.3 | 8628 | 1.6% / 1.6% | 1159 / 1134 | 1338 / 1323 | 0 | 4.99 | 0.209 | 3.07 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | ARK3 | exact | 135 | 134 | 2.75e-05 | 2.81e-05 | 1465 | 1454 | 6.37 | 8.77 | 118 | 7.3 |
| 48 | ARK3-NI | exact | 137 | 136 | 2.75e-05 | 2.8e-05 | 6979 | 6928 | 1.34 | 1.3 | 122 | 1.5 |
| 48 | SDIRK3 | exact | 147 | 146 | 2.75e-05 | 2.81e-05 | 2.443e+04 | 2.474e+04 | 0.382 | 0.475 | 135 | 0.408 |
| 48 | SSPRK3 | exact | 581 | 580 | 2.15e-05 | 0.00147 | 1768 | 1764 | 5.28 | 10.6 | 581 | 5.28 |
| 48 | ETDRK4 | exact | 55 | 54 | 2.76e-05 | 2.97e-05 | 2.607e+04 | 2.571e+04 | 0.358 | 0.547 | 50 | 0.387 |
| 48 | EXPRB43 | exact | 58 | 57 | 2.69e-05 | 2.89e-05 | 3.468e+04 | 3.771e+04 | 0.269 | 0.465 | 51 | 0.225 |
| 48 | ROS3P | exact | 150 | 149 | 2.78e-05 | 2.82e-05 | 9405 | 9342 | 0.993 | 1.25 | 143 | 1.04 |
| 48 | BDF4 | exact | 159 | 158 | 2.75e-05 | 2.82e-05 | 9070 | 8968 | 1.03 | 1.31 | 154 | 1.07 |
| 64 | ARK3 | exact | 226 | 225 | 6.48e-06 | 6.57e-06 | 2460 | 2449 | 2.71 | 3.85 | 199 | 3.07 |
| 64 | ARK3-NI | exact | 227 | 226 | 6.53e-06 | 6.61e-06 | 1.131e+04 | 1.127e+04 | 0.588 | 0.575 | 201 | 0.658 |
| 64 | SDIRK3 | exact | 238 | 237 | 6.52e-06 | 6.6e-06 | 2.688e+04 | 2.677e+04 | 0.248 | 0.31 | 217 | 0.267 |
| 64 | SSPRK3 | exact | 582 | 581 | 1.14e-06 | 2.15e-05 | 1771 | 1768 | 3.76 | 8.06 | 582 | 3.76 |
| 64 | ETDRK4 | exact | 80 | 79 | 6.25e-06 | 6.57e-06 | 2.597e+04 | 2.673e+04 | 0.256 | 0.398 | 73 | 0.252 |
| 64 | EXPRB43 | exact | 83 | 82 | 6.36e-06 | 6.68e-06 | 3.397e+04 | 3.359e+04 | 0.196 | 0.351 | 73 | 0.173 |
| 64 | ROS3P | exact | 262 | 261 | 6.5e-06 | 6.57e-06 | 1.362e+04 | 1.357e+04 | 0.489 | 0.623 | 245 | 0.523 |
| 64 | BDF4 | exact | 230 | 229 | 6.51e-06 | 6.62e-06 | 1.232e+04 | 1.228e+04 | 0.54 | 0.696 | 220 | 0.566 |
| 80 | ARK3 | exact | 333 | 332 | 2.13e-06 | 2.15e-06 | 3630 | 3619 | 1.71 | 2.43 | 293 | 1.94 |
| 80 | ARK3-NI | exact | 335 | 334 | 2.11e-06 | 2.13e-06 | 1.554e+04 | 1.55e+04 | 0.399 | 0.405 | 292 | 0.45 |
| 80 | SDIRK3 | exact | 346 | 345 | 2.12e-06 | 2.14e-06 | 3.557e+04 | 3.546e+04 | 0.175 | 0.215 | 311 | 0.188 |
| 80 | SSPRK3 | exact | 582 | 581 | 1.14e-06 | 2.15e-05 | 1771 | 1768 | 3.51 | 7.45 | 582 | 3.51 |
| 80 | ETDRK4 | exact | 106 | 105 | 2.08e-06 | 2.16e-06 | 3.267e+04 | 3.241e+04 | 0.19 | 0.294 | 99 | 0.201 |
| 80 | EXPRB43 | exact | 109 | 108 | 2.12e-06 | 2.2e-06 | 3.735e+04 | 3.763e+04 | 0.166 | 0.297 | 95 | 0.164 |
| 80 | ROS3P | exact | 394 | 393 | 2.11e-06 | 2.13e-06 | 1.846e+04 | 1.841e+04 | 0.336 | 0.422 | 361 | 0.367 |
| 80 | BDF4 | exact | 306 | 305 | 2.11e-06 | 2.14e-06 | 1.533e+04 | 1.528e+04 | 0.405 | 0.515 | 290 | 0.412 |
| 96 | ARK3 | exact | 456 | 455 | 8.52e-07 | 8.57e-07 | 4975 | 4964 | 1.25 | 1.83 | 399 | 1.43 |
| 96 | ARK3-NI | exact | 457 | 456 | 8.5e-07 | 8.55e-07 | 2.122e+04 | 2.117e+04 | 0.293 | 0.307 | 397 | 0.337 |
| 96 | SDIRK3 | exact | 469 | 468 | 8.52e-07 | 8.57e-07 | 4.518e+04 | 4.508e+04 | 0.137 | 0.175 | 419 | 0.146 |
| 96 | SSPRK3 | exact | 629 | 628 | 8.53e-07 | 8.57e-07 | 1914 | 1911 | 3.24 | 7.48 | 582 | 3.51 |
| 96 | ETDRK4 | exact | 134 | 133 | 8.32e-07 | 8.57e-07 | 3.359e+04 | 3.336e+04 | 0.185 | 0.292 | 126 | 0.177 |
| 96 | EXPRB43 | exact | 137 | 136 | 8.44e-07 | 8.69e-07 | 3.324e+04 | 3.301e+04 | 0.187 | 0.337 | 119 | 0.177 |
| 96 | ROS3P | exact | 543 | 542 | 8.53e-07 | 8.58e-07 | 2.273e+04 | 2.269e+04 | 0.273 | 0.352 | 496 | 0.268 |
| 96 | BDF4 | exact | 385 | 384 | 8.47e-07 | 8.56e-07 | 1.8e+04 | 1.795e+04 | 0.345 | 0.448 | 363 | 0.366 |
| 128 | ARK3 | exact | 744 | 743 | 2.02e-07 | 2.03e-07 | 8124 | 8113 | 0.804 | 1.13 | 650 | 0.92 |
| 128 | ARK3-NI | exact | 744 | 743 | 2.02e-07 | 2.02e-07 | 3.457e+04 | 3.452e+04 | 0.189 | 0.188 | 643 | 0.219 |
| 128 | SDIRK3 | exact | 758 | 757 | 2.02e-07 | 2.02e-07 | 6.795e+04 | 6.794e+04 | 0.0961 | 0.116 | 672 | 0.106 |
| 128 | SSPRK3 | exact | 1018 | 1017 | 2.02e-07 | 2.03e-07 | 3099 | 3096 | 2.11 | 4.56 | 899 | 2.39 |
| 128 | ETDRK4 | exact | 193 | 192 | 2e-07 | 2.04e-07 | 4.534e+04 | 4.512e+04 | 0.144 | 0.224 | 182 | 0.152 |
| 128 | EXPRB43 | exact | 196 | 195 | 2e-07 | 2.04e-07 | 3.878e+04 | 3.944e+04 | 0.168 | 0.29 | 169 | 0.171 |
| 128 | ROS3P | exact | 895 | 894 | 2.02e-07 | 2.02e-07 | 3.315e+04 | 3.311e+04 | 0.197 | 0.239 | 811 | 0.205 |
| 128 | BDF4 | exact | 552 | 551 | 2.02e-07 | 2.03e-07 | 1.595e+04 | 1.592e+04 | 0.409 | 0.506 | 519 | 0.434 |
| 160 | ARK3 | exact | 1087 | 1086 | 6.57e-08 | 6.59e-08 | 1.187e+04 | 1.186e+04 | 0.594 | 0.847 | 953 | 0.677 |
| 160 | ARK3-NI | exact | 1085 | 1084 | 6.58e-08 | 6.59e-08 | 4.881e+04 | 4.878e+04 | 0.144 | 0.147 | 942 | 0.162 |
| 160 | SDIRK3 | exact | 1102 | 1101 | 6.56e-08 | 6.58e-08 | 9.039e+04 | 9.031e+04 | 0.078 | 0.0941 | 979 | 0.0847 |
| 160 | SSPRK3 | exact | 1481 | 1480 | 6.57e-08 | 6.58e-08 | 4510 | 4507 | 1.56 | 3.5 | 1309 | 1.77 |
| 160 | ETDRK4 | exact | 257 | 256 | 6.51e-08 | 6.61e-08 | 5.038e+04 | 5.021e+04 | 0.14 | 0.219 | 244 | 0.134 |
| 160 | EXPRB43 | exact | 259 | 258 | 6.51e-08 | 6.61e-08 | 4.511e+04 | 4.499e+04 | 0.156 | 0.274 | 224 | 0.167 |
| 160 | ROS3P | exact | 1313 | 1312 | 6.56e-08 | 6.58e-08 | 4.865e+04 | 4.861e+04 | 0.145 | 0.177 | 1193 | 0.16 |
| 160 | BDF4 | exact | 731 | 730 | 6.57e-08 | 6.61e-08 | 2.007e+04 | 2.004e+04 | 0.351 | 0.435 | 688 | 0.373 |
| 192 | ARK3 | exact | 1487 | 1486 | 2.59e-08 | 2.6e-08 | 1.625e+04 | 1.624e+04 | 0.522 | 0.725 | 1304 | 0.596 |
| 192 | ARK3-NI | exact | 1483 | 1482 | 2.59e-08 | 2.6e-08 | 5.011e+04 | 5.008e+04 | 0.169 | 0.191 | 1288 | 0.176 |
| 192 | SDIRK3 | exact | 1502 | 1501 | 2.59e-08 | 2.59e-08 | 1.2089e+05 | 1.2081e+05 | 0.0702 | 0.0864 | 1334 | 0.0791 |
| 192 | SSPRK3 | exact | 2020 | 2019 | 2.59e-08 | 2.6e-08 | 6153 | 6150 | 1.38 | 3.19 | 1784 | 1.56 |
| 192 | ETDRK4 | exact | 325 | 324 | 2.59e-08 | 2.62e-08 | 5.744e+04 | 5.726e+04 | 0.148 | 0.237 | 311 | 0.152 |
| 192 | EXPRB43 | exact | 326 | 325 | 2.58e-08 | 2.62e-08 | 4.676e+04 | 4.661e+04 | 0.182 | 0.325 | 282 | 0.203 |
| 192 | ROS3P | exact | 1799 | 1798 | 2.59e-08 | 2.6e-08 | 5.827e+04 | 5.824e+04 | 0.146 | 0.179 | 1635 | 0.16 |
| 192 | BDF4 | exact | 923 | 922 | 2.59e-08 | 2.6e-08 | 2.387e+04 | 2.384e+04 | 0.356 | 0.446 | 868 | 0.378 |

### Burgers with bistable reaction, two fronts, M = 1024
Final time T = 2. h_RK3 = 0.0002418. File `bistable_burgers_two_front_start__bistable__r_8__a_1p5__eps_0p05__kappa0_0p05__n_exp_1__T_2__ic_fronts__fw_0p25__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 0.0417 | 172 | 2.74e-05 | 0.000167 | 1.398e+04 | 396.1 | 1.437e+04 | 6.2% / 2.8% | 1200 / 1157 | 1235 / 1202 | 0 | 24.7 | 0.758 | 8.5 | ok |
| 64 | 0.0312 | 129 | 6.41e-06 | 4.08e-05 | 1.028e+04 | 261.7 | 1.054e+04 | 4.7% / 2.5% | 884 / 848 | 935 / 909 | 0 | 12.9 | 0.588 | 8.3 | ok |
| 80 | 0.025 | 103 | 2.08e-06 | 1.35e-05 | 1.005e+04 | 247.2 | 1.03e+04 | 3.8% / 2.4% | 860 / 828 | 927 / 905 | 0 | 9.74 | 0.486 | 8.83 | ok |
| 96 | 0.0208 | 86.2 | 8.22e-07 | 5.43e-06 | 1.011e+04 | 239.9 | 1.035e+04 | 3.1% / 2.3% | 861 / 831 | 944 / 924 | 0 | 7.92 | 0.408 | 9.49 | ok |
| 128 | 0.0156 | 64.6 | 1.96e-07 | 1.32e-06 | 1.067e+04 | 219.8 | 1.089e+04 | 2.3% / 2% | 901 / 874 | 1016 / 999 | 0 | 5.98 | 0.306 | 11.2 | ok |
| 160 | 0.0125 | 51.7 | 6.43e-08 | 4.32e-07 | 1.153e+04 | 212.5 | 1.174e+04 | 1.9% / 1.8% | 967 / 942 | 1114 / 1099 | 0 | 4.99 | 0.243 | 10.5 | ok |
| 192 | 0.0104 | 43.1 | 2.54e-08 | 1.72e-07 | 1.388e+04 | 212.5 | 1.409e+04 | 1.6% / 1.5% | 1159 / 1134 | 1338 / 1323 | 0 | 4.99 | 0.207 | 11.5 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | ARK3 | exact | 136 | 135 | 2.69e-05 | 2.74e-05 | 2152 | 2136 | 6.49 | 12 | 119 | 7.43 |
| 48 | ARK3-NI | exact | 137 | 136 | 2.74e-05 | 2.79e-05 | 1.051e+04 | 1.043e+04 | 1.33 | 2.2 | 122 | 1.5 |
| 48 | SDIRK3 | exact | 148 | 147 | 2.69e-05 | 2.74e-05 | 2.981e+04 | 2.96e+04 | 0.469 | 0.894 | 135 | 0.493 |
| 48 | SSPRK3 | exact | 8711 | 8710 | 2.23e-05 | 0.00502 | 2.66e+04 | 2.659e+04 | 0.525 | 1.59 | 8711 | 0.525 |
| 48 | ETDRK4 | exact | 55 | 54 | 2.72e-05 | 2.93e-05 | 2.925e+04 | 2.922e+04 | 0.478 | 0.957 | 50 | 0.47 |
| 48 | EXPRB43 | exact | 58 | 57 | 2.68e-05 | 2.88e-05 | 5.771e+04 | 5.862e+04 | 0.242 | 0.585 | 51 | 0.242 |
| 48 | ROS3P | exact | 151 | 150 | 2.71e-05 | 2.76e-05 | 1.196e+04 | 1.188e+04 | 1.17 | 2.29 | 143 | 1.23 |
| 48 | BDF4 | exact | 159 | 158 | 2.73e-05 | 2.79e-05 | 1.151e+04 | 1.146e+04 | 1.21 | 2.39 | 154 | 1.26 |
| 64 | ARK3 | exact | 227 | 226 | 6.38e-06 | 6.46e-06 | 3603 | 3587 | 2.85 | 8.19 | 200 | 3.24 |
| 64 | ARK3-NI | exact | 229 | 228 | 6.34e-06 | 6.42e-06 | 1.718e+04 | 1.71e+04 | 0.598 | 1.35 | 201 | 0.66 |
| 64 | SDIRK3 | exact | 240 | 239 | 6.33e-06 | 6.41e-06 | 3.384e+04 | 3.37e+04 | 0.304 | 0.765 | 216 | 0.332 |
| 64 | SSPRK3 | exact | 8712 | 8711 | 1.92e-06 | 2.23e-05 | 2.66e+04 | 2.66e+04 | 0.386 | 1.56 | 8712 | 0.386 |
| 64 | ETDRK4 | exact | 80 | 79 | 6.16e-06 | 6.47e-06 | 3.161e+04 | 3.126e+04 | 0.325 | 0.848 | 73 | 0.328 |
| 64 | EXPRB43 | exact | 83 | 82 | 6.34e-06 | 6.65e-06 | 5.351e+04 | 5.313e+04 | 0.192 | 0.601 | 73 | 0.184 |
| 64 | ROS3P | exact | 263 | 262 | 6.39e-06 | 6.45e-06 | 1.749e+04 | 1.742e+04 | 0.588 | 1.5 | 245 | 0.631 |
| 64 | BDF4 | exact | 231 | 230 | 6.34e-06 | 6.45e-06 | 1.539e+04 | 1.534e+04 | 0.668 | 1.73 | 220 | 0.701 |
| 80 | ARK3 | exact | 336 | 335 | 2.07e-06 | 2.08e-06 | 5340 | 5324 | 1.88 | 5.92 | 295 | 2.15 |
| 80 | ARK3-NI | exact | 337 | 336 | 2.07e-06 | 2.09e-06 | 2.543e+04 | 2.536e+04 | 0.395 | 0.975 | 295 | 0.454 |
| 80 | SDIRK3 | exact | 348 | 347 | 2.08e-06 | 2.1e-06 | 4.504e+04 | 4.493e+04 | 0.223 | 0.61 | 313 | 0.24 |
| 80 | SSPRK3 | exact | 8712 | 8711 | 1.92e-06 | 2.23e-05 | 2.66e+04 | 2.66e+04 | 0.378 | 1.66 | 8712 | 0.378 |
| 80 | ETDRK4 | exact | 106 | 105 | 2.05e-06 | 2.12e-06 | 3.486e+04 | 3.497e+04 | 0.288 | 0.818 | 99 | 0.303 |
| 80 | EXPRB43 | exact | 110 | 109 | 2.04e-06 | 2.11e-06 | 5.364e+04 | 5.416e+04 | 0.187 | 0.623 | 96 | 0.193 |
| 80 | ROS3P | exact | 396 | 395 | 2.07e-06 | 2.08e-06 | 2.391e+04 | 2.385e+04 | 0.421 | 1.19 | 365 | 0.456 |
| 80 | BDF4 | exact | 307 | 306 | 2.06e-06 | 2.09e-06 | 1.906e+04 | 1.899e+04 | 0.528 | 1.48 | 291 | 0.556 |
| 96 | ARK3 | exact | 462 | 461 | 8.18e-07 | 8.23e-07 | 7348 | 7333 | 1.38 | 4.63 | 405 | 1.57 |
| 96 | ARK3-NI | exact | 462 | 461 | 8.2e-07 | 8.26e-07 | 3.458e+04 | 3.451e+04 | 0.292 | 0.773 | 404 | 0.332 |
| 96 | SDIRK3 | exact | 475 | 474 | 8.17e-07 | 8.22e-07 | 5.753e+04 | 5.74e+04 | 0.176 | 0.512 | 424 | 0.188 |
| 96 | SSPRK3 | exact | 8713 | 8712 | 2.41e-08 | 1.92e-06 | 2.66e+04 | 2.66e+04 | 0.38 | 1.78 | 8713 | 0.38 |
| 96 | ETDRK4 | exact | 134 | 133 | 8.19e-07 | 8.43e-07 | 4.084e+04 | 4.061e+04 | 0.248 | 0.741 | 127 | 0.256 |
| 96 | EXPRB43 | exact | 138 | 137 | 8.17e-07 | 8.41e-07 | 5.257e+04 | 5.232e+04 | 0.192 | 0.674 | 120 | 0.208 |
| 96 | ROS3P | exact | 549 | 548 | 8.21e-07 | 8.25e-07 | 2.986e+04 | 2.981e+04 | 0.339 | 0.997 | 503 | 0.37 |
| 96 | BDF4 | exact | 387 | 386 | 8.21e-07 | 8.3e-07 | 2.33e+04 | 2.324e+04 | 0.434 | 1.3 | 366 | 0.459 |
| 128 | ARK3 | exact | 752 | 751 | 1.95e-07 | 1.96e-07 | 1.197e+04 | 1.196e+04 | 0.891 | 3.37 | 658 | 1.02 |
| 128 | ARK3-NI | exact | 751 | 750 | 1.95e-07 | 1.96e-07 | 5.343e+04 | 5.339e+04 | 0.2 | 0.593 | 653 | 0.227 |
| 128 | SDIRK3 | exact | 765 | 764 | 1.95e-07 | 1.96e-07 | 8.812e+04 | 8.814e+04 | 0.121 | 0.393 | 679 | 0.136 |
| 128 | SSPRK3 | exact | 8713 | 8712 | 2.41e-08 | 1.92e-06 | 2.66e+04 | 2.66e+04 | 0.401 | 2.1 | 8713 | 0.401 |
| 128 | ETDRK4 | exact | 194 | 193 | 1.93e-07 | 1.97e-07 | 4.889e+04 | 4.864e+04 | 0.218 | 0.727 | 184 | 0.229 |
| 128 | EXPRB43 | exact | 197 | 196 | 1.95e-07 | 1.99e-07 | 5.778e+04 | 5.757e+04 | 0.185 | 0.716 | 171 | 0.208 |
| 128 | ROS3P | exact | 902 | 901 | 1.96e-07 | 1.96e-07 | 4.383e+04 | 4.378e+04 | 0.243 | 0.81 | 820 | 0.268 |
| 128 | BDF4 | exact | 555 | 554 | 1.95e-07 | 1.97e-07 | 2.124e+04 | 2.121e+04 | 0.502 | 1.69 | 522 | 0.532 |
| 160 | ARK3 | exact | 1095 | 1094 | 6.41e-08 | 6.43e-08 | 1.744e+04 | 1.742e+04 | 0.661 | 2.14 | 961 | 0.753 |
| 160 | ARK3-NI | exact | 1093 | 1092 | 6.41e-08 | 6.43e-08 | 7.543e+04 | 7.538e+04 | 0.153 | 0.386 | 952 | 0.172 |
| 160 | SDIRK3 | exact | 1109 | 1108 | 6.41e-08 | 6.43e-08 | 1.1513e+05 | 1.1503e+05 | 0.1 | 0.278 | 986 | 0.109 |
| 160 | SSPRK3 | exact | 8713 | 8712 | 2.41e-08 | 1.92e-06 | 2.66e+04 | 2.66e+04 | 0.433 | 1.97 | 8713 | 0.433 |
| 160 | ETDRK4 | exact | 257 | 256 | 6.41e-08 | 6.5e-08 | 6.144e+04 | 6.126e+04 | 0.188 | 0.543 | 246 | 0.194 |
| 160 | EXPRB43 | exact | 260 | 259 | 6.39e-08 | 6.49e-08 | 6.576e+04 | 6.582e+04 | 0.175 | 0.582 | 226 | 0.18 |
| 160 | ROS3P | exact | 1319 | 1318 | 6.43e-08 | 6.44e-08 | 6.42e+04 | 6.413e+04 | 0.18 | 0.511 | 1201 | 0.197 |
| 160 | BDF4 | exact | 734 | 733 | 6.4e-08 | 6.43e-08 | 2.684e+04 | 2.68e+04 | 0.429 | 1.25 | 690 | 0.457 |
| 192 | ARK3 | exact | 1497 | 1496 | 2.53e-08 | 2.54e-08 | 2.385e+04 | 2.383e+04 | 0.582 | 1.74 | 1312 | 0.664 |
| 192 | ARK3-NI | exact | 1493 | 1492 | 2.53e-08 | 2.54e-08 | 8.097e+04 | 8.092e+04 | 0.171 | 0.432 | 1298 | 0.177 |
| 192 | SDIRK3 | exact | 1511 | 1510 | 2.53e-08 | 2.54e-08 | 1.5405e+05 | 1.5395e+05 | 0.0901 | 0.229 | 1340 | 0.102 |
| 192 | SSPRK3 | exact | 8713 | 8712 | 2.41e-08 | 1.92e-06 | 2.66e+04 | 2.66e+04 | 0.522 | 2.16 | 8713 | 0.522 |
| 192 | ETDRK4 | exact | 326 | 325 | 2.51e-08 | 2.54e-08 | 6.293e+04 | 6.275e+04 | 0.22 | 0.578 | 312 | 0.226 |
| 192 | EXPRB43 | exact | 328 | 327 | 2.51e-08 | 2.54e-08 | 6.627e+04 | 6.608e+04 | 0.209 | 0.63 | 284 | 0.222 |
| 192 | ROS3P | exact | 1808 | 1807 | 2.53e-08 | 2.54e-08 | 7.765e+04 | 7.761e+04 | 0.179 | 0.454 | 1640 | 0.197 |
| 192 | BDF4 | exact | 926 | 925 | 2.53e-08 | 2.54e-08 | 3.209e+04 | 3.206e+04 | 0.432 | 1.14 | 868 | 0.461 |

### Burgers with bistable reaction, two fronts, more diffusive, M = 1024
Final time T = 2. h_RK3 = 0.00023. File `bistable_burgers_two_front_start_more_diffusive__bistable__r_8__a_1p5__eps_0p05__kappa0_0p1__n_exp_0__T_2__ic_fronts__fw_0p35__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.0625 | 272 | 2.84e-06 | 1.35e-05 | 1.166e+04 | 439.9 | 1.21e+04 | 9.4% / 3.6% | 1240 / 1157 | 1202 / 1157 | 29 | 37.9 | 0.946 | 10.3 | rejected_regime |
| 48 | 0.0417 | 181 | 8.65e-06 | 4.42e-05 | 1.38e+04 | 290.8 | 1.409e+04 | 6.2% / 2.1% | 1181 / 1142 | 1216 / 1187 | 0 | 24.4 | 0.759 | 8.51 | ok |
| 64 | 0.0312 | 136 | 2.08e-06 | 1.09e-05 | 1.011e+04 | 276.2 | 1.038e+04 | 4.7% / 2.7% | 869 / 834 | 920 / 895 | 0 | 12.7 | 0.582 | 8.19 | ok |
| 96 | 0.0208 | 90.6 | 2.74e-07 | 1.47e-06 | 9966 | 252.6 | 1.022e+04 | 3.1% / 2.5% | 850 / 819 | 933 / 912 | 0 | 7.8 | 0.396 | 9.88 | ok |
| 128 | 0.0156 | 67.9 | 6.56e-08 | 3.57e-07 | 1.058e+04 | 245.3 | 1.083e+04 | 2.3% / 2.3% | 896 / 867 | 1011 / 992 | 0 | 5.93 | 0.294 | 12 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 (rung rejected) | ARK3 | exact | 258 | 257 | 2.82e-06 | 2.85e-06 | 4097 | 4081 | 2.85 | 8.25 | 244 | 3.01 |
| 32 (rung rejected) | ARK3-NI | exact | 258 | 257 | 2.82e-06 | 2.85e-06 | 1.305e+04 | 1.3e+04 | 0.893 | 2.32 | 244 | 0.945 |
| 32 (rung rejected) | SDIRK3 | exact | 250 | 249 | 2.82e-06 | 2.86e-06 | 3.512e+04 | 3.498e+04 | 0.332 | 0.92 | 239 | 0.342 |
| 32 (rung rejected) | SSPRK3 | exact | 8714 | 8713 | 1.27e-06 | 0.00396 | 2.661e+04 | 2.66e+04 | 0.438 | 1.88 | 8714 | 0.438 |
| 32 (rung rejected) | ETDRK4 | exact | 90 | 89 | 2.83e-06 | 2.96e-06 | 2.975e+04 | 2.985e+04 | 0.392 | 1.07 | 85 | 0.404 |
| 32 (rung rejected) | EXPRB43 | exact | 86 | 85 | 2.8e-06 | 2.93e-06 | 4.136e+04 | 4.174e+04 | 0.282 | 0.929 | 80 | 0.285 |
| 32 (rung rejected) | ROS3P | exact | 307 | 306 | 2.82e-06 | 2.85e-06 | 2.02e+04 | 2.013e+04 | 0.577 | 1.6 | 287 | 0.615 |
| 32 (rung rejected) | BDF4 | exact | 222 | 221 | 2.8e-06 | 2.85e-06 | 1.506e+04 | 1.499e+04 | 0.774 | 2.15 | 220 | 0.781 |
| 48 | ARK3 | exact | 175 | 174 | 8.63e-06 | 8.78e-06 | 2774 | 2758 | 4.97 | 10.8 | 162 | 5.38 |
| 48 | ARK3-NI | exact | 175 | 174 | 8.63e-06 | 8.78e-06 | 8835 | 8785 | 1.56 | 2.82 | 162 | 1.69 |
| 48 | SDIRK3 | exact | 173 | 172 | 8.51e-06 | 8.66e-06 | 2.68e+04 | 2.665e+04 | 0.515 | 1 | 161 | 0.543 |
| 48 | SSPRK3 | exact | 8714 | 8713 | 1.27e-06 | 0.00396 | 2.661e+04 | 2.66e+04 | 0.518 | 1.56 | 8714 | 0.518 |
| 48 | ETDRK4 | exact | 69 | 68 | 8.25e-06 | 8.75e-06 | 2.695e+04 | 2.66e+04 | 0.512 | 1.01 | 62 | 0.524 |
| 48 | EXPRB43 | exact | 65 | 64 | 8.64e-06 | 9.19e-06 | 4.15e+04 | 4.385e+04 | 0.332 | 0.774 | 60 | 0.319 |
| 48 | ROS3P | exact | 205 | 204 | 8.63e-06 | 8.75e-06 | 1.485e+04 | 1.479e+04 | 0.929 | 1.81 | 187 | 1.01 |
| 48 | BDF4 | exact | 167 | 166 | 8.51e-06 | 8.71e-06 | 1.206e+04 | 1.199e+04 | 1.14 | 2.23 | 162 | 1.19 |
| 64 | ARK3 | exact | 287 | 286 | 2.07e-06 | 2.09e-06 | 4559 | 4543 | 2.22 | 6.41 | 263 | 2.42 |
| 64 | ARK3-NI | exact | 287 | 286 | 2.07e-06 | 2.09e-06 | 1.452e+04 | 1.447e+04 | 0.696 | 1.7 | 263 | 0.76 |
| 64 | SDIRK3 | exact | 277 | 276 | 2.08e-06 | 2.1e-06 | 3.856e+04 | 3.845e+04 | 0.262 | 0.669 | 257 | 0.28 |
| 64 | SSPRK3 | exact | 8714 | 8713 | 1.27e-06 | 0.00396 | 2.661e+04 | 2.66e+04 | 0.38 | 1.5 | 8714 | 0.38 |
| 64 | ETDRK4 | exact | 98 | 97 | 2.01e-06 | 2.1e-06 | 3.169e+04 | 3.141e+04 | 0.319 | 0.812 | 90 | 0.34 |
| 64 | EXPRB43 | exact | 93 | 92 | 2.04e-06 | 2.13e-06 | 3.725e+04 | 3.694e+04 | 0.271 | 0.812 | 84 | 0.242 |
| 64 | ROS3P | exact | 342 | 341 | 2.08e-06 | 2.1e-06 | 2.064e+04 | 2.058e+04 | 0.49 | 1.25 | 310 | 0.496 |
| 64 | BDF4 | exact | 240 | 239 | 2.06e-06 | 2.09e-06 | 1.63e+04 | 1.629e+04 | 0.62 | 1.59 | 232 | 0.642 |
| 96 | ARK3 | exact | 572 | 571 | 2.73e-07 | 2.74e-07 | 9102 | 9086 | 1.09 | 3.94 | 521 | 1.2 |
| 96 | ARK3-NI | exact | 572 | 571 | 2.73e-07 | 2.74e-07 | 2.899e+04 | 2.894e+04 | 0.344 | 1.02 | 521 | 0.377 |
| 96 | SDIRK3 | exact | 544 | 543 | 2.74e-07 | 2.75e-07 | 6.425e+04 | 6.428e+04 | 0.155 | 0.481 | 502 | 0.165 |
| 96 | SSPRK3 | exact | 8715 | 8714 | 2.02e-07 | 1.27e-06 | 2.661e+04 | 2.661e+04 | 0.375 | 1.79 | 8715 | 0.375 |
| 96 | ETDRK4 | exact | 162 | 161 | 2.69e-07 | 2.75e-07 | 4.049e+04 | 4.025e+04 | 0.246 | 0.766 | 152 | 0.262 |
| 96 | EXPRB43 | exact | 154 | 153 | 2.68e-07 | 2.75e-07 | 4.483e+04 | 4.457e+04 | 0.222 | 0.803 | 137 | 0.223 |
| 96 | ROS3P | exact | 691 | 690 | 2.74e-07 | 2.75e-07 | 3.711e+04 | 3.706e+04 | 0.269 | 0.832 | 622 | 0.296 |
| 96 | BDF4 | exact | 400 | 399 | 2.73e-07 | 2.76e-07 | 1.614e+04 | 1.61e+04 | 0.617 | 1.94 | 385 | 0.641 |
| 128 | ARK3 | exact | 926 | 925 | 6.55e-08 | 6.57e-08 | 1.474e+04 | 1.473e+04 | 0.718 | 2.72 | 841 | 0.79 |
| 128 | ARK3-NI | exact | 926 | 925 | 6.55e-08 | 6.57e-08 | 4.697e+04 | 4.692e+04 | 0.225 | 0.77 | 841 | 0.248 |
| 128 | SDIRK3 | exact | 876 | 875 | 6.55e-08 | 6.57e-08 | 9.569e+04 | 9.558e+04 | 0.111 | 0.389 | 805 | 0.119 |
| 128 | SSPRK3 | exact | 8716 | 8715 | 5.68e-08 | 2.02e-07 | 2.661e+04 | 2.661e+04 | 0.398 | 2.16 | 8716 | 0.398 |
| 128 | ETDRK4 | exact | 231 | 230 | 6.51e-08 | 6.63e-08 | 5.411e+04 | 5.395e+04 | 0.196 | 0.694 | 220 | 0.201 |
| 128 | EXPRB43 | exact | 219 | 218 | 6.51e-08 | 6.63e-08 | 4.926e+04 | 4.938e+04 | 0.215 | 0.87 | 195 | 0.212 |
| 128 | ROS3P | exact | 1125 | 1124 | 6.55e-08 | 6.57e-08 | 5.441e+04 | 5.435e+04 | 0.195 | 0.682 | 1010 | 0.216 |
| 128 | BDF4 | exact | 573 | 572 | 6.53e-08 | 6.58e-08 | 2.18e+04 | 2.177e+04 | 0.485 | 1.74 | 549 | 0.505 |

### Low-Mach heated gas (temperature equation), n = 0.7, M = 256
Final time T = 0.5. h_RK3 = 0.125. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 1 | 5.39e-05 | 7.57e-05 | 111.3 | 199.8 | 311.1 | 75% / 64% **flag** | 58 / 18 | 53 / 18 | 1 | 16 | 0.543 | 0.181 | rejected_regime |
| 8 | 0.0625 | 0.5 | 3e-06 | 4.86e-06 | 123.1 | 176.4 | 299.5 | 38% / 59% **flag** | 53 / 19 | 53 / 24 | 0 | 2.6 | 0.0898 | 0.178 | ok |
| 16 | 0.0312 | 0.25 | 1.88e-06 | 2.68e-06 | 291.2 | 156.9 | 448.1 | 19% / 35% | 74 / 45 | 82 / 58 | 0 | 2.38 | 0.0404 | 0.276 | ok |
| 32 | 0.0156 | 0.125 | 2.91e-07 | 3.95e-07 | 570.3 | 153.5 | 723.9 | 9.4% / 21% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0208 | 0.416 | ok |
| 64 | 0.00781 | 0.0625 | 1.92e-08 | 2.57e-08 | 1008 | 153.5 | 1162 | 4.7% / 13% | 183 / 155 | 240 / 216 | 0 | 1.52 | 0.0103 | 0.682 | ok |
| 128 | 0.00391 | 0.0312 | 7.73e-10 | 1.03e-09 | 1777 | 153.5 | 1931 | 2.3% / 8% | 300 / 272 | 421 / 397 | 0 | 1.17 | 0.00428 | 1.14 | ok |
| 256 | 0.00195 | 0.0156 | 3.11e-11 | 3.92e-11 | 3321 | 133.6 | 3455 | 1.2% / 3.9% | 532 / 507 | 781 / 760 | 0 | 1 | – | 2.04 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 18 | 17 | 4.93e-05 | 5.46e-05 | 131.1 | 123.4 | 0.849 | 2.09 | 17 | 0.902 |
| 4 (rung rejected) | ARK3-NI | exact | 18 | 17 | 5.02e-05 | 5.56e-05 | 545 | 514.6 | 0.204 | 0.417 | 17 | 0.216 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.03e-05 | 5.81e-05 | 1742 | 1726 | 0.0639 | 0.211 | 16 | 0.0639 |
| 4 (rung rejected) | SSPRK3 | exact | 20 | 19 | 4.86e-05 | 5.55e-05 | 57.42 | 54.4 | 1.94 | 5.63 | 19 | 2.05 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.07e-05 | 6.14e-05 | 433 | 367.5 | 0.257 | 0.483 | 7 | 0.257 |
| 4 (rung rejected) | EXPRB43 | ladder floor | 4 | – | 4.91e-05 | – | 1499 | – | ≥ 0.0742 | ≥ 0.159 | 5 | 0.0608 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.21e-05 | 5.68e-05 | 1147 | 1121 | 0.097 | 0.328 | 30 | 0.0993 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.21e-05 | 5.68e-05 | 974.5 | 955 | 0.114 | 0.424 | 37 | 0.114 |
| 8 | ARK3 | exact | 60 | 59 | 2.93e-06 | 3.07e-06 | 454.9 | 447.2 | 0.271 | 0.759 | 56 | 0.29 |
| 8 | ARK3-NI | exact | 60 | 59 | 2.97e-06 | 3.1e-06 | 1765 | 1735 | 0.0698 | 0.143 | 56 | 0.0743 |
| 8 | SDIRK3 | exact | 49 | 48 | 2.94e-06 | 3.11e-06 | 3895 | 3806 | 0.0316 | 0.0995 | 47 | 0.033 |
| 8 | SSPRK3 | exact | 56 | 55 | 2.92e-06 | 3.07e-06 | 166.2 | 163.2 | 0.741 | 2.76 | 52 | 0.799 |
| 8 | ETDRK4 | exact | 17 | 16 | 2.45e-06 | 3.03e-06 | 855.5 | 814.9 | 0.144 | 0.298 | 16 | 0.151 |
| 8 | EXPRB43 | exact | 8 | 7 | 2.51e-06 | 4.11e-06 | 2776 | 2453 | 0.0444 | 0.119 | 8 | 0.0444 |
| 8 | ROS3P | exact | 87 | 86 | 2.94e-06 | 3.04e-06 | 2721 | 2693 | 0.0453 | 0.136 | 81 | 0.0485 |
| 8 | BDF4 | exact | 86 | 85 | 2.94e-06 | 3.07e-06 | 1674 | 1661 | 0.0736 | 0.238 | 82 | 0.0761 |
| 16 | ARK3 | exact | 71 | 70 | 1.86e-06 | 1.94e-06 | 539.7 | 532 | 0.54 | 0.957 | 70 | 0.547 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.81e-06 | 1.88e-06 | 2070 | 2046 | 0.141 | 0.192 | 70 | 0.144 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.85e-06 | 1.94e-06 | 4540 | 4474 | 0.0641 | 0.133 | 58 | 0.0641 |
| 16 | SSPRK3 | exact | 66 | 65 | 1.83e-06 | 1.91e-06 | 196.4 | 193.4 | 1.48 | 3.72 | 63 | 1.55 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.66e-06 | 2.01e-06 | 945.2 | 897 | 0.308 | 0.422 | 19 | 0.308 |
| 16 | EXPRB43 | exact | 14 | 13 | 1.77e-06 | 2.01e-06 | 4840 | 4482 | 0.0602 | 0.13 | 11 | 0.0768 |
| 16 | ROS3P | exact | 102 | 101 | 1.85e-06 | 1.91e-06 | 3184 | 3152 | 0.0914 | 0.193 | 99 | 0.0942 |
| 16 | BDF4 | exact | 98 | 97 | 1.83e-06 | 1.9e-06 | 1858 | 1840 | 0.157 | 0.333 | 96 | 0.16 |
| 32 | ARK3 | exact | 138 | 137 | 2.9e-07 | 2.96e-07 | 1056 | 1049 | 0.54 | 0.802 | 138 | 0.54 |
| 32 | ARK3-NI | exact | 139 | 138 | 2.86e-07 | 2.92e-07 | 3592 | 3573 | 0.159 | 0.175 | 138 | 0.16 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.85e-07 | 2.92e-07 | 7737 | 7692 | 0.0737 | 0.12 | 113 | 0.073 |
| 32 | SSPRK3 | exact | 125 | 124 | 2.86e-07 | 2.93e-07 | 374.7 | 371.7 | 1.52 | 3.04 | 122 | 1.56 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.77e-07 | 3.13e-07 | 1412 | 1373 | 0.404 | 0.457 | 31 | 0.404 |
| 32 | EXPRB43 | exact | 28 | 27 | 2.86e-07 | 3.2e-07 | 9690 | 9343 | 0.0589 | 0.114 | 27 | 0.061 |
| 32 | ROS3P | exact | 193 | 192 | 2.87e-07 | 2.92e-07 | 5291 | 5263 | 0.108 | 0.177 | 191 | 0.109 |
| 32 | BDF4 | exact | 161 | 160 | 2.87e-07 | 2.94e-07 | 2938 | 2915 | 0.194 | 0.315 | 161 | 0.194 |
| 64 | ARK3 | exact | 351 | 350 | 1.91e-08 | 1.93e-08 | 2698 | 2691 | 0.374 | 0.527 | 351 | 0.374 |
| 64 | ARK3-NI | exact | 352 | 351 | 1.92e-08 | 1.93e-08 | 8015 | 7992 | 0.126 | 0.134 | 352 | 0.126 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.91e-08 | 1.93e-08 | 1.568e+04 | 1.572e+04 | 0.0643 | 0.0976 | 286 | 0.0649 |
| 64 | SSPRK3 | exact | 312 | 311 | 1.91e-08 | 1.93e-08 | 939.9 | 936.9 | 1.07 | 2.17 | 308 | 1.09 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.84e-08 | 1.96e-08 | 2673 | 2635 | 0.377 | 0.422 | 63 | 0.377 |
| 64 | EXPRB43 | exact | 62 | 61 | 1.87e-08 | 1.98e-08 | 2.143e+04 | 2.108e+04 | 0.0471 | 0.095 | 60 | 0.0486 |
| 64 | ROS3P | exact | 481 | 480 | 1.91e-08 | 1.92e-08 | 1.227e+04 | 1.227e+04 | 0.0822 | 0.125 | 479 | 0.0823 |
| 64 | BDF4 | exact | 326 | 325 | 1.9e-08 | 1.93e-08 | 5903 | 5894 | 0.171 | 0.258 | 327 | 0.17 |
| 128 | ARK3 | exact | 1036 | 1035 | 7.72e-10 | 7.74e-10 | 7980 | 7972 | 0.223 | 0.3 | 1037 | 0.222 |
| 128 | ARK3-NI | exact | 1039 | 1038 | 7.72e-10 | 7.74e-10 | 2.369e+04 | 2.367e+04 | 0.075 | 0.0766 | 1040 | 0.0749 |
| 128 | SDIRK3 | exact | 830 | 829 | 7.72e-10 | 7.75e-10 | 4.22e+04 | 4.214e+04 | 0.0421 | 0.0606 | 842 | 0.0416 |
| 128 | SSPRK3 | exact | 916 | 915 | 7.71e-10 | 7.73e-10 | 2765 | 2762 | 0.643 | 1.29 | 903 | 0.652 |
| 128 | ETDRK4 | exact | 142 | 141 | 7.6e-10 | 7.81e-10 | 5897 | 5857 | 0.301 | 0.33 | 143 | 0.299 |
| 128 | EXPRB43 | exact | 145 | 144 | 7.65e-10 | 7.86e-10 | 5.019e+04 | 4.984e+04 | 0.0354 | 0.0697 | 142 | 0.0362 |
| 128 | ROS3P | exact | 1407 | 1406 | 7.72e-10 | 7.73e-10 | 3.28e+04 | 3.278e+04 | 0.0542 | 0.0793 | 1402 | 0.0544 |
| 128 | BDF4 | exact | 738 | 737 | 7.69e-10 | 7.73e-10 | 1.308e+04 | 1.308e+04 | 0.136 | 0.193 | 740 | 0.135 |
| 256 | ARK3 | exact | 3033 | 3032 | 3.11e-11 | 3.11e-11 | 2.338e+04 | 2.337e+04 | 0.142 | 0.185 | 3096 | 0.139 |
| 256 | ARK3-NI | exact | 3043 | 3042 | 3.11e-11 | 3.11e-11 | 6.937e+04 | 6.935e+04 | 0.0479 | 0.0472 | 3106 | 0.0469 |
| 256 | SDIRK3 | exact | 2430 | 2429 | 3.1e-11 | 3.11e-11 | 1.1700e+05 | 1.1696e+05 | 0.0284 | 0.0393 | 2513 | 0.0275 |
| 256 | SSPRK3 | exact nm | 2680 | 2679 | 3.1e-11 | 3.11e-11 | 8096 | 8093 | 0.41 | 0.809 | 2692 | 0.408 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.1e-11 | 3.14e-11 | 1.234e+04 | 1.231e+04 | 0.269 | 0.293 | 325 | 0.264 |
| 256 | EXPRB43 | exact | 330 | 329 | 3.1e-11 | 3.14e-11 | 1.1467e+05 | 1.1432e+05 | 0.029 | 0.0561 | 327 | 0.0292 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.11e-11 | 3.11e-11 | 9.572e+04 | 9.569e+04 | 0.0347 | 0.0481 | 4185 | 0.0342 |
| 256 | BDF4 | exact | 1658 | 1657 | 3.11e-11 | 3.11e-11 | 2.797e+04 | 2.795e+04 | 0.119 | 0.161 | 1685 | 0.117 |

### Low-Mach heated gas (temperature equation), n = 0.7, M = 512
Final time T = 0.5. h_RK3 = 0.125. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 1 | 5.37e-05 | 7.54e-05 | 276.2 | 220 | 496.2 | 75% / 44% **flag** | 87 / 47 | 80 / 45 | 1 | 43 | 0.203 | 0.308 | rejected_regime |
| 8 | 0.0625 | 0.5 | 2.94e-06 | 4.75e-06 | 268.8 | 195.7 | 464.5 | 38% / 42% **flag** | 77 / 43 | 76 / 47 | 1 | 7.4 | 0.111 | 0.278 | ok |
| 16 | 0.0312 | 0.25 | 1.87e-06 | 2.68e-06 | 1783 | 175.4 | 1959 | 19% / 9% | 274 / 244 | 280 / 256 | 1 | 17.5 | 0.0417 | 1.2 | ok |
| 32 | 0.0156 | 0.125 | 2.91e-07 | 3.95e-07 | 654.9 | 171.9 | 826.8 | 9.4% / 21% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0208 | 0.489 | ok |
| 64 | 0.00781 | 0.0625 | 1.92e-08 | 2.57e-08 | 1158 | 171.9 | 1330 | 4.7% / 13% | 183 / 155 | 240 / 216 | 0 | 1.52 | 0.0103 | 0.799 | ok |
| 128 | 0.00391 | 0.0312 | 7.84e-10 | 1.04e-09 | 2049 | 171.9 | 2221 | 2.3% / 7.7% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 1.34 | ok |
| 256 | 0.00195 | 0.0156 | 3.11e-11 | 3.92e-11 | 3816 | 149.2 | 3965 | 1.2% / 3.8% | 532 / 507 | 781 / 760 | 0 | 1 | – | 2.45 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 18 | 17 | 4.93e-05 | 5.46e-05 | 145.9 | 137.3 | 1.89 | 2.85 | 17 | 2.01 |
| 4 (rung rejected) | ARK3-NI | exact | 18 | 17 | 5.02e-05 | 5.56e-05 | 657.1 | 621.8 | 0.42 | 0.543 | 18 | 0.42 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.04e-05 | 5.81e-05 | 1976 | 1947 | 0.14 | 0.292 | 16 | 0.14 |
| 4 (rung rejected) | SSPRK3 | exact | 114 | 113 | 1.32e-05 | 0.000314 | 341.7 | 338.7 | 0.808 | 1.78 | 114 | 0.808 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.07e-05 | 6.14e-05 | 406.5 | 354.7 | 0.679 | 0.738 | 7 | 0.679 |
| 4 (rung rejected) | EXPRB43 | ladder floor | 4 | – | 4.92e-05 | – | 2681 | – | ≥ 0.103 | ≥ 0.124 | 5 | 0.082 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.21e-05 | 5.68e-05 | 1245 | 1219 | 0.222 | 0.484 | 30 | 0.227 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.21e-05 | 5.68e-05 | 1103 | 1090 | 0.25 | 0.583 | 37 | 0.25 |
| 8 | ARK3 | exact | 61 | 60 | 2.81e-06 | 2.94e-06 | 514.8 | 506.3 | 0.522 | 0.91 | 56 | 0.57 |
| 8 | ARK3-NI | exact | 61 | 60 | 2.84e-06 | 2.97e-06 | 2211 | 2177 | 0.122 | 0.17 | 57 | 0.13 |
| 8 | SDIRK3 | exact | 50 | 49 | 2.79e-06 | 2.94e-06 | 4578 | 4494 | 0.0587 | 0.123 | 47 | 0.0622 |
| 8 | SSPRK3 | exact | 117 | 116 | 2.45e-06 | 7.61e-06 | 350.8 | 347.8 | 0.766 | 1.57 | 120 | 0.747 |
| 8 | ETDRK4 | exact | 17 | 16 | 2.45e-06 | 3.03e-06 | 846.4 | 805.4 | 0.318 | 0.391 | 16 | 0.334 |
| 8 | EXPRB43 | exact | 8 | 7 | 2.51e-06 | 4.11e-06 | 5458 | 4770 | 0.0493 | 0.0803 | 8 | 0.0493 |
| 8 | ROS3P | exact | 88 | 87 | 2.84e-06 | 2.94e-06 | 2996 | 2961 | 0.0897 | 0.174 | 82 | 0.0961 |
| 8 | BDF4 | exact | 87 | 86 | 2.82e-06 | 2.94e-06 | 1856 | 1842 | 0.145 | 0.303 | 82 | 0.151 |
| 16 | ARK3 | exact | 71 | 70 | 1.86e-06 | 1.94e-06 | 600.6 | 592.1 | 2.97 | 3.27 | 70 | 3.01 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.81e-06 | 1.88e-06 | 2563 | 2536 | 0.696 | 0.627 | 70 | 0.712 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.85e-06 | 1.94e-06 | 5258 | 5179 | 0.339 | 0.441 | 58 | 0.339 |
| 16 | SSPRK3 | exact | 118 | 117 | 1.69e-06 | 2.45e-06 | 353.8 | 350.8 | 5.04 | 7.39 | 120 | 4.96 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.66e-06 | 2.01e-06 | 936.3 | 893.8 | 1.9 | 1.4 | 19 | 1.9 |
| 16 | EXPRB43 | exact | 14 | 13 | 1.77e-06 | 2.01e-06 | 9797 | 9080 | 0.182 | 0.236 | 11 | 0.234 |
| 16 | ROS3P | exact | 102 | 101 | 1.86e-06 | 1.91e-06 | 3466 | 3431 | 0.515 | 0.707 | 99 | 0.53 |
| 16 | BDF4 | exact | 98 | 97 | 1.83e-06 | 1.9e-06 | 2047 | 2026 | 0.871 | 1.18 | 96 | 0.889 |
| 32 | ARK3 | exact | 138 | 137 | 2.9e-07 | 2.96e-07 | 1176 | 1167 | 0.557 | 0.775 | 138 | 0.557 |
| 32 | ARK3-NI | exact | 139 | 138 | 2.86e-07 | 2.92e-07 | 4333 | 4306 | 0.151 | 0.158 | 138 | 0.152 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.85e-07 | 2.92e-07 | 9056 | 8976 | 0.0723 | 0.11 | 113 | 0.0718 |
| 32 | SSPRK3 | exact | 125 | 124 | 2.86e-07 | 2.95e-07 | 375 | 372 | 1.75 | 2.87 | 125 | 1.75 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.77e-07 | 3.13e-07 | 1415 | 1376 | 0.463 | 0.446 | 31 | 0.463 |
| 32 | EXPRB43 | exact | 28 | 27 | 2.86e-07 | 3.2e-07 | 2.002e+04 | 1.928e+04 | 0.0327 | 0.0551 | 27 | 0.034 |
| 32 | ROS3P | exact | 193 | 192 | 2.87e-07 | 2.92e-07 | 5766 | 5736 | 0.114 | 0.167 | 191 | 0.115 |
| 32 | BDF4 | exact | 161 | 160 | 2.87e-07 | 2.94e-07 | 3399 | 3378 | 0.193 | 0.292 | 161 | 0.193 |
| 64 | ARK3 | exact | 351 | 350 | 1.92e-08 | 1.93e-08 | 3003 | 2995 | 0.386 | 0.504 | 351 | 0.386 |
| 64 | ARK3-NI | exact | 352 | 351 | 1.92e-08 | 1.93e-08 | 9656 | 9628 | 0.12 | 0.124 | 352 | 0.12 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.91e-08 | 1.93e-08 | 1.791e+04 | 1.794e+04 | 0.0647 | 0.0904 | 286 | 0.0656 |
| 64 | SSPRK3 | exact | 312 | 311 | 1.92e-08 | 1.93e-08 | 940.5 | 937.5 | 1.23 | 1.91 | 308 | 1.25 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.84e-08 | 1.96e-08 | 2675 | 2634 | 0.433 | 0.416 | 63 | 0.433 |
| 64 | EXPRB43 | exact | 62 | 61 | 1.87e-08 | 1.98e-08 | 4.465e+04 | 4.393e+04 | 0.0259 | 0.0442 | 60 | 0.0268 |
| 64 | ROS3P | exact | 481 | 480 | 1.91e-08 | 1.93e-08 | 1.339e+04 | 1.337e+04 | 0.0865 | 0.12 | 479 | 0.0867 |
| 64 | BDF4 | exact | 326 | 325 | 1.9e-08 | 1.93e-08 | 6737 | 6727 | 0.172 | 0.24 | 327 | 0.172 |
| 128 | ARK3 | exact | 1031 | 1030 | 7.83e-10 | 7.86e-10 | 8838 | 8830 | 0.232 | 0.289 | 1033 | 0.231 |
| 128 | ARK3-NI | exact | 1034 | 1033 | 7.83e-10 | 7.86e-10 | 2.841e+04 | 2.838e+04 | 0.0721 | 0.0717 | 1036 | 0.072 |
| 128 | SDIRK3 | exact | 826 | 825 | 7.84e-10 | 7.86e-10 | 4.554e+04 | 4.548e+04 | 0.045 | 0.0595 | 838 | 0.0444 |
| 128 | SSPRK3 | exact | 911 | 910 | 7.84e-10 | 7.86e-10 | 2752 | 2749 | 0.745 | 1.1 | 899 | 0.754 |
| 128 | ETDRK4 | exact | 141 | 140 | 7.82e-10 | 8.04e-10 | 5785 | 5745 | 0.354 | 0.344 | 142 | 0.352 |
| 128 | EXPRB43 | exact | 145 | 144 | 7.65e-10 | 7.86e-10 | 1.0517e+05 | 1.0445e+05 | 0.0195 | 0.0337 | 141 | 0.02 |
| 128 | ROS3P | exact | 1400 | 1399 | 7.84e-10 | 7.85e-10 | 3.564e+04 | 3.562e+04 | 0.0575 | 0.0765 | 1396 | 0.0576 |
| 128 | BDF4 | exact | 735 | 734 | 7.82e-10 | 7.86e-10 | 1.467e+04 | 1.465e+04 | 0.14 | 0.184 | 737 | 0.139 |
| 256 | ARK3 | exact | 3033 | 3032 | 3.11e-11 | 3.11e-11 | 2.602e+04 | 2.601e+04 | 0.147 | 0.181 | 3096 | 0.144 |
| 256 | ARK3-NI | exact | 3043 | 3042 | 3.11e-11 | 3.11e-11 | 8.362e+04 | 8.359e+04 | 0.0456 | 0.044 | 3106 | 0.0447 |
| 256 | SDIRK3 | exact | 2430 | 2429 | 3.11e-11 | 3.11e-11 | 1.2638e+05 | 1.2633e+05 | 0.0302 | 0.0392 | 2513 | 0.0292 |
| 256 | SSPRK3 | exact | 2678 | 2677 | 3.11e-11 | 3.12e-11 | 8096 | 8092 | 0.471 | 0.691 | 2692 | 0.469 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.11e-11 | 3.14e-11 | 1.223e+04 | 1.219e+04 | 0.312 | 0.3 | 325 | 0.306 |
| 256 | EXPRB43 | exact | 330 | 329 | 3.1e-11 | 3.14e-11 | 2.3980e+05 | 2.3907e+05 | 0.0159 | 0.0266 | 327 | 0.0161 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.11e-11 | 3.11e-11 | 1.0453e+05 | 1.0451e+05 | 0.0365 | 0.0472 | 4185 | 0.0359 |
| 256 | BDF4 | exact | 1658 | 1657 | 3.11e-11 | 3.11e-11 | 3.317e+04 | 3.316e+04 | 0.115 | 0.151 | 1685 | 0.113 |

### Low-Mach heated gas (temperature equation), n = 0.7, M = 1024
Final time T = 0.5. h_RK3 = 0.001592. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024.json`. not run in this job: EXPRB43.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 78.5 | 5.38e-05 | 7.54e-05 | 569.1 | 229.6 | 798.7 | 75% / 29% **flag** | 151 / 111 | 144 / 109 | 1 | 107 | 0.442 | 1.86 | rejected_regime |
| 8 | 0.0625 | 39.2 | 2.32e-06 | 3.69e-06 | 945 | 206.3 | 1151 | 38% / 18% **flag** | 201 / 165 | 196 / 167 | 3 | 31.4 | 0.5 | 2.07 | rejected_regime |
| 16 | 0.0312 | 19.6 | 1.87e-06 | 2.66e-06 | 2764 | 186.9 | 2950 | 19% / 6.3% | 379 / 347 | 381 / 357 | 3 | 25.2 | 0.842 | 4.79 | ok |
| 32 | 0.0156 | 9.81 | 2.91e-07 | 3.95e-07 | 1050 | 183.6 | 1234 | 9.4% / 15% | 157 / 129 | 182 / 158 | 0 | 3.41 | 0.579 | 3.98 | ok |
| 64 | 0.00781 | 4.91 | 1.92e-08 | 2.57e-08 | 1284 | 183.6 | 1468 | 4.7% / 13% | 184 / 156 | 241 / 217 | 0 | 1.54 | 0.0103 | 6.12 | ok |
| 128 | 0.00391 | 2.45 | 7.84e-10 | 1.04e-09 | 2258 | 183.6 | 2442 | 2.3% / 7.5% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 10.3 | ok |
| 256 | 0.00195 | 1.23 | 3.11e-11 | 3.92e-11 | 4206 | 158.6 | 4365 | 1.2% / 3.6% | 532 / 507 | 781 / 760 | 0 | 1 | – | 19.3 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 18 | 17 | 4.93e-05 | 5.46e-05 | 162.8 | 153.2 | 3.5 | 13 | 17 | 3.71 |
| 4 (rung rejected) | ARK3-NI | exact | 18 | 17 | 5.02e-05 | 5.57e-05 | 818.8 | 774.5 | 0.695 | 2.37 | 18 | 0.695 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.04e-05 | 5.81e-05 | 1745 | 1723 | 0.326 | 1.43 | 16 | 0.326 |
| 4 (rung rejected) | SSPRK3 | exact | 608 | 607 | 2.49e-05 | 9.45e-05 | 1834 | 1831 | 0.31 | 2.26 | 610 | 0.309 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.07e-05 | 6.14e-05 | 390.7 | 334.2 | 1.46 | 3.91 | 7 | 1.46 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.21e-05 | 5.68e-05 | 1140 | 1115 | 0.499 | 2.27 | 30 | 0.51 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.21e-05 | 5.68e-05 | 1019 | 1024 | 0.558 | 2.8 | 37 | 0.558 |
| 8 (rung rejected) | ARK3 | exact | 66 | 65 | 2.27e-06 | 2.37e-06 | 622.4 | 612.8 | 1.52 | 5.01 | 62 | 1.62 |
| 8 (rung rejected) | ARK3-NI | exact | 66 | 65 | 2.3e-06 | 2.39e-06 | 2815 | 2777 | 0.336 | 0.876 | 62 | 0.356 |
| 8 (rung rejected) | SDIRK3 | exact | 54 | 53 | 2.25e-06 | 2.37e-06 | 4590 | 4511 | 0.206 | 0.657 | 51 | 0.218 |
| 8 (rung rejected) | SSPRK3 | exact | 618 | 617 | 1.45e-06 | 7.17e-06 | 1864 | 1861 | 0.507 | 2.48 | 625 | 0.501 |
| 8 (rung rejected) | ETDRK4 | exact | 18 | 17 | 2.01e-06 | 2.45e-06 | 838.9 | 806.6 | 1.13 | 2.52 | 17 | 1.17 |
| 8 (rung rejected) | ROS3P | exact | 95 | 94 | 2.28e-06 | 2.35e-06 | 2993 | 2965 | 0.316 | 1.01 | 89 | 0.337 |
| 8 (rung rejected) | BDF4 | exact | 92 | 91 | 2.3e-06 | 2.4e-06 | 1929 | 1906 | 0.49 | 1.62 | 88 | 0.503 |
| 16 | ARK3 | exact | 71 | 70 | 1.86e-06 | 1.94e-06 | 670.2 | 660.7 | 4.12 | 10.8 | 70 | 4.18 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.81e-06 | 1.88e-06 | 3051 | 3016 | 0.906 | 1.86 | 70 | 0.928 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.85e-06 | 1.94e-06 | 4926 | 4847 | 0.561 | 1.41 | 58 | 0.561 |
| 16 | SSPRK3 | exact | 618 | 617 | 1.45e-06 | 7.17e-06 | 1864 | 1861 | 1.48 | 5.75 | 625 | 1.47 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.66e-06 | 2.01e-06 | 882.9 | 838.9 | 3.13 | 5.6 | 19 | 3.13 |
| 16 | ROS3P | exact | 102 | 101 | 1.86e-06 | 1.91e-06 | 3211 | 3179 | 0.861 | 2.22 | 100 | 0.878 |
| 16 | BDF4 | exact | 98 | 97 | 1.83e-06 | 1.9e-06 | 2052 | 2031 | 1.35 | 3.52 | 97 | 1.36 |
| 32 | ARK3 | exact | 138 | 137 | 2.9e-07 | 2.96e-07 | 1312 | 1302 | 0.8 | 4.78 | 138 | 0.8 |
| 32 | ARK3-NI | exact | 139 | 138 | 2.87e-07 | 2.93e-07 | 5221 | 5211 | 0.201 | 0.928 | 138 | 0.201 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.85e-07 | 2.92e-07 | 8705 | 8618 | 0.121 | 0.689 | 113 | 0.12 |
| 32 | SSPRK3 | exact | 626 | 625 | 2.55e-07 | 4.66e-07 | 1888 | 1885 | 0.556 | 4.63 | 627 | 0.555 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.77e-07 | 3.13e-07 | 1393 | 1351 | 0.754 | 3.13 | 31 | 0.754 |
| 32 | ROS3P | exact | 193 | 192 | 2.87e-07 | 2.92e-07 | 5392 | 5363 | 0.195 | 1.1 | 191 | 0.197 |
| 32 | BDF4 | exact | 161 | 160 | 2.88e-07 | 2.94e-07 | 3396 | 3376 | 0.309 | 1.77 | 161 | 0.309 |
| 64 | ARK3 | exact | 351 | 350 | 1.92e-08 | 1.93e-08 | 3351 | 3342 | 0.383 | 2.94 | 351 | 0.383 |
| 64 | ARK3-NI | exact | 352 | 351 | 1.92e-08 | 1.93e-08 | 1.145e+04 | 1.141e+04 | 0.112 | 0.69 | 352 | 0.112 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.91e-08 | 1.93e-08 | 1.733e+04 | 1.734e+04 | 0.0741 | 0.529 | 286 | 0.0751 |
| 64 | SSPRK3 | exact nm | 627 | 626 | 4.43e-09 | 2.55e-07 | 1891 | 1888 | 0.679 | 7.08 | 627 | 0.679 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.84e-08 | 1.96e-08 | 2721 | 2676 | 0.472 | 2.61 | 63 | 0.472 |
| 64 | ROS3P | exact | 481 | 480 | 1.91e-08 | 1.93e-08 | 1.258e+04 | 1.257e+04 | 0.102 | 0.725 | 479 | 0.102 |
| 64 | BDF4 | exact | 326 | 325 | 1.91e-08 | 1.93e-08 | 6777 | 6762 | 0.189 | 1.36 | 326 | 0.189 |
| 128 | ARK3 | exact | 1031 | 1030 | 7.84e-10 | 7.86e-10 | 9862 | 9853 | 0.229 | 1.7 | 1033 | 0.229 |
| 128 | ARK3-NI | exact | 1034 | 1033 | 7.83e-10 | 7.86e-10 | 3.368e+04 | 3.365e+04 | 0.0671 | 0.403 | 1036 | 0.0669 |
| 128 | SDIRK3 | exact | 826 | 825 | 7.84e-10 | 7.87e-10 | 4.423e+04 | 4.418e+04 | 0.0511 | 0.347 | 838 | 0.0503 |
| 128 | SSPRK3 | exact | 911 | 910 | 7.84e-10 | 7.86e-10 | 2749 | 2746 | 0.821 | 8.22 | 899 | 0.832 |
| 128 | ETDRK4 | exact | 141 | 140 | 7.82e-10 | 8.04e-10 | 5992 | 5949 | 0.377 | 2.08 | 142 | 0.374 |
| 128 | ROS3P | exact | 1400 | 1399 | 7.84e-10 | 7.86e-10 | 3.377e+04 | 3.375e+04 | 0.0669 | 0.456 | 1396 | 0.0671 |
| 128 | BDF4 | exact | 735 | 734 | 7.82e-10 | 7.86e-10 | 1.484e+04 | 1.481e+04 | 0.152 | 0.95 | 737 | 0.152 |
| 256 | ARK3 | exact | 3033 | 3032 | 3.11e-11 | 3.11e-11 | 2.903e+04 | 2.902e+04 | 0.145 | 1.08 | 3096 | 0.142 |
| 256 | ARK3-NI | exact | 3043 | 3042 | 3.11e-11 | 3.11e-11 | 9.914e+04 | 9.911e+04 | 0.0424 | 0.254 | 3106 | 0.0416 |
| 256 | SDIRK3 | exact | 2430 | 2429 | 3.11e-11 | 3.11e-11 | 1.2332e+05 | 1.2327e+05 | 0.0341 | 0.237 | 2513 | 0.033 |
| 256 | SSPRK3 | exact | 2678 | 2677 | 3.11e-11 | 3.12e-11 | 8088 | 8085 | 0.52 | 5.27 | 2692 | 0.517 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.11e-11 | 3.14e-11 | 1.27e+04 | 1.266e+04 | 0.331 | 1.93 | 325 | 0.325 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.11e-11 | 3.11e-11 | 9.907e+04 | 9.904e+04 | 0.0425 | 0.291 | 4185 | 0.0418 |
| 256 | BDF4 | exact | 1658 | 1657 | 3.11e-11 | 3.11e-11 | 3.165e+04 | 3.163e+04 | 0.133 | 0.829 | 1685 | 0.131 |

### Low-Mach heated gas (temperature equation), n = 0.7, M = 2048
Final time T = 0.5. h_RK3 = 0.001351. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M2048.json`. not run in this job: EXPRB43.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 92.5 | 5.35e-05 | 7.5e-05 | 504.1 | 588.2 | 1092 | 75% / 54% **flag** | 165 / 71 | 157 / 69 | 1 | 67 | 0.22 | 2.17 | rejected_regime |
| 8 | 0.0625 | 46.2 | 2.34e-06 | 3.72e-06 | 1162 | 263.3 | 1425 | 38% / 18% **flag** | 211 / 175 | 205 / 176 | 3 | 33 | 0.362 | 2.53 | rejected_regime |
| 16 | 0.0312 | 23.1 | 1.86e-06 | 2.66e-06 | 2711 | 240.5 | 2952 | 19% / 8.1% | 292 / 261 | 296 / 272 | 2 | 18.8 | 0.745 | 4.25 | ok |
| 32 | 0.0156 | 11.6 | 2.92e-07 | 3.95e-07 | 1355 | 236.6 | 1592 | 9.4% / 15% | 154 / 126 | 179 / 155 | 0 | 3.31 | 0.537 | 3.83 | ok |
| 64 | 0.00781 | 5.78 | 1.93e-08 | 2.58e-08 | 1951 | 236.6 | 2188 | 4.7% / 11% | 208 / 180 | 265 / 241 | 0 | 1.93 | 0.0105 | 6.56 | ok |
| 128 | 0.00391 | 2.89 | 7.84e-10 | 1.04e-09 | 2983 | 236.6 | 3219 | 2.3% / 7.4% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 11.2 | ok |
| 256 | 0.00195 | 1.45 | 3.11e-11 | 3.92e-11 | 5556 | 203.8 | 5759 | 1.2% / 3.5% | 532 / 507 | 781 / 760 | 0 | 1 | – | 21.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 18 | 17 | 4.93e-05 | 5.47e-05 | 198.8 | 187.1 | 2.54 | 10.2 | 18 | 2.54 |
| 4 (rung rejected) | ARK3-NI | exact | 18 | 17 | 5.02e-05 | 5.57e-05 | 1082 | 1021 | 0.466 | 1.82 | 18 | 0.466 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.04e-05 | 5.82e-05 | 2318 | 2262 | 0.217 | 1.17 | 16 | 0.217 |
| 4 (rung rejected) | SSPRK3 | exact nm | 2736 | 2735 | 3.34e-05 | 0.000178 | 8284 | 8281 | 0.0608 | 0.439 | 2734 | 0.0609 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.07e-05 | 6.14e-05 | 458.2 | 391.8 | 1.1 | 3.14 | 7 | 1.1 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.21e-05 | 5.68e-05 | 1542 | 1509 | 0.327 | 1.94 | 30 | 0.334 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.21e-05 | 5.68e-05 | 1372 | 1374 | 0.367 | 2.12 | 37 | 0.367 |
| 8 (rung rejected) | ARK3 | exact | 66 | 65 | 2.27e-06 | 2.37e-06 | 760.3 | 748.6 | 1.53 | 4.07 | 62 | 1.63 |
| 8 (rung rejected) | ARK3-NI | exact | 66 | 65 | 2.3e-06 | 2.39e-06 | 3709 | 3661 | 0.313 | 0.714 | 62 | 0.332 |
| 8 (rung rejected) | SDIRK3 | exact | 54 | 53 | 2.25e-06 | 2.37e-06 | 6113 | 5974 | 0.19 | 0.593 | 51 | 0.202 |
| 8 (rung rejected) | SSPRK3 | exact nm | 2734 | 2733 | 1.74e-06 | 0.000257 | 8278 | 8275 | 0.14 | 0.509 | 2763 | 0.139 |
| 8 (rung rejected) | ETDRK4 | exact | 18 | 17 | 2.01e-06 | 2.46e-06 | 1015 | 961.3 | 1.14 | 1.95 | 17 | 1.21 |
| 8 (rung rejected) | ROS3P | exact | 95 | 94 | 2.28e-06 | 2.35e-06 | 4050 | 4011 | 0.287 | 0.88 | 89 | 0.306 |
| 8 (rung rejected) | BDF4 | exact | 92 | 91 | 2.3e-06 | 2.4e-06 | 2660 | 2635 | 0.437 | 1.37 | 88 | 0.448 |
| 16 | ARK3 | exact | 71 | 70 | 1.86e-06 | 1.94e-06 | 818.8 | 807.1 | 3.31 | 6.37 | 70 | 3.36 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.81e-06 | 1.88e-06 | 4021 | 3975 | 0.674 | 1.11 | 70 | 0.691 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.85e-06 | 1.94e-06 | 6549 | 6441 | 0.414 | 0.934 | 58 | 0.414 |
| 16 | SSPRK3 | exact nm | 2734 | 2733 | 1.74e-06 | 0.000257 | 8278 | 8275 | 0.327 | 0.856 | 2754 | 0.325 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.66e-06 | 2.01e-06 | 1060 | 1015 | 2.56 | 3.3 | 19 | 2.56 |
| 16 | ROS3P | exact | 102 | 101 | 1.86e-06 | 1.91e-06 | 4345 | 4301 | 0.624 | 1.38 | 100 | 0.637 |
| 16 | BDF4 | exact | 98 | 97 | 1.83e-06 | 1.9e-06 | 2833 | 2807 | 0.957 | 2.21 | 97 | 0.966 |
| 32 | ARK3 | exact | 138 | 137 | 2.9e-07 | 2.96e-07 | 1602 | 1591 | 0.846 | 3.14 | 138 | 0.846 |
| 32 | ARK3-NI | exact | 139 | 138 | 2.87e-07 | 2.93e-07 | 6967 | 6928 | 0.195 | 0.605 | 138 | 0.196 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.85e-07 | 2.92e-07 | 1.19e+04 | 1.178e+04 | 0.114 | 0.471 | 113 | 0.113 |
| 32 | SSPRK3 | exact nm | 2765 | 2764 | 4.04e-08 | 9.93e-07 | 8372 | 8369 | 0.162 | 0.779 | 2765 | 0.162 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.77e-07 | 3.13e-07 | 1685 | 1635 | 0.804 | 1.98 | 31 | 0.804 |
| 32 | ROS3P | exact | 193 | 192 | 2.87e-07 | 2.92e-07 | 7289 | 7250 | 0.186 | 0.748 | 191 | 0.188 |
| 32 | BDF4 | exact | 161 | 160 | 2.88e-07 | 2.94e-07 | 4691 | 4661 | 0.289 | 1.21 | 161 | 0.289 |
| 64 | ARK3 | exact | 351 | 350 | 1.92e-08 | 1.93e-08 | 4094 | 4082 | 0.477 | 2.12 | 351 | 0.477 |
| 64 | ARK3-NI | exact | 352 | 351 | 1.92e-08 | 1.93e-08 | 1.521e+04 | 1.517e+04 | 0.128 | 0.494 | 352 | 0.128 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.91e-08 | 1.93e-08 | 2.416e+04 | 2.426e+04 | 0.0807 | 0.398 | 286 | 0.0819 |
| 64 | SSPRK3 | exact | 2769 | 2768 | 5.14e-09 | 6.15e-07 | 8384 | 8381 | 0.233 | 1.31 | 2785 | 0.231 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.84e-08 | 1.96e-08 | 3250 | 3202 | 0.6 | 1.87 | 63 | 0.6 |
| 64 | ROS3P | exact | 480 | 479 | 1.93e-08 | 1.94e-08 | 1.698e+04 | 1.696e+04 | 0.115 | 0.562 | 478 | 0.115 |
| 64 | BDF4 | exact | 326 | 325 | 1.91e-08 | 1.93e-08 | 9962 | 9941 | 0.196 | 0.966 | 326 | 0.196 |
| 128 | ARK3 | exact | 1031 | 1030 | 7.84e-10 | 7.86e-10 | 1.205e+04 | 1.204e+04 | 0.248 | 1.26 | 1033 | 0.247 |
| 128 | ARK3-NI | exact | 1034 | 1033 | 7.84e-10 | 7.86e-10 | 4.475e+04 | 4.47e+04 | 0.0667 | 0.287 | 1036 | 0.0665 |
| 128 | SDIRK3 | exact | 826 | 825 | 7.84e-10 | 7.87e-10 | 6.203e+04 | 6.195e+04 | 0.0481 | 0.267 | 838 | 0.0474 |
| 128 | SSPRK3 | exact | 2788 | 2787 | 7.46e-10 | 8.66e-10 | 8442 | 8439 | 0.353 | 2.27 | 2803 | 0.351 |
| 128 | ETDRK4 | exact | 141 | 140 | 7.82e-10 | 8.04e-10 | 7180 | 7128 | 0.415 | 1.5 | 142 | 0.412 |
| 128 | ROS3P | exact | 1400 | 1399 | 7.84e-10 | 7.86e-10 | 4.553e+04 | 4.549e+04 | 0.0655 | 0.358 | 1396 | 0.0657 |
| 128 | BDF4 | exact | 735 | 734 | 7.82e-10 | 7.87e-10 | 2.169e+04 | 2.167e+04 | 0.138 | 0.76 | 737 | 0.137 |
| 256 | ARK3 | exact | 3033 | 3032 | 3.11e-11 | 3.11e-11 | 3.546e+04 | 3.545e+04 | 0.157 | 0.814 | 3096 | 0.153 |
| 256 | ARK3-NI | exact | 3043 | 3042 | 3.11e-11 | 3.11e-11 | 1.3172e+05 | 1.3168e+05 | 0.0422 | 0.164 | 3106 | 0.0413 |
| 256 | SDIRK3 | exact | 2430 | 2429 | 3.11e-11 | 3.11e-11 | 1.6898e+05 | 1.6889e+05 | 0.0329 | 0.185 | 2513 | 0.032 |
| 256 | SSPRK3 | exact | 2823 | 2822 | 2.68e-11 | 7.71e-11 | 8548 | 8545 | 0.65 | 4.17 | 2841 | 0.646 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.11e-11 | 3.14e-11 | 1.542e+04 | 1.538e+04 | 0.36 | 1.34 | 325 | 0.353 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.11e-11 | 3.11e-11 | 1.3355e+05 | 1.3351e+05 | 0.0416 | 0.231 | 4185 | 0.041 |
| 256 | BDF4 | exact | 1658 | 1657 | 3.11e-11 | 3.11e-11 | 4.628e+04 | 4.625e+04 | 0.12 | 0.669 | 1685 | 0.118 |

### Low-Mach heated gas (temperature equation), n = 1, M = 256
Final time T = 0.5. h_RK3 = 0.125. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 1 | 3.46e-05 | 4.1e-05 | 39.1 | 199.8 | 238.9 | 75% / 84% **flag** | 46 / 6 | 42 / 7 | 0 | 4 | 0.191 | 0.113 | ok |
| 8 | 0.0625 | 0.5 | 2.92e-06 | 4.69e-06 | 123.1 | 176.4 | 299.5 | 38% / 59% **flag** | 53 / 19 | 53 / 24 | 0 | 2.6 | 0.0882 | 0.165 | ok |
| 16 | 0.0312 | 0.25 | 1.84e-06 | 2.59e-06 | 291.2 | 156.9 | 448.1 | 19% / 35% | 74 / 45 | 82 / 58 | 0 | 2.38 | 0.0416 | 0.256 | ok |
| 32 | 0.0156 | 0.125 | 2.86e-07 | 3.83e-07 | 570.3 | 153.5 | 723.9 | 9.4% / 21% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0209 | 0.377 | ok |
| 64 | 0.00781 | 0.0625 | 1.89e-08 | 2.5e-08 | 1015 | 153.5 | 1168 | 4.7% / 13% | 184 / 156 | 241 / 217 | 0 | 1.54 | 0.0104 | 0.616 | ok |
| 128 | 0.00391 | 0.0312 | 7.69e-10 | 1.01e-09 | 1783 | 153.5 | 1937 | 2.3% / 7.9% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 1.03 | ok |
| 256 | 0.00195 | 0.0156 | 3.07e-11 | 3.82e-11 | 3321 | 133.6 | 3455 | 1.2% / 3.9% | 532 / 507 | 781 / 760 | 0 | 1 | – | 1.87 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ARK3 | exact | 22 | 21 | 3.17e-05 | 3.48e-05 | 161.9 | 154.2 | 0.242 | 1.16 | 23 | 0.231 |
| 4 | ARK3-NI | exact | 22 | 21 | 3.24e-05 | 3.56e-05 | 674.8 | 644 | 0.0579 | 0.235 | 23 | 0.0554 |
| 4 | SDIRK3 | exact | 19 | 18 | 3.37e-05 | 3.82e-05 | 1907 | 1867 | 0.0205 | 0.128 | 21 | 0.0192 |
| 4 | SSPRK3 | exact | 23 | 22 | 3.32e-05 | 3.72e-05 | 66.49 | 63.46 | 0.588 | 3.94 | 24 | 0.563 |
| 4 | ETDRK4 | exact | 8 | 7 | 2.77e-05 | 4.04e-05 | 531.3 | 482.4 | 0.0736 | 0.264 | 8 | 0.0736 |
| 4 | EXPRB43 | exact | 5 | 4 | 2.62e-05 | 5.64e-05 | 1908 | 1620 | 0.0205 | 0.0941 | 6 | 0.0177 |
| 4 | ROS3P | exact | 36 | 35 | 3.45e-05 | 3.73e-05 | 1262 | 1236 | 0.031 | 0.2 | 38 | 0.0293 |
| 4 | BDF4 | exact | 42 | 41 | 3.42e-05 | 3.69e-05 | 1044 | 1023 | 0.0375 | 0.259 | 44 | 0.0368 |
| 8 | ARK3 | exact | 60 | 59 | 2.83e-06 | 2.96e-06 | 454.9 | 447.2 | 0.271 | 0.761 | 55 | 0.296 |
| 8 | ARK3-NI | exact | 60 | 59 | 2.87e-06 | 3.01e-06 | 1795 | 1766 | 0.0686 | 0.139 | 56 | 0.0731 |
| 8 | SDIRK3 | exact | 49 | 48 | 2.91e-06 | 3.08e-06 | 3869 | 3797 | 0.0318 | 0.096 | 47 | 0.0331 |
| 8 | SSPRK3 | exact | 56 | 55 | 2.87e-06 | 3.02e-06 | 166.2 | 163.2 | 0.741 | 2.78 | 52 | 0.799 |
| 8 | ETDRK4 | exact | 17 | 16 | 2.43e-06 | 3e-06 | 932.4 | 881.7 | 0.132 | 0.254 | 16 | 0.14 |
| 8 | EXPRB43 | exact | 8 | 7 | 2.83e-06 | 5.12e-06 | 2861 | 2518 | 0.043 | 0.115 | 8 | 0.043 |
| 8 | ROS3P | exact | 87 | 86 | 2.9e-06 | 3e-06 | 2721 | 2693 | 0.0453 | 0.142 | 81 | 0.0485 |
| 8 | BDF4 | exact | 86 | 85 | 2.89e-06 | 3.02e-06 | 1684 | 1673 | 0.0731 | 0.232 | 82 | 0.0746 |
| 16 | ARK3 | exact | 71 | 70 | 1.8e-06 | 1.87e-06 | 539.7 | 532 | 0.54 | 1.01 | 69 | 0.555 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.82e-06 | 1.9e-06 | 2092 | 2065 | 0.139 | 0.187 | 69 | 0.143 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.82e-06 | 1.92e-06 | 4542 | 4462 | 0.0641 | 0.128 | 58 | 0.0641 |
| 16 | SSPRK3 | exact | 66 | 65 | 1.79e-06 | 1.87e-06 | 196.4 | 193.4 | 1.48 | 4.04 | 63 | 1.55 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.64e-06 | 1.99e-06 | 1000 | 961.1 | 0.291 | 0.375 | 19 | 0.291 |
| 16 | EXPRB43 | exact | 14 | 13 | 1.7e-06 | 1.93e-06 | 4891 | 4547 | 0.0595 | 0.128 | 12 | 0.0693 |
| 16 | ROS3P | exact | 102 | 101 | 1.83e-06 | 1.89e-06 | 3184 | 3152 | 0.0914 | 0.188 | 100 | 0.0933 |
| 16 | BDF4 | exact | 98 | 97 | 1.8e-06 | 1.87e-06 | 1862 | 1844 | 0.156 | 0.33 | 97 | 0.158 |
| 32 | ARK3 | exact | 138 | 137 | 2.8e-07 | 2.86e-07 | 1056 | 1049 | 0.54 | 0.784 | 137 | 0.544 |
| 32 | ARK3-NI | exact | 138 | 137 | 2.84e-07 | 2.9e-07 | 3685 | 3663 | 0.155 | 0.163 | 137 | 0.156 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.81e-07 | 2.89e-07 | 7726 | 7676 | 0.0738 | 0.113 | 113 | 0.0733 |
| 32 | SSPRK3 | exact | 125 | 124 | 2.81e-07 | 2.87e-07 | 374.7 | 371.7 | 1.52 | 3 | 122 | 1.56 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.74e-07 | 3.1e-07 | 1495 | 1446 | 0.381 | 0.394 | 31 | 0.381 |
| 32 | EXPRB43 | exact | 28 | 27 | 2.78e-07 | 3.12e-07 | 9737 | 9392 | 0.0586 | 0.111 | 27 | 0.0607 |
| 32 | ROS3P | exact | 193 | 192 | 2.84e-07 | 2.88e-07 | 5291 | 5263 | 0.108 | 0.171 | 191 | 0.109 |
| 32 | BDF4 | exact | 161 | 160 | 2.83e-07 | 2.9e-07 | 2974 | 2945 | 0.192 | 0.305 | 161 | 0.192 |
| 64 | ARK3 | exact | 349 | 348 | 1.89e-08 | 1.9e-08 | 2683 | 2675 | 0.378 | 0.516 | 349 | 0.378 |
| 64 | ARK3-NI | exact | 351 | 350 | 1.88e-08 | 1.89e-08 | 7992 | 7969 | 0.127 | 0.133 | 350 | 0.127 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.89e-08 | 1.91e-08 | 1.652e+04 | 1.65e+04 | 0.0614 | 0.0872 | 286 | 0.0613 |
| 64 | SSPRK3 | exact | 312 | 311 | 1.88e-08 | 1.9e-08 | 939.9 | 936.9 | 1.08 | 2.1 | 307 | 1.1 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.82e-08 | 1.94e-08 | 2758 | 2720 | 0.368 | 0.372 | 63 | 0.368 |
| 64 | EXPRB43 | exact | 62 | 61 | 1.83e-08 | 1.94e-08 | 2.146e+04 | 2.111e+04 | 0.0473 | 0.0917 | 60 | 0.0489 |
| 64 | ROS3P | exact | 482 | 481 | 1.88e-08 | 1.89e-08 | 1.255e+04 | 1.254e+04 | 0.0809 | 0.117 | 479 | 0.0811 |
| 64 | BDF4 | exact | 326 | 325 | 1.87e-08 | 1.9e-08 | 5999 | 5969 | 0.169 | 0.242 | 327 | 0.169 |
| 128 | ARK3 | exact | 1027 | 1026 | 7.68e-10 | 7.7e-10 | 7910 | 7903 | 0.225 | 0.297 | 1026 | 0.226 |
| 128 | ARK3-NI | exact | 1031 | 1030 | 7.68e-10 | 7.71e-10 | 2.351e+04 | 2.349e+04 | 0.0759 | 0.0767 | 1030 | 0.0759 |
| 128 | SDIRK3 | exact | 828 | 827 | 7.67e-10 | 7.7e-10 | 4.209e+04 | 4.203e+04 | 0.0424 | 0.0575 | 839 | 0.0418 |
| 128 | SSPRK3 | exact | 911 | 910 | 7.69e-10 | 7.72e-10 | 2750 | 2747 | 0.649 | 1.26 | 898 | 0.658 |
| 128 | ETDRK4 | exact | 142 | 141 | 7.52e-10 | 7.73e-10 | 5925 | 5884 | 0.301 | 0.301 | 143 | 0.299 |
| 128 | EXPRB43 | exact | 145 | 144 | 7.5e-10 | 7.7e-10 | 5.019e+04 | 4.984e+04 | 0.0355 | 0.0688 | 141 | 0.0365 |
| 128 | ROS3P | exact | 1403 | 1402 | 7.69e-10 | 7.71e-10 | 3.271e+04 | 3.269e+04 | 0.0545 | 0.0749 | 1398 | 0.0547 |
| 128 | BDF4 | exact | 735 | 734 | 7.69e-10 | 7.73e-10 | 1.281e+04 | 1.278e+04 | 0.139 | 0.188 | 737 | 0.138 |
| 256 | ARK3 | exact | 3014 | 3013 | 3.07e-11 | 3.07e-11 | 2.323e+04 | 2.322e+04 | 0.143 | 0.18 | 3070 | 0.14 |
| 256 | ARK3-NI | exact | 3026 | 3025 | 3.07e-11 | 3.07e-11 | 6.899e+04 | 6.897e+04 | 0.0481 | 0.0474 | 3082 | 0.0473 |
| 256 | SDIRK3 | exact | 2428 | 2427 | 3.07e-11 | 3.07e-11 | 1.1691e+05 | 1.1686e+05 | 0.0284 | 0.0381 | 2511 | 0.0275 |
| 256 | SSPRK3 | exact | 2672 | 2671 | 3.07e-11 | 3.07e-11 | 8072 | 8069 | 0.411 | 0.775 | 2683 | 0.41 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.07e-11 | 3.11e-11 | 1.256e+04 | 1.252e+04 | 0.265 | 0.261 | 326 | 0.259 |
| 256 | EXPRB43 | exact | 330 | 329 | 3.04e-11 | 3.07e-11 | 1.1467e+05 | 1.1432e+05 | 0.029 | 0.0556 | 326 | 0.0293 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.07e-11 | 3.07e-11 | 9.572e+04 | 9.569e+04 | 0.0347 | 0.0472 | 4184 | 0.0342 |
| 256 | BDF4 | exact | 1656 | 1655 | 3.07e-11 | 3.08e-11 | 2.793e+04 | 2.792e+04 | 0.119 | 0.156 | 1683 | 0.117 |

### Low-Mach heated gas (temperature equation), n = 1, M = 512
Final time T = 0.5. h_RK3 = 0.004673. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 26.8 | 5.31e-05 | 7.35e-05 | 264 | 220 | 484 | 75% / 45% **flag** | 84 / 44 | 77 / 42 | 1 | 40 | 0.193 | 0.272 | rejected_regime |
| 8 | 0.0625 | 13.4 | 2.79e-06 | 4.45e-06 | 268.8 | 195.7 | 464.5 | 38% / 42% **flag** | 77 / 43 | 76 / 47 | 1 | 7.4 | 0.111 | 0.241 | ok |
| 16 | 0.0312 | 6.69 | 1.84e-06 | 2.6e-06 | 1164 | 175.4 | 1339 | 19% / 13% | 188 / 159 | 196 / 172 | 0 | 11.2 | 0.0416 | 0.74 | ok |
| 32 | 0.0156 | 3.34 | 2.86e-07 | 3.83e-07 | 654.9 | 171.9 | 826.8 | 9.4% / 21% | 116 / 88 | 141 / 117 | 0 | 2 | 0.0209 | 0.481 | ok |
| 64 | 0.00781 | 1.67 | 1.89e-08 | 2.5e-08 | 1166 | 171.9 | 1338 | 4.7% / 13% | 184 / 156 | 241 / 217 | 0 | 1.54 | 0.0104 | 0.757 | ok |
| 128 | 0.00391 | 0.836 | 7.7e-10 | 1.01e-09 | 2049 | 171.9 | 2221 | 2.3% / 7.7% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 1.26 | ok |
| 256 | 0.00195 | 0.418 | 3.07e-11 | 3.82e-11 | 3816 | 149.2 | 3965 | 1.2% / 3.8% | 532 / 507 | 781 / 760 | 0 | 1 | – | 2.26 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 17 | 16 | 5.15e-05 | 5.69e-05 | 137.3 | 128.7 | 1.92 | 2.85 | 17 | 1.92 |
| 4 (rung rejected) | ARK3-NI | exact | 17 | 16 | 5.29e-05 | 5.85e-05 | 631.8 | 598.6 | 0.418 | 0.565 | 17 | 0.418 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.01e-05 | 5.79e-05 | 2011 | 1949 | 0.131 | 0.278 | 16 | 0.131 |
| 4 (rung rejected) | SSPRK3 | exact | 169 | 168 | 3.41e-05 | 0.000253 | 508 | 505 | 0.52 | 1.41 | 170 | 0.517 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.04e-05 | 6.1e-05 | 455.1 | 397.3 | 0.58 | 0.591 | 7 | 0.58 |
| 4 (rung rejected) | EXPRB43 | exact | 5 | 4 | 2.62e-05 | 5.65e-05 | 3414 | 2737 | 0.0773 | 0.106 | 5 | 0.0773 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.16e-05 | 5.62e-05 | 1249 | 1232 | 0.211 | 0.447 | 30 | 0.214 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.13e-05 | 5.59e-05 | 1143 | 1133 | 0.231 | 0.476 | 37 | 0.231 |
| 8 | ARK3 | exact | 61 | 60 | 2.71e-06 | 2.83e-06 | 514.8 | 506.3 | 0.522 | 0.833 | 57 | 0.559 |
| 8 | ARK3-NI | exact | 61 | 60 | 2.75e-06 | 2.87e-06 | 2234 | 2197 | 0.12 | 0.162 | 57 | 0.128 |
| 8 | SDIRK3 | exact | 50 | 49 | 2.75e-06 | 2.91e-06 | 4569 | 4479 | 0.0588 | 0.114 | 48 | 0.0612 |
| 8 | SSPRK3 | exact | 174 | 173 | 2.37e-06 | 4.68e-06 | 523.2 | 520.1 | 0.514 | 1.23 | 176 | 0.508 |
| 8 | ETDRK4 | exact | 17 | 16 | 2.43e-06 | 3e-06 | 906.1 | 867.2 | 0.297 | 0.327 | 16 | 0.31 |
| 8 | EXPRB43 | exact | 9 | 8 | 2.5e-06 | 2.83e-06 | 6243 | 5545 | 0.0431 | 0.07 | 8 | 0.0485 |
| 8 | ROS3P | exact | 89 | 88 | 2.72e-06 | 2.81e-06 | 3031 | 2996 | 0.0887 | 0.153 | 83 | 0.0951 |
| 8 | BDF4 | exact | 87 | 86 | 2.78e-06 | 2.89e-06 | 1864 | 1850 | 0.144 | 0.285 | 83 | 0.147 |
| 16 | ARK3 | exact | 71 | 70 | 1.8e-06 | 1.87e-06 | 600.6 | 592.1 | 1.94 | 2.4 | 69 | 1.99 |
| 16 | ARK3-NI | exact | 71 | 70 | 1.83e-06 | 1.9e-06 | 2576 | 2539 | 0.452 | 0.433 | 69 | 0.465 |
| 16 | SDIRK3 | exact | 58 | 57 | 1.83e-06 | 1.92e-06 | 5254 | 5165 | 0.221 | 0.303 | 58 | 0.221 |
| 16 | SSPRK3 | exact | 176 | 175 | 4.3e-07 | 2.35e-06 | 529.2 | 526.2 | 2.2 | 3.69 | 176 | 2.2 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.64e-06 | 1.99e-06 | 995.7 | 949.9 | 1.17 | 0.821 | 19 | 1.17 |
| 16 | EXPRB43 | exact | 14 | 13 | 1.7e-06 | 1.93e-06 | 9861 | 9147 | 0.118 | 0.158 | 12 | 0.138 |
| 16 | ROS3P | exact | 102 | 101 | 1.83e-06 | 1.89e-06 | 3466 | 3431 | 0.336 | 0.411 | 100 | 0.343 |
| 16 | BDF4 | exact | 98 | 97 | 1.8e-06 | 1.87e-06 | 2052 | 2029 | 0.567 | 0.797 | 97 | 0.574 |
| 32 | ARK3 | exact | 138 | 137 | 2.8e-07 | 2.86e-07 | 1176 | 1167 | 0.557 | 0.823 | 137 | 0.561 |
| 32 | ARK3-NI | exact | 138 | 137 | 2.84e-07 | 2.9e-07 | 4470 | 4446 | 0.146 | 0.168 | 137 | 0.147 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.81e-07 | 2.89e-07 | 9000 | 8924 | 0.0728 | 0.118 | 113 | 0.072 |
| 32 | SSPRK3 | exact | 177 | 176 | 1.08e-07 | 4.3e-07 | 532.2 | 529.2 | 1.23 | 2.64 | 177 | 1.23 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.74e-07 | 3.1e-07 | 1487 | 1448 | 0.44 | 0.42 | 31 | 0.44 |
| 32 | EXPRB43 | exact | 28 | 27 | 2.78e-07 | 3.12e-07 | 2.006e+04 | 1.933e+04 | 0.0327 | 0.0591 | 27 | 0.0339 |
| 32 | ROS3P | exact | 193 | 192 | 2.84e-07 | 2.88e-07 | 5766 | 5736 | 0.114 | 0.161 | 191 | 0.115 |
| 32 | BDF4 | exact | 161 | 160 | 2.83e-07 | 2.9e-07 | 3402 | 3380 | 0.193 | 0.316 | 161 | 0.193 |
| 64 | ARK3 | exact | 349 | 348 | 1.89e-08 | 1.9e-08 | 2986 | 2977 | 0.39 | 0.533 | 349 | 0.39 |
| 64 | ARK3-NI | exact | 351 | 350 | 1.88e-08 | 1.9e-08 | 9628 | 9601 | 0.121 | 0.131 | 350 | 0.121 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.89e-08 | 1.91e-08 | 1.884e+04 | 1.883e+04 | 0.0619 | 0.0896 | 286 | 0.0617 |
| 64 | SSPRK3 | exact | 312 | 311 | 1.88e-08 | 1.9e-08 | 940.5 | 937.5 | 1.24 | 2.44 | 307 | 1.26 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.82e-08 | 1.94e-08 | 2749 | 2713 | 0.424 | 0.384 | 63 | 0.424 |
| 64 | EXPRB43 | exact | 62 | 61 | 1.83e-08 | 1.94e-08 | 4.467e+04 | 4.394e+04 | 0.0261 | 0.046 | 60 | 0.027 |
| 64 | ROS3P | exact | 482 | 481 | 1.88e-08 | 1.89e-08 | 1.368e+04 | 1.367e+04 | 0.0852 | 0.107 | 479 | 0.0854 |
| 64 | BDF4 | exact | 326 | 325 | 1.87e-08 | 1.9e-08 | 6867 | 6844 | 0.17 | 0.242 | 327 | 0.169 |
| 128 | ARK3 | exact | 1027 | 1026 | 7.68e-10 | 7.7e-10 | 8804 | 8795 | 0.233 | 0.303 | 1026 | 0.233 |
| 128 | ARK3-NI | exact | 1031 | 1030 | 7.69e-10 | 7.71e-10 | 2.833e+04 | 2.83e+04 | 0.0723 | 0.0753 | 1030 | 0.0724 |
| 128 | SDIRK3 | exact | 828 | 827 | 7.68e-10 | 7.71e-10 | 4.565e+04 | 4.56e+04 | 0.0449 | 0.06 | 839 | 0.0443 |
| 128 | SSPRK3 | exact | 911 | 910 | 7.69e-10 | 7.72e-10 | 2752 | 2749 | 0.745 | 1.41 | 898 | 0.755 |
| 128 | ETDRK4 | exact | 142 | 141 | 7.52e-10 | 7.73e-10 | 5849 | 5809 | 0.35 | 0.316 | 143 | 0.348 |
| 128 | EXPRB43 | exact | 145 | 144 | 7.5e-10 | 7.7e-10 | 1.0525e+05 | 1.0451e+05 | 0.0195 | 0.0347 | 141 | 0.02 |
| 128 | ROS3P | exact | 1403 | 1402 | 7.69e-10 | 7.71e-10 | 3.572e+04 | 3.57e+04 | 0.0574 | 0.068 | 1398 | 0.0576 |
| 128 | BDF4 | exact | 735 | 734 | 7.69e-10 | 7.74e-10 | 1.467e+04 | 1.465e+04 | 0.14 | 0.191 | 737 | 0.139 |
| 256 | ARK3 | exact nm | 3016 | 3015 | 3.07e-11 | 3.07e-11 | 2.587e+04 | 2.586e+04 | 0.147 | 0.186 | 3070 | 0.145 |
| 256 | ARK3-NI | exact | 3026 | 3025 | 3.07e-11 | 3.08e-11 | 8.316e+04 | 8.313e+04 | 0.0459 | 0.046 | 3082 | 0.045 |
| 256 | SDIRK3 | exact | 2428 | 2427 | 3.07e-11 | 3.07e-11 | 1.2627e+05 | 1.2623e+05 | 0.0302 | 0.0396 | 2511 | 0.0292 |
| 256 | SSPRK3 | exact | 2672 | 2671 | 3.07e-11 | 3.08e-11 | 8077 | 8074 | 0.472 | 0.859 | 2683 | 0.47 |
| 256 | ETDRK4 | exact | 319 | 318 | 3.03e-11 | 3.07e-11 | 1.246e+04 | 1.242e+04 | 0.306 | 0.273 | 326 | 0.3 |
| 256 | EXPRB43 | exact | 330 | 329 | 3.04e-11 | 3.07e-11 | 2.3988e+05 | 2.3916e+05 | 0.0159 | 0.0283 | 326 | 0.0161 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.07e-11 | 3.08e-11 | 1.0453e+05 | 1.0451e+05 | 0.0365 | 0.0418 | 4184 | 0.0359 |
| 256 | BDF4 | exact | 1656 | 1655 | 3.07e-11 | 3.08e-11 | 3.314e+04 | 3.312e+04 | 0.115 | 0.149 | 1684 | 0.113 |

### Low-Mach heated gas (temperature equation), n = 1, M = 1024
Final time T = 0.5. h_RK3 = 0.003876. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024.json`. not run in this job: EXPRB43.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 32.2 | 5.31e-05 | 7.35e-05 | 510.9 | 229.6 | 740.4 | 75% / 31% **flag** | 136 / 96 | 129 / 94 | 1 | 92 | 0.324 | 1.94 | rejected_regime |
| 8 | 0.0625 | 16.1 | 2.17e-06 | 3.38e-06 | 914.7 | 206.3 | 1121 | 38% / 18% **flag** | 190 / 154 | 185 / 156 | 3 | 29.2 | 0.749 | 1.98 | rejected_regime |
| 16 | 0.0312 | 8.06 | 1.82e-06 | 2.57e-06 | 2635 | 186.9 | 2822 | 19% / 6.6% | 359 / 329 | 365 / 341 | 1 | 24 | 0.869 | 3.36 | ok |
| 32 | 0.0156 | 4.03 | 2.86e-07 | 3.83e-07 | 1026 | 183.6 | 1209 | 9.4% / 15% | 154 / 126 | 179 / 155 | 0 | 3.31 | 0.623 | 3.28 | ok |
| 64 | 0.00781 | 2.02 | 1.89e-08 | 2.5e-08 | 1284 | 183.6 | 1468 | 4.7% / 13% | 184 / 156 | 241 / 217 | 0 | 1.54 | 0.0104 | 5.39 | ok |
| 128 | 0.00391 | 1.01 | 7.7e-10 | 1.01e-09 | 2258 | 183.6 | 2442 | 2.3% / 7.5% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 9.98 | ok |
| 256 | 0.00195 | 0.504 | 3.07e-11 | 3.82e-11 | 4206 | 158.6 | 4365 | 1.2% / 3.6% | 532 / 507 | 781 / 760 | 0 | 1 | – | 19.4 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 17 | 16 | 5.15e-05 | 5.69e-05 | 153.2 | 143.6 | 3.33 | 16.3 | 17 | 3.33 |
| 4 (rung rejected) | ARK3-NI | exact | 17 | 16 | 5.29e-05 | 5.86e-05 | 778.6 | 732.3 | 0.656 | 3.08 | 17 | 0.656 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.01e-05 | 5.79e-05 | 1792 | 1722 | 0.285 | 1.62 | 16 | 0.285 |
| 4 (rung rejected) | SSPRK3 | exact | 873 | 872 | 1.38e-05 | 0.00037 | 2634 | 2631 | 0.194 | 1.96 | 873 | 0.194 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.04e-05 | 6.1e-05 | 419.1 | 366.8 | 1.22 | 3.94 | 7 | 1.22 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.16e-05 | 5.63e-05 | 1144 | 1126 | 0.447 | 2.71 | 30 | 0.454 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.13e-05 | 5.59e-05 | 1052 | 1040 | 0.486 | 3.14 | 37 | 0.486 |
| 8 (rung rejected) | ARK3 | exact | 67 | 66 | 2.11e-06 | 2.19e-06 | 631.9 | 622.4 | 1.45 | 5.42 | 63 | 1.54 |
| 8 (rung rejected) | ARK3-NI | exact | 67 | 66 | 2.14e-06 | 2.23e-06 | 2885 | 2845 | 0.317 | 0.967 | 63 | 0.336 |
| 8 (rung rejected) | SDIRK3 | exact | 55 | 54 | 2.12e-06 | 2.23e-06 | 4638 | 4546 | 0.197 | 0.684 | 53 | 0.205 |
| 8 (rung rejected) | SSPRK3 | exact nm | 882 | 881 | 1.05e-06 | 6.32e-06 | 2662 | 2659 | 0.344 | 2.04 | 885 | 0.342 |
| 8 (rung rejected) | ETDRK4 | exact | 18 | 17 | 1.99e-06 | 2.43e-06 | 923.2 | 877.9 | 0.991 | 2.26 | 17 | 1.04 |
| 8 (rung rejected) | ROS3P | exact | 97 | 96 | 2.12e-06 | 2.19e-06 | 3058 | 3025 | 0.299 | 1.08 | 91 | 0.319 |
| 8 (rung rejected) | BDF4 | exact | 94 | 93 | 2.1e-06 | 2.18e-06 | 1983 | 1962 | 0.461 | 1.69 | 90 | 0.479 |
| 16 | ARK3 | exact | 71 | 70 | 1.8e-06 | 1.87e-06 | 670.2 | 660.7 | 3.93 | 8.7 | 69 | 4.05 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.76e-06 | 1.83e-06 | 3089 | 3049 | 0.853 | 1.54 | 70 | 0.877 |
| 16 | SDIRK3 | exact | 59 | 58 | 1.74e-06 | 1.83e-06 | 4952 | 4882 | 0.532 | 1.09 | 58 | 0.54 |
| 16 | SSPRK3 | exact nm | 880 | 879 | 9.66e-07 | 2.06e-05 | 2656 | 2653 | 0.992 | 3.39 | 885 | 0.987 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.64e-06 | 1.99e-06 | 963.3 | 923.2 | 2.74 | 3.71 | 19 | 2.74 |
| 16 | ROS3P | exact | 103 | 102 | 1.78e-06 | 1.84e-06 | 3239 | 3211 | 0.813 | 1.72 | 100 | 0.837 |
| 16 | BDF4 | exact | 98 | 97 | 1.8e-06 | 1.87e-06 | 2067 | 2045 | 1.27 | 2.74 | 97 | 1.29 |
| 32 | ARK3 | exact | 138 | 137 | 2.8e-07 | 2.86e-07 | 1312 | 1302 | 0.782 | 4.49 | 137 | 0.788 |
| 32 | ARK3-NI | exact | 138 | 137 | 2.84e-07 | 2.9e-07 | 5428 | 5394 | 0.189 | 0.886 | 137 | 0.19 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.81e-07 | 2.89e-07 | 8617 | 8533 | 0.119 | 0.626 | 113 | 0.118 |
| 32 | SSPRK3 | exact nm | 887 | 886 | 1.18e-07 | 5.1e-06 | 2677 | 2674 | 0.383 | 3.31 | 894 | 0.38 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.74e-07 | 3.1e-07 | 1452 | 1408 | 0.706 | 2.53 | 31 | 0.706 |
| 32 | ROS3P | exact | 193 | 192 | 2.84e-07 | 2.88e-07 | 5392 | 5363 | 0.19 | 1.02 | 191 | 0.192 |
| 32 | BDF4 | exact | 161 | 160 | 2.83e-07 | 2.9e-07 | 3398 | 3379 | 0.302 | 1.58 | 161 | 0.302 |
| 64 | ARK3 | exact | 349 | 348 | 1.89e-08 | 1.9e-08 | 3332 | 3323 | 0.385 | 2.94 | 349 | 0.385 |
| 64 | ARK3-NI | exact | 351 | 350 | 1.88e-08 | 1.9e-08 | 1.141e+04 | 1.138e+04 | 0.113 | 0.733 | 350 | 0.113 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.89e-08 | 1.91e-08 | 1.817e+04 | 1.816e+04 | 0.0707 | 0.494 | 286 | 0.0706 |
| 64 | SSPRK3 | exact | 896 | 895 | 3.12e-09 | 3.24e-07 | 2704 | 2701 | 0.475 | 5.37 | 896 | 0.475 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.82e-08 | 1.94e-08 | 2797 | 2753 | 0.459 | 2.28 | 63 | 0.459 |
| 64 | ROS3P | exact | 482 | 481 | 1.88e-08 | 1.89e-08 | 1.284e+04 | 1.282e+04 | 0.1 | 0.716 | 479 | 0.1 |
| 64 | BDF4 | exact | 326 | 325 | 1.87e-08 | 1.9e-08 | 6886 | 6866 | 0.186 | 1.32 | 327 | 0.186 |
| 128 | ARK3 | exact | 1027 | 1026 | 7.68e-10 | 7.71e-10 | 9824 | 9814 | 0.23 | 1.86 | 1026 | 0.23 |
| 128 | ARK3-NI | exact | 1031 | 1030 | 7.69e-10 | 7.71e-10 | 3.358e+04 | 3.355e+04 | 0.0672 | 0.465 | 1030 | 0.0673 |
| 128 | SDIRK3 | exact | 828 | 827 | 7.68e-10 | 7.71e-10 | 4.434e+04 | 4.428e+04 | 0.0509 | 0.375 | 839 | 0.0503 |
| 128 | SSPRK3 | exact nm | 920 | 919 | 7.47e-10 | 1.27e-09 | 2776 | 2773 | 0.813 | 9.02 | 920 | 0.813 |
| 128 | ETDRK4 | exact | 142 | 141 | 7.52e-10 | 7.74e-10 | 6099 | 6061 | 0.37 | 1.99 | 143 | 0.368 |
| 128 | ROS3P | exact | 1403 | 1402 | 7.7e-10 | 7.71e-10 | 3.384e+04 | 3.382e+04 | 0.0667 | 0.502 | 1398 | 0.067 |
| 128 | BDF4 | exact | 735 | 734 | 7.7e-10 | 7.74e-10 | 1.484e+04 | 1.482e+04 | 0.152 | 1.15 | 737 | 0.152 |
| 256 | ARK3 | exact nm | 3016 | 3015 | 3.07e-11 | 3.07e-11 | 2.887e+04 | 2.886e+04 | 0.146 | 1.24 | 3070 | 0.143 |
| 256 | ARK3-NI | exact | 3026 | 3025 | 3.07e-11 | 3.08e-11 | 9.859e+04 | 9.855e+04 | 0.0427 | 0.313 | 3082 | 0.0419 |
| 256 | SDIRK3 | exact | 2428 | 2427 | 3.07e-11 | 3.08e-11 | 1.2323e+05 | 1.2318e+05 | 0.0341 | 0.236 | 2511 | 0.033 |
| 256 | SSPRK3 | exact | 2672 | 2671 | 3.07e-11 | 3.08e-11 | 8070 | 8067 | 0.521 | 6.48 | 2683 | 0.519 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.07e-11 | 3.11e-11 | 1.289e+04 | 1.286e+04 | 0.326 | 1.96 | 326 | 0.319 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.07e-11 | 3.08e-11 | 9.907e+04 | 9.904e+04 | 0.0425 | 0.326 | 4184 | 0.0418 |
| 256 | BDF4 | exact | 1656 | 1655 | 3.07e-11 | 3.08e-11 | 3.161e+04 | 3.159e+04 | 0.133 | 1.05 | 1684 | 0.131 |

### Low-Mach heated gas (temperature equation), n = 1, M = 2048
Final time T = 0.5. h_RK3 = 0.001748. File `test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M2048.json`. not run in this job: EXPRB43.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 71.5 | 5.28e-05 | 7.3e-05 | 531.5 | 542.5 | 1074 | 75% / 51% **flag** | 161 / 77 | 153 / 75 | 1 | 73 | 0.206 | 1.88 | rejected_regime |
| 8 | 0.0625 | 35.8 | 2.18e-06 | 3.38e-06 | 1166 | 263.3 | 1429 | 38% / 18% **flag** | 212 / 176 | 206 / 177 | 3 | 33.2 | 0.337 | 2.32 | rejected_regime |
| 16 | 0.0312 | 17.9 | 1.81e-06 | 2.55e-06 | 3029 | 240.5 | 3269 | 19% / 7.4% | 322 / 291 | 326 / 302 | 2 | 21.2 | 0.87 | 3.99 | ok |
| 32 | 0.0156 | 8.94 | 2.86e-07 | 3.84e-07 | 1324 | 236.6 | 1560 | 9.4% / 15% | 151 / 123 | 176 / 152 | 0 | 3.21 | 0.487 | 3.61 | ok |
| 64 | 0.00781 | 4.47 | 1.9e-08 | 2.5e-08 | 1919 | 236.6 | 2156 | 4.7% / 11% | 205 / 177 | 262 / 238 | 0 | 1.89 | 0.0105 | 5.99 | ok |
| 128 | 0.00391 | 2.23 | 7.7e-10 | 1.01e-09 | 2983 | 236.6 | 3219 | 2.3% / 7.4% | 301 / 273 | 422 / 398 | 0 | 1.18 | 0.00435 | 10.7 | ok |
| 256 | 0.00195 | 1.12 | 3.07e-11 | 3.82e-11 | 5556 | 203.8 | 5759 | 1.2% / 3.5% | 532 / 507 | 781 / 760 | 0 | 1 | – | 21.1 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 22 | 21 | 4.51e-05 | 9.19e-05 | 245.6 | 233.9 | 2.16 | 8.62 | 24 | 1.98 |
| 4 (rung rejected) | ARK3-NI | exact | 18 | 17 | 4.78e-05 | 5.29e-05 | 1092 | 1027 | 0.487 | 2.05 | 17 | 0.517 |
| 4 (rung rejected) | SDIRK3 | exact | 16 | 15 | 5.01e-05 | 5.79e-05 | 2374 | 2274 | 0.224 | 1.21 | 16 | 0.224 |
| 4 (rung rejected) | SSPRK3 | exact | 3868 | 3867 | 1.45e-05 | 0.000812 | 1.171e+04 | 1.171e+04 | 0.0454 | 0.36 | 3881 | 0.0452 |
| 4 (rung rejected) | ETDRK4 | exact | 7 | 6 | 4.04e-05 | 6.1e-05 | 492.6 | 432.4 | 1.08 | 2.76 | 7 | 1.08 |
| 4 (rung rejected) | ROS3P | exact | 31 | 30 | 5.16e-05 | 5.63e-05 | 1547 | 1524 | 0.344 | 1.93 | 30 | 0.349 |
| 4 (rung rejected) | BDF4 | exact | 37 | 36 | 5.13e-05 | 5.59e-05 | 1420 | 1396 | 0.374 | 2.23 | 37 | 0.374 |
| 8 (rung rejected) | ARK3 | exact | 67 | 66 | 2.11e-06 | 2.19e-06 | 772 | 760.3 | 1.51 | 4.36 | 63 | 1.61 |
| 8 (rung rejected) | ARK3-NI | exact | 67 | 66 | 2.14e-06 | 2.23e-06 | 3800 | 3747 | 0.307 | 0.824 | 63 | 0.325 |
| 8 (rung rejected) | SDIRK3 | exact | 55 | 54 | 2.12e-06 | 2.23e-06 | 6122 | 6005 | 0.19 | 0.625 | 53 | 0.198 |
| 8 (rung rejected) | SSPRK3 | exact nm | 3892 | 3891 | 1.16e-07 | 1.69e-05 | 1.179e+04 | 1.178e+04 | 0.0989 | 0.438 | 3889 | 0.099 |
| 8 (rung rejected) | ETDRK4 | exact | 18 | 17 | 1.99e-06 | 2.43e-06 | 1097 | 1058 | 1.06 | 1.84 | 17 | 1.1 |
| 8 (rung rejected) | ROS3P | exact | 97 | 96 | 2.12e-06 | 2.19e-06 | 4137 | 4093 | 0.282 | 0.922 | 91 | 0.301 |
| 8 (rung rejected) | BDF4 | exact | 93 | 92 | 2.18e-06 | 2.27e-06 | 2708 | 2679 | 0.431 | 1.44 | 90 | 0.442 |
| 16 | ARK3 | exact | 71 | 70 | 1.8e-06 | 1.87e-06 | 818.8 | 807.1 | 3.7 | 7.04 | 70 | 3.75 |
| 16 | ARK3-NI | exact | 72 | 71 | 1.76e-06 | 1.83e-06 | 4069 | 4017 | 0.744 | 1.32 | 70 | 0.765 |
| 16 | SDIRK3 | exact | 59 | 58 | 1.74e-06 | 1.83e-06 | 6577 | 6486 | 0.461 | 1.02 | 58 | 0.467 |
| 16 | SSPRK3 | exact nm | 3889 | 3888 | 5.47e-07 | 8.88e-06 | 1.178e+04 | 1.177e+04 | 0.257 | 0.75 | 3892 | 0.257 |
| 16 | ETDRK4 | exact | 19 | 18 | 1.64e-06 | 1.99e-06 | 1151 | 1097 | 2.63 | 3.03 | 19 | 2.63 |
| 16 | ROS3P | exact | 103 | 102 | 1.78e-06 | 1.84e-06 | 4383 | 4345 | 0.691 | 1.5 | 100 | 0.711 |
| 16 | BDF4 | exact | 98 | 97 | 1.8e-06 | 1.87e-06 | 2851 | 2823 | 1.06 | 2.36 | 97 | 1.07 |
| 32 | ARK3 | exact | 137 | 136 | 2.86e-07 | 2.92e-07 | 1591 | 1579 | 0.832 | 3.46 | 137 | 0.832 |
| 32 | ARK3-NI | exact | 138 | 137 | 2.84e-07 | 2.9e-07 | 7155 | 7121 | 0.185 | 0.703 | 137 | 0.186 |
| 32 | SDIRK3 | exact | 112 | 111 | 2.82e-07 | 2.89e-07 | 1.178e+04 | 1.168e+04 | 0.112 | 0.534 | 113 | 0.111 |
| 32 | SSPRK3 | exact nm | 3892 | 3891 | 1.16e-07 | 1.69e-05 | 1.179e+04 | 1.178e+04 | 0.112 | 0.681 | 3893 | 0.112 |
| 32 | ETDRK4 | exact | 31 | 30 | 2.74e-07 | 3.1e-07 | 1771 | 1720 | 0.747 | 1.88 | 31 | 0.747 |
| 32 | ROS3P | exact | 193 | 192 | 2.84e-07 | 2.89e-07 | 7289 | 7250 | 0.182 | 0.832 | 191 | 0.184 |
| 32 | BDF4 | exact | 161 | 160 | 2.83e-07 | 2.9e-07 | 4687 | 4652 | 0.282 | 1.27 | 161 | 0.282 |
| 64 | ARK3 | exact | 349 | 348 | 1.89e-08 | 1.9e-08 | 4070 | 4059 | 0.471 | 2.31 | 348 | 0.473 |
| 64 | ARK3-NI | exact | 351 | 350 | 1.88e-08 | 1.9e-08 | 1.517e+04 | 1.512e+04 | 0.127 | 0.582 | 350 | 0.127 |
| 64 | SDIRK3 | exact | 282 | 281 | 1.89e-08 | 1.91e-08 | 2.558e+04 | 2.556e+04 | 0.075 | 0.413 | 286 | 0.0748 |
| 64 | SSPRK3 | exact | 3914 | 3913 | 1.33e-08 | 1.55e-07 | 1.185e+04 | 1.185e+04 | 0.162 | 1.14 | 3942 | 0.161 |
| 64 | ETDRK4 | exact | 63 | 62 | 1.82e-08 | 1.94e-08 | 3360 | 3311 | 0.571 | 1.74 | 63 | 0.571 |
| 64 | ROS3P | exact | 481 | 480 | 1.89e-08 | 1.9e-08 | 1.732e+04 | 1.73e+04 | 0.111 | 0.596 | 479 | 0.111 |
| 64 | BDF4 | exact | 326 | 325 | 1.88e-08 | 1.9e-08 | 9996 | 9968 | 0.192 | 1.02 | 326 | 0.192 |
| 128 | ARK3 | exact | 1027 | 1026 | 7.69e-10 | 7.71e-10 | 1.2e+04 | 1.199e+04 | 0.249 | 1.42 | 1026 | 0.249 |
| 128 | ARK3-NI | exact | 1031 | 1030 | 7.69e-10 | 7.71e-10 | 4.462e+04 | 4.457e+04 | 0.0668 | 0.362 | 1030 | 0.0669 |
| 128 | SDIRK3 | exact | 828 | 827 | 7.68e-10 | 7.71e-10 | 6.216e+04 | 6.208e+04 | 0.048 | 0.3 | 839 | 0.0474 |
| 128 | SSPRK3 | exact | 3954 | 3953 | 2e-10 | 1.18e-09 | 1.197e+04 | 1.197e+04 | 0.249 | 2.03 | 3942 | 0.25 |
| 128 | ETDRK4 | exact | 142 | 141 | 7.52e-10 | 7.74e-10 | 7318 | 7270 | 0.408 | 1.49 | 143 | 0.405 |
| 128 | ROS3P | exact | 1403 | 1402 | 7.7e-10 | 7.71e-10 | 4.562e+04 | 4.559e+04 | 0.0654 | 0.398 | 1398 | 0.0656 |
| 128 | BDF4 | exact | 735 | 734 | 7.7e-10 | 7.74e-10 | 2.164e+04 | 2.162e+04 | 0.138 | 0.853 | 737 | 0.137 |
| 256 | ARK3 | exact nm | 3016 | 3015 | 3.07e-11 | 3.07e-11 | 3.527e+04 | 3.525e+04 | 0.158 | 0.954 | 3070 | 0.155 |
| 256 | ARK3-NI | exact | 3026 | 3025 | 3.07e-11 | 3.08e-11 | 1.3099e+05 | 1.3094e+05 | 0.0424 | 0.244 | 3082 | 0.0416 |
| 256 | SDIRK3 | exact | 2428 | 2427 | 3.07e-11 | 3.08e-11 | 1.6866e+05 | 1.6859e+05 | 0.0329 | 0.218 | 2511 | 0.032 |
| 256 | SSPRK3 | exact | 3969 | 3968 | 2.26e-11 | 1.75e-10 | 1.202e+04 | 1.202e+04 | 0.462 | 3.96 | 3986 | 0.46 |
| 256 | ETDRK4 | exact | 318 | 317 | 3.07e-11 | 3.11e-11 | 1.573e+04 | 1.569e+04 | 0.353 | 1.42 | 326 | 0.345 |
| 256 | ROS3P | exact | 4120 | 4119 | 3.07e-11 | 3.08e-11 | 1.3355e+05 | 1.3351e+05 | 0.0416 | 0.268 | 4184 | 0.041 |
| 256 | BDF4 | exact | 1656 | 1655 | 3.07e-11 | 3.08e-11 | 4.622e+04 | 4.621e+04 | 0.12 | 0.78 | 1684 | 0.118 |

### Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 256
Final time T = 1. h_RK3 = 0.001934. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_0p7__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 129 | 4.38e-06 | 4.47e-06 | 229.1 | 861.8 | 1091 | 75% / 79% **flag** | 229 / 45 | 217 / 45 | 1 | 43 | 0.83 | 0.422 | rejected_regime |
| 8 | 0.125 | 64.6 | 2.07e-06 | 2.45e-06 | 1811 | 266.3 | 2078 | 38% / 13% **flag** | 324 / 273 | 313 / 275 | 3 | 52.4 | 0.925 | 0.974 | rejected_regime |
| 16 | 0.0625 | 32.3 | 2.93e-07 | 3.16e-07 | 658.8 | 178.5 | 837.3 | 19% / 21% | 130 / 97 | 133 / 110 | 0 | 6.38 | 0.344 | 0.387 | ok |
| 32 | 0.0312 | 16.2 | 4e-09 | 3.16e-09 | 936.7 | 144.4 | 1081 | 9.4% / 13% | 163 / 137 | 182 / 166 | 0 | 3.69 | 0.148 | 0.53 | ok |
| 64 | 0.0156 | 8.08 | 3e-10 | 2.92e-10 | 1338 | 137.3 | 1475 | 4.7% / 9.3% | 219 / 194 | 270 / 255 | 0 | 2.16 | 0.0619 | 0.704 | ok |
| 128 | 0.00781 | 4.04 | 1.47e-10 | 1.62e-10 | 1771 | 130.2 | 1902 | 2.3% / 6.8% | 277 / 253 | 392 / 378 | 0 | 1.02 | 0.0334 | 0.927 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 27 | 26 | 4.13e-06 | 4.61e-06 | 220.1 | 211.6 | 1.04 | 3.72 | 27 | 1.04 |
| 4 (rung rejected) | ARK3-NI | exact | 27 | 26 | 3.98e-06 | 4.44e-06 | 895.6 | 862.1 | 0.256 | 0.682 | 27 | 0.256 |
| 4 (rung rejected) | SDIRK3 | exact | 29 | 28 | 4.35e-06 | 4.82e-06 | 3615 | 3573 | 0.0634 | 0.267 | 30 | 0.0631 |
| 4 (rung rejected) | SSPRK3 | exact | 529 | 528 | 1.38e-06 | 7.48e-06 | 1600 | 1597 | 0.143 | 0.967 | 529 | 0.143 |
| 4 (rung rejected) | ETDRK4 | exact | 14 | 13 | 3.32e-06 | 4.46e-06 | 2109 | 2041 | 0.109 | 0.384 | 14 | 0.109 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 639.2 | 508.2 | 0.359 | 0.894 | 6 | 0.359 |
| 4 (rung rejected) | ROS3P | exact | 44 | 43 | 4.13e-06 | 4.42e-06 | 2152 | 2104 | 0.106 | 0.5 | 44 | 0.106 |
| 4 (rung rejected) | BDF4 | exact | 34 | 33 | 4.34e-06 | 4.88e-06 | 1717 | 1673 | 0.133 | 0.664 | 34 | 0.133 |
| 8 (rung rejected) | ARK3 | exact | 35 | 34 | 1.93e-06 | 2.1e-06 | 287.8 | 279.4 | 6.29 | 5.64 | 34 | 6.48 |
| 8 (rung rejected) | ARK3-NI | exact | 34 | 33 | 2.03e-06 | 2.21e-06 | 1127 | 1094 | 1.61 | 1.3 | 33 | 1.66 |
| 8 (rung rejected) | SDIRK3 | exact | 38 | 37 | 1.98e-06 | 2.14e-06 | 4280 | 4205 | 0.423 | 0.562 | 36 | 0.442 |
| 8 (rung rejected) | SSPRK3 | exact | 529 | 528 | 1.38e-06 | 7.48e-06 | 1600 | 1597 | 1.13 | 2.23 | 530 | 1.13 |
| 8 (rung rejected) | ETDRK4 | exact | 16 | 15 | 1.96e-06 | 2.53e-06 | 2346 | 2237 | 0.772 | 0.808 | 16 | 0.772 |
| 8 (rung rejected) | EXPRB43 | exact | 7 | 6 | 1.32e-06 | 2.41e-06 | 754.8 | 639.2 | 2.4 | 1.92 | 6 | 2.83 |
| 8 (rung rejected) | ROS3P | exact | 56 | 55 | 2.04e-06 | 2.15e-06 | 2506 | 2465 | 0.723 | 1.01 | 54 | 0.747 |
| 8 (rung rejected) | BDF4 | exact | 41 | 40 | 2.06e-06 | 2.28e-06 | 1942 | 1920 | 0.933 | 1.38 | 39 | 0.958 |
| 16 | ARK3 | exact | 67 | 66 | 2.85e-07 | 2.98e-07 | 558.7 | 550.2 | 1.18 | 1.54 | 67 | 1.18 |
| 16 | ARK3-NI | exact | 66 | 65 | 2.87e-07 | 3e-07 | 2172 | 2140 | 0.303 | 0.265 | 67 | 0.298 |
| 16 | SDIRK3 | exact | 73 | 72 | 2.89e-07 | 3.01e-07 | 7059 | 6971 | 0.0933 | 0.14 | 72 | 0.0945 |
| 16 | SSPRK3 | exact | 530 | 529 | 8.24e-08 | 1.38e-06 | 1603 | 1600 | 0.411 | 0.926 | 530 | 0.411 |
| 16 | ETDRK4 | exact | 26 | 25 | 2.85e-07 | 3.33e-07 | 3145 | 3082 | 0.209 | 0.25 | 26 | 0.209 |
| 16 | EXPRB43 | exact | 11 | 10 | 2.25e-07 | 3.27e-07 | 1199 | 1078 | 0.549 | 0.57 | 10 | 0.611 |
| 16 | ROS3P | exact | 109 | 108 | 2.86e-07 | 2.94e-07 | 4274 | 4257 | 0.154 | 0.237 | 108 | 0.155 |
| 16 | BDF4 | exact | 67 | 66 | 2.92e-07 | 3.1e-07 | 2055 | 2061 | 0.321 | 0.511 | 66 | 0.32 |
| 32 | ARK3 | exact | 281 | 280 | 3.96e-09 | 4.01e-09 | 2370 | 2362 | 0.395 | 0.575 | 314 | 0.354 |
| 32 | ARK3-NI | exact | 277 | 276 | 3.99e-09 | 4.03e-09 | 8155 | 8129 | 0.115 | 0.11 | 312 | 0.104 |
| 32 | SDIRK3 | exact | 307 | 306 | 4e-09 | 4.04e-09 | 2.067e+04 | 2.066e+04 | 0.0453 | 0.0661 | 337 | 0.0436 |
| 32 | SSPRK3 | exact | 536 | 535 | 1.91e-09 | 6.22e-09 | 1622 | 1619 | 0.578 | 1.28 | 537 | 0.577 |
| 32 | ETDRK4 | exact | 76 | 75 | 3.96e-09 | 4.17e-09 | 6355 | 6279 | 0.147 | 0.177 | 82 | 0.138 |
| 32 | EXPRB43 | exact | 31 | 30 | 3.77e-09 | 4.29e-09 | 2773 | 2689 | 0.338 | 0.404 | 31 | 0.338 |
| 32 | ROS3P | exact | 457 | 456 | 3.98e-09 | 4.01e-09 | 1.393e+04 | 1.391e+04 | 0.0672 | 0.1 | 503 | 0.0668 |
| 32 | BDF4 | exact | 197 | 196 | 3.93e-09 | 4.01e-09 | 4496 | 4472 | 0.208 | 0.312 | 208 | 0.197 |
| 64 | ARK3 | exact | 666 | 665 | 2.99e-10 | 3e-10 | 5629 | 5621 | 0.238 | 0.319 | 696 | 0.227 |
| 64 | ARK3-NI | exact | 658 | 657 | 2.99e-10 | 3e-10 | 1.529e+04 | 1.527e+04 | 0.0875 | 0.0858 | 692 | 0.0832 |
| 64 | SDIRK3 | exact | 730 | 729 | 2.99e-10 | 3e-10 | 4.415e+04 | 4.409e+04 | 0.0303 | 0.0412 | 747 | 0.0296 |
| 64 | SSPRK3 | exact | 839 | 838 | 2.99e-10 | 3e-10 | 2540 | 2537 | 0.527 | 1.09 | 854 | 0.518 |
| 64 | ETDRK4 | exact | 145 | 144 | 3e-10 | 3.08e-10 | 1.008e+04 | 1.002e+04 | 0.133 | 0.152 | 149 | 0.129 |
| 64 | EXPRB43 | exact | 59 | 58 | 2.91e-10 | 3.12e-10 | 4435 | 4404 | 0.302 | 0.354 | 56 | 0.311 |
| 64 | ROS3P | exact | 1084 | 1083 | 2.99e-10 | 3e-10 | 3.023e+04 | 3.021e+04 | 0.0443 | 0.0614 | 1114 | 0.0431 |
| 64 | BDF4 | exact | 376 | 375 | 2.97e-10 | 3e-10 | 7844 | 7820 | 0.171 | 0.236 | 377 | 0.17 |
| 128 | ARK3 | exact | 846 | 845 | 1.46e-10 | 1.47e-10 | 7153 | 7145 | 0.248 | 0.331 | 846 | 0.248 |
| 128 | ARK3-NI | exact | 835 | 834 | 1.46e-10 | 1.47e-10 | 1.942e+04 | 1.939e+04 | 0.0912 | 0.0873 | 841 | 0.0906 |
| 128 | SDIRK3 | exact | 926 | 925 | 1.46e-10 | 1.47e-10 | 5.556e+04 | 5.549e+04 | 0.0319 | 0.0431 | 908 | 0.0325 |
| 128 | SSPRK3 | exact | 1065 | 1064 | 1.46e-10 | 1.47e-10 | 3225 | 3222 | 0.549 | 1.11 | 1039 | 0.563 |
| 128 | ETDRK4 | exact | 174 | 173 | 1.45e-10 | 1.48e-10 | 1.186e+04 | 1.181e+04 | 0.149 | 0.17 | 172 | 0.151 |
| 128 | EXPRB43 | exact | 71 | 70 | 1.39e-10 | 1.47e-10 | 5092 | 5034 | 0.348 | 0.409 | 65 | 0.376 |
| 128 | ROS3P | exact | 1390 | 1389 | 1.46e-10 | 1.47e-10 | 3.824e+04 | 3.822e+04 | 0.0463 | 0.0638 | 1357 | 0.047 |
| 128 | BDF4 | exact | 449 | 448 | 1.46e-10 | 1.47e-10 | 8999 | 8976 | 0.197 | 0.269 | 437 | 0.202 |

### Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 512
Final time T = 1. h_RK3 = 0.0005028. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_0p7__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 497 | 4.38e-06 | 4.48e-06 | 242.5 | 1008 | 1250 | 75% / 81% **flag** | 241 / 42 | 229 / 42 | 1 | 40 | 0.829 | 0.532 | rejected_regime |
| 8 | 0.125 | 249 | 3.17e-06 | 3.75e-06 | 1761 | 302.6 | 2064 | 38% / 15% **flag** | 275 / 225 | 266 / 228 | 2 | 43.2 | 0.896 | 1.03 | ok |
| 16 | 0.0625 | 124 | 2.93e-07 | 3.16e-07 | 778.5 | 202.4 | 980.9 | 19% / 21% | 130 / 97 | 133 / 110 | 0 | 6.38 | 0.344 | 0.492 | ok |
| 32 | 0.0312 | 62.2 | 4e-09 | 3.15e-09 | 1108 | 164.8 | 1272 | 9.4% / 13% | 163 / 137 | 182 / 166 | 0 | 3.69 | 0.148 | 0.653 | ok |
| 64 | 0.0156 | 31.1 | 2.75e-10 | 2.73e-10 | 1591 | 156.4 | 1747 | 4.7% / 9% | 220 / 195 | 271 / 256 | 0 | 2.18 | 0.0616 | 0.903 | ok |
| 128 | 0.00781 | 15.5 | 1.44e-10 | 1.6e-10 | 2105 | 148.1 | 2254 | 2.3% / 6.6% | 278 / 254 | 393 / 379 | 0 | 1.02 | 0.0335 | 1.17 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 27 | 26 | 4.13e-06 | 4.61e-06 | 249.8 | 240.2 | 0.971 | 3.78 | 27 | 0.971 |
| 4 (rung rejected) | ARK3-NI | exact | 27 | 26 | 3.98e-06 | 4.44e-06 | 1048 | 1009 | 0.231 | 0.665 | 27 | 0.231 |
| 4 (rung rejected) | SDIRK3 | exact | 29 | 28 | 4.35e-06 | 4.82e-06 | 3895 | 3852 | 0.0623 | 0.297 | 30 | 0.0618 |
| 4 (rung rejected) | SSPRK3 | exact | 2220 | 2219 | 4.87e-07 | 1e-05 | 6727 | 6724 | 0.036 | 0.261 | 2220 | 0.036 |
| 4 (rung rejected) | ETDRK4 | exact | 14 | 13 | 3.32e-06 | 4.45e-06 | 2449 | 2317 | 0.099 | 0.457 | 14 | 0.099 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 810.2 | 641.1 | 0.299 | 0.949 | 6 | 0.299 |
| 4 (rung rejected) | ROS3P | exact | 44 | 43 | 4.13e-06 | 4.42e-06 | 2335 | 2283 | 0.104 | 0.508 | 44 | 0.104 |
| 4 (rung rejected) | BDF4 | exact | 34 | 33 | 4.34e-06 | 4.88e-06 | 1835 | 1791 | 0.132 | 0.707 | 34 | 0.132 |
| 8 | ARK3 | exact | 30 | 29 | 3.04e-06 | 3.35e-06 | 278.6 | 269 | 6.32 | 6.61 | 29 | 6.55 |
| 8 | ARK3-NI | exact | 30 | 29 | 2.93e-06 | 3.23e-06 | 1165 | 1126 | 1.51 | 1.18 | 29 | 1.56 |
| 8 | SDIRK3 | exact | 33 | 32 | 2.99e-06 | 3.27e-06 | 4143 | 4081 | 0.425 | 0.542 | 31 | 0.441 |
| 8 | SSPRK3 | exact | 2220 | 2219 | 4.87e-07 | 1e-05 | 6727 | 6724 | 0.262 | 0.504 | 2220 | 0.262 |
| 8 | ETDRK4 | exact | 15 | 14 | 2.53e-06 | 3.32e-06 | 2600 | 2449 | 0.677 | 0.839 | 14 | 0.719 |
| 8 | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 810.2 | 641.1 | 2.17 | 1.83 | 6 | 2.17 |
| 8 | ROS3P | exact | 49 | 48 | 3.02e-06 | 3.21e-06 | 2580 | 2524 | 0.683 | 0.892 | 47 | 0.711 |
| 8 | BDF4 | exact | 37 | 36 | 3.1e-06 | 3.46e-06 | 1962 | 1935 | 0.897 | 1.28 | 35 | 0.934 |
| 16 | ARK3 | exact | 67 | 66 | 2.85e-07 | 2.98e-07 | 634.1 | 624.5 | 1.23 | 1.68 | 67 | 1.23 |
| 16 | ARK3-NI | exact | 66 | 65 | 2.87e-07 | 3e-07 | 2547 | 2508 | 0.306 | 0.282 | 67 | 0.301 |
| 16 | SDIRK3 | exact | 73 | 72 | 2.89e-07 | 3.01e-07 | 7577 | 7492 | 0.103 | 0.146 | 72 | 0.104 |
| 16 | SSPRK3 | exact | 2225 | 2224 | 3.15e-08 | 6.44e-07 | 6742 | 6739 | 0.115 | 0.239 | 2225 | 0.115 |
| 16 | ETDRK4 | exact | 26 | 25 | 2.85e-07 | 3.33e-07 | 3667 | 3539 | 0.212 | 0.303 | 26 | 0.212 |
| 16 | EXPRB43 | exact | 11 | 10 | 2.25e-07 | 3.27e-07 | 1496 | 1375 | 0.52 | 0.588 | 10 | 0.566 |
| 16 | ROS3P | exact | 109 | 108 | 2.86e-07 | 2.94e-07 | 4642 | 4625 | 0.168 | 0.241 | 108 | 0.168 |
| 16 | BDF4 | exact | 67 | 66 | 2.91e-07 | 3.09e-07 | 2253 | 2238 | 0.346 | 0.524 | 66 | 0.348 |
| 32 | ARK3 | exact | 281 | 280 | 3.96e-09 | 4.01e-09 | 2690 | 2681 | 0.412 | 0.554 | 314 | 0.368 |
| 32 | ARK3-NI | exact | 277 | 276 | 3.99e-09 | 4.03e-09 | 9607 | 9577 | 0.115 | 0.103 | 313 | 0.104 |
| 32 | SDIRK3 | exact | 307 | 306 | 4e-09 | 4.03e-09 | 2.368e+04 | 2.367e+04 | 0.0468 | 0.0643 | 338 | 0.0448 |
| 32 | SSPRK3 | exact | 2235 | 2234 | 1.56e-09 | 6.75e-09 | 6773 | 6770 | 0.164 | 0.312 | 2238 | 0.163 |
| 32 | ETDRK4 | exact | 76 | 75 | 3.95e-09 | 4.17e-09 | 7622 | 7565 | 0.145 | 0.2 | 82 | 0.137 |
| 32 | EXPRB43 | exact | 31 | 30 | 3.77e-09 | 4.29e-09 | 3745 | 3655 | 0.296 | 0.375 | 31 | 0.296 |
| 32 | ROS3P | exact | 457 | 456 | 3.98e-09 | 4.01e-09 | 1.52e+04 | 1.517e+04 | 0.0729 | 0.098 | 503 | 0.0724 |
| 32 | BDF4 | exact | 197 | 196 | 3.93e-09 | 4.01e-09 | 4940 | 4914 | 0.224 | 0.309 | 208 | 0.212 |
| 64 | ARK3 | exact | 685 | 684 | 2.75e-10 | 2.76e-10 | 6572 | 6562 | 0.242 | 0.316 | 712 | 0.233 |
| 64 | ARK3-NI | exact | 677 | 676 | 2.74e-10 | 2.76e-10 | 1.865e+04 | 1.862e+04 | 0.0853 | 0.0809 | 708 | 0.0816 |
| 64 | SDIRK3 | exact | 751 | 750 | 2.74e-10 | 2.75e-10 | 5.004e+04 | 4.998e+04 | 0.0318 | 0.0411 | 764 | 0.0313 |
| 64 | SSPRK3 | exact | 2239 | 2238 | 2.06e-10 | 8.94e-10 | 6785 | 6782 | 0.234 | 0.431 | 2242 | 0.234 |
| 64 | ETDRK4 | exact | 149 | 148 | 2.68e-10 | 2.76e-10 | 1.272e+04 | 1.266e+04 | 0.125 | 0.171 | 151 | 0.124 |
| 64 | EXPRB43 | exact | 60 | 59 | 2.73e-10 | 2.91e-10 | 6155 | 6099 | 0.258 | 0.328 | 57 | 0.268 |
| 64 | ROS3P | exact | 1115 | 1114 | 2.75e-10 | 2.76e-10 | 3.395e+04 | 3.392e+04 | 0.0469 | 0.0604 | 1140 | 0.0458 |
| 64 | BDF4 | exact | 384 | 383 | 2.72e-10 | 2.75e-10 | 9561 | 9542 | 0.166 | 0.221 | 383 | 0.167 |
| 128 | ARK3 | exact | 850 | 849 | 1.44e-10 | 1.45e-10 | 8157 | 8148 | 0.258 | 0.33 | 851 | 0.258 |
| 128 | ARK3-NI | exact | 840 | 839 | 1.44e-10 | 1.44e-10 | 2.315e+04 | 2.312e+04 | 0.091 | 0.0835 | 847 | 0.0902 |
| 128 | SDIRK3 | exact | 932 | 931 | 1.44e-10 | 1.44e-10 | 6.058e+04 | 6.052e+04 | 0.0348 | 0.0449 | 913 | 0.0355 |
| 128 | SSPRK3 | exact | 2241 | 2240 | 1.37e-10 | 4.19e-10 | 6791 | 6788 | 0.31 | 0.557 | 2244 | 0.31 |
| 128 | ETDRK4 | exact | 175 | 174 | 1.41e-10 | 1.44e-10 | 1.453e+04 | 1.446e+04 | 0.145 | 0.191 | 173 | 0.146 |
| 128 | EXPRB43 | exact | 71 | 70 | 1.39e-10 | 1.47e-10 | 7044 | 6948 | 0.299 | 0.377 | 66 | 0.319 |
| 128 | ROS3P | exact | 1399 | 1398 | 1.44e-10 | 1.44e-10 | 4.196e+04 | 4.194e+04 | 0.0502 | 0.0643 | 1365 | 0.051 |
| 128 | BDF4 | exact | 451 | 450 | 1.43e-10 | 1.44e-10 | 1.084e+04 | 1.081e+04 | 0.194 | 0.246 | 438 | 0.2 |

### Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 1024
Final time T = 1. h_RK3 = 0.0001259. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_0p7__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 1.99e+03 | 4.38e-06 | 4.48e-06 | 272.4 | 1091 | 1364 | 75% / 80% **flag** | 240 / 42 | 228 / 42 | 1 | 40 | 0.829 | 1.73 | rejected_regime |
| 8 | 0.125 | 993 | 3.15e-06 | 3.74e-06 | 2046 | 351.4 | 2397 | 38% / 15% **flag** | 265 / 215 | 256 / 218 | 2 | 41.2 | 0.895 | 2.49 | ok |
| 16 | 0.0625 | 497 | 2.91e-07 | 3.12e-07 | 1018 | 247.4 | 1266 | 19% / 20% | 140 / 104 | 143 / 117 | 0 | 6.92 | 0.344 | 2.13 | ok |
| 32 | 0.0312 | 248 | 6.08e-09 | 6.06e-09 | 1430 | 210.1 | 1640 | 9.4% / 13% | 175 / 145 | 194 / 174 | 0 | 3.97 | 0.148 | 3.35 | ok |
| 64 | 0.0156 | 124 | 2.75e-10 | 2.73e-10 | 1942 | 183.1 | 2125 | 4.7% / 8.6% | 220 / 195 | 271 / 256 | 0 | 2.18 | 0.0616 | 5.61 | ok |
| 128 | 0.00781 | 62.1 | 1.44e-10 | 1.6e-10 | 2567 | 172.9 | 2740 | 2.3% / 6.3% | 278 / 254 | 393 / 379 | 0 | 1.02 | 0.0335 | 9.51 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 27 | 26 | 4.13e-06 | 4.61e-06 | 295.4 | 284.1 | 0.922 | 9.17 | 27 | 0.922 |
| 4 (rung rejected) | ARK3-NI | exact | 27 | 26 | 3.98e-06 | 4.44e-06 | 1305 | 1256 | 0.209 | 1.64 | 27 | 0.209 |
| 4 (rung rejected) | SDIRK3 | exact | 29 | 28 | 4.35e-06 | 4.82e-06 | 3831 | 3813 | 0.0711 | 0.764 | 30 | 0.0701 |
| 4 (rung rejected) | SSPRK3 | exact nm | 9093 | 9092 | 8.53e-07 | 4.62e-06 | 2.758e+04 | 2.758e+04 | 0.00988 | 0.165 | 9090 | 0.00988 |
| 4 (rung rejected) | ETDRK4 | exact | 14 | 13 | 3.32e-06 | 4.45e-06 | 2551 | 2423 | 0.107 | 1.2 | 14 | 0.107 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 878.8 | 686.5 | 0.31 | 2.34 | 6 | 0.31 |
| 4 (rung rejected) | ROS3P | exact | 44 | 43 | 4.13e-06 | 4.42e-06 | 2341 | 2289 | 0.116 | 1.31 | 44 | 0.116 |
| 4 (rung rejected) | BDF4 | exact | 34 | 33 | 4.34e-06 | 4.88e-06 | 1822 | 1779 | 0.15 | 1.8 | 34 | 0.15 |
| 8 | ARK3 | exact | 30 | 29 | 3.04e-06 | 3.35e-06 | 329.5 | 318.2 | 6.21 | 11.8 | 29 | 6.43 |
| 8 | ARK3-NI | exact | 30 | 29 | 2.93e-06 | 3.23e-06 | 1451 | 1404 | 1.41 | 2.15 | 29 | 1.46 |
| 8 | SDIRK3 | exact | 33 | 32 | 2.99e-06 | 3.27e-06 | 4070 | 4014 | 0.503 | 1.04 | 32 | 0.51 |
| 8 | SSPRK3 | exact nm | 9090 | 9089 | 2.39e-07 | 8.67e-06 | 2.757e+04 | 2.757e+04 | 0.0742 | 0.235 | 9090 | 0.0742 |
| 8 | ETDRK4 | exact | 15 | 14 | 2.53e-06 | 3.32e-06 | 2677 | 2551 | 0.764 | 1.66 | 14 | 0.802 |
| 8 | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 878.8 | 686.5 | 2.33 | 3.35 | 6 | 2.33 |
| 8 | ROS3P | exact | 49 | 48 | 3.02e-06 | 3.21e-06 | 2589 | 2532 | 0.79 | 1.71 | 47 | 0.824 |
| 8 | BDF4 | exact | 37 | 36 | 3.1e-06 | 3.46e-06 | 1950 | 1916 | 1.05 | 2.26 | 35 | 1.09 |
| 16 | ARK3 | exact | 67 | 66 | 2.85e-07 | 2.98e-07 | 750 | 738.6 | 1.36 | 5.09 | 67 | 1.36 |
| 16 | ARK3-NI | exact | 66 | 65 | 2.87e-07 | 3e-07 | 3176 | 3127 | 0.321 | 0.906 | 67 | 0.316 |
| 16 | SDIRK3 | exact | 73 | 72 | 2.89e-07 | 3.01e-07 | 7497 | 7402 | 0.136 | 0.501 | 73 | 0.136 |
| 16 | SSPRK3 | exact nm | 9090 | 9089 | 2.39e-07 | 8.67e-06 | 2.757e+04 | 2.757e+04 | 0.0369 | 0.202 | 9106 | 0.0369 |
| 16 | ETDRK4 | exact | 26 | 25 | 2.84e-07 | 3.32e-07 | 3669 | 3578 | 0.278 | 1.07 | 26 | 0.278 |
| 16 | EXPRB43 | exact | 11 | 10 | 2.25e-07 | 3.27e-07 | 1604 | 1449 | 0.635 | 1.95 | 10 | 0.703 |
| 16 | ROS3P | exact | 109 | 108 | 2.86e-07 | 2.94e-07 | 4706 | 4688 | 0.216 | 0.824 | 108 | 0.217 |
| 16 | BDF4 | exact | 68 | 67 | 2.75e-07 | 2.91e-07 | 2285 | 2290 | 0.446 | 1.76 | 66 | 0.444 |
| 32 | ARK3 | exact | 244 | 243 | 6.04e-09 | 6.12e-09 | 2761 | 2750 | 0.518 | 2.41 | 253 | 0.499 |
| 32 | ARK3-NI | exact | 241 | 240 | 6.04e-09 | 6.12e-09 | 1.083e+04 | 1.08e+04 | 0.132 | 0.437 | 251 | 0.128 |
| 32 | SDIRK3 | exact | 267 | 266 | 6.07e-09 | 6.13e-09 | 2.11e+04 | 2.103e+04 | 0.0678 | 0.285 | 271 | 0.067 |
| 32 | SSPRK3 | exact | 9113 | 9112 | 4.98e-09 | 9.28e-09 | 2.764e+04 | 2.764e+04 | 0.0517 | 0.314 | 9119 | 0.0517 |
| 32 | ETDRK4 | exact | 69 | 68 | 5.81e-09 | 6.16e-09 | 7312 | 7210 | 0.196 | 0.903 | 70 | 0.194 |
| 32 | EXPRB43 | exact | 28 | 27 | 5.64e-09 | 6.52e-09 | 3835 | 3724 | 0.373 | 1.55 | 27 | 0.384 |
| 32 | ROS3P | exact | 397 | 396 | 6.07e-09 | 6.11e-09 | 1.39e+04 | 1.387e+04 | 0.103 | 0.444 | 405 | 0.101 |
| 32 | BDF4 | exact | 177 | 176 | 6.02e-09 | 6.16e-09 | 4592 | 4565 | 0.311 | 1.33 | 177 | 0.311 |
| 64 | ARK3 | exact | 685 | 684 | 2.75e-10 | 2.76e-10 | 7772 | 7761 | 0.25 | 1.45 | 712 | 0.24 |
| 64 | ARK3-NI | exact | 677 | 676 | 2.74e-10 | 2.76e-10 | 2.374e+04 | 2.37e+04 | 0.0818 | 0.361 | 708 | 0.0782 |
| 64 | SDIRK3 | exact | 751 | 750 | 2.74e-10 | 2.75e-10 | 5.033e+04 | 5.029e+04 | 0.0386 | 0.2 | 764 | 0.038 |
| 64 | SSPRK3 | exact | 9122 | 9121 | 1.31e-10 | 7.18e-10 | 2.767e+04 | 2.767e+04 | 0.0702 | 0.515 | 9119 | 0.0702 |
| 64 | ETDRK4 | exact | 149 | 148 | 2.68e-10 | 2.76e-10 | 1.328e+04 | 1.322e+04 | 0.146 | 0.838 | 151 | 0.144 |
| 64 | EXPRB43 | exact | 60 | 59 | 2.73e-10 | 2.91e-10 | 7164 | 7066 | 0.271 | 1.46 | 57 | 0.283 |
| 64 | ROS3P | exact | 1115 | 1114 | 2.75e-10 | 2.76e-10 | 3.516e+04 | 3.513e+04 | 0.0552 | 0.292 | 1140 | 0.054 |
| 64 | BDF4 | exact | 384 | 383 | 2.72e-10 | 2.75e-10 | 9931 | 9907 | 0.195 | 1.03 | 383 | 0.196 |
| 128 | ARK3 | exact | 850 | 849 | 1.44e-10 | 1.45e-10 | 9647 | 9636 | 0.266 | 1.99 | 852 | 0.265 |
| 128 | ARK3-NI | exact | 840 | 839 | 1.44e-10 | 1.44e-10 | 2.946e+04 | 2.943e+04 | 0.0871 | 0.489 | 847 | 0.0864 |
| 128 | SDIRK3 | exact | 932 | 931 | 1.44e-10 | 1.44e-10 | 6.107e+04 | 6.1e+04 | 0.042 | 0.279 | 913 | 0.0429 |
| 128 | SSPRK3 | exact nm | 9122 | 9121 | 1.31e-10 | 7.18e-10 | 2.767e+04 | 2.767e+04 | 0.0928 | 0.873 | 9131 | 0.0927 |
| 128 | ETDRK4 | exact | 175 | 174 | 1.41e-10 | 1.44e-10 | 1.536e+04 | 1.528e+04 | 0.167 | 1.23 | 172 | 0.17 |
| 128 | EXPRB43 | exact | 71 | 70 | 1.39e-10 | 1.47e-10 | 8382 | 8297 | 0.306 | 2.15 | 66 | 0.328 |
| 128 | ROS3P | exact | 1399 | 1398 | 1.44e-10 | 1.44e-10 | 4.351e+04 | 4.348e+04 | 0.059 | 0.4 | 1365 | 0.06 |
| 128 | BDF4 | exact | 451 | 450 | 1.43e-10 | 1.44e-10 | 1.143e+04 | 1.14e+04 | 0.224 | 1.49 | 438 | 0.231 |

### Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 2048
Final time T = 1. h_RK3 = 3.147e-05. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_0p7__M2048.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 7.94e+03 | 4.38e-06 | 4.48e-06 | 317.6 | 1319 | 1636 | 75% / 81% **flag** | 248 / 41 | 236 / 41 | 1 | 39 | 0.829 | 2.1 | rejected_regime |
| 8 | 0.125 | 3.97e+03 | 3.17e-06 | 3.75e-06 | 2717 | 576.5 | 3293 | 38% / 18% **flag** | 314 / 233 | 305 / 236 | 2 | 44.8 | 0.896 | 3.5 | ok |
| 16 | 0.0625 | 1.99e+03 | 2.91e-07 | 3.12e-07 | 1221 | 397.8 | 1619 | 19% / 25% | 152 / 101 | 155 / 114 | 0 | 6.69 | 0.344 | 2.49 | ok |
| 32 | 0.0312 | 993 | 5.11e-09 | 4.73e-09 | 1693 | 249.5 | 1942 | 9.4% / 13% | 168 / 139 | 189 / 168 | 0 | 3.76 | 0.148 | 3.76 | ok |
| 64 | 0.0156 | 497 | 3.79e-10 | 3.93e-10 | 2480 | 244.4 | 2724 | 4.7% / 9% | 232 / 202 | 283 / 263 | 0 | 2.3 | 0.0616 | 6.28 | ok |
| 128 | 0.00781 | 248 | 1.39e-10 | 1.54e-10 | 3237 | 213.1 | 3451 | 2.3% / 6.2% | 285 / 260 | 400 / 385 | 0 | 1.07 | 0.0792 | 10.8 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 63 | 62 | 1.09e-06 | 4.96e-06 | 814 | 800.9 | 0.39 | 3.69 | 63 | 0.39 |
| 4 (rung rejected) | ARK3-NI | exact | 41 | 40 | 3.99e-06 | 8.17e-06 | 2345 | 2294 | 0.135 | 0.928 | 44 | 0.126 |
| 4 (rung rejected) | SDIRK3 | exact | 29 | 28 | 4.35e-06 | 4.82e-06 | 4641 | 4611 | 0.0684 | 0.65 | 30 | 0.0678 |
| 4 (rung rejected) | SSPRK3 | exact nm | 36763 | 36762 | 3.39e-06 | 8.08e-06 | 1.1189e+05 | 1.1189e+05 | 0.00284 | 0.0345 | 36759 | 0.00284 |
| 4 (rung rejected) | ETDRK4 | exact | 14 | 13 | 3.32e-06 | 4.45e-06 | 2420 | 2375 | 0.131 | 1.02 | 14 | 0.131 |
| 4 (rung rejected) | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 830.1 | 627 | 0.383 | 1.84 | 6 | 0.383 |
| 4 (rung rejected) | ROS3P | exact | 44 | 43 | 4.13e-06 | 4.42e-06 | 2854 | 2789 | 0.111 | 1.08 | 44 | 0.111 |
| 4 (rung rejected) | BDF4 | exact | 34 | 33 | 4.34e-06 | 4.88e-06 | 2215 | 2163 | 0.143 | 1.51 | 34 | 0.143 |
| 8 | ARK3 | exact | 63 | 62 | 1.09e-06 | 4.96e-06 | 814 | 800.9 | 3.34 | 6.14 | 64 | 3.28 |
| 8 | ARK3-NI | exact | 43 | 42 | 1.98e-06 | 3.23e-06 | 2458 | 2404 | 1.11 | 1.48 | 44 | 1.08 |
| 8 | SDIRK3 | exact | 33 | 32 | 2.99e-06 | 3.27e-06 | 4958 | 4851 | 0.548 | 1.02 | 31 | 0.571 |
| 8 | SSPRK3 | exact nm | 36761 | 36760 | 9.66e-08 | 1.02e-05 | 1.1188e+05 | 1.1188e+05 | 0.0243 | 0.0578 | 36759 | 0.0243 |
| 8 | ETDRK4 | exact | 15 | 14 | 2.53e-06 | 3.32e-06 | 2549 | 2420 | 1.07 | 1.66 | 14 | 1.12 |
| 8 | EXPRB43 | exact | 6 | 5 | 2.41e-06 | 4.92e-06 | 830.1 | 627 | 3.27 | 3.08 | 6 | 3.27 |
| 8 | ROS3P | exact | 49 | 48 | 3.02e-06 | 3.21e-06 | 3160 | 3089 | 0.86 | 1.65 | 47 | 0.897 |
| 8 | BDF4 | exact | 37 | 36 | 3.1e-06 | 3.46e-06 | 2374 | 2333 | 1.14 | 2.35 | 35 | 1.19 |
| 16 | ARK3 | exact | 67 | 66 | 2.85e-07 | 2.98e-07 | 866.5 | 853.4 | 1.41 | 4.14 | 67 | 1.41 |
| 16 | ARK3-NI | exact | 66 | 65 | 2.87e-07 | 3e-07 | 3746 | 3690 | 0.326 | 0.715 | 67 | 0.321 |
| 16 | SDIRK3 | exact | 73 | 72 | 2.89e-07 | 3.01e-07 | 9091 | 8972 | 0.134 | 0.419 | 73 | 0.134 |
| 16 | SSPRK3 | exact nm | 36761 | 36760 | 9.66e-08 | 1.02e-05 | 1.1188e+05 | 1.1188e+05 | 0.0109 | 0.0411 | 36794 | 0.0109 |
| 16 | ETDRK4 | exact | 26 | 25 | 2.84e-07 | 3.32e-07 | 3667 | 3572 | 0.333 | 0.846 | 26 | 0.333 |
| 16 | EXPRB43 | exact | 11 | 10 | 2.25e-07 | 3.27e-07 | 1495 | 1347 | 0.817 | 1.53 | 10 | 0.906 |
| 16 | ROS3P | exact | 109 | 108 | 2.86e-07 | 2.94e-07 | 5795 | 5763 | 0.211 | 0.655 | 108 | 0.212 |
| 16 | BDF4 | exact | 68 | 67 | 2.75e-07 | 2.91e-07 | 2811 | 2818 | 0.434 | 1.4 | 66 | 0.433 |
| 32 | ARK3 | exact | 259 | 258 | 5.06e-09 | 5.12e-09 | 3387 | 3374 | 0.5 | 1.68 | 275 | 0.471 |
| 32 | ARK3-NI | exact | 255 | 254 | 5.11e-09 | 5.17e-09 | 1.343e+04 | 1.341e+04 | 0.126 | 0.32 | 273 | 0.119 |
| 32 | SDIRK3 | exact | 283 | 282 | 5.1e-09 | 5.15e-09 | 2.625e+04 | 2.618e+04 | 0.0645 | 0.222 | 295 | 0.0626 |
| 32 | SSPRK3 | exact | 36814 | 36813 | 1.45e-09 | 2.08e-08 | 1.1205e+05 | 1.1204e+05 | 0.0151 | 0.0611 | 36820 | 0.0151 |
| 32 | ETDRK4 | exact | 72 | 71 | 4.9e-09 | 5.19e-09 | 7559 | 7472 | 0.224 | 0.649 | 74 | 0.219 |
| 32 | EXPRB43 | exact | 29 | 28 | 4.91e-09 | 5.64e-09 | 3810 | 3703 | 0.444 | 1.1 | 28 | 0.457 |
| 32 | ROS3P | exact | 421 | 420 | 5.09e-09 | 5.12e-09 | 1.801e+04 | 1.798e+04 | 0.094 | 0.323 | 440 | 0.0906 |
| 32 | BDF4 | exact | 185 | 184 | 5.05e-09 | 5.16e-09 | 5956 | 5923 | 0.284 | 0.985 | 188 | 0.28 |
| 64 | ARK3 | exact | 616 | 615 | 3.78e-10 | 3.8e-10 | 8074 | 8061 | 0.307 | 1.18 | 630 | 0.3 |
| 64 | ARK3-NI | exact | 608 | 607 | 3.79e-10 | 3.81e-10 | 2.573e+04 | 2.569e+04 | 0.0964 | 0.297 | 627 | 0.0935 |
| 64 | SDIRK3 | exact | 675 | 674 | 3.78e-10 | 3.79e-10 | 5.429e+04 | 5.421e+04 | 0.0457 | 0.177 | 676 | 0.0456 |
| 64 | SSPRK3 | exact nm | 36836 | 36835 | 1.66e-10 | 6.5e-10 | 1.1211e+05 | 1.1211e+05 | 0.0221 | 0.102 | 36821 | 0.0221 |
| 64 | ETDRK4 | exact | 137 | 136 | 3.75e-10 | 3.87e-10 | 1.272e+04 | 1.262e+04 | 0.195 | 0.653 | 138 | 0.194 |
| 64 | EXPRB43 | exact | 56 | 55 | 3.59e-10 | 3.85e-10 | 6839 | 6718 | 0.363 | 1.08 | 52 | 0.393 |
| 64 | ROS3P | exact | 1002 | 1001 | 3.79e-10 | 3.8e-10 | 3.895e+04 | 3.891e+04 | 0.0637 | 0.248 | 1009 | 0.0632 |
| 64 | BDF4 | exact | 354 | 353 | 3.77e-10 | 3.81e-10 | 1.079e+04 | 1.077e+04 | 0.23 | 0.905 | 350 | 0.232 |
| 128 | ARK3 | exact | 861 | 860 | 1.39e-10 | 1.39e-10 | 1.129e+04 | 1.128e+04 | 0.287 | 1.41 | 862 | 0.286 |
| 128 | ARK3-NI | exact | 850 | 849 | 1.39e-10 | 1.39e-10 | 3.599e+04 | 3.595e+04 | 0.09 | 0.359 | 857 | 0.0892 |
| 128 | SDIRK3 | exact | 943 | 942 | 1.39e-10 | 1.39e-10 | 7.547e+04 | 7.539e+04 | 0.0429 | 0.221 | 924 | 0.0438 |
| 128 | SSPRK3 | exact | 36840 | 36839 | 3.9e-11 | 3.58e-10 | 1.1212e+05 | 1.1212e+05 | 0.0289 | 0.176 | 36857 | 0.0289 |
| 128 | ETDRK4 | exact | 176 | 175 | 1.38e-10 | 1.41e-10 | 1.6e+04 | 1.592e+04 | 0.202 | 0.898 | 174 | 0.205 |
| 128 | EXPRB43 | exact | 72 | 71 | 1.32e-10 | 1.39e-10 | 8687 | 8576 | 0.373 | 1.51 | 66 | 0.405 |
| 128 | ROS3P | exact | 1419 | 1418 | 1.39e-10 | 1.39e-10 | 5.422e+04 | 5.419e+04 | 0.0597 | 0.304 | 1383 | 0.0609 |
| 128 | BDF4 | exact | 455 | 454 | 1.38e-10 | 1.39e-10 | 1.42e+04 | 1.417e+04 | 0.228 | 1.19 | 442 | 0.236 |

### Transport by a varying velocity with nonlinear diffusion, n = 3, M = 256
Final time T = 1. h_RK3 = 0.0003213. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 778 | 5.55e-07 | 7.44e-07 | 552.6 | 1741 | 2293 | 75% / 76% **flag** | 448 / 99 | 420 / 94 | 1 | 92 | 0.867 | 0.898 | rejected_regime |
| 8 | 0.125 | 389 | 5.38e-07 | 7.2e-07 | 1810 | 548 | 2358 | 38% / 23% **flag** | 458 / 348 | 432 / 340 | 5 | 66 | 0.79 | 0.94 | rejected_regime |
| 16 | 0.0625 | 194 | 1.88e-07 | 4.4e-07 | 2841 | 178.5 | 3020 | 19% / 5.9% | 472 / 427 | 450 / 427 | 13 | 30.8 | 0.784 | 1.34 | rejected_regime |
| 32 | 0.0312 | 97.2 | 4.24e-08 | 4.18e-08 | 1916 | 144.4 | 2061 | 9.4% / 7% | 309 / 283 | 328 / 312 | 0 | 8.72 | 0.446 | 0.936 | ok |
| 64 | 0.0156 | 48.6 | 1.9e-09 | 1.88e-09 | 2023 | 137.3 | 2160 | 4.7% / 6.4% | 321 / 296 | 372 / 357 | 0 | 3.84 | 0.228 | 0.99 | ok |
| 128 | 0.00781 | 24.3 | 1.56e-10 | 2.65e-10 | 2456 | 130.2 | 2586 | 2.3% / 5% | 379 / 355 | 494 / 480 | 0 | 1.83 | 0.124 | 1.21 | ok |
| 256 | 0.00391 | 12.2 | 1.38e-10 | 2.52e-10 | 3551 | 94.61 | 3646 | 1.2% / 2.6% | 526 / 507 | 769 / 760 | 0 | 1 | – | 1.73 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 123 | 122 | 5.46e-07 | 5.59e-07 | 1033 | 1024 | 0.535 | 2.22 | 160 | 0.411 |
| 4 (rung rejected) | ARK3-NI | exact | 127 | 126 | 5.45e-07 | 5.57e-07 | 4304 | 4271 | 0.128 | 0.374 | 161 | 0.102 |
| 4 (rung rejected) | SDIRK3 | exact | 74 | 73 | 5.44e-07 | 5.66e-07 | 8466 | 8373 | 0.0653 | 0.292 | 93 | 0.0547 |
| 4 (rung rejected) | SSPRK3 | exact | 3138 | 3137 | 2.46e-07 | 3.2e-06 | 9508 | 9505 | 0.0581 | 0.365 | 3138 | 0.0581 |
| 4 (rung rejected) | ETDRK4 | exact | 46 | 45 | 5.26e-07 | 5.71e-07 | 9945 | 9860 | 0.0556 | 0.193 | 58 | 0.0479 |
| 4 (rung rejected) | EXPRB43 | exact | 30 | 29 | 5.04e-07 | 5.83e-07 | 6375 | 6233 | 0.0867 | 0.297 | 38 | 0.0825 |
| 4 (rung rejected) | ROS3P | exact | 108 | 107 | 5.42e-07 | 5.57e-07 | 5281 | 5237 | 0.105 | 0.483 | 128 | 0.0965 |
| 4 (rung rejected) | BDF4 | exact | 79 | 78 | 5.4e-07 | 5.67e-07 | 4176 | 4132 | 0.132 | 0.616 | 75 | 0.138 |
| 8 (rung rejected) | ARK3 | exact | 124 | 123 | 5.33e-07 | 5.46e-07 | 1041 | 1033 | 1.74 | 2.3 | 162 | 1.33 |
| 8 (rung rejected) | ARK3-NI | exact | 128 | 127 | 5.32e-07 | 5.45e-07 | 4337 | 4304 | 0.417 | 0.389 | 163 | 0.329 |
| 8 (rung rejected) | SDIRK3 | exact | 75 | 74 | 5.24e-07 | 5.44e-07 | 8585 | 8466 | 0.211 | 0.302 | 95 | 0.176 |
| 8 (rung rejected) | SSPRK3 | exact | 3138 | 3137 | 2.46e-07 | 3.2e-06 | 9508 | 9505 | 0.19 | 0.382 | 3143 | 0.19 |
| 8 (rung rejected) | ETDRK4 | exact | 46 | 45 | 5.26e-07 | 5.71e-07 | 9945 | 9860 | 0.182 | 0.202 | 59 | 0.157 |
| 8 (rung rejected) | EXPRB43 | exact | 30 | 29 | 5.04e-07 | 5.83e-07 | 6375 | 6233 | 0.284 | 0.311 | 38 | 0.27 |
| 8 (rung rejected) | ROS3P | exact | 109 | 108 | 5.28e-07 | 5.42e-07 | 5346 | 5281 | 0.339 | 0.501 | 130 | 0.312 |
| 8 (rung rejected) | BDF4 | exact | 80 | 79 | 5.14e-07 | 5.4e-07 | 4232 | 4176 | 0.428 | 0.635 | 75 | 0.453 |
| 16 (rung rejected) | ARK3 | exact | 179 | 178 | 1.88e-07 | 1.91e-07 | 1507 | 1498 | 1.89 | 2.28 | 193 | 1.75 |
| 16 (rung rejected) | ARK3-NI | exact | 183 | 182 | 1.87e-07 | 1.9e-07 | 6176 | 6143 | 0.46 | 0.392 | 193 | 0.436 |
| 16 (rung rejected) | SDIRK3 | exact | 107 | 106 | 1.86e-07 | 1.91e-07 | 1.116e+04 | 1.107e+04 | 0.255 | 0.331 | 112 | 0.248 |
| 16 (rung rejected) | SSPRK3 | exact | 3143 | 3142 | 9.93e-08 | 2.12e-06 | 9523 | 9520 | 0.298 | 0.552 | 3143 | 0.298 |
| 16 (rung rejected) | ETDRK4 | exact | 61 | 60 | 1.83e-07 | 1.95e-07 | 1.153e+04 | 1.15e+04 | 0.247 | 0.25 | 67 | 0.234 |
| 16 (rung rejected) | EXPRB43 | exact | 38 | 37 | 1.83e-07 | 2.05e-07 | 6694 | 6535 | 0.424 | 0.424 | 42 | 0.393 |
| 16 (rung rejected) | ROS3P | exact | 155 | 154 | 1.88e-07 | 1.92e-07 | 6832 | 6792 | 0.416 | 0.547 | 153 | 0.421 |
| 16 (rung rejected) | BDF4 | exact | 104 | 103 | 1.86e-07 | 1.93e-07 | 4481 | 4474 | 0.634 | 0.849 | 85 | 0.638 |
| 32 | ARK3 | exact | 300 | 299 | 4.21e-08 | 4.25e-08 | 2531 | 2523 | 0.757 | 0.968 | 436 | 0.52 |
| 32 | ARK3-NI | exact | 304 | 303 | 4.2e-08 | 4.25e-08 | 9992 | 9959 | 0.192 | 0.171 | 430 | 0.135 |
| 32 | SDIRK3 | exact | 177 | 176 | 4.24e-08 | 4.31e-08 | 1.664e+04 | 1.654e+04 | 0.115 | 0.156 | 252 | 0.0857 |
| 32 | SSPRK3 | exact | 3149 | 3148 | 1.2e-08 | 2.86e-07 | 9541 | 9538 | 0.201 | 0.384 | 3149 | 0.201 |
| 32 | ETDRK4 | exact | 90 | 89 | 4.18e-08 | 4.36e-08 | 1.361e+04 | 1.353e+04 | 0.141 | 0.149 | 125 | 0.111 |
| 32 | EXPRB43 | exact | 54 | 53 | 4.07e-08 | 4.41e-08 | 8613 | 8561 | 0.223 | 0.234 | 73 | 0.189 |
| 32 | ROS3P | exact | 257 | 256 | 4.22e-08 | 4.27e-08 | 1.009e+04 | 1.005e+04 | 0.19 | 0.259 | 342 | 0.157 |
| 32 | BDF4 | exact | 152 | 151 | 4.24e-08 | 4.35e-08 | 4303 | 4284 | 0.445 | 0.613 | 154 | 0.44 |
| 64 | ARK3 | exact | 860 | 859 | 1.89e-09 | 1.9e-09 | 7272 | 7263 | 0.278 | 0.365 | 1247 | 0.192 |
| 64 | ARK3-NI | exact | 864 | 863 | 1.89e-09 | 1.9e-09 | 2.53e+04 | 2.527e+04 | 0.0799 | 0.073 | 1219 | 0.0614 |
| 64 | SDIRK3 | exact | 505 | 504 | 1.89e-09 | 1.9e-09 | 3.943e+04 | 3.942e+04 | 0.0513 | 0.0695 | 719 | 0.0435 |
| 64 | SSPRK3 | exact | 3159 | 3158 | 5.25e-11 | 1.96e-09 | 9572 | 9569 | 0.211 | 0.406 | 3159 | 0.211 |
| 64 | ETDRK4 | exact | 200 | 199 | 1.87e-09 | 1.91e-09 | 2.222e+04 | 2.214e+04 | 0.091 | 0.0975 | 277 | 0.0742 |
| 64 | EXPRB43 | exact | 112 | 111 | 1.88e-09 | 1.95e-09 | 1.306e+04 | 1.299e+04 | 0.155 | 0.169 | 153 | 0.132 |
| 64 | ROS3P | exact | 728 | 727 | 1.9e-09 | 1.9e-09 | 2.289e+04 | 2.287e+04 | 0.0883 | 0.122 | 970 | 0.0673 |
| 64 | BDF4 | exact | 335 | 334 | 1.88e-09 | 1.9e-09 | 8260 | 8246 | 0.245 | 0.333 | 334 | 0.245 |
| 128 | ARK3 | exact | 1988 | 1987 | 1.56e-10 | 1.56e-10 | 1.682e+04 | 1.681e+04 | 0.146 | 0.19 | 2408 | 0.121 |
| 128 | ARK3-NI | exact | 1992 | 1991 | 1.56e-10 | 1.56e-10 | 4.635e+04 | 4.633e+04 | 0.053 | 0.0525 | 2347 | 0.045 |
| 128 | SDIRK3 | exact | 1165 | 1164 | 1.56e-10 | 1.57e-10 | 7.051e+04 | 7.046e+04 | 0.0348 | 0.047 | 1388 | 0.0299 |
| 128 | SSPRK3 | exact nm | 3159 | 3158 | 5.25e-11 | 1.96e-09 | 9572 | 9569 | 0.257 | 0.495 | 3159 | 0.257 |
| 128 | ETDRK4 | exact | 376 | 375 | 1.55e-10 | 1.57e-10 | 3.291e+04 | 3.285e+04 | 0.0746 | 0.0811 | 453 | 0.0651 |
| 128 | EXPRB43 | exact | 205 | 204 | 1.55e-10 | 1.58e-10 | 1.921e+04 | 1.91e+04 | 0.128 | 0.143 | 246 | 0.114 |
| 128 | ROS3P | exact | 1680 | 1679 | 1.56e-10 | 1.56e-10 | 4.687e+04 | 4.685e+04 | 0.0524 | 0.0706 | 1869 | 0.0471 |
| 128 | BDF4 | exact | 627 | 626 | 1.56e-10 | 1.57e-10 | 1.407e+04 | 1.405e+04 | 0.175 | 0.235 | 545 | 0.195 |
| 256 | ARK3 | exact | 2075 | 2074 | 1.37e-10 | 1.38e-10 | 1.756e+04 | 1.755e+04 | 0.202 | 0.261 | 2450 | 0.171 |
| 256 | ARK3-NI | exact | 2078 | 2077 | 1.38e-10 | 1.38e-10 | 4.835e+04 | 4.833e+04 | 0.0734 | 0.0723 | 2388 | 0.0639 |
| 256 | SDIRK3 | exact | 1216 | 1215 | 1.37e-10 | 1.38e-10 | 7.334e+04 | 7.328e+04 | 0.0484 | 0.0658 | 1413 | 0.0426 |
| 256 | SSPRK3 | exact nm | 3159 | 3158 | 5.25e-11 | 1.96e-09 | 9572 | 9569 | 0.371 | 0.711 | 3159 | 0.371 |
| 256 | ETDRK4 | exact | 388 | 387 | 1.37e-10 | 1.39e-10 | 3.378e+04 | 3.374e+04 | 0.105 | 0.113 | 459 | 0.0932 |
| 256 | EXPRB43 | exact | 211 | 210 | 1.38e-10 | 1.4e-10 | 1.96e+04 | 1.947e+04 | 0.181 | 0.201 | 249 | 0.164 |
| 256 | ROS3P | exact | 1752 | 1751 | 1.38e-10 | 1.38e-10 | 4.888e+04 | 4.886e+04 | 0.0726 | 0.0968 | 1902 | 0.0669 |
| 256 | BDF4 | exact | 648 | 647 | 1.37e-10 | 1.38e-10 | 1.45e+04 | 1.448e+04 | 0.245 | 0.328 | 552 | 0.279 |

### Transport by a varying velocity with nonlinear diffusion, n = 3, M = 512
Final time T = 1. h_RK3 = 7.774e-05. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 3.22e+03 | 6.29e-07 | 1.01e-06 | 657.8 | 2030 | 2687 | 75% / 76% **flag** | 479 / 103 | 452 / 97 | 1 | 95 | 0.865 | 1.17 | rejected_regime |
| 8 | 0.125 | 1.61e+03 | 6.17e-07 | 9.48e-07 | 1636 | 1015 | 2650 | 38% / 38% **flag** | 466 / 272 | 442 / 266 | 5 | 51.2 | 0.789 | 1.16 | rejected_regime |
| 16 | 0.0625 | 804 | 2.21e-07 | 6.01e-07 | 4386 | 202.4 | 4588 | 19% / 4.4% | 692 / 647 | 668 / 645 | 13 | 47.5 | 0.82 | 2.12 | rejected_regime |
| 32 | 0.0312 | 402 | 6.28e-08 | 1.44e-07 | 3442 | 164.8 | 3607 | 9.4% / 4.6% | 457 / 431 | 475 / 459 | 1 | 13.8 | 0.465 | 1.76 | ok |
| 64 | 0.0156 | 201 | 1.9e-09 | 1.88e-09 | 2480 | 156.4 | 2636 | 4.7% / 5.9% | 332 / 307 | 383 / 368 | 0 | 4.02 | 0.252 | 1.3 | ok |
| 128 | 0.00781 | 100 | 1.49e-10 | 2.98e-10 | 2939 | 148.1 | 3087 | 2.3% / 4.8% | 383 / 359 | 498 / 484 | 0 | 1.86 | 0.122 | 1.54 | ok |
| 256 | 0.00391 | 50.2 | 1.38e-10 | 2.62e-10 | 4206 | 106.4 | 4312 | 1.2% / 2.5% | 526 / 507 | 769 / 760 | 0 | 1 | – | 2.19 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 118 | 117 | 6.22e-07 | 6.38e-07 | 1124 | 1115 | 0.585 | 2.49 | 145 | 0.475 |
| 4 (rung rejected) | ARK3-NI | exact | 122 | 121 | 6.2e-07 | 6.36e-07 | 4937 | 4898 | 0.133 | 0.397 | 147 | 0.113 |
| 4 (rung rejected) | SDIRK3 | exact | 71 | 70 | 6.16e-07 | 6.42e-07 | 8923 | 8815 | 0.0737 | 0.326 | 85 | 0.0638 |
| 4 (rung rejected) | SSPRK3 | exact nm | 12952 | 12951 | 1.84e-07 | 2.28e-06 | 3.926e+04 | 3.926e+04 | 0.0168 | 0.0966 | 12948 | 0.0168 |
| 4 (rung rejected) | ETDRK4 | exact | 45 | 44 | 5.83e-07 | 6.33e-07 | 1.195e+04 | 1.175e+04 | 0.055 | 0.229 | 55 | 0.0482 |
| 4 (rung rejected) | EXPRB43 | exact | 29 | 28 | 6.01e-07 | 6.98e-07 | 8264 | 8020 | 0.0796 | 0.321 | 36 | 0.0692 |
| 4 (rung rejected) | ROS3P | exact | 103 | 102 | 6.24e-07 | 6.42e-07 | 5486 | 5438 | 0.12 | 0.553 | 116 | 0.104 |
| 4 (rung rejected) | BDF4 | exact | 76 | 75 | 6.27e-07 | 6.59e-07 | 4410 | 4362 | 0.149 | 0.702 | 69 | 0.161 |
| 8 (rung rejected) | ARK3 | exact | 119 | 118 | 6.08e-07 | 6.22e-07 | 1134 | 1124 | 1.44 | 2.4 | 148 | 1.16 |
| 8 (rung rejected) | ARK3-NI | exact | 123 | 122 | 6.06e-07 | 6.2e-07 | 4969 | 4937 | 0.329 | 0.385 | 150 | 0.275 |
| 8 (rung rejected) | SDIRK3 | exact | 71 | 70 | 6.16e-07 | 6.42e-07 | 8923 | 8815 | 0.183 | 0.323 | 86 | 0.158 |
| 8 (rung rejected) | SSPRK3 | exact nm | 12950 | 12949 | 1.18e-07 | 3.67e-06 | 3.926e+04 | 3.925e+04 | 0.0417 | 0.0945 | 12948 | 0.0417 |
| 8 (rung rejected) | ETDRK4 | exact | 45 | 44 | 5.83e-07 | 6.33e-07 | 1.195e+04 | 1.175e+04 | 0.137 | 0.227 | 56 | 0.119 |
| 8 (rung rejected) | EXPRB43 | exact | 29 | 28 | 6.01e-07 | 6.98e-07 | 8264 | 8020 | 0.198 | 0.318 | 36 | 0.172 |
| 8 (rung rejected) | ROS3P | exact | 104 | 103 | 6.07e-07 | 6.24e-07 | 5534 | 5486 | 0.296 | 0.532 | 118 | 0.256 |
| 8 (rung rejected) | BDF4 | exact | 77 | 76 | 5.96e-07 | 6.27e-07 | 4466 | 4410 | 0.366 | 0.685 | 70 | 0.395 |
| 16 (rung rejected) | ARK3 | exact | 170 | 169 | 2.21e-07 | 2.25e-07 | 1624 | 1614 | 2.7 | 3.1 | 174 | 2.64 |
| 16 (rung rejected) | ARK3-NI | exact | 174 | 173 | 2.2e-07 | 2.24e-07 | 6887 | 6846 | 0.637 | 0.514 | 176 | 0.63 |
| 16 (rung rejected) | SDIRK3 | exact | 102 | 101 | 2.15e-07 | 2.21e-07 | 1.194e+04 | 1.184e+04 | 0.367 | 0.446 | 101 | 0.37 |
| 16 (rung rejected) | SSPRK3 | exact nm | 12950 | 12949 | 1.18e-07 | 3.67e-06 | 3.926e+04 | 3.925e+04 | 0.112 | 0.173 | 12950 | 0.112 |
| 16 (rung rejected) | ETDRK4 | exact | 59 | 58 | 2.13e-07 | 2.27e-07 | 1.364e+04 | 1.34e+04 | 0.322 | 0.364 | 63 | 0.306 |
| 16 (rung rejected) | EXPRB43 | exact | 37 | 36 | 2.11e-07 | 2.38e-07 | 9664 | 9505 | 0.454 | 0.499 | 40 | 0.435 |
| 16 (rung rejected) | ROS3P | exact | 147 | 146 | 2.2e-07 | 2.24e-07 | 7070 | 7022 | 0.62 | 0.764 | 138 | 0.658 |
| 16 (rung rejected) | BDF4 | exact | 100 | 99 | 2.17e-07 | 2.26e-07 | 4933 | 4929 | 0.889 | 1.13 | 79 | 0.959 |
| 32 | ARK3 | exact | 263 | 262 | 6.28e-08 | 6.35e-08 | 2517 | 2508 | 1.37 | 1.69 | 287 | 1.25 |
| 32 | ARK3-NI | exact | 267 | 266 | 6.26e-08 | 6.33e-08 | 1.053e+04 | 1.049e+04 | 0.327 | 0.283 | 286 | 0.307 |
| 32 | SDIRK3 | exact | 156 | 155 | 6.18e-08 | 6.3e-08 | 1.68e+04 | 1.671e+04 | 0.205 | 0.264 | 166 | 0.192 |
| 32 | SSPRK3 | exact | 12953 | 12952 | 4e-08 | 1.84e-07 | 3.927e+04 | 3.926e+04 | 0.0877 | 0.145 | 12953 | 0.0877 |
| 32 | ETDRK4 | exact | 82 | 81 | 6.12e-08 | 6.42e-08 | 1.642e+04 | 1.638e+04 | 0.21 | 0.253 | 92 | 0.194 |
| 32 | EXPRB43 | exact | 50 | 49 | 5.83e-08 | 6.36e-08 | 1.138e+04 | 1.134e+04 | 0.302 | 0.356 | 56 | 0.291 |
| 32 | ROS3P | exact | 225 | 224 | 6.26e-08 | 6.34e-08 | 9726 | 9680 | 0.354 | 0.462 | 226 | 0.352 |
| 32 | BDF4 | exact | 138 | 137 | 6.19e-08 | 6.37e-08 | 4457 | 4427 | 0.772 | 1.03 | 113 | 0.738 |
| 64 | ARK3 | exact | 865 | 864 | 1.9e-09 | 1.9e-09 | 8301 | 8292 | 0.299 | 0.381 | 1257 | 0.205 |
| 64 | ARK3-NI | exact | 868 | 867 | 1.9e-09 | 1.9e-09 | 2.993e+04 | 2.99e+04 | 0.0829 | 0.0746 | 1235 | 0.0635 |
| 64 | SDIRK3 | exact | 506 | 505 | 1.89e-09 | 1.9e-09 | 4.4e+04 | 4.399e+04 | 0.0564 | 0.074 | 723 | 0.048 |
| 64 | SSPRK3 | exact nm | 12992 | 12991 | 1.76e-09 | 5.69e-09 | 3.938e+04 | 3.938e+04 | 0.063 | 0.107 | 12996 | 0.0629 |
| 64 | ETDRK4 | exact | 201 | 200 | 1.9e-09 | 1.93e-09 | 2.821e+04 | 2.81e+04 | 0.0879 | 0.11 | 280 | 0.0675 |
| 64 | EXPRB43 | exact | 113 | 112 | 1.87e-09 | 1.94e-09 | 1.838e+04 | 1.826e+04 | 0.135 | 0.168 | 156 | 0.105 |
| 64 | ROS3P | exact | 728 | 727 | 1.9e-09 | 1.91e-09 | 2.496e+04 | 2.493e+04 | 0.0994 | 0.13 | 977 | 0.0752 |
| 64 | BDF4 | exact | 335 | 334 | 1.88e-09 | 1.9e-09 | 9272 | 9243 | 0.267 | 0.359 | 334 | 0.268 |
| 128 | ARK3 | exact | 2033 | 2032 | 1.49e-10 | 1.49e-10 | 1.952e+04 | 1.951e+04 | 0.151 | 0.191 | 2336 | 0.131 |
| 128 | ARK3-NI | exact | 2034 | 2033 | 1.49e-10 | 1.49e-10 | 5.609e+04 | 5.606e+04 | 0.0524 | 0.0503 | 2291 | 0.0465 |
| 128 | SDIRK3 | exact | 1186 | 1185 | 1.49e-10 | 1.49e-10 | 8.047e+04 | 8.042e+04 | 0.0365 | 0.0473 | 1344 | 0.0324 |
| 128 | SSPRK3 | exact nm | 13000 | 12999 | 8.11e-11 | 1.86e-10 | 3.941e+04 | 3.94e+04 | 0.0746 | 0.126 | 13000 | 0.0746 |
| 128 | ETDRK4 | exact | 384 | 383 | 1.48e-10 | 1.49e-10 | 4.31e+04 | 4.301e+04 | 0.0682 | 0.0856 | 446 | 0.0611 |
| 128 | EXPRB43 | exact | 209 | 208 | 1.47e-10 | 1.5e-10 | 2.921e+04 | 2.923e+04 | 0.101 | 0.125 | 243 | 0.0899 |
| 128 | ROS3P | exact | 1707 | 1706 | 1.49e-10 | 1.49e-10 | 5.2e+04 | 5.197e+04 | 0.0565 | 0.0729 | 1814 | 0.0532 |
| 128 | BDF4 | exact | 635 | 634 | 1.48e-10 | 1.49e-10 | 1.584e+04 | 1.582e+04 | 0.185 | 0.248 | 529 | 0.216 |
| 256 | ARK3 | exact | 2087 | 2086 | 1.38e-10 | 1.38e-10 | 2.004e+04 | 2.003e+04 | 0.21 | 0.265 | 2437 | 0.18 |
| 256 | ARK3-NI | exact | 2088 | 2087 | 1.38e-10 | 1.38e-10 | 5.758e+04 | 5.755e+04 | 0.073 | 0.0699 | 2390 | 0.0638 |
| 256 | SDIRK3 | exact | 1218 | 1217 | 1.38e-10 | 1.38e-10 | 8.255e+04 | 8.248e+04 | 0.051 | 0.0658 | 1403 | 0.0446 |
| 256 | SSPRK3 | exact nm | 12998 | 12997 | 1.17e-10 | 6.54e-10 | 3.94e+04 | 3.94e+04 | 0.107 | 0.179 | 13001 | 0.107 |
| 256 | ETDRK4 | exact | 391 | 390 | 1.38e-10 | 1.39e-10 | 4.362e+04 | 4.362e+04 | 0.0964 | 0.121 | 461 | 0.085 |
| 256 | EXPRB43 | exact | 213 | 212 | 1.36e-10 | 1.38e-10 | 2.969e+04 | 2.961e+04 | 0.142 | 0.178 | 251 | 0.126 |
| 256 | ROS3P | exact | 1753 | 1752 | 1.38e-10 | 1.38e-10 | 5.34e+04 | 5.337e+04 | 0.0788 | 0.103 | 1892 | 0.073 |
| 256 | BDF4 | exact | 647 | 646 | 1.38e-10 | 1.39e-10 | 1.615e+04 | 1.611e+04 | 0.26 | 0.342 | 546 | 0.301 |

### Transport by a varying velocity with nonlinear diffusion, n = 3, M = 1024
Final time T = 1. h_RK3 = 1.907e-05. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 1.31e+04 | 5.82e-07 | 6.95e-07 | 1174 | 2165 | 3340 | 75% / 65% **flag** | 540 / 186 | 512 / 179 | 1 | 177 | 0.864 | 4.72 | rejected_regime |
| 8 | 0.125 | 6.56e+03 | 5.83e-07 | 6.98e-07 | 2302 | 1010 | 3312 | 38% / 31% **flag** | 524 / 359 | 499 / 352 | 5 | 68.4 | 0.789 | 4.56 | rejected_regime |
| 16 | 0.0625 | 3.28e+03 | 1.19e-07 | 4.28e-07 | 4630 | 567.3 | 5197 | 19% / 11% | 684 / 567 | 663 / 567 | 12 | 41.6 | 0.77 | 5.63 | rejected_regime |
| 32 | 0.0312 | 1.64e+03 | 2.64e-08 | 3.33e-08 | 4157 | 205.9 | 4363 | 9.4% / 4.7% | 466 / 434 | 479 / 460 | 3 | 13.8 | 0.47 | 5.09 | ok |
| 64 | 0.0156 | 819 | 1.9e-09 | 1.88e-09 | 3107 | 183.1 | 3290 | 4.7% / 5.6% | 340 / 315 | 391 / 376 | 0 | 4.15 | 0.26 | 6.06 | ok |
| 128 | 0.00781 | 410 | 1.24e-10 | 3.79e-10 | 3742 | 172.9 | 3915 | 2.3% / 4.4% | 399 / 375 | 514 / 500 | 0 | 1.99 | 0.12 | 9.41 | ok |
| 256 | 0.00391 | 205 | 1.38e-10 | 2.64e-10 | 5129 | 122.2 | 5251 | 1.2% / 2.3% | 526 / 507 | 769 / 760 | 0 | 1 | – | 16.7 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 122 | 121 | 5.69e-07 | 5.82e-07 | 1375 | 1364 | 0.854 | 7.33 | 165 | 0.63 |
| 4 (rung rejected) | ARK3-NI | exact | 125 | 124 | 5.8e-07 | 5.94e-07 | 6406 | 6348 | 0.183 | 1.2 | 168 | 0.14 |
| 4 (rung rejected) | SDIRK3 | exact | 73 | 72 | 5.69e-07 | 5.92e-07 | 8998 | 8878 | 0.131 | 1.08 | 96 | 0.105 |
| 4 (rung rejected) | SSPRK3 | exact | 52557 | 52556 | 5.69e-07 | 1.14e-06 | 1.5944e+05 | 1.5944e+05 | 0.00737 | 0.0755 | 52577 | 0.00736 |
| 4 (rung rejected) | ETDRK4 | exact | 46 | 45 | 5.4e-07 | 5.85e-07 | 1.271e+04 | 1.256e+04 | 0.0924 | 0.754 | 61 | 0.0793 |
| 4 (rung rejected) | EXPRB43 | exact | 30 | 29 | 5.23e-07 | 6.05e-07 | 8923 | 8695 | 0.132 | 1.05 | 39 | 0.107 |
| 4 (rung rejected) | ROS3P | exact | 106 | 105 | 5.74e-07 | 5.9e-07 | 5648 | 5601 | 0.208 | 1.66 | 132 | 0.182 |
| 4 (rung rejected) | BDF4 | exact | 78 | 77 | 5.67e-07 | 5.96e-07 | 4437 | 4388 | 0.265 | 2.28 | 76 | 0.271 |
| 8 (rung rejected) | ARK3 | exact | 121 | 120 | 5.82e-07 | 5.96e-07 | 1364 | 1352 | 1.69 | 7.01 | 165 | 1.24 |
| 8 (rung rejected) | ARK3-NI | exact | 125 | 124 | 5.8e-07 | 5.94e-07 | 6406 | 6348 | 0.359 | 1.16 | 167 | 0.276 |
| 8 (rung rejected) | SDIRK3 | exact | 73 | 72 | 5.69e-07 | 5.92e-07 | 8998 | 8878 | 0.256 | 1.04 | 96 | 0.205 |
| 8 (rung rejected) | SSPRK3 | exact | 52557 | 52556 | 5.69e-07 | 1.14e-06 | 1.5944e+05 | 1.5944e+05 | 0.0144 | 0.0729 | 52577 | 0.0144 |
| 8 (rung rejected) | ETDRK4 | exact | 46 | 45 | 5.4e-07 | 5.85e-07 | 1.271e+04 | 1.256e+04 | 0.181 | 0.727 | 61 | 0.155 |
| 8 (rung rejected) | EXPRB43 | exact | 30 | 29 | 5.23e-07 | 6.05e-07 | 8923 | 8695 | 0.258 | 1.01 | 39 | 0.21 |
| 8 (rung rejected) | ROS3P | exact | 106 | 105 | 5.74e-07 | 5.9e-07 | 5648 | 5601 | 0.408 | 1.6 | 132 | 0.357 |
| 8 (rung rejected) | BDF4 | exact | 78 | 77 | 5.67e-07 | 5.96e-07 | 4437 | 4388 | 0.519 | 2.2 | 76 | 0.532 |
| 16 (rung rejected) | ARK3 | exact | 212 | 211 | 1.18e-07 | 1.19e-07 | 2398 | 2386 | 1.93 | 5.09 | 196 | 2.09 |
| 16 (rung rejected) | ARK3-NI | exact | 216 | 215 | 1.17e-07 | 1.19e-07 | 1.076e+04 | 1.072e+04 | 0.43 | 0.874 | 198 | 0.469 |
| 16 (rung rejected) | SDIRK3 | exact | 125 | 124 | 1.19e-07 | 1.21e-07 | 1.372e+04 | 1.364e+04 | 0.338 | 0.834 | 114 | 0.363 |
| 16 (rung rejected) | SSPRK3 | exact | 52577 | 52576 | 1.09e-07 | 6.33e-07 | 1.5950e+05 | 1.5950e+05 | 0.029 | 0.0916 | 52578 | 0.029 |
| 16 (rung rejected) | ETDRK4 | exact | 69 | 68 | 1.19e-07 | 1.25e-07 | 1.565e+04 | 1.546e+04 | 0.296 | 0.725 | 69 | 0.296 |
| 16 (rung rejected) | EXPRB43 | exact | 43 | 42 | 1.12e-07 | 1.24e-07 | 1.164e+04 | 1.153e+04 | 0.398 | 0.946 | 43 | 0.398 |
| 16 (rung rejected) | ROS3P | exact | 182 | 181 | 1.17e-07 | 1.19e-07 | 8728 | 8729 | 0.53 | 1.28 | 156 | 0.615 |
| 16 (rung rejected) | BDF4 | exact | 117 | 116 | 1.18e-07 | 1.22e-07 | 4638 | 4643 | 0.998 | 2.58 | 86 | 0.941 |
| 32 | ARK3 | exact | 355 | 354 | 2.63e-08 | 2.65e-08 | 4023 | 4011 | 1.03 | 2.72 | 475 | 0.772 |
| 32 | ARK3-NI | exact | 359 | 358 | 2.62e-08 | 2.64e-08 | 1.726e+04 | 1.721e+04 | 0.241 | 0.485 | 471 | 0.183 |
| 32 | SDIRK3 | exact | 209 | 208 | 2.61e-08 | 2.65e-08 | 2.128e+04 | 2.12e+04 | 0.195 | 0.486 | 274 | 0.156 |
| 32 | SSPRK3 | exact nm | 52578 | 52577 | 1.01e-08 | 1.09e-07 | 1.5950e+05 | 1.5950e+05 | 0.0261 | 0.0826 | 52579 | 0.0261 |
| 32 | ETDRK4 | exact | 103 | 102 | 2.57e-08 | 2.67e-08 | 1.934e+04 | 1.937e+04 | 0.215 | 0.528 | 135 | 0.178 |
| 32 | EXPRB43 | exact | 61 | 60 | 2.52e-08 | 2.7e-08 | 1.415e+04 | 1.392e+04 | 0.294 | 0.708 | 79 | 0.248 |
| 32 | ROS3P | exact | 302 | 301 | 2.62e-08 | 2.64e-08 | 1.291e+04 | 1.288e+04 | 0.322 | 0.777 | 372 | 0.282 |
| 32 | BDF4 | exact | 172 | 171 | 2.61e-08 | 2.67e-08 | 5418 | 5392 | 0.767 | 1.98 | 163 | 0.807 |
| 64 | ARK3 | exact | 866 | 865 | 1.9e-09 | 1.9e-09 | 9829 | 9818 | 0.316 | 1.33 | 1258 | 0.218 |
| 64 | ARK3-NI | exact | 869 | 868 | 1.9e-09 | 1.9e-09 | 3.866e+04 | 3.862e+04 | 0.0804 | 0.26 | 1239 | 0.0626 |
| 64 | SDIRK3 | exact | 506 | 505 | 1.9e-09 | 1.91e-09 | 4.56e+04 | 4.56e+04 | 0.0681 | 0.269 | 725 | 0.058 |
| 64 | SSPRK3 | exact | 52636 | 52635 | 8.27e-10 | 4.89e-09 | 1.5968e+05 | 1.5968e+05 | 0.0195 | 0.0965 | 52637 | 0.0195 |
| 64 | ETDRK4 | exact | 202 | 201 | 1.87e-09 | 1.91e-09 | 2.964e+04 | 2.952e+04 | 0.105 | 0.41 | 282 | 0.0818 |
| 64 | EXPRB43 | exact | 113 | 112 | 1.88e-09 | 1.95e-09 | 2.216e+04 | 2.203e+04 | 0.14 | 0.551 | 156 | 0.112 |
| 64 | ROS3P | exact | 729 | 728 | 1.89e-09 | 1.9e-09 | 2.568e+04 | 2.564e+04 | 0.121 | 0.457 | 978 | 0.0916 |
| 64 | BDF4 | exact | 335 | 334 | 1.88e-09 | 1.9e-09 | 9559 | 9530 | 0.325 | 1.32 | 334 | 0.326 |
| 128 | ARK3 | exact | 2168 | 2167 | 1.24e-10 | 1.24e-10 | 2.462e+04 | 2.461e+04 | 0.152 | 0.836 | 2157 | 0.153 |
| 128 | ARK3-NI | exact | 2169 | 2168 | 1.23e-10 | 1.24e-10 | 7.613e+04 | 7.609e+04 | 0.0492 | 0.218 | 2120 | 0.0503 |
| 128 | SDIRK3 | exact | 1264 | 1263 | 1.23e-10 | 1.24e-10 | 8.842e+04 | 8.835e+04 | 0.0423 | 0.214 | 1244 | 0.043 |
| 128 | SSPRK3 | exact nm | 52675 | 52674 | 9.21e-11 | 2.05e-10 | 1.5980e+05 | 1.5979e+05 | 0.0234 | 0.161 | 52673 | 0.0234 |
| 128 | ETDRK4 | exact | 403 | 402 | 1.23e-10 | 1.24e-10 | 4.825e+04 | 4.814e+04 | 0.0776 | 0.394 | 422 | 0.0755 |
| 128 | EXPRB43 | exact | 219 | 218 | 1.22e-10 | 1.24e-10 | 3.59e+04 | 3.585e+04 | 0.104 | 0.529 | 230 | 0.1 |
| 128 | ROS3P | exact | 1818 | 1817 | 1.24e-10 | 1.24e-10 | 5.736e+04 | 5.732e+04 | 0.0652 | 0.313 | 1676 | 0.0708 |
| 128 | BDF4 | exact | 665 | 664 | 1.24e-10 | 1.24e-10 | 1.728e+04 | 1.726e+04 | 0.217 | 1.12 | 499 | 0.28 |
| 256 | ARK3 | exact | 2090 | 2089 | 1.38e-10 | 1.38e-10 | 2.374e+04 | 2.373e+04 | 0.216 | 1.53 | 2435 | 0.185 |
| 256 | ARK3-NI | exact | 2091 | 2090 | 1.38e-10 | 1.38e-10 | 7.339e+04 | 7.336e+04 | 0.0699 | 0.403 | 2392 | 0.0611 |
| 256 | SDIRK3 | exact | 1218 | 1217 | 1.38e-10 | 1.38e-10 | 8.54e+04 | 8.533e+04 | 0.0601 | 0.394 | 1404 | 0.0528 |
| 256 | SSPRK3 | exact nm | 52672 | 52671 | 1.13e-10 | 3.08e-10 | 1.5979e+05 | 1.5978e+05 | 0.0321 | 0.286 | 52676 | 0.0321 |
| 256 | ETDRK4 | exact | 392 | 391 | 1.37e-10 | 1.38e-10 | 4.711e+04 | 4.697e+04 | 0.109 | 0.715 | 463 | 0.0953 |
| 256 | EXPRB43 | exact | 213 | 212 | 1.37e-10 | 1.39e-10 | 3.512e+04 | 3.498e+04 | 0.146 | 0.962 | 251 | 0.126 |
| 256 | ROS3P | exact | 1753 | 1752 | 1.38e-10 | 1.38e-10 | 5.53e+04 | 5.527e+04 | 0.0927 | 0.58 | 1892 | 0.0859 |
| 256 | BDF4 | exact | 647 | 646 | 1.38e-10 | 1.39e-10 | 1.682e+04 | 1.679e+04 | 0.305 | 2.1 | 546 | 0.353 |

### Transport by a varying velocity with nonlinear diffusion, n = 3, M = 2048
Final time T = 1. h_RK3 = 4.729e-06. File `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.25 | 5.29e+04 | 3.04e-07 | 5.41e-07 | 982.6 | 3088 | 4070 | 75% / 76% **flag** | 579 / 125 | 552 / 120 | 1 | 118 | 0.864 | 5.35 | rejected_regime |
| 8 | 0.125 | 2.64e+04 | 2.88e-07 | 5.73e-07 | 2403 | 1927 | 4330 | 38% / 45% **flag** | 601 / 308 | 575 / 302 | 5 | 58.4 | 0.789 | 5.57 | rejected_regime |
| 16 | 0.0625 | 1.32e+04 | 9.62e-08 | 4.34e-07 | 5631 | 1233 | 6864 | 19% / 18% | 789 / 568 | 767 / 568 | 12 | 41.7 | 0.769 | 7.3 | rejected_regime |
| 32 | 0.0312 | 6.61e+03 | 2.26e-08 | 3.53e-08 | 5630 | 361.7 | 5992 | 9.4% / 6% | 526 / 478 | 539 / 504 | 3 | 15.3 | 0.471 | 6.54 | ok |
| 64 | 0.0156 | 3.3e+03 | 1.77e-09 | 1.69e-09 | 4173 | 252.1 | 4425 | 4.7% / 5.7% | 373 / 343 | 424 / 404 | 0 | 4.61 | 0.263 | 7.35 | ok |
| 128 | 0.00781 | 1.65e+03 | 1.23e-10 | 3.72e-10 | 4631 | 213.1 | 4844 | 2.3% / 4.4% | 401 / 376 | 516 / 501 | 0 | 2 | 0.137 | 11.7 | ok |
| 256 | 0.00391 | 826 | 2.69e-10 | 1.66e-09 | 6842 | 183.4 | 7026 | 1.2% / 2.6% | 572 / 550 | 815 / 803 | 0 | 1.17 | 0.236 | 20.9 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact (N*−1 unstable) | 235 | 234 | 8.74e-08 | – | 3072 | 1746 | 0.32 | 2.9 | 235 | 0.32 |
| 4 (rung rejected) | ARK3-NI | exact | 157 | 156 | 2.99e-07 | 3.04e-07 | 9587 | 9526 | 0.102 | 0.755 | 183 | 0.0885 |
| 4 (rung rejected) | SDIRK3 | exact | 91 | 90 | 3e-07 | 3.1e-07 | 1.29e+04 | 1.277e+04 | 0.0762 | 0.761 | 105 | 0.0675 |
| 4 (rung rejected) | SSPRK3 | exact | 211729 | 211728 | 1.77e-07 | 3.66e-07 | 6.4442e+05 | 6.4442e+05 | 0.00152 | 0.0133 | 211761 | 0.00152 |
| 4 (rung rejected) | ETDRK4 | exact | 54 | 53 | 2.98e-07 | 3.19e-07 | 1.313e+04 | 1.295e+04 | 0.0748 | 0.54 | 65 | 0.069 |
| 4 (rung rejected) | EXPRB43 | exact | 35 | 34 | 2.71e-07 | 3.07e-07 | 9018 | 8740 | 0.109 | 0.736 | 41 | 0.0957 |
| 4 (rung rejected) | ROS3P | exact | 132 | 131 | 3.02e-07 | 3.09e-07 | 7882 | 7831 | 0.125 | 1.2 | 144 | 0.115 |
| 4 (rung rejected) | BDF4 | exact | 92 | 91 | 3e-07 | 3.13e-07 | 5937 | 5948 | 0.166 | 1.73 | 81 | 0.176 |
| 8 (rung rejected) | ARK3 | exact (N*−1 unstable) | 235 | 234 | 8.74e-08 | – | 3072 | 1746 | 0.782 | 3.02 | 235 | 0.782 |
| 8 (rung rejected) | ARK3-NI | exact | 159 | 158 | 2.88e-07 | 2.93e-07 | 9704 | 9648 | 0.248 | 0.783 | 179 | 0.221 |
| 8 (rung rejected) | SDIRK3 | exact | 93 | 92 | 2.82e-07 | 2.91e-07 | 1.318e+04 | 1.304e+04 | 0.182 | 0.773 | 103 | 0.167 |
| 8 (rung rejected) | SSPRK3 | exact | 211729 | 211728 | 1.77e-07 | 3.66e-07 | 6.4442e+05 | 6.4442e+05 | 0.00373 | 0.0139 | 211756 | 0.00373 |
| 8 (rung rejected) | ETDRK4 | exact | 55 | 54 | 2.78e-07 | 2.98e-07 | 1.329e+04 | 1.313e+04 | 0.181 | 0.559 | 64 | 0.168 |
| 8 (rung rejected) | EXPRB43 | exact | 35 | 34 | 2.71e-07 | 3.07e-07 | 9018 | 8740 | 0.266 | 0.767 | 41 | 0.234 |
| 8 (rung rejected) | ROS3P | exact | 135 | 134 | 2.83e-07 | 2.89e-07 | 8052 | 7992 | 0.298 | 1.23 | 141 | 0.287 |
| 8 (rung rejected) | BDF4 | exact | 93 | 92 | 2.88e-07 | 3e-07 | 5900 | 5937 | 0.407 | 1.82 | 80 | 0.436 |
| 16 (rung rejected) | ARK3 | exact (N*−1 unstable) | 235 | 234 | 8.74e-08 | – | 3072 | 1746 | 1.83 | 3.96 | 235 | 1.83 |
| 16 (rung rejected) | ARK3-NI | exact | 232 | 231 | 9.51e-08 | 9.63e-08 | 1.389e+04 | 1.383e+04 | 0.405 | 0.73 | 197 | 0.473 |
| 16 (rung rejected) | SDIRK3 | exact | 135 | 134 | 9.47e-08 | 9.67e-08 | 1.802e+04 | 1.791e+04 | 0.312 | 0.747 | 113 | 0.365 |
| 16 (rung rejected) | SSPRK3 | exact nm | 211765 | 211764 | 1.16e-08 | 3.47e-07 | 6.4453e+05 | 6.4453e+05 | 0.00874 | 0.0218 | 211759 | 0.00874 |
| 16 (rung rejected) | ETDRK4 | exact | 73 | 72 | 9.59e-08 | 1.01e-07 | 1.517e+04 | 1.503e+04 | 0.371 | 0.64 | 69 | 0.385 |
| 16 (rung rejected) | EXPRB43 | exact | 45 | 44 | 9.23e-08 | 1.02e-07 | 1.089e+04 | 1.073e+04 | 0.517 | 0.837 | 43 | 0.535 |
| 16 (rung rejected) | ROS3P | exact | 195 | 194 | 9.57e-08 | 9.71e-08 | 1.063e+04 | 1.06e+04 | 0.53 | 1.22 | 155 | 0.615 |
| 16 (rung rejected) | BDF4 | exact | 124 | 123 | 9.4e-08 | 9.7e-08 | 5547 | 5555 | 1.02 | 2.51 | 86 | 0.944 |
| 32 | ARK3 | exact | 374 | 373 | 2.26e-08 | 2.28e-08 | 4897 | 4884 | 1.15 | 2.23 | 465 | 0.924 |
| 32 | ARK3-NI | exact | 378 | 377 | 2.25e-08 | 2.27e-08 | 2.143e+04 | 2.138e+04 | 0.263 | 0.382 | 462 | 0.215 |
| 32 | SDIRK3 | exact | 220 | 219 | 2.25e-08 | 2.28e-08 | 2.676e+04 | 2.666e+04 | 0.21 | 0.459 | 269 | 0.177 |
| 32 | SSPRK3 | exact nm | 211765 | 211764 | 1.16e-08 | 3.47e-07 | 6.4453e+05 | 6.4453e+05 | 0.00874 | 0.0196 | 211822 | 0.00873 |
| 32 | ETDRK4 | exact | 107 | 106 | 2.22e-08 | 2.3e-08 | 1.915e+04 | 1.923e+04 | 0.294 | 0.447 | 133 | 0.257 |
| 32 | EXPRB43 | exact | 63 | 62 | 2.2e-08 | 2.36e-08 | 1.403e+04 | 1.377e+04 | 0.401 | 0.581 | 78 | 0.365 |
| 32 | ROS3P | exact | 318 | 317 | 2.25e-08 | 2.27e-08 | 1.572e+04 | 1.57e+04 | 0.358 | 0.741 | 365 | 0.317 |
| 32 | BDF4 | exact | 179 | 178 | 2.23e-08 | 2.28e-08 | 6947 | 6908 | 0.81 | 1.81 | 161 | 0.897 |
| 64 | ARK3 | exact | 888 | 887 | 1.76e-09 | 1.77e-09 | 1.165e+04 | 1.163e+04 | 0.358 | 1.05 | 1306 | 0.244 |
| 64 | ARK3-NI | exact | 890 | 889 | 1.77e-09 | 1.77e-09 | 4.695e+04 | 4.69e+04 | 0.0889 | 0.199 | 1286 | 0.07 |
| 64 | SDIRK3 | exact | 519 | 518 | 1.76e-09 | 1.77e-09 | 5.594e+04 | 5.589e+04 | 0.0746 | 0.241 | 753 | 0.0623 |
| 64 | SSPRK3 | exact | 211874 | 211873 | 1.48e-09 | 2.98e-09 | 6.4486e+05 | 6.4486e+05 | 0.00647 | 0.0213 | 211887 | 0.00647 |
| 64 | ETDRK4 | exact | 206 | 205 | 1.74e-09 | 1.77e-09 | 2.867e+04 | 2.849e+04 | 0.146 | 0.335 | 290 | 0.112 |
| 64 | EXPRB43 | exact | 115 | 114 | 1.75e-09 | 1.81e-09 | 2.131e+04 | 2.116e+04 | 0.196 | 0.428 | 161 | 0.148 |
| 64 | ROS3P | exact | 746 | 745 | 1.77e-09 | 1.77e-09 | 3.231e+04 | 3.227e+04 | 0.129 | 0.415 | 1016 | 0.0964 |
| 64 | BDF4 | exact | 341 | 340 | 1.75e-09 | 1.77e-09 | 1.204e+04 | 1.201e+04 | 0.347 | 1.17 | 343 | 0.345 |
| 128 | ARK3 | exact | 2173 | 2172 | 1.23e-10 | 1.23e-10 | 2.852e+04 | 2.85e+04 | 0.162 | 0.692 | 2170 | 0.163 |
| 128 | ARK3-NI | exact | 2173 | 2172 | 1.23e-10 | 1.23e-10 | 9.207e+04 | 9.202e+04 | 0.0503 | 0.189 | 2132 | 0.0513 |
| 128 | SDIRK3 | exact | 1266 | 1265 | 1.23e-10 | 1.23e-10 | 1.0861e+05 | 1.0851e+05 | 0.0426 | 0.197 | 1252 | 0.0431 |
| 128 | SSPRK3 | exact | 211933 | 211932 | 5.09e-11 | 1.97e-10 | 6.4504e+05 | 6.4504e+05 | 0.00718 | 0.0356 | 211933 | 0.00718 |
| 128 | ETDRK4 | exact | 404 | 403 | 1.22e-10 | 1.23e-10 | 4.601e+04 | 4.592e+04 | 0.101 | 0.337 | 425 | 0.0959 |
| 128 | EXPRB43 | exact | 219 | 218 | 1.22e-10 | 1.24e-10 | 3.595e+04 | 3.575e+04 | 0.129 | 0.386 | 231 | 0.123 |
| 128 | ROS3P | exact | 1822 | 1821 | 1.23e-10 | 1.23e-10 | 7.085e+04 | 7.081e+04 | 0.0654 | 0.303 | 1686 | 0.0706 |
| 128 | BDF4 | exact | 666 | 665 | 1.23e-10 | 1.24e-10 | 2.15e+04 | 2.147e+04 | 0.215 | 1.02 | 501 | 0.278 |
| 256 | ARK3 | exact | 1671 | 1670 | 2.69e-10 | 2.69e-10 | 2.192e+04 | 2.191e+04 | 0.312 | 1.56 | 1314 | 0.397 |
| 256 | ARK3-NI | exact | 1672 | 1671 | 2.69e-10 | 2.7e-10 | 7.174e+04 | 7.17e+04 | 0.0954 | 0.428 | 1293 | 0.114 |
| 256 | SDIRK3 | exact | 974 | 973 | 2.69e-10 | 2.7e-10 | 8.404e+04 | 8.395e+04 | 0.0814 | 0.457 | 758 | 0.101 |
| 256 | SSPRK3 | exact nm | 211887 | 211886 | 2.19e-10 | 9.53e-10 | 6.4490e+05 | 6.4490e+05 | 0.0106 | 0.0637 | 211887 | 0.0106 |
| 256 | ETDRK4 | exact | 331 | 330 | 2.68e-10 | 2.71e-10 | 3.912e+04 | 3.929e+04 | 0.175 | 0.709 | 291 | 0.183 |
| 256 | EXPRB43 | exact | 181 | 180 | 2.67e-10 | 2.73e-10 | 3.069e+04 | 3.042e+04 | 0.223 | 0.812 | 161 | 0.243 |
| 256 | ROS3P | exact | 1399 | 1398 | 2.69e-10 | 2.7e-10 | 5.714e+04 | 5.711e+04 | 0.12 | 0.669 | 1022 | 0.157 |
| 256 | BDF4 | exact | 547 | 546 | 2.69e-10 | 2.71e-10 | 1.807e+04 | 1.805e+04 | 0.379 | 2.14 | 345 | 0.562 |

### Fisher-KPP reaction-diffusion front, M = 256
Final time T = 0.5. h_RK3 = 0.008772. File `fisher_kpp__fisherkpp__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 14.2 | 5.62e-05 | 8.9e-05 | 375.1 | 961.8 | 1337 | 75% / 72% **flag** | 161 / 45 | 156 / 47 | 1 | 43 | – | 0.184 | rejected_regime |
| 6 | 0.0833 | 9.5 | 0.000177 | 0.000272 | 3938 | 681.2 | 4619 | 50% / 15% **flag** | 316 / 249 | 311 / 253 | 1 | 81 | 0.889 | 0.692 | ok |
| 8 | 0.0625 | 7.12 | 6.6e-05 | 0.0001 | 919.6 | 514.3 | 1434 | 38% / 36% **flag** | 106 / 56 | 101 / 61 | 0 | 10 | 0.539 | 0.212 | ok |
| 12 | 0.0417 | 4.75 | 5.17e-06 | 1e-05 | 929.4 | 431.9 | 1361 | 25% / 32% **flag** | 100 / 56 | 99 / 65 | 0 | 5.11 | 0.247 | 0.205 | ok |
| 16 | 0.0312 | 3.56 | 8.74e-07 | 1.88e-06 | 1136 | 401.4 | 1537 | 19% / 26% | 106 / 68 | 109 / 81 | 0 | 4.15 | 0.178 | 0.234 | ok |
| 32 | 0.0156 | 1.78 | 1.43e-07 | 2.14e-07 | 1962 | 314.4 | 2276 | 9.4% / 14% | 142 / 116 | 161 / 145 | 0 | 2.97 | 0.0777 | 0.349 | ok |
| 128 | 0.00391 | 0.445 | 3.52e-10 | 7.41e-10 | 6377 | 278.4 | 6655 | 2.3% / 4.2% | 395 / 371 | 510 / 496 | 0 | 1.96 | 0.0176 | 1.04 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 225.8 | 203.2 | 1.66 | 5.05 | 11 | 1.66 |
| 4 (rung rejected) | ARK3-NI | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 781 | 702.9 | 0.48 | 1.12 | 11 | 0.48 |
| 4 (rung rejected) | SDIRK3 | exact | 23 | 22 | 5.29e-05 | 6.06e-05 | 4768 | 4577 | 0.0787 | 0.253 | 26 | 0.0711 |
| 4 (rung rejected) | SSPRK3 | exact | 60 | 59 | 3.93e-05 | 0.000377 | 184.8 | 181.7 | 2.03 | 8.81 | 61 | 2 |
| 4 (rung rejected) | ETDRK4 | exact | 16 | 15 | 5.48e-05 | 7.06e-05 | 6624 | 6259 | 0.0566 | 0.227 | 16 | 0.0566 |
| 4 (rung rejected) | EXPRB43 | exact | 13 | 12 | 4.3e-05 | 5.93e-05 | 3928 | 3793 | 0.0955 | 0.358 | 13 | 0.0955 |
| 4 (rung rejected) | ROS3P | exact | 39 | 38 | 5.3e-05 | 5.78e-05 | 2846 | 2801 | 0.132 | 0.458 | 42 | 0.127 |
| 4 (rung rejected) | BDF4 | exact | 28 | 27 | 4.81e-05 | 5.62e-05 | 1718 | 1664 | 0.218 | 0.767 | 27 | 0.225 |
| 6 | ARK3 | exact | 8 | 7 | 0.000171 | 0.000268 | 158.1 | 135.5 | 24.9 | 17.8 | 8 | 24.9 |
| 6 | ARK3-NI | exact | 8 | 7 | 0.000171 | 0.000268 | 546.7 | 468.6 | 7.2 | 5.21 | 8 | 7.2 |
| 6 | SDIRK3 | exact | 16 | 15 | 0.000162 | 0.000197 | 3635 | 3506 | 1.08 | 1.21 | 18 | 0.982 |
| 6 | SSPRK3 | exact | 60 | 59 | 3.93e-05 | 0.000377 | 184.8 | 181.7 | 21.3 | 33.1 | 60 | 21.3 |
| 6 | ETDRK4 | exact | 12 | 11 | 0.000171 | 0.000242 | 5374 | 4993 | 0.733 | 0.988 | 12 | 0.733 |
| 6 | EXPRB43 | exact | 10 | 9 | 0.000123 | 0.000188 | 3761 | 3695 | 1.05 | 1.4 | 10 | 1.05 |
| 6 | ROS3P | exact | 28 | 27 | 0.000163 | 0.000185 | 2247 | 2202 | 1.75 | 2.15 | 30 | 1.71 |
| 6 | BDF4 | exact | 21 | 20 | 0.000169 | 0.00021 | 1321 | 1259 | 2.98 | 3.69 | 21 | 2.98 |
| 8 | ARK3 | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 225.8 | 203.2 | 4.07 | 5.82 | 10 | 4.52 |
| 8 | ARK3-NI | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 781 | 702.9 | 1.18 | 1.29 | 10 | 1.31 |
| 8 | SDIRK3 | exact | 22 | 21 | 6.06e-05 | 6.99e-05 | 4577 | 4465 | 0.201 | 0.304 | 25 | 0.179 |
| 8 | SSPRK3 | exact | 60 | 59 | 3.93e-05 | 0.000377 | 184.8 | 181.7 | 4.98 | 10.1 | 61 | 4.89 |
| 8 | ETDRK4 | exact | 16 | 15 | 5.48e-05 | 7.06e-05 | 6624 | 6259 | 0.139 | 0.262 | 16 | 0.139 |
| 8 | EXPRB43 | exact | 12 | 11 | 5.93e-05 | 8.41e-05 | 3793 | 3798 | 0.242 | 0.423 | 13 | 0.234 |
| 8 | ROS3P | exact | 37 | 36 | 6.32e-05 | 6.93e-05 | 2758 | 2709 | 0.333 | 0.558 | 41 | 0.317 |
| 8 | BDF4 | exact | 27 | 26 | 5.62e-05 | 6.62e-05 | 1664 | 1602 | 0.553 | 0.901 | 26 | 0.574 |
| 12 | ARK3 | exact | 20 | 19 | 4.86e-06 | 5.6e-06 | 429.1 | 406.5 | 2.17 | 3.15 | 18 | 2.42 |
| 12 | ARK3-NI | exact | 20 | 19 | 4.86e-06 | 5.6e-06 | 1484 | 1406 | 0.626 | 0.819 | 18 | 0.7 |
| 12 | SDIRK3 | exact | 50 | 49 | 5e-06 | 5.31e-06 | 8012 | 7901 | 0.116 | 0.174 | 52 | 0.114 |
| 12 | SSPRK3 | exact | 61 | 60 | 3.53e-06 | 3.93e-05 | 188 | 184.8 | 4.94 | 9.48 | 61 | 4.94 |
| 12 | ETDRK4 | exact | 30 | 29 | 4.69e-06 | 5.35e-06 | 1.007e+04 | 9802 | 0.0923 | 0.183 | 28 | 0.0977 |
| 12 | EXPRB43 | exact | 23 | 22 | 4.38e-06 | 5.23e-06 | 5281 | 5142 | 0.176 | 0.338 | 22 | 0.181 |
| 12 | ROS3P | exact | 81 | 80 | 4.98e-06 | 5.18e-06 | 5038 | 4983 | 0.184 | 0.301 | 83 | 0.181 |
| 12 | BDF4 | exact | 48 | 47 | 4.77e-06 | 5.22e-06 | 2760 | 2732 | 0.337 | 0.558 | 44 | 0.36 |
| 16 | ARK3 | exact | 41 | 40 | 8.7e-07 | 9.27e-07 | 903.3 | 880.7 | 1.26 | 1.95 | 43 | 1.2 |
| 16 | ARK3-NI | exact | 41 | 40 | 8.7e-07 | 9.27e-07 | 3124 | 3046 | 0.364 | 0.479 | 43 | 0.346 |
| 16 | SDIRK3 | exact | 90 | 89 | 8.49e-07 | 8.78e-07 | 1.063e+04 | 1.055e+04 | 0.107 | 0.15 | 90 | 0.107 |
| 16 | SSPRK3 | exact | 99 | 98 | 8.71e-07 | 8.96e-07 | 307 | 303.9 | 3.7 | 8.56 | 101 | 3.63 |
| 16 | ETDRK4 | exact | 47 | 46 | 8.05e-07 | 8.77e-07 | 1.344e+04 | 1.321e+04 | 0.0845 | 0.162 | 44 | 0.0894 |
| 16 | EXPRB43 | exact | 35 | 34 | 8.16e-07 | 9.16e-07 | 6951 | 6803 | 0.163 | 0.311 | 33 | 0.171 |
| 16 | ROS3P | exact | 142 | 141 | 8.61e-07 | 8.8e-07 | 8033 | 7979 | 0.141 | 0.215 | 142 | 0.141 |
| 16 | BDF4 | exact | 72 | 71 | 8.45e-07 | 8.97e-07 | 4031 | 3982 | 0.282 | 0.439 | 64 | 0.317 |
| 32 | ARK3 | exact | 80 | 79 | 1.42e-07 | 1.47e-07 | 1784 | 1761 | 1.1 | 1.57 | 92 | 0.955 |
| 32 | ARK3-NI | exact | 80 | 79 | 1.42e-07 | 1.47e-07 | 6170 | 6092 | 0.318 | 0.416 | 92 | 0.276 |
| 32 | SDIRK3 | exact | 163 | 162 | 1.42e-07 | 1.45e-07 | 1.779e+04 | 1.769e+04 | 0.11 | 0.133 | 185 | 0.0978 |
| 32 | SSPRK3 | exact | 187 | 186 | 1.41e-07 | 1.43e-07 | 582.7 | 579.6 | 3.37 | 7.61 | 213 | 2.95 |
| 32 | ETDRK4 | exact | 73 | 72 | 1.42e-07 | 1.5e-07 | 1.906e+04 | 1.885e+04 | 0.103 | 0.175 | 75 | 0.101 |
| 32 | EXPRB43 | exact | 55 | 54 | 1.34e-07 | 1.44e-07 | 9724 | 9606 | 0.202 | 0.345 | 56 | 0.199 |
| 32 | ROS3P | exact | 255 | 254 | 1.42e-07 | 1.44e-07 | 1.303e+04 | 1.298e+04 | 0.151 | 0.191 | 288 | 0.134 |
| 32 | BDF4 | exact | 110 | 109 | 1.41e-07 | 1.47e-07 | 5724 | 5685 | 0.343 | 0.447 | 106 | 0.349 |
| 128 | ARK3 | exact | 619 | 618 | 3.51e-10 | 3.52e-10 | 1.396e+04 | 1.393e+04 | 0.457 | 0.693 | 624 | 0.453 |
| 128 | ARK3-NI | exact | 619 | 618 | 3.51e-10 | 3.52e-10 | 4.827e+04 | 4.819e+04 | 0.132 | 0.166 | 624 | 0.131 |
| 128 | SDIRK3 | exact | 1203 | 1202 | 3.51e-10 | 3.52e-10 | 1.0758e+05 | 1.0748e+05 | 0.0593 | 0.0662 | 1218 | 0.0586 |
| 128 | SSPRK3 | exact | 1419 | 1418 | 3.51e-10 | 3.52e-10 | 4442 | 4439 | 1.44 | 3.08 | 1437 | 1.42 |
| 128 | ETDRK4 | exact | 331 | 330 | 3.49e-10 | 3.54e-10 | 7.599e+04 | 7.576e+04 | 0.0839 | 0.136 | 313 | 0.0887 |
| 128 | EXPRB43 | exact | 243 | 242 | 3.52e-10 | 3.58e-10 | 3.004e+04 | 2.992e+04 | 0.212 | 0.339 | 231 | 0.223 |
| 128 | ROS3P | exact | 1858 | 1857 | 3.51e-10 | 3.52e-10 | 8.079e+04 | 8.075e+04 | 0.0789 | 0.0928 | 1885 | 0.0779 |
| 128 | BDF4 | exact | 473 | 472 | 3.49e-10 | 3.52e-10 | 1.565e+04 | 1.561e+04 | 0.407 | 0.49 | 415 | 0.464 |

### Fisher-KPP reaction-diffusion front, M = 1024
Final time T = 0.5. h_RK3 = 0.0004762. File `fisher_kpp__fisherkpp__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 262 | 5.63e-05 | 8.9e-05 | 516.9 | 1346 | 1863 | 75% / 72% **flag** | 163 / 45 | 158 / 47 | 1 | 43 | – | 1.06 | rejected_regime |
| 6 | 0.0833 | 175 | 0.000177 | 0.000272 | 6316 | 991.4 | 7307 | 50% / 14% **flag** | 316 / 249 | 311 / 253 | 1 | 81 | 0.889 | 2.16 | ok |
| 8 | 0.0625 | 131 | 6.6e-05 | 0.0001 | 1479 | 759.5 | 2238 | 38% / 34% **flag** | 107 / 56 | 102 / 61 | 0 | 10 | 0.539 | 1.4 | ok |
| 12 | 0.0417 | 87.5 | 5.17e-06 | 1e-05 | 1491 | 628.9 | 2120 | 25% / 30% **flag** | 100 / 56 | 99 / 65 | 0 | 5.11 | 0.247 | 1.48 | ok |
| 16 | 0.0312 | 65.6 | 8.74e-07 | 1.88e-06 | 1822 | 593.3 | 2415 | 19% / 25% | 106 / 68 | 109 / 81 | 0 | 4.15 | 0.178 | 1.78 | ok |
| 32 | 0.0156 | 32.8 | 1.43e-07 | 2.14e-07 | 3143 | 477.5 | 3620 | 9.4% / 13% | 142 / 116 | 161 / 145 | 0 | 2.97 | 0.0777 | 3.14 | ok |
| 128 | 0.00391 | 8.2 | 3.52e-10 | 7.41e-10 | 1.019e+04 | 421.1 | 1.062e+04 | 2.3% / 4% | 395 / 371 | 510 / 496 | 0 | 1.96 | 0.0176 | 10.3 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 324.3 | 291.9 | 1.59 | 15.7 | 11 | 1.59 |
| 4 (rung rejected) | ARK3-NI | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 1179 | 1061 | 0.439 | 3.91 | 11 | 0.439 |
| 4 (rung rejected) | SDIRK3 | exact | 23 | 22 | 5.29e-05 | 6.06e-05 | 5714 | 5474 | 0.0905 | 1.05 | 26 | 0.0816 |
| 4 (rung rejected) | SSPRK3 | exact | 1052 | 1051 | 2.55e-05 | 0.0014 | 3291 | 3288 | 0.157 | 3.04 | 1053 | 0.157 |
| 4 (rung rejected) | ETDRK4 | exact | 16 | 15 | 5.48e-05 | 7.06e-05 | 7033 | 6647 | 0.0735 | 0.949 | 16 | 0.0735 |
| 4 (rung rejected) | EXPRB43 | exact | 13 | 12 | 4.3e-05 | 5.93e-05 | 4469 | 4358 | 0.116 | 1.48 | 13 | 0.116 |
| 4 (rung rejected) | ROS3P | exact | 39 | 38 | 5.3e-05 | 5.78e-05 | 3522 | 3450 | 0.147 | 1.84 | 42 | 0.142 |
| 4 (rung rejected) | BDF4 | exact | 27 | 26 | 5.63e-05 | 6.62e-05 | 2084 | 2001 | 0.248 | 3.38 | 27 | 0.248 |
| 6 | ARK3 | exact | 8 | 7 | 0.000171 | 0.000268 | 227 | 194.6 | 27.8 | 41.1 | 8 | 27.8 |
| 6 | ARK3-NI | exact | 8 | 7 | 0.000171 | 0.000268 | 825.1 | 707.2 | 7.65 | 9.97 | 8 | 7.65 |
| 6 | SDIRK3 | exact | 16 | 15 | 0.000162 | 0.000197 | 4284 | 4135 | 1.47 | 2.73 | 18 | 1.33 |
| 6 | SSPRK3 | exact | 1052 | 1051 | 2.55e-05 | 0.0014 | 3291 | 3288 | 1.92 | 6.2 | 1052 | 1.92 |
| 6 | ETDRK4 | exact | 12 | 11 | 0.000171 | 0.000242 | 5834 | 5557 | 1.08 | 2.2 | 12 | 1.08 |
| 6 | EXPRB43 | exact | 10 | 9 | 0.000123 | 0.000188 | 4185 | 4163 | 1.51 | 3.17 | 10 | 1.51 |
| 6 | ROS3P | exact | 28 | 27 | 0.000163 | 0.000185 | 2723 | 2660 | 2.32 | 4.62 | 30 | 2.25 |
| 6 | BDF4 | exact | 21 | 20 | 0.000169 | 0.00021 | 1640 | 1557 | 3.85 | 8.46 | 21 | 3.85 |
| 8 | ARK3 | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 324.3 | 291.9 | 4.56 | 20.8 | 10 | 5.07 |
| 8 | ARK3-NI | exact | 11 | 10 | 4.81e-05 | 7.2e-05 | 1179 | 1061 | 1.25 | 5.18 | 10 | 1.39 |
| 8 | SDIRK3 | exact | 22 | 21 | 6.06e-05 | 6.99e-05 | 5474 | 5347 | 0.27 | 1.44 | 25 | 0.241 |
| 8 | SSPRK3 | exact | 1052 | 1051 | 2.55e-05 | 0.0014 | 3291 | 3288 | 0.449 | 4.02 | 1052 | 0.449 |
| 8 | ETDRK4 | exact | 16 | 15 | 5.48e-05 | 7.06e-05 | 7033 | 6647 | 0.21 | 1.25 | 16 | 0.21 |
| 8 | EXPRB43 | exact | 12 | 11 | 5.93e-05 | 8.41e-05 | 4358 | 4324 | 0.339 | 2 | 13 | 0.331 |
| 8 | ROS3P | exact | 37 | 36 | 6.32e-05 | 6.93e-05 | 3389 | 3318 | 0.436 | 2.51 | 41 | 0.412 |
| 8 | BDF4 | exact | 27 | 26 | 5.63e-05 | 6.62e-05 | 2084 | 2001 | 0.71 | 4.47 | 26 | 0.739 |
| 12 | ARK3 | exact | 20 | 19 | 4.86e-06 | 5.6e-06 | 616.2 | 583.8 | 2.42 | 15.6 | 18 | 2.71 |
| 12 | ARK3-NI | exact | 20 | 19 | 4.86e-06 | 5.6e-06 | 2240 | 2122 | 0.666 | 3.8 | 18 | 0.744 |
| 12 | SDIRK3 | exact | 50 | 49 | 5e-06 | 5.31e-06 | 9817 | 9667 | 0.152 | 0.897 | 52 | 0.149 |
| 12 | SSPRK3 | exact | 1053 | 1052 | 2.32e-06 | 2.55e-05 | 3294 | 3291 | 0.453 | 4.48 | 1053 | 0.453 |
| 12 | ETDRK4 | exact | 30 | 29 | 4.69e-06 | 5.35e-06 | 1.081e+04 | 1.055e+04 | 0.138 | 0.939 | 28 | 0.143 |
| 12 | EXPRB43 | exact | 23 | 22 | 4.38e-06 | 5.23e-06 | 6067 | 6183 | 0.246 | 1.63 | 22 | 0.241 |
| 12 | ROS3P | exact | 81 | 80 | 4.98e-06 | 5.18e-06 | 6389 | 6316 | 0.233 | 1.48 | 83 | 0.229 |
| 12 | BDF4 | exact | 48 | 47 | 4.77e-06 | 5.22e-06 | 3554 | 3510 | 0.42 | 2.79 | 44 | 0.452 |
| 16 | ARK3 | exact | 41 | 40 | 8.7e-07 | 9.27e-07 | 1297 | 1265 | 1.4 | 8.77 | 43 | 1.34 |
| 16 | ARK3-NI | exact | 41 | 40 | 8.7e-07 | 9.27e-07 | 4715 | 4597 | 0.386 | 2.42 | 43 | 0.368 |
| 16 | SDIRK3 | exact | 90 | 89 | 8.48e-07 | 8.78e-07 | 1.324e+04 | 1.314e+04 | 0.138 | 0.745 | 90 | 0.138 |
| 16 | SSPRK3 | exact | 1054 | 1053 | 5.56e-08 | 2.32e-06 | 3297 | 3294 | 0.553 | 5.47 | 1054 | 0.553 |
| 16 | ETDRK4 | exact | 47 | 46 | 8.05e-07 | 8.77e-07 | 1.466e+04 | 1.438e+04 | 0.124 | 0.857 | 44 | 0.131 |
| 16 | EXPRB43 | exact | 35 | 34 | 8.16e-07 | 9.16e-07 | 8486 | 8292 | 0.215 | 1.47 | 33 | 0.225 |
| 16 | ROS3P | exact | 142 | 141 | 8.61e-07 | 8.8e-07 | 1.037e+04 | 1.03e+04 | 0.176 | 1.12 | 142 | 0.176 |
| 16 | BDF4 | exact | 72 | 71 | 8.45e-07 | 8.97e-07 | 5177 | 5110 | 0.352 | 2.29 | 64 | 0.395 |
| 32 | ARK3 | exact | 80 | 79 | 1.42e-07 | 1.47e-07 | 2562 | 2530 | 1.23 | 9.55 | 92 | 1.06 |
| 32 | ARK3-NI | exact | 80 | 79 | 1.42e-07 | 1.47e-07 | 9312 | 9194 | 0.337 | 2.29 | 92 | 0.293 |
| 32 | SDIRK3 | exact | 163 | 162 | 1.42e-07 | 1.45e-07 | 2.233e+04 | 2.22e+04 | 0.141 | 0.785 | 185 | 0.125 |
| 32 | SSPRK3 | exact | 1054 | 1053 | 5.56e-08 | 2.32e-06 | 3297 | 3294 | 0.953 | 9.66 | 1054 | 0.953 |
| 32 | ETDRK4 | exact | 73 | 72 | 1.42e-07 | 1.5e-07 | 2.105e+04 | 2.082e+04 | 0.149 | 1.07 | 75 | 0.146 |
| 32 | EXPRB43 | exact | 55 | 54 | 1.34e-07 | 1.44e-07 | 1.131e+04 | 1.115e+04 | 0.278 | 2.01 | 56 | 0.272 |
| 32 | ROS3P | exact | 255 | 254 | 1.42e-07 | 1.44e-07 | 1.714e+04 | 1.708e+04 | 0.183 | 1.19 | 288 | 0.163 |
| 32 | BDF4 | exact | 110 | 109 | 1.41e-07 | 1.47e-07 | 7490 | 7434 | 0.42 | 2.76 | 106 | 0.429 |
| 128 | ARK3 | exact | 619 | 618 | 3.51e-10 | 3.52e-10 | 2.004e+04 | 2.001e+04 | 0.509 | 4.25 | 624 | 0.505 |
| 128 | ARK3-NI | exact | 619 | 618 | 3.51e-10 | 3.52e-10 | 7.285e+04 | 7.273e+04 | 0.14 | 1 | 624 | 0.139 |
| 128 | SDIRK3 | exact | 1203 | 1202 | 3.51e-10 | 3.52e-10 | 1.3845e+05 | 1.3835e+05 | 0.0736 | 0.42 | 1218 | 0.0728 |
| 128 | SSPRK3 | exact | 1419 | 1418 | 3.51e-10 | 3.52e-10 | 4440 | 4437 | 2.3 | 23.6 | 1437 | 2.27 |
| 128 | ETDRK4 | exact | 331 | 330 | 3.49e-10 | 3.54e-10 | 8.248e+04 | 8.224e+04 | 0.124 | 0.924 | 313 | 0.131 |
| 128 | EXPRB43 | exact | 243 | 242 | 3.52e-10 | 3.58e-10 | 4.084e+04 | 4.065e+04 | 0.25 | 1.88 | 231 | 0.262 |
| 128 | ROS3P | exact | 1858 | 1857 | 3.51e-10 | 3.52e-10 | 1.0962e+05 | 1.0957e+05 | 0.093 | 0.603 | 1885 | 0.0917 |
| 128 | BDF4 | exact | 473 | 472 | 3.49e-10 | 3.52e-10 | 2.162e+04 | 2.158e+04 | 0.472 | 3.18 | 415 | 0.537 |

### Buckley-Leverett two-phase flow, T = 0.25, M = 256
Final time T = 0.25. h_RK3 = 0.008065. File `buckley_leverett__buckleyleverett__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0625 | 7.75 | 3.34e-06 | 1.51e-05 | 743.6 | 1960 | 2703 | 75% / 72% **flag** | 657 / 180 | 647 / 180 | 1 | 174 | – | 0.748 | rejected_regime |
| 6 | 0.0417 | 5.17 | 1.02e-05 | 4.54e-05 | 673.5 | 618.1 | 1292 | 50% / 48% **flag** | 294 / 150 | 282 / 150 | 3 | 48 | – | 0.363 | rejected_regime |
| 8 | 0.0312 | 3.88 | 3.34e-06 | 1.51e-05 | 3077 | 442.9 | 3520 | 38% / 13% **flag** | 539 / 445 | 525 / 445 | 5 | 86 | 0.966 | 1.13 | rejected_regime |
| 10 | 0.025 | 3.1 | 3.93e-05 | 0.000156 | 2653 | 363.7 | 3016 | 30% / 12% **flag** | 409 / 341 | 406 / 348 | 0 | 47.6 | 0.855 | 0.986 | ok |
| 12 | 0.0208 | 2.58 | 1.75e-05 | 7.13e-05 | 1971 | 321.6 | 2293 | 25% / 14% **flag** | 310 / 253 | 309 / 262 | 0 | 27 | 0.77 | 0.752 | ok |
| 14 | 0.0179 | 2.21 | 8.49e-06 | 3.41e-05 | 1755 | 298 | 2053 | 21% / 15% | 275 / 225 | 276 / 236 | 0 | 19.4 | 0.697 | 0.694 | ok |
| 16 | 0.0156 | 1.94 | 4.52e-06 | 1.74e-05 | 1680 | 281.2 | 1961 | 19% / 14% | 260 / 215 | 263 / 228 | 0 | 15.5 | 0.635 | 0.662 | ok |
| 20 | 0.0125 | 1.55 | 1.59e-06 | 6.39e-06 | 1590 | 212.4 | 1802 | 15% / 12% | 241 / 203 | 248 / 220 | 0 | 10.9 | 0.534 | 0.598 | ok |
| 24 | 0.0104 | 1.29 | 6.83e-07 | 2.79e-06 | 1640 | 180.4 | 1821 | 12% / 9.9% | 242 / 209 | 253 / 230 | 0 | 8.9 | 0.459 | 0.613 | ok |
| 32 | 0.00781 | 0.969 | 1.63e-07 | 6.82e-07 | 1827 | 170.3 | 1997 | 9.4% / 8.5% | 262 / 232 | 281 / 261 | 0 | 6.97 | 0.356 | 0.678 | ok |
| 40 | 0.00625 | 0.775 | 5.65e-08 | 2.54e-07 | 2044 | 156.8 | 2201 | 7.5% / 7.1% | 285 / 259 | 312 / 296 | 0 | 5.97 | 0.29 | 0.751 | ok |
| 128 | 0.00195 | 0.242 | 2.79e-10 | 1.4e-09 | 3121 | 140 | 3261 | 2.3% / 4.3% | 411 / 387 | 526 / 512 | 0 | 2.09 | 0.085 | 1.15 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 50 | 49 | 3.15e-06 | 3.35e-06 | 546 | 534.8 | 1.36 | 4.49 | 47 | 1.45 |
| 4 (rung rejected) | ARK3-NI | exact | 50 | 49 | 3.15e-06 | 3.35e-06 | 1604 | 1571 | 0.464 | 1.32 | 47 | 0.494 |
| 4 (rung rejected) | SDIRK3 | exact | 48 | 47 | 3.15e-06 | 3.35e-06 | 8115 | 8279 | 0.0916 | 0.358 | 46 | 0.0917 |
| 4 (rung rejected) | SSPRK3 | exact | 66 | 65 | 3.19e-06 | 3.35e-06 | 198 | 195 | 3.75 | 21.9 | 67 | 3.7 |
| 4 (rung rejected) | ETDRK4 | exact | 29 | 28 | 3.14e-06 | 3.61e-06 | 5374 | 5219 | 0.138 | 0.446 | 30 | 0.135 |
| 4 (rung rejected) | EXPRB43 | exact | 17 | 16 | 3.07e-06 | 3.95e-06 | 4105 | 3849 | 0.181 | 0.616 | 17 | 0.181 |
| 4 (rung rejected) | ROS3P | exact | 75 | 74 | 3.33e-06 | 3.46e-06 | 4528 | 4467 | 0.164 | 0.653 | 70 | 0.176 |
| 4 (rung rejected) | BDF4 | exact | 54 | 53 | 3.12e-06 | 3.36e-06 | 3125 | 3064 | 0.238 | 0.987 | 53 | 0.243 |
| 6 (rung rejected) | ARK3 | exact | 35 | 34 | 9.39e-06 | 1.03e-05 | 378.8 | 367.7 | 1.78 | 3.06 | 33 | 1.89 |
| 6 (rung rejected) | ARK3-NI | exact | 35 | 34 | 9.39e-06 | 1.03e-05 | 1113 | 1080 | 0.605 | 0.859 | 33 | 0.643 |
| 6 (rung rejected) | SDIRK3 | exact | 32 | 31 | 1.01e-05 | 1.11e-05 | 6150 | 5961 | 0.11 | 0.227 | 31 | 0.113 |
| 6 (rung rejected) | SSPRK3 | exact | 46 | 45 | 9.88e-06 | 1.06e-05 | 137.1 | 134.1 | 4.91 | 12 | 47 | 4.81 |
| 6 (rung rejected) | ETDRK4 | exact | 22 | 21 | 9.32e-06 | 1.12e-05 | 5047 | 4941 | 0.133 | 0.23 | 22 | 0.133 |
| 6 (rung rejected) | EXPRB43 | exact | 13 | 12 | 9.45e-06 | 1.32e-05 | 3996 | 3663 | 0.169 | 0.298 | 14 | 0.156 |
| 6 (rung rejected) | ROS3P | exact | 51 | 50 | 1e-05 | 1.06e-05 | 3384 | 3316 | 0.199 | 0.421 | 48 | 0.212 |
| 6 (rung rejected) | BDF4 | exact | 41 | 40 | 9.42e-06 | 1.04e-05 | 2442 | 2379 | 0.276 | 0.615 | 41 | 0.276 |
| 8 (rung rejected) | ARK3 | exact | 50 | 49 | 3.15e-06 | 3.35e-06 | 546 | 534.8 | 5.64 | 6.79 | 47 | 6 |
| 8 (rung rejected) | ARK3-NI | exact | 50 | 49 | 3.15e-06 | 3.35e-06 | 1604 | 1571 | 1.92 | 1.99 | 47 | 2.04 |
| 8 (rung rejected) | SDIRK3 | exact | 48 | 47 | 3.15e-06 | 3.35e-06 | 8115 | 8279 | 0.379 | 0.541 | 46 | 0.379 |
| 8 (rung rejected) | SSPRK3 | exact | 66 | 65 | 3.19e-06 | 3.35e-06 | 198 | 195 | 15.5 | 33.1 | 67 | 15.3 |
| 8 (rung rejected) | ETDRK4 | exact | 29 | 28 | 3.14e-06 | 3.61e-06 | 5374 | 5219 | 0.573 | 0.674 | 30 | 0.557 |
| 8 (rung rejected) | EXPRB43 | exact | 17 | 16 | 3.07e-06 | 3.95e-06 | 4105 | 3849 | 0.749 | 0.931 | 17 | 0.749 |
| 8 (rung rejected) | ROS3P | exact | 75 | 74 | 3.33e-06 | 3.46e-06 | 4528 | 4467 | 0.679 | 0.987 | 70 | 0.729 |
| 8 (rung rejected) | BDF4 | exact | 54 | 53 | 3.12e-06 | 3.36e-06 | 3125 | 3064 | 0.985 | 1.49 | 53 | 1 |
| 10 | ARK3 | exact | 23 | 22 | 3.5e-05 | 4.03e-05 | 245.1 | 234 | 10.8 | 12 | 22 | 11.3 |
| 10 | ARK3-NI | exact | 23 | 22 | 3.5e-05 | 4.03e-05 | 720 | 687.3 | 3.68 | 3.51 | 22 | 3.86 |
| 10 | SDIRK3 | exact | 20 | 19 | 3.86e-05 | 4.46e-05 | 4157 | 3948 | 0.638 | 0.881 | 20 | 0.638 |
| 10 | SSPRK3 | exact | 36 | 35 | 2.84e-05 | 0.00076 | 106.6 | 103.6 | 24.9 | 37.7 | 37 | 24.2 |
| 10 | ETDRK4 | exact | 16 | 15 | 3.23e-05 | 4.14e-05 | 4354 | 4334 | 0.609 | 0.706 | 16 | 0.609 |
| 10 | EXPRB43 | exact | 10 | 9 | 2.83e-05 | 4.37e-05 | 3981 | 3575 | 0.666 | 0.769 | 10 | 0.666 |
| 10 | ROS3P | exact | 32 | 31 | 3.69e-05 | 4.03e-05 | 2370 | 2495 | 1.12 | 1.58 | 31 | 1.06 |
| 10 | BDF4 | exact | 29 | 28 | 3.79e-05 | 4.36e-05 | 1762 | 1767 | 1.51 | 2.37 | 30 | 1.45 |
| 12 | ARK3 | exact | 29 | 28 | 1.69e-05 | 1.88e-05 | 312 | 300.8 | 6.32 | 7.48 | 28 | 6.55 |
| 12 | ARK3-NI | exact | 29 | 28 | 1.69e-05 | 1.88e-05 | 916.4 | 883.7 | 2.15 | 2.24 | 28 | 2.23 |
| 12 | SDIRK3 | exact | 27 | 26 | 1.65e-05 | 1.84e-05 | 5180 | 4998 | 0.38 | 0.555 | 27 | 0.38 |
| 12 | SSPRK3 | exact | 39 | 38 | 1.67e-05 | 1.82e-05 | 115.8 | 112.7 | 17 | 27.2 | 41 | 16.2 |
| 12 | ETDRK4 | exact | 19 | 18 | 1.65e-05 | 2.04e-05 | 4682 | 4457 | 0.421 | 0.499 | 20 | 0.406 |
| 12 | EXPRB43 | exact | 12 | 11 | 1.32e-05 | 1.9e-05 | 3663 | 4382 | 0.538 | 0.664 | 12 | 0.538 |
| 12 | ROS3P | exact | 42 | 41 | 1.73e-05 | 1.85e-05 | 3132 | 3047 | 0.629 | 0.935 | 41 | 0.647 |
| 12 | BDF4 | exact | 36 | 35 | 1.59e-05 | 1.78e-05 | 2250 | 2168 | 0.876 | 1.39 | 36 | 0.876 |
| 14 | ARK3 | exact | 37 | 36 | 7.91e-06 | 8.6e-06 | 401.1 | 390 | 4.38 | 5.58 | 36 | 4.5 |
| 14 | ARK3-NI | exact | 37 | 36 | 7.91e-06 | 8.6e-06 | 1178 | 1146 | 1.49 | 1.64 | 36 | 1.53 |
| 14 | SDIRK3 | exact | 35 | 34 | 7.84e-06 | 8.53e-06 | 6505 | 6343 | 0.27 | 0.417 | 35 | 0.27 |
| 14 | SSPRK3 | exact | 49 | 48 | 8.09e-06 | 8.64e-06 | 146.2 | 143.2 | 12 | 22.2 | 52 | 11.3 |
| 14 | ETDRK4 | exact | 23 | 22 | 7.83e-06 | 9.32e-06 | 4886 | 5047 | 0.359 | 0.452 | 24 | 0.359 |
| 14 | EXPRB43 | exact | 14 | 13 | 6.93e-06 | 9.45e-06 | 4329 | 3996 | 0.406 | 0.532 | 15 | 0.398 |
| 14 | ROS3P | exact | 55 | 54 | 8.09e-06 | 8.52e-06 | 3655 | 3587 | 0.48 | 0.755 | 53 | 0.499 |
| 14 | BDF4 | exact | 43 | 42 | 7.78e-06 | 8.55e-06 | 2454 | 2402 | 0.715 | 1.19 | 44 | 0.699 |
| 16 | ARK3 | exact | 45 | 44 | 4.34e-06 | 4.65e-06 | 490.3 | 479.1 | 3.43 | 4.39 | 44 | 3.51 |
| 16 | ARK3-NI | exact | 45 | 44 | 4.34e-06 | 4.65e-06 | 1440 | 1407 | 1.17 | 1.33 | 44 | 1.19 |
| 16 | SDIRK3 | exact | 43 | 42 | 4.33e-06 | 4.64e-06 | 7654 | 7492 | 0.219 | 0.321 | 44 | 0.215 |
| 16 | SSPRK3 | exact | 60 | 59 | 4.3e-06 | 4.53e-06 | 179.8 | 176.7 | 9.34 | 19.4 | 64 | 8.75 |
| 16 | ETDRK4 | exact | 27 | 26 | 4.16e-06 | 4.83e-06 | 5297 | 5225 | 0.317 | 0.402 | 29 | 0.313 |
| 16 | EXPRB43 | exact | 16 | 15 | 3.95e-06 | 5.18e-06 | 3849 | 4415 | 0.436 | 0.576 | 17 | 0.409 |
| 16 | ROS3P | exact | 68 | 67 | 4.41e-06 | 4.61e-06 | 4100 | 4039 | 0.41 | 0.637 | 67 | 0.416 |
| 16 | BDF4 | exact | 50 | 49 | 4.25e-06 | 4.61e-06 | 2880 | 2819 | 0.583 | 0.948 | 51 | 0.571 |
| 20 | ARK3 | exact | 63 | 62 | 1.57e-06 | 1.64e-06 | 690.8 | 679.7 | 2.3 | 2.95 | 61 | 2.38 |
| 20 | ARK3-NI | exact | 63 | 62 | 1.57e-06 | 1.64e-06 | 2029 | 1996 | 0.784 | 0.879 | 61 | 0.81 |
| 20 | SDIRK3 | exact | 61 | 60 | 1.57e-06 | 1.65e-06 | 7610 | 7496 | 0.209 | 0.302 | 62 | 0.206 |
| 20 | SSPRK3 | exact | 83 | 82 | 1.57e-06 | 1.63e-06 | 249.8 | 246.8 | 6.36 | 12.7 | 88 | 6 |
| 20 | ETDRK4 | exact | 35 | 34 | 1.49e-06 | 1.67e-06 | 6478 | 6287 | 0.245 | 0.304 | 37 | 0.232 |
| 20 | EXPRB43 | exact | 20 | 19 | 1.55e-06 | 1.92e-06 | 4176 | 4583 | 0.381 | 0.507 | 21 | 0.362 |
| 20 | ROS3P | exact | 97 | 96 | 1.58e-06 | 1.63e-06 | 5290 | 5247 | 0.301 | 0.454 | 94 | 0.308 |
| 20 | BDF4 | exact | 64 | 63 | 1.58e-06 | 1.68e-06 | 3380 | 3328 | 0.47 | 0.721 | 65 | 0.464 |
| 24 | ARK3 | exact | 84 | 83 | 6.61e-07 | 6.85e-07 | 924.8 | 913.7 | 1.77 | 2.44 | 80 | 1.86 |
| 24 | ARK3-NI | exact | 84 | 83 | 6.61e-07 | 6.85e-07 | 2716 | 2684 | 0.604 | 0.674 | 80 | 0.634 |
| 24 | SDIRK3 | exact | 82 | 81 | 6.59e-07 | 6.84e-07 | 1.01e+04 | 9984 | 0.162 | 0.237 | 82 | 0.162 |
| 24 | SSPRK3 | exact | 109 | 108 | 6.83e-07 | 7.02e-07 | 329.1 | 326 | 4.99 | 10.2 | 115 | 4.72 |
| 24 | ETDRK4 | exact | 43 | 42 | 6.6e-07 | 7.24e-07 | 7810 | 7681 | 0.21 | 0.274 | 45 | 0.205 |
| 24 | EXPRB43 | exact | 25 | 24 | 6.09e-07 | 7.23e-07 | 4859 | 4657 | 0.338 | 0.465 | 26 | 0.324 |
| 24 | ROS3P | exact | 130 | 129 | 6.75e-07 | 6.9e-07 | 7085 | 7030 | 0.232 | 0.346 | 125 | 0.241 |
| 24 | BDF4 | exact | 79 | 78 | 6.76e-07 | 7.12e-07 | 4181 | 4128 | 0.392 | 0.598 | 80 | 0.387 |
| 32 | ARK3 | exact | 135 | 134 | 1.61e-07 | 1.64e-07 | 1493 | 1482 | 1.22 | 1.65 | 128 | 1.29 |
| 32 | ARK3-NI | exact | 135 | 134 | 1.61e-07 | 1.64e-07 | 4386 | 4353 | 0.417 | 0.47 | 128 | 0.439 |
| 32 | SDIRK3 | exact | 132 | 131 | 1.62e-07 | 1.66e-07 | 1.453e+04 | 1.443e+04 | 0.126 | 0.181 | 132 | 0.126 |
| 32 | SSPRK3 | exact | 175 | 174 | 1.62e-07 | 1.64e-07 | 530.1 | 527.1 | 3.45 | 7.1 | 182 | 3.31 |
| 32 | ETDRK4 | exact | 62 | 61 | 1.54e-07 | 1.64e-07 | 9128 | 8989 | 0.2 | 0.259 | 64 | 0.194 |
| 32 | EXPRB43 | exact | 35 | 34 | 1.5e-07 | 1.69e-07 | 5076 | 4926 | 0.36 | 0.47 | 36 | 0.35 |
| 32 | ROS3P | exact | 211 | 210 | 1.62e-07 | 1.65e-07 | 1.026e+04 | 1.022e+04 | 0.178 | 0.267 | 202 | 0.186 |
| 32 | BDF4 | exact | 113 | 112 | 1.61e-07 | 1.67e-07 | 5588 | 5547 | 0.327 | 0.499 | 114 | 0.324 |
| 40 | ARK3 | exact | 192 | 191 | 5.63e-08 | 5.72e-08 | 2128 | 2117 | 0.96 | 1.37 | 179 | 1.03 |
| 40 | ARK3-NI | exact | 192 | 191 | 5.63e-08 | 5.72e-08 | 6251 | 6218 | 0.327 | 0.378 | 179 | 0.351 |
| 40 | SDIRK3 | exact | 189 | 188 | 5.59e-08 | 5.68e-08 | 1.861e+04 | 1.851e+04 | 0.11 | 0.156 | 184 | 0.113 |
| 40 | SSPRK3 | exact | 248 | 247 | 5.62e-08 | 5.69e-08 | 752.6 | 749.5 | 2.72 | 5.52 | 252 | 2.67 |
| 40 | ETDRK4 | exact | 80 | 79 | 5.58e-08 | 5.86e-08 | 1.142e+04 | 1.129e+04 | 0.179 | 0.231 | 82 | 0.176 |
| 40 | EXPRB43 | exact | 45 | 44 | 5.31e-08 | 5.83e-08 | 5606 | 6293 | 0.365 | 0.513 | 46 | 0.357 |
| 40 | ROS3P | exact | 302 | 301 | 5.62e-08 | 5.68e-08 | 1.296e+04 | 1.291e+04 | 0.158 | 0.227 | 282 | 0.169 |
| 40 | BDF4 | exact | 147 | 146 | 5.6e-08 | 5.75e-08 | 4872 | 4838 | 0.42 | 0.633 | 147 | 0.42 |
| 128 | ARK3 | exact | 1136 | 1135 | 2.78e-10 | 2.79e-10 | 1.265e+04 | 1.264e+04 | 0.247 | 0.368 | 1030 | 0.272 |
| 128 | ARK3-NI | exact | 1136 | 1135 | 2.78e-10 | 2.79e-10 | 3.715e+04 | 3.711e+04 | 0.084 | 0.0971 | 1030 | 0.0927 |
| 128 | SDIRK3 | exact | 1116 | 1115 | 2.78e-10 | 2.79e-10 | 7.123e+04 | 7.117e+04 | 0.0438 | 0.0605 | 1049 | 0.0463 |
| 128 | SSPRK3 | exact | 1445 | 1444 | 2.79e-10 | 2.79e-10 | 4400 | 4396 | 0.709 | 1.63 | 1413 | 0.726 |
| 128 | ETDRK4 | exact | 302 | 301 | 2.77e-10 | 2.8e-10 | 3.135e+04 | 3.126e+04 | 0.0996 | 0.131 | 302 | 0.0996 |
| 128 | EXPRB43 | exact | 164 | 163 | 2.74e-10 | 2.81e-10 | 1.469e+04 | 1.46e+04 | 0.212 | 0.311 | 163 | 0.214 |
| 128 | ROS3P | exact | 1786 | 1785 | 2.79e-10 | 2.79e-10 | 5.713e+04 | 5.71e+04 | 0.0546 | 0.0766 | 1614 | 0.0605 |
| 128 | BDF4 | exact | 553 | 552 | 2.77e-10 | 2.79e-10 | 1.44e+04 | 1.438e+04 | 0.217 | 0.317 | 537 | 0.223 |

### Buckley-Leverett two-phase flow, T = 0.25, M = 1024
Final time T = 0.25. h_RK3 = 0.0004726. File `buckley_leverett__buckleyleverett__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0625 | 132 | 3.17e-06 | 1.4e-05 | 994.4 | 2642 | 3637 | 75% / 73% **flag** | 662 / 180 | 652 / 180 | 1 | 174 | – | 2.82 | rejected_regime |
| 6 | 0.0417 | 88.2 | 9.61e-06 | 4.17e-05 | 907.5 | 844.9 | 1752 | 50% / 48% **flag** | 288 / 145 | 276 / 145 | 3 | 46.3 | – | 1.69 | rejected_regime |
| 8 | 0.0312 | 66.1 | 3.17e-06 | 1.4e-05 | 4903 | 651.5 | 5554 | 38% / 12% **flag** | 544 / 446 | 530 / 446 | 5 | 86.2 | 0.93 | 3.36 | rejected_regime |
| 10 | 0.025 | 52.9 | 3.59e-05 | 0.000138 | 3638 | 561 | 4199 | 30% / 13% **flag** | 357 / 285 | 354 / 292 | 0 | 39.6 | 0.834 | 2.4 | ok |
| 12 | 0.0208 | 44.1 | 1.57e-05 | 6.13e-05 | 3067 | 488.8 | 3556 | 25% / 14% **flag** | 299 / 240 | 298 / 249 | 0 | 25.6 | 0.76 | 2.32 | ok |
| 14 | 0.0179 | 37.8 | 7.93e-06 | 3.2e-05 | 2866 | 455.9 | 3322 | 21% / 14% | 275 / 224 | 276 / 235 | 0 | 19.3 | 0.7 | 2.4 | ok |
| 16 | 0.0156 | 33.1 | 4.17e-06 | 1.64e-05 | 2856 | 435.3 | 3291 | 19% / 13% | 269 / 223 | 272 / 236 | 0 | 16.1 | 0.649 | 2.51 | ok |
| 20 | 0.0125 | 26.4 | 1.46e-06 | 5.72e-06 | 2912 | 331.8 | 3244 | 15% / 10% | 266 / 227 | 273 / 244 | 0 | 12.3 | 0.565 | 2.75 | ok |
| 24 | 0.0104 | 22 | 6.25e-07 | 2.54e-06 | 2943 | 269.7 | 3213 | 12% / 8.4% | 262 / 229 | 273 / 250 | 0 | 9.86 | 0.499 | 3 | ok |
| 32 | 0.00781 | 16.5 | 1.52e-07 | 6.27e-07 | 3349 | 257.3 | 3607 | 9.4% / 7.1% | 290 / 260 | 309 / 289 | 0 | 7.93 | 0.404 | 3.68 | ok |
| 40 | 0.00625 | 13.2 | 5.12e-08 | 2.28e-07 | 3781 | 240.9 | 4022 | 7.5% / 6% | 319 / 293 | 346 / 330 | 0 | 6.89 | 0.338 | 4.28 | ok |
| 128 | 0.00195 | 4.13 | 2.93e-10 | 1.56e-09 | 5137 | 214 | 5351 | 2.3% / 4% | 414 / 390 | 529 / 515 | 0 | 2.11 | 0.0944 | 10.5 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 51 | 50 | 3.08e-06 | 3.27e-06 | 812.2 | 796 | 1.22 | 11.5 | 50 | 1.25 |
| 4 (rung rejected) | ARK3-NI | exact | 51 | 50 | 3.08e-06 | 3.27e-06 | 2648 | 2595 | 0.376 | 3.11 | 50 | 0.383 |
| 4 (rung rejected) | SDIRK3 | exact | 48 | 47 | 3.06e-06 | 3.26e-06 | 1.148e+04 | 1.162e+04 | 0.0866 | 0.833 | 47 | 0.0856 |
| 4 (rung rejected) | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 0.592 | 8.09 | 551 | 0.592 |
| 4 (rung rejected) | ETDRK4 | exact | 29 | 28 | 3.16e-06 | 3.63e-06 | 1.268e+04 | 1.246e+04 | 0.0785 | 0.664 | 31 | 0.0773 |
| 4 (rung rejected) | EXPRB43 | exact | 17 | 16 | 2.99e-06 | 3.85e-06 | 1.109e+04 | 1.063e+04 | 0.0897 | 0.794 | 18 | 0.0879 |
| 4 (rung rejected) | ROS3P | exact | 76 | 75 | 3.12e-06 | 3.24e-06 | 6328 | 6785 | 0.157 | 1.62 | 70 | 0.157 |
| 4 (rung rejected) | BDF4 | exact | 53 | 52 | 3.15e-06 | 3.4e-06 | 4453 | 4364 | 0.223 | 2.43 | 53 | 0.223 |
| 6 (rung rejected) | ARK3 | exact | 36 | 35 | 8.89e-06 | 9.69e-06 | 568.6 | 552.3 | 1.6 | 8.64 | 35 | 1.64 |
| 6 (rung rejected) | ARK3-NI | exact | 36 | 35 | 8.89e-06 | 9.69e-06 | 1854 | 1801 | 0.49 | 2.57 | 35 | 0.504 |
| 6 (rung rejected) | SDIRK3 | exact | 33 | 32 | 9.04e-06 | 9.87e-06 | 8831 | 8675 | 0.103 | 0.642 | 32 | 0.105 |
| 6 (rung rejected) | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 0.541 | 4.86 | 551 | 0.541 |
| 6 (rung rejected) | ETDRK4 | exact | 22 | 21 | 9.29e-06 | 1.11e-05 | 1.175e+04 | 1.156e+04 | 0.0773 | 0.425 | 23 | 0.0785 |
| 6 (rung rejected) | EXPRB43 | exact | 13 | 12 | 9.19e-06 | 1.28e-05 | 1.058e+04 | 1.052e+04 | 0.0858 | 0.479 | 14 | 0.0825 |
| 6 (rung rejected) | ROS3P | exact | 52 | 51 | 9.23e-06 | 9.76e-06 | 5068 | 4969 | 0.179 | 1.21 | 48 | 0.194 |
| 6 (rung rejected) | BDF4 | exact | 41 | 40 | 8.84e-06 | 9.76e-06 | 3332 | 3245 | 0.272 | 1.95 | 41 | 0.272 |
| 8 (rung rejected) | ARK3 | exact | 51 | 50 | 3.08e-06 | 3.27e-06 | 812.2 | 796 | 6.04 | 13.8 | 50 | 6.16 |
| 8 (rung rejected) | ARK3-NI | exact | 51 | 50 | 3.08e-06 | 3.27e-06 | 2648 | 2595 | 1.85 | 3.71 | 50 | 1.89 |
| 8 (rung rejected) | SDIRK3 | exact | 48 | 47 | 3.06e-06 | 3.26e-06 | 1.148e+04 | 1.162e+04 | 0.427 | 0.994 | 47 | 0.422 |
| 8 (rung rejected) | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 2.92 | 9.65 | 551 | 2.92 |
| 8 (rung rejected) | ETDRK4 | exact | 29 | 28 | 3.16e-06 | 3.63e-06 | 1.268e+04 | 1.246e+04 | 0.387 | 0.792 | 31 | 0.381 |
| 8 (rung rejected) | EXPRB43 | exact | 17 | 16 | 2.99e-06 | 3.85e-06 | 1.109e+04 | 1.063e+04 | 0.442 | 0.947 | 18 | 0.433 |
| 8 (rung rejected) | ROS3P | exact | 76 | 75 | 3.12e-06 | 3.24e-06 | 6328 | 6785 | 0.775 | 1.93 | 70 | 0.775 |
| 8 (rung rejected) | BDF4 | exact | 53 | 52 | 3.15e-06 | 3.4e-06 | 4453 | 4364 | 1.1 | 2.9 | 53 | 1.1 |
| 10 | ARK3 | exact | 23 | 22 | 3.58e-05 | 4.12e-05 | 357.4 | 341.1 | 10.2 | 18.4 | 24 | 9.74 |
| 10 | ARK3-NI | exact | 23 | 22 | 3.58e-05 | 4.12e-05 | 1165 | 1112 | 3.12 | 5.12 | 24 | 2.99 |
| 10 | SDIRK3 | exact | 21 | 20 | 3.27e-05 | 3.76e-05 | 6211 | 5855 | 0.586 | 1.24 | 21 | 0.586 |
| 10 | SSPRK3 | exact | 550 | 549 | 1.76e-05 | 0.000399 | 1676 | 1673 | 2.17 | 6.92 | 550 | 2.17 |
| 10 | ETDRK4 | exact | 16 | 15 | 3.17e-05 | 4.06e-05 | 9570 | 9323 | 0.38 | 0.709 | 17 | 0.367 |
| 10 | EXPRB43 | exact | 10 | 9 | 2.74e-05 | 4.23e-05 | 1.016e+04 | 1.014e+04 | 0.358 | 0.686 | 11 | 0.373 |
| 10 | ROS3P | exact | 33 | 32 | 3.3e-05 | 3.6e-05 | 3432 | 3232 | 1.06 | 2.45 | 32 | 1.13 |
| 10 | BDF4 | exact | 29 | 28 | 3.55e-05 | 4.09e-05 | 2485 | 2389 | 1.46 | 3.74 | 30 | 1.41 |
| 12 | ARK3 | exact | 30 | 29 | 1.56e-05 | 1.73e-05 | 471.1 | 454.9 | 6.51 | 13.9 | 31 | 6.29 |
| 12 | ARK3-NI | exact | 30 | 29 | 1.56e-05 | 1.73e-05 | 1536 | 1483 | 2 | 4.08 | 31 | 1.93 |
| 12 | SDIRK3 | exact | 28 | 27 | 1.45e-05 | 1.6e-05 | 7489 | 7212 | 0.41 | 1.02 | 28 | 0.41 |
| 12 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 1.83 | 6.67 | 551 | 1.83 |
| 12 | ETDRK4 | exact | 20 | 19 | 1.34e-05 | 1.64e-05 | 1.12e+04 | 1.084e+04 | 0.274 | 0.602 | 21 | 0.265 |
| 12 | EXPRB43 | exact | 12 | 11 | 1.28e-05 | 1.84e-05 | 1.052e+04 | 9752 | 0.292 | 0.656 | 13 | 0.29 |
| 12 | ROS3P | exact | 44 | 43 | 1.48e-05 | 1.58e-05 | 4106 | 4011 | 0.747 | 2.02 | 42 | 0.783 |
| 12 | BDF4 | exact | 36 | 35 | 1.49e-05 | 1.67e-05 | 3192 | 3182 | 0.961 | 2.81 | 37 | 0.94 |
| 14 | ARK3 | exact | 38 | 37 | 7.53e-06 | 8.17e-06 | 601.1 | 584.8 | 4.77 | 11.9 | 38 | 4.77 |
| 14 | ARK3-NI | exact | 38 | 37 | 7.53e-06 | 8.17e-06 | 1960 | 1907 | 1.46 | 3.4 | 38 | 1.46 |
| 14 | SDIRK3 | exact | 35 | 34 | 7.63e-06 | 8.29e-06 | 9081 | 8962 | 0.316 | 0.887 | 35 | 0.316 |
| 14 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 1.71 | 6.9 | 551 | 1.71 |
| 14 | ETDRK4 | exact | 23 | 22 | 7.81e-06 | 9.29e-06 | 1.156e+04 | 1.175e+04 | 0.248 | 0.612 | 25 | 0.25 |
| 14 | EXPRB43 | exact | 14 | 13 | 6.74e-06 | 9.19e-06 | 1.1e+04 | 1.058e+04 | 0.261 | 0.664 | 15 | 0.265 |
| 14 | ROS3P | exact | 55 | 54 | 7.87e-06 | 8.3e-06 | 4743 | 4804 | 0.604 | 1.82 | 53 | 0.555 |
| 14 | BDF4 | exact | 43 | 42 | 7.3e-06 | 8.03e-06 | 3508 | 3420 | 0.817 | 2.63 | 43 | 0.817 |
| 16 | ARK3 | exact | 47 | 46 | 3.94e-06 | 4.21e-06 | 747.3 | 731 | 3.82 | 10.6 | 47 | 3.82 |
| 16 | ARK3-NI | exact | 47 | 46 | 3.94e-06 | 4.21e-06 | 2436 | 2383 | 1.17 | 2.89 | 47 | 1.17 |
| 16 | SDIRK3 | exact | 44 | 43 | 3.94e-06 | 4.21e-06 | 1.08e+04 | 1.05e+04 | 0.265 | 0.785 | 44 | 0.265 |
| 16 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 1.7 | 7.19 | 551 | 1.7 |
| 16 | ETDRK4 | exact | 28 | 27 | 3.63e-06 | 4.18e-06 | 1.246e+04 | 1.218e+04 | 0.229 | 0.606 | 29 | 0.225 |
| 16 | EXPRB43 | exact | 16 | 15 | 3.85e-06 | 5.05e-06 | 1.063e+04 | 1.082e+04 | 0.269 | 0.728 | 17 | 0.258 |
| 16 | ROS3P | exact | 69 | 68 | 4.12e-06 | 4.3e-06 | 6222 | 6113 | 0.459 | 1.47 | 67 | 0.492 |
| 16 | BDF4 | exact | 50 | 49 | 3.98e-06 | 4.32e-06 | 4183 | 4034 | 0.683 | 2.3 | 51 | 0.668 |
| 20 | ARK3 | exact | 66 | 65 | 1.42e-06 | 1.49e-06 | 1056 | 1040 | 2.76 | 8.01 | 67 | 2.72 |
| 20 | ARK3-NI | exact | 66 | 65 | 1.42e-06 | 1.49e-06 | 3443 | 3390 | 0.846 | 2.37 | 67 | 0.833 |
| 20 | SDIRK3 | exact | 62 | 61 | 1.45e-06 | 1.53e-06 | 1.089e+04 | 1.088e+04 | 0.268 | 0.851 | 63 | 0.264 |
| 20 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 1.73 | 7.9 | 551 | 1.73 |
| 20 | ETDRK4 | exact | 36 | 35 | 1.35e-06 | 1.51e-06 | 1.303e+04 | 1.296e+04 | 0.224 | 0.641 | 38 | 0.215 |
| 20 | EXPRB43 | exact | 21 | 20 | 1.23e-06 | 1.51e-06 | 1.202e+04 | 1.19e+04 | 0.242 | 0.73 | 22 | 0.258 |
| 20 | ROS3P | exact | 99 | 98 | 1.45e-06 | 1.5e-06 | 7833 | 7753 | 0.372 | 1.22 | 96 | 0.384 |
| 20 | BDF4 | exact | 65 | 64 | 1.39e-06 | 1.48e-06 | 5035 | 5131 | 0.578 | 2.08 | 66 | 0.574 |
| 24 | ARK3 | exact | 87 | 86 | 6.24e-07 | 6.45e-07 | 1397 | 1381 | 2.11 | 7.35 | 88 | 2.08 |
| 24 | ARK3-NI | exact | 87 | 86 | 6.24e-07 | 6.45e-07 | 4555 | 4502 | 0.646 | 1.96 | 88 | 0.639 |
| 24 | SDIRK3 | exact | 83 | 82 | 6.19e-07 | 6.41e-07 | 1.431e+04 | 1.414e+04 | 0.206 | 0.711 | 84 | 0.203 |
| 24 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 1.75 | 8.61 | 551 | 1.75 |
| 24 | ETDRK4 | exact | 44 | 43 | 6.13e-07 | 6.72e-07 | 1.424e+04 | 1.442e+04 | 0.207 | 0.642 | 47 | 0.2 |
| 24 | EXPRB43 | exact | 25 | 24 | 5.95e-07 | 7.05e-07 | 1.145e+04 | 1.112e+04 | 0.257 | 0.845 | 27 | 0.241 |
| 24 | ROS3P | exact | 133 | 132 | 6.14e-07 | 6.27e-07 | 9561 | 9488 | 0.308 | 1.16 | 126 | 0.325 |
| 24 | BDF4 | exact | 80 | 79 | 6.03e-07 | 6.34e-07 | 6270 | 6188 | 0.469 | 1.82 | 81 | 0.463 |
| 32 | ARK3 | exact | 141 | 140 | 1.49e-07 | 1.52e-07 | 2274 | 2258 | 1.47 | 5.7 | 140 | 1.48 |
| 32 | ARK3-NI | exact | 141 | 140 | 1.49e-07 | 1.52e-07 | 7415 | 7362 | 0.452 | 1.51 | 140 | 0.455 |
| 32 | SDIRK3 | exact | 134 | 133 | 1.51e-07 | 1.54e-07 | 2.074e+04 | 2.057e+04 | 0.161 | 0.601 | 134 | 0.161 |
| 32 | SSPRK3 | exact | 551 | 550 | 9.92e-08 | 1.76e-05 | 1679 | 1676 | 2 | 10.6 | 551 | 2 |
| 32 | ETDRK4 | exact | 63 | 62 | 1.48e-07 | 1.58e-07 | 1.764e+04 | 1.744e+04 | 0.19 | 0.647 | 67 | 0.185 |
| 32 | EXPRB43 | exact | 35 | 34 | 1.47e-07 | 1.65e-07 | 1.213e+04 | 1.182e+04 | 0.276 | 0.98 | 37 | 0.264 |
| 32 | ROS3P | exact | 214 | 213 | 1.51e-07 | 1.54e-07 | 1.387e+04 | 1.38e+04 | 0.241 | 0.979 | 203 | 0.255 |
| 32 | BDF4 | exact | 113 | 112 | 1.51e-07 | 1.56e-07 | 8054 | 7995 | 0.416 | 1.71 | 115 | 0.411 |
| 40 | ARK3 | exact | 202 | 201 | 5.12e-08 | 5.2e-08 | 3265 | 3249 | 1.16 | 4.75 | 197 | 1.19 |
| 40 | ARK3-NI | exact | 202 | 201 | 5.12e-08 | 5.2e-08 | 1.065e+04 | 1.059e+04 | 0.355 | 1.22 | 197 | 0.364 |
| 40 | SDIRK3 | exact | 193 | 192 | 5.11e-08 | 5.19e-08 | 2.848e+04 | 2.829e+04 | 0.133 | 0.516 | 189 | 0.137 |
| 40 | SSPRK3 | exact | 552 | 551 | 7.06e-09 | 9.92e-08 | 1682 | 1679 | 2.25 | 12.3 | 552 | 2.25 |
| 40 | ETDRK4 | exact | 83 | 82 | 4.97e-08 | 5.21e-08 | 1.983e+04 | 1.961e+04 | 0.191 | 0.675 | 86 | 0.185 |
| 40 | EXPRB43 | exact | 46 | 45 | 4.74e-08 | 5.19e-08 | 1.411e+04 | 1.405e+04 | 0.268 | 0.998 | 47 | 0.269 |
| 40 | ROS3P | exact | 309 | 308 | 5.1e-08 | 5.15e-08 | 1.786e+04 | 1.78e+04 | 0.212 | 0.863 | 286 | 0.229 |
| 40 | BDF4 | exact | 148 | 147 | 5.1e-08 | 5.24e-08 | 6987 | 6939 | 0.541 | 2.29 | 147 | 0.545 |
| 128 | ARK3 | exact | 1143 | 1142 | 2.92e-10 | 2.93e-10 | 1.855e+04 | 1.854e+04 | 0.277 | 2.03 | 1059 | 0.299 |
| 128 | ARK3-NI | exact | 1143 | 1142 | 2.92e-10 | 2.93e-10 | 6.049e+04 | 6.043e+04 | 0.0849 | 0.545 | 1059 | 0.0917 |
| 128 | SDIRK3 | exact | 1088 | 1087 | 2.92e-10 | 2.93e-10 | 1.0259e+05 | 1.0253e+05 | 0.0501 | 0.341 | 1005 | 0.0521 |
| 128 | SSPRK3 | exact | 1415 | 1414 | 2.92e-10 | 2.93e-10 | 4316 | 4313 | 1.19 | 12 | 1358 | 1.24 |
| 128 | ETDRK4 | exact | 301 | 300 | 2.92e-10 | 2.96e-10 | 4.356e+04 | 4.341e+04 | 0.118 | 0.784 | 302 | 0.118 |
| 128 | EXPRB43 | exact | 161 | 160 | 2.87e-10 | 2.94e-10 | 2.257e+04 | 2.243e+04 | 0.228 | 1.59 | 158 | 0.232 |
| 128 | ROS3P | exact | 1740 | 1739 | 2.92e-10 | 2.93e-10 | 7.701e+04 | 7.697e+04 | 0.0667 | 0.485 | 1524 | 0.0762 |
| 128 | BDF4 | exact | 537 | 536 | 2.92e-10 | 2.94e-10 | 2.065e+04 | 2.061e+04 | 0.249 | 1.87 | 508 | 0.263 |

### Buckley-Leverett two-phase flow, longer window T = 0.5, M = 1024
Final time T = 0.5. h_RK3 = 0.0004721. File `buckley_leverett_longer_time_window_T0p5__buckleyleverett__T_0p5__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.0312 | 66.2 | 2.69e-06 | 1.18e-05 | 1.274e+04 | 651.5 | 1.339e+04 | 19% / 4.9% | 1264 / 1158 | 1242 / 1158 | 13 | 86.1 | 0.935 | 8.12 | rejected_regime |
| 20 | 0.025 | 53 | 2.94e-05 | 0.000116 | 9354 | 561 | 9915 | 15% / 5.7% | 804 / 732 | 811 / 749 | 0 | 42 | 0.838 | 4.97 | ok |
| 24 | 0.0208 | 44.1 | 1.3e-05 | 5.1e-05 | 7433 | 488.8 | 7922 | 12% / 6.2% | 640 / 581 | 651 / 602 | 0 | 26.6 | 0.764 | 4.64 | ok |
| 32 | 0.0156 | 33.1 | 3.43e-06 | 1.36e-05 | 6551 | 435.3 | 6986 | 9.4% / 6.2% | 557 / 511 | 576 / 540 | 0 | 16.6 | 0.652 | 5.01 | ok |
| 48 | 0.0104 | 22.1 | 5.15e-07 | 2.09e-06 | 6343 | 269.7 | 6613 | 6.2% / 4.1% | 526 / 493 | 561 / 538 | 0 | 9.93 | 0.498 | 6.37 | ok |
| 64 | 0.00781 | 16.5 | 1.25e-07 | 4.96e-07 | 7066 | 257.3 | 7324 | 4.7% / 3.5% | 578 / 548 | 629 / 609 | 0 | 7.97 | 0.403 | 6.98 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 (rung rejected) | ARK3 | exact | 110 | 109 | 2.68e-06 | 2.75e-06 | 1771 | 1754 | 7.19 | 16.1 | 106 | 7.47 |
| 16 (rung rejected) | ARK3-NI | exact | 110 | 109 | 2.68e-06 | 2.75e-06 | 5773 | 5720 | 2.21 | 4.3 | 106 | 2.29 |
| 16 (rung rejected) | SDIRK3 | exact | 101 | 100 | 2.69e-06 | 2.76e-06 | 2.012e+04 | 2.056e+04 | 0.633 | 1.34 | 100 | 0.62 |
| 16 (rung rejected) | SSPRK3 | exact | 1107 | 1106 | 1.62e-06 | 6.96e-05 | 3376 | 3373 | 3.77 | 11.9 | 1107 | 3.77 |
| 16 (rung rejected) | ETDRK4 | exact | 60 | 59 | 2.68e-06 | 2.86e-06 | 2.738e+04 | 2.704e+04 | 0.465 | 0.92 | 62 | 0.461 |
| 16 (rung rejected) | EXPRB43 | exact | 35 | 34 | 2.54e-06 | 2.87e-06 | 2.279e+04 | 2.329e+04 | 0.559 | 1.18 | 36 | 0.543 |
| 16 (rung rejected) | ROS3P | exact | 156 | 155 | 2.69e-06 | 2.74e-06 | 1.24e+04 | 1.233e+04 | 1.03 | 2.43 | 147 | 0.952 |
| 16 (rung rejected) | BDF4 | exact | 105 | 104 | 2.66e-06 | 2.77e-06 | 9113 | 8996 | 1.4 | 3.47 | 105 | 1.4 |
| 20 | ARK3 | exact | 51 | 50 | 2.79e-05 | 2.97e-05 | 812.2 | 796 | 11.5 | 20.5 | 50 | 11.8 |
| 20 | ARK3-NI | exact | 51 | 50 | 2.79e-05 | 2.97e-05 | 2648 | 2595 | 3.53 | 5.48 | 50 | 3.6 |
| 20 | SDIRK3 | exact | 44 | 43 | 2.94e-05 | 3.14e-05 | 1.285e+04 | 1.287e+04 | 0.728 | 1.41 | 45 | 0.712 |
| 20 | SSPRK3 | exact | 1107 | 1106 | 1.62e-06 | 6.96e-05 | 3376 | 3373 | 2.77 | 7.27 | 1107 | 2.77 |
| 20 | ETDRK4 | exact | 33 | 32 | 2.74e-05 | 3.09e-05 | 2.064e+04 | 2.013e+04 | 0.453 | 0.732 | 35 | 0.441 |
| 20 | EXPRB43 | exact | 20 | 19 | 2.62e-05 | 3.25e-05 | 2.198e+04 | 2.285e+04 | 0.426 | 0.725 | 21 | 0.414 |
| 20 | ROS3P | exact | 68 | 67 | 2.84e-05 | 2.96e-05 | 7186 | 7078 | 1.3 | 2.57 | 66 | 1.35 |
| 20 | BDF4 | exact | 58 | 57 | 2.89e-05 | 3.1e-05 | 5256 | 5161 | 1.78 | 3.65 | 60 | 1.72 |
| 24 | ARK3 | exact | 66 | 65 | 1.26e-05 | 1.32e-05 | 1056 | 1040 | 7.04 | 15.1 | 65 | 7.15 |
| 24 | ARK3-NI | exact | 66 | 65 | 1.26e-05 | 1.32e-05 | 3443 | 3390 | 2.16 | 3.95 | 65 | 2.19 |
| 24 | SDIRK3 | exact | 59 | 58 | 1.27e-05 | 1.34e-05 | 1.615e+04 | 1.581e+04 | 0.46 | 1.06 | 60 | 0.456 |
| 24 | SSPRK3 | exact | 1107 | 1106 | 1.62e-06 | 6.96e-05 | 3376 | 3373 | 2.2 | 6.78 | 1107 | 2.2 |
| 24 | ETDRK4 | exact | 41 | 40 | 1.18e-05 | 1.3e-05 | 2.403e+04 | 2.356e+04 | 0.309 | 0.602 | 43 | 0.298 |
| 24 | EXPRB43 | exact | 24 | 23 | 1.23e-05 | 1.47e-05 | 2.231e+04 | 2.139e+04 | 0.333 | 0.658 | 26 | 0.33 |
| 24 | ROS3P | exact | 90 | 89 | 1.3e-05 | 1.34e-05 | 8499 | 8403 | 0.875 | 2.04 | 88 | 0.895 |
| 24 | BDF4 | exact | 71 | 70 | 1.28e-05 | 1.36e-05 | 6563 | 6530 | 1.13 | 2.72 | 73 | 1.11 |
| 32 | ARK3 | exact | 102 | 101 | 3.36e-06 | 3.46e-06 | 1641 | 1624 | 3.99 | 10.8 | 101 | 4.03 |
| 32 | ARK3-NI | exact | 102 | 101 | 3.36e-06 | 3.46e-06 | 5349 | 5297 | 1.22 | 2.83 | 101 | 1.24 |
| 32 | SDIRK3 | exact | 93 | 92 | 3.41e-06 | 3.52e-06 | 2.273e+04 | 2.298e+04 | 0.288 | 0.82 | 95 | 0.293 |
| 32 | SSPRK3 | exact | 1107 | 1106 | 1.62e-06 | 6.96e-05 | 3376 | 3373 | 1.94 | 7.32 | 1107 | 1.94 |
| 32 | ETDRK4 | exact | 57 | 56 | 3.27e-06 | 3.51e-06 | 2.654e+04 | 2.619e+04 | 0.247 | 0.591 | 60 | 0.239 |
| 32 | EXPRB43 | exact | 33 | 32 | 3.25e-06 | 3.7e-06 | 2.274e+04 | 2.211e+04 | 0.288 | 0.712 | 35 | 0.287 |
| 32 | ROS3P | exact | 144 | 143 | 3.39e-06 | 3.46e-06 | 1.311e+04 | 1.302e+04 | 0.5 | 1.44 | 140 | 0.514 |
| 32 | BDF4 | exact | 99 | 98 | 3.37e-06 | 3.51e-06 | 8542 | 8342 | 0.767 | 2.25 | 101 | 0.751 |
| 48 | ARK3 | exact | 191 | 190 | 5.14e-07 | 5.22e-07 | 3087 | 3070 | 2.06 | 7.29 | 188 | 2.09 |
| 48 | ARK3-NI | exact | 191 | 190 | 5.14e-07 | 5.22e-07 | 1.006e+04 | 1.001e+04 | 0.63 | 1.88 | 188 | 0.64 |
| 48 | SDIRK3 | exact | 178 | 177 | 5.1e-07 | 5.19e-07 | 3.093e+04 | 3.075e+04 | 0.205 | 0.763 | 180 | 0.203 |
| 48 | SSPRK3 | exact | 1108 | 1107 | 2.89e-08 | 1.62e-06 | 3379 | 3376 | 1.88 | 9.23 | 1108 | 1.88 |
| 48 | ETDRK4 | exact | 92 | 91 | 4.96e-07 | 5.18e-07 | 2.983e+04 | 2.953e+04 | 0.213 | 0.651 | 97 | 0.203 |
| 48 | EXPRB43 | exact | 52 | 51 | 4.87e-07 | 5.28e-07 | 2.443e+04 | 2.399e+04 | 0.26 | 0.858 | 55 | 0.247 |
| 48 | ROS3P | exact | 276 | 275 | 5.1e-07 | 5.16e-07 | 1.992e+04 | 1.985e+04 | 0.318 | 1.18 | 267 | 0.329 |
| 48 | BDF4 | exact | 159 | 158 | 5.03e-07 | 5.16e-07 | 1.27e+04 | 1.262e+04 | 0.499 | 1.9 | 161 | 0.493 |
| 64 | ARK3 | exact | 308 | 307 | 1.24e-07 | 1.25e-07 | 4987 | 4971 | 1.42 | 5.06 | 306 | 1.43 |
| 64 | ARK3-NI | exact | 308 | 307 | 1.24e-07 | 1.25e-07 | 1.626e+04 | 1.621e+04 | 0.435 | 1.35 | 306 | 0.437 |
| 64 | SDIRK3 | exact | 287 | 286 | 1.24e-07 | 1.26e-07 | 4.389e+04 | 4.374e+04 | 0.161 | 0.587 | 293 | 0.158 |
| 64 | SSPRK3 | exact | 1108 | 1107 | 2.89e-08 | 1.62e-06 | 3379 | 3376 | 2.09 | 10.1 | 1108 | 2.09 |
| 64 | ETDRK4 | exact | 131 | 130 | 1.22e-07 | 1.26e-07 | 3.759e+04 | 3.738e+04 | 0.188 | 0.586 | 140 | 0.182 |
| 64 | EXPRB43 | exact | 73 | 72 | 1.19e-07 | 1.26e-07 | 2.565e+04 | 2.534e+04 | 0.276 | 0.905 | 77 | 0.265 |
| 64 | ROS3P | exact | 445 | 444 | 1.25e-07 | 1.26e-07 | 2.891e+04 | 2.885e+04 | 0.244 | 0.892 | 436 | 0.249 |
| 64 | BDF4 | exact | 225 | 224 | 1.25e-07 | 1.27e-07 | 1.639e+04 | 1.634e+04 | 0.431 | 1.63 | 229 | 0.465 |

### Buckley-Leverett, low diffusion, sharp fronts, M = 1024
Final time T = 0.25. h_RK3 = 0.001179. File `buckley_leverett_low_diffusion_sharp_fronts__buckleyleverett__kappa0_0p02__k_12__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0.0104 | 8.83 | 1.56e-05 | 9.09e-05 | 2.449e+04 | 505.3 | 2.5e+04 | 12% / 2% | 2064 / 1991 | 2055 / 2002 | 10 | 92.3 | 0.889 | 11.5 | ok |
| 32 | 0.00781 | 6.62 | 5.42e-06 | 3.41e-05 | 1.037e+04 | 439.4 | 1.08e+04 | 9.4% / 4.1% | 857 / 810 | 876 / 839 | 0 | 26.9 | 0.767 | 6.04 | ok |
| 40 | 0.00625 | 5.3 | 1.93e-06 | 1.21e-05 | 8871 | 328.8 | 9200 | 7.5% / 3.6% | 728 / 692 | 755 / 729 | 0 | 17.7 | 0.672 | 5.98 | ok |
| 48 | 0.00521 | 4.42 | 8.26e-07 | 5.3e-06 | 8473 | 265.6 | 8739 | 6.2% / 3% | 692 / 660 | 727 / 705 | 0 | 13.6 | 0.596 | 6.35 | ok |
| 64 | 0.00391 | 3.31 | 2.1e-07 | 1.37e-06 | 8495 | 249.1 | 8744 | 4.7% / 2.8% | 688 / 660 | 739 / 721 | 0 | 9.8 | 0.481 | 7.24 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | ARK3 | exact | 65 | 64 | 1.49e-05 | 1.56e-05 | 1040 | 1023 | 23.6 | 37.9 | 65 | 23.6 |
| 24 | ARK3-NI | exact | 65 | 64 | 1.49e-05 | 1.56e-05 | 3390 | 3337 | 7.22 | 9.84 | 65 | 7.22 |
| 24 | SDIRK3 | exact | 57 | 56 | 1.53e-05 | 1.61e-05 | 1.615e+04 | 1.59e+04 | 1.52 | 2.62 | 60 | 1.5 |
| 24 | SSPRK3 | exact | 229 | 228 | 7.09e-07 | 1.9e-05 | 695.9 | 692.8 | 35.2 | 72.3 | 229 | 35.2 |
| 24 | ETDRK4 | exact | 42 | 41 | 1.46e-05 | 1.6e-05 | 1.94e+04 | 1.901e+04 | 1.26 | 1.8 | 45 | 1.22 |
| 24 | EXPRB43 | exact | 25 | 24 | 1.46e-05 | 1.73e-05 | 1.903e+04 | 1.993e+04 | 1.29 | 1.99 | 27 | 1.32 |
| 24 | ROS3P | exact | 87 | 86 | 1.55e-05 | 1.6e-05 | 9223 | 9116 | 2.66 | 4.68 | 88 | 2.62 |
| 24 | BDF4 | exact | 74 | 73 | 1.5e-05 | 1.58e-05 | 6786 | 6690 | 3.61 | 6.64 | 77 | 3.46 |
| 32 | ARK3 | exact | 91 | 90 | 5.27e-06 | 5.45e-06 | 1462 | 1446 | 7.09 | 14.4 | 89 | 7.25 |
| 32 | ARK3-NI | exact | 91 | 90 | 5.27e-06 | 5.45e-06 | 4767 | 4714 | 2.17 | 3.77 | 89 | 2.22 |
| 32 | SDIRK3 | exact | 82 | 81 | 5.38e-06 | 5.57e-06 | 2.129e+04 | 2.136e+04 | 0.487 | 1.05 | 84 | 0.476 |
| 32 | SSPRK3 | exact | 229 | 228 | 7.09e-07 | 1.9e-05 | 695.9 | 692.8 | 14.9 | 37.9 | 229 | 14.9 |
| 32 | ETDRK4 | exact | 55 | 54 | 5.11e-06 | 5.49e-06 | 1.988e+04 | 1.969e+04 | 0.521 | 0.924 | 57 | 0.506 |
| 32 | EXPRB43 | exact | 32 | 31 | 5.24e-06 | 5.98e-06 | 2.049e+04 | 1.991e+04 | 0.506 | 0.995 | 34 | 0.491 |
| 32 | ROS3P | exact | 127 | 126 | 5.33e-06 | 5.45e-06 | 1.213e+04 | 1.218e+04 | 0.854 | 1.87 | 125 | 0.849 |
| 32 | BDF4 | exact | 96 | 95 | 5.27e-06 | 5.49e-06 | 8160 | 8076 | 1.27 | 2.87 | 99 | 1.23 |
| 40 | ARK3 | exact | 127 | 126 | 1.91e-06 | 1.96e-06 | 2047 | 2031 | 4.33 | 10.4 | 125 | 4.4 |
| 40 | ARK3-NI | exact | 127 | 126 | 1.91e-06 | 1.96e-06 | 6674 | 6621 | 1.33 | 2.71 | 125 | 1.35 |
| 40 | SDIRK3 | exact | 117 | 116 | 1.92e-06 | 1.97e-06 | 2.239e+04 | 2.239e+04 | 0.396 | 0.989 | 120 | 0.387 |
| 40 | SSPRK3 | exact | 229 | 228 | 7.09e-07 | 1.9e-05 | 695.9 | 692.8 | 12.7 | 37.5 | 229 | 12.7 |
| 40 | ETDRK4 | exact | 71 | 70 | 1.88e-06 | 1.99e-06 | 2.151e+04 | 2.123e+04 | 0.412 | 0.86 | 75 | 0.392 |
| 40 | EXPRB43 | exact | 41 | 40 | 1.86e-06 | 2.06e-06 | 1.966e+04 | 1.972e+04 | 0.451 | 1.03 | 44 | 0.437 |
| 40 | ROS3P | exact | 182 | 181 | 1.9e-06 | 1.93e-06 | 1.447e+04 | 1.439e+04 | 0.613 | 1.53 | 179 | 0.589 |
| 40 | BDF4 | exact | 124 | 123 | 1.89e-06 | 1.95e-06 | 1.051e+04 | 1.043e+04 | 0.844 | 2.19 | 128 | 0.83 |
| 48 | ARK3 | exact | 168 | 167 | 8.24e-07 | 8.39e-07 | 2713 | 2697 | 3.12 | 8.38 | 163 | 3.22 |
| 48 | ARK3-NI | exact | 168 | 167 | 8.24e-07 | 8.39e-07 | 8845 | 8792 | 0.958 | 2.19 | 163 | 0.988 |
| 48 | SDIRK3 | exact | 157 | 156 | 8.13e-07 | 8.28e-07 | 2.788e+04 | 2.768e+04 | 0.304 | 0.845 | 159 | 0.298 |
| 48 | SSPRK3 | exact | 229 | 228 | 7.09e-07 | 1.9e-05 | 695.9 | 692.8 | 12.2 | 39.9 | 230 | 12.1 |
| 48 | ETDRK4 | exact | 88 | 87 | 8.05e-07 | 8.42e-07 | 2.595e+04 | 2.572e+04 | 0.327 | 0.753 | 93 | 0.316 |
| 48 | EXPRB43 | exact | 50 | 49 | 8.1e-07 | 8.81e-07 | 1.879e+04 | 1.844e+04 | 0.451 | 1.12 | 53 | 0.429 |
| 48 | ROS3P | exact | 243 | 242 | 8.23e-07 | 8.33e-07 | 1.985e+04 | 1.973e+04 | 0.427 | 1.2 | 238 | 0.44 |
| 48 | BDF4 | exact | 153 | 152 | 8.13e-07 | 8.35e-07 | 1.204e+04 | 1.196e+04 | 0.704 | 2.04 | 157 | 0.687 |
| 64 | ARK3 | exact | 266 | 265 | 2.09e-07 | 2.11e-07 | 4305 | 4289 | 1.97 | 6.11 | 256 | 2.05 |
| 64 | ARK3-NI | exact | 266 | 265 | 2.09e-07 | 2.11e-07 | 1.404e+04 | 1.398e+04 | 0.605 | 1.62 | 256 | 0.629 |
| 64 | SDIRK3 | exact | 249 | 248 | 2.09e-07 | 2.12e-07 | 3.992e+04 | 3.978e+04 | 0.213 | 0.672 | 252 | 0.21 |
| 64 | SSPRK3 | exact | 336 | 335 | 2.09e-07 | 2.1e-07 | 1022 | 1019 | 8.31 | 31 | 352 | 7.93 |
| 64 | ETDRK4 | exact | 124 | 123 | 2.07e-07 | 2.14e-07 | 2.956e+04 | 2.936e+04 | 0.287 | 0.761 | 131 | 0.28 |
| 64 | EXPRB43 | exact | 70 | 69 | 1.99e-07 | 2.11e-07 | 2.022e+04 | 1.995e+04 | 0.42 | 1.21 | 73 | 0.406 |
| 64 | ROS3P | exact | 388 | 387 | 2.09e-07 | 2.11e-07 | 2.821e+04 | 2.822e+04 | 0.301 | 0.959 | 379 | 0.303 |
| 64 | BDF4 | exact | 215 | 214 | 2.08e-07 | 2.12e-07 | 1.618e+04 | 1.664e+04 | 0.525 | 1.72 | 219 | 0.521 |

### Zeldovich combustion front, M = 256
Final time T = 0.5. h_RK3 = 0.008772. File `zeldovich_combustion__zeldovich__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 14.2 | 2.73e-05 | 7.32e-05 | 425.3 | 1190 | 1615 | 75% / 74% **flag** | 230 / 59 | 220 / 59 | 1 | 57 | – | 0.223 | rejected_regime |
| 6 | 0.0833 | 9.5 | 5.74e-06 | 1.55e-05 | 866.6 | 682.7 | 1549 | 50% / 44% **flag** | 156 / 80 | 144 / 80 | 3 | 24.7 | 0.877 | 0.235 | rejected_regime |
| 8 | 0.0625 | 7.12 | 2.26e-05 | 5.66e-05 | 2834 | 583.1 | 3417 | 38% / 17% **flag** | 236 / 182 | 231 / 187 | 0 | 35.2 | 0.856 | 0.537 | ok |
| 12 | 0.0417 | 4.75 | 3.34e-06 | 7.97e-06 | 1271 | 397.8 | 1669 | 25% / 24% **flag** | 122 / 81 | 121 / 90 | 0 | 7.89 | 0.44 | 0.257 | ok |
| 16 | 0.0312 | 3.56 | 8.35e-07 | 2.09e-06 | 1404 | 358 | 1762 | 19% / 20% | 122 / 89 | 125 / 102 | 0 | 5.77 | 0.302 | 0.302 | ok |
| 32 | 0.0156 | 1.78 | 2.86e-08 | 8.25e-08 | 2217 | 299 | 2516 | 9.4% / 12% | 165 / 139 | 184 / 168 | 0 | 3.76 | 0.127 | 0.395 | ok |
| 128 | 0.00391 | 0.445 | 3.08e-11 | 9.75e-11 | 6117 | 264.9 | 6382 | 2.3% / 4.2% | 400 / 376 | 515 / 501 | 0 | 2 | 0.0157 | 1.02 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 26 | 25 | 2.71e-05 | 3.05e-05 | 518.8 | 498.1 | 0.82 | 2.79 | 24 | 0.891 |
| 4 (rung rejected) | ARK3-NI | exact | 26 | 25 | 2.71e-05 | 3.05e-05 | 1837 | 1764 | 0.231 | 0.719 | 24 | 0.252 |
| 4 (rung rejected) | SDIRK3 | exact | 23 | 22 | 2.48e-05 | 2.83e-05 | 4819 | 4705 | 0.0883 | 0.307 | 22 | 0.0904 |
| 4 (rung rejected) | SSPRK3 | exact | 62 | 61 | 8.83e-06 | 0.000138 | 189.8 | 186.7 | 2.24 | 10.4 | 62 | 2.24 |
| 4 (rung rejected) | ETDRK4 | exact | 15 | 14 | 2.09e-05 | 2.78e-05 | 9047 | 8771 | 0.047 | 0.18 | 13 | 0.0506 |
| 4 (rung rejected) | EXPRB43 | exact | 14 | 13 | 2.25e-05 | 3e-05 | 6075 | 5780 | 0.07 | 0.274 | 13 | 0.0736 |
| 4 (rung rejected) | ROS3P | exact | 34 | 33 | 2.52e-05 | 2.75e-05 | 2585 | 2506 | 0.165 | 0.604 | 30 | 0.169 |
| 4 (rung rejected) | BDF4 | exact | 27 | 26 | 2.52e-05 | 2.92e-05 | 1786 | 1726 | 0.238 | 0.864 | 27 | 0.238 |
| 6 (rung rejected) | ARK3 | exact | 44 | 43 | 5.58e-06 | 5.98e-06 | 892.4 | 871.7 | 0.971 | 2.02 | 41 | 1.04 |
| 6 (rung rejected) | ARK3-NI | exact | 44 | 43 | 5.58e-06 | 5.98e-06 | 3160 | 3087 | 0.274 | 0.492 | 41 | 0.295 |
| 6 (rung rejected) | SDIRK3 | exact | 38 | 37 | 5.64e-06 | 6.11e-06 | 7068 | 6960 | 0.123 | 0.222 | 38 | 0.123 |
| 6 (rung rejected) | SSPRK3 | exact | 63 | 62 | 3.47e-06 | 8.83e-06 | 192.9 | 189.8 | 4.49 | 10.2 | 62 | 4.57 |
| 6 (rung rejected) | ETDRK4 | exact | 21 | 20 | 5.19e-06 | 6.34e-06 | 1.087e+04 | 1.049e+04 | 0.0798 | 0.161 | 19 | 0.0856 |
| 6 (rung rejected) | EXPRB43 | exact | 20 | 19 | 5.55e-06 | 6.79e-06 | 6698 | 6638 | 0.129 | 0.272 | 19 | 0.131 |
| 6 (rung rejected) | ROS3P | exact | 57 | 56 | 5.64e-06 | 5.94e-06 | 3903 | 3833 | 0.222 | 0.433 | 51 | 0.249 |
| 6 (rung rejected) | BDF4 | exact | 40 | 39 | 5.46e-06 | 6.02e-06 | 2491 | 2428 | 0.348 | 0.712 | 39 | 0.357 |
| 8 | ARK3 | exact | 28 | 27 | 2.17e-05 | 2.42e-05 | 560.4 | 539.6 | 5.06 | 6.4 | 27 | 5.25 |
| 8 | ARK3-NI | exact | 28 | 27 | 2.17e-05 | 2.42e-05 | 1984 | 1911 | 1.43 | 1.68 | 27 | 1.48 |
| 8 | SDIRK3 | exact | 24 | 23 | 2.19e-05 | 2.48e-05 | 4946 | 4819 | 0.573 | 0.705 | 24 | 0.573 |
| 8 | SSPRK3 | exact | 62 | 61 | 8.83e-06 | 0.000138 | 189.8 | 186.7 | 14.9 | 25.1 | 62 | 14.9 |
| 8 | ETDRK4 | exact | 15 | 14 | 2.09e-05 | 2.78e-05 | 9047 | 8771 | 0.313 | 0.432 | 14 | 0.323 |
| 8 | EXPRB43 | exact | 14 | 13 | 2.25e-05 | 3e-05 | 6075 | 5780 | 0.466 | 0.66 | 14 | 0.466 |
| 8 | ROS3P | exact | 36 | 35 | 2.14e-05 | 2.32e-05 | 2744 | 2663 | 1.03 | 1.38 | 33 | 1.13 |
| 8 | BDF4 | exact | 28 | 27 | 2.19e-05 | 2.52e-05 | 1818 | 1786 | 1.56 | 2.01 | 28 | 1.56 |
| 12 | ARK3 | exact | 53 | 52 | 3.2e-06 | 3.38e-06 | 1079 | 1058 | 1.18 | 1.7 | 51 | 1.22 |
| 12 | ARK3-NI | exact | 53 | 52 | 3.2e-06 | 3.38e-06 | 3822 | 3748 | 0.333 | 0.461 | 51 | 0.346 |
| 12 | SDIRK3 | exact | 46 | 45 | 3.2e-06 | 3.42e-06 | 7622 | 7521 | 0.167 | 0.224 | 47 | 0.165 |
| 12 | SSPRK3 | exact | 64 | 63 | 3.31e-06 | 3.47e-06 | 196 | 192.9 | 6.48 | 12.4 | 67 | 6.19 |
| 12 | ETDRK4 | exact | 24 | 23 | 3e-06 | 3.57e-06 | 1.173e+04 | 1.146e+04 | 0.108 | 0.165 | 22 | 0.113 |
| 12 | EXPRB43 | exact | 23 | 22 | 3.2e-06 | 3.81e-06 | 7230 | 7114 | 0.176 | 0.279 | 23 | 0.176 |
| 12 | ROS3P | exact | 69 | 68 | 3.23e-06 | 3.37e-06 | 4745 | 4678 | 0.268 | 0.386 | 63 | 0.294 |
| 12 | BDF4 | exact | 46 | 45 | 3.15e-06 | 3.43e-06 | 2763 | 2744 | 0.46 | 0.699 | 46 | 0.46 |
| 16 | ARK3 | exact | 83 | 82 | 8.34e-07 | 8.65e-07 | 1702 | 1681 | 0.825 | 1.32 | 80 | 0.856 |
| 16 | ARK3-NI | exact | 83 | 82 | 8.34e-07 | 8.65e-07 | 6027 | 5953 | 0.233 | 0.355 | 80 | 0.242 |
| 16 | SDIRK3 | exact | 73 | 72 | 8.11e-07 | 8.45e-07 | 9513 | 9401 | 0.148 | 0.215 | 73 | 0.148 |
| 16 | SSPRK3 | exact | 102 | 101 | 8.23e-07 | 8.48e-07 | 314.3 | 311.1 | 4.47 | 10.1 | 105 | 4.34 |
| 16 | ETDRK4 | exact | 33 | 32 | 8.23e-07 | 9.32e-07 | 1.355e+04 | 1.327e+04 | 0.104 | 0.172 | 31 | 0.108 |
| 16 | EXPRB43 | exact | 33 | 32 | 7.68e-07 | 8.68e-07 | 8369 | 8412 | 0.168 | 0.296 | 32 | 0.167 |
| 16 | ROS3P | exact | 110 | 109 | 8.2e-07 | 8.42e-07 | 6701 | 6640 | 0.21 | 0.323 | 99 | 0.233 |
| 16 | BDF4 | exact | 65 | 64 | 8.04e-07 | 8.55e-07 | 3832 | 3766 | 0.366 | 0.575 | 64 | 0.373 |
| 32 | ARK3 | exact | 257 | 256 | 2.83e-08 | 2.86e-08 | 5313 | 5292 | 0.417 | 0.64 | 238 | 0.451 |
| 32 | ARK3-NI | exact | 257 | 256 | 2.83e-08 | 2.86e-08 | 1.882e+04 | 1.874e+04 | 0.118 | 0.155 | 238 | 0.127 |
| 32 | SDIRK3 | exact | 224 | 223 | 2.85e-08 | 2.89e-08 | 2.514e+04 | 2.52e+04 | 0.0882 | 0.107 | 216 | 0.0896 |
| 32 | SSPRK3 | exact | 314 | 313 | 2.85e-08 | 2.88e-08 | 973.9 | 970.8 | 2.28 | 4.6 | 307 | 2.33 |
| 32 | ETDRK4 | exact | 76 | 75 | 2.85e-08 | 3.01e-08 | 2.354e+04 | 2.328e+04 | 0.0942 | 0.138 | 67 | 0.104 |
| 32 | EXPRB43 | exact | 76 | 75 | 2.79e-08 | 2.94e-08 | 1.381e+04 | 1.37e+04 | 0.161 | 0.254 | 71 | 0.168 |
| 32 | ROS3P | exact | 341 | 340 | 2.85e-08 | 2.87e-08 | 1.825e+04 | 1.819e+04 | 0.122 | 0.156 | 293 | 0.142 |
| 32 | BDF4 | exact | 151 | 150 | 2.82e-08 | 2.89e-08 | 5922 | 5944 | 0.374 | 0.491 | 144 | 0.374 |
| 128 | ARK3 | exact | 2503 | 2502 | 3.08e-11 | 3.08e-11 | 5.193e+04 | 5.191e+04 | 0.118 | 0.168 | 2269 | 0.13 |
| 128 | ARK3-NI | exact | 2503 | 2502 | 3.08e-11 | 3.08e-11 | 1.8390e+05 | 1.8382e+05 | 0.0333 | 0.0418 | 2269 | 0.0367 |
| 128 | SDIRK3 | exact | 2188 | 2187 | 3.08e-11 | 3.08e-11 | 1.6072e+05 | 1.6065e+05 | 0.0381 | 0.0423 | 2047 | 0.0407 |
| 128 | SSPRK3 | exact | 3066 | 3065 | 3.08e-11 | 3.08e-11 | 9537 | 9533 | 0.641 | 1.35 | 2897 | 0.679 |
| 128 | ETDRK4 | exact | 419 | 418 | 3.05e-11 | 3.08e-11 | 8.319e+04 | 8.301e+04 | 0.0735 | 0.102 | 357 | 0.0854 |
| 128 | EXPRB43 | exact | 419 | 418 | 3.06e-11 | 3.09e-11 | 4.91e+04 | 4.903e+04 | 0.125 | 0.184 | 381 | 0.134 |
| 128 | ROS3P | exact | 3343 | 3342 | 3.08e-11 | 3.08e-11 | 1.3125e+05 | 1.3121e+05 | 0.0466 | 0.0552 | 2786 | 0.0559 |
| 128 | BDF4 | exact | 833 | 832 | 3.08e-11 | 3.09e-11 | 2.811e+04 | 2.808e+04 | 0.218 | 0.262 | 776 | 0.234 |

### Zeldovich combustion front, M = 1024
Final time T = 0.5. h_RK3 = 0.0004757. File `zeldovich_combustion__zeldovich__M1024.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.125 | 263 | 2.71e-05 | 7.29e-05 | 597.6 | 1674 | 2271 | 75% / 74% **flag** | 232 / 59 | 222 / 59 | 1 | 57 | – | 1.1 | rejected_regime |
| 6 | 0.0833 | 175 | 5.71e-06 | 1.54e-05 | 1369 | 1040 | 2410 | 50% / 43% **flag** | 157 / 81 | 145 / 81 | 3 | 25 | 0.878 | 1.51 | rejected_regime |
| 8 | 0.0625 | 131 | 2.21e-05 | 5.48e-05 | 4923 | 921.7 | 5845 | 38% / 16% **flag** | 237 / 183 | 232 / 188 | 0 | 35.4 | 0.856 | 1.75 | ok |
| 12 | 0.0417 | 87.6 | 3.27e-06 | 8.16e-06 | 2189 | 618.1 | 2807 | 25% / 22% **flag** | 122 / 81 | 121 / 90 | 0 | 7.89 | 0.44 | 1.56 | ok |
| 16 | 0.0312 | 65.7 | 8.17e-07 | 2.04e-06 | 2417 | 576.5 | 2993 | 19% / 19% | 123 / 89 | 126 / 102 | 0 | 5.77 | 0.303 | 1.84 | ok |
| 32 | 0.0156 | 32.8 | 2.8e-08 | 8.07e-08 | 3867 | 483.8 | 4351 | 9.4% / 11% | 167 / 141 | 186 / 170 | 0 | 3.83 | 0.127 | 3.03 | ok |
| 128 | 0.00391 | 8.21 | 3.04e-11 | 9.82e-11 | 1.049e+04 | 426.6 | 1.092e+04 | 2.3% / 3.9% | 400 / 376 | 515 / 501 | 0 | 2 | 0.0157 | 10.2 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 (rung rejected) | ARK3 | exact | 27 | 26 | 2.43e-05 | 2.72e-05 | 854.9 | 822 | 0.699 | 8.1 | 24 | 0.79 |
| 4 (rung rejected) | ARK3-NI | exact | 27 | 26 | 2.43e-05 | 2.72e-05 | 3106 | 2987 | 0.192 | 2.19 | 24 | 0.217 |
| 4 (rung rejected) | SDIRK3 | exact | 23 | 22 | 2.48e-05 | 2.82e-05 | 5917 | 5755 | 0.101 | 1.05 | 22 | 0.104 |
| 4 (rung rejected) | SSPRK3 | exact | 1054 | 1053 | 1.32e-06 | 0.000135 | 3296 | 3293 | 0.181 | 3.37 | 1054 | 0.181 |
| 4 (rung rejected) | ETDRK4 | exact | 15 | 14 | 2.09e-05 | 2.79e-05 | 1.341e+04 | 1.294e+04 | 0.0446 | 0.565 | 14 | 0.0462 |
| 4 (rung rejected) | EXPRB43 | exact | 14 | 13 | 2.25e-05 | 3e-05 | 9530 | 9208 | 0.0627 | 0.857 | 13 | 0.0649 |
| 4 (rung rejected) | ROS3P | exact | 34 | 33 | 2.53e-05 | 2.76e-05 | 3233 | 3135 | 0.185 | 2.02 | 30 | 0.191 |
| 4 (rung rejected) | BDF4 | exact | 27 | 26 | 2.51e-05 | 2.9e-05 | 2259 | 2179 | 0.265 | 3.21 | 27 | 0.265 |
| 6 (rung rejected) | ARK3 | exact | 44 | 43 | 5.61e-06 | 6.01e-06 | 1414 | 1381 | 0.969 | 7.28 | 41 | 1.04 |
| 6 (rung rejected) | ARK3-NI | exact | 44 | 43 | 5.61e-06 | 6.01e-06 | 5138 | 5018 | 0.267 | 1.94 | 41 | 0.287 |
| 6 (rung rejected) | SDIRK3 | exact | 38 | 37 | 5.64e-06 | 6.1e-06 | 8536 | 8419 | 0.16 | 1.03 | 38 | 0.16 |
| 6 (rung rejected) | SSPRK3 | exact | 1054 | 1053 | 1.32e-06 | 0.000135 | 3296 | 3293 | 0.416 | 4.61 | 1054 | 0.416 |
| 6 (rung rejected) | ETDRK4 | exact | 21 | 20 | 5.2e-06 | 6.35e-06 | 1.509e+04 | 1.475e+04 | 0.0907 | 0.7 | 19 | 0.0949 |
| 6 (rung rejected) | EXPRB43 | exact | 20 | 19 | 5.55e-06 | 6.79e-06 | 1.076e+04 | 1.033e+04 | 0.127 | 1.04 | 19 | 0.133 |
| 6 (rung rejected) | ROS3P | exact | 57 | 56 | 5.66e-06 | 5.96e-06 | 4967 | 4878 | 0.276 | 1.87 | 51 | 0.309 |
| 6 (rung rejected) | BDF4 | exact | 40 | 39 | 5.42e-06 | 5.98e-06 | 3189 | 3108 | 0.429 | 3.08 | 39 | 0.441 |
| 8 | ARK3 | exact | 28 | 27 | 2.18e-05 | 2.43e-05 | 887.8 | 854.9 | 5.55 | 12.7 | 27 | 5.76 |
| 8 | ARK3-NI | exact | 28 | 27 | 2.18e-05 | 2.43e-05 | 3226 | 3106 | 1.53 | 3.36 | 27 | 1.58 |
| 8 | SDIRK3 | exact | 24 | 23 | 2.19e-05 | 2.48e-05 | 6072 | 5917 | 0.811 | 1.63 | 25 | 0.806 |
| 8 | SSPRK3 | exact | 1054 | 1053 | 1.32e-06 | 0.000135 | 3296 | 3293 | 1.49 | 5.34 | 1054 | 1.49 |
| 8 | ETDRK4 | exact | 15 | 14 | 2.09e-05 | 2.79e-05 | 1.341e+04 | 1.294e+04 | 0.367 | 0.897 | 14 | 0.38 |
| 8 | EXPRB43 | exact | 15 | 14 | 1.72e-05 | 2.25e-05 | 9970 | 9530 | 0.494 | 1.3 | 14 | 0.517 |
| 8 | ROS3P | exact | 36 | 35 | 2.15e-05 | 2.33e-05 | 3433 | 3332 | 1.43 | 3.05 | 33 | 1.57 |
| 8 | BDF4 | exact | 28 | 27 | 2.18e-05 | 2.51e-05 | 2306 | 2259 | 2.13 | 4.99 | 28 | 2.13 |
| 12 | ARK3 | exact | 53 | 52 | 3.21e-06 | 3.4e-06 | 1710 | 1677 | 1.28 | 6.27 | 51 | 1.33 |
| 12 | ARK3-NI | exact | 53 | 52 | 3.21e-06 | 3.4e-06 | 6213 | 6093 | 0.352 | 1.69 | 51 | 0.366 |
| 12 | SDIRK3 | exact | 46 | 45 | 3.2e-06 | 3.42e-06 | 9417 | 9228 | 0.232 | 0.967 | 47 | 0.23 |
| 12 | SSPRK3 | exact | 1054 | 1053 | 1.32e-06 | 0.000135 | 3296 | 3293 | 0.664 | 4.77 | 1054 | 0.664 |
| 12 | ETDRK4 | exact | 24 | 23 | 3.01e-06 | 3.58e-06 | 1.598e+04 | 1.56e+04 | 0.137 | 0.689 | 22 | 0.142 |
| 12 | EXPRB43 | exact | 23 | 22 | 3.2e-06 | 3.81e-06 | 1.156e+04 | 1.13e+04 | 0.189 | 0.999 | 23 | 0.189 |
| 12 | ROS3P | exact | 69 | 68 | 3.24e-06 | 3.38e-06 | 6035 | 5955 | 0.363 | 1.6 | 63 | 0.398 |
| 12 | BDF4 | exact | 46 | 45 | 3.13e-06 | 3.41e-06 | 3560 | 3538 | 0.615 | 2.87 | 46 | 0.615 |
| 16 | ARK3 | exact | 84 | 83 | 8.09e-07 | 8.39e-07 | 2729 | 2696 | 0.886 | 5.29 | 81 | 0.919 |
| 16 | ARK3-NI | exact | 84 | 83 | 8.09e-07 | 8.39e-07 | 9917 | 9797 | 0.244 | 1.29 | 81 | 0.253 |
| 16 | SDIRK3 | exact | 73 | 72 | 8.11e-07 | 8.45e-07 | 1.18e+04 | 1.165e+04 | 0.205 | 0.929 | 74 | 0.202 |
| 16 | SSPRK3 | exact | 1055 | 1054 | 7.98e-08 | 1.32e-06 | 3299 | 3296 | 0.733 | 5.08 | 1055 | 0.733 |
| 16 | ETDRK4 | exact | 34 | 33 | 7.31e-07 | 8.25e-07 | 1.999e+04 | 1.969e+04 | 0.121 | 0.67 | 31 | 0.127 |
| 16 | EXPRB43 | exact | 33 | 32 | 7.68e-07 | 8.68e-07 | 1.342e+04 | 1.317e+04 | 0.18 | 1.04 | 32 | 0.184 |
| 16 | ROS3P | exact | 111 | 110 | 8.02e-07 | 8.23e-07 | 8775 | 8695 | 0.275 | 1.32 | 100 | 0.306 |
| 16 | BDF4 | exact | 65 | 64 | 7.98e-07 | 8.49e-07 | 4964 | 4888 | 0.487 | 2.4 | 65 | 0.487 |
| 32 | ARK3 | exact | 259 | 258 | 2.78e-08 | 2.81e-08 | 8483 | 8451 | 0.456 | 2.92 | 242 | 0.488 |
| 32 | ARK3-NI | exact | 259 | 258 | 2.78e-08 | 2.81e-08 | 3.083e+04 | 3.071e+04 | 0.125 | 0.704 | 242 | 0.134 |
| 32 | SDIRK3 | exact | 226 | 225 | 2.77e-08 | 2.81e-08 | 3.181e+04 | 3.182e+04 | 0.122 | 0.575 | 218 | 0.123 |
| 32 | SSPRK3 | exact | 1056 | 1055 | 7.6e-10 | 7.98e-08 | 3302 | 3299 | 1.17 | 9.11 | 1056 | 1.17 |
| 32 | ETDRK4 | exact | 77 | 76 | 2.71e-08 | 2.86e-08 | 3.2e+04 | 3.168e+04 | 0.121 | 0.7 | 68 | 0.127 |
| 32 | EXPRB43 | exact | 76 | 75 | 2.79e-08 | 2.94e-08 | 2.213e+04 | 2.203e+04 | 0.175 | 1.06 | 71 | 0.179 |
| 32 | ROS3P | exact | 344 | 343 | 2.79e-08 | 2.81e-08 | 2.442e+04 | 2.435e+04 | 0.158 | 0.787 | 295 | 0.185 |
| 32 | BDF4 | exact | 151 | 150 | 2.8e-08 | 2.87e-08 | 8232 | 8234 | 0.47 | 2.45 | 144 | 0.475 |
| 128 | ARK3 | exact | 2519 | 2518 | 3.04e-11 | 3.04e-11 | 8.28e+04 | 8.276e+04 | 0.127 | 1.03 | 2280 | 0.14 |
| 128 | ARK3-NI | exact | 2519 | 2518 | 3.04e-11 | 3.04e-11 | 3.0084e+05 | 3.0073e+05 | 0.0349 | 0.249 | 2280 | 0.0385 |
| 128 | SDIRK3 | exact | 2196 | 2195 | 3.04e-11 | 3.04e-11 | 2.1342e+05 | 2.1333e+05 | 0.0492 | 0.287 | 2048 | 0.0527 |
| 128 | SSPRK3 | exact | 3081 | 3080 | 3.04e-11 | 3.04e-11 | 9640 | 9637 | 1.09 | 10.6 | 2897 | 1.16 |
| 128 | ETDRK4 | exact | 421 | 420 | 3.01e-11 | 3.04e-11 | 1.0997e+05 | 1.0975e+05 | 0.0954 | 0.699 | 357 | 0.105 |
| 128 | EXPRB43 | exact | 420 | 419 | 3.03e-11 | 3.06e-11 | 7.477e+04 | 7.456e+04 | 0.14 | 1.07 | 380 | 0.148 |
| 128 | ROS3P | exact | 3363 | 3362 | 3.04e-11 | 3.04e-11 | 1.8545e+05 | 1.8539e+05 | 0.0566 | 0.348 | 2791 | 0.0682 |
| 128 | BDF4 | exact | 834 | 833 | 3.04e-11 | 3.05e-11 | 3.963e+04 | 3.958e+04 | 0.265 | 1.72 | 771 | 0.286 |

### Zeldovich combustion front, stiff reaction r = 40, M = 256
Final time T = 0.5. h_RK3 = 0.007812. File `zeldovich_stiff_reaction_control__zeldovich__r_40__M256.json`.

**HERM rungs**

| Nt | Δt | Δt/h_RK3 | err L2 | err Linf | cost f-eq (no start) | start f-eq | total f-eq | start share: steps / cost | f count (all / after start) | E⁻¹ actions (all / after start) | fallbacks | passes/step | q | wall s | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.0312 | 4 | 2.31e-05 | 7.8e-05 | 7052 | 603 | 7655 | 19% / 7.9% | 510 / 452 | 513 / 465 | 0 | 33.7 | 0.83 | 1.17 | ok |
| 20 | 0.025 | 3.2 | 8.03e-06 | 2.65e-05 | 3280 | 558.2 | 3838 | 15% / 15% | 258 / 209 | 265 / 226 | 0 | 11.2 | 0.548 | 0.591 | ok |
| 24 | 0.0208 | 2.67 | 3.32e-06 | 1.12e-05 | 2869 | 407.8 | 3277 | 12% / 12% | 225 / 182 | 236 / 203 | 0 | 7.62 | 0.425 | 0.51 | ok |
| 32 | 0.0156 | 2 | 8.18e-07 | 2.78e-06 | 2964 | 377.9 | 3342 | 9.4% / 11% | 224 / 187 | 243 / 216 | 0 | 5.41 | 0.279 | 0.524 | ok |
| 48 | 0.0104 | 1.33 | 9.59e-08 | 3.39e-07 | 3606 | 299 | 3905 | 6.2% / 7.7% | 252 / 226 | 287 / 271 | 0 | 4 | 0.166 | 0.612 | ok |

**Equal error, exact pairs** (comparator step counts N* meets the HERM error, N*−1 misses; costs in f-eq without the start; ratio = HERM / comparator)

| HERM Nt | comparator | outcome (L2) | N* | N*−1 | comp err L2 at N* | at N*−1 | comp cost at N* | at N*−1 | cost ratio | wall ratio | Linf N* | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | ARK3 | exact | 54 | 53 | 2.29e-05 | 2.42e-05 | 1100 | 1079 | 6.41 | 7.59 | 52 | 6.66 |
| 16 | ARK3-NI | exact | 54 | 53 | 2.29e-05 | 2.42e-05 | 3895 | 3822 | 1.81 | 2.04 | 52 | 1.88 |
| 16 | SDIRK3 | exact | 55 | 54 | 2.21e-05 | 2.34e-05 | 1.056e+04 | 1.037e+04 | 0.668 | 0.773 | 53 | 0.693 |
| 16 | SSPRK3 | exact | 74 | 73 | 2.26e-05 | 2.36e-05 | 227.1 | 224 | 31 | 54 | 75 | 30.6 |
| 16 | ETDRK4 | exact | 29 | 28 | 2.01e-05 | 2.32e-05 | 1.591e+04 | 1.595e+04 | 0.443 | 0.561 | 26 | 0.452 |
| 16 | EXPRB43 | exact | 28 | 27 | 2.25e-05 | 2.59e-05 | 1.046e+04 | 1.021e+04 | 0.674 | 0.885 | 27 | 0.691 |
| 16 | ROS3P | exact | 74 | 73 | 2.29e-05 | 2.39e-05 | 5718 | 5640 | 1.23 | 1.49 | 67 | 1.36 |
| 16 | BDF4 | exact | 59 | 58 | 2.27e-05 | 2.43e-05 | 3921 | 3844 | 1.8 | 2.24 | 57 | 1.81 |
| 20 | ARK3 | exact | 77 | 76 | 8.01e-06 | 8.33e-06 | 1577 | 1557 | 2.08 | 3.02 | 76 | 2.11 |
| 20 | ARK3-NI | exact | 77 | 76 | 8.01e-06 | 8.33e-06 | 5586 | 5512 | 0.587 | 0.732 | 76 | 0.595 |
| 20 | SDIRK3 | exact | 78 | 77 | 7.76e-06 | 8.07e-06 | 1.476e+04 | 1.456e+04 | 0.222 | 0.283 | 77 | 0.225 |
| 20 | SSPRK3 | exact | 106 | 105 | 7.83e-06 | 8.05e-06 | 326.7 | 323.6 | 10 | 15.6 | 107 | 9.95 |
| 20 | ETDRK4 | exact | 37 | 36 | 7.57e-06 | 8.45e-06 | 1.874e+04 | 1.844e+04 | 0.175 | 0.238 | 33 | 0.187 |
| 20 | EXPRB43 | exact | 37 | 36 | 7.57e-06 | 8.43e-06 | 1.102e+04 | 1.11e+04 | 0.298 | 0.43 | 36 | 0.296 |
| 20 | ROS3P | exact | 106 | 105 | 8e-06 | 8.23e-06 | 7318 | 7248 | 0.448 | 0.582 | 97 | 0.49 |
| 20 | BDF4 | exact | 77 | 76 | 8.01e-06 | 8.44e-06 | 4970 | 4936 | 0.66 | 0.885 | 75 | 0.667 |
| 24 | ARK3 | exact | 104 | 103 | 3.28e-06 | 3.38e-06 | 2138 | 2117 | 1.34 | 1.63 | 101 | 1.38 |
| 24 | ARK3-NI | exact | 104 | 103 | 3.28e-06 | 3.38e-06 | 7570 | 7497 | 0.379 | 0.476 | 101 | 0.39 |
| 24 | SDIRK3 | exact | 104 | 103 | 3.28e-06 | 3.37e-06 | 1.518e+04 | 1.508e+04 | 0.189 | 0.235 | 102 | 0.191 |
| 24 | SSPRK3 | exact | 142 | 141 | 3.29e-06 | 3.36e-06 | 438.7 | 435.6 | 6.54 | 13 | 143 | 6.49 |
| 24 | ETDRK4 | exact | 46 | 45 | 3.17e-06 | 3.46e-06 | 2.027e+04 | 2.003e+04 | 0.142 | 0.2 | 41 | 0.153 |
| 24 | EXPRB43 | exact | 46 | 45 | 3.22e-06 | 3.51e-06 | 1.291e+04 | 1.281e+04 | 0.222 | 0.327 | 44 | 0.227 |
| 24 | ROS3P | exact | 143 | 142 | 3.32e-06 | 3.39e-06 | 9912 | 9832 | 0.289 | 0.38 | 130 | 0.319 |
| 24 | BDF4 | exact | 97 | 96 | 3.23e-06 | 3.36e-06 | 6089 | 6045 | 0.471 | 0.616 | 93 | 0.495 |
| 32 | ARK3 | exact | 166 | 165 | 8.18e-07 | 8.33e-07 | 3424 | 3404 | 0.866 | 1.27 | 161 | 0.893 |
| 32 | ARK3-NI | exact | 166 | 165 | 8.18e-07 | 8.33e-07 | 1.213e+04 | 1.205e+04 | 0.244 | 0.31 | 161 | 0.252 |
| 32 | SDIRK3 | exact | 166 | 165 | 8.06e-07 | 8.21e-07 | 2.069e+04 | 2.056e+04 | 0.143 | 0.175 | 162 | 0.144 |
| 32 | SSPRK3 | exact | 227 | 226 | 8.13e-07 | 8.24e-07 | 703.2 | 700.1 | 4.22 | 6.22 | 226 | 4.23 |
| 32 | ETDRK4 | exact | 65 | 64 | 8.01e-07 | 8.52e-07 | 2.621e+04 | 2.587e+04 | 0.113 | 0.161 | 58 | 0.125 |
| 32 | EXPRB43 | exact | 66 | 65 | 7.75e-07 | 8.24e-07 | 1.552e+04 | 1.534e+04 | 0.191 | 0.285 | 63 | 0.198 |
| 32 | ROS3P | exact | 230 | 229 | 8.14e-07 | 8.24e-07 | 1.408e+04 | 1.402e+04 | 0.211 | 0.269 | 207 | 0.234 |
| 32 | BDF4 | exact | 138 | 137 | 7.99e-07 | 8.22e-07 | 8322 | 8271 | 0.356 | 0.462 | 132 | 0.373 |
| 48 | ARK3 | exact | 341 | 340 | 9.56e-08 | 9.64e-08 | 7056 | 7036 | 0.511 | 0.729 | 329 | 0.53 |
| 48 | ARK3-NI | exact | 341 | 340 | 9.56e-08 | 9.64e-08 | 2.499e+04 | 2.492e+04 | 0.144 | 0.179 | 329 | 0.15 |
| 48 | SDIRK3 | exact | 338 | 337 | 9.55e-08 | 9.64e-08 | 3.955e+04 | 3.943e+04 | 0.0912 | 0.106 | 327 | 0.0943 |
| 48 | SSPRK3 | exact | 465 | 464 | 9.54e-08 | 9.61e-08 | 1444 | 1441 | 2.5 | 4.81 | 457 | 2.54 |
| 48 | ETDRK4 | exact | 111 | 110 | 9.52e-08 | 9.87e-08 | 3.547e+04 | 3.527e+04 | 0.102 | 0.147 | 100 | 0.109 |
| 48 | EXPRB43 | exact | 112 | 111 | 9.52e-08 | 9.87e-08 | 2.133e+04 | 2.119e+04 | 0.169 | 0.256 | 106 | 0.178 |
| 48 | ROS3P | exact | 473 | 472 | 9.54e-08 | 9.6e-08 | 2.533e+04 | 2.528e+04 | 0.142 | 0.172 | 420 | 0.16 |
| 48 | BDF4 | exact | 236 | 235 | 9.45e-08 | 9.61e-08 | 1.041e+04 | 1.04e+04 | 0.346 | 0.434 | 223 | 0.354 |


## (a) Ranking: HERM's best cells at equal error (lowest cost ratio)

Population: HERM rungs with status ok (stable, not rejected), comparator pairs with an exact search outcome in the L2 norm. Ratio = HERM cost (f-eq, start excluded) / comparator cost at N* (f-eq, start excluded). Ladder-floor pairs are left out because they give only a bound. Each row is one (case, M, HERM rung, comparator).

### (a1) Top 40 over all comparators

| rank | case | M | HERM Nt | Δt | Δt/h_RK3 | HERM err L2 | comparator | N* | comparator limited by | start flag | cost ratio | with-start cost ratio | wall ratio | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 4 | 0.075 | 4.36e+04 | 8.37e-05 | SSPRK3 | 204727 | stability (N* < 2× explicit limit) | yes | 0.000124 | 0.000943 | 0.00504 | 0.000124 |
| 2 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 4 | 0.075 | 3.68e+04 | 0.00149 | SSPRK3 | 147372 | stability (N* < 2× explicit limit) | yes | 0.000138 | 0.00149 | 0.00203 | 0.000138 |
| 3 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 4 | 0.025 | 1.82e+04 | 1.28e-05 | SSPRK3 | 74930 | stability (N* < 2× explicit limit) | yes | 0.000231 | 0.00171 | 0.0379 | 0.000231 |
| 4 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 4 | 0.075 | 1.56e+04 | 0.00016 | SSPRK3 | 79810 | stability (N* < 2× explicit limit) | yes | 0.000287 | 0.00307 | 0.0392 | 0.000287 |
| 5 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 4 | 0.075 | 1.09e+04 | 8.37e-05 | SSPRK3 | 50729 | stability (N* < 2× explicit limit) | yes | 0.000452 | 0.00349 | 0.028 | 0.000452 |
| 6 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 4 | 0.075 | 9e+03 | 0.00149 | SSPRK3 | 36046 | stability (N* < 2× explicit limit) | yes | 0.000486 | 0.00541 | 0.00896 | 0.000486 |
| 7 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 8 | 0.0375 | 2.18e+04 | 8.65e-06 | SSPRK3 | 204736 | stability (N* < 2× explicit limit) | yes | 0.000573 | 0.00139 | 0.00693 | 0.000573 |
| 8 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 8 | 0.0375 | 1.84e+04 | 5.52e-05 | SSPRK3 | 147415 | stability (N* < 2× explicit limit) | yes | 0.000769 | 0.00193 | 0.00323 | 0.000769 |
| 9 | Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 4 | 0.025 | 4.36e+03 | 1.28e-05 | SSPRK3 | 18136 | stability (N* < 2× explicit limit) | yes | 0.000977 | 0.00735 | 0.174 | 0.000977 |
| 10 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 4 | 0.075 | 4.03e+03 | 0.00016 | SSPRK3 | 19625 | stability (N* < 2× explicit limit) | yes | 0.00103 | 0.00851 | 0.0186 | 0.00103 |
| 11 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 8 | 0.0125 | 9.12e+03 | 6.46e-07 | SSPRK3 | 75355 | stability (N* < 2× explicit limit) | yes | 0.00107 | 0.00248 | 0.0453 | 0.00107 |
| 12 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 8 | 0.0375 | 7.8e+03 | 1.14e-05 | SSPRK3 | 79848 | stability (N* < 2× explicit limit) | yes | 0.00131 | 0.00321 | 0.0428 | 0.00131 |
| 13 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 16 | 0.0187 | 1.09e+04 | 5.97e-07 | SSPRK3 | 204808 | stability (N* < 2× explicit limit) | no | 0.00147 | 0.00222 | 0.0106 | 0.00147 |
| 14 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 4 | 0.075 | 2.71e+03 | 8.37e-05 | SSPRK3 | 12465 | stability (N* < 2× explicit limit) | yes | 0.00163 | 0.0128 | 0.0251 | 0.00163 |
| 15 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 16 | 0.0187 | 9.21e+03 | 2.86e-05 | SSPRK3 | 147413 | stability (N* < 2× explicit limit) | no | 0.0018 | 0.00271 | 0.0043 | 0.0018 |
| 16 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 8 | 0.0375 | 5.44e+03 | 8.65e-06 | SSPRK3 | 50760 | stability (N* < 2× explicit limit) | yes | 0.00206 | 0.00498 | 0.0387 | 0.00206 |
| 17 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 16 | 0.00625 | 4.56e+03 | 1.09e-07 | SSPRK3 | 75355 | stability (N* < 2× explicit limit) | no | 0.00227 | 0.00364 | 0.0694 | 0.00227 |
| 18 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 8 | 0.0375 | 4.5e+03 | 5.54e-05 | SSPRK3 | 36096 | stability (N* < 2× explicit limit) | yes | 0.00268 | 0.00687 | 0.013 | 0.00268 |
| 19 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | 4 | 0.075 | – | 0.00149 | ARK3 | 983 | stability (N*−1 unstable) | yes | 0.00295 | 0.0299 | 0.136 | 0.00295 |
| 20 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 32 | 0.00937 | 5.45e+03 | 2.88e-08 | SSPRK3 | 204882 | stability (N* < 2× explicit limit) | no | 0.00326 | 0.00401 | 0.0213 | 0.00326 |
| 21 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 16 | 0.0187 | 3.9e+03 | 6.46e-07 | SSPRK3 | 79898 | stability (N* < 2× explicit limit) | no | 0.00335 | 0.00511 | 0.0696 | 0.00335 |
| 22 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 32 | 0.00937 | 4.6e+03 | 1.3e-06 | SSPRK3 | 147515 | stability (N* < 2× explicit limit) | no | 0.00348 | 0.00433 | 0.00694 | 0.00348 |
| 23 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 4 | 0.075 | 890 | 0.00016 | SSPRK3 | 4741 | stability (N* < 2× explicit limit) | yes | 0.0037 | 0.0312 | 0.0732 | 0.0037 |
| 24 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 4 | 0.075 | 9e+03 | 0.00149 | ETDRK4 | 9 | accuracy | yes | 0.00391 | 0.0366 | 0.0487 | 0.00391 |
| 25 | Hot spot spreading by nonlinear conduction, n = 1 | 512 | 4 | 0.025 | 1e+03 | 1.28e-05 | SSPRK3 | 4246 | stability (N* < 2× explicit limit) | yes | 0.00394 | 0.0301 | 0.083 | 0.00394 |
| 26 | Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 8 | 0.0125 | 2.18e+03 | 6.46e-07 | SSPRK3 | 18207 | stability (N* < 2× explicit limit) | yes | 0.00452 | 0.0106 | 0.224 | 0.00452 |
| 27 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 32 | 0.00313 | 2.28e+03 | 1.53e-08 | SSPRK3 | 75411 | stability (N* < 2× explicit limit) | no | 0.0046 | 0.00595 | 0.116 | 0.0046 |
| 28 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 8 | 0.0375 | 2.02e+03 | 1.14e-05 | SSPRK3 | 19638 | stability (N* < 2× explicit limit) | yes | 0.00462 | 0.0116 | 0.026 | 0.00462 |
| 29 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 4 | 0.075 | 3.68e+04 | 0.00149 | ETDRK4 | 9 | accuracy | yes | 0.00464 | 0.0423 | 0.059 | 0.00464 |
| 30 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 16 | 0.0187 | 2.72e+03 | 5.97e-07 | SSPRK3 | 50806 | stability (N* < 2× explicit limit) | no | 0.00526 | 0.008 | 0.0608 | 0.00526 |
| 31 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 64 | 0.00469 | 2.72e+03 | 1.14e-09 | SSPRK3 | 204958 | stability (N* < 2× explicit limit) | no | 0.00558 | 0.00633 | 0.0331 | 0.00558 |
| 32 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 4 | 0.075 | 675 | 8.38e-05 | SSPRK3 | 3007 | stability (N* < 2× explicit limit) | yes | 0.00583 | 0.0467 | 0.0853 | 0.00583 |
| 33 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 4 | 0.075 | – | 0.00149 | ETDRK4 | 9 | accuracy | yes | 0.00597 | 0.0521 | 0.334 | 0.00597 |
| 34 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 4 | 0.075 | – | 0.00149 | ARK3 | 471 | stability (N*−1 unstable) | yes | 0.00621 | 0.0644 | 0.419 | 0.00621 |
| 35 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 16 | 0.0187 | 2.25e+03 | 2.85e-05 | SSPRK3 | 36098 | stability (N* < 2× explicit limit) | no | 0.00627 | 0.00953 | 0.0169 | 0.00627 |
| 36 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 64 | 0.0156 | 3.3e+03 | 1.77e-09 | SSPRK3 | 211874 | stability (N* < 2× explicit limit) | no | 0.00647 | 0.00686 | 0.0213 | 0.00647 |
| 37 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 128 | 0.00781 | 1.65e+03 | 1.23e-10 | SSPRK3 | 211933 | stability (N* < 2× explicit limit) | no | 0.00718 | 0.00751 | 0.0356 | 0.00718 |
| 38 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 4 | 0.075 | 9e+03 | 0.00149 | EXPRB43 | 8 | accuracy | yes | 0.00718 | 0.0634 | 0.0845 | 0.00718 |
| 39 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 8 | 0.0375 | 1.36e+03 | 8.65e-06 | SSPRK3 | 12482 | stability (N* < 2× explicit limit) | yes | 0.00727 | 0.018 | 0.0334 | 0.00728 |
| 40 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 64 | 0.00469 | 2.3e+03 | 3.03e-08 | SSPRK3 | 147599 | stability (N* < 2× explicit limit) | no | 0.0073 | 0.00815 | 0.0132 | 0.0073 |

### (a1b) Top 30 with the start put back, on rungs where the start covers less than 25 % of the steps

Same pairs, ranked by the with-start cost ratio (HERM cost with start / comparator cost with start), HERM rungs without the start flag only. This removes the advantage the start exclusion gives HERM on its coarsest rungs (insight 1).

| rank | case | M | HERM Nt | Δt | Δt/h_RK3 | HERM err L2 | comparator | N* | comparator limited by | start flag | cost ratio | with-start cost ratio | wall ratio | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 16 | 0.0187 | 1.09e+04 | 5.97e-07 | SSPRK3 | 204808 | stability (N* < 2× explicit limit) | no | 0.00147 | 0.00222 | 0.0106 | 0.00147 |
| 2 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 16 | 0.0187 | 9.21e+03 | 2.86e-05 | SSPRK3 | 147413 | stability (N* < 2× explicit limit) | no | 0.0018 | 0.00271 | 0.0043 | 0.0018 |
| 3 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 16 | 0.00625 | 4.56e+03 | 1.09e-07 | SSPRK3 | 75355 | stability (N* < 2× explicit limit) | no | 0.00227 | 0.00364 | 0.0694 | 0.00227 |
| 4 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 32 | 0.00937 | 5.45e+03 | 2.88e-08 | SSPRK3 | 204882 | stability (N* < 2× explicit limit) | no | 0.00326 | 0.00401 | 0.0213 | 0.00326 |
| 5 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 32 | 0.00937 | 4.6e+03 | 1.3e-06 | SSPRK3 | 147515 | stability (N* < 2× explicit limit) | no | 0.00348 | 0.00433 | 0.00694 | 0.00348 |
| 6 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 16 | 0.0187 | 3.9e+03 | 6.46e-07 | SSPRK3 | 79898 | stability (N* < 2× explicit limit) | no | 0.00335 | 0.00511 | 0.0696 | 0.00335 |
| 7 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 32 | 0.00313 | 2.28e+03 | 1.53e-08 | SSPRK3 | 75411 | stability (N* < 2× explicit limit) | no | 0.0046 | 0.00595 | 0.116 | 0.0046 |
| 8 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 64 | 0.00469 | 2.72e+03 | 1.14e-09 | SSPRK3 | 204958 | stability (N* < 2× explicit limit) | no | 0.00558 | 0.00633 | 0.0331 | 0.00558 |
| 9 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 64 | 0.0156 | 3.3e+03 | 1.77e-09 | SSPRK3 | 211874 | stability (N* < 2× explicit limit) | no | 0.00647 | 0.00686 | 0.0213 | 0.00647 |
| 10 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 128 | 0.00781 | 1.65e+03 | 1.23e-10 | SSPRK3 | 211933 | stability (N* < 2× explicit limit) | no | 0.00718 | 0.00751 | 0.0356 | 0.00718 |
| 11 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 16 | 0.0187 | 2.72e+03 | 5.97e-07 | SSPRK3 | 50806 | stability (N* < 2× explicit limit) | no | 0.00526 | 0.008 | 0.0608 | 0.00526 |
| 12 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 64 | 0.00469 | 2.3e+03 | 3.03e-08 | SSPRK3 | 147599 | stability (N* < 2× explicit limit) | no | 0.0073 | 0.00815 | 0.0132 | 0.0073 |
| 13 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 32 | 0.00937 | 1.95e+03 | 2.95e-08 | SSPRK3 | 79941 | stability (N* < 2× explicit limit) | no | 0.00742 | 0.00917 | 0.122 | 0.00742 |
| 14 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 32 | 0.0312 | 6.61e+03 | 2.26e-08 | SSPRK3 | 211765 | stability (N* < 2× explicit limit) | no | 0.00874 | 0.0093 | 0.0196 | 0.00873 |
| 15 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 16 | 0.0187 | 2.25e+03 | 2.85e-05 | SSPRK3 | 36098 | stability (N* < 2× explicit limit) | no | 0.00627 | 0.00953 | 0.0169 | 0.00627 |
| 16 | Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 64 | 0.00156 | 1.14e+03 | 1.58e-09 | SSPRK3 | 75425 | stability (N* < 2× explicit limit) | no | 0.00914 | 0.0105 | 0.216 | 0.00914 |
| 17 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 128 | 0.00234 | 1.36e+03 | 4.19e-11 | SSPRK3 | 205072 | stability (N* < 2× explicit limit) | no | 0.00993 | 0.0107 | 0.0653 | 0.00993 |
| 18 | Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 256 | 0.00391 | 826 | 2.69e-10 | SSPRK3 | 211887 | stability (N* < 2× explicit limit) | no | 0.0106 | 0.0109 | 0.0637 | 0.0106 |
| 19 | Viscous Burgers, decaying sine wave | 256 | 256 | 0.00391 | 1.69 | 8.73e-10 | BDF4 | 18783 | accuracy | no | 0.0118 | 0.012 | 0.0148 | 0.0312 |
| 20 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 32 | 0.00937 | 1.36e+03 | 2.88e-08 | SSPRK3 | 50828 | stability (N* < 2× explicit limit) | no | 0.0117 | 0.0144 | 0.102 | 0.0117 |
| 21 | Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 16 | 0.0625 | 1.99e+03 | 2.91e-07 | SSPRK3 | 36761 | stability (N* < 2× explicit limit) | no | 0.0109 | 0.0145 | 0.0411 | 0.0109 |
| 22 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 32 | 0.00937 | 1.13e+03 | 1.3e-06 | SSPRK3 | 36099 | stability (N* < 2× explicit limit) | no | 0.0121 | 0.0151 | 0.0271 | 0.0121 |
| 23 | Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 16 | 0.00625 | 1.09e+03 | 1.09e-07 | SSPRK3 | 18208 | stability (N* < 2× explicit limit) | no | 0.00962 | 0.0155 | 0.335 | 0.00962 |
| 24 | Viscous Burgers, decaying sine wave | 256 | 128 | 0.00781 | 3.38 | 1.39e-09 | BDF4 | 11811 | accuracy | no | 0.0151 | 0.0157 | 0.0193 | 0.0437 |
| 25 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 128 | 0.00234 | 1.15e+03 | 8.54e-10 | SSPRK3 | 147608 | stability (N* < 2× explicit limit) | no | 0.0149 | 0.0157 | 0.0256 | 0.0149 |
| 26 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 256 | 0.00117 | 681 | 4.16e-13 | ARK3-NI | 7513 | accuracy | no | 0.0154 | 0.0159 | 0.07 | 0.0153 |
| 27 | Low-Mach heated gas (temperature equation), n = 1 | 512 | 256 | 0.00195 | 0.418 | 3.07e-11 | EXPRB43 | 330 | accuracy | no | 0.0159 | 0.0163 | 0.0283 | 0.0161 |
| 28 | Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 256 | 0.00195 | 0.0156 | 3.11e-11 | EXPRB43 | 330 | accuracy | no | 0.0159 | 0.0163 | 0.0266 | 0.0161 |
| 29 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 64 | 0.00469 | 975 | 1.14e-09 | SSPRK3 | 79977 | stability (N* < 2× explicit limit) | no | 0.0156 | 0.0173 | 0.231 | 0.0156 |
| 30 | Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 32 | 0.0312 | 993 | 5.11e-09 | SSPRK3 | 36814 | stability (N* < 2× explicit limit) | no | 0.0151 | 0.0173 | 0.0611 | 0.0151 |

### (a1c) Top 30 as (a1b), and the comparator limited by accuracy, not by its stability limit

| rank | case | M | HERM Nt | Δt | Δt/h_RK3 | HERM err L2 | comparator | N* | comparator limited by | start flag | cost ratio | with-start cost ratio | wall ratio | Linf cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Viscous Burgers, decaying sine wave | 256 | 256 | 0.00391 | 1.69 | 8.73e-10 | BDF4 | 18783 | accuracy | no | 0.0118 | 0.012 | 0.0148 | 0.0312 |
| 2 | Viscous Burgers, decaying sine wave | 256 | 128 | 0.00781 | 3.38 | 1.39e-09 | BDF4 | 11811 | accuracy | no | 0.0151 | 0.0157 | 0.0193 | 0.0437 |
| 3 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 256 | 0.00117 | 681 | 4.16e-13 | ARK3-NI | 7513 | accuracy | no | 0.0154 | 0.0159 | 0.07 | 0.0153 |
| 4 | Low-Mach heated gas (temperature equation), n = 1 | 512 | 256 | 0.00195 | 0.418 | 3.07e-11 | EXPRB43 | 330 | accuracy | no | 0.0159 | 0.0163 | 0.0283 | 0.0161 |
| 5 | Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 256 | 0.00195 | 0.0156 | 3.11e-11 | EXPRB43 | 330 | accuracy | no | 0.0159 | 0.0163 | 0.0266 | 0.0161 |
| 6 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 64 | 0.00469 | 563 | 3.03e-08 | ETDRK4 | 101 | accuracy | no | 0.0178 | 0.0198 | 0.0312 | 0.0161 |
| 7 | Low-Mach heated gas (temperature equation), n = 1 | 512 | 128 | 0.00391 | 0.836 | 7.7e-10 | EXPRB43 | 145 | accuracy | no | 0.0195 | 0.0204 | 0.0347 | 0.02 |
| 8 | Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 128 | 0.00391 | 0.0312 | 7.84e-10 | EXPRB43 | 145 | accuracy | no | 0.0195 | 0.0204 | 0.0337 | 0.02 |
| 9 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 32 | 0.00937 | 1.13e+03 | 1.3e-06 | ETDRK4 | 44 | accuracy | no | 0.0176 | 0.0216 | 0.0339 | 0.0164 |
| 10 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 128 | 0.00234 | 281 | 8.54e-10 | ETDRK4 | 228 | accuracy | no | 0.0207 | 0.0218 | 0.0347 | 0.0199 |
| 11 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 256 | 0.00117 | 170 | 1.43e-12 | ARK3-NI | 5045 | accuracy | no | 0.0229 | 0.0238 | 0.166 | 0.0209 |
| 12 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 256 | 0.00117 | 10.5 | 1.55e-12 | ARK3-NI | 4909 | accuracy | no | 0.0231 | 0.024 | 0.0283 | 0.0217 |
| 13 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 256 | 0.00117 | 244 | 1.38e-12 | ARK3-NI | 5010 | accuracy | no | 0.0231 | 0.024 | 0.219 | 0.0223 |
| 14 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 256 | 0.00117 | 13.9 | 1.53e-12 | ARK3-NI | 4871 | accuracy | no | 0.0233 | 0.0243 | 0.0285 | 0.0224 |
| 15 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 256 | 0.00117 | 42.4 | 1.55e-12 | ARK3-NI | 4909 | accuracy | no | 0.0234 | 0.0244 | 0.0279 | 0.0221 |
| 16 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 64 | 0.00469 | 2.3e+03 | 3.03e-08 | ETDRK4 | 101 | accuracy | no | 0.022 | 0.0244 | 0.0342 | 0.0199 |
| 17 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 256 | 0.00117 | 63 | 1.69e-12 | ARK3-NI | 4704 | accuracy | no | 0.0245 | 0.0255 | 0.0295 | 0.0237 |
| 18 | Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 256 | 0.00117 | 681 | 4.16e-13 | SDIRK3 | 7587 | accuracy | no | 0.0246 | 0.0255 | 0.0925 | 0.0244 |
| 19 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 128 | 0.00234 | 1.15e+03 | 8.54e-10 | ETDRK4 | 229 | accuracy | no | 0.0255 | 0.0269 | 0.0371 | 0.0245 |
| 20 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 32 | 0.00937 | 4.6e+03 | 1.3e-06 | ETDRK4 | 44 | accuracy | no | 0.0221 | 0.0271 | 0.0381 | 0.0205 |
| 21 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 16 | 0.0187 | 2.25e+03 | 2.85e-05 | ETDRK4 | 22 | accuracy | no | 0.0188 | 0.0276 | 0.0421 | 0.0174 |
| 22 | Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 64 | 0.00781 | 0.0625 | 1.92e-08 | EXPRB43 | 62 | accuracy | no | 0.0259 | 0.0276 | 0.0442 | 0.0268 |
| 23 | Low-Mach heated gas (temperature equation), n = 1 | 512 | 64 | 0.00781 | 1.67 | 1.89e-08 | EXPRB43 | 62 | accuracy | no | 0.0261 | 0.0277 | 0.046 | 0.027 |
| 24 | Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 256 | 0.00117 | 141 | 2.63e-11 | ETDRK4 | 523 | accuracy | no | 0.0282 | 0.0289 | 0.0462 | 0.0271 |
| 25 | Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 256 | 0.00195 | 0.0156 | 3.11e-11 | SDIRK3 | 2430 | accuracy | no | 0.0284 | 0.0295 | 0.0393 | 0.0275 |
| 26 | Low-Mach heated gas (temperature equation), n = 1 | 256 | 256 | 0.00195 | 0.0156 | 3.07e-11 | SDIRK3 | 2428 | accuracy | no | 0.0284 | 0.0295 | 0.0381 | 0.0275 |
| 27 | Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 256 | 0.00195 | 0.0156 | 3.11e-11 | EXPRB43 | 330 | accuracy | no | 0.029 | 0.0297 | 0.0561 | 0.0292 |
| 28 | Low-Mach heated gas (temperature equation), n = 1 | 256 | 256 | 0.00195 | 0.0156 | 3.07e-11 | EXPRB43 | 330 | accuracy | no | 0.029 | 0.0297 | 0.0556 | 0.0293 |
| 29 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | 256 | 0.00117 | 959 | 2.94e-12 | ARK3-NI | 3920 | accuracy | no | 0.0295 | 0.0307 | 0.177 | 0.0308 |
| 30 | Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 128 | 0.00234 | 27.8 | 4.02e-11 | ARK3-NI | 1638 | accuracy | no | 0.0285 | 0.0307 | 0.0332 | 0.0286 |

### (a2) Best cell per (case, M), and against the two RK3 comparators

For every (case, M): the lowest ratio over all comparators, the lowest against ARK3 (implicit-explicit RK3) and against SSPRK3 (explicit strong-stability RK3), each with the HERM rung Nt; and the worst ratio.

| case | M | best ratio (comparator, HERM Nt) | best vs ARK3 (Nt) | best vs SSPRK3 (Nt) | worst ratio (comparator, Nt) |
|---|---|---|---|---|---|
| Cubic-flux transport | 256 | 0.0441 (SDIRK3, 32) | 0.287 (32) | 0.824 (32) | 2.58 (SSPRK3, 8) |
| Cubic-flux transport | 1024 | 0.0549 (SDIRK3, 32) | 0.329 (32) | 0.432 (12) | 7.83 (ARK3, 8) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 0.00583 (SSPRK3, 4) | 0.0852 (256) | 0.00583 (4) | 0.588 (SSPRK3, 256) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 0.00163 (SSPRK3, 4) | 0.0751 (4) | 0.00163 (4) | 0.506 (ARK3, 16) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 0.000452 (SSPRK3, 4) | 0.0298 (4) | 0.000452 (4) | 0.41 (ARK3, 32) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 0.000124 (SSPRK3, 4) | 0.0126 (4) | 0.000124 (4) | 0.355 (BDF4, 32) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 0.0037 (SSPRK3, 4) | 0.0852 (256) | 0.0037 (4) | 0.547 (ARK3, 8) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 0.00103 (SSPRK3, 4) | 0.0488 (4) | 0.00103 (4) | 0.522 (ARK3, 16) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 0.000287 (SSPRK3, 4) | 0.0207 (4) | 0.000287 (4) | 0.414 (ARK3, 32) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | 0.00918 (ARK3, 4) | 0.00918 (4) | – | 0.371 (ROS3P, 8) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 0.000486 (SSPRK3, 4) | 0.0287 (4) | 0.000486 (4) | 0.682 (ARK3, 32) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 0.000138 (SSPRK3, 4) | 0.0134 (4) | 0.000138 (4) | 0.614 (ROS3P, 16) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 0.00597 (ETDRK4, 4) | 0.00621 (4) | – | 0.657 (ROS3P, 16) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | 0.00295 (ARK3, 4) | 0.00295 (4) | – | 0.674 (ROS3P, 16) |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | 0.0167 (SSPRK3, 4) | 0.208 (4) | 0.0167 (4) | 1.3 (SSPRK3, 128) |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | 0.00394 (SSPRK3, 4) | 0.215 (4) | 0.00394 (4) | 0.609 (SSPRK3, 256) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 0.000977 (SSPRK3, 4) | 0.105 (4) | 0.000977 (4) | 0.39 (ARK3, 32) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 0.000231 (SSPRK3, 4) | 0.0324 (4) | 0.000231 (4) | 0.395 (ARK3, 32) |
| Viscous Burgers, decaying sine wave | 256 | 0.0118 (BDF4, 256) | 0.217 (512) | 0.482 (512) | 5.68 (ARK3, 32) |
| Viscous Burgers, decaying sine wave | 512 | 0.0357 (SDIRK3, 512) | 0.225 (512) | 0.515 (64) | 6.14 (ARK3, 32) |
| Viscous Burgers, decaying sine wave | 1024 | 0.0362 (SDIRK3, 512) | 0.24 (512) | 0.17 (64) | 6.99 (ARK3, 32) |
| Viscous Burgers, decaying sine wave | 2048 | 0.0403 (SDIRK3, 512) | 0.248 (512) | 0.0514 (64) | 4.32 (ARK3, 32) |
| Viscous Burgers, steep shock | 512 | 0.0829 (SDIRK3, 64) | 0.48 (64) | 0.681 (32) | 2.34 (ARK3, 24) |
| Viscous Burgers, steep shock | 1024 | 0.0851 (SDIRK3, 64) | 0.514 (64) | 0.212 (32) | 2.49 (ARK3, 24) |
| Burgers with bistable reaction, two fronts | 256 | 0.0702 (SDIRK3, 192) | 0.522 (192) | 1.38 (192) | 6.37 (ARK3, 48) |
| Burgers with bistable reaction, two fronts | 1024 | 0.0901 (SDIRK3, 192) | 0.582 (192) | 0.378 (80) | 6.49 (ARK3, 48) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | 0.111 (SDIRK3, 128) | 0.718 (128) | 0.375 (96) | 4.97 (ARK3, 48) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 0.0284 (SDIRK3, 256) | 0.142 (256) | 0.41 (256) | 1.52 (SSPRK3, 32) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 0.0159 (EXPRB43, 256) | 0.147 (256) | 0.471 (256) | 5.04 (SSPRK3, 16) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 0.0341 (SDIRK3, 256) | 0.145 (256) | 0.52 (256) | 4.12 (ARK3, 16) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 0.0329 (SDIRK3, 256) | 0.157 (256) | 0.162 (32) | 3.31 (ARK3, 16) |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | 0.0205 (EXPRB43, 4) | 0.143 (256) | 0.411 (256) | 1.52 (SSPRK3, 32) |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 0.0159 (EXPRB43, 256) | 0.147 (256) | 0.472 (256) | 2.2 (SSPRK3, 16) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 0.0341 (SDIRK3, 256) | 0.146 (256) | 0.383 (32) | 3.93 (ARK3, 16) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 0.0329 (SDIRK3, 256) | 0.158 (256) | 0.112 (32) | 3.7 (ARK3, 16) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | 0.0303 (SDIRK3, 64) | 0.238 (64) | 0.411 (16) | 1.18 (ARK3, 16) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 0.0318 (SDIRK3, 64) | 0.242 (64) | 0.115 (16) | 6.32 (ARK3, 8) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 0.0369 (SSPRK3, 16) | 0.25 (64) | 0.0369 (16) | 6.21 (ARK3, 8) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 0.0109 (SSPRK3, 16) | 0.287 (128) | 0.0109 (16) | 3.34 (ARK3, 8) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | 0.0348 (SDIRK3, 128) | 0.146 (128) | 0.201 (32) | 0.757 (ARK3, 32) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 0.0365 (SDIRK3, 128) | 0.151 (128) | 0.063 (64) | 1.37 (ARK3, 32) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 0.0195 (SSPRK3, 64) | 0.152 (128) | 0.0195 (64) | 1.03 (ARK3, 32) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 0.00647 (SSPRK3, 64) | 0.162 (128) | 0.00647 (64) | 1.15 (ARK3, 32) |
| Fisher-KPP reaction-diffusion front | 256 | 0.0593 (SDIRK3, 128) | 0.457 (128) | 1.44 (128) | 24.9 (ARK3, 6) |
| Fisher-KPP reaction-diffusion front | 1024 | 0.0736 (SDIRK3, 128) | 0.509 (128) | 0.449 (8) | 27.8 (ARK3, 6) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | 0.0438 (SDIRK3, 128) | 0.247 (128) | 0.709 (128) | 24.9 (SSPRK3, 10) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | 0.0501 (SDIRK3, 128) | 0.277 (128) | 1.19 (128) | 10.2 (ARK3, 10) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | 0.161 (SDIRK3, 64) | 1.42 (64) | 1.88 (48) | 11.5 (ARK3, 20) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | 0.213 (SDIRK3, 64) | 1.97 (64) | 8.31 (64) | 35.2 (SSPRK3, 24) |
| Zeldovich combustion front | 256 | 0.0333 (ARK3-NI, 128) | 0.118 (128) | 0.641 (128) | 14.9 (SSPRK3, 8) |
| Zeldovich combustion front | 1024 | 0.0349 (ARK3-NI, 128) | 0.127 (128) | 0.664 (12) | 5.55 (ARK3, 8) |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | 0.0912 (SDIRK3, 48) | 0.511 (48) | 2.5 (48) | 31 (SSPRK3, 16) |

### (a3) Top 5 per comparator

- **ARK3**: 0.00295 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 2048, Nt 4, Δt 0.075); 0.00621 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 1024, Nt 4, Δt 0.075); 0.00918 (Heated rod (nonlinear conduction with switched-on source), n = 1, M 2048, Nt 4, Δt 0.075); 0.0126 (Heated rod (nonlinear conduction with switched-on source), n = 0.7, M 2048, Nt 4, Δt 0.075); 0.0134 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075)
- **ARK3-NI**: 0.0122 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 4, Δt 0.075); 0.0148 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.0154 (Heated rod (nonlinear conduction with switched-on source), n = 0.7, M 2048, Nt 256, Δt 0.00117); 0.0164 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 1024, Nt 4, Δt 0.075); 0.0194 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 2048, Nt 4, Δt 0.075)
- **SDIRK3**: 0.0172 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 4, Δt 0.075); 0.0205 (Low-Mach heated gas (temperature equation), n = 1, M 256, Nt 4, Δt 0.125); 0.0213 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.0246 (Heated rod (nonlinear conduction with switched-on source), n = 0.7, M 2048, Nt 256, Δt 0.00117); 0.0271 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 1024, Nt 4, Δt 0.075)
- **SSPRK3**: 0.000124 (Heated rod (nonlinear conduction with switched-on source), n = 0.7, M 2048, Nt 4, Δt 0.075); 0.000138 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.000231 (Hot spot spreading by nonlinear conduction, n = 1, M 2048, Nt 4, Δt 0.025); 0.000287 (Heated rod (nonlinear conduction with switched-on source), n = 1, M 1024, Nt 4, Δt 0.075); 0.000452 (Heated rod (nonlinear conduction with switched-on source), n = 0.7, M 1024, Nt 4, Δt 0.075)
- **ETDRK4**: 0.00391 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 4, Δt 0.075); 0.00464 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.00597 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 1024, Nt 4, Δt 0.075); 0.00866 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 2048, Nt 4, Δt 0.075); 0.00953 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 8, Δt 0.0375)
- **EXPRB43**: 0.00718 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 4, Δt 0.075); 0.00876 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.0109 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 1024, Nt 4, Δt 0.075); 0.0151 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 2048, Nt 4, Δt 0.075); 0.0159 (Low-Mach heated gas (temperature equation), n = 1, M 512, Nt 256, Δt 0.00195)
- **ROS3P**: 0.031 (Low-Mach heated gas (temperature equation), n = 1, M 256, Nt 4, Δt 0.125); 0.0347 (Low-Mach heated gas (temperature equation), n = 0.7, M 256, Nt 256, Δt 0.00195); 0.0347 (Low-Mach heated gas (temperature equation), n = 1, M 256, Nt 256, Δt 0.00195); 0.0365 (Low-Mach heated gas (temperature equation), n = 0.7, M 512, Nt 256, Δt 0.00195); 0.0365 (Low-Mach heated gas (temperature equation), n = 1, M 512, Nt 256, Δt 0.00195)
- **BDF4**: 0.0118 (Viscous Burgers, decaying sine wave, M 256, Nt 256, Δt 0.00391); 0.0151 (Viscous Burgers, decaying sine wave, M 256, Nt 128, Δt 0.00781); 0.0317 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 256, Nt 4, Δt 0.075); 0.037 (Heated rod (nonlinear conduction with switched-on source), n = 3, M 512, Nt 4, Δt 0.075); 0.0375 (Low-Mach heated gas (temperature equation), n = 1, M 256, Nt 4, Δt 0.125)

## (b) Every cell where HERM loses (cost ratio > 1)

Exact L2 pairs at ok rungs: 2362. HERM loses (ratio > 1) in 251 of them. In addition 0 ladder-floor pairs have a lower bound > 1 (a certain loss: the comparator already meets the error at its coarsest run N = 4).

Losing pairs / exact pairs, per comparator: ARK3 82/303, ARK3-NI 32/303, SDIRK3 3/303, SSPRK3 77/280, ETDRK4 12/291, EXPRB43 9/279, ROS3P 12/303, BDF4 24/300.

| case | M | comparator | losing HERM rungs: Nt (cost ratio) | wall ratio on those rungs, min – max |
|---|---|---|---|---|
| Cubic-flux transport | 256 | ARK3 | 8 (1.18) | 2.26 – 2.26 |
| Cubic-flux transport | 256 | SSPRK3 | 8 (2.58), 12 (2.34), 16 (1.77) | 4.32 – 6.26 |
| Cubic-flux transport | 1024 | ARK3 | 8 (7.83), 12 (1.1) | 6.17 – 14.9 |
| Cubic-flux transport | 1024 | ARK3-NI | 8 (2.4) | 4.3 – 4.3 |
| Cubic-flux transport | 1024 | SSPRK3 | 8 (1.72), 128 (1.55) | 5.78 – 22.6 |
| Cubic-flux transport | 1024 | ETDRK4 | 8 (1.88) | 3.14 – 3.14 |
| Cubic-flux transport | 1024 | EXPRB43 | 8 (3.21) | 4.25 – 4.25 |
| Cubic-flux transport | 1024 | ROS3P | 8 (1.4) | 2.74 – 2.74 |
| Cubic-flux transport | 1024 | BDF4 | 8 (2.86) | 6.29 – 6.29 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | SSPRK3 | 128 (1.3), 256 (1.05) | 2.4 – 3.49 |
| Viscous Burgers, decaying sine wave | 256 | ARK3 | 32 (5.68) | 7.91 – 7.91 |
| Viscous Burgers, decaying sine wave | 256 | ARK3-NI | 32 (1.91) | 2.29 – 2.29 |
| Viscous Burgers, decaying sine wave | 256 | SSPRK3 | 32 (3.99), 64 (1.79) | 4.71 – 9.31 |
| Viscous Burgers, decaying sine wave | 256 | BDF4 | 32 (1.22) | 1.62 – 1.62 |
| Viscous Burgers, decaying sine wave | 512 | ARK3 | 32 (6.14) | 8.31 – 8.31 |
| Viscous Burgers, decaying sine wave | 512 | ARK3-NI | 32 (1.95) | 2.18 – 2.18 |
| Viscous Burgers, decaying sine wave | 512 | SSPRK3 | 32 (1.19) | 3.03 – 3.03 |
| Viscous Burgers, decaying sine wave | 512 | BDF4 | 32 (1.42) | 1.65 – 1.65 |
| Viscous Burgers, decaying sine wave | 1024 | ARK3 | 32 (6.99), 64 (1) | 5.29 – 16.2 |
| Viscous Burgers, decaying sine wave | 1024 | ARK3-NI | 32 (2.11) | 4.2 – 4.2 |
| Viscous Burgers, decaying sine wave | 1024 | ETDRK4 | 32 (1.08) | 1.89 – 1.89 |
| Viscous Burgers, decaying sine wave | 1024 | EXPRB43 | 32 (1.21) | 2.62 – 2.62 |
| Viscous Burgers, decaying sine wave | 1024 | BDF4 | 32 (1.54) | 3.36 – 3.36 |
| Viscous Burgers, decaying sine wave | 2048 | ARK3 | 32 (4.32), 64 (1.06) | 3.92 – 8.1 |
| Viscous Burgers, decaying sine wave | 2048 | ARK3-NI | 32 (1.26) | 1.9 – 1.9 |
| Viscous Burgers, decaying sine wave | 2048 | ETDRK4 | 32 (1.38) | 1.61 – 1.61 |
| Viscous Burgers, decaying sine wave | 2048 | EXPRB43 | 32 (1.51) | 1.97 – 1.97 |
| Viscous Burgers, decaying sine wave | 2048 | ROS3P | 32 (1.05) | 1.69 – 1.69 |
| Viscous Burgers, decaying sine wave | 2048 | BDF4 | 32 (1.66) | 2.63 – 2.63 |
| Viscous Burgers, steep shock | 512 | ARK3 | 24 (2.34), 32 (1.25) | 1.82 – 3.29 |
| Viscous Burgers, steep shock | 1024 | ARK3 | 24 (2.49), 32 (1.34) | 5.06 – 7.33 |
| Burgers with bistable reaction, two fronts | 256 | ARK3 | 48 (6.37), 64 (2.71), 80 (1.71), 96 (1.25) | 1.83 – 8.77 |
| Burgers with bistable reaction, two fronts | 256 | ARK3-NI | 48 (1.34) | 1.3 – 1.3 |
| Burgers with bistable reaction, two fronts | 256 | SSPRK3 | 48 (5.28), 64 (3.76), 80 (3.51), 96 (3.24), 128 (2.11), 160 (1.56), 192 (1.38) | 3.19 – 10.6 |
| Burgers with bistable reaction, two fronts | 256 | BDF4 | 48 (1.03) | 1.31 – 1.31 |
| Burgers with bistable reaction, two fronts | 1024 | ARK3 | 48 (6.49), 64 (2.85), 80 (1.88), 96 (1.38) | 4.63 – 12 |
| Burgers with bistable reaction, two fronts | 1024 | ARK3-NI | 48 (1.33) | 2.2 – 2.2 |
| Burgers with bistable reaction, two fronts | 1024 | ROS3P | 48 (1.17) | 2.29 – 2.29 |
| Burgers with bistable reaction, two fronts | 1024 | BDF4 | 48 (1.21) | 2.39 – 2.39 |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ARK3 | 48 (4.97), 64 (2.22), 96 (1.09) | 3.94 – 10.8 |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ARK3-NI | 48 (1.56) | 2.82 – 2.82 |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | BDF4 | 48 (1.14) | 2.23 – 2.23 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | SSPRK3 | 16 (1.48), 32 (1.52), 64 (1.07) | 2.17 – 3.72 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | ARK3 | 16 (2.97) | 3.27 – 3.27 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | SSPRK3 | 16 (5.04), 32 (1.75), 64 (1.23) | 1.91 – 7.39 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | ETDRK4 | 16 (1.9) | 1.4 – 1.4 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ARK3 | 16 (4.12) | 10.8 – 10.8 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | SSPRK3 | 16 (1.48) | 5.75 – 5.75 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ETDRK4 | 16 (3.13) | 5.6 – 5.6 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | BDF4 | 16 (1.35) | 3.52 – 3.52 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ARK3 | 16 (3.31) | 6.37 – 6.37 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ETDRK4 | 16 (2.56) | 3.3 – 3.3 |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | SSPRK3 | 16 (1.48), 32 (1.52), 64 (1.08) | 2.1 – 4.04 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | ARK3 | 16 (1.94) | 2.4 – 2.4 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | SSPRK3 | 16 (2.2), 32 (1.23), 64 (1.24) | 2.44 – 3.69 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | ETDRK4 | 16 (1.17) | 0.821 – 0.821 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ARK3 | 16 (3.93) | 8.7 – 8.7 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ETDRK4 | 16 (2.74) | 3.71 – 3.71 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | BDF4 | 16 (1.27) | 2.74 – 2.74 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ARK3 | 16 (3.7) | 7.04 – 7.04 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ETDRK4 | 16 (2.63) | 3.03 – 3.03 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | BDF4 | 16 (1.06) | 2.36 – 2.36 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | ARK3 | 16 (1.18) | 1.54 – 1.54 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | ARK3 | 8 (6.32), 16 (1.23) | 1.68 – 6.61 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | ARK3-NI | 8 (1.51) | 1.18 – 1.18 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | EXPRB43 | 8 (2.17) | 1.83 – 1.83 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | ARK3 | 8 (6.21), 16 (1.36) | 5.09 – 11.8 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | ARK3-NI | 8 (1.41) | 2.15 – 2.15 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | EXPRB43 | 8 (2.33) | 3.35 – 3.35 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | BDF4 | 8 (1.05) | 2.26 – 2.26 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ARK3 | 8 (3.34), 16 (1.41) | 4.14 – 6.14 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ARK3-NI | 8 (1.11) | 1.48 – 1.48 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ETDRK4 | 8 (1.07) | 1.66 – 1.66 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | EXPRB43 | 8 (3.27) | 3.08 – 3.08 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | BDF4 | 8 (1.14) | 2.35 – 2.35 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | ARK3 | 32 (1.37) | 1.69 – 1.69 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | ARK3 | 32 (1.03) | 2.72 – 2.72 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | ARK3 | 32 (1.15) | 2.23 – 2.23 |
| Fisher-KPP reaction-diffusion front | 256 | ARK3 | 6 (24.9), 8 (4.07), 12 (2.17), 16 (1.26), 32 (1.1) | 1.57 – 17.8 |
| Fisher-KPP reaction-diffusion front | 256 | ARK3-NI | 6 (7.2), 8 (1.18) | 1.29 – 5.21 |
| Fisher-KPP reaction-diffusion front | 256 | SDIRK3 | 6 (1.08) | 1.21 – 1.21 |
| Fisher-KPP reaction-diffusion front | 256 | SSPRK3 | 6 (21.3), 8 (4.98), 12 (4.94), 16 (3.7), 32 (3.37), 128 (1.44) | 3.08 – 33.1 |
| Fisher-KPP reaction-diffusion front | 256 | EXPRB43 | 6 (1.05) | 1.4 – 1.4 |
| Fisher-KPP reaction-diffusion front | 256 | ROS3P | 6 (1.75) | 2.15 – 2.15 |
| Fisher-KPP reaction-diffusion front | 256 | BDF4 | 6 (2.98) | 3.69 – 3.69 |
| Fisher-KPP reaction-diffusion front | 1024 | ARK3 | 6 (27.8), 8 (4.56), 12 (2.42), 16 (1.4), 32 (1.23) | 8.77 – 41.1 |
| Fisher-KPP reaction-diffusion front | 1024 | ARK3-NI | 6 (7.65), 8 (1.25) | 5.18 – 9.97 |
| Fisher-KPP reaction-diffusion front | 1024 | SDIRK3 | 6 (1.47) | 2.73 – 2.73 |
| Fisher-KPP reaction-diffusion front | 1024 | SSPRK3 | 6 (1.92), 128 (2.3) | 6.2 – 23.6 |
| Fisher-KPP reaction-diffusion front | 1024 | ETDRK4 | 6 (1.08) | 2.2 – 2.2 |
| Fisher-KPP reaction-diffusion front | 1024 | EXPRB43 | 6 (1.51) | 3.17 – 3.17 |
| Fisher-KPP reaction-diffusion front | 1024 | ROS3P | 6 (2.32) | 4.62 – 4.62 |
| Fisher-KPP reaction-diffusion front | 1024 | BDF4 | 6 (3.85) | 8.46 – 8.46 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | ARK3 | 10 (10.8), 12 (6.32), 14 (4.38), 16 (3.43), 20 (2.3), 24 (1.77), 32 (1.22) | 1.65 – 12 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | ARK3-NI | 10 (3.68), 12 (2.15), 14 (1.49), 16 (1.17) | 1.33 – 3.51 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | SSPRK3 | 10 (24.9), 12 (17), 14 (12), 16 (9.34), 20 (6.36), 24 (4.99), 32 (3.45), 40 (2.72) | 5.52 – 37.7 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | ROS3P | 10 (1.12) | 1.58 – 1.58 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | BDF4 | 10 (1.51) | 2.37 – 2.37 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ARK3 | 10 (10.2), 12 (6.51), 14 (4.77), 16 (3.82), 20 (2.76), 24 (2.11), 32 (1.47), 40 (1.16) | 4.75 – 18.4 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ARK3-NI | 10 (3.12), 12 (2), 14 (1.46), 16 (1.17) | 2.89 – 5.12 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | SSPRK3 | 10 (2.17), 12 (1.83), 14 (1.71), 16 (1.7), 20 (1.73), 24 (1.75), 32 (2), 40 (2.25), 128 (1.19) | 6.67 – 12.3 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ROS3P | 10 (1.06) | 2.45 – 2.45 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | BDF4 | 10 (1.46) | 3.74 – 3.74 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | ARK3 | 20 (11.5), 24 (7.04), 32 (3.99), 48 (2.06), 64 (1.42) | 5.06 – 20.5 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | ARK3-NI | 20 (3.53), 24 (2.16), 32 (1.22) | 2.83 – 5.48 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | SSPRK3 | 20 (2.77), 24 (2.2), 32 (1.94), 48 (1.88), 64 (2.09) | 6.78 – 10.1 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | ROS3P | 20 (1.3) | 2.57 – 2.57 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | BDF4 | 20 (1.78), 24 (1.13) | 2.72 – 3.65 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ARK3 | 24 (23.6), 32 (7.09), 40 (4.33), 48 (3.12), 64 (1.97) | 6.11 – 37.9 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ARK3-NI | 24 (7.22), 32 (2.17), 40 (1.33) | 2.71 – 9.84 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | SDIRK3 | 24 (1.52) | 2.62 – 2.62 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | SSPRK3 | 24 (35.2), 32 (14.9), 40 (12.7), 48 (12.2), 64 (8.31) | 31 – 72.3 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ETDRK4 | 24 (1.26) | 1.8 – 1.8 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | EXPRB43 | 24 (1.29) | 1.99 – 1.99 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ROS3P | 24 (2.66) | 4.68 – 4.68 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | BDF4 | 24 (3.61), 32 (1.27) | 2.87 – 6.64 |
| Zeldovich combustion front | 256 | ARK3 | 8 (5.06), 12 (1.18) | 1.7 – 6.4 |
| Zeldovich combustion front | 256 | ARK3-NI | 8 (1.43) | 1.68 – 1.68 |
| Zeldovich combustion front | 256 | SSPRK3 | 8 (14.9), 12 (6.48), 16 (4.47), 32 (2.28) | 4.6 – 25.1 |
| Zeldovich combustion front | 256 | ROS3P | 8 (1.03) | 1.38 – 1.38 |
| Zeldovich combustion front | 256 | BDF4 | 8 (1.56) | 2.01 – 2.01 |
| Zeldovich combustion front | 1024 | ARK3 | 8 (5.55), 12 (1.28) | 6.27 – 12.7 |
| Zeldovich combustion front | 1024 | ARK3-NI | 8 (1.53) | 3.36 – 3.36 |
| Zeldovich combustion front | 1024 | SSPRK3 | 8 (1.49), 32 (1.17), 128 (1.09) | 5.34 – 10.6 |
| Zeldovich combustion front | 1024 | ROS3P | 8 (1.43) | 3.05 – 3.05 |
| Zeldovich combustion front | 1024 | BDF4 | 8 (2.13) | 4.99 – 4.99 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | ARK3 | 16 (6.41), 20 (2.08), 24 (1.34) | 1.63 – 7.59 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | ARK3-NI | 16 (1.81) | 2.04 – 2.04 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | SSPRK3 | 16 (31), 20 (10), 24 (6.54), 32 (4.22), 48 (2.5) | 4.81 – 54 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | ROS3P | 16 (1.23) | 1.49 – 1.49 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | BDF4 | 16 (1.8) | 2.24 – 2.24 |

## (c) Cost against M at fixed error ε (the cost-vs-M curve data)

Same rule as the cost-vs-M plots: the cost of a scheme at relative L2 error ε at T is the log-log interpolation of its cost (f-eq, start excluded) against error between the two consecutive runs of its ladder that bracket ε (HERM: ok rungs; comparators: every stable run, timed and probe, sorted by step count; first crossing). Never extrapolated: "–" = the ladder does not bracket ε at that M. This is the one place in the report where a number is interpolated, because the plots do it. Cells: HERM cost at ε, then HERM / comparator at the same ε; "(comp x)" = only the comparator brackets ε, at cost x.


**Cubic-flux transport** (M = 256, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | – | – | – | (comp 43.4) | – | – | – | – |
| 0.001 | 1024 | – | – | – | – | (comp 1.88e+03) | – | – | – | – |
| 1e-06 | 256 | – | (comp 174) | (comp 515) | (comp 2.07e+03) | (comp 112) | (comp 874) | (comp 502) | (comp 1.26e+03) | (comp 1.04e+03) |
| 1e-06 | 1024 | – | (comp 263) | (comp 859) | (comp 2.66e+03) | (comp 1.89e+03) | (comp 1.26e+03) | (comp 797) | (comp 1.68e+03) | (comp 1.36e+03) |
| 1e-08 | 256 | 502 | 0.595 | 0.202 | 0.07 | 1.7 | 0.214 | 0.423 | 0.116 | 0.297 |
| 1e-08 | 1024 | 904.9 | 0.712 | 0.218 | 0.0916 | 0.478 | 0.265 | 0.455 | 0.151 | 0.38 |

**Heated rod (nonlinear conduction with switched-on source), n = 0.7** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 76) | – | – | (comp 9.3e+03) | – | – | (comp 101) | (comp 510) |
| 0.001 | 512 | – | (comp 804) | – | – | (comp 3.86e+04) | – | – | (comp 116) | (comp 529) |
| 0.001 | 1024 | – | (comp 565) | – | – | (comp 1.567e+05) | – | – | (comp 125) | (comp 505) |
| 0.001 | 2048 | – | – | – | – | (comp 6.304e+05) | – | – | (comp 136) | (comp 515) |
| 1e-06 | 256 | 511.7 | 0.493 | 0.0828 | 0.102 | 0.0547 | 0.0359 | 0.0532 | 0.315 | 0.187 |
| 1e-06 | 512 | 599.5 | 0.513 | 0.0886 | 0.113 | 0.0155 | 0.0452 | 0.0653 | 0.322 | 0.203 |
| 1e-06 | 1024 | 689.2 | 0.284 | 0.0921 | 0.134 | 0.00439 | 0.0582 | 0.0833 | 0.344 | 0.232 |
| 1e-06 | 2048 | 773.4 | – | 0.0954 | 0.145 | 0.00123 | 0.0838 | 0.117 | 0.353 | 0.247 |
| 1e-08 | 256 | 1620 | 0.322 | 0.0612 | 0.0866 | 0.173 | 0.0421 | 0.0705 | 0.208 | 0.275 |
| 1e-08 | 512 | 1899 | 0.336 | 0.061 | 0.094 | 0.049 | 0.0521 | 0.078 | 0.213 | 0.289 |
| 1e-08 | 1024 | 2186 | 0.342 | 0.063 | 0.106 | 0.0139 | 0.0658 | 0.0939 | 0.228 | 0.32 |
| 1e-08 | 2048 | 2456 | 0.347 | 0.0649 | 0.11 | 0.00389 | 0.0927 | 0.125 | 0.234 | 0.331 |

**Heated rod (nonlinear conduction with switched-on source), n = 1** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 210) | – | – | (comp 1.47e+04) | – | – | (comp 115) | (comp 624) |
| 0.001 | 512 | – | (comp 1.26e+03) | – | – | (comp 6.08e+04) | – | – | (comp 132) | (comp 637) |
| 0.001 | 1024 | – | – | – | – | (comp 2.466e+05) | – | – | (comp 142) | (comp 603) |
| 0.001 | 2048 | – | – | – | – | – | – | – | (comp 155) | (comp 609) |
| 1e-06 | 256 | 531.4 | 0.514 | 0.0802 | 0.0968 | 0.0361 | 0.0307 | 0.0478 | 0.311 | 0.178 |
| 1e-06 | 512 | 622.7 | 0.458 | 0.0864 | 0.107 | 0.0102 | 0.039 | 0.0588 | 0.318 | 0.192 |
| 1e-06 | 1024 | 715.9 | – | 0.0903 | 0.128 | 0.0029 | 0.0499 | 0.0705 | 0.34 | 0.223 |
| 1e-06 | 2048 | 803.5 | – | 0.0942 | 0.14 | – | 0.0714 | 0.0955 | 0.349 | 0.239 |
| 1e-08 | 256 | 1737 | 0.347 | 0.0645 | 0.0914 | 0.117 | 0.0348 | 0.0619 | 0.212 | 0.286 |
| 1e-08 | 512 | 2037 | 0.362 | 0.0661 | 0.0996 | 0.0334 | 0.0437 | 0.0726 | 0.217 | 0.301 |
| 1e-08 | 1024 | 2346 | 0.369 | 0.0683 | 0.111 | 0.0095 | 0.0559 | 0.0878 | 0.233 | 0.334 |
| 1e-08 | 2048 | 2637 | – | 0.0704 | 0.117 | – | 0.0802 | 0.12 | 0.239 | 0.347 |

**Heated rod (nonlinear conduction with switched-on source), n = 3** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | 66.85 | 0.0355 | 0.0151 | 0.0197 | 0.000598 | 0.00515 | 0.00994 | 0.204 | 0.038 |
| 0.001 | 512 | 77.47 | – | 0.0184 | 0.0242 | 0.00017 | 0.00622 | 0.0118 | 0.206 | 0.0445 |
| 0.001 | 1024 | 87.53 | – | 0.0205 | 0.0306 | – | 0.00802 | 0.0149 | 0.216 | 0.0547 |
| 0.001 | 2048 | 96.74 | – | 0.0239 | 0.0359 | – | 0.0116 | 0.0218 | 0.218 | 0.0617 |
| 1e-06 | 256 | 1429 | 0.721 | 0.111 | 0.139 | 0.0128 | 0.0176 | 0.0333 | 0.389 | 0.284 |
| 1e-06 | 512 | 1676 | 0.354 | 0.122 | 0.156 | 0.00367 | 0.0219 | 0.041 | 0.399 | 0.316 |
| 1e-06 | 1024 | 1930 | – | 0.129 | 0.19 | – | 0.0283 | 0.0506 | 0.427 | 0.373 |
| 1e-06 | 2048 | 2169 | – | 0.138 | 0.211 | – | 0.0411 | 0.0722 | 0.439 | 0.405 |
| 1e-08 | 256 | 3553 | 0.408 | 0.0892 | 0.126 | 0.0316 | 0.0183 | 0.0371 | 0.202 | 0.313 |
| 1e-08 | 512 | 4168 | 0.426 | 0.0955 | 0.138 | 0.00911 | 0.0229 | 0.044 | 0.207 | 0.338 |
| 1e-08 | 1024 | 4802 | – | 0.0996 | 0.162 | – | 0.0294 | 0.053 | 0.222 | 0.388 |
| 1e-08 | 2048 | 5398 | – | 0.103 | 0.175 | – | 0.0421 | 0.0727 | 0.228 | 0.413 |

**Hot spot spreading by nonlinear conduction, n = 1** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | – | – | – | (comp 2.81e+03) | – | – | – | (comp 200) |
| 0.001 | 512 | – | – | – | – | (comp 1.26e+04) | – | – | – | (comp 216) |
| 0.001 | 1024 | – | (comp 355) | – | – | – | – | – | – | (comp 188) |
| 0.001 | 2048 | – | (comp 161) | – | – | – | – | – | – | (comp 180) |
| 1e-06 | 256 | 178.4 | 0.301 | 0.0565 | 0.066 | 0.061 | 0.0268 | 0.0293 | 0.172 | 0.107 |
| 1e-06 | 512 | 190 | 0.312 | 0.0584 | 0.0652 | 0.0144 | 0.0353 | 0.0392 | 0.168 | 0.105 |
| 1e-06 | 1024 | 202.2 | 0.319 | 0.0607 | 0.078 | 0.00361 | 0.0466 | 0.0536 | 0.179 | 0.121 |
| 1e-06 | 2048 | 196.6 | 0.233 | 0.0606 | 0.0783 | 0.000853 | 0.0686 | 0.0829 | 0.176 | 0.12 |
| 1e-08 | 256 | 1094 | 0.362 | 0.0841 | 0.107 | 0.373 | 0.0539 | 0.0592 | 0.214 | 0.224 |
| 1e-08 | 512 | 1164 | 0.375 | 0.0858 | 0.105 | 0.0882 | 0.0673 | 0.0741 | 0.209 | 0.218 |
| 1e-08 | 1024 | 1243 | 0.386 | 0.0878 | 0.123 | 0.0222 | 0.0851 | 0.0929 | 0.223 | 0.243 |
| 1e-08 | 2048 | 1206 | 0.391 | 0.0872 | 0.122 | 0.00523 | 0.122 | 0.138 | 0.219 | 0.241 |

**Viscous Burgers, decaying sine wave** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 120) | (comp 359) | (comp 3.71e+03) | (comp 1.32e+03) | (comp 3.04e+03) | (comp 3.53e+03) | (comp 1.87e+03) | (comp 1.69e+03) |
| 0.001 | 512 | – | (comp 128) | (comp 402) | (comp 3.48e+03) | (comp 5.09e+03) | (comp 2.69e+03) | (comp 3.2e+03) | (comp 1.76e+03) | (comp 1.61e+03) |
| 0.001 | 1024 | – | (comp 560) | (comp 1.79e+03) | (comp 3.96e+03) | (comp 1.99e+04) | (comp 2.43e+03) | (comp 2.86e+03) | (comp 2.01e+03) | (comp 1.86e+03) |
| 0.001 | 2048 | – | (comp 1.89e+03) | (comp 6.45e+03) | (comp 3.89e+03) | (comp 7.83e+04) | (comp 2.07e+03) | (comp 2.28e+03) | (comp 1.99e+03) | (comp 1.86e+03) |
| 1e-06 | 256 | 4770 | 4.51 | 1.51 | 0.386 | 3.61 | 0.532 | 0.687 | 0.638 | 1.08 |
| 1e-06 | 512 | 5448 | 4.85 | 1.54 | 0.455 | 1.07 | 0.674 | 0.792 | 0.737 | 1.26 |
| 1e-06 | 1024 | 7032 | 5.52 | 1.67 | 0.501 | 0.354 | 0.918 | 1.08 | 0.797 | 1.38 |
| 1e-06 | 2048 | 7842 | 3.92 | 1.14 | 0.553 | 0.1 | 1.17 | 1.34 | 0.854 | 1.49 |
| 1e-08 | 256 | 2624 | 0.544 | 0.183 | 0.063 | 1.21 | 0.123 | 0.228 | 0.0995 | 0.0798 |
| 1e-08 | 512 | 2900 | 0.567 | 0.18 | 0.0699 | 0.569 | 0.15 | 0.253 | 0.109 | 0.267 |
| 1e-08 | 1024 | 3650 | 0.629 | 0.19 | 0.0737 | 0.184 | 0.197 | 0.303 | 0.115 | 0.331 |
| 1e-08 | 2048 | 4328 | 0.667 | 0.193 | 0.0849 | 0.0553 | 0.256 | 0.371 | 0.129 | 0.377 |

**Viscous Burgers, steep shock** (M = 512, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 512 | – | (comp 126) | (comp 396) | (comp 2.45e+03) | (comp 3.38e+03) | (comp 5.07e+03) | (comp 5.48e+03) | (comp 1.28e+03) | (comp 1.02e+03) |
| 0.001 | 1024 | – | (comp 142) | (comp 471) | (comp 2.79e+03) | (comp 1.32e+04) | (comp 4.53e+03) | (comp 4.71e+03) | (comp 1.47e+03) | (comp 1.18e+03) |
| 1e-06 | 512 | 2643 | 2.11 | 0.67 | 0.276 | 0.781 | 0.217 | 0.262 | 0.414 | 0.658 |
| 1e-06 | 1024 | 3191 | 2.25 | 0.679 | 0.284 | 0.241 | 0.278 | 0.34 | 0.421 | 0.672 |
| 1e-08 | 512 | – | (comp 5.88e+03) | (comp 1.85e+04) | (comp 3.4e+04) | (comp 3.39e+03) | (comp 2.39e+04) | (comp 1.31e+04) | (comp 2.17e+04) | (comp 6.82e+03) |
| 1e-08 | 1024 | – | (comp 6.67e+03) | (comp 2.21e+04) | (comp 4e+04) | (comp 1.32e+04) | (comp 2.34e+04) | (comp 1.43e+04) | (comp 2.61e+04) | (comp 8.17e+03) |

**Burgers with bistable reaction, two fronts** (M = 256, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 339) | (comp 2.36e+03) | (comp 1.05e+04) | (comp 1.76e+03) | (comp 2.27e+04) | (comp 4.85e+04) | (comp 4.34e+03) | (comp 4.44e+03) |
| 0.001 | 1024 | – | – | – | (comp 1.3e+04) | (comp 2.66e+04) | (comp 2.52e+04) | (comp 6.08e+04) | (comp 5.37e+03) | (comp 5.49e+03) |
| 1e-06 | 256 | 6208 | 1.32 | 0.309 | 0.142 | 3.42 | 0.184 | 0.194 | 0.289 | 0.36 |
| 1e-06 | 1024 | 1.01e+04 | 1.47 | 0.311 | 0.183 | 0.38 | 0.255 | 0.196 | 0.362 | 0.456 |
| 1e-08 | 256 | – | (comp 2.24e+04) | (comp 6.9e+04) | – | – | (comp 7.12e+04) | (comp 5.32e+04) | – | – |
| 1e-08 | 1024 | – | (comp 3.26e+04) | (comp 1.090e+05) | – | (comp 2.66e+04) | (comp 7.61e+04) | (comp 7.88e+04) | – | – |

**Burgers with bistable reaction, two fronts, more diffusive** (M = 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 1024 | – | – | – | (comp 1.21e+04) | (comp 2.66e+04) | (comp 1.6e+04) | (comp 3.32e+04) | (comp 4.48e+03) | (comp 5.27e+03) |
| 1e-06 | 1024 | 1.006e+04 | 1.72 | 0.54 | 0.219 | 0.378 | 0.284 | 0.249 | 0.392 | 0.565 |
| 1e-08 | 1024 | – | – | – | – | (comp 2.66e+04) | – | – | – | (comp 3.22e+04) |

**Low-Mach heated gas (temperature equation), n = 0.7** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | – | – | – | (comp 24.7) | – | – | (comp 526) | (comp 546) |
| 0.001 | 512 | – | – | – | – | (comp 217) | – | – | (comp 569) | (comp 621) |
| 0.001 | 1024 | – | – | – | – | (comp 1.82e+03) | – | – | (comp 507) | (comp 543) |
| 0.001 | 2048 | – | – | – | – | (comp 8.21e+03) | – | – | (comp 675) | (comp 727) |
| 1e-06 | 256 | 365.4 | 0.541 | 0.146 | 0.0672 | 1.51 | 0.347 | 0.0588 | 0.105 | 0.167 |
| 1e-06 | 512 | 1272 | 1.69 | 0.414 | 0.202 | 3.55 | 1.21 | 0.1 | 0.335 | 0.524 |
| 1e-06 | 1024 | 1996 | 2.38 | 0.547 | 0.335 | 1.06 | 1.98 | – | 0.562 | 0.823 |
| 1e-06 | 2048 | 2148 | 2.09 | 0.446 | 0.268 | 0.259 | 1.77 | – | 0.447 | 0.643 |
| 1e-08 | 256 | 1131 | 0.336 | 0.113 | 0.0607 | 0.967 | 0.364 | 0.0446 | 0.0783 | 0.165 |
| 1e-08 | 512 | 1301 | 0.348 | 0.108 | 0.0614 | 1.11 | 0.42 | 0.0246 | 0.0825 | 0.168 |
| 1e-08 | 1024 | 1441 | 0.345 | 0.101 | 0.0705 | 0.762 | 0.454 | – | 0.0967 | 0.184 |
| 1e-08 | 2048 | 2128 | 0.417 | 0.112 | 0.0755 | 0.254 | 0.562 | – | 0.106 | 0.184 |

**Low-Mach heated gas (temperature equation), n = 1** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | – | – | – | (comp 34.3) | – | – | (comp 549) | (comp 544) |
| 0.001 | 512 | – | – | – | – | (comp 496) | – | – | (comp 594) | (comp 611) |
| 0.001 | 1024 | – | – | – | – | (comp 2.61e+03) | – | – | (comp 529) | (comp 543) |
| 0.001 | 2048 | – | – | – | – | (comp 1.17e+04) | – | – | (comp 707) | (comp 725) |
| 1e-06 | 256 | 362.7 | 0.543 | 0.144 | 0.0671 | 1.51 | 0.325 | 0.0586 | 0.104 | 0.166 |
| 1e-06 | 512 | 964.2 | 1.3 | 0.312 | 0.154 | 1.83 | 0.866 | 0.0768 | 0.254 | 0.4 |
| 1e-06 | 1024 | 1940 | 2.34 | 0.521 | 0.331 | 0.73 | 1.79 | – | 0.547 | 0.801 |
| 1e-06 | 2048 | 2322 | 2.29 | 0.478 | 0.295 | 0.197 | 1.79 | – | 0.484 | 0.696 |
| 1e-08 | 256 | 1135 | 0.341 | 0.115 | 0.0586 | 0.976 | 0.357 | 0.045 | 0.0782 | 0.167 |
| 1e-08 | 512 | 1304 | 0.352 | 0.109 | 0.0592 | 1.12 | 0.412 | 0.0248 | 0.0823 | 0.168 |
| 1e-08 | 1024 | 1437 | 0.348 | 0.102 | 0.0678 | 0.531 | 0.443 | – | 0.0961 | 0.183 |
| 1e-08 | 2048 | 2096 | 0.415 | 0.112 | 0.071 | 0.177 | 0.539 | – | 0.104 | 0.183 |

**Transport by a varying velocity with nonlinear diffusion, n = 0.7** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | – | – | – | (comp 1.58e+03) | – | – | (comp 551) | (comp 451) |
| 0.001 | 512 | – | – | – | – | (comp 6.68e+03) | – | – | (comp 588) | (comp 490) |
| 0.001 | 1024 | – | – | – | – | (comp 2.75e+04) | – | – | (comp 572) | (comp 482) |
| 0.001 | 2048 | – | (comp 237) | – | – | (comp 1.116e+05) | – | – | (comp 677) | (comp 579) |
| 1e-06 | 256 | – | (comp 362) | (comp 1.43e+03) | (comp 5.12e+03) | (comp 1.6e+03) | (comp 2.64e+03) | (comp 822) | (comp 3.05e+03) | (comp 1.98e+03) |
| 1e-06 | 512 | 1186 | 2.89 | 0.709 | 0.216 | 0.176 | 0.391 | 1.16 | 0.358 | 0.567 |
| 1e-06 | 1024 | 1462 | 3.01 | 0.701 | 0.27 | 0.053 | 0.469 | 1.35 | 0.437 | 0.696 |
| 1e-06 | 2048 | 1846 | 2.26 | 0.707 | 0.28 | 0.0165 | 0.613 | 1.78 | 0.451 | 0.719 |
| 1e-08 | 256 | 869 | 0.501 | 0.14 | 0.051 | 0.538 | 0.161 | 0.38 | 0.0823 | 0.232 |
| 1e-08 | 512 | 1027 | 0.521 | 0.139 | 0.0541 | 0.152 | 0.156 | 0.339 | 0.0893 | 0.25 |
| 1e-08 | 1024 | 1369 | 0.587 | 0.147 | 0.074 | 0.0495 | 0.207 | 0.405 | 0.115 | 0.325 |
| 1e-08 | 2048 | 1604 | 0.596 | 0.146 | 0.0719 | 0.0143 | 0.244 | 0.497 | 0.11 | 0.305 |

**Transport by a varying velocity with nonlinear diffusion, n = 3** (M = 256, 512, 1024, 2048)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 94.9) | (comp 589) | (comp 2.06e+03) | (comp 9.46e+03) | (comp 2.72e+03) | (comp 1.17e+03) | (comp 972) | (comp 888) |
| 0.001 | 512 | – | (comp 183) | (comp 694) | (comp 2.27e+03) | (comp 3.91e+04) | (comp 3.37e+03) | (comp 1.58e+03) | (comp 1.05e+03) | (comp 974) |
| 0.001 | 1024 | – | – | (comp 830) | (comp 2.21e+03) | (comp 1.592e+05) | (comp 3.36e+03) | (comp 1.64e+03) | (comp 1.01e+03) | (comp 968) |
| 0.001 | 2048 | – | – | (comp 923) | (comp 2.55e+03) | (comp 6.439e+05) | (comp 3.07e+03) | (comp 1.44e+03) | (comp 1.17e+03) | (comp 1.16e+03) |
| 1e-06 | 256 | – | (comp 830) | (comp 3.64e+03) | (comp 7.46e+03) | (comp 9.51e+03) | (comp 9.51e+03) | (comp 5.73e+03) | (comp 4.52e+03) | (comp 3.64e+03) |
| 1e-06 | 512 | – | (comp 947) | (comp 4.3e+03) | (comp 8.16e+03) | (comp 3.92e+04) | (comp 1.12e+04) | (comp 7.6e+03) | (comp 5.08e+03) | (comp 4.02e+03) |
| 1e-06 | 1024 | – | – | (comp 5.41e+03) | (comp 8e+03) | (comp 1.594e+05) | (comp 1.19e+04) | (comp 7.91e+03) | (comp 5.12e+03) | (comp 3.98e+03) |
| 1e-06 | 2048 | – | – | (comp 6.38e+03) | (comp 9.66e+03) | (comp 6.443e+05) | (comp 1.12e+04) | (comp 7.13e+03) | (comp 6.06e+03) | (comp 4.81e+03) |
| 1e-08 | 256 | 1965 | 0.475 | 0.121 | 0.0788 | 0.205 | 0.111 | 0.191 | 0.134 | 0.335 |
| 1e-08 | 512 | 2898 | 0.613 | 0.152 | 0.103 | 0.0736 | 0.132 | 0.197 | 0.177 | 0.447 |
| 1e-08 | 1024 | 3734 | 0.667 | 0.156 | 0.134 | 0.0234 | 0.163 | 0.231 | 0.228 | 0.562 |
| 1e-08 | 2048 | 5116 | 0.791 | 0.182 | 0.151 | 0.00793 | 0.234 | 0.335 | 0.254 | 0.622 |

**Fisher-KPP reaction-diffusion front** (M = 256, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 96.8) | (comp 335) | (comp 2.52e+03) | (comp 181) | (comp 4.03e+03) | (comp 3.25e+03) | (comp 1.62e+03) | (comp 1.04e+03) |
| 0.001 | 1024 | – | (comp 139) | (comp 505) | (comp 2.9e+03) | (comp 3.29e+03) | (comp 4.36e+03) | (comp 3.67e+03) | (comp 1.9e+03) | (comp 1.25e+03) |
| 1e-06 | 256 | 1119 | 1.31 | 0.379 | 0.108 | 3.83 | 0.0872 | 0.168 | 0.146 | 0.289 |
| 1e-06 | 1024 | 1794 | 1.46 | 0.403 | 0.139 | 0.545 | 0.128 | 0.22 | 0.181 | 0.36 |
| 1e-08 | 256 | 3307 | 0.736 | 0.213 | 0.0858 | 2.3 | 0.0995 | 0.21 | 0.116 | 0.404 |
| 1e-08 | 1024 | 5293 | 0.821 | 0.226 | 0.108 | 1.6 | 0.145 | 0.274 | 0.138 | 0.48 |

**Buckley-Leverett two-phase flow, T = 0.25** (M = 256, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 78) | (comp 229) | (comp 1.74e+03) | (comp 103) | (comp 2.93e+03) | (comp 3.81e+03) | (comp 882) | (comp 894) |
| 0.001 | 1024 | – | (comp 114) | (comp 371) | (comp 2.24e+03) | (comp 1.67e+03) | (comp 5.59e+03) | (comp 6.73e+03) | (comp 1.18e+03) | (comp 1.2e+03) |
| 1e-06 | 256 | 1618 | 2.01 | 0.685 | 0.183 | 5.58 | 0.226 | 0.365 | 0.262 | 0.427 |
| 1e-06 | 1024 | 2926 | 2.46 | 0.754 | 0.238 | 1.74 | 0.213 | 0.259 | 0.36 | 0.536 |
| 1e-08 | 256 | 2346 | 0.616 | 0.21 | 0.0751 | 1.76 | 0.157 | 0.313 | 0.116 | 0.342 |
| 1e-08 | 1024 | 4166 | 0.735 | 0.226 | 0.0947 | 2.48 | 0.158 | 0.256 | 0.135 | 0.427 |

**Buckley-Leverett two-phase flow, longer window T = 0.5** (M = 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 1024 | – | (comp 248) | (comp 807) | (comp 5.18e+03) | (comp 3.37e+03) | (comp 1.28e+04) | (comp 1.6e+04) | (comp 2.51e+03) | (comp 2.83e+03) |
| 1e-06 | 1024 | 6415 | 2.6 | 0.798 | 0.258 | 1.9 | 0.223 | 0.251 | 0.394 | 0.587 |
| 1e-08 | 1024 | – | – | – | – | (comp 3.38e+03) | (comp 5.44e+04) | – | – | – |

**Buckley-Leverett, low diffusion, sharp fronts** (M = 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 1024 | – | (comp 275) | (comp 897) | (comp 5.63e+03) | (comp 690) | (comp 1.24e+04) | (comp 1.61e+04) | (comp 2.69e+03) | (comp 3.11e+03) |
| 1e-06 | 1024 | 8562 | 3.37 | 1.03 | 0.329 | 12.3 | 0.345 | 0.436 | 0.471 | 0.739 |
| 1e-08 | 1024 | – | – | – | – | – | – | – | – | – |

**Zeldovich combustion front** (M = 256, 1024)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 144) | (comp 510) | (comp 2.05e+03) | (comp 183) | (comp 6.28e+03) | (comp 3.8e+03) | (comp 1.02e+03) | (comp 814) |
| 0.001 | 1024 | – | (comp 228) | (comp 830) | (comp 2.35e+03) | (comp 3.29e+03) | (comp 8.69e+03) | (comp 5.88e+03) | (comp 1.22e+03) | (comp 983) |
| 1e-06 | 256 | 1386 | 0.866 | 0.245 | 0.153 | 4.71 | 0.105 | 0.167 | 0.221 | 0.384 |
| 1e-06 | 1024 | 2382 | 0.938 | 0.258 | 0.212 | 0.723 | 0.124 | 0.186 | 0.293 | 0.508 |
| 1e-08 | 256 | 2591 | 0.344 | 0.0973 | 0.0792 | 1.87 | 0.0926 | 0.154 | 0.114 | 0.353 |
| 1e-08 | 1024 | 4495 | 0.376 | 0.104 | 0.108 | 1.36 | 0.117 | 0.17 | 0.145 | 0.441 |

**Zeldovich combustion front, stiff reaction r = 40** (M = 256)

| ε | M | HERM cost at ε | ÷ ARK3 | ÷ ARK3-NI | ÷ SDIRK3 | ÷ SSPRK3 | ÷ ETDRK4 | ÷ EXPRB43 | ÷ ROS3P | ÷ BDF4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 256 | – | (comp 294) | (comp 1.04e+03) | (comp 5.09e+03) | (comp 205) | (comp 1.17e+04) | (comp 7.92e+03) | (comp 2.53e+03) | (comp 2.1e+03) |
| 1e-06 | 256 | 2950 | 0.922 | 0.26 | 0.147 | 4.5 | 0.118 | 0.197 | 0.225 | 0.375 |
| 1e-08 | 256 | – | – | – | – | – | – | – | – | – |

## (d) Cost against wall: where they disagree, and why

Exact L2 pairs at ok rungs with both ratios: 2362. Cost ratio and wall ratio fall on opposite sides of 1 in 540 of them; 28 of those agree again once the start is put back into both costs (the wall always contains the start).

**Why they disagree.**

The disagreement goes almost entirely one way: 539 of the 540 disagreeing pairs have HERM cheaper in f-eq but slower in wall time. There are three causes, in order of size.

1. **Per priced f-eq, HERM's timed run is slower than the comparators', and the gap grows with M.**
   - In the seconds-per-f-eq table below, HERM against the comparator has a median of about 1.2–1.3 at M ≤ 512 and 4.2–4.9 at M ≥ 1024.
   - HERM's own wall per f-eq (start included) rises about 5× from M 256 to 2048: 3.3e-4 to 1.6e-3 s. ARK3's rises about 2.4×.
   - At M ≥ 1024, HERM's wall per f-eq correlates with the share of its error-estimate component (+0.89 to +0.92 over the rungs with Nt ≥ 32).
   - The cost prices each operation in an isolated loop on a warm cache. HERM's real run interleaves many vector, complex-solve and Woodbury operations, and also does unpriced bookkeeping (norms, stop tests: 0.7–1.5 % of the cost when priced).
   - This is the likely gap. It is a hypothesis: no per-component timer was run.
2. **The start.** The wall always contains the start; the headline cost does not. This explains only 28 of the 540 disagreements, but it is the whole gap on the coarse rungs.
   - Row: heater n = 0.7, M 2048, Nt 4 against SSPRK3. Cost ratio 1.2e-4, with start 9.4e-4, wall 5.0e-3.
3. **Concurrency.** Every run was one single-threaded worker among 16 on the node, while the prices were measured in their own stage. Memory-bandwidth contention at large M slows every scheme against its prices. It should hit HERM harder if HERM has the larger working set; this is not measured.

The f-eq cost is the counted measure. The wall is reported beside it and is never used as the cost.


| comparator | pairs | cost < 1 but wall > 1 | cost > 1 but wall < 1 | wall ratio ÷ cost ratio: min – max | wall ratio ÷ with-start cost ratio: min – max |
|---|---|---|---|---|---|
| ARK3 | 303 | 100 | 0 | 0.714 – 78.8 | 0.974 – 11.4 |
| ARK3-NI | 303 | 32 | 0 | 0.723 – 46.4 | 0.729 – 9.88 |
| SDIRK3 | 303 | 34 | 0 | 0.982 – 44 | 0.957 – 9.33 |
| SSPRK3 | 280 | 82 | 0 | 1.47 – 178 | 1.24 – 24.2 |
| ETDRK4 | 291 | 32 | 1 | 0.703 – 55.9 | 0.711 – 10.1 |
| EXPRB43 | 279 | 48 | 0 | 0.844 – 52.8 | 1.01 – 11.5 |
| ROS3P | 303 | 82 | 0 | 1.03 – 45.4 | 0.877 – 9.12 |
| BDF4 | 300 | 129 | 0 | 1.1 – 63 | 0.991 – 8.79 |

Disagreeing pairs, per (case, M, comparator): HERM rung Nt (cost ratio / with-start cost ratio / wall ratio).

| case | M | comparator | rungs |
|---|---|---|---|
| Cubic-flux transport | 256 | ARK3 | 12 (0.804 / 0.98 / 1.37) |
| Cubic-flux transport | 256 | SSPRK3 | 32 (0.824 / 0.968 / 1.99), 128 (0.903 / 0.939 / 2.24) |
| Cubic-flux transport | 1024 | ARK3 | 16 (0.743 / 0.873 / 4.73), 32 (0.329 / 0.38 / 3), 128 (0.36 / 0.372 / 3.86) |
| Cubic-flux transport | 1024 | ARK3-NI | 12 (0.335 / 0.398 / 1.76), 16 (0.227 / 0.267 / 1.35), 128 (0.11 / 0.114 / 1.01) |
| Cubic-flux transport | 1024 | SDIRK3 | 8 (0.875 / 0.851 / 1.65) |
| Cubic-flux transport | 1024 | SSPRK3 | 12 (0.432 / 0.566 / 3.74), 16 (0.469 / 0.584 / 4.42), 32 (0.617 / 0.724 / 7.24) |
| Cubic-flux transport | 1024 | ETDRK4 | 12 (0.343 / 0.378 / 1.67), 16 (0.271 / 0.298 / 1.5), 32 (0.167 / 0.186 / 1.23), 128 (0.238 / 0.241 / 2.11) |
| Cubic-flux transport | 1024 | EXPRB43 | 12 (0.569 / 0.512 / 2.43), 16 (0.46 / 0.435 / 2.37), 32 (0.306 / 0.314 / 2.28), 128 (0.43 / 0.421 / 4.11) |
| Cubic-flux transport | 1024 | ROS3P | 12 (0.219 / 0.275 / 1.2) |
| Cubic-flux transport | 1024 | BDF4 | 12 (0.484 / 0.639 / 2.84), 16 (0.389 / 0.488 / 2.5), 32 (0.231 / 0.273 / 1.81), 128 (0.331 / 0.345 / 3.02) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | ARK3 | 4 (0.258 / 1.43 / 1.78), 8 (0.484 / 1.02 / 1.49), 16 (0.485 / 0.699 / 1.09) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | SSPRK3 | 128 (0.439 / 0.474 / 1.01), 256 (0.588 / 0.612 / 1.15) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | ROS3P | 4 (0.169 / 0.962 / 1.09) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | ARK3 | 4 (0.0298 / 0.218 / 1.34), 8 (0.134 / 0.309 / 1.89), 16 (0.337 / 0.488 / 2.86), 32 (0.41 / 0.493 / 2.79), 64 (0.237 / 0.267 / 1.78), 128 (0.138 / 0.148 / 1.13) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | SDIRK3 | 4 (0.0405 / 0.243 / 1.24), 8 (0.101 / 0.217 / 1.08) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | EXPRB43 | 4 (0.0311 / 0.132 / 1.12), 8 (0.0689 / 0.127 / 1.05) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | ROS3P | 4 (0.178 / 0.989 / 4.61), 8 (0.339 / 0.707 / 3.75), 16 (0.345 / 0.493 / 2.56), 32 (0.273 / 0.329 / 1.62), 64 (0.158 / 0.178 / 1.02) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | BDF4 | 4 (0.0712 / 0.549 / 3), 8 (0.174 / 0.422 / 2.35), 16 (0.255 / 0.388 / 2.1), 32 (0.344 / 0.425 / 2.11), 64 (0.275 / 0.312 / 1.81), 128 (0.217 / 0.234 / 1.29), 256 (0.182 / 0.189 / 1.17) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | ARK3 | 32 (0.332 / 0.4 / 1.67), 64 (0.24 / 0.27 / 1.14) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | ROS3P | 4 (0.179 / 0.984 / 3.17), 8 (0.347 / 0.726 / 2.39), 16 (0.354 / 0.502 / 1.57), 32 (0.28 / 0.337 / 1.18) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | BDF4 | 4 (0.0739 / 0.562 / 2.32), 8 (0.187 / 0.453 / 1.69), 16 (0.27 / 0.408 / 1.27), 32 (0.355 / 0.437 / 1.6), 64 (0.282 / 0.32 / 1.18) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | ARK3 | 4 (0.158 / 1.04 / 1.33), 8 (0.547 / 1.15 / 1.47) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | SSPRK3 | 256 (0.54 / 0.562 / 1.32) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | ROS3P | 4 (0.198 / 1.15 / 1.28) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | ROS3P | 4 (0.2 / 1.13 / 1.08) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ARK3 | 4 (0.0207 / 0.213 / 1.63), 8 (0.0942 / 0.223 / 1.8), 16 (0.241 / 0.356 / 2.83), 32 (0.414 / 0.499 / 3.91), 64 (0.292 / 0.321 / 2.54), 128 (0.14 / 0.15 / 1.65) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ARK3-NI | 4 (0.0365 / 0.284 / 1.7) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | SDIRK3 | 4 (0.0452 / 0.352 / 1.99), 8 (0.098 / 0.213 / 1.25), 16 (0.133 / 0.193 / 1.11) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | EXPRB43 | 4 (0.0275 / 0.171 / 1.15) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ROS3P | 4 (0.21 / 1.54 / 8.33), 8 (0.362 / 0.759 / 4.4), 16 (0.336 / 0.483 / 3.01), 32 (0.262 / 0.317 / 1.93), 64 (0.184 / 0.203 / 1.23) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | BDF4 | 4 (0.0748 / 0.798 / 4.3), 8 (0.18 / 0.442 / 2.75), 16 (0.231 / 0.352 / 2.15), 32 (0.321 / 0.397 / 2.44), 64 (0.331 / 0.368 / 2.26), 128 (0.221 / 0.238 / 2.08), 256 (0.183 / 0.19 / 1.61) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | ARK3 | 32 (0.242 / 0.293 / 1.64), 64 (0.295 / 0.325 / 1.79), 128 (0.145 / 0.155 / 1.09) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | SDIRK3 | 4 (0.05 / 0.294 / 1.18) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | ROS3P | 4 (0.212 / 1.18 / 5.17), 8 (0.371 / 0.764 / 3.53), 16 (0.345 / 0.494 / 2.4), 32 (0.269 / 0.324 / 1.55) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | BDF4 | 4 (0.0803 / 0.652 / 2.73), 8 (0.193 / 0.466 / 2.05), 16 (0.246 / 0.374 / 1.57), 32 (0.335 / 0.412 / 1.71), 64 (0.342 / 0.379 / 1.57), 128 (0.231 / 0.248 / 1.31), 256 (0.225 / 0.234 / 1.28) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | ARK3 | 32 (0.682 / 0.813 / 1.08) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | ROS3P | 4 (0.198 / 1.52 / 1.33) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | ROS3P | 4 (0.2 / 1.49 / 1.42) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | ARK3 | 32 (0.16 / 0.196 / 1.53), 64 (0.337 / 0.371 / 2.69), 128 (0.305 / 0.32 / 2.41), 256 (0.189 / 0.194 / 1.46) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | ARK3-NI | 16 (0.14 / 0.191 / 1.17) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | SDIRK3 | 4 (0.0271 / 0.202 / 1.09), 8 (0.0896 / 0.196 / 1.02), 16 (0.191 / 0.259 / 1.54), 32 (0.191 / 0.228 / 1.36), 64 (0.182 / 0.199 / 1.09) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | ROS3P | 4 (0.21 / 1.51 / 7.29), 8 (0.355 / 0.766 / 3.93), 16 (0.657 / 0.881 / 5.39), 32 (0.442 / 0.527 / 3.36), 64 (0.258 / 0.284 / 1.69), 128 (0.159 / 0.167 / 1.02) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | BDF4 | 4 (0.0457 / 0.479 / 2.65), 8 (0.143 / 0.349 / 1.89), 16 (0.302 / 0.448 / 2.74), 32 (0.374 / 0.462 / 2.91), 64 (0.361 / 0.402 / 2.36), 128 (0.457 / 0.483 / 2.98), 256 (0.407 / 0.419 / 2.59) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | ARK3 | 128 (0.309 / 0.324 / 1.63), 256 (0.194 / 0.199 / 1.01) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | SDIRK3 | 16 (0.218 / 0.291 / 1.05) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | ROS3P | 4 (0.212 / 1.48 / 4.51), 8 (0.364 / 0.977 / 3.3), 16 (0.674 / 0.896 / 3.17), 32 (0.454 / 0.539 / 2), 64 (0.265 / 0.291 / 1.06) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | BDF4 | 4 (0.0515 / 0.524 / 1.89), 8 (0.16 / 0.488 / 1.9), 16 (0.338 / 0.496 / 2.06), 32 (0.406 / 0.499 / 2.15), 64 (0.388 / 0.43 / 1.86), 128 (0.475 / 0.501 / 2.2), 256 (0.422 / 0.433 / 1.93) |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | ARK3 | 4 (0.208 / 1.14 / 1.55), 8 (0.317 / 0.67 / 1.04) |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | SSPRK3 | 32 (0.328 / 0.426 / 1.04), 64 (0.651 / 0.748 / 1.89) |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | ARK3 | 4 (0.215 / 1.16 / 1.6) |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | SSPRK3 | 256 (0.609 / 0.628 / 1.68) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ARK3 | 4 (0.105 / 0.658 / 6.63), 8 (0.338 / 0.696 / 6.1), 16 (0.381 / 0.573 / 5.37), 32 (0.39 / 0.488 / 4.96), 64 (0.358 / 0.405 / 4.43), 128 (0.297 / 0.315 / 3.55), 256 (0.227 / 0.234 / 2.67) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ARK3-NI | 4 (0.0389 / 0.207 / 1.59), 8 (0.0648 / 0.134 / 1.06) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | SDIRK3 | 4 (0.0413 / 0.224 / 1.77), 8 (0.0858 / 0.177 / 1.21), 16 (0.109 / 0.163 / 1.14), 32 (0.121 / 0.152 / 1.1), 64 (0.126 / 0.143 / 1.1) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | SSPRK3 | 64 (0.0388 / 0.0445 / 1.06), 128 (0.0771 / 0.0823 / 1.95), 256 (0.154 / 0.159 / 3.84) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ETDRK4 | 64 (0.106 / 0.113 / 1.12), 128 (0.122 / 0.125 / 1.25), 256 (0.122 / 0.123 / 1.25) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | EXPRB43 | 32 (0.0877 / 0.0989 / 1.07), 64 (0.12 / 0.128 / 1.42), 128 (0.144 / 0.148 / 1.64), 256 (0.138 / 0.14 / 1.61) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ROS3P | 4 (0.117 / 0.697 / 5.32), 8 (0.191 / 0.41 / 2.99), 16 (0.218 / 0.335 / 2.48), 32 (0.227 / 0.287 / 2.22), 64 (0.209 / 0.237 / 1.93), 128 (0.174 / 0.185 / 1.54), 256 (0.134 / 0.137 / 1.17) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | BDF4 | 4 (0.0629 / 0.473 / 3.96), 8 (0.136 / 0.318 / 2.34), 16 (0.188 / 0.303 / 2.3), 32 (0.236 / 0.306 / 2.45), 64 (0.264 / 0.304 / 2.55), 128 (0.274 / 0.292 / 2.5), 256 (0.265 / 0.273 / 2.37) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ARK3 | 4 (0.0324 / 0.227 / 1.87), 8 (0.151 / 0.33 / 2.24), 16 (0.32 / 0.485 / 3.43), 32 (0.395 / 0.492 / 3.64), 64 (0.362 / 0.409 / 3.13), 128 (0.301 / 0.318 / 2.53), 256 (0.225 / 0.232 / 1.67) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ARK3-NI | 4 (0.0389 / 0.204 / 1.48) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | SDIRK3 | 4 (0.0413 / 0.221 / 1.48) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | EXPRB43 | 64 (0.171 / 0.182 / 1.06), 128 (0.198 / 0.203 / 1.19), 256 (0.178 / 0.18 / 1.08) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ROS3P | 4 (0.115 / 0.676 / 3.71), 8 (0.188 / 0.4 / 1.81), 16 (0.214 / 0.327 / 1.6), 32 (0.222 / 0.281 / 1.44), 64 (0.205 / 0.232 / 1.18), 128 (0.171 / 0.181 / 1) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | BDF4 | 4 (0.0631 / 0.468 / 2.81), 8 (0.135 / 0.314 / 1.54), 16 (0.187 / 0.301 / 1.56), 32 (0.235 / 0.303 / 1.64), 64 (0.262 / 0.3 / 1.92), 128 (0.271 / 0.289 / 1.9), 256 (0.258 / 0.266 / 1.71) |
| Viscous Burgers, decaying sine wave | 256 | ARK3 | 64 (0.848 / 0.878 / 1.29) |
| Viscous Burgers, decaying sine wave | 256 | SSPRK3 | 128 (0.705 / 0.732 / 1.87), 256 (0.751 / 0.766 / 1.98), 512 (0.482 / 0.487 / 1.27) |
| Viscous Burgers, decaying sine wave | 256 | EXPRB43 | 32 (0.773 / 0.742 / 1.42) |
| Viscous Burgers, decaying sine wave | 256 | ROS3P | 32 (0.788 / 0.793 / 1.01) |
| Viscous Burgers, decaying sine wave | 512 | ARK3 | 64 (0.882 / 0.912 / 1.28) |
| Viscous Burgers, decaying sine wave | 512 | SSPRK3 | 64 (0.515 / 0.541 / 1.34), 128 (0.641 / 0.664 / 1.7), 256 (0.835 / 0.85 / 2.17), 512 (0.53 / 0.536 / 1.38) |
| Viscous Burgers, decaying sine wave | 512 | ETDRK4 | 32 (0.801 / 0.791 / 1.04) |
| Viscous Burgers, decaying sine wave | 512 | EXPRB43 | 32 (0.884 / 0.845 / 1.32) |
| Viscous Burgers, decaying sine wave | 512 | ROS3P | 32 (0.911 / 0.921 / 1.04) |
| Viscous Burgers, decaying sine wave | 1024 | ARK3 | 128 (0.357 / 0.369 / 2.67), 256 (0.385 / 0.391 / 3.79), 512 (0.24 / 0.243 / 2.49) |
| Viscous Burgers, decaying sine wave | 1024 | ARK3-NI | 64 (0.302 / 0.313 / 1.37) |
| Viscous Burgers, decaying sine wave | 1024 | SDIRK3 | 32 (0.623 / 0.625 / 1.36) |
| Viscous Burgers, decaying sine wave | 1024 | SSPRK3 | 32 (0.393 / 0.406 / 1.71), 64 (0.17 / 0.179 / 1.64), 128 (0.201 / 0.209 / 2.73), 256 (0.275 / 0.281 / 4.98), 512 (0.495 / 0.5 / 9.47) |
| Viscous Burgers, decaying sine wave | 1024 | ETDRK4 | 256 (0.166 / 0.168 / 1.2), 512 (0.14 / 0.141 / 1.08) |
| Viscous Burgers, decaying sine wave | 1024 | EXPRB43 | 64 (0.374 / 0.37 / 1.76), 128 (0.224 / 0.226 / 1.52), 256 (0.262 / 0.261 / 2.38), 512 (0.219 / 0.219 / 2.16) |
| Viscous Burgers, decaying sine wave | 1024 | ROS3P | 32 (0.986 / 1 / 2.15) |
| Viscous Burgers, decaying sine wave | 1024 | BDF4 | 64 (0.454 / 0.479 / 2.17), 128 (0.183 / 0.19 / 1.26), 256 (0.139 / 0.142 / 1.25) |
| Viscous Burgers, decaying sine wave | 2048 | ARK3 | 128 (0.424 / 0.438 / 2.24), 256 (0.4 / 0.409 / 2.65), 512 (0.248 / 0.251 / 1.67) |
| Viscous Burgers, decaying sine wave | 2048 | SDIRK3 | 32 (0.674 / 0.675 / 1.09) |
| Viscous Burgers, decaying sine wave | 2048 | SSPRK3 | 256 (0.0805 / 0.0826 / 1.06), 512 (0.147 / 0.149 / 2.04) |
| Viscous Burgers, decaying sine wave | 2048 | EXPRB43 | 64 (0.472 / 0.459 / 1.21), 128 (0.284 / 0.283 / 1.07), 256 (0.298 / 0.295 / 1.48), 512 (0.225 / 0.225 / 1.23) |
| Viscous Burgers, decaying sine wave | 2048 | BDF4 | 64 (0.512 / 0.539 / 1.59), 128 (0.278 / 0.289 / 1.24), 256 (0.279 / 0.287 / 1.63) |
| Viscous Burgers, steep shock | 512 | ARK3 | 48 (0.699 / 0.728 / 1.01) |
| Viscous Burgers, steep shock | 512 | SSPRK3 | 24 (0.804 / 0.855 / 2.07), 32 (0.681 / 0.725 / 1.76), 48 (0.747 / 0.787 / 1.92), 64 (0.815 / 0.852 / 2.03) |
| Viscous Burgers, steep shock | 1024 | ARK3 | 48 (0.748 / 0.781 / 3.55), 64 (0.514 / 0.534 / 2.7) |
| Viscous Burgers, steep shock | 1024 | ARK3-NI | 24 (0.752 / 0.766 / 1.9), 32 (0.404 / 0.419 / 1.32) |
| Viscous Burgers, steep shock | 1024 | SSPRK3 | 24 (0.248 / 0.264 / 1.37), 32 (0.212 / 0.226 / 1.48), 48 (0.232 / 0.246 / 2.04), 64 (0.254 / 0.266 / 2.44) |
| Viscous Burgers, steep shock | 1024 | EXPRB43 | 24 (0.359 / 0.353 / 1.02), 48 (0.256 / 0.259 / 1.14), 64 (0.237 / 0.24 / 1.17) |
| Viscous Burgers, steep shock | 1024 | ROS3P | 24 (0.461 / 0.48 / 1.28) |
| Viscous Burgers, steep shock | 1024 | BDF4 | 24 (0.722 / 0.77 / 2.08), 32 (0.456 / 0.488 / 1.62), 48 (0.502 / 0.532 / 2.2), 64 (0.415 / 0.436 / 2.02) |
| Burgers with bistable reaction, two fronts | 256 | ARK3 | 128 (0.804 / 0.816 / 1.13) |
| Burgers with bistable reaction, two fronts | 256 | ROS3P | 48 (0.993 / 1 / 1.25) |
| Burgers with bistable reaction, two fronts | 1024 | ARK3 | 128 (0.891 / 0.903 / 3.37), 160 (0.661 / 0.67 / 2.14), 192 (0.582 / 0.589 / 1.74) |
| Burgers with bistable reaction, two fronts | 1024 | ARK3-NI | 64 (0.598 / 0.603 / 1.35) |
| Burgers with bistable reaction, two fronts | 1024 | SSPRK3 | 48 (0.525 / 0.54 / 1.59), 64 (0.386 / 0.396 / 1.56), 80 (0.378 / 0.387 / 1.66), 96 (0.38 / 0.389 / 1.78), 128 (0.401 / 0.409 / 2.1), 160 (0.433 / 0.441 / 1.97), 192 (0.522 / 0.529 / 2.16) |
| Burgers with bistable reaction, two fronts | 1024 | ROS3P | 64 (0.588 / 0.595 / 1.5), 80 (0.421 / 0.427 / 1.19) |
| Burgers with bistable reaction, two fronts | 1024 | BDF4 | 64 (0.668 / 0.685 / 1.73), 80 (0.528 / 0.541 / 1.48), 96 (0.434 / 0.444 / 1.3), 128 (0.502 / 0.513 / 1.69), 160 (0.429 / 0.437 / 1.25), 192 (0.432 / 0.439 / 1.14) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ARK3 | 128 (0.718 / 0.73 / 2.72) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ARK3-NI | 64 (0.696 / 0.703 / 1.7), 96 (0.344 / 0.349 / 1.02) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | SDIRK3 | 48 (0.515 / 0.516 / 1) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | SSPRK3 | 48 (0.518 / 0.529 / 1.56), 64 (0.38 / 0.39 / 1.5), 96 (0.375 / 0.384 / 1.79), 128 (0.398 / 0.407 / 2.16) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ETDRK4 | 48 (0.512 / 0.497 / 1.01) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ROS3P | 48 (0.929 / 0.934 / 1.81), 64 (0.49 / 0.498 / 1.25) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | BDF4 | 64 (0.62 / 0.637 / 1.59), 96 (0.617 / 0.633 / 1.94), 128 (0.485 / 0.497 / 1.74) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | SSPRK3 | 8 (0.741 / 1.65 / 2.76), 128 (0.643 / 0.694 / 1.29) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | SSPRK3 | 8 (0.766 / 1.27 / 1.57), 128 (0.745 / 0.803 / 1.1) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | BDF4 | 16 (0.871 / 0.957 / 1.18) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ARK3 | 32 (0.8 / 0.907 / 4.78), 64 (0.383 / 0.432 / 2.94), 128 (0.229 / 0.246 / 1.7), 256 (0.145 / 0.15 / 1.08) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ARK3-NI | 16 (0.906 / 0.921 / 1.86) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | SDIRK3 | 16 (0.561 / 0.573 / 1.41) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | SSPRK3 | 32 (0.556 / 0.648 / 4.63), 64 (0.679 / 0.77 / 7.08), 128 (0.821 / 0.883 / 8.22), 256 (0.52 / 0.539 / 5.27) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ETDRK4 | 32 (0.754 / 0.794 / 3.13), 64 (0.472 / 0.511 / 2.61), 128 (0.377 / 0.398 / 2.08), 256 (0.331 / 0.34 / 1.93) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | ROS3P | 16 (0.861 / 0.891 / 2.22), 32 (0.195 / 0.225 / 1.1) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | BDF4 | 32 (0.309 / 0.363 / 1.77), 64 (0.189 / 0.217 / 1.36) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ARK3 | 32 (0.846 / 0.959 / 3.14), 64 (0.477 / 0.527 / 2.12), 128 (0.248 / 0.266 / 1.26) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ARK3-NI | 16 (0.674 / 0.699 / 1.11) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | SSPRK3 | 64 (0.233 / 0.26 / 1.31), 128 (0.353 / 0.381 / 2.27), 256 (0.65 / 0.673 / 4.17) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ETDRK4 | 32 (0.804 / 0.842 / 1.98), 64 (0.6 / 0.635 / 1.87), 128 (0.415 / 0.437 / 1.5), 256 (0.36 / 0.369 / 1.34) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | ROS3P | 16 (0.624 / 0.659 / 1.38) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | BDF4 | 16 (0.957 / 1.04 / 2.21), 32 (0.289 / 0.339 / 1.21) |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | ARK3 | 4 (0.242 / 1.19 / 1.16), 16 (0.54 / 0.775 / 1.01) |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | SSPRK3 | 4 (0.588 / 2.93 / 3.94), 8 (0.741 / 1.65 / 2.78), 128 (0.649 / 0.7 / 1.26) |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | SSPRK3 | 8 (0.514 / 0.863 / 1.23), 128 (0.745 / 0.803 / 1.41) |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | ETDRK4 | 16 (1.17 / 1.15 / 0.821) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ARK3 | 32 (0.782 / 0.89 / 4.49), 64 (0.385 / 0.434 / 2.94), 128 (0.23 / 0.247 / 1.86), 256 (0.146 / 0.151 / 1.24) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ARK3-NI | 16 (0.853 / 0.87 / 1.54) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | SDIRK3 | 16 (0.532 / 0.545 / 1.09) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | SSPRK3 | 16 (0.992 / 1.06 / 3.39), 32 (0.383 / 0.449 / 3.31), 64 (0.475 / 0.54 / 5.37), 128 (0.813 / 0.875 / 9.02), 256 (0.521 / 0.54 / 6.48) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ETDRK4 | 32 (0.706 / 0.75 / 2.53), 64 (0.459 / 0.498 / 2.28), 128 (0.37 / 0.391 / 1.99), 256 (0.326 / 0.335 / 1.96) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | ROS3P | 16 (0.813 / 0.845 / 1.72), 32 (0.19 / 0.22 / 1.02) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | BDF4 | 32 (0.302 / 0.356 / 1.58), 64 (0.186 / 0.213 / 1.32), 128 (0.152 / 0.165 / 1.15), 256 (0.133 / 0.138 / 1.05) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ARK3 | 32 (0.832 / 0.946 / 3.46), 64 (0.471 / 0.522 / 2.31), 128 (0.249 / 0.267 / 1.42) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ARK3-NI | 16 (0.744 / 0.765 / 1.32) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | SDIRK3 | 16 (0.461 / 0.475 / 1.02) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | SSPRK3 | 64 (0.162 / 0.182 / 1.14), 128 (0.249 / 0.269 / 2.03), 256 (0.462 / 0.479 / 3.96) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ETDRK4 | 32 (0.747 / 0.789 / 1.88), 64 (0.571 / 0.606 / 1.74), 128 (0.408 / 0.429 / 1.49), 256 (0.353 / 0.362 / 1.42) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | ROS3P | 16 (0.691 / 0.724 / 1.5) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | BDF4 | 32 (0.282 / 0.333 / 1.27), 64 (0.192 / 0.216 / 1.02) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | SSPRK3 | 32 (0.578 / 0.66 / 1.28), 64 (0.527 / 0.577 / 1.09), 128 (0.549 / 0.587 / 1.11) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | BDF4 | 8 (0.897 / 1.05 / 1.28) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | ARK3 | 32 (0.518 / 0.582 / 2.41), 64 (0.25 / 0.271 / 1.45), 128 (0.266 / 0.282 / 1.99) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | SDIRK3 | 8 (0.503 / 0.533 / 1.04) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | ETDRK4 | 8 (0.764 / 0.774 / 1.66), 16 (0.278 / 0.311 / 1.07), 128 (0.167 / 0.174 / 1.23) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | EXPRB43 | 16 (0.635 / 0.569 / 1.95), 32 (0.373 / 0.372 / 1.55), 64 (0.271 / 0.276 / 1.46), 128 (0.306 / 0.307 / 2.15) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | ROS3P | 8 (0.79 / 0.864 / 1.71) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | BDF4 | 16 (0.446 / 0.554 / 1.76), 32 (0.311 / 0.357 / 1.33), 64 (0.195 / 0.214 / 1.03), 128 (0.224 / 0.24 / 1.49) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ARK3 | 32 (0.5 / 0.563 / 1.68), 64 (0.307 / 0.335 / 1.18), 128 (0.287 / 0.304 / 1.41) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | SDIRK3 | 8 (0.548 / 0.602 / 1.02) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | EXPRB43 | 16 (0.817 / 0.764 / 1.53), 32 (0.444 / 0.439 / 1.1), 64 (0.363 / 0.363 / 1.08), 128 (0.373 / 0.369 / 1.51) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ROS3P | 8 (0.86 / 0.972 / 1.65) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | BDF4 | 16 (0.434 / 0.576 / 1.4), 128 (0.228 / 0.243 / 1.19) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | BDF4 | 32 (0.772 / 0.809 / 1.03) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | ARK3 | 64 (0.316 / 0.333 / 1.33), 256 (0.216 / 0.221 / 1.53) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | BDF4 | 32 (0.767 / 0.805 / 1.98), 64 (0.325 / 0.344 / 1.32), 128 (0.217 / 0.227 / 1.12), 256 (0.305 / 0.312 / 2.1) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | ARK3 | 64 (0.358 / 0.378 / 1.05), 256 (0.312 / 0.319 / 1.56) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | BDF4 | 32 (0.81 / 0.862 / 1.81), 64 (0.347 / 0.368 / 1.17), 128 (0.215 / 0.225 / 1.02), 256 (0.379 / 0.389 / 2.14) |
| Fisher-KPP reaction-diffusion front | 1024 | ARK3 | 128 (0.509 / 0.525 / 4.25) |
| Fisher-KPP reaction-diffusion front | 1024 | ARK3-NI | 12 (0.666 / 0.75 / 3.8), 16 (0.386 / 0.455 / 2.42), 32 (0.337 / 0.366 / 2.29), 128 (0.14 / 0.145 / 1) |
| Fisher-KPP reaction-diffusion front | 1024 | SDIRK3 | 8 (0.27 / 0.357 / 1.44) |
| Fisher-KPP reaction-diffusion front | 1024 | SSPRK3 | 8 (0.449 / 0.677 / 4.02), 12 (0.453 / 0.641 / 4.48), 16 (0.553 / 0.729 / 5.47), 32 (0.953 / 1.09 / 9.66) |
| Fisher-KPP reaction-diffusion front | 1024 | ETDRK4 | 8 (0.21 / 0.263 / 1.25), 32 (0.149 / 0.162 / 1.07) |
| Fisher-KPP reaction-diffusion front | 1024 | EXPRB43 | 8 (0.339 / 0.401 / 2), 12 (0.246 / 0.298 / 1.63), 16 (0.215 / 0.255 / 1.47), 32 (0.278 / 0.296 / 2.01), 128 (0.25 / 0.255 / 1.88) |
| Fisher-KPP reaction-diffusion front | 1024 | ROS3P | 8 (0.436 / 0.596 / 2.51), 12 (0.233 / 0.315 / 1.48), 16 (0.176 / 0.226 / 1.12), 32 (0.183 / 0.208 / 1.19) |
| Fisher-KPP reaction-diffusion front | 1024 | BDF4 | 8 (0.71 / 1.07 / 4.47), 12 (0.42 / 0.597 / 2.79), 16 (0.352 / 0.466 / 2.29), 32 (0.42 / 0.483 / 2.76), 128 (0.472 / 0.491 / 3.18) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | ARK3 | 40 (0.96 / 1.01 / 1.37) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | SSPRK3 | 128 (0.709 / 0.739 / 1.63) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | BDF4 | 12 (0.876 / 1.02 / 1.39), 14 (0.715 / 0.837 / 1.19) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ARK3 | 128 (0.277 / 0.287 / 2.03) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ARK3-NI | 20 (0.846 / 0.875 / 2.37), 24 (0.646 / 0.667 / 1.96), 32 (0.452 / 0.47 / 1.51), 40 (0.355 / 0.369 / 1.22) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | SDIRK3 | 10 (0.586 / 0.595 / 1.24), 12 (0.41 / 0.43 / 1.02) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | EXPRB43 | 128 (0.228 / 0.233 / 1.59) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | ROS3P | 12 (0.747 / 0.806 / 2.02), 14 (0.604 / 0.657 / 1.82), 16 (0.459 / 0.505 / 1.47), 20 (0.372 / 0.401 / 1.22), 24 (0.308 / 0.327 / 1.16) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | BDF4 | 12 (0.961 / 1.11 / 2.81), 14 (0.817 / 0.947 / 2.63), 16 (0.683 / 0.787 / 2.3), 20 (0.578 / 0.644 / 2.08), 24 (0.469 / 0.512 / 1.82), 32 (0.416 / 0.448 / 1.71), 40 (0.541 / 0.576 / 2.29), 128 (0.249 / 0.259 / 1.87) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | ARK3-NI | 48 (0.63 / 0.64 / 1.88), 64 (0.435 / 0.443 / 1.35) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | SDIRK3 | 20 (0.728 / 0.724 / 1.41), 24 (0.46 / 0.469 / 1.06) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | ROS3P | 24 (0.875 / 0.9 / 2.04), 32 (0.5 / 0.522 / 1.44), 48 (0.318 / 0.328 / 1.18) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | BDF4 | 32 (0.767 / 0.818 / 2.25), 48 (0.499 / 0.521 / 1.9), 64 (0.431 / 0.447 / 1.63) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ARK3-NI | 48 (0.958 / 0.959 / 2.19), 64 (0.605 / 0.611 / 1.62) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | SDIRK3 | 32 (0.487 / 0.492 / 1.05) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | EXPRB43 | 40 (0.451 / 0.452 / 1.03), 48 (0.451 / 0.449 / 1.12), 64 (0.42 / 0.42 / 1.21) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | ROS3P | 32 (0.854 / 0.869 / 1.87), 40 (0.613 / 0.624 / 1.53), 48 (0.427 / 0.435 / 1.2) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | BDF4 | 40 (0.844 / 0.875 / 2.19), 48 (0.704 / 0.726 / 2.04), 64 (0.525 / 0.54 / 1.72) |
| Zeldovich combustion front | 256 | ARK3 | 16 (0.825 / 0.976 / 1.32) |
| Zeldovich combustion front | 256 | SSPRK3 | 128 (0.641 / 0.668 / 1.35) |
| Zeldovich combustion front | 1024 | ARK3 | 16 (0.886 / 1.03 / 5.29), 32 (0.456 / 0.503 / 2.92), 128 (0.127 / 0.132 / 1.03) |
| Zeldovich combustion front | 1024 | ARK3-NI | 12 (0.352 / 0.412 / 1.69), 16 (0.244 / 0.285 / 1.29) |
| Zeldovich combustion front | 1024 | SDIRK3 | 8 (0.811 / 0.856 / 1.63) |
| Zeldovich combustion front | 1024 | SSPRK3 | 12 (0.664 / 0.848 / 4.77), 16 (0.733 / 0.903 / 5.08) |
| Zeldovich combustion front | 1024 | EXPRB43 | 8 (0.494 / 0.529 / 1.3), 16 (0.18 / 0.208 / 1.04), 32 (0.175 / 0.189 / 1.06), 128 (0.14 / 0.145 / 1.07) |
| Zeldovich combustion front | 1024 | ROS3P | 12 (0.363 / 0.44 / 1.6), 16 (0.275 / 0.329 / 1.32) |
| Zeldovich combustion front | 1024 | BDF4 | 12 (0.615 / 0.789 / 2.87), 16 (0.487 / 0.603 / 2.4), 32 (0.47 / 0.528 / 2.45), 128 (0.265 / 0.276 / 1.72) |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | ARK3 | 32 (0.866 / 0.947 / 1.27) |

**Seconds per f-eq.** For each exact pair: (HERM wall / HERM cost with start) ÷ (comparator wall / comparator cost with start). Above 1 = per priced unit of work, HERM's timed run is slower than the comparator's (Python call overhead on many small vector operations, cache effects); below 1 = faster. Range over the rungs of the cell.

| case | M | ARK3 | ARK3-NI | SDIRK3 | SSPRK3 | ETDRK4 | EXPRB43 | ROS3P | BDF4 |
|---|---|---|---|---|---|---|---|---|---|
| Cubic-flux transport | 256 | 1.3 – 1.6 | 1.1 – 1.2 | 1.2 – 1.3 | 1.8 – 2.4 | 1.2 – 1.3 | 1 – 1.4 | 1.2 – 1.3 | 1.2 – 1.3 |
| Cubic-flux transport | 1024 | 2.1 – 10 | 2 – 8.9 | 1.9 – 8.6 | 3.1 – 14 | 2 – 8.8 | 2.1 – 9.8 | 1.9 – 8.6 | 2 – 8.8 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 1.2 – 1.7 | 1.1 – 1.3 | 1.1 – 1.3 | 1.8 – 2.1 | 1.9 – 2.1 | 1.8 – 2.1 | 1 – 1.3 | 1.1 – 1.4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 1.3 – 1.6 | 1.1 – 1.2 | 1 – 1.3 | 1.6 – 2 | 1.7 – 2 | 1.6 – 2.1 | 1 – 1.2 | 1.1 – 1.4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 5.7 – 7.7 | 4.9 – 7 | 4.5 – 5.9 | 7.1 – 9.4 | 7.6 – 9.9 | 7.3 – 9.6 | 4.7 – 6.6 | 5 – 6.2 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 3.8 – 4.8 | 3.2 – 4.5 | 2.7 – 3.6 | 4.8 – 6.1 | 4.4 – 5 | 4.2 – 5.1 | 3.1 – 3.8 | 3 – 4.1 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 1.3 – 1.4 | 1.1 – 1.2 | 1 – 1.2 | 2.1 – 2.5 | 1.6 – 1.7 | 1.5 – 1.7 | 1 – 1.2 | 1.1 – 1.2 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 1.2 – 1.5 | 1 – 1.2 | 0.98 – 1.1 | 2.2 – 2.4 | 1.4 – 1.5 | 1.3 – 1.4 | 0.95 – 1.1 | 1 – 1.2 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 7.7 – 11 | 6 – 9.1 | 5.5 – 7.9 | 13 – 19 | 7 – 9.9 | 6.5 – 9 | 5.4 – 8.6 | 5.4 – 8.7 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | 5.5 – 7 | 4.1 – 5.8 | 3.7 – 5.6 | – | 3.8 – 5.1 | 3.2 – 4.6 | 4.4 – 6.1 | 4.1 – 5.5 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 1.1 – 1.4 | 1.1 – 1.2 | 1 – 1.2 | 1.7 – 2 | 1.3 – 1.6 | 1.3 – 1.6 | 0.88 – 1.1 | 1.1 – 1.3 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 1.2 – 1.3 | 0.98 – 1.1 | 0.96 – 1.2 | 1.4 – 1.7 | 1.3 – 1.4 | 1.3 – 1.5 | 0.95 – 1 | 1.1 – 1.2 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 6.5 – 7.8 | 5 – 6.2 | 5.2 – 6 | – | 6.4 – 8.1 | 6.4 – 7.8 | 4.8 – 6.4 | 5.4 – 6.3 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | 4.5 – 5.2 | 3.8 – 4.5 | 3.4 – 3.6 | – | 3.5 – 4.1 | 3.3 – 3.8 | 3 – 3.7 | 3.6 – 4.5 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | 1.4 – 1.6 | 1.1 – 1.3 | 0.99 – 1.1 | 2.2 – 2.5 | 1.7 – 2 | 1.9 – 2.2 | 0.98 – 1.1 | 0.99 – 1.2 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | 1.4 – 1.6 | 1.1 – 1.2 | 1 – 1.2 | 2.6 – 2.9 | 1.4 – 1.7 | 1.6 – 1.8 | 1 – 1.1 | 1.1 – 1.2 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 8.8 – 11 | 7.6 – 9.9 | 6.9 – 8 | 21 – 24 | 8.9 – 10 | 10 – 11 | 7.3 – 8.5 | 7.3 – 8.7 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 6.8 – 8.3 | 6 – 7.4 | 5.1 – 6.7 | 18 – 22 | 4.8 – 5.4 | 5.5 – 6 | 4.5 – 5.7 | 4.9 – 6.6 |
| Viscous Burgers, decaying sine wave | 256 | 1.4 – 1.5 | 1.2 – 1.2 | 1.1 – 1.3 | 2.3 – 2.6 | 1.5 – 1.6 | 1.7 – 1.9 | 1.2 – 1.3 | 1.2 – 1.3 |
| Viscous Burgers, decaying sine wave | 512 | 1.4 – 1.5 | 1.1 – 1.2 | 1.1 – 1.2 | 2.5 – 2.6 | 1.2 – 1.3 | 1.5 – 1.6 | 1.1 – 1.1 | 1.1 – 1.2 |
| Viscous Burgers, decaying sine wave | 1024 | 2.4 – 10 | 2 – 8.8 | 2.2 – 9.3 | 4.2 – 19 | 1.8 – 7.6 | 2.3 – 9.9 | 2.1 – 9.1 | 2.1 – 8.8 |
| Viscous Burgers, decaying sine wave | 2048 | 1.9 – 6.7 | 1.5 – 5.6 | 1.6 – 6.3 | 3.6 – 14 | 1.2 – 4.5 | 1.4 – 5.5 | 1.6 – 6.3 | 1.5 – 6.5 |
| Viscous Burgers, steep shock | 512 | 1.4 – 1.4 | 1.1 – 1.1 | 1.1 – 1.1 | 2.4 – 2.4 | 1.3 – 1.4 | 1.5 – 1.6 | 1.1 – 1.1 | 1.1 – 1.1 |
| Viscous Burgers, steep shock | 1024 | 2.9 – 5.1 | 2.5 – 4.4 | 2.5 – 4.2 | 5.2 – 9.2 | 2.5 – 4.3 | 2.9 – 4.9 | 2.7 – 4.5 | 2.7 – 4.6 |
| Burgers with bistable reaction, two fronts | 256 | 1.4 – 1.5 | 0.97 – 1.1 | 1.2 – 1.3 | 2 – 2.3 | 1.5 – 1.6 | 1.7 – 1.8 | 1.2 – 1.3 | 1.2 – 1.3 |
| Burgers with bistable reaction, two fronts | 1024 | 1.9 – 3.7 | 1.7 – 2.9 | 1.9 – 3.2 | 2.9 – 5.1 | 2 – 3.3 | 2.4 – 3.9 | 2 – 3.3 | 1.9 – 3.3 |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | 2.2 – 3.7 | 1.8 – 3.4 | 1.9 – 3.5 | 2.9 – 5.3 | 2 – 3.5 | 2.4 – 4 | 1.9 – 3.4 | 1.9 – 3.5 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 1.2 – 1.3 | 0.9 – 0.95 | 1.3 – 1.4 | 1.6 – 1.9 | 0.99 – 1.1 | 1.8 – 1.9 | 1.3 – 1.4 | 1.3 – 1.4 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 1.1 – 1.2 | 0.85 – 0.93 | 1.2 – 1.3 | 1.2 – 1.4 | 0.79 – 0.94 | 1.6 – 1.7 | 1.2 – 1.3 | 1.2 – 1.3 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 2.6 – 7.2 | 2 – 5.8 | 2.5 – 6.7 | 3.7 – 9.8 | 2 – 5.7 | – | 2.5 – 6.6 | 2.4 – 6.3 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 1.9 – 5 | 1.6 – 4 | 2.2 – 5.4 | 2.4 – 6.2 | 1.4 – 3.6 | – | 2.1 – 5.4 | 2.1 – 5.4 |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | 0.97 – 1.3 | 0.78 – 0.95 | 1.2 – 1.4 | 1.3 – 1.9 | 0.79 – 0.98 | 1.4 – 1.9 | 1.1 – 1.4 | 1.1 – 1.4 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 1 – 1.2 | 0.82 – 0.97 | 1.2 – 1.3 | 1.4 – 1.8 | 0.71 – 0.87 | 1.5 – 1.7 | 1 – 1.1 | 1.1 – 1.3 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 2.2 – 8.2 | 1.8 – 7.1 | 2 – 6.8 | 3.2 – 12 | 1.5 – 5.9 | – | 2 – 7.4 | 2 – 7.6 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 1.9 – 5.9 | 1.7 – 5.6 | 2.1 – 6.4 | 2.7 – 8.3 | 1.3 – 3.9 | – | 2.1 – 6.2 | 2.1 – 6.3 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | 1.1 – 1.3 | 0.73 – 0.9 | 1.2 – 1.3 | 1.8 – 1.9 | 1 – 1.1 | 1.1 – 1.2 | 1.3 – 1.3 | 1.3 – 1.3 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 1 – 1.2 | 0.76 – 0.87 | 1.2 – 1.2 | 1.6 – 1.7 | 1.2 – 1.3 | 1.2 – 1.2 | 1.2 – 1.2 | 1.2 – 1.2 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 1.9 – 7 | 1.5 – 5.3 | 1.9 – 6.3 | 2.7 – 8.8 | 2.1 – 7 | 2.2 – 7 | 2 – 6.4 | 1.8 – 6.2 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 1.6 – 4.6 | 1.2 – 3.8 | 1.7 – 4.8 | 2 – 5.7 | 1.5 – 4.3 | 1.4 – 4.1 | 1.7 – 4.8 | 1.7 – 4.9 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | 1.2 – 1.3 | 0.84 – 0.96 | 1.3 – 1.3 | 1.8 – 1.9 | 1 – 1.1 | 1 – 1.1 | 1.3 – 1.3 | 1.3 – 1.3 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 1.2 – 1.2 | 0.84 – 0.93 | 1.2 – 1.3 | 1.6 – 1.6 | 1.2 – 1.2 | 1.2 – 1.2 | 1.2 – 1.3 | 1.3 – 1.3 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 2.5 – 6.9 | 1.9 – 5.6 | 2.4 – 6.4 | 3 – 8.7 | 2.4 – 6.5 | 2.4 – 6.5 | 2.3 – 6.1 | 2.5 – 6.7 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 1.8 – 4.9 | 1.4 – 4.4 | 2.1 – 5.5 | 2.1 – 5.9 | 1.5 – 4 | 1.4 – 3.6 | 2 – 5.5 | 2.1 – 5.5 |
| Fisher-KPP reaction-diffusion front | 256 | 1 – 1.5 | 1.1 – 1.2 | 1.1 – 1.1 | 1.4 – 2.1 | 1.5 – 1.6 | 1.4 – 1.6 | 1.1 – 1.2 | 1 – 1.2 |
| Fisher-KPP reaction-diffusion front | 1024 | 2.2 – 8.1 | 1.9 – 6.9 | 1.9 – 5.5 | 2.8 – 9.9 | 2.3 – 7.3 | 2.4 – 7.4 | 2 – 6.2 | 1.9 – 6.5 |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | 1.2 – 1.4 | 1 – 1.1 | 1.3 – 1.4 | 1.5 – 2.2 | 1.2 – 1.3 | 1.2 – 1.4 | 1.3 – 1.4 | 1.4 – 1.4 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | 1.9 – 7.1 | 1.7 – 6.2 | 2.1 – 6.6 | 2.8 – 9.7 | 1.8 – 6.5 | 1.9 – 6.8 | 2.2 – 7 | 2.2 – 7.2 |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | 1.8 – 3.5 | 1.6 – 3 | 1.9 – 3.6 | 2.5 – 4.7 | 1.6 – 3.1 | 1.7 – 3.3 | 2 – 3.6 | 1.9 – 3.7 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | 1.7 – 3.1 | 1.4 – 2.7 | 1.8 – 3.1 | 2.1 – 3.7 | 1.4 – 2.6 | 1.6 – 2.9 | 1.8 – 3.1 | 1.8 – 3.2 |
| Zeldovich combustion front | 256 | 1.2 – 1.4 | 1.2 – 1.3 | 1.1 – 1.2 | 1.5 – 2 | 1.3 – 1.4 | 1.3 – 1.5 | 1.1 – 1.3 | 1.1 – 1.3 |
| Zeldovich combustion front | 1024 | 2.3 – 7.8 | 2.2 – 6.9 | 1.9 – 5.6 | 3 – 9.4 | 2.3 – 7.1 | 2.5 – 7.4 | 2 – 5.9 | 2 – 6.2 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | 1.1 – 1.3 | 1.1 – 1.2 | 1.1 – 1.1 | 1.3 – 1.8 | 1.2 – 1.4 | 1.3 – 1.4 | 1.1 – 1.2 | 1.1 – 1.2 |

## (e) Comparison with the old g7 inventory (experiments/PLAIN_PICARD_INVENTORY_20261103.md, sections 4.2, 4.3, 4.7.1, 4.7.3)

**The two numbers are different statistics. Read the comparison as "same ballpark or not", not digit for digit.**

| | old number | new number |
|---|---|---|
| job | 1904010 | 1904765 |
| what one cell is | one value per (case, M, comparator) | one value per HERM rung |
| statistic | median over the comparator's rungs of (HERM cost interpolated log-log at the comparator's error) / comparator cost | exact integer pair N* / N*−1 |
| start | included in the cost | excluded |
| error estimates | not counted | counted |
| wall | comparator wall from another job and node | same node |

The two cost changes pull in opposite directions. To compare like with like, the table gives the median and range of the new exact ratios over HERM's ok rungs, the same with the start put back, and the new wall ratio.

**Verdict.** 143 old cells have a matching new (case, M, comparator):
- 110 are confirmed within 1.5×;
- 26 are more favourable to HERM now (new median lower by more than 1.5×);
- 7 are less favourable.
- **No cell changes winner.**

Low-Mach n = 1, M 512, against SSPRK3 comes close: old 0.647, new median 0.99, and 1.13 with the start.

The old top-10 (inventory 4.2), old against new median (new with-start median):

| old rank | cell | old | new | new with start |
|---|---|---|---|---|
| 1 | heater n = 3, M 2048, ETDRK4 | 0.0453 | 0.041 | 0.059 |
| 2 | Burgers sine, M 1024, SDIRK3 | 0.0575 | 0.0525 | 0.0535 |
| 3 | heater n = 0.7, M 512, ETDRK4 | 0.0602 | 0.0536 | 0.0642 |
| 4 | transport n = 0.7, M 512, SDIRK3 | 0.0624 | 0.0468 | 0.0531 |
| 5 | hot spot, M 512, ETDRK4 | 0.0633 | 0.0735 | 0.0802 |
| 6 | transport n = 3, M 512, SDIRK3 | 0.0643 | 0.0537 | 0.0558 |
| 7 | heater n = 1, M 1024, ETDRK4 | 0.0665 | 0.0569 | 0.0699 |
| 8 | Burgers sine, M 512, SDIRK3 | 0.0669 | 0.0509 | 0.0518 |
| 9 | low-Mach n = 1, M 512, SDIRK3 | 0.0689 | 0.0604 | 0.0799 |
| 10 | low-Mach n = 0.7, M 512, SDIRK3 | 0.0691 | 0.0617 | 0.0812 |

All ten are confirmed (within 1.5×).

The heater n = 3, M 2048, ETDRK4 cell rung by rung:

| HERM Nt | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| ratio | 0.0087 | 0.0216 | 0.0436 | 0.0411 | 0.0410 | 0.0456 | 0.0576 |
| with start | 0.073 | 0.062 | 0.061 | 0.050 | 0.045 | 0.048 | 0.059 |
| wall | 0.26 | 0.23 | 0.24 | 0.21 | 0.18 | 0.18 | 0.23 |

The cost win is real at every rung. The wall win is about 5×, not 20×.

The old RK3-family top cells (inventory 4.3, against ARK3), old against new median (new with-start median):

| cell | old | new | new with start | verdict |
|---|---|---|---|---|
| heater n = 0.7, M 2048 | 0.213 | 0.141 | 0.152 | |
| transport n = 3, M 512 | 0.226 | 0.254 | 0.265 | |
| transport n = 3, M 1024 | 0.241 | 0.266 | 0.277 | |
| heater n = 1, M 1024 | 0.242 | 0.140 | 0.223 | |
| heater n = 3, M 2048 | 0.26 | 0.078 | 0.095 | 3.3× more favourable |
| low-Mach n = 1, M 2048 | 0.282 | 0.472 | 0.522 | 1.7× less favourable |

On heater n = 3, M 2048, ARK3 is held at N* by its own stability limit on the coarse rungs. The exact search measures that limit; the old interpolation could not see it.

The other cells that moved more than 1.5× against HERM:

| cell | old | new |
|---|---|---|
| Burgers sine, BDF4, M 512 | 0.148 | 0.235 |
| Burgers sine, BDF4, M 1024 | 0.16 | 0.319 |
| low-Mach n = 0.7, M 2048, ARK3 | 0.284 | 0.477 |
| low-Mach n = 0.7, M 2048, ARK3-NI | 0.0816 | 0.128 |
| low-Mach n = 1, M 2048, ARK3-NI | 0.0812 | 0.127 |
| low-Mach n = 1, M 512, SSPRK3 | 0.647 | 0.99 |

The old wall ratios (from another node) were often far more favourable than the new same-node walls. The new wall is the trustworthy one; see (d).

Full cell-by-cell table:

| case | comparator | M | old cost ratio (median over comparator rungs, interpolated, start included, estimates not counted) | old wall ratio | new exact cost ratio: median over HERM rungs [min – max] (n) | new with-start cost ratio: median [min – max] | new wall ratio: median [min – max] | verdict |
|---|---|---|---|---|---|---|---|---|
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ARK3 | 512 | 0.298 | 0.484 | 0.233 [0.0751 – 0.506] (7) | 0.487 [0.0921 – 0.723] | 0.676 [0.127 – 0.967] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ARK3 | 2048 | 0.213 | 0.887 | 0.141 [0.0126 – 0.332] (7) | 0.151 [0.0615 – 0.4] | 0.731 [0.262 – 1.67] | new is more favourable to HERM, 1.5× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ARK3-NI | 512 | 0.0832 | 0.0956 | 0.0454 [0.0234 – 0.0902] (7) | 0.0889 [0.0244 – 0.182] | 0.0972 [0.0279 – 0.223] | new is more favourable to HERM, 1.8× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ARK3-NI | 2048 | 0.0896 | 0.334 | 0.0478 [0.0154 – 0.0968] (7) | 0.0932 [0.0159 – 0.188] | 0.356 [0.07 – 0.689] | new is more favourable to HERM, 1.9× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | BDF4 | 512 | 0.338 | 0.423 | 0.2 [0.0616 – 0.31] (7) | 0.342 [0.178 – 0.484] | 0.439 [0.198 – 0.655] | new is more favourable to HERM, 1.7× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | BDF4 | 2048 | 0.375 | 1.07 | 0.224 [0.0739 – 0.355] (7) | 0.408 [0.141 – 0.562] | 1.27 [0.417 – 2.32] | new is more favourable to HERM, 1.7× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ETDRK4 | 512 | 0.0602 | 0.126 | 0.0536 [0.0375 – 0.0681] (6) | 0.0642 [0.0598 – 0.0724] | 0.12 [0.11 – 0.145] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ETDRK4 | 2048 | 0.0939 | 0.449 | 0.0876 [0.0701 – 0.101] (6) | 0.107 [0.0825 – 0.13] | 0.505 [0.406 – 0.603] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ROS3P | 512 | 0.329 | 0.375 | 0.169 [0.0564 – 0.323] (7) | 0.309 [0.0586 – 0.962] | 0.345 [0.0636 – 1.09] | new is more favourable to HERM, 1.9× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | ROS3P | 2048 | 0.341 | 1.28 | 0.179 [0.0412 – 0.354] (7) | 0.337 [0.0427 – 0.984] | 1.18 [0.162 – 3.17] | new is more favourable to HERM, 1.9× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | SDIRK3 | 512 | 0.13 | 0.146 | 0.0755 [0.0316 – 0.12] (7) | 0.134 [0.0329 – 0.21] | 0.143 [0.0334 – 0.272] | new is more favourable to HERM, 1.7× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | SDIRK3 | 2048 | 0.145 | 0.45 | 0.0919 [0.0246 – 0.152] (7) | 0.156 [0.0255 – 0.261] | 0.502 [0.0925 – 0.861] | new is more favourable to HERM, 1.6× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | ARK3 | 1024 | 0.242 | 1.34 | 0.14 [0.0207 – 0.414] (7) | 0.223 [0.0909 – 0.499] | 1.8 [0.971 – 3.91] | new is more favourable to HERM, 1.7× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | ARK3-NI | 1024 | 0.0913 | 0.227 | 0.0564 [0.0231 – 0.0875] (7) | 0.0914 [0.024 – 0.284] | 0.571 [0.219 – 1.7] | new is more favourable to HERM, 1.6× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | BDF4 | 1024 | 0.36 | 0.979 | 0.221 [0.0748 – 0.331] (7) | 0.368 [0.19 – 0.798] | 2.26 [1.61 – 4.3] | new is more favourable to HERM, 1.6× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | ETDRK4 | 1024 | 0.0665 | 0.207 | 0.0569 [0.0445 – 0.0678] (6) | 0.0699 [0.0608 – 0.0849] | 0.563 [0.432 – 0.675] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | ROS3P | 1024 | 0.335 | 0.801 | 0.21 [0.0555 – 0.362] (7) | 0.317 [0.0576 – 1.54] | 1.93 [0.478 – 8.33] | new is more favourable to HERM, 1.6× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | SDIRK3 | 1024 | 0.143 | 0.327 | 0.0978 [0.0343 – 0.133] (7) | 0.151 [0.0357 – 0.352] | 0.852 [0.269 – 1.99] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | ARK3 | 2048 | 0.26 | 1.14 | 0.0778 [0.00295 – 0.309] (7) | 0.0952 [0.0299 – 0.324] | 0.494 [0.136 – 1.63] | new is more favourable to HERM, 3.3× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | ARK3-NI | 2048 | 0.133 | 0.424 | 0.0772 [0.0194 – 0.154] (7) | 0.154 [0.0543 – 0.207] | 0.59 [0.245 – 0.85] | new is more favourable to HERM, 1.7× lower |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | BDF4 | 2048 | 0.476 | 1.51 | 0.388 [0.0515 – 0.475] (7) | 0.496 [0.43 – 0.524] | 1.93 [1.86 – 2.2] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | ETDRK4 | 2048 | 0.0453 | 0.173 | 0.0411 [0.00866 – 0.0576] (7) | 0.059 [0.0451 – 0.0733] | 0.233 [0.181 – 0.255] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | ROS3P | 2048 | 0.373 | 1.58 | 0.265 [0.104 – 0.674] (7) | 0.539 [0.107 – 1.48] | 2 [0.391 – 4.51] | confirmed (within 1.5×) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | SDIRK3 | 2048 | 0.216 | 0.566 | 0.127 [0.032 – 0.218] (7) | 0.229 [0.106 – 0.291] | 0.797 [0.37 – 1.05] | new is more favourable to HERM, 1.7× lower |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3 | 512 | 0.439 | 0.643 | 0.329 [0.215 – 0.379] (7) | 0.475 [0.226 – 1.16] | 0.755 [0.327 – 1.6] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3 | 1024 | 0.412 | 1.82 | 0.338 [0.105 – 0.39] (7) | 0.488 [0.234 – 0.696] | 4.96 [2.67 – 6.63] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3 | 2048 | 0.349 | 1.99 | 0.301 [0.0324 – 0.395] (7) | 0.33 [0.227 – 0.492] | 2.53 [1.67 – 3.64] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3-NI | 512 | 0.108 | 0.122 | 0.0726 [0.0376 – 0.0856] (7) | 0.108 [0.0571 – 0.204] | 0.132 [0.0676 – 0.215] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3-NI | 1024 | 0.11 | 0.323 | 0.0736 [0.0389 – 0.0877] (7) | 0.11 [0.0581 – 0.207] | 0.947 [0.574 – 1.59] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ARK3-NI | 2048 | 0.113 | 0.405 | 0.073 [0.0389 – 0.0871] (7) | 0.109 [0.0564 – 0.204] | 0.722 [0.394 – 1.48] | new is more favourable to HERM, 1.5× lower |
| Hot spot spreading by nonlinear conduction, n = 1 | BDF4 | 512 | 0.28 | 0.287 | 0.212 [0.0538 – 0.247] (7) | 0.275 [0.25 – 0.411] | 0.318 [0.277 – 0.435] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | BDF4 | 1024 | 0.293 | 0.745 | 0.236 [0.0629 – 0.274] (7) | 0.304 [0.273 – 0.473] | 2.45 [2.3 – 3.96] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | BDF4 | 2048 | 0.303 | 1.14 | 0.235 [0.0631 – 0.271] (7) | 0.301 [0.266 – 0.468] | 1.71 [1.54 – 2.81] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ETDRK4 | 512 | 0.0633 | 0.0968 | 0.0735 [0.0356 – 0.109] (6) | 0.0802 [0.0493 – 0.111] | 0.123 [0.0815 – 0.159] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ETDRK4 | 1024 | 0.0815 | 0.225 | 0.0934 [0.0476 – 0.122] (6) | 0.102 [0.0651 – 0.125] | 0.993 [0.576 – 1.25] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ETDRK4 | 2048 | 0.112 | 0.405 | 0.132 [0.0708 – 0.17] (6) | 0.142 [0.0954 – 0.174] | 0.733 [0.46 – 0.931] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | EXPRB43 | 512 | 0.0695 | 0.115 | 0.0821 [0.0419 – 0.127] (6) | 0.09 [0.0567 – 0.129] | 0.155 [0.104 – 0.208] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | EXPRB43 | 1024 | 0.0886 | 0.278 | 0.104 [0.0574 – 0.144] (6) | 0.113 [0.0755 – 0.148] | 1.24 [0.789 – 1.64] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | EXPRB43 | 2048 | 0.127 | 0.516 | 0.152 [0.0893 – 0.198] (6) | 0.164 [0.115 – 0.203] | 0.948 [0.63 – 1.19] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ROS3P | 512 | 0.272 | 0.29 | 0.179 [0.111 – 0.212] (7) | 0.27 [0.128 – 0.672] | 0.306 [0.134 – 0.685] | new is more favourable to HERM, 1.5× lower |
| Hot spot spreading by nonlinear conduction, n = 1 | ROS3P | 1024 | 0.275 | 0.776 | 0.191 [0.117 – 0.227] (7) | 0.287 [0.137 – 0.697] | 2.22 [1.17 – 5.32] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | ROS3P | 2048 | 0.278 | 0.899 | 0.188 [0.115 – 0.222] (7) | 0.281 [0.132 – 0.676] | 1.44 [0.758 – 3.71] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | SDIRK3 | 512 | 0.133 | 0.134 | 0.0921 [0.0341 – 0.11] (7) | 0.131 [0.0793 – 0.188] | 0.149 [0.0807 – 0.217] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | SDIRK3 | 1024 | 0.143 | 0.365 | 0.109 [0.0413 – 0.126] (7) | 0.152 [0.0901 – 0.224] | 1.1 [0.676 – 1.77] | confirmed (within 1.5×) |
| Hot spot spreading by nonlinear conduction, n = 1 | SDIRK3 | 2048 | 0.152 | 0.542 | 0.109 [0.0413 – 0.125] (7) | 0.15 [0.0874 – 0.221] | 0.897 [0.53 – 1.48] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ARK3 | 512 | 0.486 | 1.09 | 0.357 [0.225 – 6.14] (5) | 0.363 [0.227 – 5.99] | 0.523 [0.333 – 8.31] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ARK3 | 1024 | 0.335 | 2.04 | 0.385 [0.24 – 6.99] (5) | 0.391 [0.243 – 6.83] | 3.79 [2.49 – 16.2] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ARK3 | 2048 | 0.464 | 1.96 | 0.424 [0.248 – 4.32] (5) | 0.438 [0.251 – 4.3] | 2.65 [1.67 – 8.1] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ARK3-NI | 512 | 0.174 | 0.287 | 0.113 [0.0716 – 1.95] (5) | 0.115 [0.0723 – 1.9] | 0.136 [0.0854 – 2.18] | new is more favourable to HERM, 1.5× lower |
| Viscous Burgers, decaying sine wave | ARK3-NI | 1024 | 0.113 | 0.528 | 0.116 [0.0726 – 2.11] (5) | 0.118 [0.0733 – 2.07] | 0.991 [0.643 – 4.2] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ARK3-NI | 2048 | 0.148 | 0.48 | 0.123 [0.0719 – 1.26] (5) | 0.127 [0.0727 – 1.25] | 0.632 [0.408 – 1.9] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | BDF4 | 512 | 0.148 | 0.258 | 0.234 [0.0409 – 1.42] (4) | 0.247 [0.0418 – 1.47] | 0.276 [0.0483 – 1.65] | new is less favourable to HERM, 1.6× higher |
| Viscous Burgers, decaying sine wave | BDF4 | 1024 | 0.16 | 0.767 | 0.319 [0.139 – 1.54] (4) | 0.335 [0.142 – 1.6] | 1.71 [1.25 – 3.36] | new is less favourable to HERM, 2× higher |
| Viscous Burgers, decaying sine wave | BDF4 | 2048 | 0.37 | 1.05 | 0.279 [0.0484 – 1.66] (5) | 0.289 [0.049 – 1.71] | 1.59 [0.32 – 2.63] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ETDRK4 | 512 | 0.16 | 0.276 | 0.129 [0.111 – 0.801] (5) | 0.131 [0.115 – 0.791] | 0.173 [0.134 – 1.04] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ETDRK4 | 1024 | 0.153 | 0.671 | 0.166 [0.14 – 1.08] (5) | 0.168 [0.141 – 1.07] | 1.08 [0.762 – 1.89] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ETDRK4 | 2048 | 0.26 | 0.72 | 0.205 [0.18 – 1.38] (5) | 0.208 [0.182 – 1.35] | 0.808 [0.631 – 1.61] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | EXPRB43 | 512 | 0.249 | 0.498 | 0.238 [0.202 – 0.884] (5) | 0.239 [0.205 – 0.845] | 0.352 [0.304 – 1.32] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | EXPRB43 | 1024 | 0.229 | 1.02 | 0.262 [0.219 – 1.21] (5) | 0.261 [0.219 – 1.14] | 2.16 [1.52 – 2.62] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | EXPRB43 | 2048 | 0.338 | 1.04 | 0.298 [0.225 – 1.51] (5) | 0.295 [0.225 – 1.39] | 1.23 [1.07 – 1.97] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ROS3P | 512 | 0.11 | 0.169 | 0.074 [0.0481 – 0.911] (5) | 0.0754 [0.0487 – 0.921] | 0.0858 [0.0547 – 1.04] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ROS3P | 1024 | 0.0816 | 0.355 | 0.0751 [0.0483 – 0.986] (5) | 0.0765 [0.0488 – 1] | 0.663 [0.445 – 2.15] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | ROS3P | 2048 | 0.146 | 0.422 | 0.0873 [0.0521 – 1.05] (5) | 0.0905 [0.0527 – 1.06] | 0.51 [0.333 – 1.69] | new is more favourable to HERM, 1.7× lower |
| Viscous Burgers, decaying sine wave | SDIRK3 | 512 | 0.0669 | 0.111 | 0.0509 [0.0357 – 0.563] (5) | 0.0518 [0.0361 – 0.564] | 0.0606 [0.0418 – 0.64] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | SDIRK3 | 1024 | 0.0575 | 0.231 | 0.0525 [0.0362 – 0.623] (5) | 0.0535 [0.0365 – 0.625] | 0.473 [0.324 – 1.36] | confirmed (within 1.5×) |
| Viscous Burgers, decaying sine wave | SDIRK3 | 2048 | 0.0939 | 0.278 | 0.061 [0.0403 – 0.674] (5) | 0.0631 [0.0407 – 0.675] | 0.367 [0.258 – 1.09] | new is more favourable to HERM, 1.5× lower |
| Viscous Burgers, decaying sine wave | SSPRK3 | 512 | 0.532 | 2.43 | 0.641 [0.515 – 1.19] (5) | 0.664 [0.536 – 1.22] | 1.7 [1.34 – 3.03] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3 | 512 | 0.412 | 0.595 | 0.412 [0.242 – 6.32] (5) | 0.465 [0.264 – 6.32] | 0.554 [0.316 – 6.61] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3 | 1024 | 0.442 | 0.888 | 0.518 [0.25 – 6.21] (5) | 0.582 [0.271 – 6.2] | 2.41 [1.45 – 11.8] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3 | 2048 | 0.465 | 1.37 | 0.5 [0.287 – 3.34] (5) | 0.563 [0.304 – 3.74] | 1.68 [1.18 – 6.14] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3-NI | 512 | 0.125 | 0.102 | 0.115 [0.0853 – 1.51] (5) | 0.131 [0.093 – 1.55] | 0.103 [0.0809 – 1.18] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3-NI | 1024 | 0.135 | 0.194 | 0.132 [0.0818 – 1.41] (5) | 0.149 [0.0888 – 1.44] | 0.489 [0.361 – 2.15] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ARK3-NI | 2048 | 0.125 | 0.239 | 0.126 [0.09 – 1.11] (5) | 0.142 [0.0953 – 1.22] | 0.359 [0.297 – 1.48] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | BDF4 | 512 | 0.294 | 0.323 | 0.224 [0.166 – 0.897] (5) | 0.258 [0.183 – 1.05] | 0.309 [0.221 – 1.28] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | BDF4 | 1024 | 0.344 | 0.56 | 0.311 [0.195 – 1.05] (5) | 0.357 [0.214 – 1.23] | 1.49 [1.03 – 2.26] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | BDF4 | 2048 | 0.366 | 0.839 | 0.284 [0.228 – 1.14] (5) | 0.326 [0.243 – 1.39] | 1.19 [0.905 – 2.35] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ETDRK4 | 512 | 0.163 | 0.213 | 0.145 [0.125 – 0.677] (5) | 0.159 [0.134 – 0.689] | 0.2 [0.171 – 0.839] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ETDRK4 | 1024 | 0.212 | 0.437 | 0.196 [0.146 – 0.764] (5) | 0.213 [0.156 – 0.774] | 1.07 [0.838 – 1.66] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ETDRK4 | 2048 | 0.226 | 0.592 | 0.224 [0.195 – 1.07] (5) | 0.245 [0.208 – 1.11] | 0.846 [0.649 – 1.66] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ROS3P | 512 | 0.114 | 0.126 | 0.0729 [0.0469 – 0.683] (5) | 0.083 [0.0513 – 0.747] | 0.098 [0.0604 – 0.892] | new is more favourable to HERM, 1.6× lower |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ROS3P | 1024 | 0.134 | 0.203 | 0.103 [0.0552 – 0.79] (5) | 0.117 [0.0602 – 0.864] | 0.444 [0.292 – 1.71] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | ROS3P | 2048 | 0.142 | 0.332 | 0.094 [0.0597 – 0.86] (5) | 0.107 [0.0634 – 0.972] | 0.323 [0.248 – 1.65] | new is more favourable to HERM, 1.5× lower |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | SDIRK3 | 512 | 0.0624 | 0.0702 | 0.0468 [0.0318 – 0.425] (5) | 0.0531 [0.0347 – 0.452] | 0.0643 [0.0411 – 0.542] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | SDIRK3 | 1024 | 0.0768 | 0.113 | 0.0678 [0.0386 – 0.503] (5) | 0.0766 [0.042 – 0.533] | 0.285 [0.2 – 1.04] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | SDIRK3 | 2048 | 0.0837 | 0.194 | 0.0645 [0.0429 – 0.548] (5) | 0.0729 [0.0455 – 0.602] | 0.222 [0.177 – 1.02] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3 | 512 | 0.226 | 0.441 | 0.254 [0.151 – 1.37] (4) | 0.265 [0.158 – 1.41] | 0.323 [0.191 – 1.69] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3 | 1024 | 0.241 | 1.02 | 0.266 [0.152 – 1.03] (4) | 0.277 [0.159 – 1.07] | 1.43 [0.836 – 2.72] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3 | 2048 | 0.298 | 1.5 | 0.335 [0.162 – 1.15] (4) | 0.349 [0.169 – 1.21] | 1.31 [0.692 – 2.23] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3-NI | 512 | 0.0719 | 0.0916 | 0.078 [0.0524 – 0.327] (4) | 0.0812 [0.0549 – 0.338] | 0.0722 [0.0503 – 0.283] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3-NI | 1024 | 0.0772 | 0.256 | 0.0751 [0.0492 – 0.241] (4) | 0.0781 [0.0513 – 0.25] | 0.332 [0.218 – 0.485] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ARK3-NI | 2048 | 0.0839 | 0.303 | 0.0921 [0.0503 – 0.263] (4) | 0.0957 [0.0525 – 0.277] | 0.291 [0.189 – 0.428] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | BDF4 | 512 | 0.337 | 0.503 | 0.264 [0.185 – 0.772] (4) | 0.276 [0.195 – 0.809] | 0.35 [0.248 – 1.03] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | BDF4 | 1024 | 0.407 | 1.27 | 0.315 [0.217 – 0.767] (4) | 0.328 [0.227 – 0.805] | 1.65 [1.12 – 2.1] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | BDF4 | 2048 | 0.56 | 2.33 | 0.363 [0.215 – 0.81] (4) | 0.378 [0.225 – 0.862] | 1.49 [1.02 – 2.14] | new is more favourable to HERM, 1.5× lower |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ETDRK4 | 512 | 0.106 | 0.148 | 0.0922 [0.0682 – 0.21] (4) | 0.0951 [0.071 – 0.214] | 0.115 [0.0856 – 0.253] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ETDRK4 | 1024 | 0.133 | 0.377 | 0.107 [0.0776 – 0.215] (4) | 0.11 [0.0805 – 0.22] | 0.469 [0.394 – 0.715] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ETDRK4 | 2048 | 0.21 | 0.698 | 0.16 [0.101 – 0.294] (4) | 0.165 [0.104 – 0.306] | 0.392 [0.335 – 0.709] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ROS3P | 512 | 0.164 | 0.227 | 0.0891 [0.0565 – 0.354] (4) | 0.0928 [0.0592 – 0.365] | 0.117 [0.0729 – 0.462] | new is more favourable to HERM, 1.8× lower |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ROS3P | 1024 | 0.149 | 0.451 | 0.107 [0.0652 – 0.322] (4) | 0.111 [0.0681 – 0.334] | 0.519 [0.313 – 0.777] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | ROS3P | 2048 | 0.204 | 0.751 | 0.124 [0.0654 – 0.358] (4) | 0.129 [0.0682 – 0.377] | 0.542 [0.303 – 0.741] | new is more favourable to HERM, 1.6× lower |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | SDIRK3 | 512 | 0.0643 | 0.0979 | 0.0537 [0.0365 – 0.205] (4) | 0.0558 [0.0382 – 0.21] | 0.0699 [0.0473 – 0.264] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | SDIRK3 | 1024 | 0.0709 | 0.265 | 0.0641 [0.0423 – 0.195] (4) | 0.0665 [0.0442 – 0.202] | 0.331 [0.214 – 0.486] | confirmed (within 1.5×) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | SDIRK3 | 2048 | 0.088 | 0.488 | 0.078 [0.0426 – 0.21] (4) | 0.0809 [0.0445 – 0.22] | 0.349 [0.197 – 0.459] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3 | 512 | 0.344 | 0.537 | 0.454 [0.147 – 2.97] (6) | 0.558 [0.152 – 3.04] | 0.64 [0.181 – 3.27] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3 | 1024 | 0.304 | 0.882 | 0.383 [0.145 – 4.12] (5) | 0.432 [0.15 – 4.11] | 2.94 [1.08 – 10.8] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3 | 2048 | 0.284 | 0.758 | 0.477 [0.157 – 3.31] (5) | 0.527 [0.162 – 3.36] | 2.12 [0.814 – 6.37] | new is less favourable to HERM, 1.7× higher |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3-NI | 512 | 0.121 | 0.128 | 0.121 [0.0456 – 0.696] (6) | 0.161 [0.0473 – 0.728] | 0.141 [0.044 – 0.627] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3-NI | 1024 | 0.0957 | 0.208 | 0.112 [0.0424 – 0.906] (5) | 0.127 [0.044 – 0.921] | 0.69 [0.254 – 1.86] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ARK3-NI | 2048 | 0.0816 | 0.177 | 0.128 [0.0422 – 0.674] (5) | 0.142 [0.0437 – 0.699] | 0.494 [0.164 – 1.11] | new is less favourable to HERM, 1.6× higher |
| Low-Mach heated gas (temperature equation), n = 0.7 | BDF4 | 512 | 0.207 | 0.25 | 0.158 [0.115 – 0.871] (6) | 0.22 [0.12 – 0.957] | 0.266 [0.151 – 1.18] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | BDF4 | 1024 | 0.223 | 0.511 | 0.189 [0.133 – 1.35] (5) | 0.217 [0.138 – 1.44] | 1.36 [0.829 – 3.52] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | BDF4 | 2048 | 0.199 | 0.437 | 0.196 [0.12 – 0.957] (5) | 0.22 [0.124 – 1.04] | 0.966 [0.669 – 2.21] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ETDRK4 | 512 | 0.372 | 0.404 | 0.394 [0.312 – 1.9] (6) | 0.465 [0.321 – 1.78] | 0.403 [0.3 – 1.4] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ETDRK4 | 1024 | 0.392 | 0.835 | 0.472 [0.331 – 3.13] (5) | 0.511 [0.34 – 2.8] | 2.61 [1.93 – 5.6] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ETDRK4 | 2048 | 0.483 | 0.878 | 0.6 [0.36 – 2.56] (5) | 0.635 [0.369 – 2.32] | 1.87 [1.34 – 3.3] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ROS3P | 512 | 0.0934 | 0.111 | 0.0881 [0.0365 – 0.515] (6) | 0.12 [0.0379 – 0.549] | 0.144 [0.0472 – 0.707] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ROS3P | 1024 | 0.102 | 0.237 | 0.102 [0.0425 – 0.861] (5) | 0.116 [0.044 – 0.891] | 0.725 [0.291 – 2.22] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | ROS3P | 2048 | 0.0949 | 0.211 | 0.115 [0.0416 – 0.624] (5) | 0.128 [0.0431 – 0.659] | 0.562 [0.231 – 1.38] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | SDIRK3 | 512 | 0.0691 | 0.0859 | 0.0617 [0.0302 – 0.339] (6) | 0.0812 [0.0313 – 0.357] | 0.1 [0.0392 – 0.441] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | SDIRK3 | 1024 | 0.075 | 0.176 | 0.0741 [0.0341 – 0.561] (5) | 0.0837 [0.0353 – 0.573] | 0.529 [0.237 – 1.41] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | SDIRK3 | 2048 | 0.0783 | 0.174 | 0.0807 [0.0329 – 0.414] (5) | 0.0895 [0.034 – 0.431] | 0.398 [0.185 – 0.934] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | SSPRK3 | 512 | 0.758 | 1.57 | 0.999 [0.471 – 5.04] (6) | 1.33 [0.489 – 5.31] | 1.74 [0.691 – 7.39] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 0.7 | SSPRK3 | 1024 | 0.587 | 2.63 | 0.679 [0.52 – 1.48] (5) | 0.77 [0.539 – 1.57] | 5.75 [4.63 – 8.22] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3 | 512 | 0.346 | 0.52 | 0.456 [0.147 – 1.94] (6) | 0.56 [0.153 – 2.08] | 0.678 [0.186 – 2.4] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3 | 1024 | 0.304 | 0.92 | 0.385 [0.146 – 3.93] (5) | 0.434 [0.151 – 3.93] | 2.94 [1.24 – 8.7] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3 | 2048 | 0.282 | 0.722 | 0.471 [0.158 – 3.7] (5) | 0.522 [0.163 – 3.73] | 2.31 [0.954 – 7.04] | new is less favourable to HERM, 1.7× higher |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3-NI | 512 | 0.121 | 0.129 | 0.121 [0.0459 – 0.452] (6) | 0.158 [0.0476 – 0.495] | 0.147 [0.046 – 0.433] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3-NI | 1024 | 0.0959 | 0.225 | 0.113 [0.0427 – 0.853] (5) | 0.127 [0.0442 – 0.87] | 0.733 [0.313 – 1.54] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ARK3-NI | 2048 | 0.0812 | 0.172 | 0.127 [0.0424 – 0.744] (5) | 0.14 [0.0439 – 0.765] | 0.582 [0.244 – 1.32] | new is less favourable to HERM, 1.6× higher |
| Low-Mach heated gas (temperature equation), n = 1 | BDF4 | 512 | 0.208 | 0.241 | 0.157 [0.115 – 0.567] (6) | 0.219 [0.12 – 0.653] | 0.264 [0.149 – 0.797] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | BDF4 | 1024 | 0.222 | 0.48 | 0.186 [0.133 – 1.27] (5) | 0.213 [0.138 – 1.36] | 1.32 [1.05 – 2.74] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | BDF4 | 2048 | 0.199 | 0.439 | 0.192 [0.12 – 1.06] (5) | 0.216 [0.125 – 1.15] | 1.02 [0.78 – 2.36] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ETDRK4 | 512 | 0.366 | 0.36 | 0.387 [0.297 – 1.17] (6) | 0.448 [0.315 – 1.15] | 0.356 [0.273 – 0.821] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ETDRK4 | 1024 | 0.383 | 0.785 | 0.459 [0.326 – 2.74] (5) | 0.498 [0.335 – 2.49] | 2.28 [1.96 – 3.71] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ETDRK4 | 2048 | 0.468 | 0.721 | 0.571 [0.353 – 2.63] (5) | 0.606 [0.362 – 2.4] | 1.74 [1.42 – 3.03] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ROS3P | 512 | 0.0931 | 0.111 | 0.0869 [0.0365 – 0.336] (6) | 0.119 [0.0379 – 0.375] | 0.13 [0.0418 – 0.411] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ROS3P | 1024 | 0.101 | 0.242 | 0.1 [0.0425 – 0.813] (5) | 0.113 [0.044 – 0.845] | 0.716 [0.326 – 1.72] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | ROS3P | 2048 | 0.0944 | 0.195 | 0.111 [0.0416 – 0.691] (5) | 0.124 [0.0431 – 0.724] | 0.596 [0.268 – 1.5] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | SDIRK3 | 512 | 0.0689 | 0.0813 | 0.0604 [0.0302 – 0.221] (6) | 0.0799 [0.0314 – 0.244] | 0.102 [0.0396 – 0.303] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | SDIRK3 | 1024 | 0.0747 | 0.172 | 0.0707 [0.0341 – 0.532] (5) | 0.0799 [0.0354 – 0.545] | 0.494 [0.236 – 1.09] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | SDIRK3 | 2048 | 0.0778 | 0.165 | 0.075 [0.0329 – 0.461] (5) | 0.0834 [0.0341 – 0.475] | 0.413 [0.218 – 1.02] | confirmed (within 1.5×) |
| Low-Mach heated gas (temperature equation), n = 1 | SSPRK3 | 512 | 0.647 | 1.69 | 0.987 [0.472 – 2.2] (6) | 1.13 [0.49 – 2.46] | 1.93 [0.859 – 3.69] | new is less favourable to HERM, 1.5× higher |
| Low-Mach heated gas (temperature equation), n = 1 | SSPRK3 | 1024 | 0.587 | 3.64 | 0.521 [0.383 – 0.992] (5) | 0.54 [0.449 – 1.06] | 5.37 [3.31 – 9.02] | confirmed (within 1.5×) |

Old rows with no matching case in the new run (different parameters): F3 case=sindecay,mean=2.2,amp=1.1,kappa0=0.15,n_exp=1.0; F4 r=5.0,a=1.35,eps=0.04,kappa0=0.04,n_exp=1.0; F5 S=5.0,kappa0=0.05,n_exp=0.7; F5 S=5.0,kappa0=0.2,n_exp=0.7.

## (f) Cases that failed or broke

### (f1) HERM rungs that were rejected (every step redone by the halves fallback)

These rungs are stable (finite error at T) but the fallback redid every main step as Δt/2 + Δt/2, so the rung does not measure HERM at its nominal Δt. They are kept in the per-case tables, marked "(rung rejected)", and left out of every ranking, loss list and fit.

| case | M | rejected rungs Nt (fallbacks / main steps) |
|---|---|---|
| Cubic-flux transport | 256 | 4 (1/1), 6 (2/3) |
| Cubic-flux transport | 1024 | 4 (1/1), 6 (3/3) |
| Viscous Burgers, decaying sine wave | 256 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Viscous Burgers, decaying sine wave | 512 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Viscous Burgers, decaying sine wave | 1024 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Viscous Burgers, decaying sine wave | 2048 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | 32 (29/29) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 4 (1/1) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 4 (1/1) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 4 (1/1), 8 (3/5) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 4 (1/1), 8 (3/5) |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 4 (1/1) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 4 (1/1), 8 (3/5) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 4 (1/1), 8 (3/5) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | 4 (1/1), 8 (3/5) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 4 (1/1) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 4 (1/1) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 4 (1/1) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 4 (1/1), 8 (5/5), 16 (13/13) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 4 (1/1), 8 (5/5), 16 (12/13) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 4 (1/1), 8 (5/5), 16 (12/13) |
| Fisher-KPP reaction-diffusion front | 256 | 4 (1/1) |
| Fisher-KPP reaction-diffusion front | 1024 | 4 (1/1) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | 4 (1/1), 6 (3/3), 8 (5/5) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | 4 (1/1), 6 (3/3), 8 (5/5) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | 16 (13/13) |
| Zeldovich combustion front | 256 | 4 (1/1), 6 (3/3) |
| Zeldovich combustion front | 1024 | 4 (1/1), 6 (3/3) |

Total: 58 of 361 HERM rungs. No HERM rung was unstable or failed.

### (f2) HERM rungs with status ok that still used the fallback on some steps

| case | M | Nt | fallbacks / main steps | max halving depth |
|---|---|---|---|---|
| Cubic-flux transport | 1024 | 8 | 1 / 5 | 0 |
| Viscous Burgers, decaying sine wave | 1024 | 32 | 2 / 29 | 0 |
| Viscous Burgers, decaying sine wave | 2048 | 32 | 1 / 29 | 0 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 8 | 1 / 5 | 0 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 16 | 1 / 13 | 0 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 16 | 3 / 13 | 0 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 16 | 2 / 13 | 0 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 8 | 1 / 5 | 0 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 16 | 1 / 13 | 0 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 16 | 2 / 13 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 8 | 2 / 5 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 8 | 2 / 5 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 8 | 2 / 5 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 32 | 1 / 29 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 32 | 3 / 29 | 0 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 32 | 3 / 29 | 0 |
| Fisher-KPP reaction-diffusion front | 256 | 6 | 1 / 3 | 0 |
| Fisher-KPP reaction-diffusion front | 1024 | 6 | 1 / 3 | 0 |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | 24 | 10 / 21 | 0 |

### (f3) Comparator runs that blew up (status failed or unstable), per (case, M, comparator)

Counts include bisection probes. These are the step counts below the comparator's stability limit; they are expected for the explicit and semi-explicit schemes at large Δt and are not errors of the job.

| case | M | comparator: failed / unstable runs (largest failing Nt) |
|---|---|---|
| Cubic-flux transport | 256 | SSPRK3 3 / 0 (≤ 32) |
| Cubic-flux transport | 1024 | SSPRK3 12 / 0 (≤ 614) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | SSPRK3 14 / 0 (≤ 2698) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | ARK3 2 / 0 (≤ 32); SSPRK3 18 / 0 (≤ 10857) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | ARK3 7 / 0 (≤ 98); SSPRK3 20 / 0 (≤ 43534) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | ARK3 11 / 0 (≤ 230); SSPRK3 24 / 0 (≤ 174285) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | SSPRK3 15 / 1 (≤ 3560) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | ARK3 5 / 0 (≤ 56); SSPRK3 17 / 0 (≤ 16128) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ARK3 8 / 1 (≤ 141); SSPRK3 24 / 0 (≤ 62422) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | ARK3 12 / 0 (≤ 316); SSPRK3 28 / 0 (≤ 245587) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | ARK3 7 / 0 (≤ 98); SSPRK3 21 / 0 (≤ 36019); ETDRK4 1 / 0 (≤ 4); EXPRB43 1 / 0 (≤ 4); ROS3P 0 / 1 (≤ 4) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | ARK3 11 / 0 (≤ 219); SSPRK3 25 / 0 (≤ 147300); ETDRK4 1 / 0 (≤ 4); EXPRB43 1 / 0 (≤ 4); ROS3P 0 / 1 (≤ 4) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | ARK3 13 / 0 (≤ 470); SSPRK3 17 / 0 (≤ 262144); ETDRK4 2 / 0 (≤ 7); EXPRB43 1 / 0 (≤ 4); ROS3P 0 / 1 (≤ 4) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | ARK3 15 / 0 (≤ 982); SSPRK3 17 / 0 (≤ 262144); ETDRK4 2 / 0 (≤ 7); EXPRB43 1 / 0 (≤ 4); ROS3P 0 / 1 (≤ 4) |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | SSPRK3 13 / 0 (≤ 870) |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | SSPRK3 16 / 0 (≤ 4004) |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | SSPRK3 16 / 0 (≤ 17425) |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ARK3 7 / 0 (≤ 82); SSPRK3 26 / 0 (≤ 72959) |
| Viscous Burgers, decaying sine wave | 256 | SSPRK3 13 / 0 (≤ 431) |
| Viscous Burgers, decaying sine wave | 512 | SSPRK3 14 / 0 (≤ 1671) |
| Viscous Burgers, decaying sine wave | 1024 | SSPRK3 16 / 0 (≤ 6537) |
| Viscous Burgers, decaying sine wave | 2048 | ARK3 3 / 0 (≤ 64); ARK3-NI 3 / 0 (≤ 64); SSPRK3 20 / 0 (≤ 25785) |
| Viscous Burgers, steep shock | 512 | SSPRK3 13 / 0 (≤ 1109) |
| Viscous Burgers, steep shock | 1024 | SSPRK3 17 / 0 (≤ 4347) |
| Burgers with bistable reaction, two fronts | 256 | ARK3 3 / 0 (≤ 16); ARK3-NI 3 / 0 (≤ 16); SSPRK3 12 / 0 (≤ 535); ETDRK4 2 / 0 (≤ 8) |
| Burgers with bistable reaction, two fronts | 1024 | ARK3 5 / 0 (≤ 64); ARK3-NI 5 / 0 (≤ 64); SSPRK3 17 / 0 (≤ 8271); ETDRK4 2 / 0 (≤ 8) |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | ARK3 5 / 0 (≤ 64); ARK3-NI 5 / 0 (≤ 64); SSPRK3 20 / 0 (≤ 8695); ETDRK4 2 / 0 (≤ 8) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | SSPRK3 5 / 0 (≤ 96) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | SSPRK3 11 / 0 (≤ 313) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | SSPRK3 11 / 0 (≤ 369) |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | SSPRK3 7 / 1 (≤ 106) |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | SSPRK3 6 / 0 (≤ 128) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | SSPRK3 11 / 0 (≤ 285) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | SSPRK3 10 / 0 (≤ 516) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | SSPRK3 14 / 0 (≤ 1988) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | SSPRK3 16 / 0 (≤ 7944) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | ARK3 5 / 0 (≤ 56); SSPRK3 18 / 0 (≤ 31776) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | SSPRK3 15 / 0 (≤ 3111) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | ARK3 2 / 1 (≤ 32); SSPRK3 20 / 0 (≤ 12863) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | ARK3 5 / 1 (≤ 96); SSPRK3 23 / 0 (≤ 52445) |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | ARK3 11 / 0 (≤ 234); SSPRK3 25 / 0 (≤ 211471) |
| Fisher-KPP reaction-diffusion front | 256 | SSPRK3 4 / 2 (≤ 56); ROS3P 0 / 1 (≤ 4) |
| Fisher-KPP reaction-diffusion front | 1024 | SSPRK3 12 / 0 (≤ 1049); ROS3P 0 / 1 (≤ 4) |
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | SSPRK3 0 / 6 (≤ 30) |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | SSPRK3 4 / 5 (≤ 528) |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | SSPRK3 6 / 5 (≤ 1058) |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | SSPRK3 0 / 10 (≤ 211) |
| Zeldovich combustion front | 256 | SSPRK3 6 / 0 (≤ 56) |
| Zeldovich combustion front | 1024 | SSPRK3 12 / 0 (≤ 1050) |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | SSPRK3 8 / 1 (≤ 63) |

### (f4) Equal-error searches that did not reach the HERM error

| case | M | comparator | norm | HERM rungs Nt | reason |
|---|---|---|---|---|---|
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | SSPRK3 | l2 | 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | SSPRK3 | linf | 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | SSPRK3 | l2 | 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | SSPRK3 | linf | 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | SSPRK3 | l2 | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | SSPRK3 | linf | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | SSPRK3 | l2 | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | SSPRK3 | linf | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | SSPRK3 | l2 | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | SSPRK3 | linf | 4, 8, 16, 32, 64, 128, 256 | comparator ladder stopped at the step-count cap (largest N on its ladder 262144) |
| Viscous Burgers, decaying sine wave | 256 | BDF4 | l2 | 512 | comparator ladder stopped at the step-count cap (largest N on its ladder 32768) |
| Viscous Burgers, decaying sine wave | 256 | BDF4 | linf | 512 | comparator ladder stopped at the step-count cap (largest N on its ladder 32768) |
| Viscous Burgers, decaying sine wave | 512 | BDF4 | l2 | 512 | comparator ladder stopped at the step-count cap (largest N on its ladder 32768) |
| Viscous Burgers, decaying sine wave | 512 | BDF4 | linf | 512 | comparator ladder stopped at the step-count cap (largest N on its ladder 32768) |
| Viscous Burgers, decaying sine wave | 1024 | BDF4 | l2 | 512 | comparator ladder stopped at the step-count cap (largest N on its ladder 32768) |

### (f5) Ladder-floor outcomes (comparator already meets the HERM error at its coarsest run, N = 4)

| case | M | comparator | norm | HERM rungs Nt |
|---|---|---|---|---|
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | ETDRK4 | l2 | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | ETDRK4 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | ARK3-NI | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | SDIRK3 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | ARK3-NI | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | SDIRK3 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | ARK3-NI | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | SDIRK3 | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | ARK3-NI | linf | 4 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | SDIRK3 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | ETDRK4 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | ETDRK4 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | EXPRB43 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | EXPRB43 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | ETDRK4 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | ETDRK4 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | EXPRB43 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | EXPRB43 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ETDRK4 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | ETDRK4 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | EXPRB43 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | EXPRB43 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ETDRK4 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | ETDRK4 | linf | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | EXPRB43 | l2 | 4 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | EXPRB43 | linf | 4 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | EXPRB43 | l2 | 4 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | EXPRB43 | l2 | 4 |

### (f6) Non-monotone comparator error near N* (flagged by the search, result still exact at the first crossing)

Count of flagged pairs, comparator and norm: ARK3 l2: 5, ARK3 linf: 4, ARK3-NI l2: 3, ARK3-NI linf: 5, BDF4 l2: 3, BDF4 linf: 1, ETDRK4 l2: 1, ETDRK4 linf: 1, ROS3P l2: 2, ROS3P linf: 4, SDIRK3 l2: 3, SDIRK3 linf: 4, SSPRK3 l2: 67, SSPRK3 linf: 104. Either N*−2 also meets the error, or a stable N above N* misses it again. The reported N* is the first crossing; the cost at N* is still a measured run.


Cases where h_RK3 is undefined (explicit RK3 unstable up to its cap N = 262 144, so Δt/h_RK3 is blank): Heated rod (nonlinear conduction with switched-on source), n = 3 M 1024, Heated rod (nonlinear conduction with switched-on source), n = 3 M 2048.


## (g) Insights, each cited to a row

1. **The start exclusion flatters HERM's coarsest rungs. Read every Nt = 4 or 8 ratio with the start column beside it.**
   - The HERM start spans 3 steps. At Nt = 4 the headline cost covers 1 main step; at Nt = 8 it covers 5. A comparator's excluded start is only the ramp inside its first step.
   - All of the top 10 ratios in (a1) are on start-flagged rungs.
   - Row: heater n = 0.7, M 2048, Nt 4. Cost 78.2 f-eq, start 516.6 f-eq (87 % of the total).
     - Against SSPRK3 the ratio is 1.24e-4 without the start, 9.4e-4 with it, and 5.0e-3 in wall time.
   - The fair view is (a1b): start put back, no start flag. There the best ratio is 2.2e-3 (heater n = 0.7, M 2048, Nt 16, SSPRK3).
2. **The huge ratios against SSPRK3 are stiffness, not accuracy.**
   - SSPRK3's N* sits at its explicit stability limit.
     - Row: heater n = 0.7, M 2048. N* = 204,727, N_min = 174,286; the error jumps from 1.5e-4 to 5.6e-5 across that one step.
   - The ratio therefore falls about 3.5× per doubling of M, since the stiffness grows like M².
     - Row (c): heater n = 0.7 at ε = 1e-6, ratio against SSPRK3 0.055, 0.016, 0.0044, 0.0012 for M = 256, 512, 1024, 2048.
   - In (a1) and (a1c), 214 SSPRK3 pairs are marked "stability".
3. **Against implicit and exponential comparators limited by accuracy, HERM's best cells cost 1–3 % of the comparator's, start included.** See (a1c):

   | case | M | Nt | comparator | ratio with start |
   |---|---|---|---|---|
   | Burgers sine | 256 | 256 | BDF4 | 0.012 |
   | heater n = 0.7 | 2048 | 256 | ARK3-NI | 0.016 |
   | low-Mach n = 1 | 512 | 256 | EXPRB43 | 0.016 |
   | heater n = 3 | 256 | 64 | ETDRK4 | 0.020 |

   These are fine-Δt rungs at tight error (3e-8 down to 4e-13), where HERM needs 1 to 2 passes per step (1.0, 1.0, 1.0, 2.0 on these four rows).
4. **ARK3 is the hardest comparator. HERM's losses sit on its coarsest rungs, where the iteration contracts slowly.**
   - ARK3 accounts for 82 of the 251 losses.
   - 122 of the 251 losing pairs are on the coarsest ok rung of their ladder.
   - Losing rungs have median q = 0.46 and 9.4 passes per step. All other ok rungs have q = 0.009 and 2 passes per step.
   - Row: Buckley-Leverett T = 0.25, M 256, Nt 10, ratio 10.8 against ARK3. The pass component alone is 903 of the 2653 f-eq.
   - The front and transport cases (Buckley-Leverett, Fisher-KPP, Zeldovich, bistable Burgers) lose to ARK3 on several rungs each; see (b).
   - The same cases still win at fine Δt. Row (a2): Buckley-Leverett M 256, best 0.044 against SDIRK3 at Nt 128.
5. **Against the RK3 pair, wins that hold at every rung, start included, are confined to the diffusion-dominated cases.**
   - Best fair ARK3 cells, from (a1b):

     | case | M | Nt | ratio with start | wall ratio |
     |---|---|---|---|---|
     | heater n = 3 | 2048 | 16 | 0.059 | 0.29 |
     | heater n = 0.7 | 2048 | 256 | 0.062 | 0.26 |
     | heater n = 1 | 256 | 256 | 0.089 | 0.13 |

   - HERM wins every fair pair, start included, in only 16 of the 52 (case, M) cells.
6. **Cost against M at fixed ε (c).**
   - HERM's cost in f-eq grows slowly with M. Row: heater n = 0.7 at ε = 1e-6 costs 512, 600, 689, 773 f-eq for M = 256 to 2048, which is 1.5× for 8× the grid.
   - Against ARK3-NI the ratio is nearly flat (0.083 to 0.095).
   - Against the exponential and fully implicit comparators it rises slowly with M: ETDRK4 0.036 to 0.084, BDF4 0.19 to 0.25. HERM's advantage over them narrows as the grid is refined, but stays below 1 at every M measured.
7. **The wall does not follow the cost model, and the gap grows with M** (d).
   - In 540 of 2,362 pairs HERM is cheaper in f-eq but slower in wall time. Only 28 of them are explained by the start.
   - HERM's wall per f-eq (start included) rises about 5× from M 256 to M 2048: medians 3.3e-4 to 1.6e-3 s. ARK3's rises about 2.4×: 2.5e-4 to 5.9e-4 s.
   - At M 2048 the price of one f is 1.84e-4 s (heater price table). HERM therefore runs at about 9 f-prices of wall per priced f-eq.
   - At M ≥ 1024 the share of the error-estimate component correlates with HERM's wall per f-eq (correlation +0.89 to +0.92).
   - This points to the estimate path (complex shifted solves, Woodbury apply) or the bookkeeping, which is timed but not priced, running slower in the real run than in the isolated price loop. It is a hypothesis, not verified. The next check would be a per-component timer inside one HERM run.
   - Until then, the f-eq cost is the counted measure and the wall is a by-product. Both are reported.
8. **The halves fallback rejected 58 of the 361 HERM rungs, all at Nt ≤ 32** (f1).
   - Every one of them is still stable at T. Rows: Burgers sine Nt 4/8/16 at every M; transport n = 3 Nt 4/8/16 at every M.
   - On ok rungs the fallback fires rarely: 19 rungs, at most 10 of 21 steps (Buckley-Leverett sharp, Nt 24).
   - On ok rungs a piece is never halved a second time (max halving depth 0 on all 303).
   - Deeper halving, depth 1 to 3, happens only on rejected rungs. Depth 3 occurs on transport n = 3, Nt 4, at M 512 and 1024.
9. **ETDRK4 and EXPRB43 meet HERM's coarsest-rung error with only 4 steps on the heater n = 0.7 and n = 1 and the hot spot** (f5).
   - They integrate the stiff linear part exactly.
   - There the ratio is only a lower bound, 0.010 to 0.036. The win is likely but not proven by the exact rule.
10. **L2 and Linf agree.**
    - Over the 2,354 pairs exact in both norms, the Linf ratio divided by the L2 ratio has median 1.00 and range 0.68 to 3.13.
    - Only 10 pairs change winner between the norms.
    - Every verdict above holds in either norm.
11. **The search worked as specified.**
    - 5,627 exact outcomes, 51 not reached (all SSPRK3 or BDF4 at the step-count cap), 42 ladder floors, 0 budget hits.
    - 62 records have N* − 1 unstable (stability-limited).
    - About 200 pairs carry a non-monotone flag, almost all SSPRK3 near its stability edge.
    - Not run by design: EXPRB43 on low-Mach M 1024 and 2048. Those units are not among the job's 412, matching the old campaign, which also had no EXPRB43 there.

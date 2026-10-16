# Hot bump: verdict on the degree-3 denominator E_deg3 (2026-10-16, Opus judge)

Data: commit a3fe0be4, entry JSONs only (steps/ not fetched; not needed, see section 3).
- Job 26002023 (hot-bump queue): 41 entries. 12 ok, 25 failed_start, 4 failed_step. Runner e31_run_x3.py 151f52a4, gatecfg f3c31e54.
- Job 26013043 (positivity-damped Newton, +posdamp): 12 entries. 6 ok, 2 failed_start, 4 failed_step. Runner e31_run_x4g.py 61dcd185.
- Case: hot conduction bump, 64³, heat-step unit h = 3.23e-8, 30 steps of size M·h after the start. Error = scheme norm against the same-grid reference.
- Twins (locked E, same id without the token) are read from the earlier lane-R jobs 25751400, 25814845, 25792949, 25879404.

## 0. Verdict

**E_deg3 is ACCEPTED on 200×–1000×. It is not rejected. The ceiling (2000×–3000×) is untested, so the final acceptance waits on one ≤ 1.3 GPU-h run (section 6).**
- With the production start (ramp), E_deg3 completes 5 of 5 rungs. Its error is 0.90–0.99× the locked E at every common time after the start. It uses 40–62 % fewer heat-CG iterations, and its wall is 25–36 % lower (same-job pairs).
- **The HEM-S start (the one-step Hermite start) is REJECTED on the hot bump, with every denominator.** It failed at every rung for E_deg3, for the locked E and for pe_run (15 of 15 cells, plus 2 SMOKE cells). This is a failure of the start, not of E_deg3. Inside HEM-S, E_deg3 is the only denominator that never lost positivity.
- pe_run is dominated: 1.2–1.5× the locked E's error, and it fails at 1000× (step 3, cap_hit), where both other denominators complete.
- +posdamp rescues 0 of 5 type-(b) cells. It turns each one into a type-(c) failure at the same step. Where no positivity was lost, it is silent and bit-identical.
- The X3 spectrum job stays HELD (it runs only if E_deg3 is rejected).
- L003: all numbers cohere. No STOP.

## 1. Per-cell table, job 26002023 (every hot-bump cell; never pooled)

Columns: arm = denominator × start × solver option. "Err" = error at the last reference-covered unit (u), against the 64³ reference. f = f evaluations, whole cell. Wall = plain measured entry wall of the cell (start + steps), s. Class: see section 3.

Denominators: locked E (5 solves); E_deg3 = [1, −11/16, 5/24, −1/32] (3 solves); pe_run. Starts: ramp (production; 6–8 doubling steps, 7.8 → M/2 units) or HEM-S. Solver options: none, +hpred (X4 Hermite predictor as Newton guess), +psbdf2 (SBDF2 predictor as guess).

### 1a. Ramp start, no predictor change (the denominator comparison)

| M | arm | status | Err (u) | err at unit 6000 | f | wall s | heat-CG its | twin job |
|---|---|---|---|---|---|---|---|---|
| 200 | E_deg3 + ramp | ok | 1.623e-5 (6200) | 1.682e-5 | 131 | 12.2 | 5228 | — |
| 200 | locked E + ramp | ok | 1.637e-5 (6200) | 1.696e-5 | 134 | 15.7 | 8731 | 25751400 |
| 200 | pe_run + ramp | ok | 1.975e-5 (6200) | 2.047e-5 | 139 | 15.9 | 13768 | — |
| 300 | E_deg3 + ramp | ok | 2.355e-5 (9000) | 3.629e-5 | 134 | 12.7 | 5675 | — |
| 300 | locked E + ramp | ok | 2.459e-5 (9000) | 3.792e-5 | 137 | 16.9 | 9817 | same job |
| 300 | pe_run + ramp | ok | 3.091e-5 (9000) | 4.760e-5 | 145 | 17.3 | 15921 | — |
| 500 | E_deg3 + ramp | ok | 3.375e-5 (15500) | 9.031e-5 | 136 | 12.8 | 6232 | — |
| 500 | locked E + ramp | ok | 3.509e-5 (15500) | 9.418e-5 | 145 | 19.5 | 12526 | 25751400 |
| 500 | pe_run + ramp | ok | 4.890e-5 (15500) | 1.310e-4 | 149 | 19.6 | 19886 | — |
| 750 | E_deg3 + ramp | ok | 4.981e-5 (21000) | 1.772e-4 | 141 | 13.8 | 7068 | — |
| 750 | locked E + ramp | ok | 5.275e-5 (21000) | 1.896e-4 | 147 | 21.7 | 14257 | same job |
| 750 | pe_run + ramp | ok | 7.763e-5 (21000) | 2.798e-4 | 160 | 23.1 | 24883 | — |
| 1000 | E_deg3 + ramp | ok | 5.367e-5 (31000) | 2.768e-4 | 140 | 13.7 | 7357 | — |
| 1000 | locked E + ramp | ok | 5.727e-5 (31000) | 3.004e-4 | 153 | 26.4 | 19468 | 25751400 |
| 1000 | pe_run + ramp | **failed_step 3, cap_hit** | last good 1.199e-3 (2000) | — | 60 | 13.3 | 11829 | — |

Notes.
- M = 300 and 750: the reference covers only some multiples, so "Err" is at unit 9000 / 21000, not the window end.
- E_deg3 / locked E error ratio, every common unit after the start: 200× 0.989–0.992; 300× 0.954–0.958; 500× 0.936–0.962; 750× 0.918–0.944; 1000× 0.900–0.971. At unit 1000 (inside the start) E_deg3 is 2.2 % higher at 500× and 1000× (4.907e-4 vs 4.801e-4).
- E_deg3's accepted stops: E1 at every step except 1 / 3 / 4 steps at 500× / 750× / 1000×, which stop on the relative-residual clause S0_rel1e-6 (an accepting clause). No step was refused.
- Wall: 300× and 750× are the same-job pairs (−25 %, −36 %). The other three pairs are cross-job (−22 %, −34 %, −48 %). The CG counts are hardware-independent and carry the cost claim: E_deg3's CG count grows 1.4× from 200× to 1000×; the locked E's grows 2.2×.

### 1b. HEM-S start (one-step Hermite start, no ramp)

Every cell failed in the start (status failed_start, 0 march steps). The failing step is the HEM-S step itself (size M units, guess = u_n).

| M | denominator | clause | passes | G/G0 at stop | first positivity loss | f | wall s | class |
|---|---|---|---|---|---|---|---|---|
| 200 | E_deg3 | FAIL_floor_gt_1e-3 | 9 | 0.041 | none | 11 | 1.1 | c |
| 300 | E_deg3 | FAIL_floor_gt_1e-3 | 9 | 0.038 | none | 11 | 1.2 | c |
| 500 | E_deg3 | FAIL_floor_gt_1e-3 | 9 | 0.035 | none | 11 | 1.3 | c |
| 750 | E_deg3 | FAIL_floor_gt_1e-3 | 10 | 0.031 | none | 12 | 2.0 | c |
| 1000 | E_deg3 | FAIL_floor_gt_1e-3 | 10 | 0.030 | none | 12 | 1.8 | c |
| 200 | locked E | FAIL_floor_gt_1e-3 | 9 | 0.036 | none | 11 | 3.4 | c |
| 300 | locked E | FAIL_floor_gt_1e-3 | 9 | 0.033 | none | 11 | 3.6 | c |
| 500 | locked E | FAIL_floor_gt_1e-3 | 6 | 0.070 | none | 8 | 15.2 | c |
| 750 | locked E | nonfinite | 4 | 0.39 → NaN | after pass 4 | 6 | 23.4 | b |
| 1000 | locked E | nonfinite | 5 | 0.24 → NaN | after pass 5 | 7 | 36.3 | b |
| 200 | pe_run | cap_hit | 10 | 0.015 | none | 12 | 3.2 | c |
| 300 | pe_run | cap_hit | 10 | 0.018 | none | 12 | 3.5 | c |
| 500 | pe_run | cap_hit | 10 | 0.033 | none | 12 | 13.3 | c |
| 750 | pe_run | nonfinite | 3 | 1.7 → NaN | after pass 3 | 5 | 12.0 | b |
| 1000 | pe_run | nonfinite | 1 | NaN | after pass 1 | 3 | 1.8 | b |
| SMOKE 200 | E_deg3 | FAIL_floor_gt_1e-3 | 9 | 0.041 | none | 11 | 1.1 | c |
| SMOKE 200 | locked E | FAIL_floor_gt_1e-3 | 9 | 0.036 | none | 11 | 3.5 | c |

- The E_deg3 HEM-S Newton history is monotone at every rung: G/G0 = 1, 0.14, 0.10, 0.078, 0.064, 0.054, 0.047, 0.041, 0.037, 0.033, 0.030 (1000×). That is a linear contraction of about 0.88 per pass from pass 2 on. It stalls well above the 1e-3 floor. It never diverges.
- The locked E and pe_run histories turn upward before the NaN (locked E 1000×: 0.093 → 0.24 → NaN). The positivity loss follows the divergence.
- The same stall is on record for the locked E's older Hermite start: it failed step 1 at every rung from 50× to 3000× (ADMISSIBILITY_GUARD_20261015.md, table, Task 2).

### 1c. Ramp start with a replaced Newton guess (one change: the predictor)

| M | arm | status | failing step (size, units) | clause | passes | G/G0 at stop | guess admissible | class | f | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 | locked E + hpred | failed_step | step 2 | FAIL_floor_gt_1e-3 | 2 | 1.94 | yes | c | 39 | 5.2 |
| 300 | locked E + hpred | failed_start | ramp 7 (150) | cap_hit | 10 | 0.0062 | yes | c | 42 | 5.5 |
| 500 | locked E + hpred | failed_start | ramp 6 (125) | cap_hit | 10 | 0.0026 | yes | c | 38 | 4.8 |
| 750 | locked E + hpred | failed_start | ramp 7 (187.5) | FAIL_floor_gt_1e-3 | 2 | 1.74 | yes | c | 39 | 5.2 |
| 1000 | locked E + hpred | failed_start | ramp 6 (125) | cap_hit | 10 | 0.0026 | yes | c | 38 | 4.8 |
| SMOKE 200 | locked E + hpred | failed_step | step 2 | FAIL_floor_gt_1e-3 | 2 | 1.94 | yes | c | 39 | 5.2 |
| 200 | locked E + psbdf2 | failed_step | step 2 | cap_hit | 10 | 0.011 | not recorded | c (inferred) | 48 | 5.2 |
| 300 | locked E + psbdf2 | failed_start | ramp 7 (150) | cap_hit | 10 | 0.0014 | not recorded | c (inferred) | 43 | 4.9 |
| 500 | locked E + psbdf2 | failed_start | ramp 6 (125) | cap_hit | 10 | 0.0005 | not recorded | c (inferred) | 38 | 4.6 |
| 750 | locked E + psbdf2 | failed_start | ramp 7 (187.5) | FAIL_floor_gt_1e-3 | 4 | 0.37 | not recorded | c (inferred) | 41 | 4.7 |
| 1000 | locked E + psbdf2 | failed_start | ramp 6 (125) | cap_hit | 10 | 0.0005 | not recorded | c (inferred) | 38 | 4.6 |

- Both predictors fail at every rung. The same ramp with the guess u_n passes these steps at every M from 50× to 2450×. So the predictors make the guess worse than u_n on this case. +hpred at 200× / 750× raises the residual in pass 1 (G/G0 1.8, 1.7).
- 500× and 1000× give the same failure to all digits, as they must: the ramp schedule (7.8, 7.8, 15.6, 31.25, 62.5, 125, …) does not depend on M, so ramp step 6 is the same computation.

### 1d. Identity

- SMOKE TGVm_64 10× n36: 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10 / 20 / 30. **PASS.**

## 2. Per-cell table, job 26013043 (+posdamp; twin = same id without it)

| cell | status | failing step / clause | posdamp: passes fired, smallest θ | twin outcome | effect |
|---|---|---|---|---|---|
| SMOKE TGV n44 (off) | ok | — | — | — | identity PASS (three numbers exact) |
| SMOKE TGV n3+posdamp | ok | — | silent | — | on-path identity PASS (unit 30 = 5.484508254404822e-09) |
| SMOKE HOT 200× n3 | ok | — | — | — | self-check completes |
| locked E 2450× | ok | — (no reference multiples) | 0, θ = 1 | ok, identical f 167 / CG 33619 | none (silent) |
| locked E 3000× | failed_step 3 | cap_hit, G/G0 1.3e-3 | 0, θ = 1 | failed_step 3 cap_hit, same history | none (silent) |
| E_deg3 + HEM-S 1000× | failed_start | HEM-S floor, G/G0 0.030 | 0, θ = 1 | same, G history identical | none (silent) |
| E_deg3 + HEM-S 750× | failed_start | HEM-S floor, G/G0 0.031 | 0, θ = 1 | same, G history identical | none (silent) |
| locked E + Hermite 1000× | ok (ramp fallback) | Hermite step 1: floor, G/G0 0.24 | 5 passes, θ down to 8.7e-18 | Hermite step 1 nonfinite after pass 5, ramp fallback, ok | b → c; end error identical (5.729e-5); wall +23 s |
| locked E + Hermite 2000× | ok (ramp fallback) | Hermite step 1: floor, G/G0 0.14 | 1 pass, θ 0.32 | nonfinite after pass 8, fallback, ok | b → c; end error identical (8.588e-5) |
| locked E + Hermite 2450× | failed_step 3 | Hermite step 1 cap_hit (θ 0.35), then march step 3 cap_hit G/G0 7.3e-4 | 1 (Hermite), 0 (march) | Hermite nonfinite after pass 10, march step 3 cap_hit | b → c in the start; same march failure |
| locked E + ts1 1000× | failed_step 1 | floor, G/G0 1.36 after 4 passes | 2 passes, θ 0.35 | nonfinite after pass 3 | b → c; not rescued |
| locked E + ts1 2450× | failed_step 1 | floor, G/G0 0.22 after 10 passes | 1 pass, θ 0.050 | nonfinite after pass 10 | b → c; not rescued |

**Does posdamp rescue type-(b) failures? No.** 0 of 5.
- In every type-(b) cell the residual rises **before** the damping fires. Hermite 2000×: G/G0 0.048 → 0.056 at θ = 1, then 0.14 at θ = 0.32. ts1 1000×: 0.11 → 0.62 at θ = 0.86. Hermite 1000×: 0.10 → 0.60 at θ = 0.98, then θ collapses to 0.
- So Newton is already diverging, and the positivity loss is its symptom. Keeping the iterate inside the admissible set (min T ≥ 0.1·min T(u⁰)) does not restore convergence.
- Type (b) is type (c) seen later. The fix has to act on convergence (the Jacobian, the step size or the start), not on admissibility.
- Cost when it fires: up to +23 s wall per Hermite step (1000×), from the extra damped passes and bisection. Silent cells: +0.0–0.7 s.

## 3. Failure classification

Rules (ADMISSIBILITY_GUARD_20261015.md):
- (a) inadmissible guess: `e16.pos_u0.positive == false`;
- (b) the Newton update leaves the admissible set: `first_positivity_loss.stage == "after pass k"`;
- (c) genuine non-convergence: cap_hit / floor, with no positivity loss.

| job | failed cells | (a) | (b) | (c) |
|---|---|---|---|---|
| 26002023 | 29 | 0 | 4 (HEM-S: locked E 750×, 1000×; pe_run 750×, 1000×) | 25 |
| 26013043 | 6 | 0 | 0 | 6 (2 silent HEM-S, 1 silent locked E 3000×, 3 converted from b) |

The 25 type-(c) cells of 26002023:
- 17 HEM-S cells: E_deg3 5 + 1 SMOKE; locked E 3 + 1 SMOKE; pe_run 3 (cap_hit).
- 1 pe_run ramp cell (1000× march step 3, cap_hit).
- 6 +hpred cells.
- 5 +psbdf2 cells.

Notes on the classification.
- **+psbdf2 is classified by inference.** Its records carry no `e16` block (known: it is written only for arm ii). But every pass of every failing step has a finite residual (G/G0 finite to the stop). In this code, p < 0 makes the residual non-finite (ADMISSIBILITY_GUARD, Task 1: pass 5 at 1000× reached p = −0.0118, and the next residual is NaN). Also, no step stopped with `nonfinite_before_solve` at 0 passes. So no inadmissible guess and no inadmissible iterate was evaluated.
- **+hpred guesses are admissible** (`pos_u0.positive = true`, min T 0.393 in all 6). So these are (c), not (a), even though the guess is the change. The guess is admissible but worse than u_n.
- **The entry JSONs are sufficient.** The failing-step records (start.hermite_step, start.ramp_steps[i], steps[j]) carry `e16`, the per-pass G history, the clause and the posdamp θ per pass. No steps/ fetch is needed for this verdict.

**What the 25 failed starts mean, in light of the grid check.**
- None of the 25 is the production ramp start failing.
  - 17 are HEM-S cells, which have no ramp.
  - 8 are ramp starts whose Newton guess was replaced (+hpred, +psbdf2). They fail at ramp step 6 or 7 (125–187.5 units), a step the u_n-guess ramp passes at every M from 50× to 2450×.
- On 64³ the production ramp start has not failed below 3000×.
- The grid-check failure is a different cell: the 128³ ramp with the u_n guess fails at ramp step 9 (1225 h_128 = 9.9e-6) on the floor clause. It is the same class, though: type (c), a Newton floor with admissible iterates, which appears once a single implicit step becomes large in heat units.
- So the hot bump has one failure mechanism across all three findings: slow linear Newton convergence on one big early step. Examples: HEM-S takes the full step M at once (200–1000 units); +hpred / +psbdf2 hand Newton a worse guess; the 128³ ramp meets a stiffer operator at a smaller step.
- The ramp's small early steps are what keep the production start inside Newton's convergence region on 64³.
- Whether E_deg3 moves the 128³ ramp-step-9 floor is untested. It is in the next run.

## 4. Tri-objective verdict on E_deg3 (matched M, one change vs the locked E)

| axis | E_deg3 vs locked E, hot bump 64³, ramp start, 200–1000× |
|---|---|
| accuracy | lower error at every common unit after the start: 0.90–0.99×. Same convergence trend between rungs (section 5). |
| cost | f −2 to −13 per cell (131–141 vs 134–153). Heat-CG iterations −40 % (200×) to −62 % (1000×). Wall −25 % / −36 % (same-job pairs, 300× / 750×). |
| stability | 5/5 complete, like the locked E (5/5). Inside HEM-S (failing for every denominator) E_deg3 is the only one with monotone Newton and no positivity loss (locked E and pe_run lose positivity at 750× and 1000×). **Not tested at the ceiling: 2000× / 2450× (locked E ok) and 3000× (locked E fails).** |

- Against pe_run: E_deg3 dominates on all three axes. pe_run's error is 1.2–1.5× the locked E's, it costs more, and it fails at 1000×.
- Against the fallbacks: the degree-4 two-real-pole candidate was not run, and no data here calls for it.
- **Verdict:** ACCEPTED on 200×–1000×. Final acceptance is conditional on the ceiling run. It is rejected only if it fails at 2000× or 2450×, where the locked E completes (that would be a lower ceiling, i.e. a failure on a transient).
- **The HEM-S part of the target stack is not usable on the hot bump.** It fails for every denominator. The production ramp start stays on this case. This needs Sanaa's attention: the evening orders name "E_deg3 … HEM-S start" as the target.

## 5. L003 consistency checks: no contradiction, no STOP

- **Identity.** n36 / n44 / n3+posdamp give the three numbers exactly.
- **Silent cells equal their twins.**
  - posdamp-silent cells reproduce their twins: locked E 2450× and 3000× (same f, CG, passes and error), and E_deg3+HEM-S 750× / 1000× (same G history).
  - Hermite+posdamp 1000× / 2000× end errors equal the no-posdamp twins (5.729e-5, 8.588e-5), because both fell back to the same ramp.
- **Grid-check agreement.** The grid check quotes the 1000× error 6.98e-4 and the 500× error 2.65e-4 at unit 2000. The entries read 6.983e-4 and 2.650e-4.
- **Reference bar.** The smallest error judged here is 1.62e-5, against a 64³ reference bar ≤ 6.0e-10. So R_t ≥ 2.7e4, and no verdict here is reference-limited.
- **Order between rungs** (error at unit 6000; p = log(e₂/e₁) / log(M₂/M₁)):

| rungs | E_deg3 p | locked E p |
|---|---|---|
| 200 → 300 | 1.90 | 1.98 |
| 300 → 500 | 1.78 | 1.78 |
| 500 → 750 | 1.66 | 1.73 |
| 750 → 1000 | 1.55 | 1.60 |

  - Both denominators follow the same trend. At unit 6000 the start error is still a large part of the error at high M: the start-oracle cells sit at 0.77–0.83× of the ramp cells at 500–1000×. So p below 3 is expected here, not an order loss.
- **The start-phase identity.** 500× and 1000× share the error at unit 1000 to all printed digits, for each denominator (E_deg3 4.907e-4; locked E 4.801e-4). The M-independent ramp schedule explains this: 500×'s ramp is a prefix of 1000×'s, and its first march step is 1000×'s last ramp step. The same holds for +hpred / +psbdf2 (identical failures at 500× and 1000×). The match is exact, and it is predicted.

## 6. Next run (READY, not launched; ≤ 1.3 GPU-h; inside the 3 GPU-h fix cap)

**`E31_lock_scheme/code/queue_R_x4_edeg3ceil_v1.txt`.** sha256 7208254e9a2d51b22a9c9ce511f53ab5fe9c9741c684c621c44b4602fa34fe4c; a copy is in `X4_hem_novelty/scheme/queues/`. 5 ids, one change per cell (+edeg3 vs the recorded locked-E twin):
1. `SMOKE|TGVm_64|x10|n48`: fresh identity. It must read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP.
2. `OURS|HOT_64|x2450|base+e36+edeg3`: the twin is ok.
3. `OURS|HOT_64|x3000|base+e36+edeg3`: the twin fails at step 3, cap_hit.
4. `OURS|HOT_64|x2000|base+e36+edeg3`: the twin is ok, with end error 8.583e-5.
5. `OURS|HOT_128|x2450|base+e36+edeg3`: the twin fails in the ramp, step 9, floor. This cell also answers whether E_deg3 moves the grid-check 128³ start failure.

Pre-registered reading (also in the queue header):
- **Accept (final)** if 2000× and 2450× complete, and the 2000× end error is ≤ 1.1 × 8.583e-5.
- **Reject** if either of them fails while its locked twin completes. Then the fallback is the degree-4 candidate, and the X3 spectrum job is unblocked.
- 3000× and 128³ 2450× are informational: a completion there is a stability gain.

What to deploy, and the gate:
- **Nothing new to deploy except the queue file.** It reuses the deployed runner e31_run_x3.py 151f52a4, the chain e31_job_x3.slurm a9b2c156, gatecfg f3c31e54, and the set pe_deg3.json 203ddffe.
- **Sha gate** (Sonnet launcher, on ORCD, before sbatch): the four shas above plus the queue's sha. Any mismatch means STOP.
- **Parse check done on the laptop.** In a fresh process, with e31_run_x3 imported and a stub before jax, all 5 ids reach the setup stub, and the +edeg3 ids load set pe_deg3. A negative control (+edeg3+hermite) is refused. PASS.
- **Launch line:** from code/, `sbatch -J e31_X4ceil -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_edeg3ceil_v1.txt,E31_NICE=200 e31_job_x3.slurm`.
- The permission classifier has refused lane-R submissions twice tonight, so this launch may need Sanaa.

Not recommended now:
- More +posdamp or +admguard runs: they cannot act on type (c).
- The HEM-S start on the hot bump: it fails for every denominator. A HEM-S fix (Jacobian of the Ṅ term / sub-stepped first step) is an Opus code item, not a run.

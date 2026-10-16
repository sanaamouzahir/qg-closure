# Embedded estimator ladders, Taylor–Green P9 + Hermite predictor, W-form record timeout (2026-10-16, Opus judge + code)

Data: fetched result entries at commit 63749502 (entries < 400 KB only). Production twins: job 25751400 (strong heater) and 25751789 (Taylor–Green 64³ late window, 98× and 120×). Loosened-factor cells: jobs 26002024, 25915687. Extraction: throwaway scripts in the session scratchpad, entries only, float64.

Provenance correction: jobs 26009123 and 26009124 ran `e31_run_x3.py` sha **151f52a4** (entry `code_sha256`), through `e31_job_x3.slurm`, as their READY note says. The runner `e31_run_x4e.py` c1885da9 belongs to the W-form job 26016354 only.

Identity cells (units 10 / 20 / 30): n37 (26009123), n38 (26009124), n41 (26016354) all read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09. **PASS.** Their f differ (1034 / 1062 / 1152) only because n is the number of intervals (36 / 37 / 40 steps); f = 42 + 28 per extra step, as for every earlier identity cell.

Words used below:
- **M×**: the step is M times the RK3 step of the case. **f**: raw f count of the cell. **plain wall**: measured wall of the cell (start + steps), seconds, one L40S.
- **E1 rule**: accept a Newton pass when the solve-error estimate ŝ ≤ F·e_est, F = 0.1, plus the residual guard |G| ≤ 10⁻³|G⁰|. e_est is the step's time-error estimate.
- **Production estimator**: on the first march step, the step-1 formula `24·α` with nodes (t_{n+1} twice, t_n twice, t_{n−1}). On later steps, the 5-node formula with nodes (t_{n+1} twice, t_n, t_{n−1}, t_{n−2}): e = (7/1440)·h·|4hṄ_{n+1} − (22/3)N_{n+1} + 12N_n − 6N_{n−1} + (4/3)N_{n−2}|. Both are exact on quartics in t.
- **Embedded estimator** (+embnd: bound form; +embest: rational form): α = hṄ_n + ¼N_{n−1} + N_n − (5/4)N_{n+1} + ½hṄ_{n+1}. Bound form e = W_b·h·|α| with W_b = 0.11585. Rational form e = h·|E(X)⁻¹EW_ω(X)α|.

## 1. Strong-heater estimator ladders (job 26009123): no change except an implicit loosening of F

### 1a. Per cell (strong heater 128³, exact products, linear upwind-5, ramp start)

Columns "passes" and "inner" are cell totals. The order column is the pair order against the previous rung, at a checkpoint common to both rungs. "=" means bit-identical to production: same residual sequence on every step, same errors.

| M | arm | status | end error (unit) | vs prod. | f | plain wall s | passes | inner | accepting clauses (march) | order |
|---|---|---|---|---|---|---|---|---|---|---|
| 450 | prod. | ok (19) | 7.070165e-05 (9000) | — | 99 | 89.0 | 57 | 87 | E1 19 | 0.998 (90→450) |
| 450 | embnd | ok | 7.070165e-05 | = | 99 | 88.9 | 57 | 87 | E1 19 | 0.998 |
| 450 | embest | ok | 7.070165e-05 | = | 99 | 110.1 | 57 | 87 | E1 19 | 0.998 |
| 1000 | prod. | ok (12) | 1.820195e-04 (13000) | — | 96 | 127.9 | 57 | 129 | E1 10, floor 2 | — |
| 1000 | embnd | ok | 1.820195e-04 | = | 96 | 127.8 | 57 | 129 | E1 10, floor 2 | — |
| 1000 | embest | ok | 1.820195e-04 | = | 96 | 153.5 | 57 | 129 | E1 10, floor 2 | — |
| 1500 | prod. | ok (8) | 2.797892e-04 (13500) | — | 66 | 134.7 | 28 | 136 | E1 7, floor 1 | 1.020 (1000→1500 @12000) |
| 1500 | embnd | ok | 2.800131e-04 | ×1.0008 | 65 | 262.9 | 27 | 308 | E1 7, floor 1 | 1.028 |
| 1500 | embest | ok | 2.800131e-04 | ×1.0008 | 65 | 277.4 | 27 | 308 | E1 7, floor 1 | 1.028 |
| 2250 | prod. | ok (5) | 4.075626e-04 (13500) | — | 67 | 175.2 | 26 | 163 | E1 5 | 0.928 (1500→2250 @13500) |
| 2250 | embnd | ok | 4.077183e-04 | ×1.0004 | 62 | 160.1 | 21 | 149 | E1 5 | 0.927 |
| 2250 | embest | ok | 4.077183e-04 | ×1.0004 | 62 | 175.1 | 21 | 149 | E1 5 | 0.927 |
| 2600 | prod. | ok (4) | 4.491003e-04 (13000) | — | 68 | 218.8 | 28 | 203 | E1 4 | 0.945 (1000→2600 @13000) |
| 2600 | embnd | ok | 4.491003e-04 | = | 68 | 218.8 | 28 | 203 | E1 4 | 0.945 |
| 2600 | embest | ok | 4.491003e-04 | = | 68 | 236.4 | 28 | 203 | E1 4 | 0.945 |

Self-checks: SMOKE H1_128 50× n3, embnd and embest both ok, 2.0081934e-07, f 19, f-law 6/6. The f-law holds on every step of every cell (14 to 26 of 14 to 26). The 8 rungs at 10, 20, 50 and 90× stayed on ORCD (> 400 KB). Fetch item F3 below; prediction in 1d.

### 1b. Mechanism: why the errors are bit-identical, and why embnd equals embest

1. **The embedded α is the production step-1 formula.** Expanded in Taylor series, 24·α equals the production step-1 vector `12hṄ_{n+1} − 30N_{n+1} + 24N_n + 24hṄ_n + 6N_{n−1}` term by term. So the bound form is e_emb = (24·W_b)/(1440/7)·e_step1 = **0.99305·e_step1**. The recorded ratio on the first march step is 0.99304 at every rung.
2. **On every later step the production code switches to the 5-node formula. On this case that formula gives 3.6–3.9× less.** Production median of e_step1 / e_regular: 3.60 / 3.77 / 3.64 / 3.90 / 3.77 at 450 / 1000 / 1500 / 2250 / 2600×. The embedded e_est is the step-1 value carried to every step, so it is 3.6–4.0× the production e_est on steps ≥ 2 (recorded ratio max 3.81 to 4.03).
3. **So the arm is a loosening of F, to F_eff = 0.1 × 3.6–4.0 ≈ 0.36–0.40 on steps ≥ 2.** The tolerance ladder already showed that loosening is null (report TOLLADDER_WINS_20261016.md §2). The cells prove the equivalence bitwise, across jobs:
   - 1500× embnd = the F = 0.3 cell of job 26002024: same residual sequence on every step, same errors (2.800130794924562e-04), f 65, passes 27, inner 308. The doubled wall (262.9 vs 134.7 s) is that cell's known Krylov doubling.
   - 2250× embnd = the F = 1.0 cell of job 25915687, bitwise (4.077182567810429e-04, f 62, passes 21).
   - Why 1500× follows F = 0.3 and 2250× follows F = 1: the last 2250× step has a pass with raw ŝ/e_prod = 0.379. That rejects at F = 0.3 and accepts at F_eff = 0.395 (embedded q = 0.0958 ≤ 0.1). At 1500× the deciding pass lies above F_eff.
   - At 450, 1000 and 2600× no pass has q between 0.1 and F_eff where the guard is already satisfied. The guard, the floor clause or E1's earliest pass (pass 2) binds, as in the ladder. Same iterates, same errors to every digit.
4. **embnd = embest because the rational damping does nothing here.** The two e values differ by at most 2.1e-5 / 3.7e-4 / 1.8e-3 / 1.6e-2 / 3.4e-2 relative at 450 / 1000 / 1500 / 2250 / 2600×. No acceptance decision falls inside that band, so the iterates are identical.
   - Meaning: α carries almost no content in stiff heat modes (|x| ≫ 1). The |x|³/35 overestimate that the embedded estimator corrects is not what sets the E1 decisions on this case.
   - Cost of the rational form: 24 to 48 extra heat CG solves per step (487 to 1404 CG iterations). Plain wall +24 / +20 / +6 / +9 / +8 % over embnd.

### 1c. What it means for the strong-heater first-order puzzle (new evidence, inference flagged)

- **Measured.** The production time-error estimate scales like **h^1.5**, not h^5, over the whole ladder. Per-step median e_regular: 6.25e-9 / 1.8e-8 / 7.37e-8 / 1.76e-7 / 2.02e-6 / 7.06e-6 / 1.3e-5 / 2.46e-5 / 3.15e-5 at 10 / 20 / 50 / 90 / 450 / 1000 / 1500 / 2250 / 2600×. The successive log-slopes are 1.53, 1.54, 1.48, 1.52, 1.57, 1.51, 1.57, 1.70.
  - Two 5-node stencils, both exact on quartics, disagree by a nearly constant factor of 3.6–3.9 from 450× to 2600×. On a function that is smooth on the scale h they would agree.
- **Inference (not a measurement).** h⁴N⁽⁴⁾ is not resolved at any rung from 10× to 2600×. N(t) at fixed cells behaves like a function of limited regularity (local slope h^1.5, i.e. about C^{1.5} in time).
  - This fits the Stage-0 statement that the heaters are first order for every method (front band, spec v2.4 §4.4).
  - It also fits two Stage-0 findings: the RK3 h/4 reference is not asymptotic (p = −0.44), and RK3 and ours show the same irregular one-step orders from the same states (§4.5).
  - Plus point 4 above: the defect is not in stiff heat modes, since rational damping changes e by ≤ 3.4 %.
- **Consequence.** No estimator change and no tolerance change can restore order 2 on this case. The order deficit is a regularity property of the strong-heater solution, not of the solve, the stop rule or the estimator. The two open audits (tightening ladder 26060691; W-form record, §3) remain the direct tests of the solve side. This finding predicts both null.

### 1d. Tri-objective verdict (per arm)

- **Accuracy.** Unchanged: bit-identical at 450 / 1000 / 2600×, within 8e-4 relative at 1500 / 2250×. Pair orders 1.028 / 0.927 / 0.945 against production 1.020 / 0.928 / 0.945.
- **Stability.** Unchanged: all 5 rungs complete, same clauses, same ceiling (2600× completes on the extended window, as production does).
- **Cost.** embnd: f −1.5 % (1500×) and −7.5 % (2250×), otherwise equal. Plain wall ×1.95 at 1500× (the F = 0.3 Krylov doubling), ×0.91 at 2250×, otherwise equal. embest: the same iterates at +6–24 % wall.
- **Verdict.** On the strong heater the embedded estimator is an implicit F ≈ 0.4. **embest is dominated by embnd.** Neither is a lock candidate on this evidence. The estimator's purpose, a correct stiff-mode error estimate, is not exercised here; it can only be judged on a case where α has stiff content (hot bump, Taylor–Green). No such cells are in this job.
- **Prediction for the 8 unfetched rungs (10–90×).** Bit-identical to production. At those rungs every march step stops at pass 2, E1's earliest. A larger e_est cannot stop earlier, and the first-step embedded e_est is only 0.7 % smaller. If any of them differs, it is by one pass on the first march step. Fetch item F3 checks this.

## 2. Taylor–Green 64³ late window, P9 preconditioner and Hermite predictor (job 26009124)

### 2a. Per cell (extended window 600 units, exact products, ramp start)

| M | arm | status | where / clause | end error (600) | f | plain wall s | passes | GCRO inner | tangents (outer) |
|---|---|---|---|---|---|---|---|---|---|
| 98 | control (25751789) | ok (5) | — | 9.944784e-06 (588) | 50 | 310.1 | 27 | 2700 | 5648 |
| 100 | control | ok (5) | — | 1.085014e-05 | 53 | 348.9 | 30 | 3000 | 6261 |
| 100 | +hpred | ok (5) | — | 1.037108e-05 (×0.956) | 48 | 314.2 | 27 | 2700 | 5638 |
| 100 | +p9pc | failed_start | ramp step 5 (h = 50), FAIL_floor_gt_1e-3, G stalls at 0.484·G⁰ | — | 18 | 171.3 (start) | — | 4 × 100 cap | 914 |
| 100 | +p9pc20 | failed_start | identical to +p9pc bitwise | — | 18 | 171.6 | — | 4 × 100 cap | 914 |
| 120 | control (25751789) | failed_step | j = 2, cap_hit (10 passes, G/G⁰ 6.6e-4 at the cap, E1 never satisfied) | — | 30 | 131.5 | 10 | 1000 | 2418 |
| 120 | +hpred | failed_step | j = 2, cap_hit (G/G⁰ 8.2e-4) | — | 28 | 128.4 | 10 | 1000 | 2390 |
| 120 | +p9pc / +p9pc20 | failed_start | ramp step 5 (h = 60), floor 0.554·G⁰ (identical) | — | 18 | 194.4 / 194.8 | — | 4 × 100 | 938 |
| 150 | control | failed_step | j = 2, FAIL_floor_gt_1e-3 (floor 0.050·G⁰) | — | 29 | 103.3 | 6 | 600 | 1857 |
| 150 | +hpred | failed_step | j = 2, floor (0.036·G⁰) | — | 29 | 125.1 | 8 | 800 | 2295 |
| 150 | +p9pc | failed_start | ramp step 6 (h = 75), floor 0.405·G⁰ | — | 22 | 231.7 | — | 4 × 100 | 1086 |
| 150 | +p9pc20 | failed_start | ramp step 6, floor 0.552·G⁰ | — | 21 | 198.0 | — | 3 × 100 | 885 |
| 200 | control | failed_step | j = 2, floor (0.191·G⁰) | — | 31 | 134.9 | 6 | 600 | 2439 |
| 200 | +hpred | failed_step | j = 2, floor (0.245·G⁰) | — | 29 | 132.1 | 6 | 600 | 2419 |
| 200 | +p9pc / +p9pc20 | failed_start | ramp step 5 (h = 50): bitwise the 100× failure (same h_r = 6.25) | — | 18 | 171.8 / 170.9 | — | 4 × 100 | 914 |

Self-checks: SMOKE 100× n3 +hpred ok, f 28, its first two march steps equal the 100× +hpred cell's (G⁰ 2.08 / 0.605). **SMOKE 100× n3 +p9pc failed_start**, the same ramp-step-5 failure. The self-check of the P9 switch therefore failed, but the chain does not gate on self-checks, so the 8 P9 cells that followed added no information. The f-law holds on every recorded step.

### 2b. Was 100×+ inside the production ceiling?

- The production ceiling of Taylor–Green 64³ late window is **98×** (Stage 0; on the exact base: 98× ok, 120× cap_hit at j = 2, job 25751789).
- **100× is a new rung inside the known bracket [98, 120).** The control completes it, so the bracket narrows to **[100, 120)**.
- **120×, 150× and 200× are above the known failing rung.** The control was expected to fail there and does (failure classes in 2d). Only an arm that raised the ceiling could pass. Neither did: +hpred fails at the same step with the same clause as the control at 120 / 150 / 200×.

### 2c. Why P9 fails at start

- **Pattern.** The failure depends on the step size h only, not on M:
  - It fails at h = 50 (100× and 200×, bitwise identical, because both ramps have h_r = 6.25), at h = 60 (120×) and at h = 75 (150×).
  - It passes h ≤ 37.5, but already needs more outer vectors than the control from h = 25. The ratio of outer GCRO vectors P9 / control is about 0.86 at h = 6.25, 1.6 at h = 25 (100× ramp step 4: 15 + 12 vs 10 + 7), 3.3 at h = 37.5 (150× ramp step 5: 64 + 34 vs 17 + 13), and cap-limited (≥ 7×) at h ≥ 50.
  - So P9 does not raise the solvable step. **It lowers it, from > 100 (the control's linear solves converge at 98–100×) to between 37.5 and 50.**
- **The inner shifted solve is not the cause.** +p9pc (m = 10) and +p9pc20 (m = 20) are bitwise identical at h = 50 and 60. So the inner GMRES on (I − aZ) stopped on its 10⁻² tolerance before 10 iterations, and Q was the X = 0 factor inverted to 10⁻². The two arms first differ at h = 75, where the inner solve reaches 10 iterations.
- **The cause is the factorisation itself (most likely; not directly measured).**
  - Q·E(X)⁻¹ inverts (1 − aZ)(1 − āZ)·E(X). The chord is E(X) − Z·EW₁(X) − Z(Z + X)·EW_d(X).
  - The two agree only when EW₁(X)/E(X) ≈ 29/48 and EW_d(X)/E(X) ≈ −1/8, i.e. at X ≈ 0, and when Z and X commute.
  - On this case X is not small at these steps. The heat CG count per M⁻¹ on the control's ramp grows from 34 (h = 6.25) to 73 (h = 50) and 95 (h = 100). So Q over-corrects the stiff heat modes that the acoustic-energy coupling in Z carries.
  - This is the laptop prototype's finding ("with heat the X = 0 factorisation loses accuracy; at x ≥ 20 it fails like heat-only"). Its inexact-inner arms failed at the 100 cap whenever heat was present, with residual 0.79–0.97.
- **Not measurable from the records (recording defect).** `rec["p9"]` (inner iterations, inner residual, inner tangents, P9 wall) is written by `post_step`. The ramp-step record keeps only the keys in `KEEP_RAMP` (e31_run_x3.py:933), and "p9" is not among them. Every P9 cell failed in the ramp, so no P9 counter survives in any entry.
  - The tangent column above therefore excludes the inner tangents. The 160 s wall of the failing ramp step against the control's 4.8 s is the only cost trace.
  - The +wform switch did add its key to KEEP_RAMP; the P9 switch did not. Logged as an incident.

### 2d. Failure classification

| cells | clause | class |
|---|---|---|
| +p9pc / +p9pc20 at 100, 120, 150, 200× and the SMOKE | failed_start, ramp step 5 or 6 (h = 50 / 60 / 75), FAIL_floor_gt_1e-3, G stalls at 0.40–0.55·G⁰ with every pass at the 100-vector cap | **arm-caused**. The control passes the same ramp steps with 17–55 vectors |
| control and +hpred at 120× | failed_step j = 2, cap_hit (G/G⁰ 6.6e-4 / 8.2e-4 at pass 10, contraction ≈ 0.7: ŝ never ≤ 0.1·e_est) | base ceiling (98–100×) |
| control and +hpred at 150× | failed_step j = 2, FAIL_floor_gt_1e-3 (floor 0.050 / 0.036) | base ceiling |
| control and +hpred at 200× | failed_step j = 2, FAIL_floor_gt_1e-3 (floor 0.19 / 0.25) | base ceiling |

### 2e. Does +hpred lower the first-pass residual? Partly: on small ramp steps and late march steps; not on the first Δt-size steps

G⁰ = the residual of the Newton start (predictor), control → +hpred:

| step (100×) | h | control G⁰ | +hpred G⁰ | ratio |
|---|---|---|---|---|
| ramp 1 | 6.25 | 6.15e-4 | 9.47e-7 | 1.5e-3 (650× lower) |
| ramp 2 | 6.25 | 7.36e-4 | 1.96e-7 | 2.7e-4 |
| ramp 3 | 12.5 | 9.74e-3 | 2.08e-6 | 2.1e-4 |
| ramp 4 | 25 | 5.34e-4 | 2.39e-4 | 0.45 |
| ramp 5 | 50 | 3.11e-2 | 2.22e-2 | 0.71 |
| march j = 2 | 100 | 1.71 | 2.08 | **1.22 (higher)** |
| march j = 3 | 100 | 0.503 | 0.605 | **1.20 (higher)** |
| march j = 4 | 100 | 0.281 | 0.297 | 1.06 |
| march j = 5 | 100 | 0.278 | 0.151 | 0.54 |
| march j = 6 | 100 | 0.300 | 0.114 | 0.38 |

- First march step at 120 / 150 / 200×: 4.39 → 6.37 (×1.45), 14.0 → 19.7 (×1.41), 71.8 → 62.6 (×0.87).
- **The laptop prediction (15× lower at |λ|h = 36) holds only where the step is small against the dynamics.** The gain shrinks with h and reverses on the first two Δt-size steps. Those are the steps that set the ceiling, so the predictor does not move it.
- The reversal right after the ramp is **not diagnosed**. A candidate is the history at mixed spacing (the predictor's u_{n−1} / Ṅ data straddle the last Δt/2 ramp step and the first Δt step); this is an inference only.
- **Tri-objective verdict, +hpred at 100× (one completing cell).** Accuracy: error ×0.956. Stability: ceiling unchanged (120× fails identically). Cost: f −9.4 %, plain wall −10 %, passes −10 %.
  - A modest win on the single cell where it can be judged. It is not lockable from one cell; a Stage-1-style evaluation on more cases would decide.
  - The predictor change also moves the accepted iterate. The 4.4 % error difference at an unchanged solve tolerance says the control's E1-accepted solve error is a few per cent of the time error at 100×.
- **Tri-objective verdict, P9 (+p9pc, +p9pc20): REJECTED as built.** It lowers the solvable step from > 100 to < 50 (stability axis), costs about 33× wall on the step where it fails, and has no completing cell (accuracy not judgeable). No relaunch recommended. Revisiting it would need the X-dependent factor, i.e. Q built from EW₁(X)/E(X) and EW_d(X)/E(X) rather than their x = 0 values, plus the "p9" key in KEEP_RAMP.

## 3. W-form record: why 26016354 timed out, and the recommendation

### 3a. Diagnosis (from the code, x4s_eform.py@3de260d5, and the two measured durations)

- +wform measures the true W-form residual at **every counted residual evaluation**: G⁰ and every Newton pass, **on ramp steps too** (it adds "wform" to KEEP_RAMP).
- Each measurement does 3 shifted solves (the real pole and two complex pairs). Each solve is right-preconditioned GMRES(20) on the exact heat Jacobian, run to a TRUE residual ≤ 10⁻¹¹. Every preconditioner application is a frozen-κ factor CG solve at τ = 10⁻⁸, against production's 10⁻³. So one measurement costs far more than a production step's heat block.
- Counted evaluations (from the production twins): 2600× = 35 ramp + 32 march = **67**; 1000× = 26 + 69 = 95; 450× = 22 + 76 = 98; 2600× FD-slope arm = 35 + 15 = 50; SMOKE 2600× n3 ≈ 35 + 15 = 50.
- Measured: the SMOKE took 3 h 11 min (≈ 50 evaluations → **about 230 s per evaluation**). The 2600× cell then ran about 2 h 45 min and was in its first march step (≈ 35–37 evaluations → **about 250–280 s each**). The two durations agree.
- The fetch note's "~37 s/step" cannot be per-step wall: at 37 s per step the 14-step cell would have finished in 9 minutes. The job log (fetch item F2) settles this. My recommendation does not depend on it.
- The queue header's 0.75 GPU-h assumed the W evaluation would add about 3× the step wall. The real cost is ≈ 21 GPU-h for the 4 OURS cells (310 evaluations × 250 s), **about 30× the estimate**.

### 3b. Successor 26052688: **CANCEL** (coordinator action; I cancelled nothing)

If left to run, it skips the recorded identity n41 and the recorded SMOKE, then:
- 2600× (~4.7 h) probably completes;
- 1000× (~6.6 h) cannot finish inside the 6 h wall, so it is cut, retried by the chain's successors, and exhausted after 3 attempts;
- 450× (~6.8 h) suffers the same fate; only the FD arm (~3.5 h) fits.

Estimate: about 6 generations × 6 h ≈ 36 GPU-h for 2 of 4 cells. **Cancel job 26052688** (e31_X4wf, the successor of 26016354), and any later e31_X4wf generation.

### 3c. Relaunch: +wfacc, the W-form residual at the accepted iterate of each march step (READY, not launched)

- **One change.** Measurement placement only:
  - the residual hook keeps a reference to the latest counted evaluation;
  - post_step of a **march** step measures it once (the last counted evaluation is the returned iterate: e10_reuse StepR.run adds a true evaluation when it is not);
  - ramp steps measure nothing.
- **Unchanged:** solve tolerances (10⁻¹¹ true, τ_pc 10⁻⁸), the independent partial-fraction path, the record fields.
- **Added fields:** G_E_equals_stop_rule_last (exact float compare with the stop rule's last |G|), ŝ_final, e_est_final, t_wform_s.
- The measurement runs after run_step has timed the step, so walls stay cost data.
- This answers the pre-registered question exactly: G_W/|u| at acceptance against ŝ and e_est.

| file | sha256 | what |
|---|---|---|
| `X4_hem_novelty/scheme/code/build_runner_x4e2.py` | (builder) | asserts the deployed source shas (x4s_eform.py 3de260d5, e31_run_x4e.py c1885da9) and applies anchored edits; nothing else changes |
| `X4_hem_novelty/scheme/code/x4s_eform_v2.py` | ad3352c6 | + token `wfacc` (48 changed lines, all marked [v2]); +wform keeps its v1 meaning; +wform with +wfacc refused |
| `E31_lock_scheme/code/e31_run_x4e2.py` | 60893cee | imports x4s_eform_v2, knows +wfacc, records module name and sha in row["x4e"] (15 changed lines, marked [x4e2]) |
| `E31_lock_scheme/code/queue_R_x4e_wfacc.txt` | f71a02df | identity n6 (fresh), then 2600× ext+e36, 2600× ext (FD arm), 1000× ext+e36, 450× base+e36, all +wfacc |
| `E31_lock_scheme/code/e31_job_x4e2.slurm` | 4ee3774f | one job, no successor, `-t 03:00:00`, no entry after 9000 s. Gates, each a STOP: queue pinned → 4 shas → module imports and knows +wfacc → **preflight of all 5 ids on the deployed bytes** → identity gate before any OURS cell. A crashed entry stops the job |
| `E31_lock_scheme/code/payload_X4wf_v2.sh` | f58c5ba6 | ORCD payload (below) |
| `X4_hem_novelty/scheme/code/x4e2_unit.py` | (test) | fake-runner unit checks |

The live +lpred chain (26016355) imports e31_run_x4e.py and x4s_eform.py. Neither is touched: new names only (L017).

Checks run (laptop):
- builder: source shas asserted, anchors unique, py_compile ok, LF only. X4E is bound in run_entry before the row assembly.
- `x4e2_unit.py`: **PASS 14/14**. The cases are: ramp steps not measured; exactly one measurement per march step, on the last evaluation; mismatch flag; no-evaluation step; exceptions fail-soft; KEEP_RAMP untouched under +wfacc and extended under +wform; the v1 path unchanged; the token clash refused; state cleared between steps. The install ran the real residue computation on pe_pfloor.
- `preflight_queue.py --runner e31_run_x4e2.py --queue queue_R_x4e_wfacc.txt --block-jax --expect x4s_eform_v2.py=ad3352c6`: **PASS 5/5** (all reach the claim stub).
- Negative controls, all refused as expected: N1 the v1 runner with a +wfacc id (allowed-set assert, e31_run_x4e.py:2715); N2 a typo `+wfac`; N3 an `--expect` sha mismatch.
- Preflight stops at the claim stub, before the module import. So the job script also imports x4s_eform_v2 on the compute node and checks it knows +wfacc.
- Payload: gzip + base64 round trip asserted byte-exact for all 5 embedded files at generation; write-if-absent; each file sha-verified on ORCD before submission. A shell replay of the write block on the laptop was denied by the permission system and not re-attempted.

Cost estimate: one measurement per march step = 4 + 2 + 12 + 19 = 37 measurements at 150–280 s (scaled by the heat CG per M⁻¹ of each rung), plus production walls 538 s, entry start-ups and gates: **2.1–3.0 GPU-h**. The hard cap is the 3 h wall; the decisive 2600× cell runs first, at about 0.4 h.

Reading rule (pre-registered, unchanged). The first checks on landing are in the queue header: identity; solve_rel_max ≤ 10⁻¹⁰ and G_E_equals_stop_rule_last at every step; the record-only identity against the twins to all digits. Then:
- G_W/|u| at acceptance ≳ 10⁻⁵ and ≫ ŝ: the E-form stop accepts unconverged steps;
- G_W/|u| ≲ ŝ: the stop rule is not the cause.

§1c predicts the second.

**READY X4wf v2** (Sonnet launcher, lane R; after the coordinator cancels **26052688**):
`ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/payload_X4wf_v2.sh`

Before writing anything, the payload:
- reads back the source shas;
- refuses while any job named e31_X4wf / e31_X4wf2 exists, or if identity n6 is already recorded.

It then writes the 5 files (write-if-absent, sha-gated), runs a 2-id login-node preflight with jax blocked, and submits `e31_X4wf2` (mit_normal_gpu, nice 200). Budget ≤ 3.0 GPU-h.

### 3d. Fetch list (Sonnet, lane R, entries/logs only, one ORCD call)

- **F1 (high, 0 GPU-h):** `experiments/E31_lock_scheme/results/R/entries/SMOKE__H1_128__x2600__n3+e36+pslog+wform.json` (497 KB). It holds the v1 W-form numbers at every evaluation of the 2600× ramp and of 2 march steps. It may already answer the audit at the worst rung, and it validates solve_rel_max on the GPU.
- **F2:** `experiments/E31_lock_scheme/logs/e31_X4wf.26016354.log` (per-entry timings; settles "37 s/step").
- **F3 (optional):** `experiments/E31_lock_scheme/results/R/entries/OURS__H1_128__x{10,20,50,90}__base+e36+{embnd,embest}.json` (8 files). They test the prediction of §1d.

## 4. Consistency checks (L003): no contradiction among my numbers, no STOP

- **Identity.** n37 / n38 / n41 bit-exact. The f differences follow the interval count (checked against 22 earlier identity cells).
- **Cross-job bitwise equalities.** 1500× embnd ≡ F = 0.3 (26002024) and 2250× embnd ≡ F = 1 (25915687), with errors to all digits. 450 / 1000 / 2600× embnd ≡ production (25751400). The device path is deterministic across 4 jobs and 2 days.
- **The F_eff reading predicts which loosened cell each arm reproduces.**
  - Deciding pass at 2250×, last step: raw q = 0.379 ∈ (0.3, F_eff = 0.395], so it follows F = 1, as observed.
  - The logged ŝ carries the factor (ŝ_logged = ŝ·0.1/F; the test is ŝ_logged ≤ 0.1·e_raw). This was checked on the shared iterate: e1f03 3.38e-6 vs e1f1 1.015e-6, ratio 3.33 = 1/0.3.
- **0.99305 identity.** (24 × 0.11585)/(1440/7) = 0.99305 against the recorded first-step ratio 0.99304, at every rung.
- **GPU-h.** 26009124: the entry walls sum to 1.77 h plus identity and start-ups, against 2:01:17 elapsed. Coherent.
- **W-form durations.** SMOKE ≈ 230 s per evaluation and OURS ≈ 250–280 s per evaluation, from two independent durations. Coherent. The relayed "37 s/step" is flagged as unreconciled until F2 lands, but it is not my number and no verdict rests on it.
- **P9.** 100× and 200× failures are bitwise identical, as predicted by the identical ramp sizes (h_r = 6.25), and the m = 10 / 20 arms agree until h = 75. Coherent with the inner solve converging before 10 iterations.

## 5. GPU-h and decisions

- Spent: 26009123 3.29 GPU-h (3:17:37), 26009124 2.02 (2:01:17), 26016354 6.00 (TIMEOUT). This item launched and cancelled nothing.
- READY: X4wf v2, ≤ 3.0 GPU-h, after **cancelling 26052688**.
- For Sanaa:
  - The embedded estimator changes nothing on the strong heater. It equals F ≈ 0.4, and the rational form costs wall for no change.
  - The estimator data add one more line of evidence that the strong-heater first order is the solution's time regularity (estimate ∝ h^1.5 over 10–2600×), not the solver.
  - P9 is rejected as built: it lowers the solvable step on Taylor–Green.
  - +hpred is a small win at 100× (error ×0.956, wall −10 %) with an unchanged ceiling.

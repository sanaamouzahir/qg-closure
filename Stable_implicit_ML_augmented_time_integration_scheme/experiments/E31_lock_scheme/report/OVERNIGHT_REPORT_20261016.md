# Overnight report for Sanaa, 15 Oct 19:30 to 16 Oct ~11:15 EDT

Sonnet reporting role. Numbers are quoted from the LOG and the judge reports, not recomputed. Nothing is pooled: every number is per case. Cost numbers show f count and plain measured wall. Job IDs are only in the appendix. The last ORCD look was the 07:15 beat plus the 08:20 launch. At 11:15 the ORCD relay had no master socket, so anything after that is unobserved.

## 1. Headline

- **Cubic denominator E = [1, −11/16, 5/24, −1/32]: accepted on the hot bump at 200x to 1000x.** All 5 rungs complete. Error is 0.90 to 0.99 times the locked 5-solve denominator. Final acceptance waits on the ceiling run (2000x, 2450x), submitted this morning, not yet landed.
- **Start (Stage 1, four cases): nothing locks and the ramp stays.** The two Hermite half-steps are the best start on all four cases. The one Hermite step fails on two of the four (Taylor–Green 128³ and the slab). The Taylor start with one redo is rejected on all four.
- **Multigrid solvability sentence can be written.** Each heat-factor solve converges to the 1e-3 tolerance in at most 5 CG iterations (median 3) in every cell tested, over a 52x range of step size. One solve costs about 22 fine-operator equivalents at the median, at most about 34, independent of step size.
- **Strong-heater wall caveat.** At equal error on the strong heater 128³, our scheme is 1.08 to 1.84 times the split's raw f. But in plain measured wall we are 6.6 to 11 times the split's. The exact tangents (45 to 60 percent of our step wall) are not in raw f. This must travel with any raw-f sentence.
- **Cheap-win arms: none lockable. WENO fix extension: 0 of 10 rungs approved.**
- **The one-step Hermite start fails on the hot bump for every denominator (17 of 17 cells).** The evening orders named it as part of the target. The ramp stays there.

## 2. Stage 1: how to start the two-step method (per case)

Candidates: ramp (current), one Hermite step with ramp fallback, two Hermite half-steps, Taylor start with one redo. Oracle = exact history, zero start error. r = error over oracle error unless stated. f is whole-run f, wall is plain whole-run wall.

**Taylor–Green P3 64³, largest Mach**
- Ramp costs accuracy at small steps: r = 3.13 at 5x and 2.01 at 10x (converged-start cells).
- One Hermite step removes that: r = 1.003 (5x), 1.012 (10x). Passes all five criteria here. Ceiling 150x kept.
- Two half-steps: r = 0.999 (5x), 1.000 (10x). Excess 1/15.8 of one Hermite step (theory 1/16). Loses the 150x rung on its last step (pass cap hit; the oracle needed 10 passes on that same step). Ceiling 122x.
- Cost at 100x: ramp f 71, 298.9 s; one Hermite step f 57, 315.7 s; half-steps f 59, 306.6 s.
- Cost at 150x: ramp f 83, 642.9 s; one Hermite step f 66, 664.4 s (start step 49.5 s against ramp 11.0 s).
- Taylor + redo: rejected. Excess changes sign, 1.15 steps at 100x, ceiling 122x.

**Kelvin–Helmholtz 64³, largest Mach**
- Ramp costs nothing in accuracy here (r = 1.0079 at 173x). Judged on cost.
- Half-steps: error 0.998 times ramp at 173x, whole-run f 42 against ramp 53, whole-run wall 296.9 s against 300.0 s. Ceiling 173x kept.
- One Hermite step: f 42, but whole-run wall 362.3 s against 300.0 s (+20.8 percent), error 1.048 times ramp.
- At 100x: ramp f 71; one Hermite step 61; half-steps 65.
- Correction applied during the night: start f counts f(u0) once in every candidate. The first report undercounted the Hermite starts by 1. Entries were right.

**Taylor–Green 128³**
- 120x: ramp f 49, 645.4 s; half-steps f 36, 619.6 s (0.960 of ramp); one Hermite step f 33, 666.0 s.
- 200x (ceiling): ramp f 65, 2396.4 s; half-steps f 52, 2376.6 s (0.992), error 0.997 times ramp; one Hermite step f 51, 2537.3 s (+140.9 s, +5.9 percent), error 1.033 times ramp. All of its extra wall is the start step (232.1 s against 61.1 s).
- Converged small rungs, r at 2x / 5x / 10x: one Hermite step 1.074 / 1.618 / 2.226 (fails criteria ii and iii); half-steps 1.004 / 1.032 / 1.051 (pre-registered 1.005 / 1.04 / 1.08); ramp 0.935 / 0.849 / 1.034.
- Orders 2→5 and 5→10: half-steps 2.53 / 2.71 against oracle 2.50 / 2.68. One Hermite step 2.95 / 3.14.
- Why one Hermite step fails here: its start error is 6 to 7 regular steps at 5x to 10x on the Taylor–Green windows, about 2 on the other cases. The one-step error of the regular step dips there. Half-step excess ratio 0.054 / 0.052 / 0.041 against theory 0.0625, so no order reduction at 2x to 10x. Cause of the Hermite failure is still open.

**Slab with pressure, 64³**
- A limiter event at 8 to 10 units after the start dominates. At 10x and 20x it sits inside the start interval and the oracle skips it. The oracle is not a valid comparator here, so the spec's r = 1.43 is an artifact.
- By the accuracy rule as written, every start fails, ramp included. Ramp stays.
- By the cost reading, error against ramp at 10x / 20x: half-steps 0.926 / 1.007 (f 9 against 9, 11 against 13); one Hermite step 1.307 / 1.516; Taylor + redo 1.475 / 1.257. Ceiling 20x for every start.
- Taylor + redo gives NaN at 32x and 50x. It is a blow-up from an inadmissible predictor state (step times Jacobian ratio 1.03 and 1.62), not a code bug.

## 3. Cubic denominator on the hot bump (64³)

- Ramp start, 200x to 1000x, per rung (error at last common unit): 200x 1.623e-5 against locked 1.637e-5; 300x 2.355e-5 / 2.459e-5; 500x 3.375e-5 / 3.509e-5; 750x 4.981e-5 / 5.275e-5; 1000x 5.367e-5 / 5.727e-5.
- Cost, same rungs: f 131, 134, 136, 141, 140 against locked 134, 137, 145, 147, 153. Heat-CG iterations 5228 to 7357 against 8731 to 19468 (minus 40 percent at 200x, minus 62 percent at 1000x). Plain wall 12.2 to 13.8 s against 15.7 to 26.4 s; same-job pairs minus 25 and minus 36 percent.
- Stability: 5 of 5 rungs complete, like the locked denominator. The old 4-pole variant (pe_run) is worse: error 1.2 to 1.5 times locked, and it fails at 1000x.
- **The one-step Hermite start fails 17 of 17 on the hot bump**, for the cubic, the locked and the pe_run denominators. The Newton residual stalls at 0.03 to 0.04 of its start (cubic) or turns upward then goes NaN (locked at 750x and 1000x). The cubic is the only one that never lost positivity. The ramp stays on this case.
- Better Newton guesses do not help: the Hermite-predicted guess and the SBDF2-predicted guess both fail at every rung (11 of 11 cells), where the plain previous-state guess passes.
- Positivity-damped Newton update rescues 0 of 5 positivity-loss failures. Newton is already diverging before the damping acts, so the fix has to act on convergence, not admissibility.
- Failure mechanism across the hot bump: slow Newton convergence on one big early step.
- Admissibility-guard audit contradicted the 19:20 statement for this code. All 34 failed-step records on file have an admissible guess; the non-finite ones lose positivity after a Newton pass. Reported, not adopted.
- Ceiling run (2000x, 2450x, plus informational 3000x and 128³ at 2450x) is submitted. Pre-registered rule is in section 4.

## 4. Running or queued at last look

- **Cubic denominator ceiling run** (est under 1.3 GPU-h). Accept (final) if 2000x and 2450x complete and the 2000x end error is at most 1.1 times 8.583e-5. Reject if either fails while its locked twin completes; then the degree-4 fallback is built and the spectrum job is unblocked. 3000x and 128³ at 2450x are informational.
- **Tolerance ladder v2** (19 ids, est 2.6 GPU-h, cap 3.0). Submitted ~08:20 after the crash fix. Tightening rungs (F = 0.01, 0.001) decide the question.
- **Strong-heater estimator ladders** and **Taylor–Green P9 + Hermite-predictor queue** (your 19:35 approval): the first was running at 1:30 h at 07:15; the second pending.
- **Left-form vs W-form residual check** and **left-preconditioning check**: the first was running at 07:15, the second pending.
- **rHEM2 round 1** (26 ids, budget 3.0 GPU-h): pending at 07:15.
- Not launched, held by you: spectrum job (only if the cubic is rejected) and the A-stable refit.
- Parked, not launched: Newton-corrector queue (superseded by rHEM2), half-step 150x rerun, WENO-fix rerun on the repaired runner.

## 5. Other results

**Grid check (criterion 1a): final**
- Kelvin–Helmholtz lowest stiffness: resolution-limited (grid difference 4.9e-2 to 5.7e-2; time error is against the same-grid reference, fine). Both grids hit the ceiling at the same acoustic CFL, about 3.7.
- Blast: fails on both grids, not a resolution problem (128³ delays the 1x failure from t = 0.55 to 0.93).
- Taylor–Green late: pass, provisional (grid-difference coverage is units 0 to 300 of 600).
- Strong heater: pass (grid difference 1.7e-2 to 1.9e-2); finer grid fails first at equal dt (3000x on 128³ against 754x on 64³).
- Weak heater: pass, with grid-dependent failures. On 128³ the 10x and 20x rungs fail mid-window; 64³ completes at the same dt.
- Hot bump: error columns pass (grid difference 3.3e-4 to 3.5e-4), but the ceiling is grid-dependent: 64³ completes 2450x, 128³ ramp start fails at dt 9.9e-6. Cleared for Stage 1 at 64³ with that label.
- Paired-cell rescore: no verdict change. Fine/coarse time-error ratio at equal dt: Kelvin–Helmholtz 0.92, strong heater 1.91, weak heater 1.50 to 1.82, hot bump 0.98 to 1.16.

**Multigrid heat preconditioner and the split comparator**
- Median 3, max 4 to 5 CG iterations per heat solve with multigrid, in every cell: strong heater 128³ at 50x / 1000x / 2600x, weak heater 128³ at 400x, hot bump 64³ at 1000x. Jacobi: median 14, 42, 57 and max 19, 63, 123 on the strong heater.
- Step wall, multigrid against Jacobi: strong heater 1000x 54.3 s against 111.0 s; 2600x 41.5 s against 190.4 s; 50x 299.1 s against 308.0 s (0.97). Weak heater 400x 87.5 s against 124.9 s. Hot bump 1000x 12.3 s against 19.5 s.
- Caveat: this bounds one heat solve, not heat cost per step. Heat-block applies per step grow with step size (median 2, 6, 16.5 on the strong heater) because the Newton and Krylov count grows.
- Split comparator, strong heater 128³, raw f ours / split at equal error: 1.837, 1.244, 1.134 (1.077 with multigrid where measured). Counting heat solves: 1.16 to 1.78.
- Plain wall ours / split at equal error: 10.96, 6.56, 8.31 (10.77, 6.56, 7.17 with multigrid). FD-equivalent f ratio 4.3, 3.1, 3.9.
- Example cell, strong heater 1000x: ours f 65, 51.3 s, error 1.453e-4; split f 27, 3.59 s, error 5.751e-4.

**Tolerance ladder (preliminary)**
- Loosening the acceptance factor from 0.1 to 0.3 and 1.0 on the strong heater 128³: errors bit-identical at 10x, 20x, 450x, 1000x, 2600x; at most 2.7e-3 relative elsewhere; pair orders unchanged (0.979, 1.003, 1.019, 0.998 on the production window).
- It is null by construction: at factors of 0.1 and above the factor does not set the stopping pass. Only the tightening rungs are informative, and they are exactly the 18 ids lost to the crash.
- Order is already about 1.00 at 10x to 50x, where the guard-tolerated W-form error is negligible. Inference: not the first-order cause there (at most about 10 percent at 2600x).

**Cheap-win arms (all three: not lockable)**
- Looser acceptance factors 0.3 and 1.0: ceiling lowered on Q1a 128³ at 400x and Taylor–Green P3 at 150x; error 1.18 and 1.13 times on Taylor–Green 64³ at 98x; 1.09 on Taylor–Green 128³ at 200x (factor 1.0).
- FFT preconditioner: plain wall 1.18 times on strong heater at 2250x (f 67 against 67, 207.4 s against 175.2 s); wins on hot bump at 2000x and 2450x (24.0 s and 24.3 s against 38.8 s and 41.3 s) and Taylor–Green 128³ at 200x (1778.0 s against 2396.4 s). Multigrid supersedes it where heat solves matter.

**WENO fix extension: 0 of 10 rungs approved**
- Shocked cloud completes at 20x, 50x, 62x, 75x but is worse than linear at each: end error 4.40e-5 against 1.11e-5; 6.30e-4 against 3.67e-4; 1.36e-3 against 8.26e-4; 75x start error 1.09e-4 against 3.30e-5.
- Cost where both complete: f 1.96 to 1.99 times linear, plain wall 1.8 to 2.2 times.
- Six rungs crashed (slab 20x, 32x, 50x; blast 10x, 20x; cloud 100x): all count as failed rungs. Ceilings unchanged: cloud 10x, blast 5x, slab 10x.

## 6. Bugs found and fixed (all logged)

- **Runner record bug.** The fix-arm slot held the on/off switch (a boolean); on a step whose frozen pass fails it was never replaced, and the accounting crashed. No number was wrong. Repaired in a new versioned runner built from the deployed bytes, with a regression test that reproduces the crash on the old code. Same latent bug in 5 other runner copies, none of whose queues use the arm.
- **Rescore silent skip.** The paired-cell rescore skipped cells with no state folder and counted empty files as written. Result: 16 scored, 2 empty, 4 expected skips (not 18). New version reports each cell and exits non-zero on an unexpected skip.
- **Stale module crash (tolerance ladder).** The deployed helper module lacked two new factor tokens; the chain died at the first tightening id and the successor would have looped forever. Cancelled the stale successor by exact name, shipped versioned files, relaunched.
- **Preflight machine check (second occurrence rule).** Every queue id is now run through the runner's real option path on the deployed bytes before submission; any refusal exits non-zero. Negative controls reproduce the crash.
- **Table defects.** Cheap-win cells were being picked as ramp rows; fixed (no number changed except one failed-rung footnote). Slab cells are missing from the generator (parked, see decisions).
- **Laptop admission gate.** The queue runner admitted replays that break the laptop RAM rule (need over 8408 MB can never be admitted; WSL has 9944 MB). A replay lost its second attempt. Held the two worst replays, wrote a stricter runner (not launched), and wrote a static checker (it found 10 violations).
- **Provenance STOP resolved.** Eight Kelvin–Helmholtz entries were missing from the first fetch; re-fetched, numbers matched the log.

## 7. Decisions needed from Sanaa

1. **One Hermite step, Taylor–Green 128³.** It fails the accuracy criteria (r 1.618 and 2.226 at 5x and 10x converged) but saves f on every case. Should the cost rule override accuracy there, or does it drop out? It also loses plain wall at the top rung on three cases. If you pick the half-steps, this goes away.
2. **Slab.** Treat as a cost case (half-steps pass), or move the start past the limiter event (start plus 12 units; needs a saved reference state)?
3. **Half-step 150x rerun on Taylor–Green P3** (one cell, about 0.2 GPU-h). The command was denied by the permission step; it needs your approval. From the repo root:
   `ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/stage1/payload_S1h2r.sh`
4. **Table generator fix** (`e31_tables.py:1002`: admit linear-base cells so the slab appears). Parked, not applied. Needs your yes.
5. **WENO-fix rerun on the repaired runner** (six crashed rungs, about 0.55 GPU-h, cap 1.5). Denied by the permission step. From the E31 code directory: deploy `ORCD_LANE=R bash deploy_e31.sh code/e31_run_v2.py code/e31_job_v2.slurm code/queue_RV2_wresx_rerun.txt`, then on ORCD `sbatch -J e31_WRESX2 -p mit_normal_gpu -t 01:30:00 --nice=100 --export=ALL,E31_LANE=RV2,E31_QUEUE=queue_RV2_wresx_rerun.txt,E31_NICE=100 e31_job_v2.slurm`. No verdict depends on it.
6. **Eight held laptop replays** (five of the 198-unit family, three of the 122-unit family; each needs 8.5 to 9.9 GB, over the laptop limit). Move them to ORCD?
7. **Evening orders named "cubic denominator plus one-step Hermite start".** The start fails on the hot bump for every denominator; the ramp stays there. Confirm that reading.
8. **Spec and statement errors found.**
   - The rHEM2 amplification table disagrees with its own formula in 8 of 9 cells; the zero-L rows cannot be the order-2 Enright scheme (it gives 0.36992, the table says 0.610109). Only the (−1000, +999) cell matches. Please re-derive or send the benchmark code.
   - Also flagged in that build: the large-|x| limit is −1/x² (typo), "exactly" is not supported (use "stable on the closed half-plane"), the one-step start gives 5 to 6 times error on violent initial data, and the bound-form penalty (5 times) is not reproduced in 1-D.
   - Two earlier statements were not reproduced: the left-preconditioning misreport cannot occur (the stop rule recomputes the true residual every pass); dropping the second-derivative term still gives order 4 on the heater (1-D).
9. **Stop-rule ruling.** The preconditioned-residual rule |M⁻¹G| ≤ 0.1 e takes 1 correction with the same error; your rule |d| ≤ 0.1 e takes 2. This changes your stated rule. Rule on it.
10. **Empty successor jobs (optional).** Three pending successors at 07:15 belong to finished chains; they exit in seconds and need no action.
11. **ORCD relay was down at 11:15** (no master socket). Everything after the 08:20 launch is unobserved. Re-open the socket to land the running jobs.

## 8. GPU-h spent overnight (GPU jobs, elapsed as logged)

Completed jobs only. A few began before 19:30, flagged.

- Taylor–Green P3 Stage 1: 4:03:36 = 4.06 (began ~16:30; about 1.1 h in window).
- Kelvin–Helmholtz Stage 1: 0:48:05 = 0.80.
- Taylor–Green 128³ Stage 1: 4:37:56 = 4.63.
- Slab Stage 1: 2:32:03 = 2.53.
- WENO-fix extension: 0:58:51 = 0.98 (logged 0.98).
- Grid-check hot-bump continuation: 3:30:33 = 3.51 (GPU assumed).
- Grid-check Kelvin–Helmholtz and blast references: 2:47:55 = 2.80 (estimate, elapsed vs finish time ambiguous in the log).
- Multigrid: 0:56:58 = 0.95.
- Hot bump: 1:13:40 = 1.23.
- Tolerance ladder (crashed): 2.47 (logged).
- Preconditioned split: 0:14:54 = 0.25.
- Cheap-win arms: 3.04 (logged).
- Positivity-damped Newton: 0:29:38 = 0.49.
- Half-step converged cells (Taylor–Green 128³): 0:38:10 = 0.64.
- **Sum of completed, as above: about 28.4 GPU-h.** Most of it was queued before the autonomy orders.
- Under the 15 GPU-h autonomy cap: launched jobs total about 9.2 GPU-h at most. Actuals logged: 1.13 (positivity-damped 0.49, half-step cells 0.64). Estimates or budgets for jobs not yet seen finished: residual checks about 1.2, rHEM2 up to 3.0, ceiling run under 1.3, tolerance ladder v2 est 2.6. Running, pending or unobserved: not counted.
- The paired rescore was CPU only, about 0.5 CPU-h (estimate), 0 GPU-h.

## Appendix: job IDs and commits

- Stage 1: Taylor–Green P3 25961011; Kelvin–Helmholtz 25961012; Taylor–Green 128³ 25961015; slab 25961016; half-step converged cells 26050196.
- WENO-fix extension 25961017; paired rescore 26040187; empty successors 25979286, 26012990, 26017228, 26020036, 26028643, 26040713, 26048813.
- Grid check: references 25946269 and continuation 25953686; grid-difference job 25946272; blast/Kelvin–Helmholtz references 25946268.
- Multigrid 26002022; hot bump 26002023; tolerance ladder 26002024 (crashed), cancelled successor 26046012, v2 26060691; split 26002025; positivity-damped Newton 26013043 (and empty successor 26049582).
- Cheap-win arms 25915687 (empty successor 26045238).
- Pending or running at 07:15: strong-heater ladders 26009123, Taylor–Green P9 26009124, W-form check 26016354, left-pred check 26016355, rHEM2 26018473, ceiling run 26054572.
- Commits: 6db85874 (KH correction), 9e9ba29b (grid-diff files), f1499f16 (fetch), 351bb417 and fc00d939 (slab, TG128 verdicts), b3832db5 (WRESX), 953465c1 (grid check final), 117d2d2c (multigrid), 2bf714f3 (hot bump), bcb25c39 (tolerance ladder, preflight), c0c8bd15 (half-step cells), ead788bb (relaunch), c4d56d43 (11:15 beat).
- Held payloads: half-step 150x rerun payload sha 8ad7c42b (queue); WENO-fix rerun queue 28e4ca1d; runner repair e31_run_v2.py 6f3b6fae.

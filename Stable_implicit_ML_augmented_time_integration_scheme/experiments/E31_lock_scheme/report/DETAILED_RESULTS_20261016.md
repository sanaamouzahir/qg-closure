# Detailed results, ORCD and laptop, 15 Oct morning to 16 Oct ~11:20 EDT

Sonnet reporting role. Read-only summary. Numbers are quoted from the reports, tables, logs and result files. Nothing is recomputed. Nothing is pooled: every number is per case, per step multiple, per arm.

Words used below.
- "M×" means a step M times the explicit RK3 step of that case and grid.
- "f" is the raw count of right-hand-side evaluations (exact tangents are not in f). "wall" is the plain measured wall of the whole run in seconds, device-synced, compile excluded.
- All ORCD walls are on one L40S (Sanaa's cost ruling: f count plus plain wall).
- "Oracle" means the start uses the exact history (zero start error, zero start cost). It is a comparator only.
- r means error over the oracle error, unless stated.
- Every ORCD chain began with the identity cell. It read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10 / 20 / 30 in every chain reported here. All passed.
- Provisional or preliminary items are marked as such.
- The last ORCD look was the 07:15 beat plus the 08:20 launch. At 11:15 the relay had no master socket. Anything after 08:20 is unobserved.

---

## A) ORCD

### A1. Stage 1: how to start the two-step method (four cases)

Question. The two-step method needs the nonlinear term one step before the start. Which start gives it best?

The candidates.
- **Ramp** (current default). A Taylor history, then doubling implicit steps up to the full step.
- **One Hermite step**, with the ramp as fallback. Costs one extra product. Theory: start error 2/7 of a regular step's local error.
- **Two Hermite half-steps.** Theory: 1/16 of the one-Hermite-step excess.
- **Taylor start with one redo.**
- **Oracle** (comparator).

Nothing locks. The ramp stays the start in use. The rule needs one start that is admissible on every case, and Sanaa has to approve it.

**Taylor–Green P3 64³, largest Mach** (400-unit window; extended window for 50× and up; reference check e_ref 4.4e-12)
- Converged solve, error and r against the oracle:
  - 5×: oracle 2.184e-10. Ramp 6.87e-10 (r 3.15). One Hermite step 2.193e-10 (1.004). Half-steps 2.185e-10 (1.000). Taylor + redo 2.150e-10 (0.984).
  - 10×: oracle 3.431e-9. Ramp 6.90e-9 (2.01). One Hermite step 3.459e-9 (1.008). Half-steps 3.433e-9 (1.0005). Taylor + redo 3.446e-9 (1.004).
  - 2× is reference-limited and not read (ramp r 4.67).
- Excess over the oracle, as a fraction of one regular step's local error:
  - 5×: ramp 172, one Hermite step 0.33, half-steps 0.028.
  - 10×: ramp 40, one Hermite step 0.32, half-steps 0.020, Taylor + redo 0.17.
  - Theory 2/7 = 0.29 for the one Hermite step. Half-step excess is 1/15.8 of it (theory 1/16).
- Scheme order 5→10: oracle 3.97. Ramp 3.33. One Hermite step 3.98. Half-steps 3.97. Taylor + redo 4.00.
- Production solve, cost per rung (start f, whole-run f, whole-run wall):
  - 100×: oracle f 54, 310.6 s. Ramp f 71, 298.9 s. One Hermite step f 57, 315.7 s. Half-steps f 59, 306.6 s. Taylor + redo f 65, 367.1 s. Errors: oracle 2.307e-5, ramp 2.341e-5, one Hermite step 2.574e-5, half-steps 2.338e-5, Taylor + redo 2.967e-5.
  - 150×: oracle f 64, 658.7 s, error 8.91e-5. Ramp f 83, 642.9 s, 9.28e-5. One Hermite step f 66, 664.4 s, 8.50e-5 (start step 49.5 s against the ramp's 11.0 s). Half-steps failed on the last step (pass cap; the oracle needed 10 passes there too). Taylor + redo failed on the last step.
  - 200×: every start fails at step 2, the oracle included.
- Ceilings: oracle 150×, ramp 150×, one Hermite step 150×, half-steps 122×, Taylor + redo 122×.
- Verdict on this case: one Hermite step is admissible on all five criteria. Half-steps fail only the ceiling criterion, on a marginal last step. Taylor + redo is rejected (excess changes sign, 1.15 steps at 100×).
- Cause of the half-step 150× loss is not the start: at the end of the start interval their error is 1.8e-6, against 3.1e-6 for the ramp and 2.4e-5 for one Hermite step. A one-cell rerun is parked and needs approval (decision 3).

**Kelvin–Helmholtz 64³, largest Mach** (cost block; 100× and 173×; wall noise below about 6 percent is not read)
- The ramp costs no accuracy here: converged r is 1.0033 at 10×, and 1.0079 at 173×. Order is 1.6 for every start (a property of the case).
- Cost and error, whole run (f, wall; end error; r against the ramp):
  - 100×: oracle f 55, 74.84 s. Ramp f 71, 74.55 s. One Hermite step f 61, 75.80 s, end error 1.0521e-3, r 1.0136. Half-steps f 65, 74.95 s, 1.0387e-3, r 1.0007. Taylor + redo f 64, 82.23 s, 1.0493e-3, r 1.0109.
  - 173×: oracle f 31, 290.53 s. Ramp f 53, 299.99 s. One Hermite step f 42, 362.28 s (+20.8 percent), end error 5.0968e-3, r 1.0476. Half-steps f 42, 296.89 s, 4.8537e-3, r 0.9976. Taylor + redo f 45, 405.69 s, 5.2063e-3, r 1.0701.
- Correction applied in the night: f(u0) is now counted once in every candidate's start. The first report undercounted the Hermite starts by 1 f. The entries were right.
- Verdict on this case: one Hermite step and half-steps are admissible. Half-steps are best on all three axes together (ramp accuracy, fewer f, equal wall). Taylor + redo is rejected. Ceiling 173× kept by all.

**Taylor–Green 128³, late window** (cost block; 120× and 200×; wall noise 0.3 percent, so 2 percent differences are readable)
- Production, whole run (f; wall; end error):
  - 120×: oracle f 29, 602.51 s, 5.9951e-7. Ramp f 49, 645.39 s, 6.0231e-7. One Hermite step f 33, 665.96 s, 6.0969e-7. Half-steps f 36, 619.55 s, 5.9915e-7. Taylor + redo f 36, 688.21 s, 6.0458e-7.
  - 200× (ceiling): oracle f 45, 2332.82 s, 1.28695e-6. Ramp f 65, 2396.37 s, 1.29128e-6. One Hermite step f 51, 2537.25 s, 1.33429e-6 (+140.9 s, all in its 232.1 s start step). Half-steps f 52, 2376.62 s, 1.28767e-6. Taylor + redo f 65, 3260.09 s, 1.33353e-6 (+863.7 s).
- Converged small rungs (T = 400, e_ref 6.52e-14), r against the oracle at 2× / 5× / 10×:
  - One Hermite step: 1.074 / 1.618 / 2.226. Orders 2.95 / 3.14 against the oracle's 2.50 / 2.68. Fails criteria (ii) and (iii).
  - Two half-steps (job landed overnight): 1.004 / 1.032 / 1.051. Pre-registered 1.005 / 1.04 / 1.08. Orders 2.533 / 2.708. Gap to the oracle +0.030 / +0.026.
  - Ramp: 0.935 / 0.849 / 1.034 (it dips below the oracle at small steps).
  - Half-step cells: f 9 / 11 / 11, wall 876.30 / 462.51 / 272.82 s (ramp 879.22 / 464.95 / 274.68 s).
- Half-step excess over one-Hermite-step excess: 0.054 / 0.052 / 0.041 (theory 0.0625). No order reduction at 2× to 10×.
- Why one Hermite step fails here is still open. The start error is 6 to 7 regular steps at 5× to 10× on the Taylor–Green windows, about 2 on P3 and Kelvin–Helmholtz. The ratio peaks at 18.8 at 20× and is back near 1 from 40× on.
- Verdict on this case: half-steps are best (accuracy of the oracle, f lower by 13 at both rungs, wall x0.960 and x0.992 of the ramp). One Hermite step is not admissible by the converged cells (judgment call, flagged). Taylor + redo is rejected.

**Slab with pressure 64³, linear upwind-5** (reference not converged, h/8 bar 3.24e-6)
- A limiter switching event at 8 to 10 units after the start dominates. At 10× and 20× it falls inside the start interval, and the oracle skips it. The oracle is not a valid comparator here. The spec's r = 1.43 is that artifact.
- At 1× to 5× every start has |r − 1| at most 4e-4, below the bar. The start is invisible.
- Production, end error at T = 400, whole-run f and wall, r against the ramp:
  - 10×: ramp 8.6649e-4, f 159, 25.69 s. One Hermite step 1.13274e-3, f 157, 25.14 s, r 1.3073. Half-steps 8.0246e-4, f 159, 25.25 s, r 0.9261. Taylor + redo 1.27786e-3, f 160, 25.78 s, r 1.4748. Oracle 6.0649e-4, f 150, 24.41 s.
  - 20×: ramp 3.8911e-4, f 109, 20.95 s. One Hermite step 5.8994e-4, f 103, 20.16 s, r 1.5161. Half-steps 3.9188e-4, f 107, 20.40 s, r 1.0071. Taylor + redo 4.8907e-4, f 107, 21.21 s, r 1.2569. Oracle 5.7763e-4, f 97, 19.13 s.
- 32× and 50× fail for every start, the oracle included (acoustic CFL 1.35 and 2.11). Ceiling is 20× for all.
- Taylor + redo gives NaN at 32× and 50×. This is a blow-up, not a bug. At 50× the oracle, ramp and the other starts fail at their first full SBDF2 step. At 32× the extrapolated history gives step times Jacobian ratio 1.03 (0.65 at 20×, 1.62 at 50×).
- Verdict: by the accuracy rule as written no start is admissible, the ramp included, so the ramp stays. Read as a cost case, half-steps match the ramp (x0.926, x1.007) at f no higher than the ramp's. This is decision 2.

**Cross-case summary (judge's table)**
- Half-steps are the only candidate consistent with the ramp's or the oracle's accuracy on all four cases. They are cheaper or equal in f on all four and never slower in wall beyond noise. Open items: the P3 150× cell (unapproved rerun), the 128³ criterion (i) marginal (p_start 4.79 / 3.34), and the slab only under the cost reading.
- One Hermite step is not admissible on two of four cases. It loses plain wall at the top rung on P3, Kelvin–Helmholtz and Taylor–Green 128³. Cause each time is its heavy start step (49 s, 44 s, 232 s).
- Taylor + redo is rejected on all four.

### A2. Cubic denominator on the hot conduction bump (64³)

The cubic denominator is E = [1, −11/16, 5/24, −1/32]: three solves, against five for the locked denominator.

- Ramp start, per rung, cubic against locked: end error, f, wall, heat-CG iterations.
  - 200×: 1.623e-5 vs 1.637e-5; f 131 vs 134; 12.2 vs 15.7 s; 5228 vs 8731.
  - 300×: 2.355e-5 vs 2.459e-5; f 134 vs 137; 12.7 vs 16.9 s; 5675 vs 9817.
  - 500×: 3.375e-5 vs 3.509e-5; f 136 vs 145; 12.8 vs 19.5 s; 6232 vs 12526.
  - 750×: 4.981e-5 vs 5.275e-5; f 141 vs 147; 13.8 vs 21.7 s; 7068 vs 14257.
  - 1000×: 5.367e-5 vs 5.727e-5; f 140 vs 153; 13.7 vs 26.4 s; 7357 vs 19468.
- Error ratio cubic over locked at every common unit after the start: 200× 0.989 to 0.992. 300× 0.954 to 0.958. 500× 0.936 to 0.962. 750× 0.918 to 0.944. 1000× 0.900 to 0.971.
- Same-job wall pairs: minus 25 percent (300×), minus 36 percent (750×). Cross-job pairs: minus 22, minus 34, minus 48 percent. The heat-CG counts are hardware-independent.
- Stability: 5 of 5 rungs complete, like the locked denominator.
- The older alternative denominator is worse: error 1.2 to 1.5 times the locked, and it fails at 1000× (step 3, cap hit).
- **One-step Hermite start on the hot bump: fails every cell, for every denominator** (15 of 15 cells, plus 2 smoke cells).
  - Cubic: Newton residual stalls at 0.03 to 0.04 of its start (200× to 1000×). Never lost positivity.
  - Locked: stalls at 200× to 500×. At 750× and 1000× the residual turns upward and goes NaN (after pass 4 and pass 5).
  - Older alternative: cap hit at 200× to 500×. NaN at 750× and 1000×.
  - The ramp stays the start on this case. This is decision 7.
- Better Newton guesses do not help. The Hermite-predicted guess fails at every rung (5 of 5), and so does the SBDF2-predicted guess (5 of 5, plus one smoke cell for the Hermite guess). The plain previous-state guess passes.
- Positivity-damped Newton update rescues 0 of 5 positivity-loss cells. Each becomes a non-convergence failure at the same step. Where no positivity was lost it is silent and bit-identical to the twin.
- Failure classes in the 29 failed cells of the hot-bump job: 0 from a bad guess, 4 from the Newton update leaving the admissible set, 25 genuine non-convergence. The positivity-damped job: 0, 0, 6.
- All 34 failed-step records on file have an admissible guess. The Newton update, not the guess, loses positivity. This contradicted the 19:20 statement for this code. It is reported, not adopted.
- Verdict: **accepted on 200× to 1000×** (ramp start). Final acceptance waits on the ceiling run (2000×, 2450×; section C).

### A3. Grid check (criterion 1a), per case

Same-grid time errors are scored against a reference on the same grid. d is the 64³-to-128³ grid difference in the scheme norm.

**Pre-Stage-1 checks (15 Oct)**
- Shocked cloud, 128³: resolution-limited, documented.
  - d 5.6e-3 to 9.9e-3 (linear), 4.8e-3 to 7.2e-3 (WENO5-Z). Transverse momentum 16 to 25 percent. d is 5.8e-3 at the window start and does not grow.
  - d over our time error: 5.7e6× at 1×, 9.6e3× at 10×, 640× at 20×, 19× at 50×, 8.6× at the 62× ceiling (end error 8.26e-4).
  - 75× fails on 64³ and completes on 128³ (7.23e-5).
  - Live WENO5-Z still fails on 128³ at 1× (step 863 of 1761), 2× (step 712 of 880), 5× (step 27 of 351). So the WENO failure is the weights, not resolution.
- Taylor–Green late window, 64³ and 128³: **pass, provisional.** d 9.6e-4 to 1.44e-3, all variables within 1 percent. d over our time error is 97 to 145× at the 98× ceiling (9.94e-6). The 128³ ladder completes up to 200× and fails at 245× and 300×.
  - Cost on 128³ (f, wall): 120× f 49, 645.4 s. 150× f 49, 996.2 s. 200× f 65, 2396.4 s. 64³ at 98× f 50, 310.1 s.

**Final grid-check verdicts (16 Oct, job results fetched overnight)**
- Kelvin–Helmholtz, lowest stiffness: **resolution-limited.** d 4.86e-2 to 5.72e-2. Time error against the same-grid reference is clean (R_t at least 39). Both grids hit the ceiling at the same acoustic CFL, about 3.7 (64³: 75× completes, 100× fails; 128³: 150× completes, 200× fails). Time errors on 64³: 1× 1.54e-9, 5× 3.57e-8, 20× 1.21e-6, 50× 2.58e-5, 61× 4.70e-5, 75× 9.14e-5.
- Blast: **fails on both grids; not resolution.** Every linear rung fails. 64³: 1× fails at step 12 (t = 0.554). 128³: 1× fails at step 422 (t = 0.928), 2× at step 154, 4× at step 21, 10× in the start. The finer grid delays the failure and does not cure it. Last-good errors on 64³: 1× 1.02e-4, 2× 1.81e-4, 5× 8.95e-4, 10× 4.59e-4.
- Taylor–Green late: **pass, provisional.** Coverage is coarse units 0 to 300 of 600.
- Strong heater: **pass.** d 1.71e-2 to 1.90e-2. Time errors on 128³: 10× 1.58e-6, 50× 7.79e-6, 450× 7.07e-5, 1000× 1.82e-4, 2250× 4.08e-4, 2600× 4.49e-4. The finer grid fails first at equal step (3000× on 128³ against 754× on 64³).
- Weak heater: **pass, with grid-dependent failures.** d 1.07e-2 to 1.87e-2. On 128³, 540× fails at step 4, and 10× and 20× fail mid-window (floor clause). The 64³ twin completes the same dt.
- Hot bump: error columns **pass** (d 3.3e-4 to 3.5e-4). **Ceiling is grid-dependent.** 64³ completes 2450× and fails 3000×. On 128³ the ramp start fails at a step of 9.9e-6 (floor clause). Cleared for Stage 1 at 64³ with that label.
- Paired-cell rescore (job landed): 16 cells scored, 2 empty (blast 1×, 2× on 128³), 4 expected skips (failed starts). The first report said 18 written. It was wrong. No verdict changed.
  - Fine over coarse time error at equal dt: Kelvin–Helmholtz 0.92 (matched; 0.86 to 1.12 interpolated). Strong heater 1.91. Weak heater 1.50 to 1.82 (1.60 at 50× against 12×). Hot bump 0.98 to 1.16. Taylor–Green late 3.55 (10× against 40×) and 2.37 (20× against 80×), from existing cells.
  - A 64³ error must never be quoted as a 128³ error.

### A4. Multigrid heat preconditioner (per cell)

Method: a geometric multigrid V-cycle inside the same conjugate-gradient solve. One V-cycle costs 4.6 fine-operator equivalents.

Iterations per heat solve, median / max, multigrid against Jacobi:
- Strong heater 128³, 50×: 3 / 4 against 14 / 19.
- Strong heater 128³, 1000×: 3 / 5 against 42 / 63.
- Strong heater 128³, 2600×: 3 / 5 against 57 / 123.
- Weak heater 128³, 400×: 3 / 4 against 28 / 41.
- Hot bump 64³, 1000×: 3 / 5 against 18 / 32.

Per cell: f, plain step wall, whole cell wall, end error (multigrid against Jacobi):
- Strong heater 50×: f 551 both. Steps 299.1 vs 308.0 s. Whole 306.0 vs 314.9 s. Error 7.788311e-6 vs 7.788317e-6.
- Strong heater 1000×: f 85 vs 96. Steps 54.3 vs 111.0 s. Whole 69.8 vs 128.5 s. Error 1.8179e-4 vs 1.8202e-4.
- Strong heater 2600×: f 71 vs 68. Steps 41.5 vs 190.4 s. Whole 65.1 vs 219.8 s. Error 4.5403e-4 vs 4.4910e-4.
- Weak heater 400×: f 89 vs 93. Steps 87.5 vs 124.9 s. Whole 104.2 vs 141.5 s. Error 4.8588e-4 vs 4.8974e-4.
- Hot bump 1000×: f 146 vs 153. Steps 12.3 vs 19.5 s. Whole 17.0 vs 27.6 s. Error 5.7411e-5 vs 5.7273e-5.
- Wall wins in four of five cells. The fifth (strong heater 50×) is a near tie (0.97).
- Saving comes from two things. Each heat solve is cheaper, and the outer Krylov solve needs fewer heat-block applies. At 2600× they drop from 203 to 67. The earlier laptop forecast (25 to 40 percent off the step wall) was too low: measured 51 percent at 1000× and 78 percent at 2600×.
- The earlier FFT preconditioner cut iterations by at most 34 percent and lost wall in every cell.
- The solvability sentence can be written for production tolerance 1e-3 and the tested range: each heat solve converges in at most 5 iterations (median 3), over a 52× range of step size, the same on 64³ and 128³. One heat solve costs about 22 fine-operator equivalents at the median and at most about 34.
- Caveats that must travel with it.
  - It bounds one heat solve, not the heat cost per step. Heat-block applies per step grow with step size on the strong heater: median 2, 6, 16.5.
  - At tight tolerance (1e-10) the split's counts are median 2.5 / 7 / 8, max 6 / 11 / 12 at 50× / 1000× / 1500×.
  - The predictor's own solves are not multigrid-preconditioned: 31 / 157 / 280 iterations per step at 50× / 1000× / 2600× on the strong heater.
  - Largest rung tested is 2600× (ceiling 3000×).

### A5. Split comparison per rung, and equal-error cost per case

**Strong heater 128³, ours against the heat-split scheme, T = 9000** (raw f, plain wall, end error)
- 50×: ours f 551, 306.0 s (multigrid), 7.788e-6. Split f 540, 53.8 s (multigrid), 4.456e-6.
- 1000×: ours f 65, 51.3 s, 1.453e-4. Split f 27, 3.59 s, 5.751e-4.
- 1500×: ours f 52, 74.9 s (Jacobi, no multigrid cell), 2.198e-4. Split f 18, 2.55 s (multigrid), 1.090e-3.
- Equal-error, per target (raw f ratio ours / split, Jacobi; with multigrid where measured; plain wall ratio, Jacobi; with multigrid):
  - Error 2.67e-6: 1.837; 1.837; wall 10.96; 10.77.
  - Error 2.21e-5: 1.244; 1.244; wall 6.56; 6.56.
  - Error 1.83e-4: 1.134; 1.077; wall 8.31; 7.17.
- With heat solves counted at measured cost: 1.775 / 1.160 / 1.477 (Jacobi), 1.549 / 1.160 / 1.276 (multigrid where measured).
- FD-equivalent f ratio (exact tangents counted at finite-difference cost): 4.29 / 3.09 / 3.90.
- **Wall caveat that must travel with any raw-f sentence.** At equal error our wall is 6.6 to 11 times the split's. Exact tangents are 45 to 60 percent of our step wall and are not in raw f.
- Wall check at strong heater 1000×: counts explain 66 to 92 percent of every measured wall.

**Equal-error f per case (ours exact products, raw f ratio against RK3 and against the split; wall is not in these tables)**
- Strong heater 128³: ours / RK3 0.136 / 0.022 / 0.006. Ours / split 1.836 / 1.243 / 1.134.
- Weak heater 128³ (WENO5-Z): ours / RK3 0.099 / 0.046 / 0.029. Ours / split 0.537 / 0.681 / 1.145.
- Taylor–Green 128³: ours / RK3 0.524 (error 3.19e-11). Ours / split 0.180 (4.78e-8) and 0.333 (5e-7).
- Taylor–Green 64³: ours / RK3 0.560 (5e-10). Ours / split 0.175 (4.92e-7).
- Taylor–Green P3 64³: ours / RK3 0.127 / 0.085 / 0.064. Ours / split 0.077 / 0.147 / 0.329.
- Kelvin–Helmholtz lowest stiffness: ours / RK3 0.761. Ours / split 0.137 / 0.285.
- Kelvin–Helmholtz largest Mach: ours / RK3 1.331. Ours / split 0.101 / 0.290.
- Slab (reference not converged): ours / RK3 2.025. Ours / split 2.011.
- Shocked cloud, blast, strong heater 64³: no table (ours has no completed cell at T there).
- FD-equivalent ratios against the split are larger: strong heater 4.29 / 3.09 / 3.90, weak heater 1.43 / 1.93 / 4.32, Taylor–Green 128³ 1.84 / 8.03, Taylor–Green P3 0.75 / 1.96 / 11.70, Kelvin–Helmholtz largest Mach 0.78 / 3.46, slab 9.47 against RK3 and 9.40 against split.
- A table-selection defect was found and fixed. Cheap-win cells had entered the "ours" pool. No table number changed. Only the P3 failed-rung footnote changed (200× only).

### A6. Tolerance ladder (strong heater 128³): PRELIMINARY

Question. Does tightening the acceptance factor F restore order 2 at the large steps? Production uses F = 0.1.

- Only loosening (F = 0.3 and 1.0) ran. The two tightening rungs (0.01, 0.001) were lost to a crash (below). 15 of 33 ids recorded.
- End error and observed pair order, F = 0.1 / 0.3 / 1.0; f; plain wall (F = 0.1 → 0.3 → 1.0):
  - 10×: 1.5763e-6 for all three. f 2704 for all. 1398.3 / 1399.5 / 1399.3 s.
  - 20×: 3.106753e-6 for all. Order 0.979. f 1357. 734.1 / 735.7 / 735.9 s.
  - 50×: 7.788317e-6 / 7.788306e-6 / 7.788306e-6. Order 1.003. f 551 / 550 / 550. 311.5 / 311.5 / 311.7 s.
  - 90×: 1.417951e-5 / 1.417919e-5 / 1.417818e-5. Order 1.019. f 316 / 315 / 313. 183.5 / 182.4 / 181.3 s.
  - 450×: 7.070165e-5 for all. Order 0.998. f 99. 89.0 / 89.0 / 89.1 s.
  - 1000×: 1.820195e-4 for all. f 96. 127.9 / 128.7 / 128.5 s.
  - 1500×: 2.797892e-4 / 2.800131e-4 / 2.790506e-4. Order 1.020 / 1.028 / 1.020. f 66 / 65 / 63. 134.7 / 263.9 / 99.7 s.
  - 2250×: 4.075626e-4 / 4.074024e-4 / 4.077183e-4. Order 0.928 / 0.925 / 0.935. f 67 / 63 / 62. 175.2 / 169.5 / 160.3 s.
  - 2600×: 4.491003e-4 for all. Order 0.945. f 68. 218.8 / 218.9 / 218.8 s.
- Loosening is null. Errors are bit-identical at 10×, 20×, 450×, 1000×, 2600×. At most 2.7e-3 relative elsewhere. At 10× to 90× every step stops at pass 2, the earliest E1 can fire. At 450× to 2600× other clauses bind. So the loosened arms measure the same iterates.
- Cost of loosening: saves at most 9 percent f and 26 percent wall at 1500× to 2250× (F = 1). Doubles wall at 1500× for F = 0.3 (inner iterations 308 against 136).
- Order is already about 1.00 at 10× to 90×, where the guard-tolerated error of the residual form is negligible. This is an inference. At 2600× that error is at most about 10 percent of the end error.
- Tightening rungs: relaunched as a repaired job (see C).

### A7. Cheap-win arms (per arm, per case)

The three arms: looser acceptance factor 0.3, looser acceptance factor 1.0, FFT heat preconditioner. The rule: an arm joins the base only if it wins on every case. **None locks.**

First pass (90 of 113 cells, 15 Oct), losses:
- Factor 1.0. Taylor–Green P3 64³ loses its 150× ceiling (last step, floor clause). Taylor–Green late 64³ at 98× error x1.18. Kelvin–Helmholtz lowest stiffness 5× wall x1.023. Wins: Kelvin–Helmholtz largest Mach 5× wall x0.850, slab 2× x0.913 and 20× x0.977, weak heater 50× x0.957 and 90× x0.854.
- Factor 0.3. Same two ceiling and error losses (P3 150×; Taylor–Green late 98× error x1.13). Hot bump 500× wall x1.026. Win: Kelvin–Helmholtz largest Mach 5× x0.856 and 173× x0.979.
- FFT preconditioner. Loses P3 150× (pass cap). Wall losses on both Kelvin–Helmholtz states (5×: 1.067 / 1.093), slab (2×: 1.072; 5×: 1.111), cloud (5×: 1.066; 20×: 1.041), hot bump 100× 1.096, strong heater (90×: 1.195; 450×: 1.255), weak heater (50×: 1.220; 90×: 1.225). Wins only on Taylor–Green late 64³ and 128³.

The 23 cells that landed overnight (error ratio; f arm / twin; plain wall arm / twin):
- Slab 20×. Factor 0.3: ok, error x1.012, f 104 / 109, 20.1 / 20.9 s. FFT: x1.000, f 109 / 109, 22.7 / 20.9 s.
- Shocked cloud 62×. Factor 1.0 and 0.3: bit-identical error 8.2599e-4, f 28 / 28, 21.5 / 21.5 s. FFT: error x1.000, f 28 / 28, 22.4 / 21.5 s.
- Blast 20×. All three fail in the ramp start, identical to the twin. Base failure, not the arm.
- Hot bump 2000× (end error 8.5834e-5 unless stated). Factors 1.0 and 0.3: bit-identical, f 163 / 163, 38.9 and 39.2 s against 38.8 s. FFT: 8.5957e-5, f 158 / 163, 24.0 / 38.8 s.
- Hot bump 2450× (ceiling). Factors: f 167 / 167, 41.3 and 41.2 s against 41.3 s. FFT: f 162 / 167, 24.3 / 41.3 s.
- Strong heater 2250×. Factor 1.0: error 4.0772e-4, f 62 / 67, 160.3 / 175.2 s. Factor 0.3: 4.0740e-4, f 63 / 67, 169.5 / 175.2 s. FFT: 4.0775e-4, f 67 / 67, 207.4 / 175.2 s (x1.18).
- Weak heater 128³ at 400× (ceiling). Factors 1.0 and 0.3 **fail at step 4 (cap hit)**; twin completes (f 93, 140.7 s). FFT completes: error 4.8731e-4, f 84 / 93, 149.1 / 140.7 s. Arm-caused ceiling loss. The looser factor accepts ramp step 1 one pass earlier, and the trajectory moves.
- Taylor–Green 128³ at 200× (ceiling). Factor 1.0: error 1.4076e-6 (x1.090), f 55 / 65, 1812.4 / 2396.4 s. Factor 0.3: 1.3080e-6 (x1.013), f 59 / 65, 2044.7 / 2396.4 s. FFT: 1.2914e-6 (x1.000), f 65 / 65, 1778.0 / 2396.4 s.
- Verdict per arm.
  - Factor 1.0: not a cheap win. Ceiling lowered on the weak heater 128³ at 400× and Taylor–Green P3 at 150×. Error x1.18 on Taylor–Green late 64³ at 98×, x1.09 on Taylor–Green 128³ at 200×.
  - Factor 0.3: same two ceiling losses and x1.13 at Taylor–Green late 64³ at 98×. Savings smaller.
  - FFT: not a base element. Wall x1.18 plain on strong heater 2250×, x1.06 weak heater 400×, x1.08 slab 20×, P3 150× fails. Real wins on the hot bump (wall x0.62 at 2000×, x0.59 at 2450×) and Taylor–Green 128³ 200× (x0.74). The multigrid arm supersedes it where heat solves matter.
- Wall noise of bit-identical twins is 0.997 to 1.017. Wall-only calls up to 1.03 are noise.

### A8. WENO fix per rung

The fix: WENO5-Z weights frozen at the predictor, then one live-weight correction pass.

**First check (15 Oct, tested rungs only): approved**
- Shocked cloud 1× / 2× / 5× / 10×, worst ratio against live WENO5-Z 1.011 / 0.999 / 1.031 / 1.083. Approved.
- Blast 1× / 2× / 5×: 1.053 / 1.055 / 1.034. Approved.
- Slab 10×: 1.013 (one common unit). Approved.
- Weak heater 128³: all five arms rejected. The fix completes 400× but its error is 2.16e-4 against live 6.09e-5 at unit 1600 (ratio 3.55).
- Cost: cloud 1× raw f 2407, raw wall 239.3 s, against linear upwind f 1204, 138.7 s. About 1.5 times FD-equivalent f per step.

**Extension to every rung where live WENO5-Z had failed: 0 of 10 rungs approved**
- Cloud 20×: completes (f 133, 26.4 s). End error 4.40e-5 against linear 1.11e-5. Rejected (error).
- Cloud 50×: f 67, 37.1 s. 6.30e-4 against linear 3.67e-4. Rejected.
- Cloud 62×: f 55, 43.6 s. 1.36e-3 against 8.26e-4. Rejected.
- Cloud 75×: f 56, 70.8 s, 4 regular steps. Start error 1.09e-4 against 3.30e-5. Rejected, and not admissible (fewer than 5 steps).
- Cloud 100×, blast 10×, blast 20×, slab 20×, 32×, 50×: crashed (a bug in the failed-step accounting). Each counts as a failed rung.
- Where both complete, the fix costs f x1.96 to x1.99 of linear and plain wall x1.8 to x2.2.
- Ceilings unchanged: cloud 10×, blast 5×, slab 10×.
- Bug. When the frozen pass failed, a slot still held the on/off switch (a boolean) and the accounting crashed. No number was wrong. Repaired in a new versioned runner. A regression test reproduces the crash on the old code. Same latent bug in five other runner copies, none with a queue that uses the arm.
- The rerun of the six crashed rungs is ready and not launched (decision 5). No verdict depends on it.

### A9. Theory and analysis results (laptop-computed, prepared for ORCD)

**Denominator refit (X3)**
- Sup error of P/E against exp(x) on the negative axis, and peak |P/E| on the imaginary axis:
  - Locked denominator: 1.469e-4, peak 1.127 (A-stable to 88.83 degrees).
  - Unconstrained Remez refit: 3.394e-5, peak 9.35 (pole pair at real part 0.08).
  - A-stable refit: 2.480e-4, peak 1.000. It is 1.69 times worse than the locked one. Shelved, per Sanaa's ruling at 19:00.
  - Cubic denominator: sup error 9.87e-3 (v2 exact coefficients). One real pole and one pair. Poles 2.8857 and 1.8905 ± 2.7414i.
- Strong-heater spectrum: stiff spectrum real and negative. Complex eigenvalues only in a cluster with |λ| at most 3e-5 |λ|max. Peak |P/E| over the left half-plane at most 1 on every rung. The spectrum job stays held.
- Error estimator over-estimates the forced local error by 10× at x = −5, 48× at −10, 3e4 at −100, 2.3e8 at −2000.
- Start defect: the Taylor-start defect predicts order 3 (fitted 2.97 to 3.01, constant within 1 percent). On the strong heater the ramp and oracle cells differ by at most 1.2 percent, so the heater is not start-limited.

**Embedded estimator and one-step start (X4)**
- Estimator over true local error at the finest step: 0.995 (x = 0), 0.995 (−1), 0.992 (−10), 0.990 (−100), 0.987 (−1000), 0.996 (−2000). The old form overestimates by |x|³/35.
- One-step start at x = 0 is the Obreshkov (2,2) Padé form (maximum relative difference 4.4e-16 locked, 1.3e-15 for the older alternative denominator). Order of the start step 5.03, global order 3.96 to 4.00.
- Hermite predictor: first-pass residual ratio 2.2e-4 against 3.2e-3 for SBDF2 at |λ|h = 36, 6.5e-6 against 1.7e-4 at 9, 1.2e-5 against 5.5e-4 at 5.
- Factored chord preconditioner: with no heat it takes 1 outer vector at every CFL from 10 to 200. With heat at |x| 5 to 9 it needs 12 to 19 vectors, and at |x| at least 20 it fails like heat-only.
- Theory corrections. Minimal-degree claims were corrected by exact rank: degree 2 is infeasible for the two-step stiff-decay case (algebraic proof), degree 3 is feasible and stable. The sum-stability theorem (Theorem D) is false at 85 degrees for the locked denominator: it holds to about 74.9 degrees, and to 88.8 degrees for the cubic. "Stable exactly on the half-plane" is not supported: the stable region strictly contains the half-plane. The two-parameter A-stability theorem is proved (computer-assisted, exact rationals) for every real z_L at most 0. For complex z_L it fails beyond 86.24 degrees.

**Residual form audit**
- The production residual, chord and Krylov system are all in the multiplied (E) form. The reported "left-preconditioned misreport" cannot occur: the stop rule recomputes the true residual every pass.
- Rounding does not reach the solution: 2.7e-6 in the residual against 1.1e-17 in the solution at 128³, 2600×.
- The E-form residual is not a solution-accuracy measure at large steps. At the pass where the 1e-3 guard is satisfied, the E-form residual over the true W-form residual is 1.7e6 at 2600× and 1.4e4 at 450×. The error the guard tolerates grows like x^2.5: 8.8e-8 at 450×, 1.1e-6 at 1000×, 1.2e-5 at 2600× (relative). That is comparable to the per-step error estimate (about 3e-5).
- Whether this causes first order is **open**. The inference from the tolerance ladder says it is not the cause at 10× to 90×.
- The W-form residual check job is queued (section C).

**One Newton correction after the Hermite predictor**
- 1-D heater: one exact correction gives the full-Newton error to 3 digits at every step, orders 3.89 to 4.00. Corrections per step for full Newton: 3, 3, 3, 2, 2, 2.
- "Dropping the second-derivative term loses order 4": **not reproduced.** Orders 3.86 to 4.00.
- The production code cannot stop after one correction. The first acceptance test needs two update norms. The stricter rule (update below 0.1 of the error estimate) costs 2 corrections on every heater step.
- A preconditioned-residual test predicts the next update within a factor 1.0 to 1.4 on the heater and 0.4 to 4 on the hot spot. With it the heater takes 1 correction per step. The hot spot takes 1.9 / 1.3 / 1.06 on average at the three coarsest working steps. This changes Sanaa's stated rule (decision 9).
- On the hot spot a single correction is 21×, 5.4× and 2.4× worse than full Newton at the three coarsest steps. Full Newton itself diverges at |x| about 250.

**rHEM₂ (cubic) W-form build**
- Heater, exact start: errors 2.471e-5 / 2.000e-6 / 1.409e-7 (spec 2.47e-5 / 2.00e-6 / 1.41e-7). Solves per step 45.2 / 23.1 / 21.2. Hot spot, exact start: 1.669e-4 / 3.762e-5 / 8.246e-6. Both pass.
- The spec's amplification table disagrees with its own formula in 8 of 9 cells. The zero-L rows cannot be the order-2 Enright scheme (it gives 0.36992, the table says 0.610109). Only the (−1000, +999) cell matches. The step code agrees with an independent companion polynomial.
- One-step start on the violent hot spot costs 5 to 6 times the error (1.06e-3 / 2.39e-4 / 4.39e-5 against the exact start). The bound-form penalty (5 times) is not reproduced in 1-D (at most 1.06 times).
- In the multiplied form the iteration stagnates at |x| of 435 and above (error 7.7e-4 to 8.1e-2). The W-form is exact to 4e-14 there.
- Multigrid V-cycles per solve in the 3-D twin: 7 to 8 at |x| 10, 15 to 19 at 1e3 to 1e4. A fixed-cycle fallback needs at least 4 cycles.

**Admissibility guard and damped update.** Built, unit-checked 11 of 11 and 10 of 10. The guard is silent on every recorded hot-bump failure. It is not launched.

### A10. GPU discrepancy inventory (15 Oct)

Question. Explain all GPU-related discrepancies in cost, wall and reproducibility.
- One exact tangent costs 2.31 to 2.36 f in-run (median 2.34; 64³ t_f 7.01 to 7.09 ms, tangent 16.3 to 16.6 ms; 128³ 61.0 to 61.3 ms and 143.6 to 144.0 ms). The stock inventory measured 2.90 f with limiters on and 2.11 f off. "3 f" was a round figure.
- The finite-difference-equivalent cost is a re-pricing, not a measurement. At equal f it is 0 to 11 percent below a timed finite-difference twin (strong heater 20× / 50× / 90×: 389.8 vs 437.6 s, 171.9 vs 188.4 s, 103.6 vs 115.5 s).
- Re-pricing magnifies wall noise by 1.19 to 1.44 on non-heat 64³ cases and 1.40 to 1.82 on heat cases. Nine per-cell labels flip between raw and re-priced wall. Eight are noise. One is real (weak heater 90×, factor 1.0 plus FFT: raw 0.979, re-priced 1.066).
- f omits the heat block, Krylov algebra and dispatch. A heater step splits f 37 to 47 percent, heat block 45 to 60, Krylov 2 to 6, other 15 to 35. At equal error our wall ratio against RK3 is about 2 to 3 times our f ratio (slab, RK3 2×: f ratio 8.57, wall ratio 22.75).
- The only wall wins against a comparator are three cells against the split at 1× under re-priced wall (P3 0.99, Kelvin–Helmholtz largest Mach 0.79, cloud 0.78). Under timed wall they become about 1.2 to 1.4, 0.94 to 1.1, 1.04 to 1.1.
- Node and partition variation for identical work is 1 to 8 percent. Per-cell wall labels under about 3 percent (raw) or 5 percent (re-priced) are not interpretable.
- Hardware: all L40S (1471 of 1491 entries carry the card; none another). An H200 ran f 2.3 times faster in one study.
- Compile and warm-up are excluded. A past recompile inside a timed step inflated one cell 10 times (fixed). No per-step wall-jump check exists.
- Reproducibility: with the deterministic flag, the identity cell is bit-equal in 7 jobs on 2 partitions. All 1491 entries carry the flag. Without it, a strong-heater cell converged in 1 of 4 runs. CPU against GPU: same passes and clauses, residual norms differ by up to 1.0e-5. Windows against WSL CPU: step 3 differs, G0 by 4.1e-11 and the last-pass residual by 1.6e-4 (the record had the index label wrong; fixed in the text).
- Open: multigrid fine-operator equivalents are count-based, so GPU walls decide, not counts. The multigrid wall cells have now landed (A4).

### A11. Bugs and incidents found and fixed (all logged)

- Runner record bug in the WENO fix (A8).
- Rescore silent skip (A3). New version reports every cell and exits non-zero on an unexpected skip.
- Stale module crash (tolerance ladder). The deployed helper module lacked two new factor tokens. The chain died at the first tightening id, and its successor would have looped. The stale successor was cancelled by exact name. A preflight machine check now runs every queue id through the runner's real option path on the deployed bytes (second-occurrence rule).
- Table defects: cheap-win cells picked as ramp rows (fixed, no number changed except one footnote). Slab cells missing from the table generator (parked, decision 4).
- Kelvin–Helmholtz Stage-1 report: eight cells missing from the first fetch, re-fetched, numbers matched.
- An 18-file deletion swept into a commit (restored). A pre-commit guard now blocks deletions outside the lane.

---

## B) Laptop

### B1. Robustness and cost arms (E35)

**Setting.** CPU, WSL (9944 MB, 8 GB swap), float64. The study reports f and counted f-equivalents only. It does not compare wall across machines. Walls below are laptop CPU walls under load. They are not comparable to ORCD walls, and not comparable between arms: for example Kelvin–Helmholtz 10× has base wall 328 s against 193 s for the restart-5 arm at identical f 240.

**Saved failing step: blast 64³, 1×, linear (the only complete save)**
- The laptop reproduces the GPU failure: 3 passes, floor clause, 2 inner iterations per pass, relative residual difference 8e-12. The rerun matches the GPU at all 13 steps. Base replays are bitwise equal to the saved rerun.
- Failure mode is a hard stall: residual stays at 0.302 to 0.304 of its start, contraction 1.00004. It is a cycle, not slow convergence. The controls (steps 2 and 11) start from similar residual sizes and contract 1e-3 to 1e-4 per pass.
- Per arm on the failing step (clause; accepted; passes; residual ratio by pass; f; laptop wall):
  - Base: floor above 1e-3; no; 3; 1, 0.302, 0.304, 0.302; f 20; 69 s.
  - All switches off: bit-identical to base.
  - Pass cap 20: same as base (f 20).
  - Safeguarded predictor: same as base (f 20).
  - Eisenstat–Walker forcing: same as base (f 20).
  - Damped Newton: no; 6 passes; 1, 0.302, 0.152, 0.076, 0.057, 0.260, 0.288; f 56. Floor lowered 5.3 times, still fails, 2.8 times the f.
  - Exact-tangent products: no; 3 passes; f 8 (tangents priced separately: f-equivalents 15.3 against 27.3).
  - Continuous limiter, small delta 0.01, exact-tangent products (changes the scheme, G0 differs by 0.26 percent): no; 9 passes; floor 0.0057 of start, 53 times lower, still 5.7 times above the 1e-3 limit; f 20 (+36 tangents).
- **No arm rescued the failing step.**
- Controls (accepted steps), base against arms: early control residual 1, 6.5e-4, 1.5e-6; late control 1, 2.2e-3, 2.4e-5. Pass cap 20, damped Newton and safeguarded predictor keep both controls accepted with identical residuals (f 18 and 16). Eisenstat–Walker keeps them accepted but costs f 24 and 20. Exact-tangent products keep them accepted at f 6 and 6.
- Two more steps taken from the earlier L1 study (weak heater 128³): the failures at step 198 (10×) and step 122 (20×) are floor failures after 2 passes (residual ratio 0.435 and 0.0205). Pass cap 20 and damped Newton on the 122 step: same residual, same failure.
- Every other case: no saved failing step (the large saves were cancelled; see B3). Nothing can be said about robustness on those from laptop data.

**Cost arms on short 64³ marches (105 result files)**
- Arms (one change each): restart size 5 and 20 (default 10); inner tolerance 1e-2 (default 3e-3); predictor tolerance 1e-2 (default 1e-3); Eisenstat–Walker forcing; float32 heat conjugate gradient.
- The study wrote no verdict. The screening table in the folder is the 13 Oct version and was not regenerated. The numbers below are read from the result files.
- Per case and step multiple (error at window end, f, laptop wall):

- **Taylor–Green late window 64³**
  - 5× (10 intervals, window end unit 50): base: err 1.156e-09, f 264, wall 371 s; restart 5: err 1.156e-09, f 264, wall 191 s; restart 20: err 1.156e-09, f 264, wall 506 s; inner tol 1e-2: err 1.108e-09, f 252, wall 178 s; predictor tol 1e-2: err 1.156e-09, f 264, wall 189 s; Eisenstat-Walker: err 9.914e-10, f 276, wall 207 s; float32 heat CG: err 1.156e-09, f 264, wall 322 s.
  - 10× (10 intervals, window end unit 100): base: err 9.286e-09, f 326, wall 409 s; restart 5: err 9.286e-09, f 326, wall 248 s; restart 20: err 9.286e-09, f 326, wall 463 s; inner tol 1e-2: err 9.41e-09, f 302, wall 223 s; predictor tol 1e-2: err 9.286e-09, f 326, wall 249 s; Eisenstat-Walker: err 9.333e-09, f 486, wall 421 s; float32 heat CG: err 9.286e-09, f 326, wall 384 s.
  - 20× (10 intervals, window end unit 200): base: err 1.111e-07, f 410, wall 558 s; restart 5: err 1.111e-07, f 410, wall 345 s; restart 20: err 1.111e-07, f 410, wall 374 s; inner tol 1e-2: err 1.111e-07, f 374, wall 305 s; predictor tol 1e-2: err 1.128e-07, f 466, wall 397 s; Eisenstat-Walker: err 1.112e-07, f 572, wall 504 s; float32 heat CG: err 1.111e-07, f 410, wall 494 s.
  - 40× (5 intervals, window end unit 200): base: err 1.358e-06, f 416, wall 444 s; restart 5: err 1.358e-06, f 416, wall 395 s; restart 20: err 1.358e-06, f 416, wall 395 s; inner tol 1e-2: err 1.364e-06, f 382, wall 342 s; predictor tol 1e-2: err 1.405e-06, f 500, wall 479 s; Eisenstat-Walker: err 1.358e-06, f 518, wall 485 s; float32 heat CG: err 1.358e-06, f 416, wall 547 s.
- **Taylor–Green largest Mach 64³**
  - 5× (10 intervals, window end unit 50): base: err 6.877e-10, f 246, wall 167 s; restart 5: err 6.877e-10, f 246, wall 186 s; restart 20: err 6.877e-10, f 246, wall 179 s; inner tol 1e-2: err 6.876e-10, f 210, wall 145 s; predictor tol 1e-2: err 3.957e-09, f 156, wall 103 s; Eisenstat-Walker: err 6.85e-10, f 348, wall 261 s; float32 heat CG: err 6.877e-10, f 246, wall 257 s.
  - 10× (10 intervals, window end unit 100): base: err 6.123e-09, f 276, wall 201 s; restart 5: err 6.123e-09, f 276, wall 207 s; restart 20: err 6.123e-09, f 276, wall 210 s; inner tol 1e-2: err 6.146e-09, f 260, wall 200 s; predictor tol 1e-2: err 6.327e-09, f 280, wall 209 s; Eisenstat-Walker: err 6.119e-09, f 378, wall 298 s; float32 heat CG: err 6.123e-09, f 276, wall 305 s.
  - 20× (10 intervals, window end unit 200): base: err 3.947e-08, f 370, wall 293 s; restart 5: err 3.947e-08, f 370, wall 322 s; restart 20: err 3.947e-08, f 370, wall 306 s; inner tol 1e-2: err 3.947e-08, f 334, wall 278 s; predictor tol 1e-2: err 3.968e-08, f 466, wall 381 s; Eisenstat-Walker: err 3.949e-08, f 502, wall 425 s; float32 heat CG: err 3.947e-08, f 370, wall 475 s.
  - 40× (10 intervals, window end unit 400): base: err 8.053e-07, f 594, wall 542 s; restart 5: err 8.062e-07, f 596, wall 622 s; restart 20: err 8.062e-07, f 594, wall 567 s; inner tol 1e-2: err 7.508e-07, f 484, wall 444 s; predictor tol 1e-2: err 8.05e-07, f 610, wall 572 s; Eisenstat-Walker: err 8.076e-07, f 676, wall 617 s; float32 heat CG: err 8.042e-07, f 590, wall 831 s.
- **Kelvin–Helmholtz largest Mach 64³**
  - 5× (10 intervals, window end unit 50): base: err 9.59e-09, f 172, wall 114 s; restart 5: err 9.59e-09, f 172, wall 126 s; restart 20: err 9.59e-09, f 172, wall 117 s; inner tol 1e-2: err 9.59e-09, f 168, wall 116 s; predictor tol 1e-2: err 9.586e-09, f 210, wall 142 s; Eisenstat-Walker: err 9.593e-09, f 242, wall 175 s; float32 heat CG: err 9.59e-09, f 172, wall 163 s.
  - 10× (10 intervals, window end unit 100): base: err 1.247e-07, f 240, wall 328 s; restart 5: err 1.247e-07, f 240, wall 193 s; restart 20: err 1.247e-07, f 240, wall 176 s; inner tol 1e-2: err 1.247e-07, f 236, wall 169 s; predictor tol 1e-2: err 1.246e-07, f 236, wall 167 s; Eisenstat-Walker: err 1.246e-07, f 322, wall 244 s; float32 heat CG: err 1.247e-07, f 240, wall 346 s.
  - 20× (10 intervals, window end unit 200): base: err 6.674e-07, f 246, wall 308 s; restart 5: err 6.674e-07, f 246, wall 211 s; restart 20: err 6.674e-07, f 246, wall 189 s; inner tol 1e-2: err 6.68e-07, f 280, wall 215 s; predictor tol 1e-2: err 6.69e-07, f 350, wall 268 s; Eisenstat-Walker: err 6.701e-07, f 296, wall 231 s.
  - 40× (10 intervals, window end unit 400): base: err 1.196e-05, f 362, wall 312 s; restart 5: err 1.214e-05, f 376, wall 345 s; restart 20: err 1.196e-05, f 362, wall 309 s; inner tol 1e-2: err 1.242e-05, f 392, wall 331 s; predictor tol 1e-2: err 1.198e-05, f 378, wall 318 s; Eisenstat-Walker: err 1.252e-05, f 436, wall 380 s.
- **shocked cloud 64³ (linear)**
  - 5× (10 intervals, window end unit 50): base: err 2.488e-08, f 192, wall 130 s; restart 5: err 2.488e-08, f 192, wall 151 s; restart 20: err 2.488e-08, f 192, wall 130 s; inner tol 1e-2: err 2.484e-08, f 210, wall 141 s; predictor tol 1e-2: err 2.502e-08, f 270, wall 189 s; Eisenstat-Walker: err 2.488e-08, f 238, wall 174 s.
  - 10× (10 intervals, window end unit 100): base: err 4.769e-07, f 200, wall 143 s; restart 5: err 4.769e-07, f 200, wall 164 s; restart 20: err 4.769e-07, f 200, wall 141 s; inner tol 1e-2: err 4.767e-07, f 198, wall 137 s; predictor tol 1e-2: err 4.77e-07, f 208, wall 145 s; Eisenstat-Walker: err 4.787e-07, f 264, wall 203 s.
  - 20× (10 intervals, window end unit 200): base: err 1.219e-05, f 260, wall 204 s; restart 5: err 1.219e-05, f 260, wall 326 s; restart 20: err 1.219e-05, f 260, wall 202 s; inner tol 1e-2: err 1.215e-05, f 232, wall 177 s; predictor tol 1e-2: err 1.22e-05, f 270, wall 242 s; Eisenstat-Walker: err 1.221e-05, f 324, wall 263 s.
  - 40× (10 intervals, window end unit 400): base: err 0.0001603, f 450, wall 402 s; restart 5: err 0.0001603, f 450, wall 1111 s; restart 20: err 0.0001603, f 450, wall 396 s; inner tol 1e-2: err 0.0001623, f 376, wall 319 s; predictor tol 1e-2: err 0.0001607, f 456, wall 725 s; Eisenstat-Walker: err 0.0001603, f 478, wall 420 s.
- Reading the table.
  - Error is the same to printed digits across arms in most cells. Float32 heat CG changes no error in any cell shown.
  - Arms that move f or error (read off the cells above): inner tolerance 1e-2 lowers f in most cells (Taylor–Green late 10×: 302 against 326; Taylor–Green P3 40×: 484 against 594; cloud 40×: 376 against 450) and lowers error at Taylor–Green P3 40× (7.508e-7 against 8.053e-7). Predictor tolerance 1e-2 raises f at Taylor–Green late 20× and 40× (466 and 500 against 410 and 416) and, at Taylor–Green P3 5×, gives f 156 with error 3.957e-9 against 6.877e-10 (every step stopped on the residual clause). Eisenstat–Walker raises f in every cell shown (Taylor–Green late 10×: 486 against 326; Taylor–Green P3 40×: 676 against 594). Its error moves visibly only at Taylor–Green late 5× (9.914e-10 against 1.156e-9) and Kelvin–Helmholtz 40× (1.2517e-5 against 1.1957e-5).
  - Whether a promotion rule is met is not written down by the study.

**Weak-heater history replays and other items.** The 12 weak-heater history replays and the large replays are held or pending (B3).

### B2. Origin of the order-2 term in the two-step method (L-O1)

Setting. Converged solve, oracle start, locked denominator. 1-D heated-wave library and Taylor–Green copies. Arms, one change each: exact exponential weights, stiffness scaling (κ times 0.3 / 1 / 3), smooth dissipation in place of the kink (δ in units of the sound speed c). Reading rule is in the spec. The study wrote no verdict.

**1-D table (landed 15 Oct 12:31)**: errors at M = 2 / 5 / 10 / 20, pair orders 2→5 / 5→10 / 10→20, fit e ≈ A M² + B M⁴.
- Heated wave "uvar01_h30" (replacement state with 2 crossings): base 5.19e-12 / 1.93e-10 / 2.89e-09 / 4.02e-08. Orders 3.95 / 3.90 / 3.80. A 2.19e-13, B 2.75e-13, misfit 9 percent. Smooth δ = 1e-3c, 1e-2c, 1e-1c: identical to 3 digits.
- "uvar03_r5": base 6.92e-10 / 2.70e-08 / 4.18e-07 / 6.11e-06. Orders 4.00 / 3.95 / 3.87. A 1.23e-11, B 4.05e-11, misfit 6 percent. Smooth δ arms identical.
- "wave_m03_h30" (0 crossings): κ×1 base 1.75e-12 / 6.30e-11 / 9.42e-10 / 1.31e-08. Orders 3.91 / 3.90 / 3.79. A 8.85e-14. κ×0.3: A 2.91e-14. κ×3: orders 3.86 / 3.70 / 3.41, A 5.84e-12, misfit 26 percent. Exact weights within the last printed digit of base.
- "wave_m03_r5" (0 crossings): κ×1 base 2.25e-10 / 8.68e-09 / 1.34e-07 / 1.99e-06. Orders 3.99 / 3.95 / 3.89. A 4.20e-12. κ×0.3: A 6.84e-12. κ×3: orders 3.85 / 3.77 / 3.68, A 3.19e-11, misfit 16 percent.
- "wave_rest_h30" (32 crossings): κ×1 base 6.19e-11 / 2.15e-09 / 3.21e-08 / 4.45e-07. Orders 3.87 / 3.90 / 3.79. A 3.60e-12. κ×0.3: A 2.45e-12. κ×3: orders 3.87 / 3.71 / 3.43, A 2.16e-10, misfit 25 percent. Kinks per step at M = 2 / 20: 0.4 / 4.6.
- "wave_rest_r5" (104 crossings): κ×1 base 5.77e-09 / 2.23e-07 / 3.46e-06 / 5.17e-05. Orders 3.99 / 3.96 / 3.90. A 9.88e-11. κ×0.3: A 1.84e-10. κ×3: orders 3.80 / 3.60 / 3.40, A 1.18e-9, misfit 29 percent. Kinks per step at M = 2 / 20: 1.3 / 12.6.
- Exact exponential weights change the errors by at most about 1 percent (largest: wave_rest_h30, 6.23e-11 against 6.19e-11 at M = 2). The smooth-kink arms (δ up to 1e-1c) change them at most in the third digit. No arm changes the pair orders at the printed precision.

**3-D Taylor–Green copies (8 files landed 15 Oct 16:32 to 21:06; no table built, no verdict)**: errors at M = 2 / 5 / 10 / 20; pair orders 2→5 / 5→10 / 10→20; f (total over the four cells); laptop wall per cell.
- 16³, κ×8 (spec copy): errors 7.636e-9 / 6.126e-8 / 2.608e-7 / 4.732e-7. Orders 2.27 / 2.09 / 0.86. A 2.289e-9, B −2.685e-12, misfit 23 percent. f 1450 / 656 / 394 / 224. Wall 91 / 29 / 21 / 16 s.
  - Exact-weights arm: identical errors to every digit shown. f 1450 / 654 / 392 / 226. Wall 580 / 375 / 292 / 240 s.
- 16³, κ×2.4 (κ×0.3 of the copy): 4.503e-9 / 5.191e-8 / 2.620e-7 / 8.944e-7. Orders 2.67 / 2.34 / 1.77. A 1.414e-9. f 1128 / 528 / 336 / 212. Wall 126 / 56 / 41 / 29 s.
- 16³, κ×24 (κ×3): 2.378e-8 / 3.679e-7 / 2.146e-6 / 1.046e-5. Orders 2.99 / 2.54 / 2.29. A 7.155e-9, B 5.774e-11. f 1772 / 800 / 448 / 242. Wall 182 / 87 / 49 / 30 s.
- 32³, κ×4 (spec copy): 2.658e-10 / 1.446e-9 / 5.439e-9 / 3.460e-8. Orders 1.85 / 1.91 / 2.67. A 5.651e-11. f 1710 / 704 / 338 / 168. Wall 553 / 124 / 36 / 21 s.
  - Exact-weights arm: identical errors. f 1710 / 704 / 340 / 168. Wall 976 / 551 / 394 / 188 s.
- 32³, κ×1.2: 2.104e-10 / 1.159e-9 / 8.011e-9 / 7.156e-8. Orders 1.86 / 2.79 / 3.16. A 4.438e-11. f 1160 / 528 / 364 / 180. Wall 340 / 157 / 108 / 56 s.
- 32³, κ×12: 2.729e-9 / 5.187e-8 / 3.358e-7 / 1.463e-6. Orders 3.21 / 2.70 / 2.12. A 8.070e-10, B 8.760e-12. f 2192 / 644 / 374 / 246. Wall 456 / 118 / 88 / 84 s.
- Every cell completed. All reference checks pass (reference self-error 2.2e-13 to 7.8e-12; no cell is reference-limited).
- Kinks per step (HLLC branch or star-sign switches, mean) at M = 2 / 20: 16³ κ×8: 828 / 996. 32³ κ×4: 3252 / 3938.

### B3. Laptop incidents and decisions (E35 queue)

- **Windows Smart App Control blocked the numerical library** after a restart before 11:27 on 15 Oct. Every item that imports JAX failed in about 65 s: 46 E35 items and 8 L-O1 items (counted at 14:45). No compute ran. Moved to WSL (14:45 to 15:03). The failed lists were emptied after backup.
- **Memory.** save of Kelvin–Helmholtz largest Mach 200× was lost 4 times (15:23, 15:29, 15:36 to a Windows-process gate that was then loosened; 16:26 to an X3 lane check taking 3.5 GB). A pause rule (stop, not kill) replaced the kill rule at 17:32.
- The Taylor–Green late 120× save peaked at 8.49 GB against 5.5 GB declared and was lost (about 58 min).
- **Order at ~18:00 (Sanaa): cancel the large saves.** Eleven saves of 64³ and larger, 199 replay items and 93 held items (304 lines) were moved to a cancelled list. The running save was ended at 17:45. Three incomplete save folders (188,748,842 bytes) went to the Recycle Bin. Four small 64³ saves were restored on Sanaa's yes (blob, slab, hot bump, blast WENO). The earlier blob-save failure (rc 1) was the Windows block, not a real failure.
- **Memory-admission incident (23:20).** The queue runner admitted replays that break the laptop rule (free memory at least peak + 1.5 GB). WSL has 9944 MB, so any need above 8408 MB can never be admitted. The replay "x10 step 198, R2" was killed at the 90-minute pause cap at 22:46:59 after starting at 21:14:54, restarted at 22:47:02 and paused again. Peak resident 9.36 GB (sibling replay 9.7 to 9.9 GB).
  - Eight replays are held for ORCD (five of the 198-unit family, three of the 122-unit family; each needs 8.5 to 9.9 GB).
  - A stricter runner is written and not launched. A static checker found 10 violations before the holds and 0 after.
  - Earlier (19:25) the declared estimates for the L1 replays were raised from 4.5 GB to 8.5 GB, after measuring 8.0 to 8.4 GB peaks.
- Laptop state at the 11:15 beat: E35 runner alive, running Taylor–Green P3 10× arm M6. L-O1 queue empty. None of the 8 held replays started.

### B4. Other laptop checks

- **Sedov validation audit (read-only, 15 Oct).** No-conduction blast against the exact Sedov solution. Shock radius error 64³: 4.79 percent (t = 0.5) and 4.31 percent (1.0). 128³: 2.68 and 3.31 percent. Density profile relative L2 0.179 (64³) and 0.233 (128³) at t = 0.5; 86 to 97 percent of it lies within ±1/32 of the shock. Baseline conduction blast, shock position against Sedov: 64³ +24 / +3 / +2 / +3 percent and 128³ +16 / +1.5 / +3 / +2 percent at t = 0.1 / 0.5 / 1.0 / 1.2. Verdict: shock position validated; profiles not validated quantitatively. The conduction blast is not a Sedov problem.
- **Exact-product laptop replays of the blast step 201 (E36, landed overnight into 15 Oct).** Base rejected (floor above 1e-3 after 5 passes). Frozen-weight and frozen-weight-plus-speed arms accepted in 2 passes. No verdict was written there.
- **Frozen-weight tangent recount.** Frozen-weight arm worse on 13 of 22 rungs by steps done, equal on 8, better on 1. Frozen weights plus frozen speeds worse on 15 of 22, equal on 6, better on 1. This replaces the earlier "17 of 22".
- **Other laptop numerics checks** (X3, X4) are in A9. They ran under the memory rule (free memory at least peak + 1.5 GB). The runner CPU identity check (Taylor–Green P3 10×) ran in 546 s at 1.55 GB, and its fingerprints are bitwise equal to the previous runner.
- X1 (autonomous improvements) is paused by Sanaa, untouched.

---

## C) Still running or not yet fetched

ORCD is paused from the laptop side. At 11:15 the relay had no master socket. Sanaa needs to re-open the socket. If the two connection-down marker files (lane and shared) exist, they need deleting by Sanaa. Neither was present at its expected path when I looked (the E27 and E11 marker paths); the 11:15 heartbeat says it wrote them. This is an unreconciled difference. I did not touch either.

State at last look (07:15 beat plus the 08:20 launch):
- **Ceiling run for the cubic denominator** (job submitted this morning, under 1.3 GPU-h): hot bump 64³ at 2000× and 2450× (locked twins complete), 3000× (twin fails at step 3), and 128³ at 2450× (twin fails in the start). Pre-registered rule: accept (final) if 2000× and 2450× complete and the 2000× end error is at most 1.1 times 8.583e-5. Reject if either fails while its twin completes. 3000× and 128³ at 2450× are informational.
- **Tolerance ladder, repaired relaunch** (submitted ~08:20, est 2.6 GPU-h, cap 3.0): the 18 tightening rungs (F = 0.01 and 0.001) on the strong heater 128³. These decide the question in A6.
- **Strong-heater estimator ladders** (running at 07:15, 1:30 h in, est 4.64 GPU-h) and **Taylor–Green P9 plus Hermite predictor** (19 ids, pending, est 3.5 GPU-h). Approved by Sanaa at 19:35.
- **Residual-form (E-form against W-form) check** on the strong heater at 450×, 1000×, 2600× (running at 07:15, est 0.75 GPU-h). It decides whether the stop rule's tolerated error drives first order.
- **Left-preconditioning check** (pending, est 0.45 GPU-h).
- **rHEM₂ round 1** (26 ids, budget 3.0 GPU-h, pending at 07:15).
- Not fetched or judged (results landed but unseen by me): ceiling run, repaired tolerance ladder, estimator ladders, P9, both residual checks, rHEM₂.
- Pending empty successor jobs (finished chains) exit in seconds.
- GPU-h: about 28.4 of completed jobs overnight (most queued before the autonomy orders). Launched under the 15 GPU-h cap: about 9.2 at most (actual 1.13 so far).

Prepared, not launched:
- Taylor–Green P3 half-step 150× rerun (one cell, about 0.2 GPU-h). Needs approval.
- WENO-fix rerun on the repaired runner (six crashed rungs, about 0.55 GPU-h, cap 1.5).
- Newton-corrector queue (53 ids, about 2.6 GPU-h; superseded by rHEM₂ as the faithful implementation).
- Admissibility-guard add-on queue (11 ids, about 0.26 GPU-h; not launched, the guard is silent on every recorded failure).
- Spectrum job (held unless the cubic denominator is rejected). A-stable refit (shelved).
- Paired-cell rescore needs no rerun.
- Laptop: eight held replays (decision 6); stricter runner.

---

## D) Open decisions for Sanaa

1. **One Hermite step on Taylor–Green 128³.** It fails the converged accuracy criteria (r 1.618 and 2.226 at 5× and 10×) but saves f on every case. Does the cost rule override accuracy there? It also loses plain wall at the top rung on three cases. If Sanaa picks the half-steps, this goes away.
2. **Slab.** Treat as a cost case (half-steps pass), or move the start past the limiter event (start plus 12 units, needs a saved reference state)?
3. **Half-step 150× rerun on Taylor–Green P3** (one cell). The command was denied by the permission step. From the repo root: `ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/stage1/payload_S1h2r.sh`
4. **Table generator fix** (`e31_tables.py:1002`: admit linear-base cells so the slab appears). Parked, not applied.
5. **WENO-fix rerun on the repaired runner** (six crashed rungs). Denied by the permission step. No verdict depends on it.
6. **Eight held laptop replays** (each needs 8.5 to 9.9 GB, over the laptop limit): move to ORCD?
7. **Evening orders said "cubic denominator plus one-step Hermite start".** The start fails on the hot bump for every denominator, so the ramp stays there. Confirm that reading.
8. **Errors in the rHEM₂ spec to re-derive or answer.** The amplification table disagrees with its formula in 8 of 9 cells. The large-|x| limit of W_d is −1/x², not −1/x. "Exactly" on the half-plane is not supported. One-step start on violent data costs 5 to 6 times the error. The 5-times bound-form penalty is not reproduced in 1-D. Sanaa to re-derive or send the benchmark code.
9. **Stop-rule ruling.** The preconditioned-residual rule takes 1 correction with the same error. Sanaa's update-norm rule takes 2. Sanaa to rule on it.
10. **Which start does Sanaa approve?** §5.4 ends with "Sanaa approves one start". Nothing locks until then. The ramp stays meanwhile.
11. **Re-open the ORCD relay socket** so the running and queued jobs can be landed (section C). Delete the two marker files if they exist.

## Erratum 2026-10-16 (sum-stability)

Source: `experiments/X4_hem_novelty/analysis/SUMSTAB_C3_20261016.md`. This section appends to the text above; nothing above was edited.

- **"88.8 deg for the cubic" is retracted.** It was the widest wedge the exact-rational certificate was run on, not a stability limit. The cubic is proved sum-stable on the whole closed left half-plane in z_L (Theorem D'''). No instability was found: |zeta| <= 1, with |zeta| = 1 only at z_L + z_N = 0.
- **"Fails beyond 86.24 deg for complex z_L" applies to the LOCKED degree-5 denominator only.** It is a failure of A-stability in z_N. Witnesses: 86.3 deg gives |zeta| = 1.01434, and 87 deg gives 1.24022. For the cubic the property holds on the whole half-plane.
- **Locked denominator, sum-stability:** certified to 74.88 deg (a certificate margin). The numerical boundary is 78.79 deg (witness at 79 deg: |zeta| = 1.0000024).
- **Locked P/E alone (z_N = 0)** is stable to 88.834 deg. This is the only genuine "88.8 deg" in the record, and it is unrelated to the cubic.

# What sets the ~1e-7 error floor in the 3-D halves jobs (diagnosis, 3 Nov 2026)

Read-only diagnosis. Data: job 27818706 (run_hfr, finished, report stage rc 0) and job 27728303 (run_hfa).
Code: deployed commit 3160b723, integrators/scheme/rhem3.py and experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py.
All numbers come from the stored json rows (steps_detail, steps_log, errors_rel_l2, reference/*.json).

Arms (hfa.py ARMS): arm 1 = NN2 net 66884ca4 + halves fallback; arm 2 = plain Picard + halves fallback, no net;
arm 3 = net 66884ca4 + all changes (J·f by finite difference, relative piece stop, quintic predictor, inexact solves,
skip after fallback, warm start); arm 4 = net 14ac168d + all changes. Arms 1 and 2 in the new job are the old job's rows
reused (errors identical to 16 digits), so the old job's floor is the arm 1/2 floor below.

The errors quoted in the request (arm 4 TGV: 1.05e-7, 2.07e-8, 4.37e-8, 6.54e-8, 1.08e-7, 4.36e-8) are the relative L2
errors at T (err_T_rel_l2). "c" below = time since the run's start in units of h_RK3; T is c = 2000.

## Verdict

The floor is the error left by stopping the nonlinear (Picard) iterations, not truncation and not the reference.
Two parts, both measured:

1. **The iteration stop of every accepted piece and formula step.**
   - Arms 1 and 2 (and the whole old job): every fallback piece stops at the absolute rule
     min(1, q)·‖D‖ ≤ 1e-7 (1 + ‖u‖) (rhem3.py START_TOL_1D = 1e-7, line 276; stop test in _onestep_1d_solve).
     The accepted pieces end with ‖D‖ up to 2–13e-7. The errors at T are 0.6–7.5e-7 with no trend in N.
   - Arms 3 and 4: the relative piece stop q/(1−q)·‖D‖ ≤ 0.1·e_piece, with e_piece = e_ref·(h/Δt)⁵,
     or the floor ‖D‖ ≤ 1e-9 (1 + ‖u‖) (rhem3.py lines 241, 493–500, 1283–1351). Add up the remaining-error
     estimate q/(1−q)·‖D‖ at acceptance over all accepted pieces and formula steps: the error at T tracks that sum.
     For arm 4 TGV, error at T ≈ 0.18–0.53 × the sum, Spearman 0.89 over the 7 rungs. For arm 4 KH, Spearman 0.98
     (relative L2); for arm 3, 0.82 (TGV) and 0.95 (KH).
     Against N the Spearman is only −0.11 (arm 4 TGV) and −0.45 (arm 4 KH).
     N 65 has the lowest error because it has the smallest accumulated stop error: 8.6e-8, with 62 of its 124 pieces
     stopped on the tight 1e-9 floor.
     N 33 and N 40 have the largest sums (6.1e-7 and 6.0e-7), and N 80 has 3.2e-7, almost all from its 72 accepted
     formula steps. N 33 (1.08e-7) and N 80 (1.05e-7) are the two worst rungs; N 40 (6.5e-8) ties N 20 (6.6e-8, sum 2.9e-7).
   - The clearest single case is KH arm 4 at N 40, error at T 6.0e-7. The e_ref carried into the fallback was large,
     so e_piece = 7.1e-6 and the stop allowed q/(1−q)‖D‖ ≤ 7.1e-7. Δt/2 pieces were accepted after 2–3 passes
     with ‖D‖ = 1.8e-6 (step 9) and 3.8e-6 (step 10), c ≈ 650–700; the run's largest accepted ‖D‖ is 7.7e-6. The relative L2 error jumped from 9.5e-8 (c 600)
     to 8.3e-7 (c 700) and 1.9e-6 (c 1000), then decayed to 6.0e-7 at T. The same rung in arm 3 had no such
     acceptance (max ‖D‖ 5e-8) and ends at 4.0e-8.

2. **The start ramp keeps the old absolute 1e-7 stop** (rhem3.py 1283: "The start ramp always keeps 'abs'";
   start_ramp1d at line 1610: 9 one-step solves at Δt/16, Δt/16, Δt/8, Δt/4, Δt/2, then four Δt/2).
   The start error is not stored as a field. It can be read off where the start ends exactly on a mark: N 20, c 300.
   - TGV: 9.6e-8 (arms 1, 2, exact J·f) and 1.5e-7 (arms 3, 4, finite-difference J·f).
   - KH: 2.2e-7 and 1.2e-7.
   The truncation of those 9 solves is identical across arms. So the arm-to-arm difference shows the start error is
   iteration error.
   - Under fallback pieces it is damped fast: arm 4 TGV N 20 goes from 1.5e-7 at c 300 to 2.7e-8 at c 400, one step.
   - Under accepted formula steps it is damped slowly: arm 4 TGV N 80 goes from 1.2e-7 at c 100 to 2.3e-8 at c 1000.
   - In KH a fixed part survives. Arms 3/4 plateau at 2.4–4e-8 from c ≈ 500 to T, flat to within 15% over 1500 h_RK3:
     N 20 3.8e-8 → 4.1e-8; N 80 3.4e-8 → 3.9e-8; N 100 2.5e-8 → 2.7e-8. That is about 0.3 × the start-end error.
     For the KH rungs of arms 3/4, this start remnant is most of the error at T.

Ruled out, with numbers:
- **Reference.** Its own error at T (h/4 against h/8) is 4.95e-12 (TGV) and 3.24e-11 (KH), relative L2. That is
  4 decades under the floor.
- **ARK3 against the same reference.** It converges cleanly at order 3.
  - TGV: 2.40e-6 (N 65) → 5.48e-8 (N 224) relative L2, slope ln(43.8)/ln(3.446) = 3.06.
  - KH: 2.53e-6 (N 80) → 7.19e-8 (N 257), slope 3.05.
  So the reference resolves errors at least down to 5e-8 with no floor.
- **Truncation.** The full-step estimate e_prev of the order-5 formula does fall as designed: arm 4 TGV mean
  6.2e-5 (N 20) → 3.3e-8 (N 80), about Δt^5.4 over N 20 → 80. But the error at T does not follow it. From N 20 to N 65
  an order-4 member should drop ≥ (65/20)⁴ ≈ 110×; arm 4 TGV drops 3.2×.
- **Fallback count.** In arm 4 TGV, 6 of 7 rungs fall back on 100% of steps (17/17 … 62/62), and their errors still
  spread 2.1e-8–1.1e-7. Spearman of error against fallback count is −0.61 (arm 4 TGV) and −0.45 (arm 4 KH).
  The per-piece error of the order-4 member is not recorded in the rows.
- **The NN2 net.** Arm 2 (plain Picard, no net) is just as flat: TGV 5.7e-8–2.7e-7, KH 8.8e-8–3.3e-7.

A note on the norm: on KH the scheme norm reads 2.5–8e-7 for every arm and every N, and ARK3's KH scheme-norm error is
also jittery at 3–5e-7 near N ≥ 200 while its relative L2 falls smoothly. The scheme norm (e6_scheme.Norm, line 50)
scales each of the 5 fields by its own max|u_ref,i|, so a near-zero field is weighted up. Use relative L2 for KH
verdicts. On TGV the two norms agree within 2×.

One more fact the ladder hides: **the order-5 formula is almost never the step that is kept.** In arms 3/4, every TGV
rung with N ≤ 65 and every KH rung with N ≤ 80 falls back on 100% of steps. Only TGV N 80 (arm 4: 72 of 77 steps) and
KH N 100 accept formula steps at all. The full-Δt Picard attempt fails the rate test: for example TGV N 65 step 5,
‖D‖ goes 1.8e-6 → 1.04e-7 while q rises 0.71 → 0.95 → 1.03, i.e. it stalls near 1e-7. So the rungs N ≤ 65 measure
the order-4 halves member at best, never the order-5 scheme.

## Answers to the six checks

1. **Reference error.** 5e-12 (TGV), 3e-11 (KH) at T, and ≤ these at every mark. The errors are not
   reference-limited.
2. **Start phase.** The start error is not recorded as a field. Read off the marks, it is 0.96–2.2e-7 at the end of the
   start (N 20, c 300) and 0.88–1.8e-7 one step after the start at N 80 (c 100), in every arm.
   - In TGV it decays to 0.7–2.3e-8 within ~10 steps under fallback pieces, more slowly under formula steps. The error
     at T is then set mostly by the later stop errors (part 1 of the verdict).
   - In KH arms 3/4 the remnant, about 0.3 × the start error ≈ 2.5–4e-8, stays to T. It is the bulk of the KH error.
3. **Iteration stop.** Yes, this is the floor; the numbers are in the table below. The accumulated q/(1−q)‖D‖ is
   0.9–6.1e-7 for arm 4 TGV. Error at T ≈ 0.2–0.5 × that sum, Spearman 0.89.
   - Stop kinds of the arm 4 TGV pieces: from 2 floor + 67 θ (N 20) to 62 floor + 62 θ (N 65).
   - Arm 4 TGV N 80 formula steps: 46 floor, 16 θ, 10 Φ-first.
   - e_prev used by the full-Δt attempts, arm 4 TGV: mean 3.3e-8 (N 80) to 6.2e-5 (N 20), max 6.7e-7 to 1.4e-4
     (KH reaches 1.9e-3 at N 20).
   - Arms 1/2 stop every piece at the absolute 1e-7 (1 + ‖u‖) ≈ 1.5e-7 (median stop value 1.1–1.6e-7).
     Their errors at T, 0.6–7.5e-7, are 0.4–5 × that per-piece tolerance.
4. **Fallback pieces.** No clean correlation (Spearman −0.61 / −0.45 with the count). Six of seven arm 4 TGV rungs are
   100% fallback and still spread 5×. N 65 (62 fallbacks) is lowest because its stops were tightest (sum 8.6e-8),
   not because of its fallbacks. The per-piece error of the order-4 member is not recorded.
5. **Plain-Picard arm 2.** Same flatness without NN2: TGV 5.7e-8 to 2.7e-7, KH 8.8e-8 to 3.3e-7. The floor belongs to
   the scheme's stop rules, not to the net.
6. **ARK3.** Clean order 3.05–3.06 against the same reference down to 5.5e-8 (TGV) and 7.2e-8 (KH) relative L2.
   The reference is not the floor.

Not separable in this job: whether the finite-difference J·f or the inexact solves shift the converged answer. Both
are on in arms 3 and 4 together, and no single-change rows were run. They cannot be the main floor, though. The error
tracks the stop sum with Spearman 0.89–0.98, and arm 2 has neither change yet is worse than arm 4 on 13 of
15 rungs, by 1.4–13×. Sibling check
floor_checks/08_noise_metric.md puts them 2–4 decades under the floor.

## Per-rung table (job 27818706; arms 1 and 2 are the reused rows of job 27728303)

Columns:
- "start-region err" is the first stored mark after the start ends (the start ends at c = 3Δt/h_RK3).
- "Σ q/(1−q)·‖D‖" is the iteration-error estimate left at acceptance, summed over all accepted pieces and accepted
  formula steps, in the scheme norm. For arms 1/2 it is a loose bound, because their pieces stop on min(1, q)‖D‖,
  not on q/(1−q)‖D‖.
- "error from fallbacks" is not recorded in the rows, so it has no column.


### TGV

| arm | N | Δt | err at T (rel L2) | err at T (scheme norm) | ref self-err at T | start-region err: first mark (c, steps after start end) | minimum over marks | fallbacks / steps | formula steps accepted: stop kinds | accepted pieces: stop kinds | max piece abs D at stop | Σ q/(1−q)·‖D‖ at acceptance, pieces + formula steps | e_prev mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 80 | 0.0102 | 1.6e-07 | 2.2e-07 | 5e-12 | 1.3e-07 (c 100, 1.0) | 3.3e-08 | 29 / 77 | floor 38, phi_first 1, theta 9 | abs 1e-7 58 | 4.1e-07 | 8.6e-06 | 1.6e-07 / 9.2e-07 |
| 1 | 65 | 0.01255 | 7.5e-07 | 5e-07 | 5e-12 | 4.6e-07 (c 400, 10.0) | 4e-07 | 62 / 62 | none | abs 1e-7 124 | 5.5e-07 | 1.9e-05 | 1.7e-06 / 4.2e-06 |
| 1 | 50 | 0.01632 | 4.1e-07 | 3.6e-07 | 5e-12 | 5.3e-07 (c 200, 2.0) | 3.6e-07 | 47 / 47 | none | abs 1e-7 121 | 5.6e-07 | 2.3e-05 | 3e-06 / 8.7e-06 |
| 1 | 40 | 0.0204 | 4.3e-07 | 3.8e-07 | 5e-12 | 4.5e-07 (c 200, 1.0) | 1.3e-07 | 37 / 37 | none | abs 1e-7 135 | 4.8e-07 | 2.3e-05 | 4.3e-06 / 1.5e-05 |
| 1 | 33 | 0.02473 | 6e-07 | 4.1e-07 | 5e-12 | 6e-07 (c 2000, 30.0) | 6e-07 | 30 / 30 | none | abs 1e-7 120 | 5.3e-07 | 1.7e-05 | 1.4e-05 / 3.6e-05 |
| 1 | 25 | 0.03264 | 3.8e-07 | 3.3e-07 | 5e-12 | 2.6e-07 (c 400, 2.0) | 2.6e-07 | 22 / 22 | none | abs 1e-7 113 | 4.9e-07 | 2.3e-05 | 3.6e-05 / 9.6e-05 |
| 1 | 20 | 0.0408 | 4.9e-07 | 3.9e-07 | 5e-12 | 9.6e-08 (c 300, 0.0) | 9.6e-08 | 17 / 17 | none | abs 1e-7 132 | 4.6e-07 | 1.8e-05 | 7.6e-05 / 0.00018 |
| 2 | 80 | 0.0102 | 1.8e-07 | 1.2e-07 | 5e-12 | 1.8e-07 (c 100, 1.0) | 4.8e-08 | 77 / 77 | none | abs 1e-7 154 | 3.6e-07 | 3.1e-05 | 2.9e-07 / 6.7e-07 |
| 2 | 65 | 0.01255 | 2.7e-07 | 1.8e-07 | 5e-12 | 7.1e-08 (c 400, 10.0) | 7.1e-08 | 62 / 62 | none | abs 1e-7 124 | 3e-07 | 3.7e-05 | 5.5e-07 / 1.9e-06 |
| 2 | 50 | 0.01632 | 1.9e-07 | 1.4e-07 | 5e-12 | 9.2e-08 (c 200, 2.0) | 3.1e-08 | 47 / 47 | none | abs 1e-7 94 | 2.3e-07 | 5.5e-05 | 1.3e-06 / 6e-06 |
| 2 | 40 | 0.0204 | 1.9e-07 | 1.3e-07 | 5e-12 | 1.4e-07 (c 200, 1.0) | 5.6e-08 | 37 / 37 | none | abs 1e-7 146 | 3.6e-07 | 3.3e-05 | 3.6e-06 / 1.5e-05 |
| 2 | 33 | 0.02473 | 1.5e-07 | 1.1e-07 | 5e-12 | 1.5e-07 (c 2000, 30.0) | 1.5e-07 | 30 / 30 | none | abs 1e-7 120 | 3.1e-07 | 3.3e-05 | 7.1e-06 / 3.3e-05 |
| 2 | 25 | 0.03264 | 2e-07 | 1.5e-07 | 5e-12 | 1.2e-07 (c 400, 2.0) | 3.2e-08 | 22 / 22 | none | abs 1e-7 88 | 2.3e-07 | 5.1e-05 | 2.4e-05 / 8.4e-05 |
| 2 | 20 | 0.0408 | 5.7e-08 | 4.4e-08 | 5e-12 | 9.6e-08 (c 300, 0.0) | 5.7e-08 | 17 / 17 | none | abs 1e-7 135 | 3.6e-07 | 3.1e-05 | 6.9e-05 / 0.00014 |
| 3 | 80 | 0.0102 | 5.2e-08 | 7.2e-08 | 5e-12 | 1.2e-07 (c 100, 1.0) | 1.2e-08 | 66 / 77 | floor 1, phi_first 2, theta 8 | floor 60, theta 72 | 4.1e-08 | 3.9e-07 | 3.4e-07 / 1.9e-06 |
| 3 | 65 | 0.01255 | 3e-08 | 4.5e-08 | 5e-12 | 1.8e-08 (c 400, 10.0) | 7e-09 | 62 / 62 | none | floor 57, theta 68 | 3.3e-08 | 1.5e-07 | 3.9e-07 / 3.1e-06 |
| 3 | 50 | 0.01632 | 4.4e-08 | 6.9e-08 | 5e-12 | 4.1e-08 (c 200, 2.0) | 9.6e-09 | 47 / 47 | none | floor 53, theta 58 | 1.8e-08 | 2.9e-07 | 1.1e-06 / 6e-06 |
| 3 | 40 | 0.0204 | 7.1e-08 | 1.1e-07 | 5e-12 | 7.6e-08 (c 200, 1.0) | 4.7e-08 | 37 / 37 | none | floor 64, theta 50 | 3.6e-07 | 5.4e-07 | 4.4e-06 / 1.6e-05 |
| 3 | 33 | 0.02473 | 5.8e-08 | 8.9e-08 | 5e-12 | 5.8e-08 (c 2000, 30.0) | 5.8e-08 | 30 / 30 | none | floor 11, theta 97 | 7.3e-07 | 2.1e-06 | 5.9e-05 / 0.00018 |
| 3 | 25 | 0.03264 | 4.3e-08 | 6.8e-08 | 5e-12 | 2e-08 (c 400, 2.0) | 9.7e-09 | 22 / 22 | none | floor 64, theta 43 | 9.7e-09 | 1.9e-07 | 2.8e-05 / 8.4e-05 |
| 3 | 20 | 0.0408 | 6.1e-08 | 9.8e-08 | 5e-12 | 1.5e-07 (c 300, 0.0) | 1.1e-08 | 17 / 17 | none | floor 83, theta 25 | 9.7e-09 | 3e-07 | 6.4e-05 / 0.00014 |
| 4 | 80 | 0.0102 | 1.1e-07 | 1.7e-07 | 5e-12 | 1.2e-07 (c 100, 1.0) | 2.3e-08 | 5 / 77 | floor 46, phi_first 10, theta 16 | floor 8, theta 2 | 1.4e-08 | 3.2e-07 | 3.3e-08 / 6.7e-07 |
| 4 | 65 | 0.01255 | 2.1e-08 | 3.5e-08 | 5e-12 | 1.8e-08 (c 400, 10.0) | 7.2e-09 | 62 / 62 | none | floor 62, theta 62 | 2e-08 | 8.6e-08 | 2.4e-07 / 3.1e-06 |
| 4 | 50 | 0.01632 | 4.4e-08 | 6.9e-08 | 5e-12 | 4.2e-08 (c 200, 2.0) | 1.1e-08 | 47 / 47 | none | floor 21, theta 73 | 2.2e-08 | 2e-07 | 7.9e-07 / 6e-06 |
| 4 | 40 | 0.0204 | 6.5e-08 | 1.1e-07 | 5e-12 | 7.4e-08 (c 200, 1.0) | 2e-08 | 37 / 37 | none | floor 4, theta 73 | 3.9e-08 | 6e-07 | 2.7e-06 / 1.5e-05 |
| 4 | 33 | 0.02473 | 1.1e-07 | 1.8e-07 | 5e-12 | 1.1e-07 (c 2000, 30.0) | 1.1e-07 | 30 / 30 | none | floor 36, theta 52 | 3.9e-08 | 6.1e-07 | 8e-06 / 3.3e-05 |
| 4 | 25 | 0.03264 | 4.4e-08 | 6.8e-08 | 5e-12 | 2e-08 (c 400, 2.0) | 1.2e-08 | 22 / 22 | none | floor 25, theta 63 | 9.6e-09 | 1.8e-07 | 2.6e-05 / 8.4e-05 |
| 4 | 20 | 0.0408 | 6.6e-08 | 1.1e-07 | 5e-12 | 1.5e-07 (c 300, 0.0) | 1.8e-08 | 17 / 17 | none | floor 2, theta 67 | 1.9e-08 | 2.9e-07 | 6.2e-05 / 0.00014 |

### KH

| arm | N | Δt | err at T (rel L2) | err at T (scheme norm) | ref self-err at T | start-region err: first mark (c, steps after start end) | minimum over marks | fallbacks / steps | formula steps accepted: stop kinds | accepted pieces: stop kinds | max piece abs D at stop | Σ q/(1−q)·‖D‖ at acceptance, pieces + formula steps | e_prev mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 0.007669 | 2.8e-07 | 7.7e-07 | 3.2e-11 | 3.1e-07 (c 100, 2.0) | 1.8e-07 | 82 / 97 | floor 1, phi_first 11, theta 3 | abs 1e-7 164 | 7.8e-07 | 2.6e-05 | 5e-07 / 4e-06 |
| 1 | 80 | 0.009586 | 1.2e-07 | 5.5e-07 | 3.2e-11 | 9.4e-08 (c 100, 1.0) | 9.4e-08 | 77 / 77 | none | abs 1e-7 157 | 1e-06 | 3.3e-05 | 1.5e-06 / 1.1e-05 |
| 1 | 65 | 0.0118 | 7.3e-08 | 6.3e-07 | 3.2e-11 | 1.3e-07 (c 400, 10.0) | 6.7e-08 | 62 / 62 | none | abs 1e-7 124 | 1.3e-06 | 3.5e-05 | 3.2e-06 / 2.9e-05 |
| 1 | 50 | 0.01534 | 2.2e-07 | 8.4e-07 | 3.2e-11 | 3.5e-07 (c 200, 2.0) | 1e-07 | 47 / 47 | none | abs 1e-7 139 | 6.8e-07 | 3.7e-05 | 1.1e-05 / 9.8e-05 |
| 1 | 40 | 0.01917 | 1.9e-07 | 5.9e-07 | 3.2e-11 | 1.2e-07 (c 200, 1.0) | 8.1e-08 | 37 / 37 | none | abs 1e-7 148 | 9.5e-07 | 3.3e-05 | 3.3e-05 / 0.00025 |
| 1 | 33 | 0.02324 | 9e-08 | 5.7e-07 | 3.2e-11 | 9e-08 (c 2000, 30.0) | 9e-08 | 30 / 30 | none | abs 1e-7 120 | 1.3e-06 | 3.2e-05 | 7.3e-05 / 0.00043 |
| 1 | 25 | 0.03068 | 2.5e-07 | 6.5e-07 | 3.2e-11 | 2.7e-07 (c 400, 2.0) | 8.3e-08 | 22 / 22 | none | abs 1e-7 135 | 6.9e-07 | 3.6e-05 | 0.00027 / 0.0011 |
| 1 | 20 | 0.03835 | 1.1e-07 | 5e-07 | 3.2e-11 | 2.2e-07 (c 300, 0.0) | 8.1e-08 | 17 / 17 | none | abs 1e-7 137 | 1e-06 | 3.4e-05 | 0.00078 / 0.0019 |
| 2 | 100 | 0.007669 | 1.6e-07 | 3.1e-07 | 3.2e-11 | 3.2e-07 (c 100, 2.0) | 1e-07 | 97 / 97 | none | abs 1e-7 194 | 7.7e-07 | 3.5e-05 | 6.6e-07 / 4e-06 |
| 2 | 80 | 0.009586 | 9.8e-08 | 4.4e-07 | 3.2e-11 | 1e-07 (c 100, 1.0) | 7.2e-08 | 77 / 77 | none | abs 1e-7 154 | 1e-06 | 5e-05 | 1.5e-06 / 1.1e-05 |
| 2 | 65 | 0.0118 | 9.1e-08 | 5.1e-07 | 3.2e-11 | 9.9e-08 (c 400, 10.0) | 8.3e-08 | 62 / 62 | none | abs 1e-7 127 | 2.5e-07 | 9e-05 | 3.2e-06 / 2.9e-05 |
| 2 | 50 | 0.01534 | 2.4e-07 | 3.4e-07 | 3.2e-11 | 4.3e-07 (c 200, 2.0) | 1.3e-07 | 47 / 47 | none | abs 1e-7 188 | 7.1e-07 | 3.3e-05 | 1.2e-05 / 9.8e-05 |
| 2 | 40 | 0.01917 | 8.8e-08 | 4.4e-07 | 3.2e-11 | 2.4e-07 (c 200, 1.0) | 7.2e-08 | 37 / 37 | none | abs 1e-7 148 | 1e-06 | 5e-05 | 3.2e-05 / 0.00025 |
| 2 | 33 | 0.02324 | 1.2e-07 | 5.3e-07 | 3.2e-11 | 1.2e-07 (c 2000, 30.0) | 1.2e-07 | 30 / 30 | none | abs 1e-7 122 | 2.2e-07 | 8e-05 | 7.3e-05 / 0.00043 |
| 2 | 25 | 0.03068 | 3.3e-07 | 3.8e-07 | 3.2e-11 | 3.2e-07 (c 400, 2.0) | 1.1e-07 | 22 / 22 | none | abs 1e-7 176 | 7.2e-07 | 3.2e-05 | 0.00027 / 0.0011 |
| 2 | 20 | 0.03835 | 1.3e-07 | 4.6e-07 | 3.2e-11 | 2.2e-07 (c 300, 0.0) | 9.8e-08 | 17 / 17 | none | abs 1e-7 136 | 1e-06 | 4.6e-05 | 0.00078 / 0.0019 |
| 3 | 100 | 0.007669 | 2.4e-08 | 2.5e-07 | 3.2e-11 | 9.3e-08 (c 100, 2.0) | 1.8e-08 | 95 / 97 | phi_first 1, theta 1 | floor 46, theta 144 | 5.1e-08 | 2.1e-07 | 4.5e-07 / 4e-06 |
| 3 | 80 | 0.009586 | 3.9e-08 | 4.3e-07 | 3.2e-11 | 9.4e-08 (c 100, 1.0) | 3.2e-08 | 77 / 77 | none | floor 1, theta 153 | 4.9e-08 | 4.1e-07 | 1.3e-06 / 1.1e-05 |
| 3 | 65 | 0.0118 | 6.3e-08 | 5.8e-07 | 3.2e-11 | 8e-08 (c 400, 10.0) | 5.5e-08 | 62 / 62 | none | theta 125 | 1.1e-07 | 8.8e-07 | 2.8e-06 / 2.9e-05 |
| 3 | 50 | 0.01534 | 9.8e-08 | 6.8e-07 | 3.2e-11 | 3.5e-07 (c 200, 2.0) | 8e-08 | 47 / 47 | none | floor 46, theta 90 | 2.7e-07 | 3.2e-06 | 1.6e-05 / 9.8e-05 |
| 3 | 40 | 0.01917 | 4e-08 | 4.3e-07 | 3.2e-11 | 1.1e-07 (c 200, 1.0) | 3.5e-08 | 37 / 37 | none | floor 5, theta 144 | 5e-08 | 4.8e-07 | 4.9e-05 / 0.00025 |
| 3 | 33 | 0.02324 | 6.4e-08 | 5.1e-07 | 3.2e-11 | 6.4e-08 (c 2000, 30.0) | 6.4e-08 | 30 / 30 | none | floor 1, theta 120 | 1.3e-07 | 8.5e-07 | 0.00012 / 0.00043 |
| 3 | 25 | 0.03068 | 8.9e-08 | 4.8e-07 | 3.2e-11 | 2.3e-07 (c 400, 2.0) | 6.3e-08 | 22 / 22 | none | floor 38, theta 98 | 1.3e-07 | 1.2e-06 | 0.00041 / 0.0011 |
| 3 | 20 | 0.03835 | 4e-08 | 4.3e-07 | 3.2e-11 | 1.2e-07 (c 300, 0.0) | 3.5e-08 | 17 / 17 | none | theta 136 | 1e-08 | 2.5e-07 | 0.00093 / 0.0019 |
| 4 | 100 | 0.007669 | 2.7e-08 | 2.8e-07 | 3.2e-11 | 9.3e-08 (c 100, 2.0) | 2.4e-08 | 91 / 97 | phi_first 6 | floor 51, theta 131 | 4.9e-08 | 3.7e-07 | 4.5e-07 / 4e-06 |
| 4 | 80 | 0.009586 | 3.9e-08 | 4.3e-07 | 3.2e-11 | 8.8e-08 (c 100, 1.0) | 3.2e-08 | 77 / 77 | none | floor 3, theta 151 | 1.2e-07 | 3.9e-07 | 1.2e-06 / 1.1e-05 |
| 4 | 65 | 0.0118 | 6.2e-08 | 5.8e-07 | 3.2e-11 | 8.4e-08 (c 400, 10.0) | 5.5e-08 | 62 / 62 | none | theta 124 | 2.4e-07 | 8.5e-07 | 2.8e-06 / 2.9e-05 |
| 4 | 50 | 0.01534 | 8.7e-08 | 6.8e-07 | 3.2e-11 | 2.9e-07 (c 200, 2.0) | 6.7e-08 | 47 / 47 | none | floor 40, theta 107 | 2.3e-07 | 2.2e-06 | 1.8e-05 / 9.8e-05 |
| 4 | 40 | 0.01917 | 6e-07 | 1.6e-06 | 3.2e-11 | 1.2e-07 (c 200, 1.0) | 6.9e-08 | 37 / 37 | none | floor 5, theta 135 | 7.7e-06 | 1.4e-05 | 0.00033 / 0.0013 |
| 4 | 33 | 0.02324 | 6.5e-08 | 5.1e-07 | 3.2e-11 | 6.5e-08 (c 2000, 30.0) | 6.5e-08 | 30 / 30 | none | floor 2, theta 118 | 1.4e-07 | 7.5e-07 | 0.00011 / 0.00043 |
| 4 | 25 | 0.03068 | 8.1e-08 | 4.4e-07 | 3.2e-11 | 2.3e-07 (c 400, 2.0) | 6.4e-08 | 22 / 22 | none | floor 35, theta 102 | 1.3e-07 | 1.4e-06 | 0.00042 / 0.0011 |
| 4 | 20 | 0.03835 | 4.1e-08 | 4.3e-07 | 3.2e-11 | 1.2e-07 (c 300, 0.0) | 3.7e-08 | 17 / 17 | none | theta 135 | 7.6e-08 | 4.2e-07 | 0.00093 / 0.0019 |

## What run would demonstrate order 5

Two conditions must hold at once. The kept steps must be the order-5 formula, not order-4 fallbacks. And every floor
that is not truncation must sit well below the truncation error.

1. **Tighten the floors.** Three changes:
   - Start ramp: stop 1e-7 (1 + ‖u‖) → 1e-12 (1 + ‖u‖). Or use the "exact" history start (u at t₀ + Δt and t₀ + 2Δt
     taken from the reference), which rhem3.py offers for identity tests (docstring line 32). That removes the start
     error completely.
   - Formula steps and pieces: a fixed absolute stop 1e-12 (1 + ‖u‖) in place of θ·e_prev, θ·e_piece and the 1e-9
     floor.
   - Exact J·f, inexact solves off, solve tolerance 1e-12 (the reference's level, 5e-12 / 3e-11).

   Per the doctrine this is a declared bundle. Its purpose is a numerics check, not a new arm. Single-change ablations
   come after, to price each floor.
2. **Ladder where the formula is accepted.** TGV N = 80, 100, 130, 160, 200 (Δt/h_RK3 = 25 down to 10). At N 80,
   arm 4 already keeps 72 of 77 formula steps with e_prev mean 3.3e-8. The error at T there is ≤ 1.05e-7, which bounds
   the truncation part. Order 5 then predicts ≲ 1e-7·(80/200)⁵ ≈ 1e-9 at N 200. That is still 3 decades above a 1e-12
   stop and the 5e-12 reference, so the slope can be fitted over about 2 decades.
   - Record per run: the share of formula steps (it must be ≈ 100%) and the error at every mark.
   - A matching KH ladder needs N ≥ 100; N 100 was the only KH rung with accepted formula steps.
3. **Optional second ladder: the fallback member's order 4.** Force fallback on every step at N = 20–65 with the same
   tight stops. Expected slope 4; today it is hidden under the 2e-8–1e-7 floor.

The cheapest single falsification of this diagnosis is a rerun of arm 4 TGV at N 65 and N 33 (the lowest and highest
stop-error rungs) with only the piece and formula stops tightened to 1e-12. If the stop error is the floor, both errors
fall well below today's 1.1e-7 and 2.1e-8, down to truncation plus the start remnant, and N 33 ends above N 65 (the
truncation ordering comes back). If they stay near 1.1e-7 and 2.1e-8, this diagnosis is wrong.

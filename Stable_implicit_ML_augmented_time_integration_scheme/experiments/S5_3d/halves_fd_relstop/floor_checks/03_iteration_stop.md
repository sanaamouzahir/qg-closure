# Floor check 03: the iteration stop (3 Nov 2026)

Verdict: **RULED OUT as the common floor.** One exception: the fallback-piece stop sets the error in one run (arm 4, KH, N = 40), with error 1.55e-6, about 3.6× its neighbours.

Data: job 27818706, `run_hfr/json/halves_fullT_vs_ark3_3d/runs/<arm>/*.json`, all 4 arms × 2 cases × all N (60 runs). Arms 1 and 2 are reused rows from job 27728303, so the old job is covered too.
Code: commit 3160b723, `integrators/scheme/rhem3.py`.
Norm: everything below is in the scheme norm p.norm, the field-weighted norm with fixed weights. That is the same norm as `err_T_scheme_norm`, and |u| ≈ 0.64, so 1 + |u| ≈ 1.64 in both cases.

## 1. What the code leaves per accepted step

- Full formula step (`_passes_g7`). The iterate update is u ← u + D_k. The step stops when F(q)·|D_k| ≤ θ·e_prev, with F(q) = q/(1−q), q = min(0.98, |D_k|/|D_{k−1}|), and θ = 0.1 (rhem3.py:2240, fac_g7 at 503). It also stops on the floor |D_k| ≤ newton_tol·(1 + |u_start|) = 1e-9·1.64 = 1.64e-9 (rhem3.py:2102, 2228). The Φ-first variant accepts u_k + d_k when F(q)·|d_k| ≤ θ·e_prev (rhem3.py:2171).
- What a step leaves unconverged, from the a-posteriori contraction bound: |u − u*| ≲ F(q)·|D_last|. This is the logged `bound` of the final pass.
  - A θ stop leaves at most 0.1·e_prev.
  - A floor stop tests |D| alone, not F(q)·|D|. It can leave up to 49 × 1.64e-9 = 8e-8, unrelated to e_prev.
- e_prev = the exact embedded estimate e_est of the previous accepted step (rhem3.py:1908, 1949). On a first step it is the estimate at the predictor (rhem3.py:1840).
- Fallback pieces (`_onestep_1d` loop, rhem3.py:1283–1351):
  - Arms 1 and 2 (piece_stop 'abs'): min(1, rate)·|du| ≤ START_TOL_1D·(1 + |u|) = 1e-7 × 1.64 = 1.64e-7 (rhem3.py:276, 1346).
  - Arms 3 and 4 (piece_stop 'relative'): F(q)·|D| ≤ 0.1·e_piece, with e_piece = e_ref·(h/dt_ref)^5, or the floor |D| ≤ 1e-9·(1 + |u|) (rhem3.py:241, 493–500, 1289).
  - The start ramp always uses the 1.64e-7 absolute stop, in every arm (rhem3.py:1283 comment).
- Accumulation model: the leftovers are added to the state and carried forward by the stable step map. The worst case is the linear sum Σ F(q)·|D_last| over every step and piece to T.

## 2. Full table (each run; the leftover is the a-posteriori bound F(q)·|D_last|)

| arm | case | N | full steps / fallback steps | full-step stops θ / floor / Φ-first | e_prev median [min, max] | θ·e_prev median | full-step leftover median / max | floor-stop leftover ÷ θ·e_prev median / max | Σ leftover to T (all steps) | error after first logged step | error at T | error at T ÷ Σ | error at T ÷ last-step leftover |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | KHr | 20 | 0 / 17 | none | – | – | – | – | 3.42e-05 | 3.85e-07 | 4.99e-07 | 0.015 | 0.22 |
| 1 | KHr | 25 | 0 / 22 | none | – | – | – | – | 3.58e-05 | 4.31e-07 | 6.49e-07 | 0.018 | 0.38 |
| 1 | KHr | 33 | 0 / 30 | none | – | – | – | – | 3.22e-05 | 5.68e-07 | 5.68e-07 | 0.018 | 0.67 |
| 1 | KHr | 40 | 0 / 37 | none | – | – | – | – | 3.29e-05 | 2.95e-07 | 5.93e-07 | 0.018 | 0.86 |
| 1 | KHr | 50 | 0 / 47 | none | – | – | – | – | 3.73e-05 | 6.06e-07 | 8.43e-07 | 0.023 | 1.10 |
| 1 | KHr | 65 | 0 / 62 | none | – | – | – | – | 3.48e-05 | 3.57e-07 | 6.27e-07 | 0.018 | 1.52 |
| 1 | KHr | 80 | 0 / 77 | none | – | – | – | – | 3.32e-05 | 2.48e-07 | 5.48e-07 | 0.017 | 1.82 |
| 1 | KHr | 100 | 15 / 82 | 3 / 1 / 11 | 1.25e-07 [5.09e-08, 1.09e-06] | 1.25e-08 | 1.10e-08 / 1.05e-07 | 1.6 / 1.6 | 2.58e-05 | 5.30e-07 | 7.74e-07 | 0.030 | 60.14 |
| 1 | TGVL | 20 | 0 / 17 | none | – | – | – | – | 1.82e-05 | 7.92e-08 | 3.93e-07 | 0.022 | 0.27 |
| 1 | TGVL | 25 | 0 / 22 | none | – | – | – | – | 2.31e-05 | 2.40e-07 | 3.32e-07 | 0.014 | 0.24 |
| 1 | TGVL | 33 | 0 / 30 | none | – | – | – | – | 1.72e-05 | 4.06e-07 | 4.06e-07 | 0.024 | 0.64 |
| 1 | TGVL | 40 | 0 / 37 | none | – | – | – | – | 2.33e-05 | 2.98e-07 | 3.76e-07 | 0.016 | 0.49 |
| 1 | TGVL | 50 | 0 / 47 | none | – | – | – | – | 2.34e-05 | 3.51e-07 | 3.64e-07 | 0.016 | 0.68 |
| 1 | TGVL | 65 | 0 / 62 | none | – | – | – | – | 1.85e-05 | 3.22e-07 | 4.97e-07 | 0.027 | 1.09 |
| 1 | TGVL | 80 | 48 / 29 | 9 / 38 / 1 | 1.35e-08 [4.21e-09, 6.67e-07] | 1.35e-09 | 2.69e-09 / 6.38e-08 | 2.1 / 6.8 | 8.64e-06 | 1.66e-07 | 2.18e-07 | 0.025 | 33.63 |
| 2 | KHr | 20 | 0 / 17 | none | – | – | – | – | 4.61e-05 | 3.85e-07 | 4.57e-07 | 0.010 | 0.17 |
| 2 | KHr | 25 | 0 / 22 | none | – | – | – | – | 3.22e-05 | 4.30e-07 | 3.77e-07 | 0.012 | 0.25 |
| 2 | KHr | 33 | 0 / 30 | none | – | – | – | – | 7.99e-05 | 5.25e-07 | 5.25e-07 | 0.007 | 0.21 |
| 2 | KHr | 40 | 0 / 37 | none | – | – | – | – | 4.97e-05 | 4.14e-07 | 4.40e-07 | 0.009 | 0.30 |
| 2 | KHr | 50 | 0 / 47 | none | – | – | – | – | 3.32e-05 | 7.09e-07 | 3.41e-07 | 0.010 | 0.67 |
| 2 | KHr | 65 | 0 / 62 | none | – | – | – | – | 8.99e-05 | 2.90e-07 | 5.14e-07 | 0.006 | 0.41 |
| 2 | KHr | 80 | 0 / 77 | none | – | – | – | – | 5.02e-05 | 2.18e-07 | 4.45e-07 | 0.009 | 0.66 |
| 2 | KHr | 100 | 0 / 97 | none | – | – | – | – | 3.48e-05 | 5.40e-07 | 3.10e-07 | 0.009 | 0.84 |
| 2 | TGVL | 20 | 0 / 17 | none | – | – | – | – | 3.09e-05 | 7.92e-08 | 4.45e-08 | 0.001 | 0.03 |
| 2 | TGVL | 25 | 0 / 22 | none | – | – | – | – | 5.14e-05 | 9.27e-08 | 1.47e-07 | 0.003 | 0.06 |
| 2 | TGVL | 33 | 0 / 30 | none | – | – | – | – | 3.26e-05 | 1.07e-07 | 1.07e-07 | 0.003 | 0.10 |
| 2 | TGVL | 40 | 0 / 37 | none | – | – | – | – | 3.35e-05 | 1.21e-07 | 1.29e-07 | 0.004 | 0.15 |
| 2 | TGVL | 50 | 0 / 47 | none | – | – | – | – | 5.52e-05 | 1.04e-07 | 1.44e-07 | 0.003 | 0.12 |
| 2 | TGVL | 65 | 0 / 62 | none | – | – | – | – | 3.68e-05 | 5.57e-08 | 1.83e-07 | 0.005 | 0.25 |
| 2 | TGVL | 80 | 0 / 77 | none | – | – | – | – | 3.11e-05 | 1.81e-07 | 1.23e-07 | 0.004 | 0.38 |
| 3 | KHr | 20 | 0 / 17 | none | – | – | – | – | 2.50e-07 | 2.65e-07 | 4.28e-07 | 1.708 | 59.02 |
| 3 | KHr | 25 | 0 / 22 | none | – | – | – | – | 1.23e-06 | 3.97e-07 | 4.77e-07 | 0.388 | 16.16 |
| 3 | KHr | 33 | 0 / 30 | none | – | – | – | – | 8.49e-07 | 5.09e-07 | 5.09e-07 | 0.599 | 115.83 |
| 3 | KHr | 40 | 0 / 37 | none | – | – | – | – | 4.78e-07 | 2.69e-07 | 4.27e-07 | 0.892 | 346.79 |
| 3 | KHr | 50 | 0 / 47 | none | – | – | – | – | 3.15e-06 | 6.04e-07 | 6.76e-07 | 0.215 | 116.19 |
| 3 | KHr | 65 | 0 / 62 | none | – | – | – | – | 8.81e-07 | 2.99e-07 | 5.78e-07 | 0.656 | 398.82 |
| 3 | KHr | 80 | 0 / 77 | none | – | – | – | – | 4.15e-07 | 2.20e-07 | 4.28e-07 | 1.032 | 647.42 |
| 3 | KHr | 100 | 2 / 95 | 1 / 0 / 1 | 1.24e-07 [1.21e-07, 1.28e-07] | 1.24e-08 | 1.16e-08 / 1.23e-08 | – | 2.15e-07 | 1.81e-07 | 2.48e-07 | 1.154 | 22.96 |
| 3 | TGVL | 20 | 0 / 17 | none | – | – | – | – | 2.96e-07 | 1.15e-07 | 9.79e-08 | 0.331 | 6.08 |
| 3 | TGVL | 25 | 0 / 22 | none | – | – | – | – | 1.91e-07 | 2.57e-08 | 6.80e-08 | 0.356 | 14.24 |
| 3 | TGVL | 33 | 0 / 30 | none | – | – | – | – | 2.10e-06 | 8.86e-08 | 8.86e-08 | 0.042 | 41.85 |
| 3 | TGVL | 40 | 0 / 37 | none | – | – | – | – | 5.44e-07 | 9.35e-08 | 1.12e-07 | 0.205 | 9.27 |
| 3 | TGVL | 50 | 0 / 47 | none | – | – | – | – | 2.89e-07 | 5.01e-08 | 6.89e-08 | 0.238 | 14.54 |
| 3 | TGVL | 65 | 0 / 62 | none | – | – | – | – | 1.51e-07 | 2.22e-08 | 4.45e-08 | 0.294 | 36.79 |
| 3 | TGVL | 80 | 11 / 66 | 8 / 1 / 2 | 1.58e-07 [1.41e-08, 6.67e-07] | 1.58e-08 | 1.25e-08 / 5.78e-08 | 2.0 / 2.0 | 3.86e-07 | 1.67e-07 | 7.16e-08 | 0.186 | 24.24 |
| 4 | KHr | 20 | 0 / 17 | none | – | – | – | – | 4.20e-07 | 2.65e-07 | 4.28e-07 | 1.018 | 62.07 |
| 4 | KHr | 25 | 0 / 22 | none | – | – | – | – | 1.40e-06 | 3.64e-07 | 4.42e-07 | 0.316 | 23.58 |
| 4 | KHr | 33 | 0 / 30 | none | – | – | – | – | 7.51e-07 | 5.09e-07 | 5.09e-07 | 0.678 | 87.39 |
| 4 | KHr | 40 | 0 / 37 | none | – | – | – | – | 1.35e-05 | 2.70e-07 | 1.55e-06 | 0.115 | 1268.39 |
| 4 | KHr | 50 | 0 / 47 | none | – | – | – | – | 2.24e-06 | 4.92e-07 | 6.77e-07 | 0.302 | 193.92 |
| 4 | KHr | 65 | 0 / 62 | none | – | – | – | – | 8.46e-07 | 3.03e-07 | 5.85e-07 | 0.691 | 581.98 |
| 4 | KHr | 80 | 0 / 77 | none | – | – | – | – | 3.87e-07 | 2.22e-07 | 4.29e-07 | 1.109 | 624.89 |
| 4 | KHr | 100 | 6 / 91 | 0 / 0 / 6 | 2.55e-07 [8.76e-08, 1.10e-06] | 2.55e-08 | 2.33e-08 / 9.12e-08 | – | 3.69e-07 | 1.81e-07 | 2.80e-07 | 0.759 | 419.13 |
| 4 | TGVL | 20 | 0 / 17 | none | – | – | – | – | 2.87e-07 | 1.15e-07 | 1.07e-07 | 0.373 | 7.18 |
| 4 | TGVL | 25 | 0 / 22 | none | – | – | – | – | 1.77e-07 | 2.59e-08 | 6.85e-08 | 0.387 | 17.47 |
| 4 | TGVL | 33 | 0 / 30 | none | – | – | – | – | 6.11e-07 | 1.81e-07 | 1.81e-07 | 0.297 | 6.49 |
| 4 | TGVL | 40 | 0 / 37 | none | – | – | – | – | 6.02e-07 | 9.07e-08 | 1.06e-07 | 0.176 | 5.83 |
| 4 | TGVL | 50 | 0 / 47 | none | – | – | – | – | 2.02e-07 | 5.08e-08 | 6.86e-08 | 0.339 | 12.50 |
| 4 | TGVL | 65 | 0 / 62 | none | – | – | – | – | 8.55e-08 | 2.19e-08 | 3.49e-08 | 0.408 | 21.02 |
| 4 | TGVL | 80 | 72 / 5 | 16 / 46 / 10 | 1.93e-08 [4.20e-09, 6.67e-07] | 1.93e-09 | 3.13e-09 / 5.59e-08 | 2.2 / 8.6 | 3.19e-07 | 1.64e-07 | 1.70e-07 | 0.531 | 29.91 |

Column notes:
- "Error after first logged step": at N = 33 the first logged checkpoint is T itself.
- At N = 20 the checkpoints do not land exactly on step ends (gap 0.04 in time). Only err_T is used there.

## 3. Findings

1. **At N ≤ 65 there is no accepted full step at all.** In all 4 arms, every macro step is a sub-step fallback. For arm 4 on TGV that is 17, 22, 30, 37, 47, 62 of 17, 22, 30, 37, 47, 62 steps. So the θ·e_prev full-step stop cannot set the error on those rungs. Full steps exist only at N = 80 for TGV (arms 1, 3, 4) and at N = 100 for KH (arms 1, 3, 4).
2. **Full-step stops where they exist** (arm 4, TGV, N = 80, 72 full steps):
   - Stop kinds: θ 16, floor 46, Φ-first 10.
   - e_prev: median 1.93e-8, range [4.2e-9, 6.7e-7]. So θ·e_prev has median 1.9e-9, which is the same size as the 1.64e-9 floor. The floor binds on about 2/3 of the steps.
   - On floor stops the leftover is a median 2.2× θ·e_prev, at most 8.6×. Arm 1 at N = 80 gives 2.1 / 6.8.
   - The leftover per full step is a median 3.1e-9, at most 5.6e-8. That is still below e_prev itself: the ratio of the medians is about 6.
   - The leftover of the last step is 30× below err_T (1.70e-7), and the sum to T (3.2e-7) is the same order as err_T. The sum is only a bound, though; see 3.
3. **The leftover bound is loose, and leftovers do not add up.**
   - Arms 1 and 2 (absolute piece stop at 1.64e-7) leave 3e-7 to 3e-6 per step. The sum to T is 2e-5 to 9e-5.
   - Yet err_T is 4.5e-8 to 8.4e-7. That is 0.3–4 % of the sum, and often below the last step's own bound (per-run median ratio 0.05–3).
   - So F(q)·|D| overstates the real leftover, or the leftovers are damped by the following steps, or both.
4. **Natural ablation: 100× less leftover gives at most about 2× less error.**
   - Arms 3 and 4 (relative piece stop, floor 1.64e-9) cut the per-step leftover by about 100× against arms 1 and 2. On KH: median 2e-9 to 6e-8 against 3e-7 to 3e-6.
   - KH err_T barely moves:

     | N | arm 2 | arm 3 | arm 4 |
     |---|---|---|---|
     | 20 | 4.57e-7 | 4.28e-7 | 4.28e-7 |
     | 25 | 3.77e-7 | 4.77e-7 | 4.42e-7 |
     | 50 | 3.41e-7 | 6.76e-7 | 6.77e-7 |
     | 80 | 4.45e-7 | 4.28e-7 | 4.29e-7 |
     | 100 | 3.10e-7 | 2.48e-7 | 2.80e-7 |

   - TGV, arm 2 against arm 4: the ratio is 0.4–5.2×, with no consistent sign (arm 2 is higher at N = 25, 40, 50, 65; arm 4 is higher at N = 20, 33, 80). For example, N = 65 gives 1.83e-7 against 3.49e-8, and N = 33 gives 1.07e-7 against 1.81e-7.
   - TGV, arm 1 against arm 3 drops 3–11×. That change is bundled: J·f by finite difference, the predictor, inexact solves and the piece stop all changed together. It is not attributable to the stop alone.
   - A floor set by the stop would have to fall about 100× with the leftover. It does not.
5. **Is e_prev near a floor?** No. The estimate that the piece thresholds use (e_ref) scales with Δt:
   - KH, arm 3: 6.2e-4 at N = 20, falling to 3.0e-7 at N = 100. That is roughly Δt^4.7.
   - TGV, arm 4: 5.9e-5 at N = 20, falling to 1.2e-8 at N = 80.
   - e_ref is 10²–10³ × err_T, so it is not the error that is actually committed. Most e_ref values are 'attempt_first_estimate' or 'carried'. Both come from a rejected attempt's predictor.
   - θ·e_prev is tiny only at the small end of the TGV N = 80 range: 4.2e-10, below the 1.64e-9 floor. There the floor takes over, as in 2.
6. **The exception: arm 4, KH, N = 40.** err_T is 1.55e-6, against 4.27e-7 for arm 3 at the same N.
   - At steps 8–21, the rejected attempts' first estimates are e_ref = 2.3e-4 to 1.25e-3. Arm 3 has 1.7e-5 to 4.4e-5 at the same steps, so arm 4's are 5–60× larger.
   - The θ threshold of the h/2 pieces is therefore 7.1e-7 to 3.9e-6.
   - The accepted h/2 pieces stop with F(q)·|D| from 3.4e-7 to 2.2e-6.
   - At exactly those steps the error jumps: 2.2e-7 at step 8, then 1.56e-6 at step 10, and 4.15e-6 at step 20. It then settles at 1.6e-6 to T, while the later leftovers are about 1e-9.
   - Caveat: in arm 4 the h/2 pieces are accepted where arm 3 falls to h/4. So the extra truncation of the h/2 pieces is confounded with the looser stop. The stored rows cannot separate the two.
   - In either case the cause is an inflated, carried e_ref driving the relative piece rule. It is not the full-step θ rule.

## 4. Key question: local truncation error against accumulated stop error

- Accepted full steps, at the only rungs where they exist: the stop leftover per step is a median 3e-9. The step's own embedded estimate is a median 1.75e-8 (arm 4, TGV, N = 80). So the truncation estimate per step is about 6× larger than the stop leftover. The θ rule keeps the leftover ≤ 0.1·e_prev, except on floor stops, where it is ≤ 0.86·e_prev at worst.
- Summed to T: Σ e_est = 1.9e-6 and Σ leftover ≤ 3.2e-7, against err_T = 1.7e-7. Neither sum is realised linearly.
- At these Δt the stop error is not larger than the truncation error per step, by the scheme's own estimate. The flat floor of 1e-7 to 6e-7 is set elsewhere.
- Lead for another check (not proven here): the error after the start ramp plus one step is already 1.6e-7 to 1.8e-7 at TGV N = 80, and 1.8e-7 to 2.5e-7 at KH N = 80/100, in every arm. The ramp uses the absolute 1.64e-7 stop in all arms (rhem3.py:1283, 1346). See 02_start.md.

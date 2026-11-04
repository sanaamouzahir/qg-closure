# R4: keeping the order-5 full step at larger Δt instead of falling back (lever 2), 4 Nov 2026

Read-only research. No code changed, no job run. Spec: `spec/BEAT_ARK3_NIGHT_20261104_spec.md` v1, lever 2.

Sources:
- rhem3 at afd2d2dc: `git show afd2d2dc:./integrators/scheme/rhem3.py`. The g7 loop `_passes_g7` is at :2195. The rate test `_g7_rate` is at :2171. The attempt sequence `_solve_g7` is at :2108. The first-step branch is at :1940–1961, and the fallback that resets the estimate is in `_step_1d`.
- Anderson: rhem3 at 203d8e32 (`_aa_corr` :1794; Anderson in `_passes_g7` :1932–2075).
- Stored passes: `halves_fd_relstop/run_hfr/csv/hfa_passes.csv` (77 727 rows), `hfa_runs.csv`, `hfa_steps.csv`.
- Anderson and retrain costing: `nn2_retrain_3d/run_20261101/` (RESULTS_NOTE_retrain_20261103.md, cost_halves csv, and the item json of Anderson).
- Newton and the old Newton–Krylov runs: `cost_like_1d/run_highq/EXPLAIN_newton_old_vs_new_20261101.md` and `RESULTS_NOTE_highq_20261101.md`.
- Error floor: `halves_fd_relstop/DIAG_error_floor_20261103.md`. E⁻¹ split: `halves_fullT_vs_ark3/run_hfa/md/EINV_BREAKDOWN_20261103.md`.

Arm names used below (window 2000·h_RK3, 64³):
- **plain** = Picard, no net, halves fallback.
- **NN2** = Picard + the in-loop net 66884ca4, halves fallback.
- **best** = Picard + the retrained net 14ac168d + all changes of job 27818706: finite-difference J·f, relative piece stop, quintic predictor, inexact solves, and skipping the attempt after a fallback.

Population: every q statistic below is over the full-Δt main attempts of one (case, arm, N) run. Retries are excluded, and so are the steps whose attempt was skipped. q is the pass secant ‖D_k‖/‖D_(k−1)‖ that the scheme tested. Nothing is pooled across cells.

## 0. Verdict in six lines

1. Below Δt/h_RK3 ≈ 50, keeping the full step loses accuracy. At larger Δt the root of the order-5 step is 1.4–15× less accurate per step than the two halves it would replace (§3). So lever 2 cannot buy an equal-error win in any cell where halves are already cheap.
2. A win is arithmetically possible in one place only: Δt/h_RK3 = 80–100 (N = 20–25, acoustic CFL 3–5). There ARK3 is stability-pinned at its cheapest completed run. It needs every full step to converge in ≲ 5–9 passes. Projected ratio vs ARK3: 0.55–0.82 (KH) and 0.68–1.05 (TGV) (§4). There q is 2.0–4.6 per pass, and no accelerator in the record reaches that.
3. Anderson (depth 3) is evidenced only up to q_max ≈ 1.2, in 7–22 passes. Newton–Krylov converges at every tested Δt, but it costs 20–250 pass-equivalents per step, 4–26× a halves step. A net that halves q leaves q = 1.0–2.3 at N = 20–25, which still diverges.
4. Anderson's 19× error is a false stop. Its stop and rate tests use the accelerated update D_k, not the residual d_k = Φ(u_k) − u_k. On TGV at Δt 2.04e-2, step 4 stopped after 3 passes with ‖d‖ = 1.16e-5 = 3.9 × ‖D‖, while the plain map diverged (q_Φ = 2.56). The step error was 6.8e-6, against 1.0e-7 for plain halves and 4.6e-7 for the exact root. Fix: test the residual (§5).
5. The best lever-2 arm by expected gain does not keep more full steps. It is an **early abort**: give up a doomed attempt once its residual stalls. Rejected attempts burn 29 % of the step cost at KH N 100 and 38 % at TGV N 65. Projected ratio vs ARK3: TGV N 65 2.16 → ≈ 1.3, KH N 100 2.54 → ≈ 1.8 (§6).
6. The trap behind 100 % fallback: after any fallback the next step is a "first step". It gets one attempt with no slow-pass allowance and no retry, so every step after a fallback is a first step. The rule matters little, though, because the rejecting q is above 1 in ≥ 95 % of attempts (§1).

## 1. The rhem3 rules at afd2d2dc that decide a fallback

- Per pass k: d_k = Φ(u_k) − u_k. With the net, D_k = d_k + c_k; without it, D_k = d_k. The rate is ‖D_k‖/‖D_(k−1)‖.
  - rate > 1: reject at once (rule 6).
  - 0.98 < rate ≤ 1: a slow pass. `max_slow` = 3, so the 4th slow pass rejects (rule 2).
  - The 60-pass cap rejects (7a).
- Stop when F(q_D)·‖D_k‖ ≤ θ·e_prev, with F = q/(1−q), q_D = min(0.98, rate) and θ = 0.1. Or stop at the floor ‖D_k‖ ≤ 1e-9(1 + ‖u_P‖). Both tests use **D_k**, the applied update (:2329–2362).
- A rejected attempt retries once from u_Q or u_H. If the retry is rejected too, the step falls back to halves (Δt/2 + Δt/2, nested down to Δt/16).
- **After a fallback, the next step's state has e_prev = None** (`_step_1d`, S2 "e_prev": None). That step therefore runs as a first step (`first_est = True`, :1956):
  - one attempt from u_P, with the rate fallback ON;
  - at any pass, rate > max(0.98, 2·crate_p) → `_PredFallback`, and any reject → StepFail → fallback (:2118–2131);
  - no slow passes, no u_Q/u_H retry, and one extra E⁻¹ action for the estimate at the predictor (est_first).
- So once a run falls back, every later attempt is a first step until one converges. This is the "100 % fallback" regime. `skip_after_fallback` = on (best arm) then skips most of those attempts at N ≤ 50.

## 2. From the stored passes: where q exceeds 0.98, by how much, how often

How to read the table:
- "q_rej" = the largest tested q in a rejected main attempt; it is the q that rejected it.
- Bins count rejected attempts.
- "acc" = main attempts that converged.
- Δt/h_RK3 = 2000/N. CFL = the run's maximum acoustic CFL.
- Almost every rejection at N ≤ 50 happens at pass 1, which makes the attempts 2.0–2.3 passes long.

### Kelvin–Helmholtz 64³

| N | Δt | Δt/h_RK3 | CFL | plain: attempts / acc, q_rej median [min–max] | NN2: q_rej median | best: attempts / acc, q_rej median | plain bins (0.98–1] / (1–1.1] / (1.1–1.3] / (1.3–2] / >2 |
|---|---|---|---|---|---|---|---|
| 20 | 0.03835 | 100 | 5.15 | 17 / 0, 2.49 [1.45–3.13] | 2.18 | 5 / 0, 2.01 | 0 / 0 / 0 / 1 / 16 |
| 25 | 0.03068 | 80 | 4.12 | 22 / 0, 2.24 [1.47–4.41] | 2.13 | 6 / 0, 2.82 | 0 / 0 / 0 / 9 / 13 |
| 33 | 0.02324 | 60.6 | 3.12 | 30 / 0, 1.66 [1.11–2.51] | 2.18 | 8 / 0, 2.01 | 0 / 0 / 4 / 20 / 6 |
| 40 | 0.01917 | 50 | 2.57 | 37 / 0, 1.88 [1.16–3.56] | 1.55 | 10 / 0, 2.18 | 0 / 0 / 3 / 22 / 12 |
| 50 | 0.01534 | 40 | 2.06 | 47 / 0, 1.90 [1.09–2.89] | 1.34 | 14 / 0, 1.46 | 0 / 1 / 2 / 24 / 20 |
| 65 | 0.01180 | 30.8 | 1.58 | 62 / 0, 1.27 [1.01–1.76] | 1.27 | 59 / 0, 1.18 | 0 / 7 / 28 / 27 / 0 |
| 80 | 0.00959 | 25 | 1.29 | 77 / 0, 1.40 [1.01–1.75] | 1.21 | 77 / 0, 1.12 | 0 / 11 / 17 / 49 / 0 |
| 100 | 0.00767 | 20 | 1.03 | 97 / 0, 1.21 [1.00–1.33] | 1.06 | 97 / 6, 1.05 | 0 / 24 / 63 / 10 / 0 |

### Taylor–Green 64³

| N | Δt | Δt/h_RK3 | CFL | plain: attempts / acc, q_rej median [min–max] | NN2: q_rej median | best: attempts / acc, q_rej median | plain bins (0.98–1] / (1–1.1] / (1.1–1.3] / (1.3–2] / >2 |
|---|---|---|---|---|---|---|---|
| 20 | 0.04080 | 100 | 3.62 | 17 / 0, 4.65 [3.12–6.55] | 2.54 | 5 / 0, 3.02 | 0 / 0 / 0 / 0 / 17 |
| 25 | 0.03264 | 80 | 2.90 | 22 / 0, 3.27 [2.41–4.98] | 2.19 | 6 / 0, 2.32 | 0 / 0 / 0 / 0 / 22 |
| 33 | 0.02473 | 60.6 | 2.20 | 30 / 0, 3.20 [1.82–3.45] | 1.60 | 9 / 0, 1.47 | 0 / 0 / 0 / 4 / 26 |
| 40 | 0.02040 | 50 | 1.81 | 37 / 0, 2.69 [1.52–2.83] | 1.46 | 27 / 0, 1.24 | 0 / 0 / 0 / 6 / 31 |
| 50 | 0.01632 | 40 | 1.45 | 47 / 0, 2.04 [1.27–2.12] | 1.17 | 46 / 0, 1.16 | 0 / 0 / 1 / 18 / 28 |
| 65 | 0.01255 | 30.8 | 1.11 | 62 / 0, 1.46 [1.09–1.54] | 1.12 | 61 / 0, 1.06 | 0 / 1 / 6 / 55 / 0 |
| 80 | 0.01020 | 25 | 0.91 | 77 / 0, 1.14 [1.00–1.18] | 1.12 | 77 / 38 (+ retries; 72 of 77 steps kept), 1.12 | 0 / 11 / 66 / 0 / 0 |

Reading:
- **Δt at which q exceeds 0.98.**
  - Plain: every Δt tested, Δt/h_RK3 ≥ 20 (KH) and ≥ 25 (TGV).
  - Best arm: it first keeps steps at KH Δt/h_RK3 20 (6 of 97) and TGV 25 (72 of 77).
- **By how much.**
  - KH plain: ×1.2–1.4 at Δt/h_RK3 20–31, ×1.7–1.9 at 40–60, ×2.2–2.5 at 80–100.
  - TGV plain: ×1.14 at 25, ×1.46 at 31, ×2.0–2.7 at 40–50, ×3.2–4.7 at 60–100.
- **The slow-pass band (0.98, 1] is empty.** It holds 0 plain attempts in every cell, and 1–7 in the net arms. So a looser slow-pass allowance cannot save attempts: the attempts that fail have q > 1.
- **What the net does to q** (median q_rej of NN2 ÷ plain, same N):
  - TGV: 0.55 (N 20), 0.67, 0.50, 0.54, 0.57, 0.77, 0.98 (N 80).
  - KH: 0.88, 0.95, 1.31 (N 33, worse), 0.82, 0.71, 1.00, 0.86, 0.88.
  - The retrained net changes the true contraction ρ by ≤ 0.09 a priori (retrain note §4). On TGV at Δt 1.893e-2, ρ stays at 1.08–2.54 with every net.
- **Late divergence.** At N ≥ 65, attempts that start contracting often diverge later. For example, best arm, KH N 80, step 1: q = 0.60, 0.52, 0.65, 0.86, 1.96. So a few growing modes start with small amplitude and take over. The first-pass secant underestimates the spectral radius.
- **Net stall.** On TGV N 65, step 3 (best arm), the residual ‖d‖ stays flat at 1.9–2.5e-7 for passes 10–18 while ‖D‖ falls from 1.7e-7 to 6e-8. The net's correction cancels the residual (c ≈ −d). That is a spurious fixed point of the corrected map, and only the later q > 1 rejects it.

## 3. Accuracy: is the kept order-5 step at least as accurate as the halves it replaces?

Per-step error in the scheme norm against RK3 at h_RK3/4, from the same recorded states (high-q cells):
- "root" = the exact (Newton) solution of the full order-5 step;
- "halves" = Σ e_ref ÷ steps of plain halves (retrain costing).

| case | Δt/h_RK3 | root | halves | root ÷ halves |
|---|---|---|---|---|
| KH | 20 | 2.41e-7 | 1.68e-7 | 1.4 |
| KH | 25 | 5.30e-7 | 3.37e-7 | 1.6 |
| KH | 30.8 | 1.12e-6 | 2.33e-7 | 4.8 |
| KH | 40 | 3.41e-6 | 2.29e-7 | 15 |
| TGV | 25 | 2.31e-8 | 3.52e-8 | 0.66 |
| TGV | 30.8 | 5.81e-8 | 7.19e-8 | 0.81 |
| TGV | 40 | 1.78e-7 | 1.57e-7 | 1.1 |
| TGV | 50 | 4.60e-7 | 7.64e-8 | 6.0 |

Fitted root error: KH ≈ 3.41e-6·(r/40)^3.82 and TGV ≈ 4.60e-7·(r/50)^4.31, with r = Δt/h_RK3. Beyond r = 40 (KH) and 50 (TGV) the fits are extrapolations.

Cross-check: the full-step estimate e_prev of the best arm is 1.4–6× the root error in every common cell (TGV 3.3e-8 / 2.4e-7 / 7.9e-7 / 2.7e-6 at N 80 / 65 / 50 / 40), so the two agree. On KH, the scheme norm reads 5–10× the relative l2 norm; KH root errors are divided by 7 when compared with ARK3 (relative l2).

Consequence:
- On KH at Δt/h_RK3 ≥ 30, and on TGV at 50, keeping the full step makes each step 5–15× less accurate.
- At equal error that is paid back through ARK3's Δt³ curve. Keeping the full step lowers our cost and our accuracy together, and ARK3 at the looser error is also cheaper.

## 4. Cost per step: kept full step vs the halves pieces, and the projected ratio vs ARK3

Prices:
- best arm: 7.7–9.4 f-eq per E⁻¹ action, everything included (8.5 used). This is the run f-eq ÷ action count, start included. Plain and NN2: 14.8–16.2.
- A kept full step costs (n + 2) actions: predictor + n passes + the embedded estimate. Add 1 more on a first step.
- Current halves step, best arm, start excluded, in f-eq per formula step:
  - KH: 751 / 588 / 344 / 291 / 254 / 168 / 163 / 174 at N 20 / 25 / 33 / 40 / 50 / 65 / 80 / 100;
  - TGV: 446 / 367 / 317 / 198 / 164 / 204 / 142 at N 20 / 25 / 33 / 40 / 50 / 65 / 80.

Passes needed if the step contracts at a rate q′:
- n = ln(R·q′/(1−q′)) / ln(1/q′), with R = ‖D_0‖/(θ·e_prev) from the best arm's records.
- R: KH 21 / 16 / 18 / 20 / 23 / 41 / 51 / 71; TGV 24 / 14 / 14 / 21 / 23 / 30 / 142.
- So: q′ = 0.3 → 2–3 passes; q′ = 0.5 → 5–8; q′ = 0.7 → 11–15; q′ = 0.9 → about 50.

The ARK3 side:
- From the stored runs (relative l2): error = A/N³ with A = 1.22 (KH) and 0.616 (TGV); cost = a + b·N with (433, 17.5) for KH and (335, 17.8) for TGV.
- ARK3 fails at N ≤ 66 (KH) and N ≤ 50 (TGV). The cheapest completed stored runs are N 80 (KH, 2.53e-6, 1831 f-eq) and N 65 (TGV, 2.40e-6, 1491). N 67–79 (KH) and 51–64 (TGV) were never run, so an exact search could land as low as about 1604 (KH) or 1242 (TGV).
- Below the stored error range (KH 7.2e-8, TGV 5.5e-8) the ARK3 numbers are model extrapolations. They need the new ARK3 runs the spec allows.

Our global error if the full step is kept on a share f of steps:
- ε = max(current floor, g · f·(N−3) · root error), with g ∈ [0.06, 1].
- g = 1 means no damping. g = 0.06 is calibrated on the best arm at TGV N 80, where 94 % of steps are kept: measured 1.05e-7 against 77 × 2.31e-8 = 1.8e-6.
- Consistency check: the model reproduces that measured cell. It gives a ratio of 3.15 at n = 14; the measured cost against the ARK3 model is 3.09.

| case | N | Δt/h_RK3 | now: f-eq (start excl.), error, ratio vs ARK3 | Anderson-fixed (converges if q_rej ≤ 1.2 / ≤ 1.5; 12 passes; failures pay 3 more): ratio, g 0.06 / g 1 | ideal (every step kept, q′ 0.5, 5 passes): f-eq, error, ratio (ARK3 at stored N_min / at N_fail+1) | break-even passes per kept step |
|---|---|---|---|---|---|---|
| KH | 20 | 100 | 12767, 4.1e-8, 2.18 | 5.99 / 5.99 (f 0.20) | 1012, 1.6e-5, **0.55 / 0.63** | 9.7 |
| KH | 25 | 80 | 12936, 8.1e-8, 2.71 | 2.83 (f 0) / 5.7–6.4 (f 0.17) | 1309, 9.1e-6, **0.72 / 0.82** | 6.8 |
| KH | 33 | 60.6 | 10320, 6.5e-8, 2.02 | 2.17 (f 0) / 3.7–5.6 | 1785, 4.3e-6, **0.98 / 1.11** | 4.2 |
| KH | 40 | 50 | 10767, 6.0e-7, 4.06 | 4.42 (f 0) | 2202, 2.5e-6, 1.20 / 1.37 | 2.8 |
| KH | 50 | 40 | 11938, 8.7e-8, 2.56 | 3.5–6.3 | 2796, 1.4e-6, 1.31 | 2.3 |
| KH | 65 | 30.8 | 10416, 6.2e-8, 2.02 | 2.9–5.1 | 3689, 6.7e-7, 1.43 | 1.9 |
| KH | 80 | 25 | 12551, 3.9e-8, 2.11 | 3.1–5.9 | 4582, 3.7e-7, 1.51 | 1.6 |
| KH | 100 | 20 | 16878, 2.7e-8, 2.54 | 3.3–6.9 | 5772, 2.0e-7, 1.59 | 1.4 |
| TGV | 20 | 100 | 7582, 6.6e-8, 1.85 | 1.96 (f 0) | 1012, 9.3e-6, **0.68 / 0.81** | 7.3 |
| TGV | 25 | 80 | 8074, 4.4e-8, 1.74 | 1.86 (f 0) | 1309, 4.6e-6, **0.88 / 1.05** | 5.0 |
| TGV | 33 | 60.6 | 9510, 1.1e-7, 2.70 | 2.92 (f 0) / 3.6–4.4 | 1785, 1.9e-6, 1.14 | 3.1 |
| TGV | 40 | 50 | 7326, 6.5e-8, 1.78 | 2.5–4.4 | 2202, 1.0e-6, 1.19 | 2.9 |
| TGV | 50 | 40 | 7708, 4.4e-8, 1.66 | 2.5–4.6 | 2796, 5.0e-7, 1.24 | 2.6 |
| TGV | 65 | 30.8 | 12648, 2.1e-8, 2.16 | 2.6–5.5 | 3689, 2.1e-7, 1.28 | 2.5 |
| TGV | 80 | 25 | 10934, 1.1e-7, 3.08 | 2.6–5.8 | 4582, 1.1e-7, 1.30 | 2.4 |

Notes on the table:
- "now" ratios use the ARK3 model, because most of our errors lie below the stored ARK3 range. The two exact brackets that exist, KH N 25 and N 50 of the 66884ca4 all-changes arm, give 3.4 and 3.02 with the start included, or 2.75–3.0 without it.
- Break-even passes per kept step use g = 0.06 and the stored N_min ARK3. They are the passes at which the run costs exactly ARK3's cost at the same error.

What the table says:
- Even the ideal kept step (5 passes everywhere) loses at N ≥ 33–40. At those Δt ARK3 is not stability-limited, and our per-step error rises.
- The win zone is N = 20–25 only. It requires the full step to converge in ≤ 7–10 passes (KH) or ≤ 5–8 passes (TGV) where the plain q is 2.2–4.7 and the net's 2.0–3.0.
- Anderson in its evidenced range (q ≤ 1.2) makes every cell worse. It keeps steps only where halves are already cheap, and it pays in accuracy.

How often each accelerator would make the full step converge, from the stored q:

| accelerator | evidence | converges at | cells where it applies (share of attempts) | passes per kept step | verdict |
|---|---|---|---|---|---|
| Anderson, depth 2–5 (with the §5 fix) | Retrain costing: KH Δt 7.669e-3 kept 16 of 17 steps (q_max 1.01–1.19, 7–22 passes); TGV 1.020e-2 kept 11 of 13 (q_max ≤ 1.07). Every cell with q_map ≥ 1.14 kept 0 steps. | q_rej ≲ 1.2 proven; 1.2–1.5 unknown; ≥ 2 unlikely | best arm q_rej ≤ 1.2: KH 0.20 / 0 / 0 / 0 / 0.21 / 0.56 / 0.70 / 0.86 (N 20…100); TGV 0 / 0 / 0 / 0.44 / 0.63 / 0.87 / 0.85 | 10–14 | Cuts fallbacks at N ≥ 50, but not the cost at equal error. Untested at N 20–25, the only win zone. |
| Newton–Krylov, 2–3 iterations | Full Newton converged in 81 of 82 high-q steps at 2.0–2.2 iterations, for Δt/h_RK3 20–50. Old chord Newton–Krylov: 2 iterations × 10–35 Krylov vectors at Δt/h_RK3 20–40. | everything tested (q up to ≈ 2.7) | 100 % at Δt/h_RK3 ≤ 50; Δt/h_RK3 80–100 not tested | 1 Krylov vector ≈ 1 J·v + 1 E⁻¹ ≈ 1 pass. 20–70 pass-equivalents (chord), 60–250 (full Newton, 1100–8100 f-eq per step). Vectors grow about like Δt¹·⁹. | Out: 4–26× a halves step and ≥ 7× break-even in every cell |
| A net that halves q | The retrained net reduces q by ≤ 0.09; the best net gives 0.5–0.77× plain (TGV) | q_plain ≤ 1.96 for contraction; ≤ 1.2–1.4 for ≤ 10–15 passes | plain q_rej ≤ 1.96: KH 0.06 / 0.36 / 0.77 / 0.59 / 0.57 / 1.0 / 1.0 / 1.0; TGV 0 / 0 / 0.10 / 0.16 / 0.34 / 1.0 / 1.0 | At N 20–25, q = 1.1–2.3 after halving: still diverges | Out for N 20–25. Elsewhere the same accuracy loss as Anderson. |

Why the old Newton–Krylov scheme "beat RK3" (EXPLAIN_newton_old_vs_new_20261101.md):
- The wins came from heat-stiff cases (strong and weak heater, hot bump; Δt/h_RK3 20–1500), mostly at equal Δt or equal end time, not equal error.
- On these exact KH and TGV cells at 64³, the 22 Oct chord Newton–Krylov pilot cost 2.0–4.6× RK3 in wall. Its error was 9e-7 against 2.6e-9.
- Today's full Newton costs 12–18× the old chord version: an unpreconditioned GMRES to 1e-8 and solves to 1e-12.
- Nothing from that path transfers to lever 2 here.

## 5. Why Anderson gave a 19× error on TGV at Δt 2.04e-2, and the fix

The item: `anderson_halves/items/hq__TGVL_64__50__step4.json`. Steps 0–3 fell back. Step 4 was accepted after 3 passes.

| pass | ‖d_k‖ (plain residual) | ‖D_k‖ (Anderson update) | q_Φ uncapped | q_D (tested) | bound F(q_D)‖D_k‖ | stop |
|---|---|---|---|---|---|---|
| 0 | 2.33e-5 | 2.33e-5 | – | 1.0 | 1.1e-3 | – |
| 1 | 5.97e-5 | 1.63e-5 | 2.56 | 0.70 | 3.7e-5 | – |
| 2 | 1.16e-5 | 3.01e-6 | 2.55 | 0.185 | 6.84e-7 | θ |

Error: e_ref = 6.77e-6. Plain halves on the same step: 1.03e-7. The exact root at this Δt: about 4.6e-7. Of the cell's Σ error of 7.33e-6, this step is 92 %.

Cause, in three parts:
1. **The stop uses D_k, not the residual.** ‖d‖ at the accepted iterate's parent is 1.16e-5, 3.9× the ‖D‖ used in the bound.
2. **The stop factor uses Anderson's step ratio as if it were a contraction rate.** q_D = 0.185 gives F = 0.23, while the base map diverges (q_Φ = 2.56). F(q) = q/(1−q) is the a-posteriori bound of a contraction, so it is meaningless here.
3. **The rate test also runs on D_k.** That hides the divergence of the base map. With m = 2 history vectors in a 1.3M-dimensional space whose unstable part has |λ| ≈ 2.6, Anderson's extrapolated point is off by about 0.6‖d‖.

The same bias is milder in every other accepted Anderson step:
- d/D at the stop is about 1.9–2.0 in all 24 accepted steps of the KH 7.669e-3 and TGV 1.020e-2 cells.
- The KH 7.669e-3 errors are 1.0–3.2× plain halves.
- The Anderson pieces use D-based stops too. Their errors are 1.4–2× plain on the other steps of the largest-Δt cells.

The net arm shows the same flaw: at the stop, d/D has median 1.1–1.8 and maximum 3.3–3.8 (TGV N 80, NN2 and best arms). On TGV N 65 the net stalls the residual while D falls (§2).

Fix (one change, applied to the attempt and to the pieces):
- Stop and rate on the residual. At pass k, stop when F(q_d)·‖d_k‖ ≤ θ·e_prev, with q_d = min(0.98, ‖d_k‖/‖d_(k−1)‖), the residual ratio. Rate test: reject if ‖d_k‖ > ‖d_(k−1)‖, or after the window rule of arm 2 below. Then apply the accelerated update u_k + D_k.
- Cost: one more pass per accepted step on average, ≈ +8.5 f-eq, because the residual is known only one pass later.
- On this step: F(0.195)·1.16e-5 = 2.8e-6 > 6.84e-7, so the step would not stop at pass 2. It falls back, at ≈ +150 f-eq.
- Expected cell result: TGV 2.04e-2 Anderson error ≈ 1.3–1.5 × plain (from 19×). Cost 1214 → about 1400 f-eq, still 0.19× plain halves, because the gain sits in the Anderson pieces.

## 6. Proposed arms (one change each), with expected gains

Every arm follows the same rules:
- base = the best arm, at the cells of the hfr ladder;
- tables per (case, Δt), both norms, start excluded;
- exact ARK3 equal-error search, with new ARK3 runs at N 67–79 (KH) and 51–64 (TGV) and below ε = 5e-8.

| # | arm (one change) | where it acts | expected gain | risk | pre-registered acceptance |
|---|---|---|---|---|---|
| L2-1 | **Residual-based stop and rate for Anderson** (§5), attempt and pieces | all cells | Removes false stops. TGV 2.04e-2 error 19× → ≤ 1.5× plain. Cost +1 pass per accepted step (+3–8 %). | Low | Every cell: error ≤ 1.5× plain; no accepted step with ‖d‖ > 1.2·the stop bound. |
| L2-2 | **Early abort of a doomed attempt.** Stop the attempt when the residual stalls, e.g. ‖d_k‖ > 0.7‖d_(k−3)‖, or when the projected passes ln(F‖d‖/θe)/ln(1/q̂) exceed the running median of piece passes per step. The fallback path is unchanged. | N ≥ 65 | Wasted attempt passes beyond 3 per step: KH N 65 / 80 / 100 save 3 % / 10 % / 29 %; TGV N 65 / 80 save 38 % / 12 %; ~0 at N ≤ 50. Ratio vs ARK3 (model): TGV N 65 2.16 → ≈ 1.34, KH N 100 2.54 → ≈ 1.81, KH N 80 2.11 → ≈ 1.9, TGV N 80 3.08 → ≈ 2.7. Error unchanged if no kept step is aborted. | Low. It must not abort the 72 kept steps at TGV N 80 or the 6 at KH N 100 (check: kept-step count within −5 %). | Cost −20 % or better at TGV N 65 and KH N 100; error within 1.2×. |
| L2-3 | **Anderson attempt with a windowed rate test** (depth 4). No rate rejection before pass m + 1. Then reject if ‖d_k‖ > ‖d_(k−2)‖ or ‖d_k‖ > 3‖d_0‖. Applies to first steps too. Needs L2-1. | N 20–33, the only win zone | Unknown; this is the measurement lever 2 needs. If ≥ 50 % of steps at N 20–25 converge in ≤ 10 passes, the projected ratio is 0.55–0.9 (KH) and 0.68–1.05 (TGV). If Anderson fails at q 2–5 (likely), the cost is +3–5 passes per step (+25–40 f-eq, ≈ 4–6 % of the 446–751 halves step). | Medium: false convergence if L2-1 is absent. | Record the kept share, passes, and per-step e_ref ≤ 3× root, per cell. Go to the combined arm only if the kept share is ≥ 50 % at N 20 or 25. |
| L2-4 | **Carry e_prev after a fallback** (the piece-based estimate, the existing `_carry_eref`). The next attempt then gets g7's normal rules: 3 slow passes and the u_Q/u_H retry. | all | Small (< 5 %). The (0.98, 1] band is empty, so slow passes save nothing. The retry adds cost. | Low | Not recommended. Listed for completeness. |
| L2-5 | Newton–Krylov full step (chord, E⁻¹-preconditioned, Eisenstat–Walker inner tolerance) | N 20–25 | Negative: ≥ 20 pass-equivalents per step against a 5–10 break-even | – | Not recommended. |
| L2-6 | Net retrained to halve q | N 20–25 | Negative: q stays 1.1–2.3 | – | Not recommended for lever 2. |
| comb | **L2-1 + L2-2 + L2-3 together with the cheaper E⁻¹ of lever 3.** Halving the price per action doubles the break-even passes at N 20 to about 20 (KH) and 15 (TGV), which brings Anderson-like counts (10–14) inside it. | N 20–25 and N 65–100 | Win at N 20–25 if L2-3 keeps ≥ 50 % of steps and lever 3 gives ≥ 1.7× per action. TGV N 65 → ≈ 0.7–0.9 with L2-2 and a 1.7× E⁻¹ gain (model ARK3). | Two dependencies (declared bundle; ablate each) | Ratio < 1 at exact equal error in ≥ 1 cell, all steps completed, both norms. |

Ranked by information per GPU-hour: L2-1 (a prerequisite, cheap), L2-2 (sure gain, small Δt), L2-3 (decides whether lever 2 can win at all), then the combined arm.

## 7. Consistency checks done (before any verdict)

- **Price per action** from the run totals: best arm 7.7–9.4 f-eq, plain and NN2 14.8–16.2. This agrees with the E⁻¹ breakdown, where E⁻¹ is 66–71 % of cost at 8.2–9.2 GMRES iterations per action. The finite-difference J·f and the inexact solves of the best arm explain the about 1.8× cheaper action.
- **Projection model vs the one measured kept-step cell** (best arm, TGV N 80, 72 of 77 kept): projected 3.15, measured 3.09 against the same ARK3 model.
- **ARK3 model:** e·N³ is constant within ±7 % over the stored KH N 80–257 and TGV N 65–224 runs (KH 1.16–1.30, TGV 0.614–0.659).
- **e_prev vs root error:** 1.4–6× in every common cell (§3), with the same ordering in Δt.
- **Attempt counts:** main attempts + skips = formula steps in every best-arm run (for example KH N 20: 5 attempts + 12 skipped = 17).
- **Open gaps:**
  - KH has no calibration point for g, so the g range of TGV is used for KH.
  - The KH scheme-to-relative-l2 factor (1/7) is approximate (5–10×).
  - ARK3 below 5e-8 and at N 67–79 / 51–64 is a model until it is run.
  - Nothing at Δt/h_RK3 80–100 measures whether Anderson or Newton–Krylov converge there; L2-3 is the arm that measures it.

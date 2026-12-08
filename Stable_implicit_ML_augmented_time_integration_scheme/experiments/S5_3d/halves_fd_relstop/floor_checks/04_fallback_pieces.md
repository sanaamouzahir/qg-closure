# Floor check 04: the fallback pieces

Candidate: the fallback pieces. Each piece is one step of the order-4 one-step member (Padé (2,3) denominator, one_step_1d numerators, `_onestep_1d`), with h = Δt/2^(d+1) at halving depth d.
Data: job 27818706 rows, `run_hfr/json/halves_fullT_vs_ark3_3d/runs/<arm>/*.json`, read on ORCD (json only). Arms 1 and 2 are the reused 27728303 rows. Code: commit 3160b723, `integrators/scheme/rhem3.py`.
Error metric: `err_T_rel_l2`, the metric in the brief. Population: all 60 rows, 4 arms × (KHr 8 rungs, TGV 7 rungs), every ok piece in `steps_detail[*].pieces`.

## Verdict: PARTIAL

- In arms 3 and 4, piece truncation is about half the error at T. The rest is a constant of about 2e-8 that is not from the pieces. Fitted on the all-fallback rows:
  KHr: err = 1.79e-8 + 56·Σh⁵, R² 0.98, max misfit 9 %, 13 rows.
  TGV: err = 2.21e-8 + 7.6·Σh⁵, R² 0.80, max misfit 51 %, 12 rows.
- The error is flat in Δt because halving keeps the piece size h between 0.004 and 0.010 at every N.
- Pieces do not set the TGV arm 4 N 80 value of 1.05e-7. Pieces cover only 0.051 of the 0.785 window there, and the error grows during formula steps.
- In arms 1 and 2 (the old 1e-7 stop), the piece stop residual dominates the error. The relative stop lowers the error at matched N by 3–25× on TGV and 1.2–12× on KHr. That comparison bundles six changes.
- One outlier is caused by the pieces: KHr arm 4 N 40 at 6.0e-7. Nine Δt/2 pieces stopped after 2 passes with F(q)‖D‖ up to 2.2e-6, because their e_ref was huge (up to 1.25e-3).

## 1. The stop rules (code)

- Old rule, arms 1 and 2: stop when min(1, q)·‖D_k‖ ≤ 1e-7·(1 + ‖u^P‖). See `rhem3.py:1346`, `START_TOL_1D = 1e-7` at `rhem3.py:276`.
- New rule, arms 3 and 4: stop on 'theta' when F(q)·‖D_k‖ ≤ θ·e_piece, else on 'floor' when ‖D_k‖ ≤ 1e-9·(1 + ‖u^P‖). See `rhem3.py:493-499`. Here F = q/(1−q), q = min(0.98, rate), θ = 0.1 (`rhem3.py:240`), floor 1e-9 (`rhem3.py:241`).
- e_piece = e_ref·(h/Δt_ref)⁵ (`rhem3.py:1289`, power 5 at `rhem3.py:244`). e_ref is the rejected attempt's embedded estimate, or the last such estimate carried forward (`rhem3.py:1209-1226`).
- Every row has ν = 1 + ‖u^P‖ ≈ 1.64, so the old threshold is 1.64e-7 and the floor is 1.64e-9.
- Halving: a piece that fails is split into two halves, down to depth 4 (`rhem3.py:1247-1252`).

## 2. Per-run counts and budgets

Column definitions:
- Σ F(q)·‖D‖ is the remaining-iteration-error estimate after each piece stops, summed over the ok pieces. It uses the last q and the last applied update.
- Σ h⁵ is the order-4 member's local-truncation scaling, summed over the ok pieces.
- Identity check: the time in pieces equals the window when every step falls back (TGV 0.778 at N 65; KHr 0.744 at N 100, arm 2). It equals (fallbacks/steps)·window otherwise (KHr arm 1 N 100: 82/97·0.744 = 0.629). Both hold.

**KHr_64** (rel l2 error at T)

| arm | N | err at T | fallbacks / steps | time in pieces | ok pieces by depth (h = Δt/2^(d+1)) | failed pieces by depth | stop kinds | Σ F(q)·‖D‖ | Σ h⁵ | fit a + C·Σh⁵ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 2.77e-07 | 82 / 97 | 0.629 | 0:164 | — | abs:164 | 2.53e-05 | 1.36e-10 | — |
| 1 | 80 | 1.24e-07 | 77 / 77 | 0.738 | 0:151 1:6 | 0:3 | abs:157 | 3.32e-05 | 3.83e-10 | — |
| 1 | 65 | 7.28e-08 | 62 / 62 | 0.732 | 0:124 | — | abs:124 | 3.48e-05 | 8.86e-10 | — |
| 1 | 50 | 2.25e-07 | 47 / 47 | 0.721 | 0:49 1:90 | 0:45 | abs:139 | 3.73e-05 | 1.37e-09 | — |
| 1 | 40 | 1.95e-07 | 37 / 37 | 0.709 | 1:148 | 0:74 | abs:148 | 3.29e-05 | 3.74e-10 | — |
| 1 | 33 | 9.03e-08 | 30 / 30 | 0.697 | 1:120 | 0:60 | abs:120 | 3.22e-05 | 7.94e-10 | — |
| 1 | 25 | 2.48e-07 | 22 / 22 | 0.675 | 1:41 2:94 | 0:44 1:47 | abs:135 | 3.58e-05 | 1.17e-09 | — |
| 1 | 20 | 1.07e-07 | 17 / 17 | 0.652 | 2:135 3:2 | 0:34 1:68 2:1 | abs:137 | 3.42e-05 | 3.42e-10 | — |
| 2 | 100 | 1.62e-07 | 97 / 97 | 0.744 | 0:194 | — | abs:194 | 3.48e-05 | 1.61e-10 | — |
| 2 | 80 | 9.81e-08 | 77 / 77 | 0.738 | 0:154 | — | abs:154 | 5.02e-05 | 3.90e-10 | — |
| 2 | 65 | 9.11e-08 | 62 / 62 | 0.732 | 0:121 1:6 | 0:3 | abs:127 | 8.99e-05 | 8.66e-10 | — |
| 2 | 50 | 2.44e-07 | 47 / 47 | 0.721 | 1:188 | 0:94 | abs:188 | 3.32e-05 | 1.56e-10 | — |
| 2 | 40 | 8.76e-08 | 37 / 37 | 0.709 | 1:148 | 0:74 | abs:148 | 4.97e-05 | 3.74e-10 | — |
| 2 | 33 | 1.18e-07 | 30 / 30 | 0.697 | 1:118 2:4 | 0:60 1:2 | abs:122 | 7.99e-05 | 7.82e-10 | — |
| 2 | 25 | 3.29e-07 | 22 / 22 | 0.675 | 2:176 | 0:44 1:88 | abs:176 | 3.22e-05 | 1.46e-10 | — |
| 2 | 20 | 1.34e-07 | 17 / 17 | 0.652 | 2:136 | 0:34 1:68 | abs:136 | 4.61e-05 | 3.44e-10 | — |
| 3 | 100 | 2.36e-08 | 95 / 97 | 0.729 | 0:190 | — | theta:144 floor:46 | 1.91e-07 | 1.58e-10 | 2.68e-08 |
| 3 | 80 | 3.90e-08 | 77 / 77 | 0.738 | 0:154 | — | theta:153 floor:1 | 4.15e-07 | 3.90e-10 | 3.99e-08 |
| 3 | 65 | 6.30e-08 | 62 / 62 | 0.732 | 0:123 1:2 | 0:1 | theta:125 | 8.81e-07 | 8.79e-10 | 6.75e-08 |
| 3 | 50 | 9.76e-08 | 47 / 47 | 0.721 | 0:52 1:84 | 0:42 | theta:90 floor:46 | 3.15e-06 | 1.45e-09 | 9.96e-08 |
| 3 | 40 | 3.98e-08 | 37 / 37 | 0.709 | 1:147 2:2 | 0:74 1:1 | theta:144 floor:5 | 4.78e-07 | 3.72e-10 | 3.89e-08 |
| 3 | 33 | 6.41e-08 | 30 / 30 | 0.697 | 1:119 2:2 | 0:60 1:1 | theta:120 floor:1 | 8.49e-07 | 7.88e-10 | 6.24e-08 |
| 3 | 25 | 8.87e-08 | 22 / 22 | 0.675 | 1:40 2:96 | 0:44 1:48 | theta:98 floor:38 | 1.23e-06 | 1.14e-09 | 8.22e-08 |
| 3 | 20 | 3.98e-08 | 17 / 17 | 0.652 | 2:136 | 0:34 1:68 | theta:136 | 2.50e-07 | 3.44e-10 | 3.73e-08 |
| 4 | 100 | 2.73e-08 | 91 / 97 | 0.698 | 0:182 | — | theta:131 floor:51 | 1.76e-07 | 1.51e-10 | 2.64e-08 |
| 4 | 80 | 3.88e-08 | 77 / 77 | 0.738 | 0:154 | — | theta:151 floor:3 | 3.87e-07 | 3.90e-10 | 3.99e-08 |
| 4 | 65 | 6.23e-08 | 62 / 62 | 0.732 | 0:124 | — | theta:124 | 8.46e-07 | 8.86e-10 | 6.79e-08 |
| 4 | 50 | 8.66e-08 | 47 / 47 | 0.721 | 0:41 1:106 | 0:53 | theta:107 floor:40 | 2.24e-06 | 1.18e-09 | 8.42e-08 |
| 4 | 40 | 6.02e-07 | 37 / 37 | 0.709 | 0:9 1:129 2:2 | 0:65 1:1 | theta:135 floor:5 | 1.35e-05 | 1.06e-09 | 7.74e-08 |
| 4 | 33 | 6.45e-08 | 30 / 30 | 0.697 | 1:120 | 0:60 | theta:118 floor:2 | 7.51e-07 | 7.94e-10 | 6.27e-08 |
| 4 | 25 | 8.08e-08 | 22 / 22 | 0.675 | 1:40 2:95 3:2 | 0:44 1:48 2:1 | theta:102 floor:35 | 1.40e-06 | 1.14e-09 | 8.22e-08 |
| 4 | 20 | 4.08e-08 | 17 / 17 | 0.652 | 1:1 2:134 | 0:34 1:67 | theta:135 | 4.20e-07 | 4.20e-10 | 4.16e-08 |

**TGVL_64** (rel l2 error at T)

| arm | N | err at T | fallbacks / steps | time in pieces | ok pieces by depth (h = Δt/2^(d+1)) | failed pieces by depth | stop kinds | Σ F(q)·‖D‖ | Σ h⁵ | fit a + C·Σh⁵ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 80 | 1.62e-07 | 29 / 77 | 0.296 | 0:58 | — | abs:58 | 8.38e-06 | 2.00e-10 | — |
| 1 | 65 | 7.47e-07 | 62 / 62 | 0.778 | 0:124 | — | abs:124 | 1.85e-05 | 1.21e-09 | — |
| 1 | 50 | 4.09e-07 | 47 / 47 | 0.767 | 0:67 1:54 | 0:27 | abs:121 | 2.34e-05 | 2.49e-09 | — |
| 1 | 40 | 4.28e-07 | 37 / 37 | 0.755 | 0:13 1:122 | 0:61 | abs:135 | 2.33e-05 | 1.86e-09 | — |
| 1 | 33 | 6.00e-07 | 30 / 30 | 0.742 | 1:120 | 0:60 | abs:120 | 1.72e-05 | 1.08e-09 | — |
| 1 | 25 | 3.84e-07 | 22 / 22 | 0.718 | 1:63 2:50 | 0:44 1:25 | abs:113 | 2.31e-05 | 2.34e-09 | — |
| 1 | 20 | 4.91e-07 | 17 / 17 | 0.694 | 1:4 2:128 | 0:34 1:64 | abs:132 | 1.82e-05 | 8.83e-10 | — |
| 2 | 80 | 1.81e-07 | 77 / 77 | 0.785 | 0:154 | — | abs:154 | 3.11e-05 | 5.31e-10 | — |
| 2 | 65 | 2.67e-07 | 62 / 62 | 0.778 | 0:124 | — | abs:124 | 3.68e-05 | 1.21e-09 | — |
| 2 | 50 | 1.91e-07 | 47 / 47 | 0.767 | 0:94 | — | abs:94 | 5.52e-05 | 3.40e-09 | — |
| 2 | 40 | 1.88e-07 | 37 / 37 | 0.755 | 0:2 1:144 | 0:72 | abs:146 | 3.35e-05 | 7.18e-10 | — |
| 2 | 33 | 1.51e-07 | 30 / 30 | 0.742 | 1:120 | 0:60 | abs:120 | 3.26e-05 | 1.08e-09 | — |
| 2 | 25 | 1.95e-07 | 22 / 22 | 0.718 | 1:88 | 0:44 | abs:88 | 5.14e-05 | 3.18e-09 | — |
| 2 | 20 | 5.67e-08 | 17 / 17 | 0.694 | 1:1 2:134 | 0:34 1:67 | abs:135 | 3.09e-05 | 5.73e-10 | — |
| 3 | 80 | 5.18e-08 | 66 / 77 | 0.673 | 0:132 | — | floor:60 theta:72 | 1.68e-07 | 4.56e-10 | 2.56e-08 |
| 3 | 65 | 2.98e-08 | 62 / 62 | 0.778 | 0:123 1:2 | 0:1 | theta:68 floor:57 | 1.51e-07 | 1.20e-09 | 3.12e-08 |
| 3 | 50 | 4.39e-08 | 47 / 47 | 0.767 | 0:77 1:34 | 0:17 | theta:58 floor:53 | 2.89e-07 | 2.82e-09 | 4.36e-08 |
| 3 | 40 | 7.10e-08 | 37 / 37 | 0.755 | 0:35 1:77 2:2 | 0:39 1:1 | theta:50 floor:64 | 5.44e-07 | 4.13e-09 | 5.35e-08 |
| 3 | 33 | 5.81e-08 | 30 / 30 | 0.742 | 0:12 1:96 | 0:48 | theta:97 floor:11 | 2.10e-06 | 4.33e-09 | 5.50e-08 |
| 3 | 25 | 4.33e-08 | 22 / 22 | 0.718 | 1:69 2:38 | 0:44 1:19 | theta:43 floor:64 | 1.91e-07 | 2.54e-09 | 4.14e-08 |
| 3 | 20 | 6.09e-08 | 17 / 17 | 0.694 | 1:30 2:74 3:4 | 0:34 1:38 2:2 | floor:83 theta:25 | 2.96e-07 | 3.57e-09 | 4.92e-08 |
| 4 | 80 | 1.05e-07 | 5 / 77 | 0.051 | 0:10 | — | floor:8 theta:2 | 6.47e-09 | 3.45e-11 | 2.24e-08 |
| 4 | 65 | 2.07e-08 | 62 / 62 | 0.778 | 0:124 | — | theta:62 floor:62 | 8.55e-08 | 1.21e-09 | 3.13e-08 |
| 4 | 50 | 4.37e-08 | 47 / 47 | 0.767 | 0:94 | — | theta:73 floor:21 | 2.02e-07 | 3.40e-09 | 4.80e-08 |
| 4 | 40 | 6.54e-08 | 37 / 37 | 0.755 | 0:71 1:6 | 0:3 | theta:73 floor:4 | 6.02e-07 | 7.86e-09 | 8.18e-08 |
| 4 | 33 | 1.08e-07 | 30 / 30 | 0.742 | 0:32 1:56 | 0:28 | theta:52 floor:36 | 6.11e-07 | 9.75e-09 | 9.62e-08 |
| 4 | 25 | 4.36e-08 | 22 / 22 | 0.718 | 1:88 | 0:44 | theta:63 floor:25 | 1.77e-07 | 3.18e-09 | 4.63e-08 |
| 4 | 20 | 6.59e-08 | 17 / 17 | 0.694 | 1:67 2:2 | 0:34 1:1 | theta:67 floor:2 | 2.87e-07 | 7.41e-09 | 7.84e-08 |

## 3. Error injected per piece, summed to T

**Truncation.** Local error ≈ C·h⁵ per piece, so the global error ≈ C·Σh⁵ = C·(time in pieces)·h⁴.
- The constant is fitted. It could not be derived independently. Two a-priori estimates disagree by about 10⁴, and they bracket the fit:
  (a) The code's own proxy Σe_piece = Σe_ref·(h/Δt)⁵ is 1.05e-6 for TGV arm 4 N 65. That is 50× the observed error. e_ref is a pessimistic embedded estimate: the formula steps' e_est are 4e-9 to 1.3e-7 per step.
  (b) A Taylor-scale estimate is 1/720·h⁵·‖u‖·ω⁵, with ω taken from the pass-0 defect of the Taylor-2 guess. It gives 2.9e-10 for the same run, 70× below the observed error.
- The fitted C is consistent across rungs and across nets:
  TGV arms 3 and 4: err/Σh⁵ = 8–25, median 15.
  KHr arms 3 and 4: err/Σh⁵ = 67–116, median 81.
- Out-of-sample check: KHr N 100 (95 and 91 fallbacks out of 97) was left out of the fit. The fit predicts 2.68e-8 (arm 3) and 2.64e-8 (arm 4). Observed: 2.36e-8 and 2.73e-8.

**Stop tolerance.**
- Old 1e-7 rule: Σ F(q)‖D‖ = 8e-6 to 9e-5 per run, about 1.5e-7 per piece.
- New relative rule: 6e-9 to 3e-6 per run, about 1e-9 per piece. That is about 100× tighter.
- These sums are not additive at T. Arm 2 TGV N 65 sums to 3.7e-5 but its error at T is 2.7e-7. The problem is diffusive (Δt/h_RK3 = 31) and damps earlier errors. The KHr arm 4 N 40 error decays from 1.87e-6 at c 1000 to 6.0e-7 at c 2000. So Σ F(q)‖D‖ ranks runs but is not an error.

**Counts and depth do not predict the error; Σh⁵ does.**
- TGV arm 4 N 65 has 62 fallbacks and the lowest error, 2.07e-8. All 124 of its pieces are depth 0 (h = 0.0063), the smallest h on the TGV ladder, so its Σh⁵ = 1.21e-9 is also the smallest.
- N 33 has 30 fallbacks and the highest all-fallback error, 1.08e-7. 32 of its pieces are at h = 0.0124, and Σh⁵ = 9.75e-9.
- Spearman correlation of the error at T with each quantity, per case and arm (N 40 is in the KHr arm 4 row; it is the outlier in section 5):

| case, arm | fallback count | ok pieces | mean depth | Σh⁵ | Σ F(q)‖D‖ | Σ e_piece |
|---|---|---|---|---|---|---|
| KHr 1 | +0.21 | +0.64 | −0.14 | −0.10 | −0.02 | n/a |
| KHr 2 | −0.21 | +0.60 | +0.21 | −0.83 | −0.83 | n/a |
| KHr 3 | −0.45 | −0.76 | +0.45 | **+0.90** | +0.95 | +0.98 |
| KHr 4 | −0.45 | −0.29 | +0.45 | **+0.90** | +0.98 | +0.95 |
| TGV 1 | +0.39 | +0.57 | +0.18 | −0.07 | −0.04 | n/a |
| TGV 2 | +0.39 | −0.43 | −0.39 | +0.68 | +0.82 | n/a |
| TGV 3 | −0.36 | −0.04 | +0.36 | +0.68 | +0.79 | +0.75 |
| TGV 4 | −0.61 | −0.75 | +0.11 | +0.43 | +0.43 | +0.32 |

- TGV arm 4 restricted to the all-fallback rungs (dropping N 80, which has 5 fallbacks): Spearman(err, Σh⁵) = **+0.94**.
- The 0.43 in the table comes from N 80 alone. Its error comes from the formula steps (section 4).
- In arms 1 and 2 the error does not track Σh⁵ (Spearman −0.83 to +0.68, sign unstable). The stop residual dominates there, and the error time series jump up and down between checkpoints. For example, TGV arm 2 N 40 alternates between 5.7e-8 and 2.0e-7. Arms 3 and 4 are smooth.

**What the pieces do not explain.**
- The constant a ≈ 2e-8 is common to both cases. At the first checkpoint after the start ramp, arms 3 and 4 are already at about 1e-7: KHr c 100–300 is 9e-8 to 1.2e-7, and TGV c 100–300 is 1.2e-7 to 1.5e-7. That error then decays to a plateau of 1–4e-8.
- The start ramp keeps the 1e-7 abs rule (`rhem3.py:213`). That is the start candidate's territory (02_start.md).
- TGV arms 3 and 4 also grow late, at c 1300–2000, at every N. For example, N 40 arm 4 grows from 2.0e-8 at c 1000 to 6.5e-8 at c 2000.

## 4. TGV arm 4 N 80 (5 fallbacks, 1.05e-7): not the pieces

- The fallbacks sit at c 650, 725, 1600, 1625 and 1725 (10 pieces, 0.051 time units, Σh⁵ = 3.45e-11). Their predicted contribution is 7.6·3.45e-11 ≈ 3e-10.
- The error is 2.3e-8 at c 1000 and 3.4e-8 at c 1700. It then rises to 7.6e-8 at c 1900 and 1.05e-7 at c 2000, after the last fallback, during formula steps. The formula-step e_est is at most 1.28e-7.
- TGV arm 3 N 80 (66 of 77 fallbacks): the fit gives 2.6e-8, against 5.18e-8 observed. The remainder also comes from its 11 formula steps.
- So the high end of the TGV ladder is set by the formula steps, not by the pieces.

## 5. Outlier: KHr arm 4 N 40 (6.0e-7, about 10× its neighbours): caused by the pieces

- This run has nine depth-0 pieces (h = 0.0096). Their e_ref is 2.3e-4 to 1.25e-3, carried or from a first estimate, and their e_piece is 1.9e-5 to 3.9e-5.
- With θ·e_piece of 2–4e-6, these pieces stop on 'theta' after only 2–3 passes:
  F(q)‖D‖ = 6.3e-7 (step 9), 3.4e-7 (step 10), 1.3e-6 (step 12), 1.7e-6 (step 13), 9.5e-7 (step 14), 1.7e-6 (step 16), 2.1e-6 (step 19), 2.2e-6 (step 20).
  The depth-1 pieces in the same run have a median F(q)‖D‖ of 9.4e-9.
- The error time series jumps exactly there: 9.5e-8 at c 600 (t 1.830), 8.3e-7 at c 700 (t 1.869), 1.87e-6 at c 1000 (t 1.984), then decays to 6.0e-7 at T.
- The arm 3 run at the same N has no depth-0 pieces in that span and stays smooth at 3.6–5e-8 through it.
- Defect: the relative rule inherits e_ref from an attempt that was itself rejected. When that estimate is 1e-3, θ·e_ref·(1/2)⁵ is a loose stop. The 1e-9 floor does not cap it, because the 'theta' test runs first (`rhem3.py:496-497`).

## 6. Old 1e-7 stop vs relative stop, arms 1 → 3 (same net 66884ca4), matched N

| N | TGV arm 1 | TGV arm 3 | ratio | KHr arm 1 | KHr arm 3 | ratio |
|---|---|---|---|---|---|---|
| 100 | — | — | — | 2.77e-7 | 2.36e-8 | 11.7 |
| 80 | 1.62e-7 | 5.18e-8 | 3.1 | 1.24e-7 | 3.90e-8 | 3.2 |
| 65 | 7.47e-7 | 2.98e-8 | 25 | 7.28e-8 | 6.30e-8 | 1.16 |
| 50 | 4.09e-7 | 4.39e-8 | 9.3 | 2.25e-7 | 9.76e-8 | 2.3 |
| 40 | 4.28e-7 | 7.10e-8 | 6.0 | 1.95e-7 | 3.98e-8 | 4.9 |
| 33 | 6.00e-7 | 5.81e-8 | 10.3 | 9.03e-8 | 6.41e-8 | 1.4 |
| 25 | 3.84e-7 | 4.33e-8 | 8.9 | 2.48e-7 | 8.87e-8 | 2.8 |
| 20 | 4.91e-7 | 6.09e-8 | 8.1 | 1.07e-7 | 3.98e-8 | 2.7 |

- Yes: the relative stop lowers the error at every matched N.
- The gain is small exactly where the old-rule error already sat at the truncation fit. KHr N 65: arm 1 is 7.28e-8 against a fit of 6.8e-8 (ratio 1.16). KHr N 33: 9.03e-8 against 6.2e-8 (ratio 1.4). The decomposition is consistent with itself.
- Caveat: arms 1 → 3 bundle six changes: FD J·v, relative piece stop, quintic predictor, inexact solves, skip-after-fallback, warm start.
- In the all-fallback rungs, every full-Δt attempt is rejected, so the predictor and skip changes do not alter the applied numerics. FD J·v and inexact solves can only add error. The stop is the only change that tightens the pieces, by about 100× in F(q)‖D‖.
- A single-change ablation would confirm this. None exists in these jobs.

## 7. Side note (outside the candidate)

- The KHr scheme-norm error (`err_T_scheme_norm`) sits at 2.5e-7 to 1.5e-6 for all four arms. It barely responds to the stop change: arm 1 → 3 at N 65 goes from 6.3e-7 to 5.8e-7.
- That metric has its own floor, unrelated to the pieces. The TGV scheme norm tracks the relative l2 error.

Scripts used (read-only json extraction, ORCD login node, python json only): in the session scratchpad.

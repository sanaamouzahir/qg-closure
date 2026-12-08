# R3 — Lever 1, the low-error regime: does NN2 + halves beat ARK3 at equal error as ε shrinks?

2026-11-04, night campaign, research only (no job submitted, nothing written on ORCD). Spec: `spec/BEAT_ARK3_NIGHT_20261104_spec.md`, lever 1.

## Verdict (short)

- **Not with today's scheme.** Our cost per unit of accuracy does fall toward ARK3's as ε shrinks, but the gap stops closing near 1.2–1.3×. On KH the ratio falls from 2.2 to 1.26. On TGV it bottoms at 1.15 at ε ≈ 4e-10, then rises again.
- **ESTIMATE of the crossover ε** (ours from measured runs only, ARK3 from its measured runs and fitted law):
  - KH 64³: no crossover where we can measure. Extrapolating the last two A1 rungs naively gives ε ≈ 5e-11 (about 2× the reference's own error, 3.2e-11, so it cannot be verified). Our cost per step is also flattening, which pushes the crossover further down, or removes it.
  - TGV 64³: no crossover. The ratio is lowest (1.15) at ε ≈ 4.3e-10 and grows at smaller ε.
- **Why it stalls:** our observed order at small Δt is about 2 (KH 1.9, TGV 1.7 between Δt/h_RK3 5 and 2.5). ARK3 holds about 2.8. Once our per-step cost stops falling, cost ∝ ε^(−1/2) for us against ε^(−0.30) for ARK3, and the ratio turns upward. Lever 1 only works together with lever 5 (the order-2 part).
- **What-if (ESTIMATE, hypothetical):** suppose A1 kept order 4 from Δt/h_RK3 = 5 to 2.5, at today's measured cost of the Δt/h_RK3 = 2.5 run. Then ε would be 2.5e-10 (KH) and 2.7e-11 (TGV). ARK3 would need about 480 steps (KH, cost about 6,700) and about 505 steps (TGV, cost about 7,000). The ratios would be about 0.79 (KH) and 0.74 (TGV): a win. Fixing the order is the lever. Shrinking ε alone is not.
- A2 (θ = 0.001) is 1.2–1.8× dearer than A1 at the same error, so A1 is our low-error arm. A3 (start from exact history) is not a deployable scheme. Its start is excluded anyway, and with the start excluded it matches A2.

## Sources and conventions (all read-only)

- Ours: job 27843588 (still running at read time, part C at window 2000). Raw run records `~/…/halves_fd_relstop/run_hff/json/halves_fullT_vs_ark3_3d/runs/<arm>/<case>_N<N>.json`. Arms ff_A1, ff_A2, ff_A3 and ff_D at window 400 (6 rungs each, all finished; ff_D KH N 16 and 32 failed). ff_A1 at window 2000: KH N 250/200/160/130 finished. TGV window-2000 A1 rows and every A2 window-2000 row did not exist yet.
- ARK3 at window 2000: the stored runs of job 27728303 (`halves_fullT_vs_ark3/run_hfa/.../ark3`; copied in `halves_fd_relstop/run_hfr/csv/hfa_runs.csv`). 59 KH and 45 TGV runs completed. KH fails at N ≤ 66 and TGV at N ≤ 50.
- ARK3 at window 400: job 27632634 part A (`ark3_comparator/run_ark3cmp/json/ark3_comparator_3d/fullt/ark3/<case>_M<M>.json`). 8 KH and 9 TGV runs, Δt/h_RK3 from 1 to 50. KH at Δt/h_RK3 = 40 failed (LinAlgError). Same start state and T as ours (KH t0 1.60036, T 1.75374; TGV t0 1.20000, T 1.36321). Same reference family: RK3 at h_RK3/4 from the E31 base states, whose own error at c = 400 is about 2.3e-11 (KH) and 2.1e-12 (TGV).
- **f-eq**: ledger counts × the L40S unit prices of job 27564772 (`fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d/<case>/N64/csv`). The rules: feature build excluded; norms booked as bookkeeping and excluded; net forward at its arithmetic price; FD f counted as f; rejected attempts paid. Code: `cost3d.cost_fields` on the `ft3d.reclass` booking, exactly as `hfa_report.flat_run`.
- **Start excluded**: f-eq(excl. start) = Cmeas − C_start, where C_start = the priced `start` ledger component. Check: my re-pricing reproduces the job's csv `feq` to every printed digit (12 arm rows, 8 ARK3 rows). C_start equals the report's `feq_start_bookkeeping` (= feq − Σ step f-eq) exactly, so "feq minus the start component" is the report's own number. Re-pricing the window-400 ARK3 runs reproduces job 27632634's `Cmeas` exactly (same tables). ARK3 has no start, so its f-eq is its whole cost.
- Errors: relative l2 at T over all 5·64³ entries (`err_T_rel_l2`). The scheme norm is in the raw records.
- Consistency check (rule 3): the window-2000 ARK3 law predicts the two known exact matches of job 27728303 to within 1–2 steps. For KH ε = 8.871e-8 it predicts N* = 238 (measured 239). For ε = 9.758e-8 it predicts 230–231 (measured 232). The TGV constant 1.148 matches the spec's 1.15·Δt³.

## ARK3 laws (fit set: completed runs with ε < 1e-5; this drops KH Δt/h 30 at 1.3e-4 and TGV Δt/h 50 at 3.3e-2, where the order breaks down)

| case | window | runs fitted | C in ε ≈ C·Δt³ (geometric mean; range over runs) | free fit ε ≈ C·Δt^p | cost ≈ c·N | cost ≈ a + b·N | min ARK3 ε measured | wall per step (median timed) |
|---|---|---|---|---|---|---|---|---|
| KH | 400 | 7 | 5.59 (4.92–7.44) | 2.66·Δt^2.874 | c = 14.42 | 227 + 13.56·N | 4.19e-10 (N 400) | 0.118 s |
| KH | 2000 | 59 | 2.63 (2.54–2.88) | 2.23·Δt^2.970 | c = 19.63 | 545 + 16.96·N | 7.19e-8 (N 257) | 0.142 s |
| TGV | 400 | 8 | 0.557 (0.407–1.12) | 0.411·Δt^2.945 | c = 14.35 | 184 + 13.65·N | 5.17e-11 (N 400) | 0.120 s |
| TGV | 2000 | 45 | 1.148 (1.13–1.21) | 1.39·Δt^3.038 | c = 20.75 | 411 + 17.90·N | 5.48e-8 (N 224) | 0.158 s |

Not a pure Δt³ law at window 400. The local order drifts from 3.0 to 2.8 as Δt shrinks, and e/Δt³ rises (KH 4.9 → 7.4, TGV 0.41 → 0.76). ARK3's cost per step also falls with Δt (KH 22.9 → 14.0 f-eq per step, Δt/h 25 → 1), because there are fewer GMRES iterations per solve. So c·N under-prices ARK3 at large ε and a + b·N is closer. At window 400 a "local" estimate is used where ours lies between two measured ARK3 runs: a log–log interpolation of ARK3 (ε, N) and (ε, f-eq) between the two bracketing measured runs. All ARK3 columns are ESTIMATES, not exact pairs.

Measured ARK3 window-400 ladder (for reference): KH Δt/h_RK3 25, 20, 14.8, 10, 5, 2.5, 1 → ε 4.53e-6, 2.29e-6, 9.03e-7, 2.80e-7, 3.95e-8, 5.70e-9, 4.19e-10; f-eq 367, 433, 571, 776, 1405, 2522, 5589. TGV Δt/h 40, 30.8, 25, 20, 10, 5, 2.5, 1 → ε 4.85e-6, 8.05e-7, 4.41e-7, 2.32e-7, 3.14e-8, 4.47e-9, 6.58e-10, 5.17e-11; f-eq 232, 297, 365, 421, 770, 1398, 2511, 5565.

## Our runs against ARK3 at equal error, per (case, window, arm, Δt) — ESTIMATE

Columns: f-eq total; start (C_start); f-eq excl. start (the headline); fallback steps / steps. Then ARK3 at our ε: N from the free fit, cost a + b·⌈N⌉; N and f-eq from local interpolation (window 400 only). Last two columns: ratios ours (excl. start) ÷ ARK3. Below 1 means we are cheaper.

| case | window | arm | N | Δt | Δt/h_RK3 | ε at T (rel l2) | f-eq total | start | f-eq excl. start | fallbacks / steps | ARK3 N (fit) | ARK3 f-eq (fit, a+bN) | ARK3 N (local) | ARK3 f-eq (local) | ratio vs fit | ratio vs local |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KH | 400 | A1 | 16 | 0.009586 | 25 | 3.958e-08 | 4654 | 1607 | 3047 | 13/13 | 81.1 | 1339 | 79.9 | 1403 | 2.28 | 2.17 |
| KH | 400 | A1 | 20 | 0.007669 | 20 | 6.781e-08 | 5680 | 1080 | 4600 | 14/17 | 67.3 | 1149 | 66.1 | 1192 | 4.00 | 3.86 |
| KH | 400 | A1 | 32 | 0.004793 | 12.5 | 4.299e-08 | 4063 | 656 | 3407 | 0/29 | 78.8 | 1298 | 77.6 | 1369 | 2.62 | 2.49 |
| KH | 400 | A1 | 40 | 0.003835 | 10 | 2.117e-08 | 3685 | 557 | 3128 | 0/37 | 100.9 | 1596 | 100.0 | 1696 | 1.96 | 1.84 |
| KH | 400 | A1 | 80 | 0.001917 | 5 | 3.987e-09 | 4316 | 371 | 3945 | 0/77 | 180.3 | 2681 | 181.4 | 2812 | 1.47 | 1.40 |
| KH | 400 | A1 | 160 | 0.0009586 | 2.5 | 1.078e-09 | 5545 | 277 | 5268 | 0/157 | 284.2 | 4091 | 287.1 | 4191 | 1.29 | 1.26 |
| KH | 400 | A2 | 16 | 0.009586 | 25 | 4.096e-08 | 5949 | 1607 | 4342 | 13/13 | 80.2 | 1325 | 79.0 | 1389 | 3.28 | 3.13 |
| KH | 400 | A2 | 20 | 0.007669 | 20 | 1.917e-08 | 7192 | 1080 | 6112 | 17/17 | 104.4 | 1651 | 103.6 | 1747 | 3.70 | 3.50 |
| KH | 400 | A2 | 32 | 0.004793 | 12.5 | 4.235e-08 | 5272 | 656 | 4616 | 1/29 | 79.2 | 1312 | 78.0 | 1375 | 3.52 | 3.36 |
| KH | 400 | A2 | 40 | 0.003835 | 10 | 2.054e-08 | 4948 | 557 | 4391 | 0/37 | 101.9 | 1610 | 101.1 | 1711 | 2.73 | 2.57 |
| KH | 400 | A2 | 80 | 0.001917 | 5 | 3.969e-09 | 6487 | 371 | 6116 | 0/77 | 180.6 | 2681 | 181.7 | 2816 | 2.28 | 2.17 |
| KH | 400 | A2 | 160 | 0.0009586 | 2.5 | 1.067e-09 | 9733 | 277 | 9457 | 0/157 | 285.2 | 4105 | 288.1 | 4203 | 2.30 | 2.25 |
| KH | 400 | A3 | 16 | 0.009586 | 25 | 3.834e-08 | 4568 | 5 | 4563 | 14/14 | 82.0 | 1352 | 80.8 | 1417 | 3.37 | 3.22 |
| KH | 400 | A3 | 20 | 0.007669 | 20 | 1.856e-08 | 6473 | 5 | 6467 | 18/18 | 105.6 | 1664 | 104.8 | 1765 | 3.89 | 3.66 |
| KH | 400 | A3 | 32 | 0.004793 | 12.5 | 4.400e-08 | 4586 | 5 | 4581 | 0/30 | 78.2 | 1298 | 77.0 | 1359 | 3.53 | 3.37 |
| KH | 400 | A3 | 40 | 0.003835 | 10 | 2.067e-08 | 4515 | 5 | 4510 | 0/38 | 101.7 | 1610 | 100.9 | 1708 | 2.80 | 2.64 |
| KH | 400 | A3 | 80 | 0.001917 | 5 | 3.978e-09 | 6209 | 5 | 6204 | 0/78 | 180.4 | 2681 | 181.5 | 2814 | 2.31 | 2.20 |
| KH | 400 | A3 | 160 | 0.0009586 | 2.5 | 1.068e-09 | 9530 | 5 | 9525 | 0/158 | 285.2 | 4105 | 288.1 | 4203 | 2.32 | 2.27 |
| KH | 400 | D | 50 | 0.003068 | 8 | 1.005e-08 | 4926 | 473 | 4453 | 47/47 | 130.7 | 2003 | 130.6 | 2124 | 2.22 | 2.10 |
| KH | 400 | D | 100 | 0.001534 | 4 | 2.070e-09 | 5864 | 337 | 5527 | 97/97 | 226.5 | 3305 | 228.3 | 3435 | 1.67 | 1.61 |
| KH | 400 | D | 200 | 0.0007669 | 2 | 4.647e-10 | 7644 | 263 | 7382 | 197/197 | 380.9 | 5393 | 385.8 | 5416 | 1.37 | 1.36 |
| KH | 400 | D | 400 | 0.0003835 | 1 | 1.416e-10 | 10690 | 235 | 10454 | 397/397 | 575.9 | 8038 | – | – | 1.30 | – |
| KH | 2000 | A1 | 130 | 0.005899 | 15.385 | 4.332e-08 | 22166 | 790 | 21376 | 23/127 | 302.8 | 5683 | – | – | 3.76 | – |
| KH | 2000 | A1 | 160 | 0.004793 | 12.5 | 4.192e-08 | 17259 | 656 | 16603 | 0/157 | 306.2 | 5751 | – | – | 2.89 | – |
| KH | 2000 | A1 | 200 | 0.003835 | 10 | 2.773e-08 | 16453 | 557 | 15896 | 0/197 | 351.9 | 6514 | – | – | 2.44 | – |
| KH | 2000 | A1 | 250 | 0.003068 | 8 | 1.904e-08 | 17449 | 473 | 16977 | 0/247 | 399.4 | 7328 | – | – | 2.32 | – |
| TGV | 400 | A1 | 16 | 0.0102 | 25 | 6.159e-08 | 3567 | 921 | 2646 | 0/13 | 33.9 | 648 | 31.7 | 628 | 4.08 | 4.21 |
| TGV | 400 | A1 | 20 | 0.00816 | 20 | 2.235e-08 | 2894 | 715 | 2179 | 0/17 | 47.8 | 839 | 45.1 | 855 | 2.60 | 2.55 |
| TGV | 400 | A1 | 32 | 0.0051 | 12.5 | 3.585e-09 | 2632 | 497 | 2135 | 0/29 | 89.0 | 1399 | 86.7 | 1496 | 1.53 | 1.43 |
| TGV | 400 | A1 | 40 | 0.00408 | 10 | 1.847e-09 | 2737 | 427 | 2310 | 0/37 | 111.4 | 1713 | 110.2 | 1832 | 1.35 | 1.26 |
| TGV | 400 | A1 | 80 | 0.00204 | 5 | 4.289e-10 | 3622 | 314 | 3308 | 0/77 | 183.0 | 2682 | 186.7 | 2871 | 1.23 | 1.15 |
| TGV | 400 | A1 | 160 | 0.00102 | 2.5 | 1.318e-10 | 5421 | 248 | 5173 | 0/157 | 273.1 | 3923 | 285.5 | 4152 | 1.32 | 1.25 |
| TGV | 400 | A2 | 16 | 0.0102 | 25 | 6.161e-08 | 4786 | 921 | 3865 | 0/13 | 33.9 | 648 | 31.7 | 628 | 5.96 | 6.15 |
| TGV | 400 | A2 | 20 | 0.00816 | 20 | 2.224e-08 | 3828 | 715 | 3113 | 0/17 | 47.9 | 839 | 45.2 | 856 | 3.71 | 3.64 |
| TGV | 400 | A2 | 32 | 0.0051 | 12.5 | 3.590e-09 | 3510 | 497 | 3013 | 0/29 | 88.9 | 1399 | 86.6 | 1496 | 2.15 | 2.01 |
| TGV | 400 | A2 | 40 | 0.00408 | 10 | 1.844e-09 | 3665 | 427 | 3238 | 0/37 | 111.5 | 1713 | 110.2 | 1833 | 1.89 | 1.77 |
| TGV | 400 | A2 | 80 | 0.00204 | 5 | 4.226e-10 | 4615 | 314 | 4301 | 0/77 | 183.9 | 2695 | 187.7 | 2884 | 1.60 | 1.49 |
| TGV | 400 | A2 | 160 | 0.00102 | 2.5 | 1.306e-10 | 6580 | 248 | 6332 | 0/157 | 273.9 | 3923 | 286.4 | 4163 | 1.61 | 1.52 |
| TGV | 400 | A3 | 16 | 0.0102 | 25 | 6.602e-08 | 4183 | 5 | 4177 | 0/14 | 33.1 | 648 | 30.9 | 615 | 6.44 | 6.79 |
| TGV | 400 | A3 | 20 | 0.00816 | 20 | 2.339e-08 | 3314 | 5 | 3309 | 0/18 | 47.1 | 839 | 44.4 | 843 | 3.94 | 3.93 |
| TGV | 400 | A3 | 32 | 0.0051 | 12.5 | 3.688e-09 | 3131 | 5 | 3125 | 0/30 | 88.1 | 1399 | 85.8 | 1483 | 2.23 | 2.11 |
| TGV | 400 | A3 | 40 | 0.00408 | 10 | 1.887e-09 | 3342 | 5 | 3337 | 0/38 | 110.6 | 1699 | 109.3 | 1820 | 1.96 | 1.83 |
| TGV | 400 | A3 | 80 | 0.00204 | 5 | 4.228e-10 | 4407 | 5 | 4402 | 0/78 | 183.8 | 2695 | 187.6 | 2884 | 1.63 | 1.53 |
| TGV | 400 | A3 | 160 | 0.00102 | 2.5 | 1.308e-10 | 6402 | 5 | 6397 | 0/158 | 273.9 | 3923 | 286.3 | 4162 | 1.63 | 1.54 |
| TGV | 400 | D | 16 | 0.0102 | 25 | 3.480e-08 | 3928 | 921 | 3007 | 13/13 | 41.1 | 757 | 38.6 | 747 | 3.97 | 4.03 |
| TGV | 400 | D | 32 | 0.0051 | 12.5 | 3.029e-09 | 3220 | 497 | 2723 | 29/29 | 94.2 | 1481 | 92.1 | 1575 | 1.84 | 1.73 |
| TGV | 400 | D | 50 | 0.003264 | 8 | 1.034e-09 | 3724 | 378 | 3346 | 47/47 | 135.7 | 2040 | 135.9 | 2188 | 1.64 | 1.53 |
| TGV | 400 | D | 100 | 0.001632 | 4 | 2.372e-10 | 4460 | 272 | 4188 | 97/97 | 223.7 | 3241 | 231.0 | 3455 | 1.29 | 1.21 |
| TGV | 400 | D | 200 | 0.000816 | 2 | 8.047e-11 | 5869 | 247 | 5622 | 197/197 | 322.9 | 4592 | 341.0 | 4844 | 1.22 | 1.16 |
| TGV | 400 | D | 400 | 0.000408 | 1 | 1.934e-11 | 10131 | 201 | 9930 | 397/397 | 524.1 | 7349 | – | – | 1.35 | – |
A3 and D are context only. A3 starts from exact reference history, so it is not deployable. D is the one-step order-4 member alone at piece size h = Δt. Every D step counts as a "fallback" by construction. ff_D KH N 16 and 32 failed (not shown).

## Trend: cost slope against error (consecutive rungs, window 400)

s = d ln(f-eq excl. start) / d ln(1/ε). The ratio ours ÷ ARK3 falls while s_ours < s_ARK3.

| case | arm | rungs N | observed order | s (ours) | f-eq per step (ours) | ARK3 s on the same ε range | ARK3 f-eq per step |
|---|---|---|---|---|---|---|---|
| KH | A1 | 40 → 80 | 2.41 | 0.139 | 78 → 49 | 0.30 | 19.4 → 17.6 |
| KH | A1 | 80 → 160 | 1.89 | 0.221 | 49 → 33 | 0.30 | 17.6 → 15.8 |
| KH | A2 | 80 → 160 | 1.89 | 0.332 | 77 → 59 | 0.30 | 17.6 → 15.8 |
| KH | D | 200 → 400 | 1.71 | 0.293 | 37 → 26 | 0.305 | 15.8 → 14.0 |
| TGV | A1 | 40 → 80 | 2.11 | 0.246 | 58 → 41 | 0.31 | 19.3 → 17.5 |
| TGV | A1 | 80 → 160 | 1.70 | 0.379 | 41 → 32 | 0.31 | 17.5 → 15.7 |
| TGV | A2 | 80 → 160 | 1.69 | 0.329 | 54 → 40 | 0.31 | 17.5 → 15.7 |
| TGV | D | 200 → 400 | 2.06 | 0.399 | 28 → 25 | 0.313 | 15.7 → 13.9 |

Reading. Our cost grows slowly with accuracy only because our per-step cost is still falling (fewer passes per step at small Δt). Our per-step cost is already 2.1–2.3× ARK3's (33 against 15.8 f-eq). With our order near 2, we need about 0.55× ARK3's steps at equal error. Once the per-step cost stops falling (D shows it: 28 → 25 f-eq per step on TGV), s → 1/order ≈ 0.5 > 0.31, and ARK3 pulls away again. TGV A1 already shows this between N 80 and 160 (the ratio goes from 1.15 back up to 1.25).

## Crossover estimate per case (ESTIMATE; ours measured, ARK3 fitted / interpolated)

| case | best measured ratio (A1, excl. start) | at ε | trend of the last pair | crossover ε |
|---|---|---|---|---|
| KH 64³ | 1.26 (vs local) / 1.29 (vs fit) | 1.08e-9 (Δt/h_RK3 2.5) | still falling: ratio ∝ ε^0.08 | naive extrapolation ≈ 5e-11, inside 2× the reference's own error (3.2e-11 at T): not measurable. Our per-step cost is flattening (D at Δt/h 1: ratio 1.30 vs fit), so most likely there is no crossover. |
| TGV 64³ | 1.15 (vs local) / 1.23 (vs fit) | 4.29e-10 (Δt/h_RK3 5) | rising: 1.15 → 1.25 at 1.32e-10 | none. The minimum is about 1.15 at ε ≈ 4e-10. (D: 1.16 at 8.0e-11, then 1.35 vs fit at 1.9e-11.) |

Window 2000 (KH A1 only so far): the ratio falls 3.8 → 2.3 (vs fit) from ε 4.3e-8 to 1.9e-8. It is the same mechanism, but far from 1 because these rungs sit at Δt/h_RK3 8–15, above the window-400 low-error rungs.

What-if (hypothetical; lever 5): order 4 from the Δt/h_RK3 = 5 rung to the 2.5 rung, at today's measured cost of the Δt/h_RK3 = 2.5 run:

| case | ε (hypothetical) | our f-eq | ARK3 N (local order 2.85 beyond N 400) | ARK3 f-eq ≈ 13.9 per step | ratio |
|---|---|---|---|---|---|
| KH | 3.99e-9 / 16 = 2.5e-10 | 5,268 | ≈ 480 | ≈ 6,700 | ≈ 0.79 |
| TGV | 4.29e-10 / 16 = 2.7e-11 | 5,173 | ≈ 505 | ≈ 7,000 | ≈ 0.74 |

## ARK3 runs the campaign job must do: exact equal-error pairs for our A1 / A2 rungs

Rule (spec): N* = smallest ARK3 N with ε_ARK3(T) ≤ ε_ours, and N* − 1 measured and missing. No interpolation. Predicted N* is from the local interpolation (window 400) or the free fit plus 1 (window 2000, where the fit under-predicts the two known exact N* by 1–2). Stored ARK3 errors are not monotone in N at the 1e-3 relative level (KH 215 → 216), so both members of the pair must be measured. Pre-registered set per rung: N*pred − 2 … N*pred + 2, then step outward by 1 until a meet/miss pair exists. Duplicates across rungs run once.

| case | window | arm | our N | ε ours | ARK3 N*pred | runs |
|---|---|---|---|---|---|---|
<<<<<<< HEAD
| KH | 400 | A1 | 16 | 3.958e-08 | 80 | 78–82 |
| KH | 400 | A1 | 20 | 6.781e-08 | 67 | 65–69 |
| KH | 400 | A1 | 32 | 4.299e-08 | 78 | 76–80 |
| KH | 400 | A1 | 40 | 2.117e-08 | 100 | 98–102 |
| KH | 400 | A1 | 80 | 3.987e-09 | 182 | 180–184 |
| KH | 400 | A1 | 160 | 1.078e-09 | 288 | 286–290 |
| KH | 400 | A2 | 16 | 4.096e-08 | 79 | 77–81 |
| KH | 400 | A2 | 20 | 1.917e-08 | 104 | 102–106 |
| KH | 400 | A2 | 32 | 4.235e-08 | 79 | 77–81 |
| KH | 400 | A2 | 40 | 2.054e-08 | 102 | 100–104 |
| KH | 400 | A2 | 80 | 3.969e-09 | 182 | 180–184 |
| KH | 400 | A2 | 160 | 1.067e-09 | 289 | 287–291 |
| KH | 2000 | A1 | 130 | 4.332e-08 | 304 | 302–306 |
| KH | 2000 | A1 | 160 | 4.192e-08 | 308 | 306–310 |
| KH | 2000 | A1 | 200 | 2.773e-08 | 353 | 351–355 |
| KH | 2000 | A1 | 250 | 1.904e-08 | 401 | 399–403 |
| TGV | 400 | A1 | 16 | 6.159e-08 | 32 | 30–34 |
| TGV | 400 | A1 | 20 | 2.235e-08 | 46 | 44–48 |
| TGV | 400 | A1 | 32 | 3.585e-09 | 87 | 85–89 |
| TGV | 400 | A1 | 40 | 1.847e-09 | 111 | 109–113 |
| TGV | 400 | A1 | 80 | 4.289e-10 | 187 | 185–189 |
| TGV | 400 | A1 | 160 | 1.318e-10 | 286 | 284–288 |
| TGV | 400 | A2 | 16 | 6.161e-08 | 32 | 30–34 |
| TGV | 400 | A2 | 20 | 2.224e-08 | 46 | 44–48 |
| TGV | 400 | A2 | 32 | 3.59e-09 | 87 | 85–89 |
| TGV | 400 | A2 | 40 | 1.844e-09 | 111 | 109–113 |
| TGV | 400 | A2 | 80 | 4.226e-10 | 188 | 186–190 |
| TGV | 400 | A2 | 160 | 1.306e-10 | 287 | 285–289 |
=======
| KH | 400 | A1 | 16 | 3.958e-08 | 80 | 78�82 |
| KH | 400 | A1 | 20 | 6.781e-08 | 67 | 65�69 |
| KH | 400 | A1 | 32 | 4.299e-08 | 78 | 76�80 |
| KH | 400 | A1 | 40 | 2.117e-08 | 100 | 98�102 |
| KH | 400 | A1 | 80 | 3.987e-09 | 182 | 180�184 |
| KH | 400 | A1 | 160 | 1.078e-09 | 288 | 286�290 |
| KH | 400 | A2 | 16 | 4.096e-08 | 79 | 77�81 |
| KH | 400 | A2 | 20 | 1.917e-08 | 104 | 102�106 |
| KH | 400 | A2 | 32 | 4.235e-08 | 79 | 77�81 |
| KH | 400 | A2 | 40 | 2.054e-08 | 102 | 100�104 |
| KH | 400 | A2 | 80 | 3.969e-09 | 182 | 180�184 |
| KH | 400 | A2 | 160 | 1.067e-09 | 289 | 287�291 |
| KH | 2000 | A1 | 130 | 4.332e-08 | 304 | 302�306 |
| KH | 2000 | A1 | 160 | 4.192e-08 | 308 | 306�310 |
| KH | 2000 | A1 | 200 | 2.773e-08 | 353 | 351�355 |
| KH | 2000 | A1 | 250 | 1.904e-08 | 401 | 399�403 |
| TGV | 400 | A1 | 16 | 6.159e-08 | 32 | 30�34 |
| TGV | 400 | A1 | 20 | 2.235e-08 | 46 | 44�48 |
| TGV | 400 | A1 | 32 | 3.585e-09 | 87 | 85�89 |
| TGV | 400 | A1 | 40 | 1.847e-09 | 111 | 109�113 |
| TGV | 400 | A1 | 80 | 4.289e-10 | 187 | 185�189 |
| TGV | 400 | A1 | 160 | 1.318e-10 | 286 | 284�288 |
| TGV | 400 | A2 | 16 | 6.161e-08 | 32 | 30�34 |
| TGV | 400 | A2 | 20 | 2.224e-08 | 46 | 44�48 |
| TGV | 400 | A2 | 32 | 3.59e-09 | 87 | 85�89 |
| TGV | 400 | A2 | 40 | 1.844e-09 | 111 | 109�113 |
| TGV | 400 | A2 | 80 | 4.226e-10 | 188 | 186�190 |
| TGV | 400 | A2 | 160 | 1.306e-10 | 287 | 285�289 |
>>>>>>> origin/hermes-test-1d-20261207
| TGV | 2000 | A1 | 200/160/130/100/80 | pending (27843588 part C) | ⌈2000·h_RK3 / (ε/1.39)^(1/3.038)⌉ + 1 (e.g. ε 5e-8 → 230, 2e-8 → 311, 1e-8 → 391) | N*pred ± 2 |
| KH, TGV | 2000 | A2 | — | not run by 27843588 | the campaign must run A2 at window 2000 first; same rule (KH: 2.23·Δt^2.970) | N*pred ± 2 |

Union of the runs already defined (A1/A2 window 400, A1 KH window 2000):

| case | window | distinct ARK3 N | steps | GPU-h (0.15 s/step + 10 s/run, L40S) |
|---|---|---|---|---|
| KH | 400 | 32: 65–69, 76–82, 98–106, 180–184, 286–291 | 4,447 | 0.27 |
| TGV | 400 | 32: 30–34, 44–48, 85–89, 109–113, 185–190, 284–289 | 4,224 | 0.27 |
| KH | 2000 | 19: 302–310, 351–355, 399–403 | 6,524 | 0.33 |
| **total** | | 83 runs | 15,195 | **≈ 0.86** |

Pending rows: TGV A1 at window 2000 (5 rungs × 5 runs × about 300–400 steps) adds about 0.35 GPU-h. A2 at window 2000 for both cases adds about 0.7 GPU-h of ARK3. The ARK3 total for lever 1 is at most about 2 GPU-h. Wall basis: the median timed wall of the window-400 ARK3 runs is 0.118–0.120 s per step. The single wall of the window-2000 stored runs is 0.142–0.158 s per step. The cold first run adds 3–75 s (JIT), which the 10 s per run covers except at N 400. ARK3 runs completed down to 5e-11 (TGV, N 400), so nothing in this set is near ARK3's failure region (N ≤ 66 KH, N ≤ 50 TGV at window 2000).

## Caveats

- Every equal-error number above is an ESTIMATE. The only exact pairs are the two from job 27728303. The run list above exists to replace these estimates with exact pairs.
- The window-400 reference identity (job 27632634 against ours) is from the job texts (same start state, same T, RK3 h/4 references from the E31 base states). It was not byte-compared. Both own errors are ≥ 30× below every ε used here.
- Job 27843588 was still running. Its own report had not been produced, so my f-eq is a re-pricing with the job's code path and tables (verified identical on the earlier rows).
- Scripts and intermediate tables: session scratchpad `…/scratchpad/r3/` (price.py, analyze.py, crossover.py, rows.json). Not part of the repo.

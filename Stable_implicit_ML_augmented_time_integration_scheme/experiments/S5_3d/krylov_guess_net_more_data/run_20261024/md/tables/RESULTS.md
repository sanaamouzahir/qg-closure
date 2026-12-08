# Krylov initial-guess network retrained on more data (krylov_guess_net_more_data_20261024)

DEPARTURE: Newton-Krylov inside the three-step step departs from the 22 Oct 'no Newton anywhere' rule; Sanaa approved it for this pilot only.

ONE change vs job 26659970: training-set size 34 -> ~206 samples (same cases, rungs, net, target, seat); every arm trained to plateau with the same optimizer-step budget.

Scheme everywhere: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov inner iteration (GCRO(10), inner tolerance 3e-3 relative to |b|, heat-only preconditioner 2 multigrid cycles per pole, stop E1 + guard 1e-3 + stall2g). 64^3, dx = 1/64, upwind-5 linear weights, dt = M h_RK3. Taylor-Green = TEST split (never trained on, never used for selection or stopping).

## 1. New training data (per case, M)

| case | M (eff) | acoustic CFL | window (h_RK3) | recorded from | steps | recorded steps | GB | status | NK it/step | vectors/it | fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KHr_64 | 20 (20) | 0.98 | 800 | 200 | 37 | 30 | 4.09 | ok | 2 | 10.5 | 0 |
| KHr_64 | 25 (25) | 1.22 | 800 | 200 | 29 | 24 | 3.27 | ok | 2 | 14.4 | 0 |
| KHr_64 | 30 (29.63) | 1.45 | 800 | 200 | 24 | 20 | 2.73 | ok | 2 | 19.3 | 0 |
| KHr_64 | 35 (34.78) | 1.70 | 800 | 200 | 20 | 17 | 2.32 | ok | 2 | 26.9 | 0 |
| KHr_64 | 40 (40) | 1.96 | 800 | 200 | 17 | 15 | 2.04 | ok | 2 | 37.3 | 0 |

## 2. A-priori, per arm x set x (case, M): median [min, max] over samples

e_dup = |u* - u_k - dup_k| / |u* - u_k| (Picard increment as the guess, no net); e_net = the same with the net; target recovered = 1 - |y - y_hat| / |y|.

### guess_net_old_34_samples_trained_to_plateau (the 34 samples of 23 Oct): 34 train samples (34 of 23 Oct), 48 val, 26 test; best val 0.00522 at epoch 510 of 556 (cap 556); plateau REACHED (val gain 0.0089 over the last 20% of epochs)

| set | case | M | n | e_dup | e_net | target recovered |
|---|---|---|---|---|---|---|
| train | KHr_64 | 20 | 14 | 0.747 [0.592, 1.02] | 0.736 [0.579, 0.994] | 0.228 [0.157, 0.274] |
| train | KHr_64 | 25 | 10 | 0.908 [0.668, 1.23] | 0.898 [0.646, 1.21] | 0.226 [0.173, 0.396] |
| train | KHr_64 | 35 | 6 | 1.11 [0.743, 1.69] | 1.08 [0.715, 1.65] | 0.265 [0.187, 0.391] |
| train | KHr_64 | 40 | 4 | 1.28 [0.855, 1.95] | 1.25 [0.823, 1.92] | 0.260 [0.181, 0.352] |
| val | KHr_64 | 30 | 48 | 1.16 [0.534, 1.65] | 1.13 [0.554, 1.64] | 0.232 [0.065, 0.423] |
| test | TGVL_64 (test) | 20 | 14 | 0.685 [0.636, 0.805] | 0.941 [0.773, 1.11] | -0.426 [-1.017, -0.092] |
| test | TGVL_64 (test) | 30 | 8 | 0.96 [0.893, 1.19] | 1.18 [1.12, 1.33] | -0.188 [-0.471, -0.086] |
| test | TGVL_64 (test) | 40 | 4 | 1.33 [1.12, 1.53] | 1.47 [1.27, 1.67] | -0.131 [-0.186, -0.069] |

### guess_net_half_of_data_trained_to_plateau (half of the data): 122 train samples (34 of 23 Oct), 48 val, 26 test; best val 0.00477 at epoch 151 of 162 (cap 162); plateau REACHED (val gain 0.0198 over the last 20% of epochs)

| set | case | M | n | e_dup | e_net | target recovered |
|---|---|---|---|---|---|---|
| train | KHr_64 | 20 | 44 | 0.694 [0.197, 1.97] | 0.713 [0.222, 1.98] | 0.166 [-0.003, 0.306] |
| train | KHr_64 | 25 | 34 | 0.93 [0.269, 1.59] | 0.917 [0.355, 1.66] | 0.208 [0.083, 0.344] |
| train | KHr_64 | 35 | 24 | 1.37 [0.743, 1.75] | 1.28 [0.732, 1.75] | 0.267 [0.192, 0.375] |
| train | KHr_64 | 40 | 20 | 1.62 [0.855, 1.98] | 1.51 [0.836, 1.96] | 0.249 [0.193, 0.359] |
| val | KHr_64 | 30 | 48 | 1.16 [0.534, 1.65] | 1.1 [0.565, 1.67] | 0.266 [0.134, 0.385] |
| test | TGVL_64 (test) | 20 | 14 | 0.685 [0.636, 0.805] | 1.03 [0.77, 1.46] | -0.559 [-1.420, -0.087] |
| test | TGVL_64 (test) | 30 | 8 | 0.96 [0.893, 1.19] | 1.3 [1.11, 1.4] | -0.267 [-0.700, -0.082] |
| test | TGVL_64 (test) | 40 | 4 | 1.33 [1.12, 1.53] | 1.52 [1.41, 1.66] | -0.182 [-0.331, -0.066] |

### guess_net_all_data_trained_to_plateau (all the data): 206 train samples (34 of 23 Oct), 48 val, 26 test; best val 0.00447 at epoch 96 of 97 (cap 97); plateau NOT reached (val gain 0.13 over the last 20% of epochs)

| set | case | M | n | e_dup | e_net | target recovered |
|---|---|---|---|---|---|---|
| train | KHr_64 | 20 | 74 | 0.685 [0.175, 1.97] | 0.672 [0.299, 2.02] | 0.194 [-0.105, 0.319] |
| train | KHr_64 | 25 | 58 | 0.909 [0.269, 1.86] | 0.838 [0.416, 1.99] | 0.253 [0.035, 0.405] |
| train | KHr_64 | 35 | 40 | 1.37 [0.743, 1.79] | 1.07 [0.644, 1.48] | 0.258 [0.188, 0.433] |
| train | KHr_64 | 40 | 34 | 1.6 [0.855, 1.98] | 1.22 [0.735, 1.57] | 0.239 [0.181, 0.414] |
| val | KHr_64 | 30 | 48 | 1.16 [0.534, 1.65] | 0.907 [0.59, 1.73] | 0.275 [0.119, 0.436] |
| test | TGVL_64 (test) | 20 | 14 | 0.685 [0.636, 0.805] | 1.11 [0.783, 1.92] | -0.664 [-1.636, -0.090] |
| test | TGVL_64 (test) | 30 | 8 | 0.96 [0.893, 1.19] | 1.37 [1.12, 1.71] | -0.322 [-0.824, -0.081] |
| test | TGVL_64 (test) | 40 | 4 | 1.33 [1.12, 1.53] | 1.62 [1.58, 1.67] | -0.234 [-0.459, -0.059] |

**Pre-registered data-volume verdict:** PLATEAU NOT REACHED for all the data (val gain 13.0% over the last 20% of epochs): its numbers are not an underfitting verdict; val KH M30 target recovered: old 34 0.232 -> all data 0.275 (gain +0.044); DATA: partial effect (between the pre-registered bounds); training length: the 23 Oct net (300 epochs) recovered 0.214 at KH M30, the same 34 samples to plateau 0.232 (+0.018)

## 3. In-loop, per (case, M, arm)

No guess and the all-data net from this job; the Picard-increment guess from job 26659970 (counts are deterministic; checked by the reproduction gate). Steady wall = mean three-step step wall (steps >= 2) / M_eff, divided by RK3 at h_RK3 on this job's node.

| case | M (eff) | CFL | arm | status | fallbacks | NK it/step | vectors/it | r0 median (k=0; k=1) | actions/step | error at T | error / no guess | steady wall/h / RK3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KHr_64 | 30 (28.57) | 1.40 | no guess | ok | 0 | 2 | 17.1 | - (-; -) | 2.25 | 3.46e-06 | 1.0000 | 4.39 |
| KHr_64 | 30 (28.57) | 1.40 | Picard increment (job 26659970) | ok | 0 | 2 | 16.8 | 0.831 (1.14; 0.528) | 4.25 | 3.46e-06 | 1.0000 | - |
| KHr_64 | 30 (28.57) | 1.40 | Picard increment + net | ok | 0 | 2 | 18.9 | 1.75 (2.05; 1.27) | 4.25 | 3.46e-06 | 1.0000 | 5.15 |
| KHr_64 | 40 (40) | 1.96 | no guess | ok | 0 | 2 | 34.8 | - (-; -) | 2.5 | 9.23e-06 | 1.0000 | 6.98 |
| KHr_64 | 40 (40) | 1.96 | Picard increment (job 26659970) | ok | 0 | 2 | 35.2 | 1.03 (1.55; 0.48) | 4.5 | 9.23e-06 | 1.0002 | - |
| KHr_64 | 40 (40) | 1.96 | Picard increment + net | ok | 0 | 2 | 41 | 2.59 (3.66; 1.49) | 4.5 | 9.23e-06 | 0.9999 | 8.69 |
| TGVL_64 (test) | 30 (28.57) | 1.01 | no guess | ok | 0 | 2 | 10.4 | - (-; -) | 2.25 | 2.07e-07 | 1.0000 | 2.78 |
| TGVL_64 (test) | 30 (28.57) | 1.01 | Picard increment (job 26659970) | ok | 0 | 2 | 9.62 | 0.656 (0.712; 0.45) | 4.25 | 2.07e-07 | 1.0006 | - |
| TGVL_64 (test) | 30 (28.57) | 1.01 | Picard increment + net | ok | 0 | 2 | 11.6 | 3.91 (1.32; 7.02) | 4.25 | 2.07e-07 | 1.0002 | 3.31 |
| TGVL_64 (test) | 40 (40) | 1.41 | no guess | ok | 0 | 2 | 16.5 | - (-; -) | 2.5 | 6.02e-07 | 1.0000 | 3.04 |
| TGVL_64 (test) | 40 (40) | 1.41 | Picard increment (job 26659970) | ok | 0 | 2 | 17 | 0.705 (1.07; 0.345) | 4.5 | 6.03e-07 | 1.0014 | - |
| TGVL_64 (test) | 40 (40) | 1.41 | Picard increment + net | ok | 0 | 2 | 20.5 | 5.49 (2.3; 9.16) | 4.5 | 6.02e-07 | 1.0007 | 3.96 |

**Pre-registered in-loop verdict:** KILL: median r0 of the net guess 1.75 > 0.3 at KHr_64 M=30; vectors/iteration base 17.1, dup 16.8, net 18.9 (net vs base +10%); ATTRIBUTION KILL: the net saves no vectors beyond the no-net dup guess; REPRODUCTION GATE PASS: no guess KH M30 vectors/iteration 17.1 vs 17.1 (job 26659970), error at T 3.46e-06 vs 3.46e-06

Footnote (aggregate, after the full tables): see the per-sample appendix PER_SAMPLE_A_PRIORI.md.


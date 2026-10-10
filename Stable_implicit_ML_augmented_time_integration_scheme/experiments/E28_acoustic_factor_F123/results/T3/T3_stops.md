# E28 T3: every early stop / failed step / capped step (weight set optionB)

Mechanism of the failing step: non-finite (u or G non-finite) / floor (stall floor > 1e-3 G0 -> the ruled rule fails the step) / pass cap (10 passes without acceptance); contributing: inner-cap passes (GCRO hit 100) and guard refusals (E1 would have accepted but |G| > 1e-3 G0).  Capped-but-completed cells are listed too.

| state | arm | CFL | M | status | mechanism | step | passes | inner its per pass | G/G0 per pass | e_est per pass | floor/G0 | guard refusals |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave_rest_h0 | H | 8 | 8.9 | failed at step 3: floor | capped pass(es) [earlier step] | 2 | 5 | [100, 34, 4, 47, 17] | 1.2e-01 2.8e-02 2.2e-03 1.1e-03 8.6e-05 | 2.5e-02 1.3e-02 1.2e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_rest_h0 | H | 8 | 8.9 | failed at step 3: floor | floor: stall at 2.0e-03 G0 + inner cap + guard refused E1 x2 | 3 | 4 | [100, 36, 6, 100] | 1.2e-01 4.3e-02 2.0e-03 3.9e-03 | 3.0e-02 1.3e-02 1.2e-02 1.2e-02 | 2.0e-03 | 2 |
| wave_rest_h0 | H | 16 | 17.8 | failed at step 2: floor | floor: stall at 8.7e-03 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 33, 5, 57] | 4.2e-01 1.6e-01 8.7e-03 1.9e-02 | 4.5e-01 1.7e-01 1.3e-01 1.3e-01 | 8.7e-03 | 2 |
| wave_rest_h0 | H | 32 | 35.6 | failed at step 1: floor | floor: stall at 3.3e-03 G0 + guard refused E1 x3 | 1 | 4 | [74, 20, 28, 25] | 1.0e-01 3.2e-02 3.3e-03 1.0e-02 | 1.8e+00 1.7e+00 1.7e+00 1.7e+00 | 3.3e-03 | 3 |
| wave_rest_h0 | F1 | 32 | 35.6 | failed at step 8: non-finite | non-finite | 8 | 2 | [38, 61] | 2.4e-01 - | 9.9e+01 - | - | 0 |
| wave_rest_h0 | F2 | 32 | 35.6 | failed at step 7: floor | floor: stall at 6.7e-02 G0 | 7 | 2 | [45, 56] | 7.4e-02 6.7e-02 | 1.4e+01 7.3e+00 | 6.7e-02 | 0 |
| wave_rest_h0 | F3adk2F1 | 32 | 35.6 | failed at step 8: floor | floor: stall at 1.4e-01 G0 | 8 | 2 | [42, 41] | 1.4e-01 1.4e-01 | 2.0e+01 5.9e+00 | 1.4e-01 | 0 |
| wave_rest_h0 | F3adk2F2 | 32 | 35.6 | failed at step 7: floor | floor: stall at 6.2e-02 G0 | 7 | 2 | [44, 43] | 6.7e-02 6.2e-02 | 9.4e+00 8.9e-01 | 6.2e-02 | 0 |
| wave_rest_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.8e-02 G0 | 1 | 3 | [3, 8, 6] | 3.3e-02 1.8e-02 2.4e-02 | 1.2e-04 1.2e-04 1.7e-04 | 1.8e-02 | 0 |
| wave_rest_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+01) | 1 | 2 | [42, 31] | 6.8e-01 1.1e+01 | 1.0e-02 4.4e-03 | 6.8e-01 | 0 |
| wave_rest_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [34] | 2.3e+00 | 1.6e-01 | 2.3e+00 | 0 |
| wave_rest_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 6.6e+00) | 1 | 1 | [45] | 6.6e+00 | 1.4e+00 | 6.6e+00 | 0 |
| wave_rest_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.9e+00) | 1 | 1 | [34] | 3.9e+00 | 1.0e+01 | 3.9e+00 | 0 |
| wave_rest_h30 | H+nokept | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+00) | 1 | 2 | [42, 62] | 6.8e-01 4.0e+00 | 1.0e-02 4.0e-03 | 6.8e-01 | 0 |
| wave_rest_h30 | H+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [34] | 2.3e+00 | 1.6e-01 | 2.3e+00 | 0 |
| wave_rest_h30 | H+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 6.6e+00) | 1 | 1 | [45] | 6.6e+00 | 1.4e+00 | 6.6e+00 | 0 |
| wave_rest_h30 | H+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.9e+00) | 1 | 1 | [34] | 3.9e+00 | 1.0e+01 | 3.9e+00 | 0 |
| wave_rest_h30 | H+recompute | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.8e-02 G0 | 1 | 3 | [3, 8, 6] | 3.3e-02 1.8e-02 2.4e-02 | 1.2e-04 1.2e-04 1.7e-04 | 1.8e-02 | 0 |
| wave_rest_h30 | H+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 8.7e+00) | 1 | 2 | [42, 33] | 6.8e-01 8.7e+00 | 1.0e-02 1.2e-03 | 6.8e-01 | 0 |
| wave_rest_h30 | H+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [34] | 2.3e+00 | 1.6e-01 | 2.3e+00 | 0 |
| wave_rest_h30 | H+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 6.6e+00) | 1 | 1 | [45] | 6.6e+00 | 1.4e+00 | 6.6e+00 | 0 |
| wave_rest_h30 | H+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.9e+00) | 1 | 1 | [34] | 3.9e+00 | 1.0e+01 | 3.9e+00 | 0 |
| wave_rest_h30 | H+cs | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.8e-02 G0 | 1 | 3 | [3, 8, 6] | 3.3e-02 1.8e-02 2.5e-02 | 1.2e-04 1.2e-04 1.7e-04 | 1.8e-02 | 0 |
| wave_rest_h30 | H+cs | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+01) | 1 | 2 | [39, 36] | 8.0e-01 1.2e+01 | 1.0e-02 1.4e-03 | 8.0e-01 | 0 |
| wave_rest_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+00) | 1 | 2 | [56, 12] | 6.9e-01 1.0e+00 | 5.9e-03 5.7e-03 | 6.9e-01 | 0 |
| wave_rest_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.5e+00) | 1 | 1 | [58] | 1.5e+00 | 1.5e-01 | 1.5e+00 | 0 |
| wave_rest_h30 | F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.9e+00) | 1 | 1 | [63] | 2.9e+00 | 1.4e+00 | 2.9e+00 | 0 |
| wave_rest_h30 | F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+01) | 1 | 1 | [61] | 1.4e+01 | 1.1e+01 | 1.4e+01 | 0 |
| wave_rest_h30 | F2 | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.3e-01 G0 + guard refused E1 x1 | 1 | 2 | [46, 26] | 2.3e-01 9.3e-01 | 3.1e-03 3.0e-03 | 2.3e-01 | 1 |
| wave_rest_h30 | F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+01) | 1 | 1 | [62] | 1.4e+01 | 1.3e-01 | 1.4e+01 | 0 |
| wave_rest_h30 | F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.6e+00) | 1 | 1 | [62] | 4.6e+00 | 1.3e+00 | 4.6e+00 | 0 |
| wave_rest_h30 | F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.3e+01) | 1 | 1 | [68] | 1.3e+01 | 9.8e+00 | 1.3e+01 | 0 |
| wave_rest_h30 | F3adk2F1 | 1 | 33.3 | failed at step 1: floor | floor: stall at 7.9e-03 G0 | 1 | 2 | [1, 3] | 7.9e-03 8.7e-03 | 1.3e-05 9.2e-06 | 7.9e-03 | 0 |
| wave_rest_h30 | F3adk2F1 | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.6e-03 G0 | 1 | 2 | [2, 6] | 7.9e-03 7.6e-03 | 1.5e-04 1.5e-04 | 7.6e-03 | 0 |
| wave_rest_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+00) | 1 | 2 | [50, 19] | 2.1e-01 1.2e+00 | 3.0e-03 2.5e-03 | 2.1e-01 | 0 |
| wave_rest_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+00) | 1 | 1 | [61] | 4.0e+00 | 9.3e-02 | 4.0e+00 | 0 |
| wave_rest_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+00) | 1 | 1 | [64] | 1.4e+00 | 1.3e+00 | 1.4e+00 | 0 |
| wave_rest_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.4e+00) + guard refused E1 x1 | 1 | 2 | [66, 12] | 7.1e-01 4.4e+00 | 1.1e+01 1.1e+01 | 7.1e-01 | 1 |
| wave_rest_h30 | F3adk2F1+nokept | 1 | 33.3 | failed at step 1: floor | floor: stall at 7.9e-03 G0 | 1 | 2 | [1, 3] | 7.9e-03 8.6e-03 | 1.3e-05 9.2e-06 | 7.9e-03 | 0 |
| wave_rest_h30 | F3adk2F1+nokept | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.5e-03 G0 | 1 | 2 | [2, 6] | 7.9e-03 7.5e-03 | 1.5e-04 1.5e-04 | 7.5e-03 | 0 |
| wave_rest_h30 | F3adk2F1+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-01 G0 | 1 | 2 | [50, 31] | 2.1e-01 3.0e-01 | 3.0e-03 1.5e-03 | 2.1e-01 | 0 |
| wave_rest_h30 | F3adk2F1+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+00) | 1 | 1 | [61] | 4.0e+00 | 9.3e-02 | 4.0e+00 | 0 |
| wave_rest_h30 | F3adk2F1+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+00) | 1 | 1 | [64] | 1.4e+00 | 1.3e+00 | 1.4e+00 | 0 |
| wave_rest_h30 | F3adk2F1+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) + guard refused E1 x1 | 1 | 2 | [66, 78] | 7.1e-01 2.3e+00 | 1.1e+01 1.1e+01 | 7.1e-01 | 1 |
| wave_rest_h30 | F3adk2F1+recompute | 1 | 33.3 | failed at step 1: floor | floor: stall at 7.9e-03 G0 | 1 | 2 | [1, 3] | 7.9e-03 8.7e-03 | 1.3e-05 9.2e-06 | 7.9e-03 | 0 |
| wave_rest_h30 | F3adk2F1+recompute | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.6e-03 G0 | 1 | 2 | [2, 6] | 7.9e-03 7.6e-03 | 1.5e-04 1.5e-04 | 7.6e-03 | 0 |
| wave_rest_h30 | F3adk2F1+recompute | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-01 G0 | 1 | 2 | [50, 18] | 2.1e-01 9.6e-01 | 3.0e-03 2.4e-03 | 2.1e-01 | 0 |
| wave_rest_h30 | F3adk2F1+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+00) | 1 | 1 | [61] | 4.0e+00 | 9.3e-02 | 4.0e+00 | 0 |
| wave_rest_h30 | F3adk2F1+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+00) | 1 | 1 | [64] | 1.4e+00 | 1.3e+00 | 1.4e+00 | 0 |
| wave_rest_h30 | F3adk2F1+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.5e+00) + guard refused E1 x1 | 1 | 2 | [66, 11] | 7.1e-01 3.5e+00 | 1.1e+01 1.1e+01 | 7.1e-01 | 1 |
| wave_rest_h30 | F3adk2F2 | 1 | 33.3 | failed at step 1: floor | floor: stall at 8.0e-03 G0 | 1 | 2 | [1, 3] | 8.0e-03 8.7e-03 | 1.3e-05 9.2e-06 | 8.0e-03 | 0 |
| wave_rest_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: floor | floor: stall at 6.0e-01 G0 | 1 | 2 | [49, 13] | 6.0e-01 7.2e-01 | 5.9e-03 2.3e-03 | 6.0e-01 | 0 |
| wave_rest_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+01) | 1 | 1 | [61] | 1.7e+01 | 1.9e-01 | 1.7e+01 | 0 |
| wave_rest_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.0e+00) | 1 | 1 | [62] | 3.0e+00 | 1.4e+00 | 3.0e+00 | 0 |
| wave_rest_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) + guard refused E1 x1 | 1 | 2 | [59, 15] | 8.5e-01 2.2e+00 | 1.0e+01 1.0e+01 | 8.5e-01 | 1 |
| wave_rest_h30 | F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 5.1e-01 G0 + guard refused E1 x1 | 1 | 2 | [56, 13] | 5.1e-01 9.3e-01 | 1.5e-03 1.0e-03 | 5.1e-01 | 1 |
| wave_rest_h30 | F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+00) | 1 | 1 | [61] | 2.7e+00 | 8.3e-02 | 2.7e+00 | 0 |
| wave_rest_h30 | F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 4.3e-01 G0 | 1 | 2 | [49, 20] | 4.3e-01 7.2e-01 | 4.1e-03 3.0e-03 | 4.3e-01 | 0 |
| wave_rest_h30 | F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+01) | 1 | 1 | [47] | 1.2e+01 | 1.1e-01 | 1.2e+01 | 0 |
| wave_rest_h30 | F3adk2F1S6+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 8.0e-03 G0 | 1 | 2 | [1, 3] | 8.0e-03 8.7e-03 | 1.3e-05 9.2e-06 | 8.0e-03 | 0 |
| wave_rest_h30 | F3adk2F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.3e-01 G0 | 1 | 2 | [43, 20] | 2.3e-01 3.4e-01 | 1.3e-03 2.5e-03 | 2.3e-01 | 0 |
| wave_rest_h30 | F3adk2F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.8e+00) | 1 | 1 | [67] | 5.8e+00 | 1.6e-01 | 5.8e+00 | 0 |
| wave_rest_h30 | F3adk2F2S6+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 8.0e-03 G0 | 1 | 2 | [1, 3] | 8.0e-03 8.7e-03 | 1.3e-05 9.2e-06 | 8.0e-03 | 0 |
| wave_rest_h30 | F3adk2F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.8e+00) | 1 | 2 | [40, 30] | 3.0e-01 1.8e+00 | 2.7e-03 3.2e-03 | 3.0e-01 | 0 |
| wave_rest_h30 | F3adk2F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.9e+01) | 1 | 1 | [64] | 1.9e+01 | 7.1e-02 | 1.9e+01 | 0 |
| wave_rest_h30 | Hcg10+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 2.3e-03 G0 + guard refused E1 x1 | 1 | 4 | [3, 8, 3, 4] | 2.1e-02 1.7e-02 2.3e-03 2.5e-03 | 1.2e-04 1.1e-04 1.2e-04 1.5e-04 | 2.3e-03 | 1 |
| wave_rest_h30 | Hcg10+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 4.9e-02 G0 | 1 | 2 | [5, 51] | 4.9e-02 7.8e-01 | 3.2e-03 1.2e-03 | 4.9e-02 | 0 |
| wave_rest_h30 | Hcg10+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 6.5e+02) + inner cap | 1 | 2 | [25, 100] | 4.8e-01 6.5e+02 | 9.9e-02 9.9e-02 | 4.8e-01 | 0 |
| wave_rest_h30 | Hcg10+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+04) + inner cap | 1 | 1 | [100] | 4.0e+04 | 6.4e+00 | 4.0e+04 | 0 |
| wave_rest_h30 | Hcg10+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+00) | 1 | 1 | [36] | 3.4e+00 | 9.8e+00 | 3.4e+00 | 0 |
| wave_rest_h30 | Hcg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 4.9e-02 G0 | 1 | 2 | [5, 51] | 4.9e-02 1.3e-01 | 3.2e-03 1.2e-03 | 4.9e-02 | 0 |
| wave_rest_h30 | Hcg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+03) + inner cap | 1 | 2 | [25, 100] | 4.8e-01 1.0e+03 | 9.9e-02 1.1e-01 | 4.8e-01 | 0 |
| wave_rest_h30 | Hcg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+04) + inner cap | 1 | 1 | [100] | 4.0e+04 | 6.4e+00 | 4.0e+04 | 0 |
| wave_rest_h30 | Hcg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+00) | 1 | 1 | [36] | 3.4e+00 | 9.8e+00 | 3.4e+00 | 0 |
| wave_rest_h30 | F3adk2F1cg10+nokept+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 7.8e-03 G0 | 1 | 2 | [1, 3] | 7.8e-03 8.7e-03 | 1.3e-05 9.2e-06 | 7.8e-03 | 0 |
| wave_rest_h30 | F3adk2F1cg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.9e+00) | 1 | 2 | [16, 61] | 1.3e-01 1.9e+00 | 2.6e-02 9.0e-03 | 1.3e-01 | 0 |
| wave_rest_h30 | F3adk2F1cg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.1e+00) | 1 | 1 | [54] | 3.1e+00 | 1.1e+00 | 3.1e+00 | 0 |
| wave_rest_h30 | F3adk2F1cg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+00) | 1 | 1 | [49] | 1.1e+00 | 1.1e+01 | 1.1e+00 | 0 |
| wave_rest_h1000 | H | 0.5 | 555.6 | failed at step 18: floor | floor: stall at 1.5e-03 G0 | 18 | 4 | [1, 4, 2, 5] | 3.2e-02 2.1e-02 1.6e-03 1.5e-03 | 7.5e-05 9.3e-06 5.5e-06 8.9e-07 | 1.5e-03 | 0 |
| wave_rest_h1000 | H | 1 | 1111.1 | failed at step 1: floor | floor: stall at 5.8e-02 G0 + guard refused E1 x1 | 1 | 2 | [25, 20] | 5.8e-02 6.0e-02 | 9.3e-04 9.1e-04 | 5.8e-02 | 1 |
| wave_rest_h1000 | H | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 7.9e+00) | 1 | 1 | [46] | 7.9e+00 | 4.0e-03 | 7.9e+00 | 0 |
| wave_rest_h1000 | H | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 8.4e+00) | 1 | 1 | [56] | 8.4e+00 | 3.5e-02 | 8.4e+00 | 0 |
| wave_rest_h1000 | H | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 8.5e+01) | 1 | 1 | [61] | 8.5e+01 | 4.1e-01 | 8.5e+01 | 0 |
| wave_rest_h1000 | H | 16 | 17777.8 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | H | 32 | 35555.6 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | H+nokept | 0.5 | 555.6 | failed at step 29: floor | floor: stall at 1.8e-02 G0 | 29 | 2 | [1, 6] | 2.0e-02 1.8e-02 | 1.9e-07 4.0e-07 | 1.8e-02 | 0 |
| wave_rest_h1000 | H+nokept | 1 | 1111.1 | failed at step 6: floor | floor: stall at 3.7e-02 G0 | 6 | 2 | [7, 9] | 4.1e-02 3.7e-02 | 2.8e-06 3.2e-06 | 3.7e-02 | 0 |
| wave_rest_h1000 | H+nokept | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 7.9e+00) | 1 | 1 | [46] | 7.9e+00 | 4.0e-03 | 7.9e+00 | 0 |
| wave_rest_h1000 | H+nokept | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 8.4e+00) | 1 | 1 | [56] | 8.4e+00 | 3.5e-02 | 8.4e+00 | 0 |
| wave_rest_h1000 | H+recompute | 0.5 | 555.6 | failed at step 3: floor | floor: stall at 2.3e-03 G0 | 3 | 4 | [1, 4, 3, 5] | 3.1e-02 1.9e-02 2.5e-03 2.3e-03 | 1.7e-07 3.0e-07 2.6e-07 3.0e-07 | 2.3e-03 | 0 |
| wave_rest_h1000 | H+recompute | 1 | 1111.1 | failed at step 1: floor | floor: stall at 2.9e-02 G0 + guard refused E1 x1 | 1 | 3 | [25, 22, 19] | 5.8e-02 3.2e-02 2.9e-02 | 9.3e-04 9.3e-04 9.2e-04 | 2.9e-02 | 1 |
| wave_rest_h1000 | H+recompute | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 7.9e+00) | 1 | 1 | [46] | 7.9e+00 | 4.0e-03 | 7.9e+00 | 0 |
| wave_rest_h1000 | H+recompute | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 8.4e+00) | 1 | 1 | [56] | 8.4e+00 | 3.5e-02 | 8.4e+00 | 0 |
| wave_rest_h1000 | H+cs | 0.25 | 277.8 | failed at step 25: floor | floor: stall at 1.6e-03 G0 | 25 | 4 | [1, 5, 3, 1] | 4.4e-03 2.8e-03 1.6e-03 1.8e-03 | 1.7e-05 5.4e-07 1.2e-05 1.7e-06 | 1.6e-03 | 0 |
| wave_rest_h1000 | H+cs | 0.5 | 555.6 | failed at step 15: pass cap | pass cap | 15 | 10 | [1, 4, 3, 4, 2, 11, 1, 3, 3, 5] | 3.1e-02 2.4e-02 1.1e-03 8.9e-04 1.0e-04 6.6e-05 2.0e-05 7.9e-06 4.5e-06 3.0e-06 | 6.4e-05 8.3e-06 4.3e-06 7.8e-07 4.5e-07 4.3e-07 4.4e-07 4.4e-07 4.4e-07 4.4e-07 | - | 0 |
| wave_rest_h1000 | H+cs | 1 | 1111.1 | failed at step 1: floor | floor: stall at 1.7e-02 G0 + guard refused E1 x2 | 1 | 3 | [21, 16, 29] | 3.1e-02 1.7e-02 3.6e-02 | 9.0e-04 9.1e-04 9.1e-04 | 1.7e-02 | 2 |
| wave_rest_h1000 | F1 | 0.25 | 277.8 | failed at step 26: floor | floor: stall at 1.7e-03 G0 | 26 | 4 | [1, 3, 0, 0] | 4.6e-03 2.1e-03 1.9e-03 1.7e-03 | 1.8e-05 4.7e-07 1.7e-05 2.2e-06 | 1.7e-03 | 0 |
| wave_rest_h1000 | F1 | 0.5 | 555.6 | failed at step 19: floor | floor: stall at 7.1e-03 G0 | 19 | 2 | [2, 4] | 7.7e-03 7.1e-03 | 5.5e-05 4.3e-06 | 7.1e-03 | 0 |
| wave_rest_h1000 | F1 | 1 | 1111.1 | failed at step 12: floor | floor: stall at 1.8e-03 G0 + guard refused E1 x1 | 12 | 4 | [3, 8, 6, 6] | 4.7e-02 3.8e-02 1.8e-03 1.9e-03 | 2.1e-06 3.7e-06 3.8e-06 3.7e-06 | 1.8e-03 | 1 |
| wave_rest_h1000 | F1 | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 6.4e+00) | 1 | 2 | [59, 3] | 8.5e-01 6.4e+00 | 6.8e-03 4.1e-03 | 8.5e-01 | 0 |
| wave_rest_h1000 | F1 | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 4.1e+00) | 1 | 1 | [65] | 4.1e+00 | 3.2e-02 | 4.1e+00 | 0 |
| wave_rest_h1000 | F1 | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 1 | [64] | 2.2e+00 | 2.8e-01 | 2.2e+00 | 0 |
| wave_rest_h1000 | F1 | 16 | 17777.8 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | F1 | 32 | 35555.6 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | F2 | 0.5 | 555.6 | failed at step 5: floor | floor: stall at 6.3e-03 G0 | 5 | 2 | [2, 5] | 6.6e-03 6.3e-03 | 2.4e-07 3.1e-07 | 6.3e-03 | 0 |
| wave_rest_h1000 | F2 | 1 | 1111.1 | failed at step 6: floor | floor: stall at 3.3e-03 G0 | 6 | 4 | [2, 4, 3, 3] | 4.7e-02 3.8e-02 3.3e-03 5.2e-03 | 1.9e-06 3.1e-06 3.0e-06 3.1e-06 | 3.3e-03 | 0 |
| wave_rest_h1000 | F2 | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 2.6e+00) | 1 | 1 | [53] | 2.6e+00 | 2.3e-03 | 2.6e+00 | 0 |
| wave_rest_h1000 | F2 | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 5.4e+01) | 1 | 1 | [66] | 5.4e+01 | 5.8e-02 | 5.4e+01 | 0 |
| wave_rest_h1000 | F2 | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 8.4e+00) | 1 | 1 | [71] | 8.4e+00 | 3.7e-01 | 8.4e+00 | 0 |
| wave_rest_h1000 | F2 | 16 | 17777.8 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+06) + inner cap | 1 | 1 | [100] | 2.0e+06 | 1.9e+04 | 2.0e+06 | 0 |
| wave_rest_h1000 | F2 | 32 | 35555.6 | failed at step 1: floor | floor: residual GREW (max G/G0 8.1e+05) + inner cap | 1 | 1 | [100] | 8.1e+05 | 6.3e+04 | 8.1e+05 | 0 |
| wave_rest_h1000 | F3adk2F1 | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 3.0e+00) | 1 | 1 | [55] | 3.0e+00 | 1.5e-03 | 3.0e+00 | 0 |
| wave_rest_h1000 | F3adk2F1 | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 1.3e+01) | 1 | 1 | [61] | 1.3e+01 | 3.9e-02 | 1.3e+01 | 0 |
| wave_rest_h1000 | F3adk2F1 | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [66] | 2.3e+00 | 2.8e-01 | 2.3e+00 | 0 |
| wave_rest_h1000 | F3adk2F1 | 16 | 17777.8 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+16) + inner cap | 1 | 1 | [100] | 4.0e+16 | 3.5e+14 | 4.0e+16 | 0 |
| wave_rest_h1000 | F3adk2F1 | 32 | 35555.6 | failed at step 1: floor | floor: residual GREW (max G/G0 8.2e+24) + inner cap | 1 | 1 | [100] | 8.2e+24 | 9.3e+23 | 8.2e+24 | 0 |
| wave_rest_h1000 | F3adk2F2 | 0.5 | 555.6 | failed at step 26: floor | floor: stall at 3.5e-03 G0 | 26 | 2 | [1, 2] | 3.8e-03 3.5e-03 | 1.9e-05 2.2e-06 | 3.5e-03 | 0 |
| wave_rest_h1000 | F3adk2F2 | 1 | 1111.1 | failed at step 3: floor | floor: stall at 2.4e-02 G0 | 3 | 2 | [2, 3] | 2.5e-02 2.4e-02 | 2.7e-06 2.5e-06 | 2.4e-02 | 0 |
| wave_rest_h1000 | F3adk2F2 | 2 | 2222.2 | failed at step 1: floor | floor: stall at 2.1e-01 G0 + guard refused E1 x1 | 1 | 2 | [29, 20] | 2.1e-01 5.8e-01 | 1.9e-03 1.8e-03 | 2.1e-01 | 1 |
| wave_rest_h1000 | F3adk2F2 | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 5.7e+01) | 1 | 1 | [68] | 5.7e+01 | 3.4e-02 | 5.7e+01 | 0 |
| wave_rest_h1000 | F3adk2F2 | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+02) | 1 | 1 | [72] | 1.4e+02 | 2.1e+00 | 1.4e+02 | 0 |
| wave_rest_h1000 | F3adk2F2 | 16 | 17777.8 | failed at step 1: floor | floor: residual GREW (max G/G0 4.7e+06) + inner cap | 1 | 1 | [100] | 4.7e+06 | 3.5e+04 | 4.7e+06 | 0 |
| wave_rest_h1000 | F3adk2F2 | 32 | 35555.6 | failed at step 1: floor | floor: residual GREW (max G/G0 7.7e+07) + inner cap | 1 | 1 | [100] | 7.7e+07 | 9.8e+06 | 7.7e+07 | 0 |
| wave_rest_h1000 | Hcg10+tc | 0.25 | 277.8 | failed at step 2: floor | floor: stall at 3.4e-03 G0 | 2 | 2 | [1, 3] | 3.4e-03 3.6e-03 | 5.0e-05 5.0e-05 | 3.4e-03 | 0 |
| wave_rest_h1000 | Hcg10+tc | 0.5 | 555.6 | failed at step 6: floor | floor: stall at 2.0e-02 G0 | 6 | 2 | [1, 3] | 2.0e-02 2.0e-02 | 3.1e-07 3.2e-07 | 2.0e-02 | 0 |
| wave_rest_h1000 | Hcg10+tc | 1 | 1111.1 | failed at step 1: floor | floor: stall at 1.3e-01 G0 | 1 | 2 | [1, 4] | 1.4e-01 1.3e-01 | 8.5e-04 9.1e-04 | 1.3e-01 | 0 |
| wave_rest_h1000 | Hcg10+tc | 2 | 2222.2 | failed at step 1: floor | floor: stall at 7.6e-02 G0 | 1 | 4 | [3, 4, 4, 7] | 2.9e-01 2.6e-01 7.6e-02 9.4e-02 | 1.7e-03 1.7e-03 1.7e-03 1.8e-03 | 7.6e-02 | 0 |
| wave_rest_h1000 | Hcg10+tc | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 2.9e+00) | 1 | 2 | [9, 27] | 7.6e-01 2.9e+00 | 1.4e-02 1.8e-02 | 7.6e-01 | 0 |
| spot_rest_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.7e-03 G0 + guard refused E1 x1 | 1 | 4 | [7, 18, 11, 7] | 3.7e-02 1.5e-02 7.7e-03 3.5e-02 | 5.1e-03 2.5e-03 2.5e-03 2.8e-03 | 7.7e-03 | 1 |
| spot_rest_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+01) | 1 | 1 | [45] | 2.7e+01 | 5.6e-02 | 2.7e+01 | 0 |
| spot_rest_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.4e+01) | 1 | 1 | [58] | 9.4e+01 | 3.3e-01 | 9.4e+01 | 0 |
| spot_rest_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.8e+04) | 1 | 1 | [77] | 3.8e+04 | 9.5e+01 | 3.8e+04 | 0 |
| spot_rest_h30 | H | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [68] | - | - | - | 0 |
| spot_rest_h30 | H+nokept | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+01) | 1 | 1 | [45] | 2.7e+01 | 5.6e-02 | 2.7e+01 | 0 |
| spot_rest_h30 | H+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.4e+01) | 1 | 1 | [58] | 9.4e+01 | 3.3e-01 | 9.4e+01 | 0 |
| spot_rest_h30 | H+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.8e+04) | 1 | 1 | [77] | 3.8e+04 | 9.5e+01 | 3.8e+04 | 0 |
| spot_rest_h30 | H+nokept | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [68] | - | - | - | 0 |
| spot_rest_h30 | H+recompute | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.2e-03 G0 + guard refused E1 x1 | 1 | 4 | [7, 18, 9, 7] | 3.7e-02 1.5e-02 7.2e-03 2.5e-02 | 5.1e-03 2.5e-03 2.7e-03 2.4e-03 | 7.2e-03 | 1 |
| spot_rest_h30 | H+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+01) | 1 | 1 | [45] | 2.7e+01 | 5.6e-02 | 2.7e+01 | 0 |
| spot_rest_h30 | H+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.4e+01) | 1 | 1 | [58] | 9.4e+01 | 3.3e-01 | 9.4e+01 | 0 |
| spot_rest_h30 | H+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.8e+04) | 1 | 1 | [77] | 3.8e+04 | 9.5e+01 | 3.8e+04 | 0 |
| spot_rest_h30 | H+recompute | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [68] | - | - | - | 0 |
| spot_rest_h30 | H+cs | 2 | 66.7 | failed at step 1: floor | floor: stall at 4.3e-03 G0 + guard refused E1 x1 | 1 | 4 | [7, 19, 9, 9] | 3.7e-02 1.4e-02 4.3e-03 2.0e-02 | 5.1e-03 2.7e-03 2.6e-03 2.4e-03 | 4.3e-03 | 1 |
| spot_rest_h30 | F1 | 1 | 33.3 | failed at step 2: floor | floor: stall at 1.2e-02 G0 | 2 | 2 | [1, 3] | 1.2e-02 1.7e-02 | 1.5e-04 1.5e-04 | 1.2e-02 | 0 |
| spot_rest_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.8e+00) | 1 | 1 | [39] | 1.8e+00 | 2.0e-02 | 1.8e+00 | 0 |
| spot_rest_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.1e+01) | 1 | 1 | [78] | 8.1e+01 | 1.0e-01 | 8.1e+01 | 0 |
| spot_rest_h30 | F1 | 16 | 533.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [96] | - | - | - | 0 |
| spot_rest_h30 | F1 | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [93] | - | - | - | 0 |
| spot_rest_h30 | F2 | 1 | 33.3 | failed at step 2: floor | floor: stall at 1.4e-02 G0 | 2 | 2 | [1, 3] | 1.4e-02 1.5e-02 | 1.5e-04 1.5e-04 | 1.4e-02 | 0 |
| spot_rest_h30 | F2 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [15] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.6e+01) | 1 | 1 | [71] | 2.6e+01 | 9.1e-02 | 2.6e+01 | 0 |
| spot_rest_h30 | F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.8e+03) | 1 | 1 | [90] | 7.8e+03 | 2.8e+00 | 7.8e+03 | 0 |
| spot_rest_h30 | F2 | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [92] | - | - | - | 0 |
| spot_rest_h30 | F3adk2F1 | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F1 | 2 | 66.7 | failed at step 1: floor | floor: stall at 2.4e-02 G0 + guard refused E1 x1 | 1 | 2 | [2, 4] | 2.7e-02 2.4e-02 | 4.4e-03 2.6e-03 | 2.4e-02 | 1 |
| spot_rest_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [31] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 7.0e+02) | 1 | 1 | [84] | 7.0e+02 | 2.9e-01 | 7.0e+02 | 0 |
| spot_rest_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [99] | - | - | - | 0 |
| spot_rest_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+12) | 1 | 1 | [96] | 3.6e+12 | 2.9e+11 | 3.6e+12 | 0 |
| spot_rest_h30 | F3adk2F1+nokept | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F1+nokept | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [31] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F3adk2F1+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 7.0e+02) | 1 | 1 | [84] | 7.0e+02 | 2.9e-01 | 7.0e+02 | 0 |
| spot_rest_h30 | F3adk2F1+nokept | 16 | 533.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [99] | - | - | - | 0 |
| spot_rest_h30 | F3adk2F1+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+12) | 1 | 1 | [96] | 3.6e+12 | 2.9e+11 | 3.6e+12 | 0 |
| spot_rest_h30 | F3adk2F1+recompute | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F1+recompute | 2 | 66.7 | failed at step 1: floor | floor: stall at 2.4e-02 G0 + guard refused E1 x1 | 1 | 2 | [2, 4] | 2.7e-02 2.4e-02 | 4.4e-03 2.6e-03 | 2.4e-02 | 1 |
| spot_rest_h30 | F3adk2F1+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [31] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F3adk2F1+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 7.0e+02) | 1 | 1 | [84] | 7.0e+02 | 2.9e-01 | 7.0e+02 | 0 |
| spot_rest_h30 | F3adk2F1+recompute | 16 | 533.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [99] | - | - | - | 0 |
| spot_rest_h30 | F3adk2F1+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+12) | 1 | 1 | [96] | 3.6e+12 | 2.9e+11 | 3.6e+12 | 0 |
| spot_rest_h30 | F3adk2F2 | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 1 | [29] | 2.2e+00 | 1.8e-02 | 2.2e+00 | 0 |
| spot_rest_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+01) | 1 | 1 | [63] | 2.8e+01 | 7.6e-02 | 2.8e+01 | 0 |
| spot_rest_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.3e+05) | 1 | 1 | [86] | 1.3e+05 | 1.8e+02 | 1.3e+05 | 0 |
| spot_rest_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.9e+07) | 1 | 1 | [90] | 2.9e+07 | 2.2e+06 | 2.9e+07 | 0 |
| spot_rest_h30 | F1S6+tc | 1 | 33.3 | failed at step 2: floor | floor: stall at 1.2e-02 G0 | 2 | 2 | [1, 3] | 1.2e-02 1.7e-02 | 1.5e-04 1.5e-04 | 1.2e-02 | 0 |
| spot_rest_h30 | F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.8e+00) | 1 | 1 | [33] | 1.8e+00 | 1.8e-02 | 1.8e+00 | 0 |
| spot_rest_h30 | F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.6e+01) | 1 | 1 | [76] | 5.6e+01 | 8.6e-02 | 5.6e+01 | 0 |
| spot_rest_h30 | F2S6+tc | 1 | 33.3 | failed at step 2: floor | floor: stall at 1.4e-02 G0 | 2 | 2 | [1, 3] | 1.4e-02 1.6e-02 | 1.5e-04 1.5e-04 | 1.4e-02 | 0 |
| spot_rest_h30 | F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [15] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.8e+00) | 1 | 1 | [70] | 9.8e+00 | 8.1e-02 | 9.8e+00 | 0 |
| spot_rest_h30 | F3adk2F1S6+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F1S6+tc | 2 | 66.7 | failed at step 2: floor | floor: stall at 1.6e-02 G0 + guard refused E1 x1 | 2 | 2 | [2, 5] | 1.6e-02 1.7e-02 | 2.9e-04 3.1e-04 | 1.6e-02 | 1 |
| spot_rest_h30 | F3adk2F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 1 | [27] | 1.7e+00 | 1.8e-02 | 1.7e+00 | 0 |
| spot_rest_h30 | F3adk2F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 6.6e+02) | 1 | 1 | [78] | 6.6e+02 | 2.7e-01 | 6.6e+02 | 0 |
| spot_rest_h30 | F3adk2F2S6+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+00) | 1 | 1 | [27] | 2.1e+00 | 1.8e-02 | 2.1e+00 | 0 |
| spot_rest_h30 | F3adk2F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.6e+01) | 1 | 1 | [66] | 4.6e+01 | 1.0e-01 | 4.6e+01 | 0 |
| spot_rest_h30 | Hcg10+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 3.6e-02 G0 | 1 | 2 | [3, 13] | 3.6e-02 4.8e-02 | 2.9e-03 2.4e-03 | 3.6e-02 | 0 |
| spot_rest_h30 | Hcg10+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+01) | 1 | 1 | [34] | 1.1e+01 | 5.9e-02 | 1.1e+01 | 0 |
| spot_rest_h30 | Hcg10+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+02) + inner cap | 1 | 1 | [100] | 4.0e+02 | 3.9e-01 | 4.0e+02 | 0 |
| spot_rest_h30 | Hcg10+tc | 16 | 533.3 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_rest_h30 | Hcg10+tc | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_rest_h30 | Hcg10+nokept+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 3.6e-02 G0 | 1 | 2 | [3, 14] | 3.6e-02 4.7e-02 | 2.9e-03 2.4e-03 | 3.6e-02 | 0 |
| spot_rest_h30 | Hcg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+01) | 1 | 1 | [34] | 1.1e+01 | 5.9e-02 | 1.1e+01 | 0 |
| spot_rest_h30 | Hcg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+02) + inner cap | 1 | 1 | [100] | 4.0e+02 | 3.9e-01 | 4.0e+02 | 0 |
| spot_rest_h30 | Hcg10+nokept+tc | 16 | 533.3 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_rest_h30 | Hcg10+nokept+tc | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 2 | [1, 3] | 2.3e-02 2.4e-02 | 1.7e-03 1.4e-03 | 2.3e-02 | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 6.2e-02 G0 | 1 | 2 | [1, 4] | 6.2e-02 7.2e-02 | 3.4e-03 2.5e-03 | 6.2e-02 | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.6e+00) | 1 | 1 | [9] | 1.6e+00 | 2.2e-02 | 1.6e+00 | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.8e+02) | 1 | 1 | [36] | 1.8e+02 | 1.3e-01 | 1.8e+02 | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.9e+04) + inner cap | 1 | 1 | [100] | 1.9e+04 | 5.2e+00 | 1.9e+04 | 0 |
| spot_rest_h30 | F3adk2F1cg10+nokept+tc | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 1 | 2 | [75, 100] | 1.9e-02 4.0e-04 | 8.0e-04 7.1e-04 | - | 0 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 2 | 3 | [100, 100, 100] | 7.3e-02 1.8e-03 4.6e-05 | 6.4e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 3 | 3 | [100, 100, 100] | 6.3e-02 1.9e-03 1.3e-04 | 6.2e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H | 16 | 17.8 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 7.7e-02 3.0e-03 4.2e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | H | 16 | 17.8 | failed at step 2: floor | floor: stall at 9.7e-03 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 100, 100, 100] | 3.7e-01 2.1e-02 1.0e-02 9.7e-03 | 8.8e-03 5.5e-03 5.5e-03 5.5e-03 | 9.7e-03 | 2 |
| wave_m03_h0 | H | 32 | 35.6 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 6.4e-02 5.0e-03 7.4e-04 | 8.1e-02 7.9e-02 7.9e-02 | - | 1 |
| wave_m03_h0 | H | 32 | 35.6 | failed at step 2: floor | floor: stall at 2.1e-02 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 100, 100, 100] | 6.1e-01 4.8e-02 2.1e-02 2.1e-02 | 7.0e-02 1.1e-02 1.0e-02 1.0e-02 | 2.1e-02 | 2 |
| wave_m03_h0 | H+nokept | 4 | 4.4 | ok | capped pass(es) | 2 | 2 | [63, 100] | 4.4e-03 1.7e-04 | 2.6e-05 2.6e-05 | - | 0 |
| wave_m03_h0 | H+nokept | 4 | 4.4 | ok | capped pass(es) | 3 | 2 | [82, 100] | 4.4e-03 3.1e-04 | 2.6e-05 2.6e-05 | - | 0 |
| wave_m03_h0 | H+nokept | 4 | 4.4 | ok | capped pass(es) | 4 | 2 | [100, 100] | 4.4e-03 3.6e-04 | 2.7e-05 2.7e-05 | - | 0 |
| wave_m03_h0 | H+nokept | 8 | 8.9 | failed at step 1: floor | floor: stall at 4.7e-03 G0 + inner cap + guard refused E1 x3 | 1 | 4 | [75, 100, 100, 100] | 1.9e-02 6.1e-03 5.2e-03 4.7e-03 | 8.0e-04 7.2e-04 7.2e-04 7.2e-04 | 4.7e-03 | 3 |
| wave_m03_h0 | H+nokept | 16 | 17.8 | failed at step 1: floor | floor: stall at 3.0e-02 G0 + inner cap + guard refused E1 x2 | 1 | 3 | [100, 100, 100] | 7.7e-02 3.3e-02 3.0e-02 | 1.5e-02 1.2e-02 1.2e-02 | 3.0e-02 | 2 |
| wave_m03_h0 | H+nokept | 32 | 35.6 | failed at step 1: floor | floor: stall at 1.6e-02 G0 + inner cap + guard refused E1 x2 | 1 | 3 | [100, 100, 100] | 6.4e-02 1.6e-02 1.6e-02 | 8.1e-02 7.8e-02 7.8e-02 | 1.6e-02 | 2 |
| wave_m03_h0 | H+recompute | 8 | 8.9 | ok | capped pass(es) | 1 | 2 | [75, 100] | 1.9e-02 4.0e-04 | 8.0e-04 7.1e-04 | - | 0 |
| wave_m03_h0 | H+recompute | 8 | 8.9 | ok | capped pass(es) | 2 | 3 | [100, 100, 100] | 7.3e-02 1.8e-03 4.6e-05 | 6.4e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H+recompute | 8 | 8.9 | ok | capped pass(es) | 3 | 3 | [100, 100, 100] | 6.3e-02 1.9e-03 1.3e-04 | 6.2e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H+recompute | 16 | 17.8 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 7.7e-02 3.0e-03 4.2e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | H+recompute | 16 | 17.8 | failed at step 2: floor | floor: stall at 9.7e-03 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 100, 100, 100] | 3.7e-01 2.1e-02 1.0e-02 9.7e-03 | 8.8e-03 5.5e-03 5.5e-03 5.5e-03 | 9.7e-03 | 2 |
| wave_m03_h0 | H+recompute | 32 | 35.6 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 6.4e-02 5.0e-03 7.5e-04 | 8.1e-02 7.9e-02 7.9e-02 | - | 1 |
| wave_m03_h0 | H+recompute | 32 | 35.6 | failed at step 2: floor | floor: stall at 1.4e-01 G0 + inner cap + guard refused E1 x1 | 2 | 3 | [100, 100, 100] | 6.1e-01 1.5e-01 1.4e-01 | 7.0e-02 1.9e-02 1.8e-02 | 1.4e-01 | 1 |
| wave_m03_h0 | H+nokept+tc | 4 | 4.4 | ok | capped pass(es) | 2 | 2 | [63, 100] | 4.4e-03 1.7e-04 | 2.6e-05 2.6e-05 | - | 0 |
| wave_m03_h0 | H+nokept+tc | 4 | 4.4 | ok | capped pass(es) | 3 | 2 | [82, 100] | 4.4e-03 3.1e-04 | 2.6e-05 2.6e-05 | - | 0 |
| wave_m03_h0 | H+nokept+tc | 4 | 4.4 | ok | capped pass(es) | 4 | 2 | [100, 100] | 4.4e-03 3.6e-04 | 2.7e-05 2.7e-05 | - | 0 |
| wave_m03_h0 | H+nokept+tc | 8 | 8.9 | failed at step 1: floor | floor: stall at 4.7e-03 G0 + inner cap + guard refused E1 x3 | 1 | 4 | [75, 100, 100, 100] | 1.9e-02 6.1e-03 5.2e-03 4.7e-03 | 8.0e-04 7.2e-04 7.2e-04 7.2e-04 | 4.7e-03 | 3 |
| wave_m03_h0 | H+nokept+tc | 16 | 17.8 | failed at step 1: floor | floor: stall at 3.0e-02 G0 + inner cap + guard refused E1 x2 | 1 | 3 | [100, 100, 100] | 7.7e-02 3.3e-02 3.0e-02 | 1.5e-02 1.2e-02 1.2e-02 | 3.0e-02 | 2 |
| wave_m03_h0 | H+nokept+tc | 32 | 35.6 | failed at step 1: floor | floor: stall at 1.6e-02 G0 + inner cap + guard refused E1 x2 | 1 | 3 | [100, 100, 100] | 6.4e-02 1.6e-02 1.6e-02 | 8.1e-02 7.8e-02 7.8e-02 | 1.6e-02 | 2 |
| wave_m03_h0 | F1 | 16 | 17.8 | ok | capped pass(es) | 1 | 3 | [100, 59, 18] | 7.9e-02 4.1e-03 3.8e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | F1 | 16 | 17.8 | ok | capped pass(es) | 2 | 3 | [100, 59, 19] | 8.3e-02 4.5e-03 3.6e-04 | 6.0e-03 5.5e-03 5.5e-03 | - | 1 |
| wave_m03_h0 | F1 | 16 | 17.8 | ok | capped pass(es) | 3 | 3 | [100, 60, 22] | 7.5e-02 3.8e-03 2.7e-04 | 5.2e-03 4.8e-03 4.8e-03 | - | 1 |
| wave_m03_h0 | F1 | 32 | 35.6 | cell wall cap after step 25 | capped pass(es) [earlier step] | 1 | 4 | [100, 92, 17, 13] | 1.5e-01 5.2e-02 4.7e-03 5.2e-04 | 8.4e-02 8.0e-02 7.9e-02 7.9e-02 | - | 1 |
| wave_m03_h0 | F1 | 32 | 35.6 | cell wall cap after step 25 | capped pass(es) [earlier step] | 2 | 4 | [100, 83, 16, 10] | 2.4e-01 1.3e-01 1.0e-02 6.2e-04 | 3.8e-02 2.2e-02 9.8e-03 9.8e-03 | - | 0 |
| wave_m03_h0 | F1 | 32 | 35.6 | cell wall cap after step 25 | capped pass(es) [earlier step] | 3 | 4 | [100, 90, 13, 12] | 1.9e-01 5.2e-02 1.6e-03 5.1e-05 | 1.8e-02 7.7e-03 6.5e-03 6.5e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 1 | 3 | [100, 54, 18] | 7.8e-02 4.0e-03 3.6e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 2 | 3 | [100, 56, 20] | 8.2e-02 4.4e-03 3.5e-04 | 6.0e-03 5.5e-03 5.5e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 3 | 3 | [100, 55, 19] | 7.4e-02 3.6e-03 2.5e-04 | 5.2e-03 4.8e-03 4.8e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1 | 32 | 35.6 | ok | capped pass(es) | 1 | 4 | [100, 84, 12, 8] | 8.2e-02 2.0e-02 2.2e-03 2.5e-04 | 8.8e-02 7.9e-02 7.9e-02 7.9e-02 | - | 2 |
| wave_m03_h0 | F3adk2F1 | 32 | 35.6 | ok | capped pass(es) | 2 | 4 | [100, 83, 14, 12] | 2.3e-01 1.1e-01 7.5e-03 4.4e-04 | 3.6e-02 1.9e-02 9.8e-03 9.8e-03 | - | 0 |
| wave_m03_h0 | F3adk2F1 | 32 | 35.6 | ok | capped pass(es) | 3 | 4 | [100, 96, 34, 19] | 1.8e-01 4.3e-02 1.5e-03 5.2e-05 | 1.8e-02 7.4e-03 6.5e-03 6.5e-03 | - | 1 |
| wave_m03_h0 | F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 1 | 3 | [100, 38, 30] | 7.8e-02 4.0e-03 3.5e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 2 | 3 | [100, 58, 18] | 8.3e-02 4.5e-03 3.6e-04 | 6.0e-03 5.5e-03 5.5e-03 | - | 1 |
| wave_m03_h0 | F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 3 | 3 | [100, 56, 23] | 7.4e-02 3.6e-03 2.5e-04 | 5.2e-03 4.8e-03 4.8e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 2 | 3 | [100, 58, 18] | 8.2e-02 4.4e-03 3.5e-04 | 6.0e-03 5.5e-03 5.5e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 3 | 3 | [100, 58, 19] | 7.5e-02 3.7e-03 2.6e-04 | 5.2e-03 4.8e-03 4.8e-03 | - | 1 |
| wave_m03_h0 | F3adk2F1S6+tc | 16 | 17.8 | ok | capped pass(es) | 4 | 3 | [100, 55, 20] | 6.3e-02 2.7e-03 1.7e-04 | 4.5e-03 4.2e-03 4.2e-03 | - | 1 |
| wave_m03_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+00) | 1 | 2 | [71, 9] | 8.8e-01 2.8e+00 | 2.7e-04 1.8e-04 | 8.8e-01 | 0 |
| wave_m03_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+00) | 1 | 1 | [72] | 3.6e+00 | 4.5e-03 | 3.6e+00 | 0 |
| wave_m03_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+04) | 1 | 1 | [96] | 1.0e+04 | 4.5e-01 | 1.0e+04 | 0 |
| wave_m03_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.5e+06) | 1 | 1 | [93] | 5.5e+06 | 2.7e+03 | 5.5e+06 | 0 |
| wave_m03_h30 | H+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.5e-01 G0 | 1 | 3 | [71, 71, 68] | 8.8e-01 7.5e-01 9.2e-01 | 2.7e-04 1.2e-04 3.9e-05 | 7.5e-01 | 0 |
| wave_m03_h30 | H+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+00) | 1 | 1 | [72] | 3.6e+00 | 4.5e-03 | 3.6e+00 | 0 |
| wave_m03_h30 | H+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+04) | 1 | 1 | [96] | 1.0e+04 | 4.5e-01 | 1.0e+04 | 0 |
| wave_m03_h30 | H+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.5e+06) | 1 | 1 | [93] | 5.5e+06 | 2.7e+03 | 5.5e+06 | 0 |
| wave_m03_h30 | H+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+00) | 1 | 2 | [71, 9] | 8.8e-01 2.8e+00 | 2.7e-04 1.9e-04 | 8.8e-01 | 0 |
| wave_m03_h30 | H+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+00) | 1 | 1 | [72] | 3.6e+00 | 4.5e-03 | 3.6e+00 | 0 |
| wave_m03_h30 | H+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+04) | 1 | 1 | [96] | 1.0e+04 | 4.5e-01 | 1.0e+04 | 0 |
| wave_m03_h30 | H+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.5e+06) | 1 | 1 | [93] | 5.5e+06 | 2.7e+03 | 5.5e+06 | 0 |
| wave_m03_h30 | H+cs | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+00) | 1 | 2 | [70, 9] | 3.2e-01 1.0e+00 | 1.5e-04 2.0e-04 | 3.2e-01 | 0 |
| wave_m03_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: stall at 9.7e-03 G0 | 1 | 2 | [56, 39] | 9.7e-03 3.0e-02 | 1.1e-04 4.2e-05 | 9.7e-03 | 0 |
| wave_m03_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: stall at 3.9e-02 G0 | 1 | 2 | [64, 29] | 3.9e-02 2.5e-01 | 2.8e-03 3.5e-03 | 3.9e-02 | 0 |
| wave_m03_h30 | F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+01) | 1 | 1 | [87] | 1.4e+01 | 4.6e-02 | 1.4e+01 | 0 |
| wave_m03_h30 | F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+03) | 1 | 1 | [93] | 2.3e+03 | 5.2e-01 | 2.3e+03 | 0 |
| wave_m03_h30 | F2 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+00) | 1 | 2 | [68, 7] | 4.1e-01 1.1e+00 | 8.6e-05 7.1e-05 | 4.1e-01 | 0 |
| wave_m03_h30 | F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+00) | 1 | 1 | [76] | 5.0e+00 | 4.3e-03 | 5.0e+00 | 0 |
| wave_m03_h30 | F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+03) | 1 | 1 | [98] | 1.2e+03 | 5.8e-02 | 1.2e+03 | 0 |
| wave_m03_h30 | F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+04) | 1 | 1 | [92] | 1.2e+04 | 5.2e-01 | 1.2e+04 | 0 |
| wave_m03_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.6e-02 G0 | 1 | 2 | [62, 26] | 1.7e-02 1.6e-02 | 1.6e-04 3.9e-05 | 1.6e-02 | 0 |
| wave_m03_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: floor | floor: stall at 3.4e-02 G0 + guard refused E1 x1 | 1 | 2 | [72, 21] | 3.4e-02 6.3e-02 | 3.0e-03 3.0e-03 | 3.4e-02 | 1 |
| wave_m03_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.5e+00) | 1 | 1 | [87] | 4.5e+00 | 4.7e-02 | 4.5e+00 | 0 |
| wave_m03_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+00) | 1 | 1 | [92] | 3.4e+00 | 2.3e-01 | 3.4e+00 | 0 |
| wave_m03_h30 | F3adk2F1+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.7e-02 G0 | 1 | 2 | [62, 90] | 1.7e-02 7.3e-02 | 1.6e-04 4.1e-05 | 1.7e-02 | 0 |
| wave_m03_h30 | F3adk2F1+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) | 1 | 2 | [72, 97] | 3.4e-02 1.7e+00 | 3.0e-03 2.4e-03 | 3.4e-02 | 0 |
| wave_m03_h30 | F3adk2F1+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.5e+00) | 1 | 1 | [87] | 4.5e+00 | 4.7e-02 | 4.5e+00 | 0 |
| wave_m03_h30 | F3adk2F1+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+00) | 1 | 1 | [92] | 3.4e+00 | 2.3e-01 | 3.4e+00 | 0 |
| wave_m03_h30 | F3adk2F1+recompute | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.7e-02 G0 | 1 | 2 | [62, 28] | 1.7e-02 2.4e-02 | 1.6e-04 3.5e-05 | 1.7e-02 | 0 |
| wave_m03_h30 | F3adk2F1+recompute | 8 | 266.7 | failed at step 1: floor | floor: stall at 3.4e-02 G0 + guard refused E1 x1 | 1 | 2 | [72, 20] | 3.4e-02 3.3e-01 | 3.0e-03 3.0e-03 | 3.4e-02 | 1 |
| wave_m03_h30 | F3adk2F1+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.5e+00) | 1 | 1 | [87] | 4.5e+00 | 4.7e-02 | 4.5e+00 | 0 |
| wave_m03_h30 | F3adk2F1+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+00) | 1 | 1 | [92] | 3.4e+00 | 2.3e-01 | 3.4e+00 | 0 |
| wave_m03_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: floor | floor: stall at 6.9e-02 G0 + guard refused E1 x1 | 1 | 2 | [61, 11] | 6.9e-02 9.5e-02 | 4.6e-05 4.1e-05 | 6.9e-02 | 1 |
| wave_m03_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 6.1e+00) | 1 | 1 | [72] | 6.1e+00 | 4.7e-03 | 6.1e+00 | 0 |
| wave_m03_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+02) | 1 | 1 | [93] | 5.0e+02 | 1.5e-02 | 5.0e+02 | 0 |
| wave_m03_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 6.0e+04) | 1 | 1 | [90] | 6.0e+04 | 4.6e+00 | 6.0e+04 | 0 |
| wave_m03_h30 | F1S6+tc | 2 | 66.7 | ok | capped pass(es) | 21 | 3 | [29, 100, 0] | 4.5e-03 3.9e-04 2.7e-04 | 3.4e-07 2.9e-07 2.9e-07 | - | 0 |
| wave_m03_h30 | F1S6+tc | 2 | 66.7 | ok | capped pass(es) | 22 | 3 | [35, 39, 100] | 4.8e-03 3.0e-04 3.0e-03 | 2.6e-07 2.8e-07 2.9e-07 | 3.0e-04 | 1 |
| wave_m03_h30 | F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.0e-03 G0 + inner cap + guard refused E1 x1 | 1 | 3 | [59, 100, 0] | 9.5e-03 7.0e-03 4.4e-02 | 1.5e-04 4.0e-05 4.0e-05 | 7.0e-03 | 1 |
| wave_m03_h30 | F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: stall at 3.8e-02 G0 + inner cap | 1 | 2 | [59, 100] | 3.8e-02 7.8e-01 | 4.2e-03 3.3e-04 | 3.8e-02 | 0 |
| wave_m03_h30 | F2S6+tc | 4 | 133.3 | failed at step 3: floor | floor: stall at 2.4e-03 G0 + guard refused E1 x2 | 3 | 3 | [18, 25, 27] | 1.1e-02 2.7e-03 2.4e-03 | 9.2e-06 8.8e-06 8.8e-06 | 2.4e-03 | 2 |
| wave_m03_h30 | F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+01) | 1 | 1 | [85] | 2.3e+01 | 9.4e-04 | 2.3e+01 | 0 |
| wave_m03_h30 | F3adk2F1S6+tc | 2 | 66.7 | ok | capped pass(es) | 2 | 2 | [23, 100] | 5.0e-03 6.0e-04 | 2.3e-06 2.4e-06 | - | 0 |
| wave_m03_h30 | F3adk2F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-02 G0 + inner cap | 1 | 2 | [67, 100] | 2.2e-02 2.1e-02 | 1.2e-04 4.0e-05 | 2.1e-02 | 0 |
| wave_m03_h30 | F3adk2F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: stall at 4.8e-02 G0 + inner cap | 1 | 2 | [71, 100] | 4.8e-02 8.2e-01 | 4.0e-03 3.2e-04 | 4.8e-02 | 0 |
| wave_m03_h30 | F3adk2F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.8e+00) | 1 | 1 | [82] | 8.8e+00 | 3.7e-03 | 8.8e+00 | 0 |
| wave_m03_h30 | Hcg10+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 6.0e-03 G0 | 1 | 2 | [6, 20] | 6.0e-03 7.6e-03 | 4.4e-06 4.4e-06 | 6.0e-03 | 0 |
| wave_m03_h30 | Hcg10+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.2e-02 G0 + inner cap | 1 | 2 | [36, 100] | 1.2e-02 7.2e-02 | 7.7e-05 3.7e-05 | 1.2e-02 | 0 |
| wave_m03_h30 | Hcg10+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.3e+00) | 1 | 1 | [59] | 4.3e+00 | 6.3e-03 | 4.3e+00 | 0 |
| wave_m03_h30 | Hcg10+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.6e+05) + inner cap | 1 | 1 | [100] | 7.6e+05 | 3.9e+01 | 7.6e+05 | 0 |
| wave_m03_h30 | Hcg10+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+05) + inner cap | 1 | 1 | [100] | 3.6e+05 | 2.3e+01 | 3.6e+05 | 0 |
| wave_m03_h30 | Hcg10+nokept+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 6.0e-03 G0 | 1 | 2 | [6, 26] | 6.0e-03 7.3e-03 | 4.4e-06 4.3e-06 | 6.0e-03 | 0 |
| wave_m03_h30 | Hcg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.2e-02 G0 + inner cap | 1 | 2 | [36, 100] | 1.2e-02 3.2e-01 | 7.7e-05 4.3e-05 | 1.2e-02 | 0 |
| wave_m03_h30 | Hcg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.3e+00) | 1 | 1 | [59] | 4.3e+00 | 6.3e-03 | 4.3e+00 | 0 |
| wave_m03_h30 | Hcg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.6e+05) + inner cap | 1 | 1 | [100] | 7.6e+05 | 3.9e+01 | 7.6e+05 | 0 |
| wave_m03_h30 | Hcg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.6e+05) + inner cap | 1 | 1 | [100] | 3.6e+05 | 2.3e+01 | 3.6e+05 | 0 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 2 | 66.7 | ok | capped pass(es) | 20 | 2 | [15, 100] | 3.7e-03 5.6e-04 | 3.2e-07 2.9e-07 | - | 0 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 2 | 66.7 | ok | capped pass(es) | 21 | 2 | [15, 100] | 3.7e-03 7.2e-04 | 3.3e-07 2.9e-07 | - | 0 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.9e-03 G0 + inner cap | 1 | 2 | [51, 100] | 8.2e-03 7.9e-03 | 5.0e-05 4.0e-05 | 7.9e-03 | 0 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.3e+00) + inner cap + guard refused E1 x1 | 1 | 5 | [72, 88, 88, 83, 100] | 8.0e-02 5.7e-02 4.6e-02 2.2e-02 1.3e+00 | 1.3e-03 5.1e-04 4.0e-04 3.8e-04 2.0e-04 | 2.2e-02 | 1 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.6e+00) | 1 | 1 | [82] | 1.6e+00 | 4.3e-02 | 1.6e+00 | 0 |
| wave_m03_h30 | F3adk2F1cg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+01) + inner cap | 1 | 1 | [100] | 2.8e+01 | 2.1e-01 | 2.8e+01 | 0 |
| wave_m07_h0 | H | 8 | 8.9 | ok | capped pass(es) | 2 | 2 | [100, 97] | 1.4e-02 3.0e-04 | 4.1e-04 4.1e-04 | - | 0 |
| wave_m07_h0 | H | 8 | 8.9 | ok | capped pass(es) | 3 | 3 | [100, 100, 43] | 7.2e-02 3.2e-03 1.5e-04 | 4.5e-04 4.1e-04 4.1e-04 | - | 1 |
| wave_m07_h0 | H | 8 | 8.9 | ok | capped pass(es) | 4 | 3 | [100, 83, 53] | 7.7e-02 2.9e-03 1.3e-04 | 4.6e-04 4.1e-04 4.1e-04 | - | 1 |
| wave_m07_h0 | H | 16 | 17.8 | failed at step 2: pass cap | capped pass(es) [earlier step] | 1 | 3 | [81, 100, 100] | 5.4e-02 2.6e-03 7.5e-04 | 9.6e-03 8.4e-03 8.4e-03 | - | 1 |
| wave_m07_h0 | H | 16 | 17.8 | failed at step 2: pass cap | pass cap + inner cap + guard refused E1 x4 | 2 | 10 | [100, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 2.1e-01 1.9e-02 1.0e-02 7.6e-03 5.8e-03 4.3e-03 2.9e-03 2.1e-03 1.5e-03 1.1e-03 | 4.7e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 3.9e-03 | - | 4 |
| wave_m07_h0 | H | 32 | 35.6 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [73, 100, 100] | 4.4e-02 1.8e-03 3.1e-04 | 5.6e-02 5.6e-02 5.6e-02 | - | 1 |
| wave_m07_h0 | H | 32 | 35.6 | failed at step 2: floor | floor: stall at 1.1e-02 G0 + inner cap + guard refused E1 x2 | 2 | 3 | [100, 100, 100] | 1.1e-01 1.2e-02 1.1e-02 | 1.2e-02 7.0e-03 6.9e-03 | 1.1e-02 | 2 |
| wave_m07_h0 | F1 | 8 | 8.9 | ok | capped pass(es) | 4 | 2 | [100, 63] | 1.3e-02 2.7e-04 | 4.1e-04 4.0e-04 | - | 0 |
| wave_m07_h0 | F1 | 8 | 8.9 | ok | capped pass(es) | 5 | 2 | [100, 60] | 1.3e-02 2.6e-04 | 4.0e-04 4.0e-04 | - | 0 |
| wave_m07_h0 | F1 | 8 | 8.9 | ok | capped pass(es) | 7 | 2 | [100, 63] | 1.3e-02 2.6e-04 | 4.0e-04 4.0e-04 | - | 0 |
| wave_m07_h0 | F1 | 16 | 17.8 | cell wall cap after step 27 | capped pass(es) [earlier step] | 1 | 3 | [100, 83, 56] | 9.0e-02 6.2e-03 3.7e-04 | 1.1e-02 8.4e-03 8.4e-03 | - | 0 |
| wave_m07_h0 | F1 | 16 | 17.8 | cell wall cap after step 27 | capped pass(es) [earlier step] | 2 | 4 | [100, 92, 54, 56] | 2.2e-01 2.7e-02 1.4e-03 8.0e-05 | 5.8e-03 4.0e-03 3.9e-03 3.9e-03 | - | 1 |
| wave_m07_h0 | F1 | 16 | 17.8 | cell wall cap after step 27 | capped pass(es) [earlier step] | 3 | 3 | [100, 84, 58] | 1.6e-01 1.2e-02 5.1e-04 | 4.4e-03 3.4e-03 3.4e-03 | - | 0 |
| wave_m07_h0 | F1 | 32 | 35.6 | failed at step 16: floor | capped pass(es) [earlier step] | 1 | 4 | [100, 100, 55, 68] | 1.7e-01 8.1e-02 6.8e-03 2.3e-04 | 6.0e-02 5.7e-02 5.6e-02 5.6e-02 | - | 1 |
| wave_m07_h0 | F1 | 32 | 35.6 | failed at step 16: floor | capped pass(es) [earlier step] | 2 | 4 | [100, 100, 24, 56] | 5.8e-01 4.7e-01 6.3e-02 5.4e-04 | 4.9e-02 4.3e-02 8.9e-03 6.9e-03 | - | 0 |
| wave_m07_h0 | F1 | 32 | 35.6 | failed at step 16: floor | capped pass(es) [earlier step] | 3 | 4 | [100, 100, 28, 74] | 4.7e-01 2.3e-01 6.4e-03 6.2e-05 | 1.9e-02 1.2e-02 4.6e-03 4.6e-03 | - | 1 |
| wave_m07_h0 | F3adk2F1 | 8 | 8.9 | ok | capped pass(es) | 3 | 2 | [100, 46] | 1.3e-02 2.7e-04 | 4.1e-04 4.1e-04 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 8 | 8.9 | ok | capped pass(es) | 4 | 2 | [100, 53] | 1.3e-02 2.7e-04 | 4.1e-04 4.0e-04 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 8 | 8.9 | ok | capped pass(es) | 5 | 2 | [100, 55] | 1.3e-02 2.6e-04 | 4.0e-04 4.0e-04 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 1 | 3 | [100, 66, 43] | 7.7e-02 4.8e-03 3.1e-04 | 1.1e-02 8.4e-03 8.4e-03 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 2 | 3 | [100, 74, 39] | 1.3e-01 9.0e-03 6.2e-04 | 4.4e-03 3.9e-03 3.9e-03 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 16 | 17.8 | ok | capped pass(es) | 3 | 4 | [100, 100, 100, 84] | 1.9e-01 2.0e-02 2.5e-03 9.2e-05 | 4.8e-03 3.4e-03 3.4e-03 3.4e-03 | - | 1 |
| wave_m07_h0 | F3adk2F1 | 32 | 35.6 | cell wall cap after step 23 | capped pass(es) [earlier step] | 1 | 4 | [100, 100, 28, 49] | 9.3e-02 2.6e-02 2.3e-03 8.4e-05 | 5.6e-02 5.6e-02 5.6e-02 5.6e-02 | - | 1 |
| wave_m07_h0 | F3adk2F1 | 32 | 35.6 | cell wall cap after step 23 | capped pass(es) [earlier step] | 2 | 4 | [100, 100, 38, 66] | 3.1e-01 2.3e-01 4.6e-02 5.8e-04 | 2.4e-02 2.1e-02 8.1e-03 6.9e-03 | - | 0 |
| wave_m07_h0 | F3adk2F1 | 32 | 35.6 | cell wall cap after step 23 | capped pass(es) [earlier step] | 3 | 4 | [100, 100, 29, 77] | 5.1e-01 2.2e-01 5.6e-03 5.9e-05 | 2.0e-02 1.1e-02 4.6e-03 4.6e-03 | - | 1 |
| wave_m07_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 2 | [67, 14] | 3.3e-01 2.2e+00 | 2.1e-05 9.3e-05 | 3.3e-01 | 0 |
| wave_m07_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+01) | 1 | 1 | [85] | 2.1e+01 | 3.2e-03 | 2.1e+01 | 0 |
| wave_m07_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.5e+04) | 1 | 1 | [98] | 7.5e+04 | 4.8e+00 | 7.5e+04 | 0 |
| wave_m07_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+03) | 1 | 1 | [87] | 1.4e+03 | 3.1e-01 | 1.4e+03 | 0 |
| wave_m07_h30 | H+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 3.3e-01 G0 + guard refused E1 x1 | 1 | 2 | [67, 76] | 3.3e-01 3.7e-01 | 2.1e-05 2.0e-05 | 3.3e-01 | 1 |
| wave_m07_h30 | H+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+01) | 1 | 1 | [85] | 2.1e+01 | 3.2e-03 | 2.1e+01 | 0 |
| wave_m07_h30 | H+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.5e+04) | 1 | 1 | [98] | 7.5e+04 | 4.8e+00 | 7.5e+04 | 0 |
| wave_m07_h30 | H+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+03) | 1 | 1 | [87] | 1.4e+03 | 3.1e-01 | 1.4e+03 | 0 |
| wave_m07_h30 | H+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.6e+00) | 1 | 2 | [67, 13] | 3.3e-01 1.6e+00 | 2.1e-05 4.6e-05 | 3.3e-01 | 0 |
| wave_m07_h30 | H+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+01) | 1 | 1 | [85] | 2.1e+01 | 3.2e-03 | 2.1e+01 | 0 |
| wave_m07_h30 | H+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.5e+04) | 1 | 1 | [98] | 7.5e+04 | 4.8e+00 | 7.5e+04 | 0 |
| wave_m07_h30 | H+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+03) | 1 | 1 | [87] | 1.4e+03 | 3.1e-01 | 1.4e+03 | 0 |
| wave_m07_h30 | H+cs | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.6e+00) | 1 | 2 | [71, 11] | 5.9e-01 2.6e+00 | 1.3e-04 1.0e-04 | 5.9e-01 | 0 |
| wave_m07_h30 | F1 | 2 | 66.7 | failed at step 3: floor | floor: stall at 1.5e-03 G0 + guard refused E1 x1 | 3 | 3 | [60, 27, 3] | 7.6e-03 1.5e-03 1.6e-03 | 3.9e-07 4.1e-07 4.3e-07 | 1.5e-03 | 1 |
| wave_m07_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.7e-02 G0 | 1 | 2 | [77, 15] | 2.7e-02 3.6e-02 | 1.3e-04 3.9e-05 | 2.7e-02 | 0 |
| wave_m07_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: stall at 1.9e-01 G0 | 1 | 2 | [78, 10] | 1.9e-01 1.9e-01 | 3.0e-03 2.8e-03 | 1.9e-01 | 0 |
| wave_m07_h30 | F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 1 | [87] | 2.2e+00 | 3.8e-02 | 2.2e+00 | 0 |
| wave_m07_h30 | F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.9e+02) | 1 | 2 | [78, 17] | 8.2e-02 4.9e+02 | 1.6e-01 5.4e-01 | 8.2e-02 | 0 |
| wave_m07_h30 | F2 | 2 | 66.7 | failed at step 2: floor | floor: stall at 1.7e-03 G0 + guard refused E1 x1 | 2 | 3 | [20, 34, 20] | 5.5e-03 1.8e-03 1.7e-03 | 1.2e-06 1.2e-06 1.2e-06 | 1.7e-03 | 1 |
| wave_m07_h30 | F2 | 4 | 133.3 | failed at step 1: floor | floor: stall at 4.6e-01 G0 | 1 | 2 | [73, 3] | 4.6e-01 6.9e-01 | 2.2e-04 9.7e-05 | 4.6e-01 | 0 |
| wave_m07_h30 | F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+00) | 1 | 1 | [85] | 1.2e+00 | 3.5e-03 | 1.2e+00 | 0 |
| wave_m07_h30 | F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 5.3e+02) + inner cap | 1 | 1 | [100] | 5.3e+02 | 6.8e-02 | 5.3e+02 | 0 |
| wave_m07_h30 | F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.0e+02) | 1 | 1 | [97] | 4.0e+02 | 2.1e-01 | 4.0e+02 | 0 |
| wave_m07_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-02 G0 | 1 | 2 | [81, 15] | 2.1e-02 3.4e-02 | 3.7e-05 2.6e-05 | 2.1e-02 | 0 |
| wave_m07_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.6e+00) | 1 | 3 | [84, 7, 7] | 1.3e-01 6.0e-02 1.6e+00 | 2.8e-03 2.4e-03 2.2e-03 | 6.0e-02 | 0 |
| wave_m07_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [86] | 2.3e+00 | 3.8e-02 | 2.3e+00 | 0 |
| wave_m07_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+00) | 1 | 2 | [79, 13] | 3.9e-01 2.0e+00 | 1.5e-01 1.6e-01 | 3.9e-01 | 0 |
| wave_m07_h30 | F3adk2F1+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-02 G0 | 1 | 2 | [81, 90] | 2.1e-02 2.3e-02 | 3.7e-05 2.1e-05 | 2.1e-02 | 0 |
| wave_m07_h30 | F3adk2F1+nokept | 8 | 266.7 | failed at step 1: floor | floor: stall at 1.3e-01 G0 + guard refused E1 x1 | 1 | 2 | [84, 91] | 1.3e-01 2.0e-01 | 2.8e-03 2.6e-03 | 1.3e-01 | 1 |
| wave_m07_h30 | F3adk2F1+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [86] | 2.3e+00 | 3.8e-02 | 2.3e+00 | 0 |
| wave_m07_h30 | F3adk2F1+nokept | 32 | 1066.7 | failed at step 1: floor | floor: stall at 3.9e-01 G0 | 1 | 2 | [79, 92] | 3.9e-01 9.8e-01 | 1.5e-01 1.6e-01 | 3.9e-01 | 0 |
| wave_m07_h30 | F3adk2F1+recompute | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.1e-02 G0 | 1 | 2 | [81, 15] | 2.1e-02 5.8e-02 | 3.7e-05 2.7e-05 | 2.1e-02 | 0 |
| wave_m07_h30 | F3adk2F1+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.3e+00) | 1 | 3 | [84, 7, 10] | 1.3e-01 6.1e-02 5.3e+00 | 2.8e-03 2.4e-03 2.2e-03 | 6.1e-02 | 0 |
| wave_m07_h30 | F3adk2F1+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [86] | 2.3e+00 | 3.8e-02 | 2.3e+00 | 0 |
| wave_m07_h30 | F3adk2F1+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.6e+00) | 1 | 2 | [79, 14] | 3.9e-01 2.6e+00 | 1.5e-01 1.6e-01 | 3.9e-01 | 0 |
| wave_m07_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+00) | 1 | 2 | [72, 5] | 7.0e-01 1.4e+00 | 1.3e-04 2.8e-04 | 7.0e-01 | 0 |
| wave_m07_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.2e+00) | 1 | 1 | [77] | 4.2e+00 | 3.3e-03 | 4.2e+00 | 0 |
| wave_m07_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 5.9e+04) + inner cap | 1 | 1 | [100] | 5.9e+04 | 1.5e+00 | 5.9e+04 | 0 |
| wave_m07_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.4e+03) | 1 | 1 | [95] | 3.4e+03 | 3.9e-01 | 3.4e+03 | 0 |
| wave_m07_h30 | F1S6+tc | 2 | 66.7 | failed at step 19: non-finite | capped pass(es) [earlier step] | 14 | 3 | [45, 100, 0] | 5.7e-03 6.5e-04 1.5e-03 | 2.5e-07 2.8e-07 2.8e-07 | 6.5e-04 | 1 |
| wave_m07_h30 | F1S6+tc | 2 | 66.7 | failed at step 19: non-finite | non-finite + inner cap + guard refused E1 x1 | 19 | 6 | [38, 40, 100, 0, 0, 0] | 6.5e-03 6.9e-04 1.1e-01 2.9e+02 9.8e+05 - | 3.5e-07 2.8e-07 2.8e-07 6.2e-06 2.1e-01 - | 6.9e-04 | 1 |
| wave_m07_h30 | F1S6+tc | 4 | 133.3 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 4 | [75, 100, 0, 0] | 1.3e-02 6.5e-03 4.9e-03 3.3e-04 | 3.3e-05 2.1e-05 2.1e-05 2.1e-05 | - | 1 |
| wave_m07_h30 | F1S6+tc | 4 | 133.3 | failed at step 2: floor | floor: stall at 1.5e-02 G0 + inner cap + guard refused E1 x1 | 2 | 3 | [82, 100, 0] | 2.4e-02 1.5e-02 3.7e-02 | 2.3e-05 9.1e-06 9.2e-06 | 1.5e-02 | 1 |
| wave_m07_h30 | F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+01) + inner cap | 1 | 2 | [85, 100] | 1.2e-01 1.7e+01 | 3.5e-03 2.7e-04 | 1.2e-01 | 0 |
| wave_m07_h30 | F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+00) | 1 | 2 | [72, 3] | 7.8e-01 1.4e+00 | 2.0e-05 3.5e-05 | 7.8e-01 | 0 |
| wave_m07_h30 | F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.7e+01) + inner cap | 1 | 1 | [100] | 8.7e+01 | 7.5e-03 | 8.7e+01 | 0 |
| wave_m07_h30 | F3adk2F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.2e-03 G0 + inner cap + guard refused E1 x1 | 1 | 3 | [74, 100, 0] | 1.2e-02 7.2e-03 1.3e-02 | 6.2e-05 2.1e-05 2.1e-05 | 7.2e-03 | 1 |
| wave_m07_h30 | F3adk2F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.3e+00) + inner cap | 1 | 2 | [83, 100] | 1.2e-01 4.3e+00 | 2.6e-03 2.5e-04 | 1.2e-01 | 0 |
| wave_m07_h30 | F3adk2F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 3.6e-03 G0 + guard refused E1 x2 | 1 | 3 | [20, 52, 13] | 1.1e-02 3.6e-03 7.4e-03 | 2.3e-05 2.1e-05 2.1e-05 | 3.6e-03 | 2 |
| wave_m07_h30 | F3adk2F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.6e+00) | 1 | 1 | [95] | 8.6e+00 | 4.7e-03 | 8.6e+00 | 0 |
| wave_m07_h30 | Hcg10+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 3.5e-02 G0 + inner cap | 1 | 2 | [22, 100] | 3.8e-02 3.5e-02 | 6.9e-05 2.2e-05 | 3.5e-02 | 0 |
| wave_m07_h30 | Hcg10+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+01) + inner cap | 1 | 1 | [100] | 2.8e+01 | 7.4e-04 | 2.8e+01 | 0 |
| wave_m07_h30 | Hcg10+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+02) + inner cap | 1 | 1 | [100] | 1.2e+02 | 3.7e-02 | 1.2e+02 | 0 |
| wave_m07_h30 | Hcg10+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+02) + inner cap | 1 | 1 | [100] | 1.1e+02 | 9.6e-02 | 1.1e+02 | 0 |
| wave_m07_h30 | Hcg10+nokept+tc | 4 | 133.3 | failed at step 5: floor | floor: stall at 4.7e-02 G0 + inner cap | 5 | 2 | [22, 100] | 4.7e-02 1.6e-01 | 2.2e-05 8.3e-06 | 4.7e-02 | 0 |
| wave_m07_h30 | Hcg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.8e+01) + inner cap | 1 | 1 | [100] | 2.8e+01 | 7.4e-04 | 2.8e+01 | 0 |
| wave_m07_h30 | Hcg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.2e+02) + inner cap | 1 | 1 | [100] | 1.2e+02 | 3.7e-02 | 1.2e+02 | 0 |
| wave_m07_h30 | Hcg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+02) + inner cap | 1 | 1 | [100] | 1.1e+02 | 9.6e-02 | 1.1e+02 | 0 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 2 | 66.7 | ok | capped pass(es) | 5 | 3 | [12, 100, 25] | 6.7e-03 1.6e-03 4.8e-05 | 3.8e-07 2.8e-07 2.8e-07 | - | 0 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 2 | 66.7 | ok | capped pass(es) | 23 | 3 | [12, 100, 22] | 6.2e-03 1.7e-03 1.6e-05 | 3.7e-07 2.8e-07 2.8e-07 | - | 0 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.7e-03 G0 + inner cap + guard refused E1 x2 | 1 | 4 | [56, 100, 100, 100] | 1.3e-02 3.9e-03 1.7e-03 3.3e-03 | 3.2e-05 2.1e-05 2.1e-05 2.1e-05 | 1.7e-03 | 2 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: stall at 2.2e-01 G0 + inner cap | 1 | 2 | [100, 98] | 2.3e-01 2.2e-01 | 1.4e-03 1.0e-03 | 2.2e-01 | 0 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: stall at 1.2e-01 G0 + inner cap + guard refused E1 x3 | 1 | 4 | [100, 100, 92, 100] | 7.0e-01 3.3e-01 1.3e-01 1.2e-01 | 3.7e-02 3.6e-02 3.5e-02 3.5e-02 | 1.2e-01 | 3 |
| wave_m07_h30 | F3adk2F1cg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: stall at 2.0e-01 G0 + inner cap + guard refused E1 x1 | 1 | 3 | [90, 100, 100] | 3.3e-01 2.0e-01 2.7e-01 | 1.5e-01 1.5e-01 1.7e-01 | 2.0e-01 | 1 |
| spot_m03_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.2e-02 G0 + guard refused E1 x1 | 1 | 3 | [22, 43, 25] | 3.6e-02 1.2e-02 5.7e-02 | 1.4e-04 9.6e-05 1.0e-04 | 1.2e-02 | 1 |
| spot_m03_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [85] | 2.3e+00 | 1.7e-03 | 2.3e+00 | 0 |
| spot_m03_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+03) + inner cap | 1 | 1 | [100] | 1.7e+03 | 6.8e-01 | 1.7e+03 | 0 |
| spot_m03_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+06) + inner cap | 1 | 1 | [100] | 1.7e+06 | 9.9e+03 | 1.7e+06 | 0 |
| spot_m03_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+12) + inner cap | 1 | 1 | [100] | 5.0e+12 | 3.9e+11 | 5.0e+12 | 0 |
| spot_m03_h30 | H+nokept | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [85] | 2.3e+00 | 1.7e-03 | 2.3e+00 | 0 |
| spot_m03_h30 | H+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+03) + inner cap | 1 | 1 | [100] | 1.7e+03 | 6.8e-01 | 1.7e+03 | 0 |
| spot_m03_h30 | H+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+06) + inner cap | 1 | 1 | [100] | 1.7e+06 | 9.9e+03 | 1.7e+06 | 0 |
| spot_m03_h30 | H+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+12) + inner cap | 1 | 1 | [100] | 5.0e+12 | 3.9e+11 | 5.0e+12 | 0 |
| spot_m03_h30 | H+recompute | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.2e-02 G0 + guard refused E1 x1 | 1 | 3 | [22, 39, 31] | 3.6e-02 1.2e-02 4.9e-02 | 1.4e-04 9.7e-05 9.8e-05 | 1.2e-02 | 1 |
| spot_m03_h30 | H+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [85] | 2.3e+00 | 1.7e-03 | 2.3e+00 | 0 |
| spot_m03_h30 | H+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+03) + inner cap | 1 | 1 | [100] | 1.7e+03 | 6.8e-01 | 1.7e+03 | 0 |
| spot_m03_h30 | H+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+06) + inner cap | 1 | 1 | [100] | 1.7e+06 | 9.9e+03 | 1.7e+06 | 0 |
| spot_m03_h30 | H+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+12) + inner cap | 1 | 1 | [100] | 5.0e+12 | 3.9e+11 | 5.0e+12 | 0 |
| spot_m03_h30 | F1 | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.2e-03 G0 + guard refused E1 x2 | 1 | 6 | [36, 32, 25, 2, 0, 3] | 3.6e-02 1.2e-02 6.2e-03 3.8e-03 1.2e-03 3.0e-03 | 1.4e-04 9.6e-05 9.8e-05 9.6e-05 9.6e-05 9.7e-05 | 1.2e-03 | 2 |
| spot_m03_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.6e-02 G0 | 1 | 4 | [93, 7, 2, 2] | 1.2e-01 8.4e-02 2.6e-02 1.8e-01 | 1.5e-03 9.2e-04 8.6e-04 8.0e-04 | 2.6e-02 | 0 |
| spot_m03_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) + inner cap | 1 | 1 | [100] | 2.3e+00 | 9.7e-03 | 2.3e+00 | 0 |
| spot_m03_h30 | F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+02) + inner cap | 1 | 1 | [100] | 1.0e+02 | 4.3e-01 | 1.0e+02 | 0 |
| spot_m03_h30 | F1 | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | F2 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+00) + guard refused E1 x1 | 1 | 3 | [29, 47, 14] | 1.3e-01 8.3e-02 1.0e+00 | 1.3e-03 5.4e-04 4.7e-04 | 8.3e-02 | 1 |
| spot_m03_h30 | F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.4e+02) + inner cap | 1 | 1 | [100] | 9.4e+02 | 8.4e-02 | 9.4e+02 | 0 |
| spot_m03_h30 | F2 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.5e+05) + inner cap | 1 | 1 | [100] | 1.5e+05 | 2.8e+02 | 1.5e+05 | 0 |
| spot_m03_h30 | F2 | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | F3adk2F1 | 2 | 66.7 | failed at step 22: floor | floor: stall at 2.4e-03 G0 + guard refused E1 x2 | 22 | 5 | [28, 26, 27, 10, 3] | 3.4e-01 3.5e-02 2.8e-03 2.4e-03 3.1e-03 | 1.3e-05 1.1e-05 1.1e-05 1.1e-05 1.1e-05 | 2.4e-03 | 2 |
| spot_m03_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+00) | 1 | 2 | [96, 6] | 1.4e-01 1.1e+00 | 1.4e-03 2.7e-03 | 1.4e-01 | 0 |
| spot_m03_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.8e+00) + inner cap | 1 | 1 | [100] | 4.8e+00 | 2.2e-02 | 4.8e+00 | 0 |
| spot_m03_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.6e+01) + inner cap | 1 | 1 | [100] | 4.6e+01 | 4.2e-01 | 4.6e+01 | 0 |
| spot_m03_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+01) + inner cap | 1 | 1 | [100] | 2.0e+01 | 5.4e+00 | 2.0e+01 | 0 |
| spot_m03_h30 | F3adk2F1+nokept | 4 | 133.3 | failed at step 1: floor | floor: stall at 9.2e-02 G0 | 1 | 3 | [96, 98, 94] | 1.4e-01 9.2e-02 1.5e-01 | 1.4e-03 5.2e-04 5.2e-04 | 9.2e-02 | 0 |
| spot_m03_h30 | F3adk2F1+nokept | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.8e+00) + inner cap | 1 | 1 | [100] | 4.8e+00 | 2.2e-02 | 4.8e+00 | 0 |
| spot_m03_h30 | F3adk2F1+nokept | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.6e+01) + inner cap | 1 | 1 | [100] | 4.6e+01 | 4.2e-01 | 4.6e+01 | 0 |
| spot_m03_h30 | F3adk2F1+nokept | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+01) + inner cap | 1 | 1 | [100] | 2.0e+01 | 5.4e+00 | 2.0e+01 | 0 |
| spot_m03_h30 | F3adk2F1+recompute | 2 | 66.7 | failed at step 21: floor | floor: stall at 5.7e-03 G0 + guard refused E1 x1 | 21 | 4 | [31, 28, 28, 4] | 4.0e-01 4.1e-02 5.7e-03 9.2e-03 | 1.2e-05 1.1e-05 1.1e-05 1.1e-05 | 5.7e-03 | 1 |
| spot_m03_h30 | F3adk2F1+recompute | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+00) | 1 | 2 | [96, 6] | 1.4e-01 1.1e+00 | 1.4e-03 2.7e-03 | 1.4e-01 | 0 |
| spot_m03_h30 | F3adk2F1+recompute | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 4.8e+00) + inner cap | 1 | 1 | [100] | 4.8e+00 | 2.2e-02 | 4.8e+00 | 0 |
| spot_m03_h30 | F3adk2F1+recompute | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 4.6e+01) + inner cap | 1 | 1 | [100] | 4.6e+01 | 4.2e-01 | 4.6e+01 | 0 |
| spot_m03_h30 | F3adk2F1+recompute | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+01) + inner cap | 1 | 1 | [100] | 2.0e+01 | 5.4e+00 | 2.0e+01 | 0 |
| spot_m03_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: floor | floor: stall at 4.6e-02 G0 + guard refused E1 x2 | 1 | 4 | [15, 18, 21, 28] | 1.3e-01 7.9e-02 4.6e-02 4.9e-02 | 1.3e-03 5.5e-04 4.9e-04 4.8e-04 | 4.6e-02 | 2 |
| spot_m03_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.1e+02) + inner cap | 1 | 1 | [100] | 5.1e+02 | 3.2e-02 | 5.1e+02 | 0 |
| spot_m03_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | F1S6+tc | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.4e-03 G0 + guard refused E1 x2 | 1 | 6 | [39, 33, 13, 6, 1, 0] | 3.6e-02 1.2e-02 4.6e-03 1.9e-03 1.4e-03 1.5e-03 | 1.4e-04 9.6e-05 9.6e-05 9.7e-05 9.7e-05 9.7e-05 | 1.4e-03 | 2 |
| spot_m03_h30 | F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.1e-02 G0 + inner cap + guard refused E1 x1 | 1 | 3 | [93, 100, 0] | 1.2e-01 7.1e-02 2.2e-01 | 1.6e-03 5.5e-04 4.9e-04 | 7.1e-02 | 1 |
| spot_m03_h30 | F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.0e+00) + inner cap | 1 | 1 | [100] | 2.0e+00 | 1.0e-02 | 2.0e+00 | 0 |
| spot_m03_h30 | F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 5.4e-02 G0 + guard refused E1 x2 | 1 | 4 | [21, 32, 25, 10] | 1.3e-01 7.9e-02 5.4e-02 2.7e-01 | 1.3e-03 5.5e-04 5.0e-04 5.4e-04 | 5.4e-02 | 2 |
| spot_m03_h30 | F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+03) + inner cap | 1 | 1 | [100] | 2.7e+03 | 1.1e-01 | 2.7e+03 | 0 |
| spot_m03_h30 | F3adk2F1S6+tc | 2 | 66.7 | ok | capped pass(es) | 1 | 6 | [27, 28, 29, 2, 5, 100] | 3.4e-02 1.2e-02 4.7e-03 2.1e-03 7.5e-04 9.5e-04 | 1.4e-04 9.6e-05 9.7e-05 9.7e-05 9.6e-05 9.7e-05 | 7.5e-04 | 2 |
| spot_m03_h30 | F3adk2F1S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 7.9e-02 G0 + inner cap + guard refused E1 x1 | 1 | 3 | [95, 100, 0] | 1.2e-01 7.9e-02 8.9e-02 | 1.6e-03 5.5e-04 4.9e-04 | 7.9e-02 | 1 |
| spot_m03_h30 | F3adk2F1S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.2e+00) + inner cap | 1 | 1 | [100] | 3.2e+00 | 1.5e-02 | 3.2e+00 | 0 |
| spot_m03_h30 | F3adk2F2S6+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 1.4e-02 G0 + guard refused E1 x4 | 1 | 6 | [12, 18, 12, 12, 15, 12] | 1.3e-01 7.9e-02 4.6e-02 2.6e-02 1.4e-02 3.3e-02 | 1.3e-03 5.5e-04 4.9e-04 4.8e-04 4.8e-04 4.8e-04 | 1.4e-02 | 4 |
| spot_m03_h30 | F3adk2F2S6+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.3e+03) + inner cap | 1 | 1 | [100] | 1.3e+03 | 7.4e-02 | 1.3e+03 | 0 |
| spot_m03_h30 | Hcg10+tc | 2 | 66.7 | failed at step 2: floor | floor: stall at 1.2e-02 G0 | 2 | 2 | [6, 24] | 1.2e-02 1.6e-02 | 3.9e-05 3.6e-05 | 1.2e-02 | 0 |
| spot_m03_h30 | Hcg10+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.5e+01) + inner cap | 1 | 2 | [63, 100] | 1.4e-01 3.5e+01 | 1.7e-03 2.7e-03 | 1.4e-01 | 0 |
| spot_m03_h30 | Hcg10+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.0e+03) + inner cap | 1 | 1 | [100] | 8.0e+03 | 5.6e-01 | 8.0e+03 | 0 |
| spot_m03_h30 | Hcg10+tc | 16 | 533.3 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | Hcg10+tc | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | Hcg10+nokept+tc | 2 | 66.7 | failed at step 2: floor | floor: stall at 1.1e-02 G0 | 2 | 2 | [7, 26] | 1.1e-02 1.4e-02 | 3.8e-05 3.6e-05 | 1.1e-02 | 0 |
| spot_m03_h30 | Hcg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.4e+01) + inner cap | 1 | 2 | [63, 100] | 1.4e-01 2.4e+01 | 1.7e-03 1.6e-03 | 1.4e-01 | 0 |
| spot_m03_h30 | Hcg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.0e+03) + inner cap | 1 | 1 | [100] | 8.0e+03 | 5.6e-01 | 8.0e+03 | 0 |
| spot_m03_h30 | Hcg10+nokept+tc | 16 | 533.3 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | Hcg10+nokept+tc | 32 | 1066.7 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_m03_h30 | F3adk2F1cg10+nokept+tc | 4 | 133.3 | failed at step 1: floor | floor: stall at 2.5e-03 G0 + inner cap + guard refused E1 x4 | 1 | 7 | [87, 95, 91, 91, 90, 100, 91] | 1.3e-01 7.3e-02 3.4e-02 1.2e-02 3.5e-03 2.5e-03 5.5e-03 | 1.4e-03 5.5e-04 4.8e-04 4.8e-04 4.8e-04 4.8e-04 4.8e-04 | 2.5e-03 | 4 |
| spot_m03_h30 | F3adk2F1cg10+nokept+tc | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+00) + inner cap | 1 | 1 | [100] | 1.7e+00 | 1.2e-02 | 1.7e+00 | 0 |
| spot_m03_h30 | F3adk2F1cg10+nokept+tc | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+01) + inner cap | 1 | 1 | [100] | 1.0e+01 | 3.1e-01 | 1.0e+01 | 0 |
| spot_m03_h30 | F3adk2F1cg10+nokept+tc | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+01) + inner cap | 1 | 1 | [100] | 2.1e+01 | 8.5e+00 | 2.1e+01 | 0 |
| sod_h0 | H | 1 | 1.1 | failed at step 5: floor | floor: stall at 3.7e-02 G0 | 5 | 3 | [10, 10, 9] | 1.9e-01 4.0e-02 3.7e-02 | 4.2e-03 2.4e-03 2.3e-03 | 3.7e-02 | 0 |
| sod_h0 | H | 2 | 2.2 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | H | 4 | 4.4 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | H | 8 | 8.9 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | H | 16 | 17.8 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | H | 32 | 35.6 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F1 | 1 | 1.1 | failed at step 5: floor | floor: stall at 3.8e-02 G0 | 5 | 3 | [7, 7, 6] | 1.9e-01 4.0e-02 3.8e-02 | 4.2e-03 2.4e-03 2.3e-03 | 3.8e-02 | 0 |
| sod_h0 | F1 | 2 | 2.2 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F1 | 4 | 4.4 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F1 | 8 | 8.9 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F1 | 16 | 17.8 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F1 | 32 | 35.6 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F2 | 1 | 1.1 | failed at step 5: floor | floor: stall at 3.7e-02 G0 | 5 | 3 | [7, 4, 5] | 1.9e-01 4.0e-02 3.7e-02 | 4.2e-03 2.4e-03 2.3e-03 | 3.7e-02 | 0 |
| sod_h0 | F2 | 2 | 2.2 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F2 | 4 | 4.4 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F2 | 8 | 8.9 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F2 | 16 | 17.8 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F2 | 32 | 35.6 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F1 | 1 | 1.1 | failed at step 5: floor | floor: stall at 3.8e-02 G0 | 5 | 3 | [7, 7, 6] | 1.9e-01 4.0e-02 3.8e-02 | 4.2e-03 2.4e-03 2.3e-03 | 3.8e-02 | 0 |
| sod_h0 | F3adk2F1 | 2 | 2.2 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F1 | 4 | 4.4 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F1 | 8 | 8.9 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F1 | 16 | 17.8 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F1 | 32 | 35.6 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F2 | 1 | 1.1 | failed at step 5: floor | floor: stall at 3.7e-02 G0 | 5 | 3 | [7, 4, 5] | 1.9e-01 4.0e-02 3.7e-02 | 4.2e-03 2.4e-03 2.3e-03 | 3.7e-02 | 0 |
| sod_h0 | F3adk2F2 | 2 | 2.2 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F2 | 4 | 4.4 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F2 | 8 | 8.9 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F2 | 16 | 17.8 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h0 | F3adk2F2 | 32 | 35.6 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | H | 0.25 | 8.3 | failed at step 5: floor | floor: stall at 1.1e-03 G0 | 5 | 5 | [3, 2, 1, 1, 2] | 1.7e-01 4.9e-02 1.6e-02 1.1e-03 1.3e-03 | 2.9e-05 1.2e-05 1.6e-05 1.8e-05 1.8e-05 | 1.1e-03 | 0 |
| sod_h30 | H | 0.5 | 16.7 | failed at step 1: floor | floor: stall at 1.3e-02 G0 + guard refused E1 x1 | 1 | 6 | [3, 2, 3, 3, 1, 1] | 7.4e-01 8.7e-02 3.3e-02 1.9e-02 1.4e-02 1.3e-02 | 8.3e-03 3.5e-03 2.2e-03 2.2e-03 2.4e-03 2.5e-03 | 1.3e-02 | 1 |
| sod_h30 | H | 1 | 33.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [5] | - | - | - | 0 |
| sod_h30 | H | 2 | 66.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | H | 4 | 133.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | H | 8 | 266.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | H | 16 | 533.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | H | 32 | 1066.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F1 | 0.25 | 8.3 | failed at step 6: floor | floor: stall at 1.3e-02 G0 | 6 | 3 | [3, 1, 3] | 4.5e-01 1.3e-02 1.0e-01 | 5.4e-05 4.1e-05 4.4e-05 | 1.3e-02 | 0 |
| sod_h30 | F1 | 0.5 | 16.7 | failed at step 1: floor | floor: stall at 1.3e-01 G0 | 1 | 3 | [3, 2, 3] | 7.8e-01 1.3e-01 1.3e-01 | 8.8e-03 3.3e-03 2.0e-03 | 1.3e-01 | 0 |
| sod_h30 | F1 | 1 | 33.3 | failed at step 1: non-finite | non-finite | 1 | 2 | [5, 5] | 8.6e-01 - | 5.6e-01 - | - | 0 |
| sod_h30 | F1 | 2 | 66.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F1 | 4 | 133.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F1 | 8 | 266.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F1 | 16 | 533.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F1 | 32 | 1066.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F2 | 0.25 | 8.3 | failed at step 9: floor | floor: stall at 2.4e-02 G0 + guard refused E1 x1 | 9 | 3 | [3, 1, 2] | 4.0e-01 2.4e-02 3.8e-02 | 3.1e-05 3.0e-05 3.1e-05 | 2.4e-02 | 1 |
| sod_h30 | F2 | 0.5 | 16.7 | failed at step 1: floor | floor: stall at 4.8e-02 G0 | 1 | 4 | [4, 2, 1, 3] | 6.6e-01 1.6e-01 4.8e-02 4.8e-02 | 7.3e-03 3.6e-03 2.1e-03 2.4e-03 | 4.8e-02 | 0 |
| sod_h30 | F2 | 1 | 33.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [8] | - | - | - | 0 |
| sod_h30 | F2 | 2 | 66.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F2 | 4 | 133.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F2 | 8 | 266.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F2 | 16 | 533.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F2 | 32 | 1066.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F1 | 0.25 | 8.3 | failed at step 7: floor | floor: stall at 2.1e-03 G0 + guard refused E1 x1 | 7 | 5 | [2, 2, 1, 1, 2] | 3.0e-01 7.7e-02 3.2e-02 2.1e-03 2.9e-03 | 9.0e-05 4.9e-05 4.0e-05 3.6e-05 3.6e-05 | 2.1e-03 | 1 |
| sod_h30 | F3adk2F1 | 0.5 | 16.7 | failed at step 1: floor | floor: stall at 2.3e-02 G0 | 1 | 5 | [3, 2, 3, 2, 0] | 7.1e-01 1.5e-01 4.7e-02 2.3e-02 2.7e-02 | 8.0e-03 4.1e-03 2.2e-03 2.3e-03 2.5e-03 | 2.3e-02 | 0 |
| sod_h30 | F3adk2F1 | 1 | 33.3 | failed at step 1: floor | floor: stall at 2.3e-01 G0 | 1 | 2 | [4, 5] | 2.3e-01 4.9e-01 | 1.6e-01 2.1e-01 | 2.3e-01 | 0 |
| sod_h30 | F3adk2F1 | 2 | 66.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F1 | 4 | 133.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F1 | 8 | 266.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F1 | 16 | 533.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F1 | 32 | 1066.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F2 | 0.25 | 8.3 | failed at step 19: floor | floor: stall at 6.8e-03 G0 | 19 | 4 | [2, 2, 1, 2] | 3.6e-01 1.0e-01 6.8e-03 8.0e-03 | 4.6e-05 3.9e-05 3.6e-05 3.6e-05 | 6.8e-03 | 0 |
| sod_h30 | F3adk2F2 | 0.5 | 16.7 | failed at step 1: floor | floor: stall at 2.1e-02 G0 | 1 | 5 | [3, 3, 1, 1, 2] | 6.9e-01 1.7e-01 5.5e-02 2.1e-02 5.4e-02 | 7.7e-03 3.4e-03 2.0e-03 2.1e-03 2.6e-03 | 2.1e-02 | 0 |
| sod_h30 | F3adk2F2 | 1 | 33.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [11] | - | - | - | 0 |
| sod_h30 | F3adk2F2 | 2 | 66.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F2 | 4 | 133.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F2 | 8 | 266.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F2 | 16 | 533.3 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |
| sod_h30 | F3adk2F2 | 32 | 1066.7 | failed at step 1: non-finite: predictor (G0 non-finite before any pass) | non-finite: predictor (G0 non-finite before any pass) | 1 | 0 | [] |  |  | - | 0 |

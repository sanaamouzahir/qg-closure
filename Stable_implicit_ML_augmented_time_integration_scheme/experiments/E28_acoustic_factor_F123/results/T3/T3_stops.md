# E28 T3: every early stop / failed step / capped step (weight set optionB)

Mechanism of the failing step: non-finite (u or G non-finite) / floor (stall floor > 1e-3 G0 -> the ruled rule fails the step) / pass cap (10 passes without acceptance); contributing: inner-cap passes (GCRO hit 100) and guard refusals (E1 would have accepted but |G| > 1e-3 G0).  Capped-but-completed cells are listed too.

| state | arm | CFL | M | status | mechanism | step | passes | inner its per pass | G/G0 per pass | e_est per pass | floor/G0 | guard refusals |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave_rest_h0 | H | 8 | 8.9 | failed at step 3: floor | capped pass(es) [earlier step] | 2 | 5 | [100, 34, 4, 47, 17] | 1.2e-01 2.8e-02 2.2e-03 1.1e-03 8.6e-05 | 2.5e-02 1.3e-02 1.2e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_rest_h0 | H | 8 | 8.9 | failed at step 3: floor | floor: stall at 2.0e-03 G0 + inner cap + guard refused E1 x2 | 3 | 4 | [100, 36, 6, 100] | 1.2e-01 4.3e-02 2.0e-03 3.9e-03 | 3.0e-02 1.3e-02 1.2e-02 1.2e-02 | 2.0e-03 | 2 |
| wave_rest_h0 | H | 16 | 17.8 | failed at step 2: floor | floor: stall at 8.7e-03 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 33, 5, 57] | 4.2e-01 1.6e-01 8.7e-03 1.9e-02 | 4.5e-01 1.7e-01 1.3e-01 1.3e-01 | 8.7e-03 | 2 |
| wave_rest_h0 | H | 32 | 35.6 | failed at step 1: floor | floor: stall at 3.3e-03 G0 + guard refused E1 x3 | 1 | 4 | [74, 20, 28, 25] | 1.0e-01 3.2e-02 3.3e-03 1.0e-02 | 1.8e+00 1.7e+00 1.7e+00 1.7e+00 | 3.3e-03 | 3 |
| wave_rest_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.8e-02 G0 | 1 | 3 | [3, 8, 6] | 3.3e-02 1.8e-02 2.4e-02 | 1.2e-04 1.2e-04 1.7e-04 | 1.8e-02 | 0 |
| wave_rest_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.1e+01) | 1 | 2 | [42, 31] | 6.8e-01 1.1e+01 | 1.0e-02 4.4e-03 | 6.8e-01 | 0 |
| wave_rest_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [34] | 2.3e+00 | 1.6e-01 | 2.3e+00 | 0 |
| wave_rest_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 6.6e+00) | 1 | 1 | [45] | 6.6e+00 | 1.4e+00 | 6.6e+00 | 0 |
| wave_rest_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 3.9e+00) | 1 | 1 | [34] | 3.9e+00 | 1.0e+01 | 3.9e+00 | 0 |
| wave_rest_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.0e+00) | 1 | 2 | [56, 12] | 6.9e-01 1.0e+00 | 5.9e-03 5.7e-03 | 6.9e-01 | 0 |
| wave_rest_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.5e+00) | 1 | 1 | [58] | 1.5e+00 | 1.5e-01 | 1.5e+00 | 0 |
| wave_rest_h30 | F1 | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.9e+00) | 1 | 1 | [63] | 2.9e+00 | 1.4e+00 | 2.9e+00 | 0 |
| wave_rest_h30 | F1 | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+01) | 1 | 1 | [61] | 1.4e+01 | 1.1e+01 | 1.4e+01 | 0 |
| wave_rest_h1000 | H | 0.5 | 555.6 | failed at step 18: floor | floor: stall at 1.5e-03 G0 | 18 | 4 | [1, 4, 2, 5] | 3.2e-02 2.1e-02 1.6e-03 1.5e-03 | 7.5e-05 9.3e-06 5.5e-06 8.9e-07 | 1.5e-03 | 0 |
| wave_rest_h1000 | H | 1 | 1111.1 | failed at step 1: floor | floor: stall at 5.8e-02 G0 + guard refused E1 x1 | 1 | 2 | [25, 20] | 5.8e-02 6.0e-02 | 9.3e-04 9.1e-04 | 5.8e-02 | 1 |
| wave_rest_h1000 | H | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 7.9e+00) | 1 | 1 | [46] | 7.9e+00 | 4.0e-03 | 7.9e+00 | 0 |
| wave_rest_h1000 | H | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 8.4e+00) | 1 | 1 | [56] | 8.4e+00 | 3.5e-02 | 8.4e+00 | 0 |
| wave_rest_h1000 | H | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 8.5e+01) | 1 | 1 | [61] | 8.5e+01 | 4.1e-01 | 8.5e+01 | 0 |
| wave_rest_h1000 | H | 16 | 17777.8 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | H | 32 | 35555.6 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| wave_rest_h1000 | F1 | 0.25 | 277.8 | failed at step 26: floor | floor: stall at 1.7e-03 G0 | 26 | 4 | [1, 3, 0, 0] | 4.6e-03 2.1e-03 1.9e-03 1.7e-03 | 1.8e-05 4.7e-07 1.7e-05 2.2e-06 | 1.7e-03 | 0 |
| wave_rest_h1000 | F1 | 0.5 | 555.6 | failed at step 19: floor | floor: stall at 7.1e-03 G0 | 19 | 2 | [2, 4] | 7.7e-03 7.1e-03 | 5.5e-05 4.3e-06 | 7.1e-03 | 0 |
| wave_rest_h1000 | F1 | 1 | 1111.1 | failed at step 12: floor | floor: stall at 1.8e-03 G0 + guard refused E1 x1 | 12 | 4 | [3, 8, 6, 6] | 4.7e-02 3.8e-02 1.8e-03 1.9e-03 | 2.1e-06 3.7e-06 3.8e-06 3.7e-06 | 1.8e-03 | 1 |
| wave_rest_h1000 | F1 | 2 | 2222.2 | failed at step 1: floor | floor: residual GREW (max G/G0 6.4e+00) | 1 | 2 | [59, 3] | 8.5e-01 6.4e+00 | 6.8e-03 4.1e-03 | 8.5e-01 | 0 |
| wave_rest_h1000 | F1 | 4 | 4444.4 | failed at step 1: floor | floor: residual GREW (max G/G0 4.1e+00) | 1 | 1 | [65] | 4.1e+00 | 3.2e-02 | 4.1e+00 | 0 |
| wave_rest_h1000 | F1 | 8 | 8888.9 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 1 | [64] | 2.2e+00 | 2.8e-01 | 2.2e+00 | 0 |
| wave_rest_h1000 | F1 | 16 | 17777.8 | failed at step 1: non-finite | non-finite + inner cap | 1 | 1 | [100] | - | - | - | 0 |
| spot_rest_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 7.7e-03 G0 + guard refused E1 x1 | 1 | 4 | [7, 18, 11, 7] | 3.7e-02 1.5e-02 7.7e-03 3.5e-02 | 5.1e-03 2.5e-03 2.5e-03 2.8e-03 | 7.7e-03 | 1 |
| spot_rest_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.7e+01) | 1 | 1 | [45] | 2.7e+01 | 5.6e-02 | 2.7e+01 | 0 |
| spot_rest_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 9.4e+01) | 1 | 1 | [58] | 9.4e+01 | 3.3e-01 | 9.4e+01 | 0 |
| spot_rest_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 3.8e+04) | 1 | 1 | [77] | 3.8e+04 | 9.5e+01 | 3.8e+04 | 0 |
| spot_rest_h30 | H | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [68] | - | - | - | 0 |
| spot_rest_h30 | F1 | 1 | 33.3 | failed at step 2: floor | floor: stall at 1.2e-02 G0 | 2 | 2 | [1, 3] | 1.2e-02 1.7e-02 | 1.5e-04 1.5e-04 | 1.2e-02 | 0 |
| spot_rest_h30 | F1 | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.8e+00) | 1 | 1 | [39] | 1.8e+00 | 2.0e-02 | 1.8e+00 | 0 |
| spot_rest_h30 | F1 | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 8.1e+01) | 1 | 1 | [78] | 8.1e+01 | 1.0e-01 | 8.1e+01 | 0 |
| spot_rest_h30 | F1 | 16 | 533.3 | failed at step 1: non-finite | non-finite | 1 | 1 | [96] | - | - | - | 0 |
| spot_rest_h30 | F1 | 32 | 1066.7 | failed at step 1: non-finite | non-finite | 1 | 1 | [93] | - | - | - | 0 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 1 | 2 | [75, 100] | 1.9e-02 4.0e-04 | 8.0e-04 7.1e-04 | - | 0 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 2 | 3 | [100, 100, 100] | 7.3e-02 1.8e-03 4.6e-05 | 6.4e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H | 8 | 8.9 | ok | capped pass(es) | 3 | 3 | [100, 100, 100] | 6.3e-02 1.9e-03 1.3e-04 | 6.2e-04 5.7e-04 5.7e-04 | - | 1 |
| wave_m03_h0 | H | 16 | 17.8 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 7.7e-02 3.0e-03 4.2e-04 | 1.5e-02 1.2e-02 1.2e-02 | - | 1 |
| wave_m03_h0 | H | 16 | 17.8 | failed at step 2: floor | floor: stall at 9.7e-03 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 100, 100, 100] | 3.7e-01 2.1e-02 1.0e-02 9.7e-03 | 8.8e-03 5.5e-03 5.5e-03 5.5e-03 | 9.7e-03 | 2 |
| wave_m03_h0 | H | 32 | 35.6 | failed at step 2: floor | capped pass(es) [earlier step] | 1 | 3 | [100, 100, 100] | 6.4e-02 5.0e-03 7.4e-04 | 8.1e-02 7.9e-02 7.9e-02 | - | 1 |
| wave_m03_h0 | H | 32 | 35.6 | failed at step 2: floor | floor: stall at 2.1e-02 G0 + inner cap + guard refused E1 x2 | 2 | 4 | [100, 100, 100, 100] | 6.1e-01 4.8e-02 2.1e-02 2.1e-02 | 7.0e-02 1.1e-02 1.0e-02 1.0e-02 | 2.1e-02 | 2 |
| wave_m07_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.2e+00) | 1 | 2 | [67, 14] | 3.3e-01 2.2e+00 | 2.1e-05 9.3e-05 | 3.3e-01 | 0 |
| wave_m07_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 2.1e+01) | 1 | 1 | [85] | 2.1e+01 | 3.2e-03 | 2.1e+01 | 0 |
| wave_m07_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 7.5e+04) | 1 | 1 | [98] | 7.5e+04 | 4.8e+00 | 7.5e+04 | 0 |
| wave_m07_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.4e+03) | 1 | 1 | [87] | 1.4e+03 | 3.1e-01 | 1.4e+03 | 0 |
| spot_m03_h30 | H | 2 | 66.7 | failed at step 1: floor | floor: stall at 1.2e-02 G0 + guard refused E1 x1 | 1 | 3 | [22, 43, 25] | 3.6e-02 1.2e-02 5.7e-02 | 1.4e-04 9.6e-05 1.0e-04 | 1.2e-02 | 1 |
| spot_m03_h30 | H | 4 | 133.3 | failed at step 1: floor | floor: residual GREW (max G/G0 2.3e+00) | 1 | 1 | [85] | 2.3e+00 | 1.7e-03 | 2.3e+00 | 0 |
| spot_m03_h30 | H | 8 | 266.7 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+03) + inner cap | 1 | 1 | [100] | 1.7e+03 | 6.8e-01 | 1.7e+03 | 0 |
| spot_m03_h30 | H | 16 | 533.3 | failed at step 1: floor | floor: residual GREW (max G/G0 1.7e+06) + inner cap | 1 | 1 | [100] | 1.7e+06 | 9.9e+03 | 1.7e+06 | 0 |
| spot_m03_h30 | H | 32 | 1066.7 | failed at step 1: floor | floor: residual GREW (max G/G0 5.0e+12) + inner cap | 1 | 1 | [100] | 5.0e+12 | 3.9e+11 | 5.0e+12 | 0 |

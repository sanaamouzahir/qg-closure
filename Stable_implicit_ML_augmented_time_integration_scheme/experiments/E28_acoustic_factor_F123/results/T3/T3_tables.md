# E28 T3 tables (weight set optionB)

mu^-1 by the TWO-SOLVE form in every cell. Cells as T2 (1 RK3 start + 30 steps, T = 31 dt, acoustic CFL = max(c+|u|) dt/dx). Each variant differs from the production arm by ONE change: kept space carried (production) / emptied at every GCRO solve / rebuilt C = A U at every solve; or the slope in G by complex step. Columns: status, error at T vs the T2 reference, accepted steps, raw f per step, wall s per step [LOADED: shared laptop at ~93 % CPU], passes per step, and G/G0 per pass of step 1.


## wave_rest_h30


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 2.90e-07 | 30 | 19.0 | 0.16 | 2.83 | 4.3e-04 9.2e-06 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 2.88e-07 | 30 | 29.7 | 0.17 | 2.83 | 4.3e-04 9.5e-06 |
| reset (kept emptied every solve) | 0.25 | done 30 | 2.66e-07 | 30 | 19.2 | 0.07 | 2.87 | 4.3e-04 9.2e-06 |
| carry (production) | 0.5 | done 30 | 5.17e-06 | 30 | 27.8 | 1.25 | 3.63 | 1.2e-02 6.5e-04 1.6e-05 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 5.18e-06 | 30 | 49.4 | 0.90 | 3.63 | 1.2e-02 6.5e-04 1.6e-05 |
| reset (kept emptied every solve) | 0.5 | done 30 | 5.14e-06 | 30 | 26.6 | 0.80 | 3.37 | 1.2e-02 4.8e-04 1.3e-05 |
| carry (production) | 1 | done 30 | 1.04e-04 | 30 | 40.0 | 1.45 | 4.13 | 9.7e-03 4.8e-03 7.0e-05 |
| complex-step slope (carry) | 1 | done 30 | 1.05e-04 | 30 | 42.2 | 2.01 | 4.40 | 9.7e-03 4.8e-03 7.0e-05 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 9.97e-05 | 30 | 80.7 | 1.60 | 4.00 | 9.7e-03 4.8e-03 7.0e-05 |
| reset (kept emptied every solve) | 1 | done 30 | 1.09e-04 | 30 | 37.2 | 1.69 | 3.30 | 9.7e-03 4.7e-03 1.8e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 43.0 | 3.06 | 3.00 | 3.3e-02 1.8e-02 2.4e-02 |
| complex-step slope (carry) | 2 | failed at step 1: floor | - | 0 | 43.0 | 3.48 | 3.00 | 3.3e-02 1.8e-02 2.5e-02 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 71.0 | 2.45 | 3.00 | 3.3e-02 1.8e-02 2.4e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 2.70e-03 | 30 | 85.8 | 6.62 | 3.57 | 3.3e-02 1.5e-02 3.5e-03 4.1e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 153.0 | 16.96 | 2.00 | 6.8e-01 1.1e+01 |
| complex-step slope (carry) | 4 | failed at step 1: floor | - | 0 | 157.0 | 15.51 | 2.00 | 8.0e-01 1.2e+01 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 241.0 | 9.27 | 2.00 | 6.8e-01 8.7e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 215.0 | 26.63 | 2.00 | 6.8e-01 4.0e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 73.0 | 6.49 | 1.00 | 2.3e+00 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 73.0 | 3.30 | 1.00 | 2.3e+00 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 73.0 | 7.51 | 1.00 | 2.3e+00 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 95.0 | 8.91 | 1.00 | 6.6e+00 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 95.0 | 5.80 | 1.00 | 6.6e+00 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 95.0 | 10.53 | 1.00 | 6.6e+00 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 73.0 | 6.26 | 1.00 | 3.9e+00 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 73.0 | 4.39 | 1.00 | 3.9e+00 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 73.0 | 9.74 | 1.00 | 3.9e+00 |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | done 30 | 4.05e-07 | 30 | 23.1 | 0.27 | 2.67 | 4.4e-04 9.0e-06 |
| reset + true check | 0.25 | done 30 | 3.87e-07 | 30 | 23.6 | 0.30 | 2.70 | 4.4e-04 9.6e-06 |
| carry + true-residual check (new-run default) | 0.5 | done 30 | 5.89e-06 | 30 | 34.1 | 0.48 | 3.63 | 1.2e-02 6.3e-04 1.7e-05 |
| reset + true check | 0.5 | done 30 | 5.15e-06 | 30 | 35.2 | 0.74 | 3.60 | 1.2e-02 4.7e-04 1.3e-05 |
| carry + true-residual check (new-run default) | 1 | done 30 | 9.51e-05 | 30 | 48.6 | 1.07 | 4.33 | 9.2e-03 4.8e-03 1.8e-04 |
| reset + true check | 1 | done 30 | 1.08e-04 | 30 | 47.1 | 1.04 | 3.50 | 9.2e-03 4.7e-03 1.7e-04 |
| carry + true-residual check (new-run default) | 2 | failed at step 1: floor | - | 0 | 55.0 | 1.20 | 4.00 | 2.1e-02 1.7e-02 2.3e-03 2.5e-03 |
| reset + true check | 2 | done 30 | 2.72e-03 | 30 | 81.4 | 2.75 | 3.37 | 2.1e-02 1.4e-02 2.6e-03 5.8e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 125.0 | 5.16 | 2.00 | 4.9e-02 7.8e-01 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 125.0 | 4.87 | 2.00 | 4.9e-02 1.3e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 261.0 | 13.93 | 2.00 | 4.8e-01 6.5e+02 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 261.0 | 14.77 | 2.00 | 4.8e-01 1.0e+03 |
| carry + true-residual check (new-run default) | 16 | failed at step 1: floor | - | 0 | 207.0 | 11.85 | 1.00 | 4.0e+04 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 207.0 | 12.86 | 1.00 | 4.0e+04 |
| carry + true-residual check (new-run default) | 32 | failed at step 1: floor | - | 0 | 79.0 | 4.13 | 1.00 | 3.4e+00 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 79.0 | 3.92 | 1.00 | 3.4e+00 |

### F3adk2F1

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 2.55e-07 | 30 | 11.0 | 0.52 | 2.10 | 1.2e-03 7.6e-06 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 2.55e-07 | 30 | 13.4 | 0.09 | 2.10 | 1.2e-03 7.7e-06 |
| reset (kept emptied every solve) | 0.25 | done 30 | 2.56e-07 | 30 | 11.0 | 0.07 | 2.10 | 1.2e-03 8.0e-06 |
| carry (production) | 0.5 | done 30 | 5.13e-06 | 30 | 15.0 | 1.00 | 2.50 | 5.6e-03 6.9e-04 5.6e-06 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 5.10e-06 | 30 | 21.2 | 0.97 | 2.60 | 5.6e-03 6.9e-04 5.6e-06 |
| reset (kept emptied every solve) | 0.5 | done 30 | 5.16e-06 | 30 | 15.2 | 0.55 | 2.53 | 5.6e-03 6.5e-04 1.1e-05 |
| carry (production) | 1 | failed at step 1: floor | - | 0 | 15.0 | 1.26 | 2.00 | 7.9e-03 8.7e-03 |
| recompute (C = A U rebuilt every solve) | 1 | failed at step 1: floor | - | 0 | 17.0 | 1.16 | 2.00 | 7.9e-03 8.7e-03 |
| reset (kept emptied every solve) | 1 | failed at step 1: floor | - | 0 | 15.0 | 0.60 | 2.00 | 7.9e-03 8.6e-03 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 23.0 | 3.60 | 2.00 | 7.9e-03 7.6e-03 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 27.0 | 2.33 | 2.00 | 7.9e-03 7.6e-03 |
| reset (kept emptied every solve) | 2 | failed at step 1: floor | - | 0 | 23.0 | 1.31 | 2.00 | 7.9e-03 7.5e-03 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 145.0 | 22.34 | 2.00 | 2.1e-01 1.2e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 243.0 | 21.59 | 2.00 | 2.1e-01 9.6e-01 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 169.0 | 12.08 | 2.00 | 2.1e-01 3.0e-01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 127.0 | 21.25 | 1.00 | 4.0e+00 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 127.0 | 23.38 | 1.00 | 4.0e+00 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 127.0 | 13.02 | 1.00 | 4.0e+00 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 133.0 | 25.67 | 1.00 | 1.4e+00 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 133.0 | 31.01 | 1.00 | 1.4e+00 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 133.0 | 15.19 | 1.00 | 1.4e+00 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 163.0 | 42.84 | 2.00 | 7.1e-01 4.4e+00 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 293.0 | 32.00 | 2.00 | 7.1e-01 3.5e+00 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 295.0 | 34.99 | 2.00 | 7.1e-01 2.3e+00 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 1: floor | - | 0 | 19.0 | 0.94 | 2.00 | 8.0e-03 8.7e-03 |
| carry + true-residual check (new-run default) | 2 | done 30 | 2.70e-03 | 30 | 38.0 | 2.14 | 3.47 | 1.7e-02 6.5e-03 3.2e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 137.0 | 21.66 | 2.00 | 2.3e-01 3.4e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 141.0 | 29.76 | 1.00 | 5.8e+00 |

### F3adk2F1cg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| reset + true check | 0.25 | done 30 | 2.57e-07 | 30 | 16.4 | 0.19 | 2.33 | 1.2e-03 7.7e-06 |
| reset + true check | 0.5 | done 30 | 5.17e-06 | 30 | 22.4 | 0.41 | 2.80 | 5.6e-03 6.5e-04 1.1e-05 |
| reset + true check | 1 | failed at step 1: floor | - | 0 | 19.0 | 0.42 | 2.00 | 7.8e-03 8.7e-03 |
| reset + true check | 2 | done 30 | 2.70e-03 | 30 | 35.5 | 1.53 | 3.07 | 1.7e-02 6.6e-03 1.9e-04 |
| reset + true check | 4 | done 30 | 3.44e-02 | 30 | 64.7 | 4.91 | 3.10 | 1.8e-02 8.6e-03 5.2e-04 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 167.0 | 17.60 | 2.00 | 1.3e-01 1.9e+00 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 115.0 | 15.40 | 1.00 | 3.1e+00 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 105.0 | 15.20 | 1.00 | 1.1e+00 |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 1: floor | - | 0 | 19.0 | 0.16 | 2.00 | 8.0e-03 8.7e-03 |
| carry + true-residual check (new-run default) | 2 | done 30 | 2.77e-03 | 30 | 34.3 | 3.78 | 3.27 | 1.7e-02 5.8e-03 3.8e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 151.0 | 33.11 | 2.00 | 3.0e-01 1.8e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 135.0 | 37.92 | 1.00 | 1.9e+01 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 1.10e-04 | 30 | 28.3 | 0.55 | 3.20 | 1.9e-02 8.6e-03 1.7e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 2.67e-03 | 30 | 37.6 | 1.08 | 3.17 | 2.0e-02 8.6e-03 3.7e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 149.0 | 8.78 | 2.00 | 5.1e-01 9.3e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 129.0 | 7.57 | 1.00 | 2.7e+00 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 1.10e-04 | 30 | 27.8 | 0.59 | 3.20 | 1.1e-02 8.6e-03 1.7e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 2.68e-03 | 30 | 39.9 | 1.21 | 3.53 | 1.4e-02 8.8e-03 3.7e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 149.0 | 7.39 | 2.00 | 4.3e-01 7.2e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 101.0 | 6.90 | 1.00 | 1.2e+01 |

## spot_rest_h30


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.15e-05 | 30 | 20.2 | 0.34 | 3.20 | 4.6e-03 9.6e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.15e-05 | 30 | 32.6 | 0.15 | 3.20 | 4.6e-03 9.6e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.14e-05 | 30 | 19.8 | 0.72 | 3.13 | 4.6e-03 1.0e-04 |
| carry (production) | 0.5 | done 30 | 7.95e-05 | 30 | 26.6 | 1.08 | 3.80 | 1.3e-02 7.5e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 7.93e-05 | 30 | 48.6 | 0.92 | 3.77 | 1.3e-02 7.5e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 7.96e-05 | 30 | 23.0 | 1.31 | 3.10 | 1.3e-02 7.4e-04 |
| carry (production) | 1 | done 30 | 1.19e-03 | 30 | 42.1 | 1.10 | 4.07 | 3.1e-02 6.8e-03 6.7e-04 |
| complex-step slope (carry) | 1 | done 30 | 1.18e-03 | 30 | 41.3 | 2.01 | 3.93 | 3.1e-02 6.8e-03 6.7e-04 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 1.18e-03 | 30 | 93.2 | 1.89 | 4.17 | 3.1e-02 6.8e-03 6.7e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 1.19e-03 | 30 | 32.4 | 1.57 | 3.03 | 3.1e-02 6.8e-03 5.9e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 97.0 | 2.71 | 4.00 | 3.7e-02 1.5e-02 7.7e-03 3.5e-02 |
| complex-step slope (carry) | 2 | failed at step 1: floor | - | 0 | 99.0 | 9.45 | 4.00 | 3.7e-02 1.4e-02 4.3e-03 2.0e-02 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 225.0 | 5.11 | 4.00 | 3.7e-02 1.5e-02 7.2e-03 2.5e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 1.36e-02 | 30 | 127.8 | 8.35 | 4.60 | 3.7e-02 1.2e-02 5.0e-03 2.4e-03 1.2e-03 6.5e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 95.0 | 3.01 | 1.00 | 2.7e+01 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 95.0 | 5.99 | 1.00 | 2.7e+01 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 95.0 | 8.88 | 1.00 | 2.7e+01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 121.0 | 4.39 | 1.00 | 9.4e+01 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 121.0 | 9.96 | 1.00 | 9.4e+01 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 121.0 | 12.55 | 1.00 | 9.4e+01 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 159.0 | 8.92 | 1.00 | 3.8e+04 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 159.0 | 17.40 | 1.00 | 3.8e+04 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 159.0 | 19.62 | 1.00 | 3.8e+04 |
| carry (production) | 32 | failed at step 1: non-finite | - | 0 | 140.0 | 7.44 | 1.00 | - |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: non-finite | - | 0 | 140.0 | 18.15 | 1.00 | - |
| reset (kept emptied every solve) | 32 | failed at step 1: non-finite | - | 0 | 140.0 | 16.09 | 1.00 | - |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | done 30 | 1.15e-05 | 30 | 26.6 | 0.33 | 3.20 | 4.6e-03 9.6e-05 |
| reset + true check | 0.25 | done 30 | 1.14e-05 | 30 | 26.1 | 0.33 | 3.13 | 4.6e-03 1.0e-04 |
| carry + true-residual check (new-run default) | 0.5 | done 30 | 7.95e-05 | 30 | 33.9 | 0.61 | 3.77 | 1.3e-02 7.5e-04 |
| reset + true check | 0.5 | done 30 | 7.97e-05 | 30 | 29.8 | 0.53 | 3.17 | 1.3e-02 7.3e-04 |
| carry + true-residual check (new-run default) | 1 | done 30 | 1.14e-03 | 30 | 48.8 | 1.41 | 4.03 | 3.6e-02 1.5e-02 7.3e-04 |
| reset + true check | 1 | done 30 | 1.19e-03 | 30 | 38.7 | 1.16 | 3.07 | 3.6e-02 1.5e-02 7.4e-04 |
| carry + true-residual check (new-run default) | 2 | failed at step 1: floor | - | 0 | 43.0 | 1.74 | 2.00 | 3.6e-02 4.8e-02 |
| reset + true check | 2 | failed at step 1: floor | - | 0 | 45.0 | 2.27 | 2.00 | 3.6e-02 4.7e-02 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 75.0 | 4.41 | 1.00 | 1.1e+01 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 75.0 | 4.89 | 1.00 | 1.1e+01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 209.0 | 15.30 | 1.00 | 4.0e+02 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 209.0 | 17.15 | 1.00 | 4.0e+02 |
| carry + true-residual check (new-run default) | 16 | failed at step 1: non-finite | - | 0 | 206.0 | 19.16 | 1.00 | - |
| reset + true check | 16 | failed at step 1: non-finite | - | 0 | 206.0 | 19.73 | 1.00 | - |
| carry + true-residual check (new-run default) | 32 | failed at step 1: non-finite | - | 0 | 206.0 | 18.43 | 1.00 | - |
| reset + true check | 32 | failed at step 1: non-finite | - | 0 | 206.0 | 19.25 | 1.00 | - |

### F3adk2F1

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.15e-05 | 30 | 15.0 | 0.21 | 2.77 | 3.6e-03 1.5e-04 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.15e-05 | 30 | 21.6 | 0.54 | 2.77 | 3.6e-03 1.5e-04 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.15e-05 | 30 | 15.4 | 0.27 | 2.77 | 3.6e-03 1.5e-04 |
| carry (production) | 0.5 | done 30 | 7.99e-05 | 30 | 17.4 | 0.66 | 3.00 | 8.7e-03 1.0e-03 9.7e-05 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 7.99e-05 | 30 | 25.4 | 1.25 | 3.00 | 8.7e-03 1.0e-03 9.7e-05 |
| reset (kept emptied every solve) | 0.5 | done 30 | 7.95e-05 | 30 | 18.4 | 0.67 | 3.10 | 8.7e-03 1.0e-03 9.7e-05 |
| carry (production) | 1 | failed at step 1: floor | - | 0 | 15.0 | 0.57 | 2.00 | 2.3e-02 2.4e-02 |
| recompute (C = A U rebuilt every solve) | 1 | failed at step 1: floor | - | 0 | 17.0 | 0.93 | 2.00 | 2.3e-02 2.4e-02 |
| reset (kept emptied every solve) | 1 | failed at step 1: floor | - | 0 | 15.0 | 0.65 | 2.00 | 2.3e-02 2.4e-02 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 19.0 | 1.07 | 2.00 | 2.7e-02 2.4e-02 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 23.0 | 1.92 | 2.00 | 2.7e-02 2.4e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 1.36e-02 | 30 | 43.4 | 3.63 | 3.63 | 2.7e-02 2.4e-02 3.2e-03 1.1e-03 1.6e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 67.0 | 9.70 | 1.00 | 1.7e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 67.0 | 12.17 | 1.00 | 1.7e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 67.0 | 12.15 | 1.00 | 1.7e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 173.0 | 23.67 | 1.00 | 7.0e+02 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 173.0 | 51.18 | 1.00 | 7.0e+02 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 173.0 | 43.76 | 1.00 | 7.0e+02 |
| carry (production) | 16 | failed at step 1: non-finite | - | 0 | 202.0 | 24.16 | 1.00 | - |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: non-finite | - | 0 | 202.0 | 92.69 | 1.00 | - |
| reset (kept emptied every solve) | 16 | failed at step 1: non-finite | - | 0 | 202.0 | 77.27 | 1.00 | - |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 197.0 | 24.97 | 1.00 | 3.6e+12 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 197.0 | 93.53 | 1.00 | 3.6e+12 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 197.0 | 101.62 | 1.00 | 3.6e+12 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 1: floor | - | 0 | 19.0 | 1.63 | 2.00 | 2.3e-02 2.4e-02 |
| carry + true-residual check (new-run default) | 2 | failed at step 2: floor | - | 1 | 38.5 | 4.44 | 3.50 | 2.7e-02 2.4e-02 4.2e-03 1.7e-03 6.3e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 61.0 | 12.97 | 1.00 | 1.7e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 163.0 | 27.32 | 1.00 | 6.6e+02 |

### F3adk2F1cg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| reset + true check | 0.25 | done 30 | 1.15e-05 | 30 | 20.9 | 0.38 | 2.77 | 3.7e-03 1.5e-04 |
| reset + true check | 0.5 | done 30 | 7.95e-05 | 30 | 24.6 | 0.63 | 3.10 | 8.7e-03 1.0e-03 9.8e-05 |
| reset + true check | 1 | failed at step 1: floor | - | 0 | 19.0 | 0.61 | 2.00 | 2.3e-02 2.4e-02 |
| reset + true check | 2 | failed at step 1: floor | - | 0 | 21.0 | 1.01 | 2.00 | 6.2e-02 7.2e-02 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 25.0 | 3.02 | 1.00 | 1.6e+00 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 81.0 | 12.24 | 1.00 | 1.8e+02 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 207.0 | 42.15 | 1.00 | 1.9e+04 |
| reset + true check | 32 | failed at step 1: non-finite | - | 0 | 206.0 | 48.60 | 1.00 | - |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 1: floor | - | 0 | 19.0 | 0.17 | 2.00 | 2.3e-02 2.4e-02 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.36e-02 | 30 | 41.2 | 5.59 | 3.93 | 2.8e-02 2.3e-02 4.0e-03 1.7e-03 6.5e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 61.0 | 16.64 | 1.00 | 2.1e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 139.0 | 64.59 | 1.00 | 4.6e+01 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 2: floor | - | 1 | 24.5 | 0.77 | 2.50 | 3.3e-02 2.9e-03 4.7e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.36e-02 | 30 | 54.6 | 1.86 | 3.77 | 5.5e-02 2.3e-02 5.3e-03 2.3e-03 8.1e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 73.0 | 4.12 | 1.00 | 1.8e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 159.0 | 13.70 | 1.00 | 5.6e+01 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | failed at step 2: floor | - | 1 | 24.5 | 0.72 | 2.50 | 3.3e-02 2.9e-03 4.7e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.37e-02 | 30 | 47.6 | 1.78 | 3.80 | 4.4e-02 1.2e-02 2.2e-03 5.5e-04 1.8e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 37.0 | 2.15 | 1.00 | 1.7e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 147.0 | 19.60 | 1.00 | 9.8e+00 |

## wave_m03_h30


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.73e-07 | 30 | 18.6 | 0.76 | 2.57 | 1.7e-03 4.0e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.79e-07 | 30 | 26.6 | 0.07 | 2.53 | 1.7e-03 3.8e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.71e-07 | 30 | 18.6 | 0.06 | 2.57 | 1.7e-03 5.0e-05 |
| carry (production) | 0.5 | done 30 | 3.02e-06 | 30 | 22.3 | 1.72 | 2.23 | 2.8e-03 1.4e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 3.00e-06 | 30 | 29.9 | 0.64 | 2.17 | 2.8e-03 1.6e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 2.99e-06 | 30 | 23.6 | 0.31 | 2.37 | 2.8e-03 1.4e-04 |
| carry (production) | 1 | done 30 | 6.04e-05 | 30 | 44.4 | 1.92 | 2.90 | 9.3e-03 3.9e-04 7.6e-06 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 6.03e-05 | 30 | 76.1 | 1.74 | 2.90 | 9.3e-03 3.9e-04 6.7e-06 |
| reset (kept emptied every solve) | 1 | done 30 | 6.03e-05 | 30 | 42.9 | 2.03 | 2.90 | 9.3e-03 3.9e-04 5.6e-06 |
| carry (production) | 2 | done 30 | 9.93e-04 | 30 | 114.1 | 4.94 | 2.87 | 9.1e-03 3.1e-03 2.9e-05 |
| complex-step slope (carry) | 2 | done 30 | 9.96e-04 | 30 | 119.4 | 8.09 | 2.93 | 9.1e-03 3.1e-03 2.9e-05 |
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 9.91e-04 | 30 | 209.0 | 6.60 | 2.90 | 9.1e-03 3.1e-03 2.9e-05 |
| reset (kept emptied every solve) | 2 | done 30 | 9.86e-04 | 30 | 105.1 | 5.85 | 2.87 | 9.1e-03 3.1e-03 2.1e-05 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 167.0 | 16.05 | 2.00 | 8.8e-01 2.8e+00 |
| complex-step slope (carry) | 4 | failed at step 1: floor | - | 0 | 165.0 | 9.35 | 2.00 | 3.2e-01 1.0e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 309.0 | 6.45 | 2.00 | 8.8e-01 2.8e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 429.0 | 22.35 | 3.00 | 8.8e-01 7.5e-01 9.2e-01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 149.0 | 9.56 | 1.00 | 3.6e+00 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 149.0 | 5.44 | 1.00 | 3.6e+00 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 149.0 | 8.60 | 1.00 | 3.6e+00 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 197.0 | 16.41 | 1.00 | 1.0e+04 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 197.0 | 10.08 | 1.00 | 1.0e+04 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 197.0 | 14.87 | 1.00 | 1.0e+04 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 191.0 | 15.36 | 1.00 | 5.5e+06 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 191.0 | 8.35 | 1.00 | 5.5e+06 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 191.0 | 12.26 | 1.00 | 5.5e+06 |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | done 30 | 1.78e-07 | 30 | 22.4 | 0.23 | 2.53 | 1.7e-03 4.7e-05 |
| reset + true check | 0.25 | done 30 | 1.77e-07 | 30 | 22.4 | 0.24 | 2.53 | 1.7e-03 4.6e-05 |
| carry + true-residual check (new-run default) | 0.5 | done 30 | 3.00e-06 | 30 | 29.8 | 0.43 | 2.73 | 3.5e-03 1.7e-04 |
| reset + true check | 0.5 | done 30 | 2.99e-06 | 30 | 29.8 | 0.48 | 2.73 | 3.5e-03 1.4e-04 |
| carry + true-residual check (new-run default) | 1 | done 30 | 6.17e-05 | 30 | 49.6 | 1.11 | 3.00 | 8.0e-03 1.5e-03 1.7e-05 |
| reset + true check | 1 | done 30 | 6.03e-05 | 30 | 49.2 | 1.18 | 3.00 | 8.0e-03 1.4e-03 1.3e-05 |
| carry + true-residual check (new-run default) | 2 | failed at step 1: floor | - | 0 | 63.0 | 1.71 | 2.00 | 6.0e-03 7.6e-03 |
| reset + true check | 2 | failed at step 1: floor | - | 0 | 75.0 | 2.20 | 2.00 | 6.0e-03 7.3e-03 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 283.0 | 11.25 | 2.00 | 1.2e-02 7.2e-02 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 283.0 | 10.99 | 2.00 | 1.2e-02 3.2e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 125.0 | 5.87 | 1.00 | 4.3e+00 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 125.0 | 6.15 | 1.00 | 4.3e+00 |
| carry + true-residual check (new-run default) | 16 | failed at step 1: floor | - | 0 | 207.0 | 12.89 | 1.00 | 7.6e+05 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 207.0 | 11.12 | 1.00 | 7.6e+05 |
| carry + true-residual check (new-run default) | 32 | failed at step 1: floor | - | 0 | 207.0 | 12.27 | 1.00 | 3.6e+05 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 207.0 | 11.79 | 1.00 | 3.6e+05 |

### F3adk2F1

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.61e-07 | 30 | 14.0 | 0.15 | 2.00 | 9.2e-04 4.2e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.61e-07 | 30 | 18.0 | 0.42 | 2.00 | 9.2e-04 4.1e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.61e-07 | 30 | 14.0 | 0.21 | 2.00 | 9.2e-04 3.2e-05 |
| carry (production) | 0.5 | done 30 | 2.97e-06 | 30 | 15.8 | 0.65 | 2.00 | 2.3e-03 1.7e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 3.00e-06 | 30 | 24.7 | 1.38 | 2.27 | 2.3e-03 1.6e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 2.97e-06 | 30 | 15.7 | 0.67 | 2.00 | 2.3e-03 1.5e-04 |
| carry (production) | 1 | done 30 | 6.04e-05 | 30 | 26.8 | 1.47 | 2.23 | 9.2e-03 1.7e-04 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 6.04e-05 | 30 | 36.8 | 2.90 | 2.17 | 9.2e-03 1.8e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 6.03e-05 | 30 | 25.8 | 2.16 | 2.13 | 9.2e-03 1.8e-04 |
| carry (production) | 2 | done 30 | 9.58e-04 | 30 | 127.0 | 10.72 | 2.37 | 6.2e-03 2.0e-03 3.5e-04 |
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 9.71e-04 | 30 | 185.3 | 21.73 | 2.23 | 6.2e-03 1.8e-03 2.5e-04 |
| reset (kept emptied every solve) | 2 | done 30 | 9.85e-04 | 30 | 126.2 | 18.26 | 2.20 | 6.2e-03 1.9e-03 1.1e-05 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 183.0 | 17.53 | 2.00 | 1.7e-02 1.6e-02 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 311.0 | 39.47 | 2.00 | 1.7e-02 2.4e-02 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 311.0 | 28.83 | 2.00 | 1.7e-02 7.3e-02 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 193.0 | 17.81 | 2.00 | 3.4e-02 6.3e-02 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 335.0 | 58.26 | 2.00 | 3.4e-02 3.3e-01 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 345.0 | 44.69 | 2.00 | 3.4e-02 1.7e+00 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 179.0 | 30.09 | 1.00 | 4.5e+00 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 179.0 | 60.53 | 1.00 | 4.5e+00 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 179.0 | 31.07 | 1.00 | 4.5e+00 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 189.0 | 30.48 | 1.00 | 3.4e+00 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 189.0 | 61.22 | 1.00 | 3.4e+00 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 189.0 | 33.73 | 1.00 | 3.4e+00 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 6.02e-05 | 30 | 28.0 | 1.44 | 2.00 | 8.9e-03 1.4e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 9.90e-04 | 30 | 135.4 | 8.77 | 2.40 | 6.4e-03 1.1e-03 2.8e-05 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 345.0 | 30.50 | 2.00 | 2.2e-02 2.1e-02 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 355.0 | 44.61 | 2.00 | 4.8e-02 8.2e-01 |

### F3adk2F1cg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| reset + true check | 0.25 | done 30 | 1.61e-07 | 30 | 18.0 | 0.36 | 2.00 | 9.2e-04 3.9e-05 |
| reset + true check | 0.5 | done 30 | 2.97e-06 | 30 | 19.6 | 0.56 | 2.00 | 2.3e-03 1.2e-04 |
| reset + true check | 1 | done 30 | 6.02e-05 | 30 | 28.0 | 1.30 | 2.00 | 9.0e-03 1.5e-04 |
| reset + true check | 2 | done 30 | 9.86e-04 | 30 | 178.8 | 13.69 | 2.73 | 5.7e-03 1.6e-03 1.3e-05 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 313.0 | 26.78 | 2.00 | 8.2e-03 7.9e-03 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 887.0 | 90.19 | 5.00 | 8.0e-02 5.7e-02 4.6e-02 2.2e-02 1.3e+00 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 171.0 | 18.15 | 1.00 | 1.6e+00 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 207.0 | 29.87 | 1.00 | 2.8e+01 |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 6.03e-05 | 30 | 22.1 | 2.05 | 2.00 | 9.4e-03 4.9e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 9.84e-04 | 30 | 30.3 | 4.67 | 2.07 | 8.3e-03 1.4e-03 7.2e-06 |
| carry + true-residual check (new-run default) | 4 | done 30 | 8.98e-03 | 30 | 66.4 | 14.65 | 2.33 | 7.3e-03 9.6e-04 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 171.0 | 86.61 | 1.00 | 8.8e+00 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 6.04e-05 | 30 | 49.1 | 1.37 | 2.60 | 8.9e-03 1.3e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 9.46e-04 | 30 | 170.2 | 7.36 | 2.67 | 5.9e-03 2.1e-03 1.8e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 331.0 | 16.61 | 3.00 | 9.5e-03 7.0e-03 4.4e-02 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 329.0 | 19.05 | 2.00 | 3.8e-02 7.8e-01 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 6.03e-05 | 30 | 30.8 | 1.47 | 2.50 | 9.1e-03 2.9e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 9.85e-04 | 30 | 36.3 | 2.29 | 2.00 | 7.7e-03 3.7e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 3: floor | - | 2 | 142.3 | 9.88 | 3.00 | 8.2e-03 1.6e-03 2.3e-04 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 177.0 | 16.56 | 1.00 | 2.3e+01 |

## wave_m07_h30


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.42e-07 | 30 | 19.0 | 0.54 | 2.60 | 1.6e-03 4.6e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.36e-07 | 30 | 28.8 | 0.28 | 2.67 | 1.6e-03 4.5e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.29e-07 | 30 | 19.5 | 0.07 | 2.67 | 1.6e-03 4.0e-05 |
| carry (production) | 0.5 | done 30 | 2.13e-06 | 30 | 22.0 | 0.55 | 2.07 | 3.2e-03 1.5e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 2.13e-06 | 30 | 29.8 | 0.77 | 2.10 | 3.2e-03 1.6e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 2.18e-06 | 30 | 25.6 | 0.80 | 2.47 | 3.2e-03 1.5e-04 |
| carry (production) | 1 | done 30 | 3.87e-05 | 30 | 48.4 | 1.32 | 2.77 | 5.7e-03 3.6e-04 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 3.86e-05 | 30 | 83.5 | 1.84 | 2.77 | 5.7e-03 3.6e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 3.89e-05 | 30 | 44.4 | 1.86 | 2.73 | 5.7e-03 3.6e-04 |
| carry (production) | 2 | done 30 | 4.21e-04 | 30 | 111.0 | 3.74 | 2.53 | 8.6e-03 1.5e-03 5.8e-05 |
| complex-step slope (carry) | 2 | done 30 | 3.94e-04 | 30 | 119.9 | 6.35 | 2.57 | 8.6e-03 1.5e-03 5.8e-05 |
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 4.03e-04 | 30 | 163.9 | 4.39 | 2.40 | 8.6e-03 1.5e-03 5.8e-05 |
| reset (kept emptied every solve) | 2 | done 30 | 4.16e-04 | 30 | 107.8 | 5.05 | 2.47 | 8.6e-03 1.5e-03 2.1e-05 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 169.0 | 22.49 | 2.00 | 3.3e-01 2.2e+00 |
| complex-step slope (carry) | 4 | failed at step 1: floor | - | 0 | 171.0 | 7.83 | 2.00 | 5.9e-01 2.6e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 301.0 | 7.18 | 2.00 | 3.3e-01 1.6e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 293.0 | 20.14 | 2.00 | 3.3e-01 3.7e-01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 175.0 | 6.08 | 1.00 | 2.1e+01 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 175.0 | 7.92 | 1.00 | 2.1e+01 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 175.0 | 9.92 | 1.00 | 2.1e+01 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 201.0 | 9.37 | 1.00 | 7.5e+04 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 201.0 | 9.81 | 1.00 | 7.5e+04 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 201.0 | 11.39 | 1.00 | 7.5e+04 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 179.0 | 7.36 | 1.00 | 1.4e+03 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 179.0 | 7.33 | 1.00 | 1.4e+03 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 179.0 | 11.62 | 1.00 | 1.4e+03 |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | done 30 | 1.46e-07 | 30 | 22.7 | 0.23 | 2.57 | 1.6e-03 5.4e-05 |
| reset + true check | 0.25 | done 30 | 1.44e-07 | 30 | 22.7 | 0.25 | 2.57 | 1.6e-03 5.6e-05 |
| carry + true-residual check (new-run default) | 0.5 | done 30 | 2.17e-06 | 30 | 32.9 | 0.49 | 2.93 | 3.5e-03 1.6e-04 |
| reset + true check | 0.5 | done 30 | 2.21e-06 | 30 | 31.6 | 0.52 | 2.73 | 3.5e-03 1.4e-04 |
| carry + true-residual check (new-run default) | 1 | done 30 | 3.83e-05 | 30 | 61.5 | 1.43 | 3.87 | 5.9e-03 8.1e-04 1.1e-05 |
| reset + true check | 1 | done 30 | 3.88e-05 | 30 | 49.6 | 1.17 | 3.00 | 5.9e-03 8.0e-04 1.2e-05 |
| carry + true-residual check (new-run default) | 2 | done 30 | 3.24e-04 | 30 | 104.4 | 3.81 | 3.27 | 1.0e-02 4.3e-03 2.9e-04 |
| reset + true check | 2 | done 30 | 4.16e-04 | 30 | 94.5 | 3.20 | 3.00 | 1.0e-02 4.5e-03 1.2e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 257.0 | 11.74 | 2.00 | 3.8e-02 3.5e-02 |
| reset + true check | 4 | failed at step 5: floor | - | 4 | 515.8 | 22.31 | 4.40 | 3.8e-02 3.1e-02 4.8e-03 1.4e-03 1.1e-04 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 207.0 | 10.05 | 1.00 | 2.8e+01 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 207.0 | 9.21 | 1.00 | 2.8e+01 |
| carry + true-residual check (new-run default) | 16 | failed at step 1: floor | - | 0 | 207.0 | 11.57 | 1.00 | 1.2e+02 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 207.0 | 8.68 | 1.00 | 1.2e+02 |
| carry + true-residual check (new-run default) | 32 | failed at step 1: floor | - | 0 | 207.0 | 14.27 | 1.00 | 1.1e+02 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 207.0 | 8.76 | 1.00 | 1.1e+02 |

### F3adk2F1

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.04e-07 | 30 | 14.0 | 0.26 | 2.00 | 1.2e-03 4.7e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.04e-07 | 30 | 18.0 | 0.45 | 2.00 | 1.2e-03 4.6e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 1.04e-07 | 30 | 14.0 | 0.30 | 2.00 | 1.2e-03 4.5e-05 |
| carry (production) | 0.5 | done 30 | 2.17e-06 | 30 | 22.8 | 1.11 | 2.80 | 2.9e-03 2.0e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 2.17e-06 | 30 | 35.0 | 2.70 | 2.80 | 2.9e-03 1.8e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 2.16e-06 | 30 | 22.2 | 2.05 | 2.73 | 2.9e-03 1.6e-04 |
| carry (production) | 1 | done 30 | 3.90e-05 | 30 | 33.5 | 2.24 | 2.40 | 5.8e-03 9.7e-04 7.8e-06 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 3.89e-05 | 30 | 53.0 | 3.67 | 2.40 | 5.8e-03 9.7e-04 7.4e-06 |
| reset (kept emptied every solve) | 1 | done 30 | 3.89e-05 | 30 | 31.2 | 3.71 | 2.27 | 5.8e-03 9.7e-04 6.4e-06 |
| carry (production) | 2 | done 30 | 4.15e-04 | 30 | 136.8 | 12.88 | 2.57 | 9.1e-03 1.4e-03 2.2e-05 |
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 4.21e-04 | 30 | 234.9 | 27.03 | 2.53 | 9.1e-03 1.4e-03 1.4e-05 |
| reset (kept emptied every solve) | 2 | done 30 | 4.16e-04 | 30 | 148.2 | 19.95 | 2.67 | 9.1e-03 1.4e-03 9.2e-06 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 199.0 | 18.91 | 2.00 | 2.1e-02 3.4e-02 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 361.0 | 31.76 | 2.00 | 2.1e-02 5.8e-02 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 349.0 | 63.25 | 2.00 | 2.1e-02 2.3e-02 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 205.0 | 25.42 | 3.00 | 1.3e-01 6.0e-02 1.6e+00 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 561.0 | 37.14 | 3.00 | 1.3e-01 6.1e-02 5.3e+00 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 357.0 | 64.54 | 2.00 | 1.3e-01 2.0e-01 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 177.0 | 24.25 | 1.00 | 2.3e+00 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 177.0 | 31.25 | 1.00 | 2.3e+00 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 177.0 | 26.54 | 1.00 | 2.3e+00 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 191.0 | 26.90 | 2.00 | 3.9e-01 2.0e+00 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 351.0 | 46.79 | 2.00 | 3.9e-01 2.6e+00 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 349.0 | 52.19 | 2.00 | 3.9e-01 9.8e-01 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 3.92e-05 | 30 | 35.8 | 1.39 | 2.23 | 5.3e-03 3.2e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 4.08e-04 | 30 | 123.2 | 7.90 | 2.40 | 8.3e-03 1.2e-03 9.7e-06 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 361.0 | 38.70 | 3.00 | 1.2e-02 7.2e-03 1.3e-02 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 377.0 | 40.50 | 2.00 | 1.2e-01 4.3e+00 |

### F3adk2F1cg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| reset + true check | 0.25 | done 30 | 1.03e-07 | 30 | 18.1 | 0.40 | 2.00 | 1.2e-03 3.9e-05 |
| reset + true check | 0.5 | done 30 | 2.18e-06 | 30 | 25.7 | 0.83 | 2.67 | 2.8e-03 1.5e-04 |
| reset + true check | 1 | done 30 | 3.89e-05 | 30 | 37.1 | 1.85 | 2.40 | 6.0e-03 6.9e-04 5.1e-06 |
| reset + true check | 2 | done 30 | 4.16e-04 | 30 | 161.6 | 11.81 | 3.00 | 8.8e-03 1.5e-03 9.4e-06 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 731.0 | 64.93 | 4.00 | 1.3e-02 3.9e-03 1.7e-03 3.3e-03 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 409.0 | 41.91 | 2.00 | 2.3e-01 2.2e-01 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 803.0 | 94.58 | 4.00 | 7.0e-01 3.3e-01 1.3e-01 1.2e-01 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 593.0 | 90.23 | 3.00 | 3.3e-01 2.0e-01 2.7e-01 |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 3.74e-05 | 30 | 25.6 | 2.42 | 2.40 | 5.7e-03 1.0e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 4.15e-04 | 30 | 31.9 | 4.36 | 2.00 | 7.9e-03 5.7e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 185.0 | 34.51 | 3.00 | 1.1e-02 3.6e-03 7.4e-03 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 197.0 | 90.83 | 1.00 | 8.6e+00 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 3.88e-05 | 30 | 58.6 | 1.68 | 2.43 | 5.8e-03 8.4e-05 |
| carry + true-residual check (new-run default) | 2 | failed at step 19: non-finite | - | 18 | 183.2 | 4.00 | 2.79 | 8.9e-03 1.6e-03 7.0e-05 |
| carry + true-residual check (new-run default) | 4 | failed at step 2: floor | - | 1 | 370.5 | 7.91 | 3.50 | 1.3e-02 6.5e-03 4.9e-03 3.3e-04 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 381.0 | 10.79 | 2.00 | 1.2e-01 1.7e+01 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 3.87e-05 | 30 | 37.4 | 1.96 | 2.57 | 6.0e-03 2.6e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 4.15e-04 | 30 | 49.6 | 2.94 | 2.00 | 8.4e-03 3.7e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 161.0 | 11.18 | 2.00 | 7.8e-01 1.4e+00 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 211.0 | 19.99 | 1.00 | 8.7e+01 |

## spot_m03_h30


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 7.55e-06 | 30 | 23.1 | 1.47 | 2.93 | 2.7e-02 9.2e-04 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 7.55e-06 | 30 | 36.6 | 0.33 | 2.93 | 2.7e-02 9.2e-04 |
| reset (kept emptied every solve) | 0.25 | done 30 | 7.63e-06 | 30 | 23.0 | 0.23 | 2.93 | 2.7e-02 9.2e-04 |
| carry (production) | 0.5 | done 30 | 4.60e-05 | 30 | 29.0 | 1.95 | 2.97 | 2.0e-02 2.0e-03 2.7e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 4.60e-05 | 30 | 48.0 | 0.75 | 2.97 | 2.0e-02 2.0e-03 2.7e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 4.61e-05 | 30 | 29.4 | 0.82 | 3.00 | 2.0e-02 1.9e-03 2.7e-04 |
| carry (production) | 1 | done 30 | 5.98e-04 | 30 | 38.2 | 3.90 | 2.43 | 2.3e-02 4.1e-03 4.3e-04 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 5.98e-04 | 30 | 57.3 | 1.24 | 2.40 | 2.3e-02 4.1e-03 4.3e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 5.98e-04 | 30 | 37.4 | 1.35 | 2.43 | 2.3e-02 4.1e-03 4.3e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 189.0 | 23.74 | 3.00 | 3.6e-02 1.2e-02 5.7e-02 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 359.0 | 9.81 | 3.00 | 3.6e-02 1.2e-02 4.9e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 5.66e-03 | 30 | 208.5 | 9.24 | 3.67 | 3.6e-02 1.2e-02 4.4e-03 1.6e-03 5.9e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 175.0 | 28.05 | 1.00 | 2.3e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 175.0 | 9.53 | 1.00 | 2.3e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 175.0 | 11.91 | 1.00 | 2.3e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 205.0 | 39.13 | 1.00 | 1.7e+03 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 205.0 | 12.76 | 1.00 | 1.7e+03 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 205.0 | 16.67 | 1.00 | 1.7e+03 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 205.0 | 34.35 | 1.00 | 1.7e+06 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 205.0 | 12.08 | 1.00 | 1.7e+06 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 205.0 | 17.85 | 1.00 | 1.7e+06 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 205.0 | 45.79 | 1.00 | 5.0e+12 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 205.0 | 12.72 | 1.00 | 5.0e+12 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 205.0 | 22.11 | 1.00 | 5.0e+12 |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | done 30 | 7.54e-06 | 30 | 29.0 | 0.55 | 2.93 | 2.7e-02 9.2e-04 |
| reset + true check | 0.25 | done 30 | 7.63e-06 | 30 | 28.9 | 0.40 | 2.93 | 2.7e-02 9.2e-04 |
| carry + true-residual check (new-run default) | 0.5 | done 30 | 4.60e-05 | 30 | 34.8 | 0.84 | 2.97 | 2.0e-02 2.0e-03 2.7e-04 |
| reset + true check | 0.5 | done 30 | 4.61e-05 | 30 | 35.3 | 0.71 | 3.00 | 2.0e-02 1.9e-03 2.7e-04 |
| carry + true-residual check (new-run default) | 1 | done 30 | 6.00e-04 | 30 | 48.2 | 1.54 | 3.00 | 2.0e-02 6.4e-03 4.0e-04 |
| reset + true check | 1 | done 30 | 5.99e-04 | 30 | 48.2 | 1.51 | 3.00 | 2.0e-02 6.3e-03 4.4e-04 |
| carry + true-residual check (new-run default) | 2 | failed at step 2: floor | - | 1 | 126.5 | 6.41 | 3.50 | 2.8e-02 2.0e-02 3.8e-03 1.4e-03 3.7e-04 |
| reset + true check | 2 | failed at step 2: floor | - | 1 | 122.5 | 5.58 | 3.50 | 2.8e-02 1.9e-02 3.9e-03 1.4e-03 3.3e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 337.0 | 24.30 | 2.00 | 1.4e-01 3.5e+01 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 337.0 | 20.27 | 2.00 | 1.4e-01 2.4e+01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 207.0 | 21.67 | 1.00 | 8.0e+03 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 207.0 | 16.35 | 1.00 | 8.0e+03 |
| carry + true-residual check (new-run default) | 16 | failed at step 1: non-finite | - | 0 | 204.0 | 28.59 | 1.00 | - |
| reset + true check | 16 | failed at step 1: non-finite | - | 0 | 204.0 | 16.37 | 1.00 | - |
| carry + true-residual check (new-run default) | 32 | failed at step 1: non-finite | - | 0 | 204.0 | 22.97 | 1.00 | - |
| reset + true check | 32 | failed at step 1: non-finite | - | 0 | 204.0 | 18.40 | 1.00 | - |

### F3adk2F1

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 7.70e-06 | 30 | 14.0 | 0.67 | 2.00 | 2.6e-02 8.7e-04 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 7.70e-06 | 30 | 18.0 | 0.73 | 2.00 | 2.6e-02 8.7e-04 |
| reset (kept emptied every solve) | 0.25 | done 30 | 7.72e-06 | 30 | 14.0 | 0.50 | 2.00 | 2.6e-02 8.7e-04 |
| carry (production) | 0.5 | done 30 | 4.66e-05 | 30 | 15.4 | 1.07 | 2.03 | 2.1e-02 2.0e-03 2.9e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 4.66e-05 | 30 | 19.7 | 1.59 | 2.03 | 2.1e-02 2.0e-03 2.9e-04 |
| reset (kept emptied every solve) | 0.5 | done 30 | 4.61e-05 | 30 | 16.2 | 1.35 | 2.10 | 2.1e-02 1.9e-03 2.8e-04 |
| carry (production) | 1 | done 30 | 5.98e-04 | 30 | 23.4 | 2.31 | 2.03 | 2.5e-02 2.6e-03 4.5e-04 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 5.98e-04 | 30 | 31.9 | 2.52 | 2.03 | 2.5e-02 2.6e-03 4.5e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 5.99e-04 | 30 | 23.6 | 2.80 | 2.03 | 2.5e-02 2.6e-03 4.5e-04 |
| carry (production) | 2 | failed at step 22: floor | - | 21 | 161.0 | 23.42 | 3.68 | 3.6e-02 1.2e-02 4.6e-03 2.2e-03 9.5e-04 2.8e-04 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 21: floor | - | 20 | 384.0 | 37.55 | 3.52 | 3.6e-02 1.2e-02 4.5e-03 1.6e-03 7.6e-04 5.2e-04 |
| reset (kept emptied every solve) | 2 | done 30 | 5.66e-03 | 30 | 179.8 | 25.67 | 3.63 | 3.6e-02 1.2e-02 4.7e-03 1.7e-03 5.7e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 211.0 | 35.13 | 2.00 | 1.4e-01 1.1e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 403.0 | 49.17 | 2.00 | 1.4e-01 1.1e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 585.0 | 130.92 | 3.00 | 1.4e-01 9.2e-02 1.5e-01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 205.0 | 45.34 | 1.00 | 4.8e+00 |
| recompute (C = A U rebuilt every solve) | 8 | failed at step 1: floor | - | 0 | 205.0 | 45.96 | 1.00 | 4.8e+00 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 205.0 | 52.68 | 1.00 | 4.8e+00 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 205.0 | 58.52 | 1.00 | 4.6e+01 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 1: floor | - | 0 | 205.0 | 75.50 | 1.00 | 4.6e+01 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 205.0 | 73.24 | 1.00 | 4.6e+01 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 205.0 | 78.13 | 1.00 | 2.0e+01 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 1: floor | - | 0 | 205.0 | 81.58 | 1.00 | 2.0e+01 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 205.0 | 106.93 | 1.00 | 2.0e+01 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.98e-04 | 30 | 27.2 | 1.25 | 2.03 | 2.5e-02 2.6e-03 4.5e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 5.65e-03 | 30 | 181.7 | 15.14 | 3.83 | 3.4e-02 1.2e-02 4.7e-03 2.1e-03 7.5e-04 9.5e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 403.0 | 49.24 | 3.00 | 1.2e-01 7.9e-02 8.9e-02 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 205.0 | 33.77 | 1.00 | 3.2e+00 |

### F3adk2F1cg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| reset + true check | 0.25 | done 30 | 7.72e-06 | 30 | 18.0 | 0.44 | 2.00 | 2.6e-02 8.7e-04 |
| reset + true check | 0.5 | done 30 | 4.61e-05 | 30 | 20.4 | 0.59 | 2.10 | 2.1e-02 1.9e-03 2.8e-04 |
| reset + true check | 1 | done 30 | 5.99e-04 | 30 | 27.6 | 1.55 | 2.03 | 2.5e-02 2.6e-03 4.5e-04 |
| reset + true check | 2 | done 30 | 5.66e-03 | 30 | 177.7 | 17.05 | 3.60 | 3.3e-02 1.2e-02 4.5e-03 1.7e-03 5.6e-04 |
| reset + true check | 4 | failed at step 1: floor | - | 0 | 1323.0 | 143.53 | 7.00 | 1.3e-01 7.3e-02 3.4e-02 1.2e-02 3.5e-03 2.5e-03 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 205.0 | 32.87 | 1.00 | 1.7e+00 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 205.0 | 43.61 | 1.00 | 1.0e+01 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 205.0 | 48.66 | 1.00 | 2.1e+01 |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.95e-04 | 30 | 22.4 | 3.51 | 2.03 | 2.5e-02 2.4e-03 4.5e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 5.66e-03 | 30 | 52.0 | 13.87 | 3.67 | 3.8e-02 1.2e-02 4.8e-03 1.8e-03 6.6e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 189.0 | 80.98 | 6.00 | 1.3e-01 7.9e-02 4.6e-02 2.6e-02 1.4e-02 3.3e-02 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 205.0 | 133.49 | 1.00 | 1.3e+03 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.97e-04 | 30 | 40.0 | 0.61 | 2.07 | 2.4e-02 3.0e-03 4.5e-04 |
| carry + true-residual check (new-run default) | 2 | failed at step 1: floor | - | 0 | 209.0 | 5.08 | 6.00 | 3.6e-02 1.2e-02 4.6e-03 1.9e-03 1.4e-03 1.5e-03 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 401.0 | 12.65 | 3.00 | 1.2e-01 7.1e-02 2.2e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 205.0 | 8.73 | 1.00 | 2.0e+00 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.98e-04 | 30 | 26.4 | 0.77 | 2.03 | 2.4e-02 2.6e-03 4.4e-04 |
| carry + true-residual check (new-run default) | 2 | done 30 | 5.66e-03 | 30 | 67.4 | 4.37 | 3.57 | 3.6e-02 1.2e-02 4.7e-03 1.8e-03 6.4e-04 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 195.0 | 14.81 | 4.00 | 1.3e-01 7.9e-02 5.4e-02 2.7e-01 |
| carry + true-residual check (new-run default) | 8 | failed at step 1: floor | - | 0 | 205.0 | 24.95 | 1.00 | 2.7e+03 |

## wave_rest_h1000


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.64e-03 | 30 | 33.2 | 1.52 | 5.00 | 6.0e-03 2.2e-03 5.2e-05 |
| complex-step slope (carry) | 0.25 | failed at step 25: floor | - | 24 | 38.4 | 1.59 | 5.52 | 6.0e-03 2.2e-03 5.2e-05 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 1.69e-03 | 30 | 84.0 | 0.83 | 4.93 | 6.0e-03 2.2e-03 5.2e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 3.12e-04 | 30 | 31.0 | 0.78 | 4.63 | 6.0e-03 2.1e-03 3.4e-05 |
| carry (production) | 0.5 | failed at step 18: floor | - | 17 | 30.3 | 1.59 | 3.22 | 1.8e-02 6.8e-04 |
| complex-step slope (carry) | 0.5 | failed at step 15: pass cap | - | 14 | 39.5 | 3.47 | 4.47 | 1.8e-02 8.6e-04 |
| recompute (C = A U rebuilt every solve) | 0.5 | failed at step 3: floor | - | 2 | 45.7 | 0.99 | 3.00 | 1.8e-02 6.8e-04 |
| reset (kept emptied every solve) | 0.5 | failed at step 29: floor | - | 28 | 26.8 | 1.06 | 3.48 | 1.8e-02 9.5e-04 |
| carry (production) | 1 | failed at step 1: floor | - | 0 | 97.0 | 6.07 | 2.00 | 5.8e-02 6.0e-02 |
| complex-step slope (carry) | 1 | failed at step 1: floor | - | 0 | 141.0 | 18.46 | 3.00 | 3.1e-02 1.7e-02 3.6e-02 |
| recompute (C = A U rebuilt every solve) | 1 | failed at step 1: floor | - | 0 | 285.0 | 5.78 | 3.00 | 5.8e-02 3.2e-02 2.9e-02 |
| reset (kept emptied every solve) | 1 | failed at step 6: floor | - | 5 | 60.5 | 2.94 | 3.33 | 5.8e-02 4.2e-02 1.5e-03 7.6e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 97.0 | 6.42 | 1.00 | 7.9e+00 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 97.0 | 3.70 | 1.00 | 7.9e+00 |
| reset (kept emptied every solve) | 2 | failed at step 1: floor | - | 0 | 97.0 | 6.65 | 1.00 | 7.9e+00 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 117.0 | 14.38 | 1.00 | 8.4e+00 |
| recompute (C = A U rebuilt every solve) | 4 | failed at step 1: floor | - | 0 | 117.0 | 4.69 | 1.00 | 8.4e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 117.0 | 8.52 | 1.00 | 8.4e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 127.0 | 20.91 | 1.00 | 8.5e+01 |
| carry (production) | 16 | failed at step 1: non-finite | - | 0 | 204.0 | 47.40 | 1.00 | - |
| carry (production) | 32 | failed at step 1: non-finite | - | 0 | 204.0 | 39.00 | 1.00 | - |

### Hcg10

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 0.25 | failed at step 2: floor | - | 1 | 21.5 | 0.34 | 2.50 | 4.3e-03 2.0e-03 2.1e-05 |
| carry + true-residual check (new-run default) | 0.5 | failed at step 6: floor | - | 5 | 29.8 | 0.96 | 3.67 | 2.4e-02 2.1e-02 1.7e-03 1.1e-03 2.5e-05 |
| carry + true-residual check (new-run default) | 1 | failed at step 1: floor | - | 0 | 21.0 | 0.65 | 2.00 | 1.4e-01 1.3e-01 |
| carry + true-residual check (new-run default) | 2 | failed at step 1: floor | - | 0 | 55.0 | 2.62 | 4.00 | 2.9e-01 2.6e-01 7.6e-02 9.4e-02 |
| carry + true-residual check (new-run default) | 4 | failed at step 1: floor | - | 0 | 83.0 | 6.11 | 2.00 | 7.6e-01 2.9e+00 |

## wave_m03_h0


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 2.23e-07 | 30 | 14.0 | 0.03 | 2.00 | 2.6e-04 1.4e-07 |
| recompute (C = A U rebuilt every solve) | 0.25 | done 30 | 2.23e-07 | 30 | 18.0 | 0.01 | 2.00 | 2.6e-04 1.4e-07 |
| reset (kept emptied every solve) | 0.25 | done 30 | 2.23e-07 | 30 | 14.0 | 0.01 | 2.00 | 2.6e-04 1.5e-07 |
| reset + true check | 0.25 | done 30 | 2.23e-07 | 30 | 18.0 | 0.02 | 2.00 | 2.6e-04 1.5e-07 |
| carry (production) | 0.5 | done 30 | 1.51e-06 | 30 | 14.4 | 0.02 | 2.00 | 1.0e-03 1.6e-06 |
| recompute (C = A U rebuilt every solve) | 0.5 | done 30 | 1.51e-06 | 30 | 18.4 | 0.01 | 2.00 | 1.0e-03 1.6e-06 |
| reset (kept emptied every solve) | 0.5 | done 30 | 1.50e-06 | 30 | 14.6 | 0.01 | 2.00 | 1.0e-03 1.8e-06 |
| reset + true check | 0.5 | done 30 | 1.50e-06 | 30 | 18.6 | 0.02 | 2.00 | 1.0e-03 1.8e-06 |
| carry (production) | 1 | done 30 | 5.01e-05 | 30 | 20.2 | 0.04 | 2.00 | 1.0e-03 4.8e-07 |
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 5.01e-05 | 30 | 26.0 | 0.01 | 2.00 | 1.0e-03 4.8e-07 |
| reset (kept emptied every solve) | 1 | done 30 | 5.01e-05 | 30 | 22.0 | 0.01 | 2.00 | 1.0e-03 5.1e-07 |
| reset + true check | 1 | done 30 | 5.01e-05 | 30 | 26.0 | 0.03 | 2.00 | 1.0e-03 5.1e-07 |
| carry (production) | 2 | done 30 | 1.99e-03 | 30 | 75.8 | 0.31 | 2.00 | 7.5e-04 2.3e-06 |
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 1.99e-03 | 30 | 89.6 | 0.12 | 2.00 | 7.5e-04 2.3e-06 |
| reset (kept emptied every solve) | 2 | done 30 | 2.00e-03 | 30 | 79.4 | 0.05 | 2.00 | 7.5e-04 1.8e-06 |
| reset + true check | 2 | done 30 | 2.00e-03 | 30 | 83.4 | 0.12 | 2.00 | 7.5e-04 1.8e-06 |
| carry (production) | 4 | done 30 | 7.42e-02 | 30 | 279.1 | 1.32 | 2.00 | 3.4e-03 2.8e-05 |
| recompute (C = A U rebuilt every solve) | 4 | done 30 | 7.42e-02 | 30 | 450.2 | 1.42 | 2.00 | 3.4e-03 2.8e-05 |
| reset (kept emptied every solve) | 4 | done 30 | 7.48e-02 | 30 | 463.4 | 1.68 | 2.33 | 3.4e-03 2.8e-05 |
| reset + true check | 4 | done 30 | 7.48e-02 | 30 | 463.8 | 0.87 | 2.33 | 3.4e-03 2.8e-05 |
| carry (production) | 8 | done 30 | 9.24e-01 | 30 | 599.6 | 3.51 | 2.97 | 1.9e-02 4.0e-04 |
| recompute (C = A U rebuilt every solve) | 8 | done 30 | 9.24e-01 | 30 | 1204.7 | 4.66 | 3.00 | 1.9e-02 4.0e-04 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 761.0 | 2.37 | 4.00 | 1.9e-02 6.1e-03 5.2e-03 4.7e-03 |
| reset + true check | 8 | failed at step 1: floor | - | 0 | 763.0 | 1.43 | 4.00 | 1.9e-02 6.1e-03 5.2e-03 4.7e-03 |
| carry (production) | 16 | failed at step 2: floor | - | 1 | 709.5 | 4.18 | 3.50 | 7.7e-02 3.0e-03 4.2e-04 |
| recompute (C = A U rebuilt every solve) | 16 | failed at step 2: floor | - | 1 | 1509.5 | 6.42 | 3.50 | 7.7e-02 3.0e-03 4.2e-04 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 609.0 | 1.91 | 3.00 | 7.7e-02 3.3e-02 3.0e-02 |
| reset + true check | 16 | failed at step 1: floor | - | 0 | 609.0 | 1.21 | 3.00 | 7.7e-02 3.3e-02 3.0e-02 |
| carry (production) | 32 | failed at step 2: floor | - | 1 | 709.5 | 4.31 | 3.50 | 6.4e-02 5.0e-03 7.4e-04 |
| recompute (C = A U rebuilt every solve) | 32 | failed at step 2: floor | - | 1 | 1208.5 | 4.19 | 3.00 | 6.4e-02 5.0e-03 7.5e-04 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 609.0 | 1.78 | 3.00 | 6.4e-02 1.6e-02 1.6e-02 |
| reset + true check | 32 | failed at step 1: floor | - | 0 | 609.0 | 1.15 | 3.00 | 6.4e-02 1.6e-02 1.6e-02 |

### F3adk2F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.02e-05 | 30 | 18.8 | 0.16 | 2.00 | 6.0e-04 1.8e-06 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.99e-03 | 30 | 24.4 | 0.40 | 2.00 | 2.5e-03 5.3e-06 |
| carry + true-residual check (new-run default) | 4 | done 30 | 7.42e-02 | 30 | 44.8 | 1.31 | 2.00 | 4.4e-03 3.2e-05 |
| carry + true-residual check (new-run default) | 8 | done 30 | 9.24e-01 | 30 | 124.2 | 7.43 | 2.00 | 1.9e-02 4.7e-04 |
| carry + true-residual check (new-run default) | 16 | done 30 | 1.00e+00 | 30 | 338.6 | 30.89 | 2.23 | 7.8e-02 4.1e-03 3.7e-04 |

### F3adk2F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.01e-05 | 30 | 14.0 | 0.04 | 2.00 | 1.5e-04 7.2e-08 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.99e-03 | 30 | 17.0 | 0.92 | 2.00 | 6.5e-04 1.1e-06 |
| carry + true-residual check (new-run default) | 4 | done 30 | 7.41e-02 | 30 | 29.1 | 4.08 | 2.00 | 3.3e-03 2.4e-05 |
| carry + true-residual check (new-run default) | 8 | done 30 | 9.24e-01 | 30 | 62.8 | 16.52 | 2.00 | 1.9e-02 4.9e-04 |
| carry + true-residual check (new-run default) | 16 | done 30 | 1.00e+00 | 30 | 106.6 | 26.92 | 2.20 | 7.8e-02 4.1e-03 3.7e-04 |

### F1S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.02e-05 | 30 | 18.8 | 0.07 | 2.00 | 6.0e-04 1.8e-06 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.99e-03 | 30 | 24.4 | 0.11 | 2.00 | 2.5e-03 5.3e-06 |
| carry + true-residual check (new-run default) | 4 | done 30 | 7.42e-02 | 30 | 44.8 | 0.37 | 2.00 | 4.4e-03 3.2e-05 |
| carry + true-residual check (new-run default) | 8 | done 30 | 9.24e-01 | 30 | 124.0 | 2.11 | 2.00 | 1.9e-02 4.7e-04 |
| carry + true-residual check (new-run default) | 16 | done 30 | 1.00e+00 | 30 | 338.8 | 8.12 | 2.23 | 7.8e-02 4.0e-03 3.5e-04 |

### F2S6

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry + true-residual check (new-run default) | 1 | done 30 | 5.01e-05 | 30 | 14.0 | 0.10 | 2.00 | 1.5e-04 7.0e-08 |
| carry + true-residual check (new-run default) | 2 | done 30 | 1.99e-03 | 30 | 17.0 | 0.15 | 2.00 | 6.5e-04 1.1e-06 |
| carry + true-residual check (new-run default) | 4 | done 30 | 7.41e-02 | 30 | 29.4 | 0.90 | 2.00 | 3.3e-03 2.4e-05 |
| carry + true-residual check (new-run default) | 8 | done 30 | 9.24e-01 | 30 | 62.7 | 3.78 | 2.00 | 1.9e-02 4.9e-04 |
| carry + true-residual check (new-run default) | 16 | done 30 | 1.00e+00 | 30 | 106.2 | 10.76 | 2.20 | 7.8e-02 4.1e-03 3.7e-04 |

## Outer-iteration diagnostics (first step of the cell)

- chord diag spot_m03_h30 CFL 1 (M 33): exact-solve min G/G0: FD chord 4.1e-06, dense chord 4.1e-06, Newton FD-slope 1.7e-07, Newton complex-step slope 3.0e-10; FD vs dense chord 2.7e-06
- chord diag spot_m03_h30 CFL 2 (M 67): exact-solve min G/G0: FD chord 2.2e-04, dense chord 2.2e-04, Newton FD-slope 2.4e-07, Newton complex-step slope 7.0e-10; FD vs dense chord 2.8e-06
- chord diag spot_m03_h30 CFL 4 (M 133): exact-solve min G/G0: FD chord 6.8e-03, dense chord 6.8e-03, Newton FD-slope 3.1e-07, Newton complex-step slope 6.9e-10; FD vs dense chord 2.9e-06
- chord diag spot_rest_h30 CFL 1 (M 33): exact-solve min G/G0: FD chord 3.1e-06, dense chord 3.1e-06, Newton FD-slope 1.2e-07, Newton complex-step slope 2.4e-10; FD vs dense chord 2.8e-06
- chord diag spot_rest_h30 CFL 2 (M 67): exact-solve min G/G0: FD chord 2.4e-04, dense chord 2.4e-04, Newton FD-slope 1.6e-07, Newton complex-step slope 3.2e-10; FD vs dense chord 2.9e-06
- chord diag spot_rest_h30 CFL 4 (M 133): exact-solve min G/G0: FD chord 3.9e-02, dense chord 3.9e-02, Newton FD-slope 2.5e-06, Newton complex-step slope 4.2e-09; FD vs dense chord 3.0e-06
- chord diag wave_m03_h0 CFL 4 (M 4): exact-solve min G/G0: FD chord 5.5e-09, dense chord 5.8e-09, Newton FD-slope 5.1e-09, Newton complex-step slope 2.8e-13; FD vs dense chord 7.1e-07
- chord diag wave_m03_h0 CFL 8 (M 9): exact-solve min G/G0: FD chord 3.7e-09, dense chord 3.5e-09, Newton FD-slope 2.8e-09, Newton complex-step slope 1.2e-13; FD vs dense chord 7.3e-07
- chord diag wave_m03_h0 CFL 16 (M 18): exact-solve min G/G0: FD chord 6.5e-07, dense chord 6.5e-07, Newton FD-slope 1.3e-09, Newton complex-step slope 6.3e-14; FD vs dense chord 7.2e-07
- chord diag wave_m03_h0 CFL 32 (M 36): exact-solve min G/G0: FD chord 1.1e-06, dense chord 1.1e-06, Newton FD-slope 1.3e-09, Newton complex-step slope 1.0e-13; FD vs dense chord 7.1e-07
- chord diag wave_m03_h30 CFL 1 (M 33): exact-solve min G/G0: FD chord 2.9e-06, dense chord 3.1e-06, Newton FD-slope 2.8e-06, Newton complex-step slope 1.0e-08; FD vs dense chord 2.6e-06
- chord diag wave_m03_h30 CFL 2 (M 67): exact-solve min G/G0: FD chord 1.2e-06, dense chord 1.1e-06, Newton FD-slope 1.2e-06, Newton complex-step slope 5.2e-09; FD vs dense chord 2.8e-06
- chord diag wave_m03_h30 CFL 4 (M 133): exact-solve min G/G0: FD chord 3.0e-06, dense chord 2.7e-06, Newton FD-slope 2.2e-06, Newton complex-step slope 1.5e-08; FD vs dense chord 2.8e-06
- chord diag wave_m07_h30 CFL 2 (M 67): exact-solve min G/G0: FD chord 1.3e-06, dense chord 1.4e-06, Newton FD-slope 9.9e-07, Newton complex-step slope 4.4e-09; FD vs dense chord 2.3e-06
- chord diag wave_m07_h30 CFL 4 (M 133): exact-solve min G/G0: FD chord 4.7e-06, dense chord 5.2e-06, Newton FD-slope 4.5e-06, Newton complex-step slope 1.7e-08; FD vs dense chord 2.4e-06
- chord diag wave_m07_h30 CFL 8 (M 267): exact-solve min G/G0: FD chord 1.4e-05, dense chord 1.2e-05, Newton FD-slope 4.4e-06, Newton complex-step slope 2.2e-08; FD vs dense chord 2.4e-06
- chord diag wave_rest_h0 CFL 4 (M 4): exact-solve min G/G0: FD chord 6.2e-09, dense chord 6.3e-09, Newton FD-slope 6.1e-09, Newton complex-step slope 4.6e-13; FD vs dense chord 7.0e-07
- chord diag wave_rest_h0 CFL 8 (M 9): exact-solve min G/G0: FD chord 5.2e-09, dense chord 5.2e-09, Newton FD-slope 3.5e-09, Newton complex-step slope 1.8e-13; FD vs dense chord 7.5e-07
- chord diag wave_rest_h0 CFL 16 (M 18): exact-solve min G/G0: FD chord 3.0e-06, dense chord 3.0e-06, Newton FD-slope 1.7e-09, Newton complex-step slope 8.4e-14; FD vs dense chord 7.6e-07
- chord diag wave_rest_h1000 CFL 0.5 (M 556): exact-solve min G/G0: FD chord 1.7e-06, dense chord 1.9e-06, Newton FD-slope 1.7e-06, Newton complex-step slope 2.4e-07; FD vs dense chord 3.0e-06
- chord diag wave_rest_h1000 CFL 1 (M 1111): exact-solve min G/G0: FD chord 3.1e-06, dense chord 2.7e-06, Newton FD-slope 2.6e-06, Newton complex-step slope 4.3e-07; FD vs dense chord 3.0e-06
- chord diag wave_rest_h1000 CFL 2 (M 2222): exact-solve min G/G0: FD chord 4.4e-06, dense chord 3.6e-06, Newton FD-slope 2.4e-06, Newton complex-step slope 4.8e-07; FD vs dense chord 3.0e-06
- chord diag wave_rest_h30 CFL 1 (M 33): exact-solve min G/G0: FD chord 7.4e-07, dense chord 8.0e-07, Newton FD-slope 7.7e-07, Newton complex-step slope 2.1e-09; FD vs dense chord 2.7e-06
- chord diag wave_rest_h30 CFL 2 (M 67): exact-solve min G/G0: FD chord 9.0e-07, dense chord 1.0e-06, Newton FD-slope 9.3e-07, Newton complex-step slope 4.3e-09; FD vs dense chord 2.9e-06
- chord diag wave_rest_h30 CFL 4 (M 133): exact-solve min G/G0: FD chord 1.9e-05, dense chord 1.9e-05, Newton FD-slope 1.8e-05, Newton complex-step slope 9.9e-08; FD vs dense chord 2.9e-06
- chord diag wave_rest_h30 CFL 8 (M 267): exact-solve min G/G0: FD chord 7.9e-06, dense chord 8.1e-06, Newton FD-slope 7.0e-06, Newton complex-step slope 4.8e-08; FD vs dense chord 3.0e-06
- inner diag spot_m03_h30 H CFL 2: chord additivity 2.3e-07
    - tau_0.003 (f 208): G/G0 3.6e-02 1.2e-02 5.7e-02 9.9e-02 3.8e-01 1.5e+00; true linear residual 2.7e-03 2.7e-03 2.7e-03 1.8e-03 2.6e-03 2.8e-03; |AU - C|/|C| 5.2e-05 5.5e-04 4.3e-02 4.3e-02 4.3e-02 4.7e-02
    - tau_0.003_nokept (f 502): G/G0 3.6e-02 1.2e-02 4.4e-03 1.6e-03 5.9e-04 2.3e-04; true linear residual 2.7e-03 1.9e-03 2.9e-03 2.9e-03 2.5e-03 2.8e-03; |AU - C|/|C| 5.2e-05 3.2e-04 2.8e-03 1.7e-03 3.4e-04 1.6e-03
    - tau_0.003_recompute (f 928): G/G0 3.6e-02 1.2e-02 4.9e-02 1.4e-01 4.2e-01 1.1e+00; true linear residual 2.7e-03 2.1e-03 2.2e-03 1.3e-03 8.0e-04 7.6e-04; |AU - C|/|C| 5.2e-05 4.4e-04 3.9e-02 1.9e-03 2.0e-03 2.0e-03
    - tau_0.001 (f 232): G/G0 3.6e-02 1.3e-02 1.5e-01 2.0e-01 3.8e-01 4.1e-01; true linear residual 7.7e-04 8.5e-04 1.6e-03 2.8e-04 3.0e-04 2.0e-04; |AU - C|/|C| 7.0e-05 5.8e-03 3.7e-01 3.7e-01 3.7e-01 3.7e-01
    - tau_0.001_nokept (f 600): G/G0 3.6e-02 1.2e-02 4.8e-03 1.8e-03 6.6e-04 2.4e-04; true linear residual 7.7e-04 7.6e-04 8.6e-04 9.8e-04 9.5e-04 6.3e-04; |AU - C|/|C| 7.0e-05 1.1e-03 1.9e-03 6.8e-04 9.7e-04 1.8e-03
- inner diag wave_m03_h0 H CFL 16: chord additivity 9.5e-08
    - tau_0.003 (f 1226): G/G0 7.7e-02 3.0e-03 4.2e-04 3.8e-04 3.8e-04 3.8e-04; true linear residual 1.1e-02 7.5e-03 1.3e-01 9.1e-01 1.0e+00 1.0e+00; |AU - C|/|C| 1.3e-06 5.2e-06 5.2e-06 5.2e-06 5.2e-06 5.2e-06
    - tau_0.003_nokept (f 1226): G/G0 7.7e-02 3.3e-02 3.0e-02 2.8e-02 2.7e-02 2.7e-02; true linear residual 1.1e-02 4.3e-01 9.1e-01 9.6e-01 9.7e-01 9.7e-01; |AU - C|/|C| 1.3e-06 6.5e-07 4.8e-07 1.9e-04 7.0e-07 2.3e-06
    - tau_0.003_recompute (f 3026): G/G0 7.7e-02 3.0e-03 4.2e-04 3.8e-04 3.8e-04 3.8e-04; true linear residual 1.1e-02 7.5e-03 1.3e-01 9.1e-01 1.0e+00 1.0e+00; |AU - C|/|C| 1.3e-06 3.9e-06 2.8e-08 2.7e-08 2.7e-08 2.7e-08
    - tau_0.001 (f 1226): G/G0 7.7e-02 3.0e-03 4.2e-04 3.8e-04 3.8e-04 3.8e-04; true linear residual 1.1e-02 7.5e-03 1.3e-01 9.1e-01 1.0e+00 1.0e+00; |AU - C|/|C| 1.3e-06 5.2e-06 5.2e-06 5.2e-06 5.2e-06 5.2e-06
    - tau_0.001_nokept (f 1226): G/G0 7.7e-02 3.3e-02 3.0e-02 2.8e-02 2.7e-02 2.7e-02; true linear residual 1.1e-02 4.3e-01 9.1e-01 9.6e-01 9.7e-01 9.7e-01; |AU - C|/|C| 1.3e-06 6.5e-07 4.8e-07 1.9e-04 7.0e-07 2.3e-06
- inner diag wave_rest_h30 F3adk2F1 CFL 4: chord additivity 2.5e-07
    - tau_0.03 (f 164): G/G0 2.1e-01 1.2e+00 2.1e+00 5.4e+00 1.5e+01 4.3e+01; true linear residual 3.0e-02 2.9e-02 9.6e-03 1.7e-02 1.4e-02 1.2e-02; |AU - C|/|C| 3.3e-03 1.3e-02 1.3e-02 1.3e-02 1.3e-02 1.3e-02
    - tau_0.03_nokept (f 236): G/G0 2.1e-01 3.0e-01 1.6e-01 9.9e-02 5.6e-02 3.4e-02; true linear residual 3.0e-02 2.7e-02 2.8e-02 2.9e-02 2.6e-02 2.5e-02; |AU - C|/|C| 3.3e-03 1.2e-03 4.3e-04 2.0e-04 4.7e-05 2.9e-05
    - tau_0.03_recompute (f 806): G/G0 2.1e-01 9.6e-01 2.0e+00 8.1e+00 4.2e+01 9.5e+02; true linear residual 3.0e-02 2.1e-02 1.1e-02 1.1e-02 1.1e-02 1.2e-02; |AU - C|/|C| 3.3e-03 1.8e-02 5.9e-03 6.5e-03 6.7e-03 6.3e-03
    - tau_0.001 (f 204): G/G0 1.1e+00 2.2e+00 2.3e+00 4.9e+00 1.2e+01 2.8e+01; true linear residual 1.3e-03 1.1e-03 1.4e-03 9.7e-04 7.2e-04 5.9e-04; |AU - C|/|C| 3.6e-02 1.1e-01 1.5e-01 1.6e-01 1.6e-01 1.6e-01
    - tau_0.001_nokept (f 360): G/G0 1.1e+00 1.1e+00 1.7e-02 5.8e-03 6.0e-05 2.3e-05; true linear residual 1.3e-03 8.2e-04 8.5e-04 5.9e-04 9.9e-04 1.0e-03; |AU - C|/|C| 3.6e-02 2.7e-04 4.8e-05 1.0e-05 3.5e-05 2.4e-05
- inner diag wave_rest_h30 H CFL 2: chord additivity 2.4e-07
    - tau_0.03 (f 72): G/G0 3.3e-02 1.8e-02 2.4e-02 1.1e-01 3.2e-01 1.1e+00; true linear residual 2.3e-02 2.0e-02 1.6e-02 2.9e-02 2.6e-02 2.8e-02; |AU - C|/|C| 2.4e-05 4.0e-04 2.7e-03 7.5e-03 1.4e-02 1.4e-02
    - tau_0.03_nokept (f 126): G/G0 3.3e-02 1.5e-02 3.5e-03 4.1e-04 5.3e-05 4.9e-06; true linear residual 2.3e-02 1.6e-02 2.9e-02 1.1e-02 1.5e-02 2.7e-02; |AU - C|/|C| 2.4e-05 2.8e-04 7.5e-05 3.7e-05 7.6e-05 6.2e-05
    - tau_0.03_recompute (f 220): G/G0 3.3e-02 1.8e-02 2.4e-02 1.1e-01 3.4e-01 1.3e+00; true linear residual 2.3e-02 2.0e-02 1.6e-02 2.8e-02 2.8e-02 2.8e-02; |AU - C|/|C| 2.4e-05 6.8e-04 4.8e-03 1.1e-02 2.1e-02 1.6e-03
    - tau_0.001 (f 210): G/G0 2.5e-03 2.1e-03 7.0e-04 4.0e-04 9.0e-04 2.3e-03; true linear residual 9.3e-04 5.5e-03 7.3e-03 2.7e-03 8.1e-02 1.2e-01; |AU - C|/|C| 3.4e-04 6.0e-01 1.1e+00 2.4e+00 9.6e+00 9.6e+00
    - tau_0.001_nokept (f 208): G/G0 2.5e-03 2.2e-03 1.4e-04 1.3e-05 2.4e-06 1.3e-06; true linear residual 9.3e-04 7.3e-04 9.7e-04 8.4e-04 9.4e-04 9.2e-04; |AU - C|/|C| 3.4e-04 5.1e-03 2.1e-04 1.0e-04 1.1e-04 3.8e-05
- inner diag wave_rest_h30 H CFL 4: chord additivity 2.5e-07
    - tau_0.03 (f 177): G/G0 6.8e-01 1.1e+01 2.0e+02 8.8e+03 -; true linear residual 2.8e-02 2.7e-02 3.0e-02 2.7e-02 2.6e-02; |AU - C|/|C| 5.6e-03 3.5e-02 4.2e-02 6.0e-02 9.4e-02
    - tau_0.03_nokept (f 468): G/G0 6.8e-01 4.0e+00 3.8e+00 3.0e+00 1.7e+00 9.3e+00; true linear residual 2.8e-02 2.8e-02 2.7e-02 2.4e-02 2.8e-02 3.0e-02; |AU - C|/|C| 5.6e-03 6.3e-03 1.7e-03 1.2e-03 3.2e-04 4.1e-04
    - tau_0.03_recompute (f 717): G/G0 6.8e-01 8.7e+00 3.9e+02 3.2e+05 -; true linear residual 2.8e-02 6.7e-02 4.9e-02 3.0e-02 2.3e-02; |AU - C|/|C| 5.6e-03 2.4e-01 2.4e-01 1.3e-02 1.3e-02
    - tau_0.001 (f 219): G/G0 1.5e+01 1.8e+02 2.3e+03 1.4e+05 -; true linear residual 7.3e-03 9.5e-03 3.8e-03 6.9e-03 6.2e-03; |AU - C|/|C| 1.1e+00 3.2e+00 3.2e+00 3.2e+00 3.2e+00
    - tau_0.001_nokept (f 826): G/G0 1.5e+01 1.4e+01 2.7e+01 4.3e+01 2.1e+02 6.4e+02; true linear residual 7.3e-03 4.2e-04 6.5e-04 9.9e-04 7.7e-04 9.8e-04; |AU - C|/|C| 1.1e+00 1.1e-02 1.6e-02 3.4e-03 4.4e-04 2.8e-03
- inner diag wave_rest_h30 H CFL 8: chord additivity 2.6e-07
    - tau_0.03 (f 159): G/G0 2.3e+00 2.1e+01 3.9e+03 -; true linear residual 2.2e-02 2.6e-02 2.8e-02 3.3e-02; |AU - C|/|C| 1.2e-02 4.7e-02 8.9e-02 1.1e-01
    - tau_0.03_nokept (f 330): G/G0 2.3e+00 7.5e+00 2.0e+04 6.6e+04 9.1e+05 1.9e+06; true linear residual 2.2e-02 2.8e-02 3.0e-02 2.9e-02 2.9e-02 2.7e-02; |AU - C|/|C| 1.2e-02 4.2e-03 1.2e-01 3.3e-05 2.8e-05 3.3e-06
    - tau_0.03_recompute (f 465): G/G0 2.3e+00 2.8e+01 2.8e+02 -; true linear residual 2.2e-02 3.0e-02 2.6e-02 3.1e-02; |AU - C|/|C| 1.2e-02 3.0e-02 4.9e-02 7.2e-02
    - tau_0.001 (f 213): G/G0 5.3e+02 3.1e+05 -; true linear residual 1.1e-01 4.6e-02 9.8e-03; |AU - C|/|C| 4.0e+01 4.0e+01 4.0e+01
    - tau_0.001_nokept (f 649): G/G0 5.3e+02 3.3e+04 3.1e+05 -; true linear residual 1.1e-01 1.1e-03 9.9e-04 8.8e-04; |AU - C|/|C| 4.0e+01 7.8e-02 2.4e-02 1.7e-02
- inner diag wave_rest_h30 H CFL 2: chord additivity 2.4e-07
    - tau_0.03_cschord (f 74): G/G0 3.3e-02 1.8e-02 2.4e-02 1.2e-01 6.4e-01 2.8e+00; true linear residual 2.3e-02 2.0e-02 1.5e-02 2.6e-02 2.6e-02 2.3e-02; |AU - C|/|C| 2.8e-12 5.1e-11 6.9e-10 1.7e-09 3.3e-09 3.3e-09
    - tau_0.03_nokept_cschord (f 126): G/G0 3.3e-02 1.5e-02 3.5e-03 4.2e-04 6.5e-05 8.7e-06; true linear residual 2.3e-02 1.6e-02 2.9e-02 1.2e-02 2.7e-02 2.9e-02; |AU - C|/|C| 2.8e-12 1.9e-11 2.3e-12 5.7e-13 4.0e-13 3.3e-13
    - tau_0.001_cschord (f 192): G/G0 2.5e-03 2.1e-03 1.5e-04 1.8e-04 1.7e-04 1.3e-04; true linear residual 9.3e-04 5.4e-04 8.1e-04 9.1e-04 7.5e-04 9.9e-04; |AU - C|/|C| 3.9e-11 7.5e-09 3.1e-08 1.4e-07 6.7e-07 1.1e-06
- inner diag wave_rest_h30 H CFL 4: chord additivity 2.5e-07
    - tau_0.03_cschord (f 184): G/G0 1.0e+00 1.0e+01 6.3e+01 2.4e+03 2.7e+06 3.5e+07; true linear residual 2.8e-02 2.0e-02 9.9e-03 2.1e-02 5.9e-03 1.7e-02; |AU - C|/|C| 5.0e-09 2.0e-07 2.0e-07 2.0e-07 2.0e-07 2.0e-07
    - tau_0.03_nokept_cschord (f 334): G/G0 1.0e+00 1.2e+00 8.0e+01 2.4e+02 1.8e+02 4.9e+01; true linear residual 2.8e-02 2.8e-02 2.3e-02 2.6e-02 2.7e-02 2.9e-02; |AU - C|/|C| 5.0e-09 9.8e-10 2.0e-10 2.6e-13 1.2e-13 2.4e-13
    - tau_0.001_cschord (f 223): G/G0 1.0e+01 1.6e+02 1.9e+03 8.7e+04 -; true linear residual 9.8e-04 9.6e-04 7.5e-04 7.1e-04 5.7e-04; |AU - C|/|C| 3.1e-06 1.6e-05 1.6e-05 1.6e-05 1.6e-05
- inner diag wave_rest_h30 H CFL 2: chord additivity 2.4e-07
    - tau_0.03 (f 66): G/G0 2.1e-02 1.7e-02 2.3e-03 2.5e-03 4.8e-03 1.3e-02; true linear residual 1.6e-02 2.5e-02 1.5e-02 2.5e-02 1.3e-02 2.2e-02; |AU - C|/|C| 2.5e-05 3.3e-04 1.3e-03 5.6e-03 9.8e-03 9.8e-03
    - tau_0.03_nokept (f 126): G/G0 2.1e-02 1.4e-02 2.6e-03 5.8e-04 1.1e-04 1.8e-05; true linear residual 1.6e-02 1.5e-02 7.1e-03 1.5e-02 1.2e-02 1.4e-02; |AU - C|/|C| 2.5e-05 8.7e-04 2.6e-04 6.8e-05 9.1e-05 5.1e-05
    - tau_0.001_nokept (f 190): G/G0 4.4e-03 5.3e-03 2.8e-04 2.8e-05 1.6e-06 1.5e-06; true linear residual 8.3e-04 8.3e-04 9.9e-04 9.2e-04 9.7e-04 7.9e-04; |AU - C|/|C| 3.7e-04 3.7e-03 1.5e-04 1.1e-04 1.1e-04 2.7e-05
- inner diag wave_rest_h30 H CFL 4: chord additivity 2.5e-07
    - tau_0.03 (f 134): G/G0 4.9e-02 1.7e-01 1.4e+00 1.5e+01 4.8e+01 2.4e+03; true linear residual 2.9e-02 3.2e-02 1.4e-02 1.3e-02 6.0e-03 2.0e-02; |AU - C|/|C| 1.3e-03 8.2e-02 8.2e-02 8.2e-02 8.2e-02 8.2e-02
    - tau_0.03_nokept (f 308): G/G0 4.9e-02 9.6e-02 1.9e-01 1.4e+00 1.3e-01 5.3e+00; true linear residual 2.9e-02 3.0e-02 2.9e-02 2.9e-02 2.0e-02 2.7e-02; |AU - C|/|C| 1.3e-03 1.0e-01 2.7e-03 1.8e-02 1.0e-03 2.3e-02
    - tau_0.001_nokept (f 550): G/G0 2.5e-01 2.8e-01 9.6e-02 3.8e-01 4.9e-01 1.9e+00; true linear residual 1.9e-03 2.1e-03 9.5e-04 9.7e-04 9.8e-04 8.5e-04; |AU - C|/|C| 2.7e-01 6.9e-01 1.1e-02 2.5e-02 6.8e-03 2.1e-03
- FD chord accuracy wave_rest_h30@2: scaled chord condition 1.1e+10; FD product relative error on recycled U median 3.4e-04 (max 4.4e-03) vs random directions 3.5e-07
- FD chord accuracy spot_rest_h30@2: scaled chord condition 1.1e+10; FD product relative error on recycled U median 7.2e-05 (max 2.0e-03) vs random directions 3.9e-07
- FD chord accuracy wave_m07_h30@4: scaled chord condition 7.1e+09; FD product relative error on recycled U median 3.7e-04 (max 1.6e-01) vs random directions 3.3e-07
- FD chord accuracy wave_m03_h0@16: scaled chord condition 2.6e+02; FD product relative error on recycled U median 1.8e-06 (max 4.0e-06) vs random directions 3.6e-07

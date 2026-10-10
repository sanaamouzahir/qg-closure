# E28 T3 tables (weight set optionB)

Cells as T2 (1 RK3 start + 30 steps, T = 31 dt, acoustic CFL = max(c+|u|) dt/dx). Each variant differs from the production arm by ONE change: kept space carried (production) / emptied at every GCRO solve / rebuilt C = A U at every solve; or the slope in G by complex step. Columns: status, error at T vs the T2 reference, accepted steps, raw f per step, wall s per step [LOADED: shared laptop at ~93 % CPU], passes per step, and G/G0 per pass of step 1.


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
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 9.97e-05 | 30 | 80.7 | 1.60 | 4.00 | 9.7e-03 4.8e-03 7.0e-05 |
| reset (kept emptied every solve) | 1 | done 30 | 1.09e-04 | 30 | 37.2 | 1.69 | 3.30 | 9.7e-03 4.7e-03 1.8e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 43.0 | 3.06 | 3.00 | 3.3e-02 1.8e-02 2.4e-02 |
| recompute (C = A U rebuilt every solve) | 2 | failed at step 1: floor | - | 0 | 71.0 | 2.45 | 3.00 | 3.3e-02 1.8e-02 2.4e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 2.70e-03 | 30 | 85.8 | 6.62 | 3.57 | 3.3e-02 1.5e-02 3.5e-03 4.1e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 153.0 | 16.96 | 2.00 | 6.8e-01 1.1e+01 |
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
| recompute (C = A U rebuilt every solve) | 1 | done 30 | 1.18e-03 | 30 | 93.2 | 1.89 | 4.17 | 3.1e-02 6.8e-03 6.7e-04 |
| reset (kept emptied every solve) | 1 | done 30 | 1.19e-03 | 30 | 32.4 | 1.57 | 3.03 | 3.1e-02 6.8e-03 5.9e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 97.0 | 2.71 | 4.00 | 3.7e-02 1.5e-02 7.7e-03 3.5e-02 |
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
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 9.91e-04 | 30 | 209.0 | 6.60 | 2.90 | 9.1e-03 3.1e-03 2.9e-05 |
| reset (kept emptied every solve) | 2 | done 30 | 9.86e-04 | 30 | 105.1 | 5.85 | 2.87 | 9.1e-03 3.1e-03 2.1e-05 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 167.0 | 16.05 | 2.00 | 8.8e-01 2.8e+00 |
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
| recompute (C = A U rebuilt every solve) | 2 | done 30 | 4.03e-04 | 30 | 163.9 | 4.39 | 2.40 | 8.6e-03 1.5e-03 5.8e-05 |
| reset (kept emptied every solve) | 2 | done 30 | 4.16e-04 | 30 | 107.8 | 5.05 | 2.47 | 8.6e-03 1.5e-03 2.1e-05 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 169.0 | 22.49 | 2.00 | 3.3e-01 2.2e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 293.0 | 20.14 | 2.00 | 3.3e-01 3.7e-01 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 175.0 | 6.08 | 1.00 | 2.1e+01 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 175.0 | 9.92 | 1.00 | 2.1e+01 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 201.0 | 9.37 | 1.00 | 7.5e+04 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 201.0 | 11.39 | 1.00 | 7.5e+04 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 179.0 | 7.36 | 1.00 | 1.4e+03 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 179.0 | 11.62 | 1.00 | 1.4e+03 |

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
| reset (kept emptied every solve) | 1 | done 30 | 5.98e-04 | 30 | 37.4 | 1.35 | 2.43 | 2.3e-02 4.1e-03 4.3e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 189.0 | 23.74 | 3.00 | 3.6e-02 1.2e-02 5.7e-02 |
| reset (kept emptied every solve) | 2 | done 30 | 5.66e-03 | 30 | 208.5 | 9.24 | 3.67 | 3.6e-02 1.2e-02 4.4e-03 1.6e-03 5.9e-04 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 175.0 | 28.05 | 1.00 | 2.3e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 175.0 | 11.91 | 1.00 | 2.3e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 205.0 | 39.13 | 1.00 | 1.7e+03 |
| reset (kept emptied every solve) | 8 | failed at step 1: floor | - | 0 | 205.0 | 16.67 | 1.00 | 1.7e+03 |
| carry (production) | 16 | failed at step 1: floor | - | 0 | 205.0 | 34.35 | 1.00 | 1.7e+06 |
| reset (kept emptied every solve) | 16 | failed at step 1: floor | - | 0 | 205.0 | 17.85 | 1.00 | 1.7e+06 |
| carry (production) | 32 | failed at step 1: floor | - | 0 | 205.0 | 45.79 | 1.00 | 5.0e+12 |
| reset (kept emptied every solve) | 32 | failed at step 1: floor | - | 0 | 205.0 | 22.11 | 1.00 | 5.0e+12 |

## wave_rest_h1000


### H

| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | step-1 G/G0 per pass |
|---|---|---|---|---|---|---|---|---|
| carry (production) | 0.25 | done 30 | 1.64e-03 | 30 | 33.2 | 1.52 | 5.00 | 6.0e-03 2.2e-03 5.2e-05 |
| reset (kept emptied every solve) | 0.25 | done 30 | 3.12e-04 | 30 | 31.0 | 0.78 | 4.63 | 6.0e-03 2.1e-03 3.4e-05 |
| carry (production) | 0.5 | failed at step 18: floor | - | 17 | 30.3 | 1.59 | 3.22 | 1.8e-02 6.8e-04 |
| reset (kept emptied every solve) | 0.5 | failed at step 29: floor | - | 28 | 26.8 | 1.06 | 3.48 | 1.8e-02 9.5e-04 |
| carry (production) | 1 | failed at step 1: floor | - | 0 | 97.0 | 6.07 | 2.00 | 5.8e-02 6.0e-02 |
| reset (kept emptied every solve) | 1 | failed at step 6: floor | - | 5 | 60.5 | 2.94 | 3.33 | 5.8e-02 4.2e-02 1.5e-03 7.6e-04 |
| carry (production) | 2 | failed at step 1: floor | - | 0 | 97.0 | 6.42 | 1.00 | 7.9e+00 |
| reset (kept emptied every solve) | 2 | failed at step 1: floor | - | 0 | 97.0 | 6.65 | 1.00 | 7.9e+00 |
| carry (production) | 4 | failed at step 1: floor | - | 0 | 117.0 | 14.38 | 1.00 | 8.4e+00 |
| reset (kept emptied every solve) | 4 | failed at step 1: floor | - | 0 | 117.0 | 8.52 | 1.00 | 8.4e+00 |
| carry (production) | 8 | failed at step 1: floor | - | 0 | 127.0 | 20.91 | 1.00 | 8.5e+01 |
| carry (production) | 16 | failed at step 1: non-finite | - | 0 | 204.0 | 47.40 | 1.00 | - |
| carry (production) | 32 | failed at step 1: non-finite | - | 0 | 204.0 | 39.00 | 1.00 | - |

## wave_m03_h0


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
- FD chord accuracy wave_rest_h30@2: scaled chord condition 1.1e+10; FD product relative error on recycled U median 3.4e-04 (max 4.4e-03) vs random directions 3.5e-07


## E-a 1D prototype: against flow, linear weights, momentum floor

| y (at-rest c) | acoustic CFL | outcome | amp. ratio | linear prediction | abs R(i y_L), y_L = 0.7 y | inner its/pass | passes | capped |
|---|---|---|---|---|---|---|---|---|
| 0.35 | 0.891 | ok | 0.99996 | 0.99996 | 1 | 2 | 2 | 0 |
| 1 | 2.55 | ok | 0.99984 | 0.99984 | 0.99995 | 4.28 | 2 | 0 |
| 2 | 5.09 | ok | 0.99762 | 0.99762 | 0.99783 | 14.1 | 2.55 | 0 |
| 3.5 | 8.91 | wall limit (180 s) after 14 steps | 0.97617 | 0.97617 | 0.97647 | 31 | 3 | 0 |
| 7 | 17.8 | wall limit (180 s) after 5 steps | 0.85032 | 0.85032 | 0.85046 | 81.8 | 3.2 | 5 |
| 18 | 45.8 | wall limit (180 s) after 4 steps | 3.1561 | 0.4899 | 0.48992 | 100 | 3 | 4 |

## E-a 1D prototype: against flow, linear weights, production norm

| y (at-rest c) | acoustic CFL | outcome | amp. ratio | linear prediction | abs R(i y_L), y_L = 0.7 y | inner its/pass | passes | capped |
|---|---|---|---|---|---|---|---|---|
| 0.35 | 0.891 | ok | 0.99996 | 0.99996 | 1 | 1.52 | 2 | 0 |
| 1 | 2.55 | ok | 0.99984 | 0.99984 | 0.99995 | 4 | 2 | 0 |
| 2 | 5.09 | ok | 0.99762 | 0.99762 | 0.99783 | 13.6 | 2.55 | 0 |
| 3.5 | 8.91 | wall limit (180 s) after 14 steps | 0.97617 | 0.97617 | 0.97647 | 33.1 | 3 | 0 |
| 7 | 17.8 | wall limit (180 s) after 4 steps | 0.85032 | 0.85032 | 0.85046 | 88.3 | 3.5 | 4 |
| 18 | 45.8 | wall limit (180 s) after 3 steps | 0.48218 | 0.4899 | 0.48992 | 100 | 4.67 | 3 |

## E-a 1D prototype: against flow, WENO5-Z, production norm (production settings)

| y (at-rest c) | acoustic CFL | outcome | amp. ratio | linear prediction | abs R(i y_L), y_L = 0.7 y | inner its/pass | passes | capped |
|---|---|---|---|---|---|---|---|---|
| 0.35 | 0.891 | wall limit (180 s) after 13 steps | 0.99996 | 0.99996 | 1 | 52.4 | 6.15 | 12 |
| 1 | 2.55 | nonfinite at step 5 | 0.82467 | 0.99983 | 0.99995 | 93.5 | 2.2 | 4 |
| 2 | - | nonfinite at step 1 (no completed step): zero-size array to reduction operation minimum which has no identity | - | - | 0.99783 | - | - | None |
| 3.5 | 8.91 | nonfinite at step 6 | 0.20039 | 0.97613 | 0.97647 | 100 | 1.33 | 6 |
| 7 | 17.8 | nonfinite at step 3 | 1.783 | 0.85031 | 0.85046 | 100 | 2.33 | 3 |
| 18 | - | nonfinite at step 1 (no completed step): zero-size array to reduction operation minimum which has no identity | - | - | 0.48992 | - | - | None |

## E-a 1D prototype: with flow, linear weights, momentum floor

| y (at-rest c) | acoustic CFL | outcome | amp. ratio | linear prediction | abs R(i y_L), y_L = 1.3 y | inner its/pass | passes | capped |
|---|---|---|---|---|---|---|---|---|
| 0.35 | 0.891 | ok | 0.99993 | 0.99993 | 1 | 2 | 2 | 0 |
| 1 | 2.55 | ok | 0.9983 | 0.9983 | 0.9985 | 4.28 | 2 | 0 |
| 2 | 5.09 | ok | 0.97079 | 0.97079 | 0.97109 | 13.8 | 3 | 0 |
| 3.5 | 8.91 | wall limit (180 s) after 16 steps | 0.87089 | 0.87089 | 0.87106 | 28.7 | 3 | 0 |
| 7 | 17.8 | wall limit (180 s) after 5 steps | 0.62264 | 0.62264 | 0.62267 | 81.8 | 3 | 5 |
| 18 | 45.8 | wall limit (180 s) after 2 steps | 1.1659 | 0.35709 | 0.28444 | 100 | 7 | 2 |

## E-a 1D prototype: entropy spot Mach 0.3

| flux | convective CFL | acoustic CFL | outcome | inner its/pass | passes | capped | rho error | max abs(p-p0)/p0 |
|---|---|---|---|---|---|---|---|---|
| weno5z_left | 0.5 | 1.67 | ok | 90.1 | 8.05 | 20 | 2.54e-04 | 3.75e-10 |
| weno5z_left | 1 | 3.33 | nonfinite at step 9 | 93.4 | 1.67 | 8 | - | - |
| weno5z_left | 2 | 6.67 | nonfinite at step 6 | 89 | 1.5 | 5 | - | - |
| linear5_left | 0.5 | 1.67 | ok | 3.67 | 3 | 0 | 2.35e-04 | 9.00e-12 |
| linear5_left | 1 | 3.33 | ok | 18.2 | 4 | 0 | 4.82e-04 | 7.12e-11 |

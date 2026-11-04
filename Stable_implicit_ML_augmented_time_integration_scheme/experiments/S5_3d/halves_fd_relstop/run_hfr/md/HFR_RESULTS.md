# Finite-difference J·f + relative piece stop + quintic predictor (halves): full runs (spec HALVES_FD_RELSTOP v1)

Base job 27728303 (commit d65444c6). Window T − t0 = 2000·h_RK3. f-eq = ledger counts × the L40S unit prices of job 27564772; the finite-difference f calls are counted apart and priced as f. Per (case, Δt), never pooled. The full per-run tables of every arm are in md/HFA_RESULTS.md.

## Reuse and identity

Reused stored rows (byte-identical copies): {'reference': 2, 'ark3': 116, 'runs/nn2_halves__w66884ca4': 15, 'match/nn2_halves__w66884ca4': 15, 'ladders': 4, 'runs/plain_halves': 15, 'match/plain_halves': 15}.

| case | arm | rung N | verdict | errors bit-equal | worst relative error difference | differing fields |
|---|---|---|---|---|---|---|
| Kelvin-Helmholtz 64³ | (a) Picard + NN2, halves, current weights | 65 | PASS | True | 0 | 0 |
| Kelvin-Helmholtz 64³ | (c) plain Picard, halves | 65 | PASS | True | 0 | 0 |
| Taylor-Green 64³ | (a) Picard + NN2, halves, current weights | 33 | PASS | True | 0 | 0 |
| Taylor-Green 64³ | (c) plain Picard, halves | 33 | PASS | True | 0 | 0 |

## Kelvin-Helmholtz 64³

### Every arm side by side

| Δt/h_RK3 | arm | completed | error at T rel l2 / scheme | f-eq | f (ordinary / FD) | J·f exact / FD | E⁻¹ actions | Krylov | net calls | passes / step | fallback fraction (all steps / attempted steps; attempts skipped) | pieces | piece stops | predictor branches | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | (a) Picard + NN2, halves, current weights | True | 1.07e-07 / 4.99e-07 | 23687 | 1749 / 0 | 1747 / 0 | 1466 | 25931 | 978 | 73.1 | 1.00 / 1.00; 0 | 240 | {"abs": 137} | - | 178 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights | True | 4.08e-08 / 4.28e-07 | 15269 | 2059 / 2057 | 0 / 2057 | 1764 | 14191 | 1037 | 91.9 | 1.00 / 1.00; 12 | 236 | {"theta": 135} | {"quintic": 4, "rational": 1} | 102 |
| 100 | (new) Picard + NN2, halves, all changes, current weights | True | 3.98e-08 / 4.28e-07 | 15403 | 2078 / 2076 | 0 / 2076 | 1781 | 14313 | 1046 | 92.9 | 1.00 / 1.00; 12 | 238 | {"theta": 136} | {"quintic": 4, "rational": 1} | 104 |
| 100 | (c) plain Picard, halves | True | 1.34e-07 / 4.57e-07 | 23724 | 1779 / 0 | 1777 / 0 | 1498 | 26179 | 0 | 74.9 | 1.00 / 1.00; 0 | 238 | {"abs": 136} | - | 173 |
| 80 | (a) Picard + NN2, halves, current weights | True | 2.48e-07 / 6.49e-07 | 27153 | 1966 / 0 | 1964 / 0 | 1696 | 30189 | 1236 | 67 | 1.00 / 1.00; 0 | 226 | {"abs": 135} | - | 205 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights | True | 8.08e-08 / 4.42e-07 | 15264 | 2127 / 2125 | 0 / 2125 | 1832 | 13915 | 1127 | 74.8 | 1.00 / 1.00; 16 | 230 | {"floor": 35, "theta": 102} | {"quintic": 5, "rational": 1} | 102 |
| 80 | (new) Picard + NN2, halves, all changes, current weights | True | 8.87e-08 / 4.77e-07 | 15740 | 2202 / 2200 | 0 / 2200 | 1909 | 14321 | 1214 | 78.3 | 1.00 / 1.00; 16 | 228 | {"floor": 38, "theta": 98} | {"quintic": 5, "rational": 1} | 107 |
| 80 | (c) plain Picard, halves | True | 3.29e-07 / 3.77e-07 | 22169 | 1737 / 0 | 1735 / 0 | 1385 | 23810 | 0 | 52.8 | 1.00 / 1.00; 0 | 308 | {"abs": 176} | - | 162 |
| 60.61 | (a) Picard + NN2, halves, current weights | True | 9.03e-08 / 5.68e-07 | 18802 | 1383 / 0 | 1381 / 0 | 1181 | 20658 | 784 | 32.8 | 1.00 / 1.00; 0 | 180 | {"abs": 120} | - | 143 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights | True | 6.45e-08 / 5.09e-07 | 11914 | 1661 / 1659 | 0 / 1659 | 1430 | 10869 | 891 | 42.8 | 1.00 / 1.00; 22 | 180 | {"floor": 2, "theta": 118} | {"quintic": 7, "rational": 1} | 79.6 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights | True | 6.41e-08 / 5.09e-07 | 12088 | 1685 / 1683 | 0 / 1683 | 1452 | 11031 | 907 | 43.6 | 1.00 / 1.00; 22 | 182 | {"floor": 1, "theta": 120} | {"quintic": 7, "rational": 1} | 82.1 |
| 60.61 | (c) plain Picard, halves | True | 1.18e-07 / 5.25e-07 | 30991 | 2252 / 0 | 2250 / 0 | 2046 | 35222 | 0 | 61.7 | 1.00 / 1.00; 0 | 184 | {"abs": 122} | - | 226 |
| 50 | (a) Picard + NN2, halves, current weights | True | 1.95e-07 / 5.93e-07 | 20962 | 1562 / 0 | 1560 / 0 | 1318 | 22849 | 911 | 31.4 | 1.00 / 1.00; 0 | 222 | {"abs": 148} | - | 159 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights | True | 6.02e-07 / 1.55e-06 | 11787 | 1669 / 1667 | 0 / 1667 | 1405 | 10571 | 912 | 35.5 | 1.00 / 1.00; 27 | 206 | {"floor": 5, "theta": 135} | {"quintic": 9, "rational": 1} | 79.6 |
| 50 | (new) Picard + NN2, halves, all changes, current weights | True | 3.98e-08 / 4.27e-07 | 13649 | 1964 / 1962 | 0 / 1962 | 1682 | 12110 | 1059 | 42.9 | 1.00 / 1.00; 27 | 224 | {"floor": 5, "theta": 144} | {"quintic": 9, "rational": 1} | 93.3 |
| 50 | (c) plain Picard, halves | True | 8.76e-08 / 4.4e-07 | 22100 | 1667 / 0 | 1665 / 0 | 1423 | 24369 | 0 | 34.2 | 1.00 / 1.00; 0 | 222 | {"abs": 148} | - | 161 |
| 40 | (a) Picard + NN2, halves, current weights | True | 2.25e-07 / 8.43e-07 | 24951 | 1792 / 0 | 1790 / 0 | 1586 | 27940 | 1196 | 29.7 | 1.00 / 1.00; 0 | 184 | {"abs": 139} | - | 190 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights | True | 8.66e-08 / 6.77e-07 | 13144 | 1931 / 1929 | 0 / 1929 | 1663 | 11561 | 1066 | 33 | 1.00 / 1.00; 33 | 200 | {"floor": 40, "theta": 107} | {"quintic": 13, "rational": 1} | 88.9 |
| 40 | (new) Picard + NN2, halves, all changes, current weights | True | 9.76e-08 / 6.76e-07 | 13552 | 2014 / 2012 | 0 / 2012 | 1768 | 11850 | 1228 | 35.2 | 1.00 / 1.00; 30 | 178 | {"floor": 46, "theta": 90} | {"quintic": 16, "rational": 1} | 94.6 |
| 40 | (c) plain Picard, halves | True | 2.44e-07 / 3.41e-07 | 20211 | 1596 / 0 | 1594 / 0 | 1292 | 21678 | 0 | 23.4 | 1.00 / 1.00; 0 | 282 | {"abs": 188} | - | 147 |
| 30.77 | (a) Picard + NN2, halves, current weights | True | 7.28e-08 / 6.27e-07 | 16435 | 1199 / 0 | 1197 / 0 | 1063 | 18171 | 737 | 14.2 | 1.00 / 1.00; 0 | 124 | {"abs": 124} | - | 124 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights | True | 6.23e-08 / 5.85e-07 | 11085 | 1513 / 1511 | 0 / 1511 | 1316 | 10322 | 901 | 19.3 | 1.00 / 1.00; 3 | 124 | {"theta": 124} | {"quintic": 58, "rational": 1} | 75.5 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights | True | 6.3e-08 / 5.78e-07 | 11210 | 1535 / 1533 | 0 / 1533 | 1336 | 10418 | 916 | 19.6 | 1.00 / 1.00; 3 | 126 | {"theta": 125} | {"quintic": 58, "rational": 1} | 77.9 |
| 30.77 | (c) plain Picard, halves | True | 9.11e-08 / 5.14e-07 | 30128 | 2176 / 0 | 2174 / 0 | 2034 | 34513 | 0 | 29.8 | 1.00 / 1.00; 0 | 130 | {"abs": 127} | - | 218 |
| 25 | (a) Picard + NN2, halves, current weights | True | 1.24e-07 / 5.48e-07 | 19040 | 1408 / 0 | 1406 / 0 | 1236 | 20913 | 849 | 13.6 | 1.00 / 1.00; 0 | 160 | {"abs": 157} | - | 143 |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights | True | 3.88e-08 / 4.29e-07 | 12925 | 1761 / 1759 | 0 / 1759 | 1519 | 11943 | 1019 | 18.3 | 1.00 / 1.00; 0 | 154 | {"floor": 3, "theta": 151} | {"quintic": 76, "rational": 1} | 88 |
| 25 | (new) Picard + NN2, halves, all changes, current weights | True | 3.9e-08 / 4.28e-07 | 12990 | 1771 / 1769 | 0 / 1769 | 1529 | 11998 | 1029 | 18.4 | 1.00 / 1.00; 0 | 154 | {"floor": 1, "theta": 153} | {"quintic": 76, "rational": 1} | 91.6 |
| 25 | (c) plain Picard, halves | True | 9.81e-08 / 4.45e-07 | 19303 | 1449 / 0 | 1447 / 0 | 1283 | 21453 | 0 | 14.2 | 1.00 / 1.00; 0 | 154 | {"abs": 154} | - | 140 |
| 20 | (a) Picard + NN2, halves, current weights | True | 2.77e-07 / 7.74e-07 | 28893 | 2048 / 0 | 2046 / 0 | 1887 | 32218 | 1428 | 17.2 | 0.85 / 0.85; 0 | 164 | {"abs": 164} | - | 273 |
| 20 | (new) Picard + NN2, halves, all changes, retrained weights | True | 2.73e-08 / 2.8e-07 | 17213 | 2427 / 2425 | 0 / 2425 | 2143 | 15361 | 1525 | 20.8 | 0.94 / 0.94; 0 | 182 | {"floor": 51, "theta": 131} | {"quintic": 96, "rational": 1} | 142 |
| 20 | (new) Picard + NN2, halves, all changes, current weights | True | 2.36e-08 / 2.48e-07 | 17744 | 2507 / 2505 | 0 / 2505 | 2211 | 15798 | 1578 | 21.5 | 0.98 / 0.98; 0 | 190 | {"floor": 46, "theta": 144} | {"quintic": 96, "rational": 1} | 149 |
| 20 | (c) plain Picard, halves | True | 1.62e-07 / 3.1e-07 | 17049 | 1338 / 0 | 1336 / 0 | 1132 | 18442 | 0 | 9.42 | 1.00 / 1.00; 0 | 194 | {"abs": 194} | - | 176 |

### Ratios at the same Δt, and the split on identical accepted piece lists (same step index)

| Δt/h_RK3 | X ÷ Y | f-eq | error | wall | matched steps | matched f-eq ratio | matched raw f ratio | unmatched steps | unmatched f-eq ratio | unmatched raw f ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.998 | 0.8 | 1.03 | 16 | 0.983 | 0.966 | 1 | 1.23 | 1.21 |
| 80 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.22 | 0.753 | 1.26 | 4 | 1.25 | 1.19 | 18 | 1.26 | 1.14 |
| 60.61 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.607 | 0.763 | 0.631 | 28 | 0.57 | 0.578 | 2 | 0.76 | 0.724 |
| 50 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.948 | 2.23 | 0.989 | 37 | 0.945 | 0.933 | 0 | - | - |
| 40 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.23 | 0.923 | 1.29 | 10 | 1.18 | 1.14 | 37 | 1.27 | 1.13 |
| 30.77 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.545 | 0.799 | 0.567 | 59 | 0.524 | 0.529 | 3 | 0.778 | 0.708 |
| 25 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.986 | 1.27 | 1.02 | 74 | 0.953 | 0.935 | 3 | 1.71 | 1.77 |
| 20 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.69 | 1.7 | 1.55 | 82 | 1.65 | 1.53 | 15 | 2.05 | 1.62 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.645 | 0.38 | 0.571 | 15 | 0.635 | 2.47 | 2 | 0.501 | 1.98 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.562 | 0.326 | 0.497 | 2 | 0.504 | 2.03 | 20 | 0.534 | 2.2 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.634 | 0.715 | 0.558 | 30 | 0.615 | 2.45 | 0 | - | - |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.562 | 3.09 | 0.5 | 27 | 0.615 | 2.44 | 10 | 0.38 | 1.45 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.527 | 0.385 | 0.469 | 14 | 0.481 | 2.01 | 33 | 0.52 | 2.23 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.674 | 0.856 | 0.611 | 62 | 0.668 | 2.56 | 0 | - | - |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.679 | 0.312 | 0.614 | 74 | 0.702 | 2.63 | 3 | 0.344 | 1.23 |
| 20 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.596 | 0.0989 | 0.522 | 76 | 0.622 | 2.45 | 21 | 0.504 | 2.14 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.991 | 1.03 | 0.979 | 16 | 0.994 | 0.994 | 1 | 0.922 | 0.932 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.97 | 0.911 | 0.95 | 4 | 0.953 | 0.944 | 18 | 0.967 | 0.966 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.986 | 1.01 | 0.969 | 29 | 0.989 | 0.99 | 1 | 0.824 | 0.818 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.864 | 15.1 | 0.853 | 27 | 0.941 | 0.932 | 10 | 0.625 | 0.602 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.97 | 0.887 | 0.94 | 19 | 1 | 0.985 | 28 | 0.941 | 0.934 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.989 | 0.989 | 0.969 | 61 | 0.995 | 0.992 | 1 | 0.703 | 0.688 |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.995 | 0.995 | 0.961 | 77 | 0.995 | 0.994 | 0 | - | - |
| 20 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.97 | 1.16 | 0.956 | 89 | 0.986 | 0.988 | 8 | 0.799 | 0.746 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.644 | 0.304 | 0.586 | 16 | 0.613 | 2.35 | 1 | 0.652 | 2.53 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.689 | 0.245 | 0.627 | 2 | 0.759 | 2.85 | 20 | 0.659 | 2.48 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.384 | 0.545 | 0.352 | 28 | 0.35 | 1.42 | 2 | 0.484 | 1.7 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.533 | 6.87 | 0.494 | 27 | 0.572 | 2.24 | 10 | 0.374 | 1.4 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.65 | 0.356 | 0.606 | 12 | 0.734 | 2.86 | 35 | 0.604 | 2.31 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.368 | 0.684 | 0.347 | 59 | 0.352 | 1.36 | 3 | 0.469 | 1.61 |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.67 | 0.395 | 0.627 | 77 | 0.666 | 2.45 | 0 | - | - |
| 20 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 1.01 | 0.169 | 0.809 | 91 | 1.03 | 3.75 | 6 | 0.805 | 2.55 |
| 100 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.65 | 0.371 | 0.583 | 16 | 0.637 | 2.48 | 1 | 0.448 | 1.76 |
| 80 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.58 | 0.358 | 0.522 | 3 | 0.552 | 2.29 | 19 | 0.551 | 2.27 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.643 | 0.71 | 0.576 | 29 | 0.623 | 2.49 | 1 | 0.673 | 2.68 |
| 50 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.651 | 0.204 | 0.585 | 36 | 0.635 | 2.53 | 1 | 0.854 | 3.46 |
| 40 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.543 | 0.434 | 0.499 | 17 | 0.505 | 2.18 | 30 | 0.538 | 2.31 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.682 | 0.865 | 0.631 | 61 | 0.672 | 2.58 | 1 | 0.981 | 3.76 |
| 25 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.682 | 0.314 | 0.639 | 74 | 0.706 | 2.64 | 3 | 0.347 | 1.25 |
| 20 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.614 | 0.0852 | 0.545 | 82 | 0.624 | 2.45 | 15 | 0.555 | 2.48 |
| 100 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.649 | 0.297 | 0.599 | 17 | 0.622 | 2.38 | 0 | - | - |
| 80 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.71 | 0.27 | 0.66 | 3 | 0.715 | 2.72 | 19 | 0.689 | 2.6 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.39 | 0.541 | 0.363 | 27 | 0.355 | 1.44 | 3 | 0.44 | 1.66 |
| 50 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.618 | 0.455 | 0.579 | 36 | 0.602 | 2.37 | 1 | 0.706 | 2.84 |
| 40 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.671 | 0.401 | 0.645 | 9 | 0.773 | 2.98 | 38 | 0.632 | 2.47 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.372 | 0.692 | 0.358 | 59 | 0.354 | 1.37 | 3 | 0.546 | 1.92 |
| 25 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.673 | 0.397 | 0.653 | 77 | 0.67 | 2.46 | 0 | - | - |
| 20 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 1.04 | 0.145 | 0.846 | 95 | 1.05 | 3.83 | 2 | 0.783 | 2.31 |

### New arms vs the stored ARK3 runs (job 27728303; no ARK3 run started here, no interpolation)

| Δt | arm | e_arm | f-eq | verdict | ARK3 N* − 1 (error) | ARK3 N* (error, f-eq) | f-eq ratio at equal error | nearest stored meet (N, error, f-eq) | nearest stored miss (N, error) | ARK3 at equal Δt | non-monotone stored runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.03835 | (new) Picard + NN2, halves, all changes, retrained weights | 4.08e-08 | 15269 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.03068 | (new) Picard + NN2, halves, all changes, retrained weights | 8.08e-08 | 15264 | no stored ARK3 run brackets this error | - | - | - | N 252, 7.62e-08, 4848.9 | N 246, 8.14e-08 | breaks | no |
| 0.02324 | (new) Picard + NN2, halves, all changes, retrained weights | 6.45e-08 | 11914 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.01917 | (new) Picard + NN2, halves, all changes, retrained weights | 6.02e-07 | 11787 | no stored ARK3 run brackets this error | - | - | - | N 130, 5.26e-07, 2748.2 | N 100, 1.2e-06 | breaks | no |
| 0.01534 | (new) Picard + NN2, halves, all changes, retrained weights | 8.66e-08 | 13144 | no stored ARK3 run brackets this error | - | - | - | N 246, 8.14e-08, 4759.6 | N 240, 8.67e-08 | breaks | no |
| 0.0118 | (new) Picard + NN2, halves, all changes, retrained weights | 6.23e-08 | 11085 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.009586 | (new) Picard + NN2, halves, all changes, retrained weights | 3.88e-08 | 12925 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | 2.53e-06 | no |
| 0.007669 | (new) Picard + NN2, halves, all changes, retrained weights | 2.73e-08 | 17213 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | 1.2e-06 | no |
| 0.03835 | (new) Picard + NN2, halves, all changes, current weights | 3.98e-08 | 15403 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.03068 | (new) Picard + NN2, halves, all changes, current weights | 8.87e-08 | 15740 | exact (stored runs): N* = 239 meets (err 8.733e-08 <= 8.871e-08), N* - 1 = 238 misses (err 8.945e-08) | N 238 (8.95e-08) | N 239 (8.73e-08, 4624.2) | 3.4 | - | - | breaks | no |
| 0.02324 | (new) Picard + NN2, halves, all changes, current weights | 6.41e-08 | 12088 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.01917 | (new) Picard + NN2, halves, all changes, current weights | 3.98e-08 | 13649 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.01534 | (new) Picard + NN2, halves, all changes, current weights | 9.76e-08 | 13552 | exact (stored runs): N* = 232 meets (err 9.681e-08 <= 9.758e-08), N* - 1 = 231 misses (err 9.858e-08) | N 231 (9.86e-08) | N 232 (9.68e-08, 4488.8) | 3.02 | - | - | breaks | no |
| 0.0118 | (new) Picard + NN2, halves, all changes, current weights | 6.3e-08 | 11210 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | breaks | no |
| 0.009586 | (new) Picard + NN2, halves, all changes, current weights | 3.9e-08 | 12990 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | 2.53e-06 | no |
| 0.007669 | (new) Picard + NN2, halves, all changes, current weights | 2.36e-08 | 17744 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 257, 7.19e-08 | 1.2e-06 | no |

## Taylor-Green 64³

### Every arm side by side

| Δt/h_RK3 | arm | completed | error at T rel l2 / scheme | f-eq | f (ordinary / FD) | J·f exact / FD | E⁻¹ actions | Krylov | net calls | passes / step | fallback fraction (all steps / attempted steps; attempts skipped) | pieces | piece stops | predictor branches | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | (a) Picard + NN2, halves, current weights | True | 4.91e-07 / 3.93e-07 | 27792 | 2011 / 0 | 2009 / 0 | 1741 | 31382 | 1013 | 73.2 | 1.00 / 1.00; 0 | 230 | {"abs": 132} | - | 211 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights | True | 6.59e-08 / 1.07e-07 | 12855 | 1570 / 1568 | 0 / 1568 | 1408 | 13393 | 727 | 52.7 | 1.00 / 1.00; 12 | 104 | {"floor": 2, "theta": 67} | {"quintic": 4, "rational": 1} | 84.5 |
| 100 | (new) Picard + NN2, halves, all changes, current weights | True | 6.09e-08 / 9.79e-08 | 16791 | 2172 / 2170 | 0 / 2170 | 1932 | 16776 | 1136 | 83.5 | 1.00 / 1.00; 12 | 182 | {"floor": 83, "theta": 25} | {"quintic": 4, "rational": 1} | 111 |
| 100 | (c) plain Picard, halves | True | 5.67e-08 / 4.45e-08 | 31591 | 2289 / 0 | 2287 / 0 | 2013 | 36082 | 0 | 88.6 | 1.00 / 1.00; 0 | 236 | {"abs": 135} | - | 234 |
| 80 | (a) Picard + NN2, halves, current weights | True | 3.84e-07 / 3.32e-07 | 21077 | 1503 / 0 | 1501 / 0 | 1299 | 23934 | 932 | 50.7 | 1.00 / 1.00; 0 | 182 | {"abs": 113} | - | 164 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights | True | 4.36e-08 / 6.85e-08 | 9710.6 | 1242 / 1240 | 0 / 1240 | 1067 | 9665 | 677 | 41.8 | 1.00 / 1.00; 16 | 132 | {"floor": 25, "theta": 63} | {"quintic": 5, "rational": 1} | 66.1 |
| 80 | (new) Picard + NN2, halves, all changes, current weights | True | 4.33e-08 / 6.8e-08 | 11697 | 1562 / 1560 | 0 / 1560 | 1349 | 11326 | 904 | 54.6 | 1.00 / 1.00; 16 | 170 | {"floor": 64, "theta": 43} | {"quintic": 5, "rational": 1} | 78.8 |
| 80 | (c) plain Picard, halves | True | 1.95e-07 / 1.47e-07 | 25271 | 1752 / 0 | 1750 / 0 | 1598 | 29588 | 0 | 64.3 | 1.00 / 1.00; 0 | 132 | {"abs": 88} | - | 188 |
| 60.61 | (a) Picard + NN2, halves, current weights | True | 6e-07 / 4.06e-07 | 19981 | 1448 / 0 | 1446 / 0 | 1246 | 22436 | 930 | 37.1 | 1.00 / 1.00; 0 | 180 | {"abs": 120} | - | 155 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights | True | 1.08e-07 / 1.81e-07 | 10447 | 1430 / 1428 | 0 / 1428 | 1263 | 10027 | 974 | 39.3 | 1.00 / 1.00; 21 | 116 | {"floor": 36, "theta": 52} | {"quintic": 8, "rational": 1} | 72.1 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights | True | 5.81e-08 / 8.86e-08 | 10369 | 1423 / 1421 | 0 / 1421 | 1216 | 9812 | 909 | 37.8 | 1.00 / 1.00; 22 | 156 | {"floor": 11, "theta": 97} | {"quintic": 7, "rational": 1} | 70.6 |
| 60.61 | (c) plain Picard, halves | True | 1.51e-07 / 1.07e-07 | 17457 | 1295 / 0 | 1293 / 0 | 1093 | 19503 | 0 | 32 | 1.00 / 1.00; 0 | 180 | {"abs": 120} | - | 128 |
| 50 | (a) Picard + NN2, halves, current weights | True | 4.28e-07 / 3.76e-07 | 24903 | 1790 / 0 | 1788 / 0 | 1574 | 28206 | 1126 | 35.8 | 1.00 / 1.00; 0 | 196 | {"abs": 135} | - | 191 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights | True | 6.54e-08 / 1.06e-07 | 9231.4 | 1171 / 1169 | 0 / 1169 | 1035 | 9389 | 696 | 22.4 | 1.00 / 1.00; 10 | 80 | {"floor": 4, "theta": 73} | {"quintic": 26, "rational": 1} | 62.7 |
| 50 | (new) Picard + NN2, halves, all changes, current weights | True | 7.1e-08 / 1.12e-07 | 12457 | 1716 / 1714 | 0 / 1714 | 1506 | 11913 | 1067 | 35.5 | 1.00 / 1.00; 24 | 154 | {"floor": 64, "theta": 50} | {"quintic": 12, "rational": 1} | 84.9 |
| 50 | (c) plain Picard, halves | True | 1.88e-07 / 1.29e-07 | 36527 | 2614 / 0 | 2612 / 0 | 2376 | 42215 | 0 | 57 | 1.00 / 1.00; 0 | 218 | {"abs": 146} | - | 269 |
| 40 | (a) Picard + NN2, halves, current weights | True | 4.09e-07 / 3.64e-07 | 19721 | 1405 / 0 | 1403 / 0 | 1245 | 22466 | 950 | 23.4 | 1.00 / 1.00; 0 | 148 | {"abs": 121} | - | 153 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights | True | 4.37e-08 / 6.86e-08 | 8331.6 | 1035 / 1033 | 0 / 1033 | 883 | 8457 | 598 | 16.7 | 1.00 / 1.00; 1 | 94 | {"floor": 21, "theta": 73} | {"quintic": 45, "rational": 1} | 57.5 |
| 40 | (new) Picard + NN2, halves, all changes, current weights | True | 4.39e-08 / 6.89e-08 | 10153 | 1392 / 1390 | 0 / 1390 | 1206 | 9716 | 885 | 23.8 | 1.00 / 1.00; 14 | 128 | {"floor": 53, "theta": 58} | {"quintic": 32, "rational": 1} | 69.9 |
| 40 | (c) plain Picard, halves | True | 1.91e-07 / 1.44e-07 | 23307 | 1608 / 0 | 1606 / 0 | 1502 | 27445 | 0 | 28.9 | 1.00 / 1.00; 0 | 94 | {"abs": 94} | - | 172 |
| 30.77 | (a) Picard + NN2, halves, current weights | True | 7.47e-07 / 4.97e-07 | 20865 | 1466 / 0 | 1464 / 0 | 1330 | 23809 | 1057 | 19.1 | 1.00 / 1.00; 0 | 124 | {"abs": 124} | - | 161 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights | True | 2.07e-08 / 3.49e-08 | 12928 | 1704 / 1702 | 0 / 1702 | 1507 | 12443 | 1170 | 22.9 | 1.00 / 1.00; 1 | 124 | {"floor": 62, "theta": 62} | {"quintic": 60, "rational": 1} | 88.1 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights | True | 2.98e-08 / 4.45e-08 | 10457 | 1384 / 1382 | 0 / 1382 | 1185 | 10106 | 866 | 17.9 | 1.00 / 1.00; 8 | 126 | {"floor": 57, "theta": 68} | {"quintic": 53, "rational": 1} | 72.3 |
| 30.77 | (c) plain Picard, halves | True | 2.67e-07 / 1.83e-07 | 15216 | 1120 / 0 | 1118 / 0 | 984 | 17162 | 0 | 13.5 | 1.00 / 1.00; 0 | 124 | {"abs": 124} | - | 112 |
| 25 | (a) Picard + NN2, halves, current weights | True | 1.62e-07 / 2.18e-07 | 19187 | 1267 / 0 | 1265 / 0 | 1245 | 22328 | 1014 | 13.9 | 0.38 / 0.38; 0 | 58 | {"abs": 58} | - | 204 |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights | True | 1.05e-07 / 1.7e-07 | 11135 | 1392 / 1390 | 0 / 1390 | 1366 | 11069 | 1239 | 16.5 | 0.06 / 0.06; 0 | 10 | {"floor": 8, "theta": 2} | {"quintic": 76, "rational": 1} | 102 |
| 25 | (new) Picard + NN2, halves, all changes, current weights | True | 5.18e-08 / 7.16e-08 | 10960 | 1446 / 1444 | 0 / 1444 | 1237 | 10615 | 912 | 15 | 0.86 / 0.82; 15 | 132 | {"floor": 60, "theta": 72} | {"quintic": 61, "rational": 1} | 99 |
| 25 | (c) plain Picard, halves | True | 1.81e-07 / 1.23e-07 | 13819 | 1064 / 0 | 1062 / 0 | 898 | 15159 | 0 | 9.45 | 1.00 / 1.00; 0 | 154 | {"abs": 154} | - | 153 |

### Ratios at the same Δt, and the split on identical accepted piece lists (same step index)

| Δt/h_RK3 | X ÷ Y | f-eq | error | wall | matched steps | matched f-eq ratio | matched raw f ratio | unmatched steps | unmatched f-eq ratio | unmatched raw f ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.88 | 8.66 | 0.902 | 13 | 0.961 | 0.956 | 4 | 0.634 | 0.631 |
| 80 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.834 | 1.97 | 0.872 | 4 | 0.781 | 0.779 | 18 | 0.826 | 0.857 |
| 60.61 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.14 | 3.98 | 1.21 | 30 | 1.15 | 1.13 | 0 | - | - |
| 50 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.682 | 2.27 | 0.711 | 24 | 0.719 | 0.73 | 13 | 0.565 | 0.554 |
| 40 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 0.846 | 2.14 | 0.893 | 22 | 0.78 | 0.777 | 25 | 0.893 | 0.946 |
| 30.77 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.37 | 2.8 | 1.44 | 62 | 1.38 | 1.32 | 0 | - | - |
| 25 | (a) Picard + NN2, halves, current weights ÷ (c) plain Picard, halves | 1.39 | 0.894 | 1.33 | 29 | 1.8 | 1.67 | 48 | 1.15 | 0.905 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.463 | 0.134 | 0.4 | 0 | - | - | 17 | 0.366 | 1.36 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.461 | 0.113 | 0.404 | 4 | 0.474 | 1.81 | 18 | 0.418 | 1.57 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.523 | 0.181 | 0.466 | 0 | - | - | 30 | 0.505 | 1.97 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.371 | 0.153 | 0.328 | 2 | 0.273 | 1.12 | 35 | 0.334 | 1.23 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.422 | 0.107 | 0.375 | 22 | 0.448 | 1.65 | 25 | 0.379 | 1.31 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.62 | 0.0277 | 0.546 | 62 | 0.616 | 2.33 | 0 | - | - |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (a) Picard + NN2, halves, current weights | 0.58 | 0.65 | 0.501 | 49 | 0.668 | 2.71 | 28 | 0.47 | 1.68 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.766 | 1.08 | 0.761 | 1 | 0.893 | 0.873 | 16 | 0.649 | 0.619 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.83 | 1.01 | 0.839 | 13 | 0.969 | 0.951 | 9 | 0.641 | 0.604 |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 1.01 | 1.87 | 1.02 | 6 | 1.24 | 1.26 | 24 | 0.96 | 0.953 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.741 | 0.92 | 0.739 | 9 | 0.947 | 0.903 | 28 | 0.636 | 0.582 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 0.821 | 0.995 | 0.823 | 36 | 0.94 | 0.881 | 11 | 0.562 | 0.477 |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 1.24 | 0.694 | 1.22 | 61 | 1.25 | 1.25 | 1 | 0.834 | 0.788 |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (new) Picard + NN2, halves, all changes, current weights | 1.02 | 2.03 | 1.03 | 14 | 1.14 | 1.22 | 63 | 0.99 | 0.915 |
| 100 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.407 | 1.16 | 0.361 | 0 | - | - | 17 | 0.309 | 1.14 |
| 80 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.384 | 0.223 | 0.352 | 22 | 0.35 | 1.36 | 0 | - | - |
| 60.61 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.598 | 0.718 | 0.563 | 0 | - | - | 30 | 0.584 | 2.23 |
| 50 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.253 | 0.347 | 0.233 | 0 | - | - | 37 | 0.217 | 0.806 |
| 40 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.357 | 0.229 | 0.335 | 47 | 0.343 | 1.26 | 0 | - | - |
| 30.77 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.85 | 0.0774 | 0.784 | 62 | 0.85 | 3.08 | 0 | - | - |
| 25 | (new) Picard + NN2, halves, all changes, retrained weights ÷ (c) plain Picard, halves | 0.806 | 0.582 | 0.668 | 5 | 1.02 | 3.58 | 72 | 0.791 | 2.57 |
| 100 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.604 | 0.124 | 0.526 | 3 | 0.761 | 3.01 | 14 | 0.515 | 1.98 |
| 80 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.555 | 0.113 | 0.481 | 4 | 0.524 | 2.01 | 18 | 0.535 | 2.1 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.519 | 0.0968 | 0.456 | 18 | 0.555 | 2.19 | 12 | 0.42 | 1.62 |
| 50 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.5 | 0.166 | 0.444 | 6 | 0.643 | 2.61 | 31 | 0.446 | 1.78 |
| 40 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.515 | 0.107 | 0.456 | 19 | 0.457 | 1.82 | 28 | 0.534 | 2.08 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.501 | 0.0399 | 0.448 | 61 | 0.492 | 1.87 | 1 | 0.681 | 2.75 |
| 25 | (new) Picard + NN2, halves, all changes, current weights ÷ (a) Picard + NN2, halves, current weights | 0.571 | 0.321 | 0.486 | 32 | 0.404 | 1.53 | 45 | 0.734 | 3.16 |
| 100 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.532 | 1.07 | 0.474 | 3 | 0.91 | 3.5 | 14 | 0.411 | 1.58 |
| 80 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.463 | 0.222 | 0.419 | 13 | 0.366 | 1.45 | 9 | 0.536 | 2.21 |
| 60.61 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.594 | 0.385 | 0.551 | 18 | 0.631 | 2.44 | 12 | 0.497 | 1.86 |
| 50 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.341 | 0.377 | 0.316 | 9 | 0.316 | 1.33 | 28 | 0.311 | 1.23 |
| 40 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.436 | 0.23 | 0.407 | 36 | 0.367 | 1.43 | 11 | 0.605 | 2.64 |
| 30.77 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.687 | 0.111 | 0.644 | 61 | 0.679 | 2.46 | 1 | 1.01 | 3.88 |
| 25 | (new) Picard + NN2, halves, all changes, current weights ÷ (c) plain Picard, halves | 0.793 | 0.287 | 0.648 | 66 | 0.8 | 2.82 | 11 | 0.749 | 2.26 |

### New arms vs the stored ARK3 runs (job 27728303; no ARK3 run started here, no interpolation)

| Δt | arm | e_arm | f-eq | verdict | ARK3 N* − 1 (error) | ARK3 N* (error, f-eq) | f-eq ratio at equal error | nearest stored meet (N, error, f-eq) | nearest stored miss (N, error) | ARK3 at equal Δt | non-monotone stored runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0408 | (new) Picard + NN2, halves, all changes, retrained weights | 6.59e-08 | 12855 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.03264 | (new) Picard + NN2, halves, all changes, retrained weights | 4.36e-08 | 9710.6 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | breaks | no |
| 0.02473 | (new) Picard + NN2, halves, all changes, retrained weights | 1.08e-07 | 10447 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.0204 | (new) Picard + NN2, halves, all changes, retrained weights | 6.54e-08 | 9231.4 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.01632 | (new) Picard + NN2, halves, all changes, retrained weights | 4.37e-08 | 8331.6 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | breaks | no |
| 0.01255 | (new) Picard + NN2, halves, all changes, retrained weights | 2.07e-08 | 12928 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | 2.4e-06 | no |
| 0.0102 | (new) Picard + NN2, halves, all changes, retrained weights | 1.05e-07 | 11135 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | 1.23e-06 | no |
| 0.0408 | (new) Picard + NN2, halves, all changes, current weights | 6.09e-08 | 16791 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.03264 | (new) Picard + NN2, halves, all changes, current weights | 4.33e-08 | 11697 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | breaks | no |
| 0.02473 | (new) Picard + NN2, halves, all changes, current weights | 5.81e-08 | 10369 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.0204 | (new) Picard + NN2, halves, all changes, current weights | 7.1e-08 | 12457 | no stored ARK3 run brackets this error | - | - | - | N 220, 5.76e-08, 4255.1 | N 164, 1.41e-07 | breaks | no |
| 0.01632 | (new) Picard + NN2, halves, all changes, current weights | 4.39e-08 | 10153 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | breaks | no |
| 0.01255 | (new) Picard + NN2, halves, all changes, current weights | 2.98e-08 | 10457 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | 2.4e-06 | no |
| 0.0102 | (new) Picard + NN2, halves, all changes, current weights | 5.18e-08 | 10960 | no stored ARK3 run brackets this error | - | - | - | N None, -, - | N 224, 5.48e-08 | 1.23e-06 | no |

Raw csv: csv/hfr_side_by_side.csv, csv/hfr_pairs_same_dt.csv, csv/hfr_ark3_stored.csv (+ the hfa csv files).

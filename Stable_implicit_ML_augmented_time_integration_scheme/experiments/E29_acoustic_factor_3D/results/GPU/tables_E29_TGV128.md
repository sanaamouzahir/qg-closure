# E29 GPU ladder: E29_TGV128 (window K = 1200 h_RK3, acoustic CFL of h_RK3 = 0.0178)

Error = production norm at the window end vs RK3 at h_RK3/4 (own reference). f = raw f-calls, wall = s.

| M | CFL | arm | status | steps | error | f start / steps / total | wall start / steps / total | passes | inner | caps | clauses | partition / node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.18 | base | ok | 119/119 | 1.08e-09 | 33 / 2824 / 2857 | 2 / 336 / 338 | 340 | 953 | 0 | {'E1': 24, 'S0_rel1e-6': 95} | mit_normal_gpu / node3511 |
| 20 | 0.36 | base | ok | 59/59 | 1.13e-09 | 63 / 1882 / 1945 | 3 / 248 / 252 | 177 | 705 | 0 | {'E1': 9, 'S0_rel1e-6': 50} | mit_normal_gpu / node3511 |
| 40 | 0.71 | base | ok | 29/29 | 2.7e-08 | 123 / 1582 / 1705 | 7 / 241 / 247 | 110 | 652 | 0 | {'E1': 7, 'S0_rel1e-6': 22} | mit_normal_gpu / node4205 |
| 80 | 1.42 | ac | ok | 14/14 | 2.04e-07 | 243 / 1060 / 1303 | 13 / 354 / 367 | 28 | 488 | 0 | {'E1': 14} | mit_normal_gpu / node4205 |
| 80 | 1.42 | ack1 | ok | 14/14 | 2.04e-07 | 243 / 1812 / 2055 | 13 / 359 / 372 | 28 | 864 | 0 | {'E1': 14} | mit_normal_gpu / node4205 |
| 80 | 1.42 | base | ok | 14/14 | 2.02e-07 | 243 / 1400 / 1643 | 13 / 264 / 277 | 35 | 651 | 0 | {'E1': 14} | mit_normal_gpu / node4205 |

## Comparators on the same window

| method | error at K | raw f | wall s |
|---|---|---|---|
| RK3 at h_RK3 | 3.34e-12 | 3600 | 191 |

## Cost at target error (cheapest run with window-end error <= target; f / wall s)

| target | RK3 at h | split | base (start incl.) | base (steps only) | ac k=2 (incl.) | ac k=2 (steps) | ack1 (incl.) | ack1 (steps) |
|---|---|---|---|---|---|---|---|---|
| 1e-11 | 3600 / 191 (M ) | - | - | - | - | - | - | - |
| 1e-10 | 3600 / 191 (M ) | - | - | - | - | - | - | - |
| 1e-09 | 3600 / 191 (M ) | - | - | - | - | - | - | - |
| 1e-08 | 3600 / 191 (M ) | - | 1945 / 252 (M 20) | 1882 / 248 (M 20) | - | - | - | - |
| 1e-07 | 3600 / 191 (M ) | - | 1705 / 247 (M 40) | 1582 / 241 (M 40) | - | - | - | - |
| 1e-06 | 3600 / 191 (M ) | - | 1643 / 277 (M 80) | 1400 / 264 (M 80) | 1303 / 367 (M 80) | 1060 / 354 (M 80) | 2055 / 372 (M 80) | 1812 / 359 (M 80) |
| 1e-05 | 3600 / 191 (M ) | - | 1643 / 277 (M 80) | 1400 / 264 (M 80) | 1303 / 367 (M 80) | 1060 / 354 (M 80) | 2055 / 372 (M 80) | 1812 / 359 (M 80) |
| 1e-04 | 3600 / 191 (M ) | - | 1643 / 277 (M 80) | 1400 / 264 (M 80) | 1303 / 367 (M 80) | 1060 / 354 (M 80) | 2055 / 372 (M 80) | 1812 / 359 (M 80) |

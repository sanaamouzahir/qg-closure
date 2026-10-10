# E29 GPU ladder: E29_TGV128L (window K = 2400 h_RK3, acoustic CFL of h_RK3 = 0.0178)

Error = production norm at the window end vs RK3 at h_RK3/4 (own reference). f = raw f-calls, wall = s.

| M | CFL | arm | status | steps | error | f start / steps / total | wall start / steps / total | passes | inner | caps | clauses | partition / node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Comparators on the same window

| method | error at K | raw f | wall s |
|---|---|---|---|
| RK3 at h_RK3 | 3.07e-12 | 7200 | 383 |

## Cost at target error (cheapest run with window-end error <= target; f / wall s)

| target | RK3 at h | split | base (start incl.) | base (steps only) | ac k=2 (incl.) | ac k=2 (steps) | ack1 (incl.) | ack1 (steps) |
|---|---|---|---|---|---|---|---|---|
| 1e-11 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-10 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-09 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-08 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-07 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-06 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-05 | 7200 / 383 (M ) | - | - | - | - | - | - | - |
| 1e-04 | 7200 / 383 (M ) | - | - | - | - | - | - | - |

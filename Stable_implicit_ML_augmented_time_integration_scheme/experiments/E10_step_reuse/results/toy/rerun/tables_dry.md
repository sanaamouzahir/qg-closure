# E10 rerun with the best reuse combination (None) -- tables

Best = the fewest t_f per step among the combinations passing the error-relative check (user ruling 2026-10-06) at every step of both weak-heater cells.  Slope = FD (c = 1e-7).  Error = accumulated global error vs the RK3 march at h_RK3 from the same start state (scheme norm, scales of u_n); step 1 = the one-step error from the same state.

### weak heater 128^3, M = 10, 50 steps (RK3 = 30 t_f per step)

plain: E8H|Q1a_128|x10|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_128|x10|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 128^3, M = 20, 50 steps (RK3 = 60 t_f per step)

plain: E8H|Q1a_128|x20|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_128|x20|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 128^3, M = 30, 50 steps (RK3 = 90 t_f per step)

plain: E8H|Q1a_128|x30|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_128|x30|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 128^3, M = 40, 50 steps (RK3 = 120 t_f per step)

plain: E8H|Q1a_128|x40|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_128|x40|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 128^3, M = 20, 200 steps (RK3 = 60 t_f per step)

plain: E8L|Q1a_128|x20|new-S0|n200 (NOT FOUND); rerun: E10R|Q1a_128|x20|best-UNSET|n200

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| err step 200 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 200 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### strong heater 128^3, M = 10, 50 steps (RK3 = 30 t_f per step)

plain: E8H|H1_128|x10|new-S0|n50 (NOT FOUND); rerun: E10R|H1_128|x10|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### strong heater 128^3, M = 20, 50 steps (RK3 = 60 t_f per step)

plain: E8H|H1_128|x20|new-S0|n50 (NOT FOUND); rerun: E10R|H1_128|x20|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### strong heater 128^3, M = 30, 50 steps (RK3 = 90 t_f per step)

plain: E8H|H1_128|x30|new-S0|n50 (NOT FOUND); rerun: E10R|H1_128|x30|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### strong heater 128^3, M = 90, 50 steps (RK3 = 270 t_f per step)

plain: E8N|H1_128|x90|new-S0|n50 (NOT FOUND); rerun: E10R|H1_128|x90|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 64^3, M = 20, 50 steps (RK3 = 60 t_f per step)

plain: E8H|Q1a_64|x20|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_64|x20|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### weak heater 64^3, M = 30, 50 steps (RK3 = 90 t_f per step)

plain: E8H|Q1a_64|x30|new-S0|n50 (NOT FOUND); rerun: E10R|Q1a_64|x30|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 64^3, M = 1, 50 steps (RK3 = 3 t_f per step)

plain: E8T|TGVr_64|x1|new-S0|n50 (NOT FOUND); rerun: E10R|TGVr_64|x1|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 64^3, M = 1.5, 50 steps (RK3 = 4.5 t_f per step)

plain: E8T|TGVr_64|x1p5|new-S0|n50 (NOT FOUND); rerun: E10R|TGVr_64|x1p5|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 64^3, M = 2, 50 steps (RK3 = 6 t_f per step)

plain: E8T|TGVr_64|x2|new-S0|n50 (NOT FOUND); rerun: E10R|TGVr_64|x2|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 64^3, M = 3, 10 steps (RK3 = 9 t_f per step)

plain: E8T|TGVr_64|x3|new-S0|n10 (NOT FOUND); rerun: E10R|TGVr_64|x3|best-UNSET|n10

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 10 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 128^3, M = 1, 20 steps (RK3 = 3 t_f per step)

plain: E8T|TGVr_128|x1|new-S0|n20 (NOT FOUND); rerun: E10R|TGVr_128|x1|best-UNSET|n20

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 20 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 128^3, M = 2, 20 steps (RK3 = 6 t_f per step)

plain: E8T|TGVr_128|x2|new-S0|n20 (NOT FOUND); rerun: E10R|TGVr_128|x2|best-UNSET|n20

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 20 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### shocked blast 64^3, M = 0.5, 50 steps (RK3 = 1.5 t_f per step)

plain: E8B|B2_64|x0p5|new-S0|n50 (NOT FOUND); rerun: E10R|B2_64|x0p5|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### shocked blast 64^3, M = 1, 50 steps (RK3 = 3 t_f per step)

plain: E8B|B2_64|x1|new-S0|n50 (NOT FOUND); rerun: E10R|B2_64|x1|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### shocked blast 128^3, M = 1, 10 steps (RK3 = 3 t_f per step)

plain: E8B|B2_128|x1|new-S0|n10 (NOT FOUND); rerun: E10R|B2_128|x1|best-UNSET|n10

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 10 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 128^3, M = 20, 200 steps (RK3 = 60 t_f per step)

plain: E8E|TGVr_128|x20|new-S0|n200 (NOT FOUND); rerun: E10R|TGVr_128|x20|best-UNSET|n200

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| err step 200 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 200 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| E4(p) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) scheme growth per step (late) | - | - |
| E4(p) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) RK3 ref growth per step (late) | - | - |
| E4(rho) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) scheme growth per step (late) | - | - |
| E4(rho) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) RK3 ref growth per step (late) | - | - |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 128^3, M = 30, 200 steps (RK3 = 90 t_f per step)

plain: E8E|TGVr_128|x30|new-S0|n200 (NOT FOUND); rerun: E10R|TGVr_128|x30|best-UNSET|n200

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| err step 200 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 200 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| E4(p) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) scheme growth per step (late) | - | - |
| E4(p) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) RK3 ref growth per step (late) | - | - |
| E4(rho) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) scheme growth per step (late) | - | - |
| E4(rho) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) RK3 ref growth per step (late) | - | - |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Taylor-Green 64^3, M = 10, 200 steps (RK3 = 30 t_f per step)

plain: E8E|TGVr_64|x10|new-S0|n200 (NOT FOUND); rerun: E10R|TGVr_64|x10|best-UNSET|n200

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| err step 200 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 200 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| E4(p) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) scheme growth per step (late) | - | - |
| E4(p) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(p) RK3 ref growth per step (late) | - | - |
| E4(rho) scheme at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) scheme growth per step (late) | - | - |
| E4(rho) RK3 ref at steps [1, 10, 20, 25, 50, 200] | - / - / - / - / - / - | - / - / - / - / - / - |
| E4(rho) RK3 ref growth per step (late) | - | - |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### shocked blast 64^3, M = 5, 50 steps (RK3 = 15 t_f per step)

plain: E8E|B2_64|x5|new-S0|n50 (NOT FOUND); rerun: E10R|B2_64|x5|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| E4(p) scheme at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(p) scheme growth per step (late) | - | - |
| E4(p) RK3 ref at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(p) RK3 ref growth per step (late) | - | - |
| E4(rho) scheme at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(rho) scheme growth per step (late) | - | - |
| E4(rho) RK3 ref at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(rho) RK3 ref growth per step (late) | - | - |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### shocked blast 128^3, M = 10, 50 steps (RK3 = 30 t_f per step)

plain: E8E|B2_128|x10|new-S0|n50 (NOT FOUND); rerun: E10R|B2_128|x10|best-UNSET|n50

| quantity | plain (E8 entry) | rerun (best reuse) |
|---|---|---|
| run status | None | None |
| finite/total/conv/capped/stalled | - | - |
| mean passes; mean/max inner its | - | - |
| late ratio (last 10) | - | - |
| mean |u^P - u_{n+1}| | - | - |
| predictor GMRES its (mean) | - | - |
| predictor cost [t_f] | - | - |
| cost per step [t_f counted] | - | - |
| wall per step [t_f] | - | - |
| err step 1 | - | - |
| err step 10 | - | - |
| err step 20 | - | - |
| err step 25 | - | - |
| err step 50 | - | - |
| min rho (u_{n+1}) | - | - |
| min p (u_{n+1}) | - | - |
| min T (u_{n+1}) | - | - |
| first non-finite (plain) | none | |
| first non-finite (rerun) | none | |
| f per step (mean) | - | - |
| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), 2 per A v (derived) | - / - / - / - / - |
| t_f per step (wall, mean) | - | - |
| plain step-1 error (shadow, same state) | - | |
| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | - (-) |
| error-relative check at the final step 50 (same state) | | - (not reached) |
| passes rise > 1 vs plain | | no |
| E4(p) scheme at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(p) scheme growth per step (late) | - | - |
| E4(p) RK3 ref at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(p) RK3 ref growth per step (late) | - | - |
| E4(rho) scheme at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(rho) scheme growth per step (late) | - | - |
| E4(rho) RK3 ref at steps [1, 10, 20, 25, 50] | - / - / - / - / - | - / - / - / - / - |
| E4(rho) RK3 ref growth per step (late) | - | - |
| predictor [t_f] | - | - |
| residuals [t_f] | - | - |
| chord products A v [t_f] | - | - |
| preconditioner CG [t_f] | - | - |
| inner phase total [t_f] | - | - |
| M build [t_f] | - | - |

### Order test: weak heater 128^3, kappa_0/100, M = 1, 2, 4, 8, end time t0 + 64 h

plain: E8G|order|Q1a_128|kappa_over_100 (NOT FOUND); rerun: E10R|order|Q1a_128|kappa_over_100|best-UNSET

| solve | M | plain err at t0+64h | rerun err | plain mean passes | rerun mean passes | plain capped | rerun capped |
|---|---|---|---|---|---|---|---|
| T9 | 1 | - | - | - | - | None | None |
| T9 | 2 | - | - | - | - | None | None |
| T9 | 4 | - | - | - | - | None | None |
| T9 | 8 | - | - | - | - | None | None |
| T9 slopes | | [] | [] | | | | |
| S0 | 1 | - | - | - | - | None | None |
| S0 | 2 | - | - | - | - | None | None |
| S0 | 4 | - | - | - | - | None | None |
| S0 | 8 | - | - | - | - | None | None |
| S0 slopes | | [] | [] | | | | |

## Cells where passes rose by more than 1 against the plain run

none


# HERM 1-D best runs against every comparator, at exact equal error

Source: the 52 case json files and the 412 equal-error search files of run `run_2026-11-03_2217_rules_g7_20261024_halves` (mseas job 1904765), in `hermes_1d_rerun_fetch/`. Read only; nothing re-simulated. HERM = plain Picard, no network.

**Conventions.**
- M = number of grid points. Every row is one (case, M); nothing is pooled.
- Cost in f-eq, start excluded. The start is its own column; the with-start ratio = (HERM cost + start) / (comparator cost + its start) at N*.
- Equal error = exact integer search: N* meets the HERM error, N* − 1 misses (or is unstable). Nothing interpolated. Ladder-floor and not-reached searches give no exact pair (shown —).
- Ratio = HERM cost / comparator cost at N*. Below 1 = HERM cheaper. L2 norm unless stated.
- Fair rungs: status ok AND start share < 25 % of the steps. Flagged rungs (start ≥ 25 %) appear only in the last column of Table A.
- Strongest competitor at a rung = the comparator with the lowest cost at equal error there (the highest ratio). Table A reports, per (case, M), the fair rung that does best against its own strongest competitor.
- Comparator limited by: stability (N*−1 unstable); stability (N* < 2× explicit limit) for explicit RK3 with N* below twice its smallest stable step count; accuracy otherwise.

## Table A. Best L2 cost ratio HERM / comparator per (case, M), fair rungs

Each comparator cell = the lowest ratio over the fair HERM rungs. **LOSS** = even the best ratio is > 1.

| case | M | ARK3 | ARK3-NI | SDIRK3 | SSPRK3 | ETDRK4 | EXPRB43 | ROS3P | BDF4 | strongest competitor (fair rungs): HERM Nt, competitor, ratio | strongest competitor, flagged rungs allowed: HERM Nt, competitor, ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | 0.247 | 0.084 | 0.0438 | 0.709 | 0.0996 | 0.212 | 0.0546 | 0.217 | Nt 128, SSPRK3, 0.709 | Nt 128, SSPRK3, 0.709 |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | 0.277 | 0.0849 | 0.0501 | **LOSS 1.19** | 0.118 | 0.228 | 0.0667 | 0.249 | Nt 128, SSPRK3, **LOSS 1.19** | Nt 128, SSPRK3, **LOSS 1.19** |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | **LOSS 1.42** | 0.435 | 0.161 | **LOSS 1.88** | 0.188 | 0.26 | 0.244 | 0.431 | Nt 48, ARK3, **LOSS 2.06** | Nt 48, ARK3, **LOSS 2.06** |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | **LOSS 1.97** | 0.605 | 0.213 | **LOSS 8.31** | 0.287 | 0.42 | 0.301 | 0.525 | Nt 64, SSPRK3, **LOSS 8.31** | Nt 64, SSPRK3, **LOSS 8.31** |
| Burgers with bistable reaction, two fronts | 256 | 0.522 | 0.144 | 0.0702 | **LOSS 1.38** | 0.14 | 0.156 | 0.145 | 0.345 | Nt 192, SSPRK3, **LOSS 1.38** | Nt 192, SSPRK3, **LOSS 1.38** |
| Burgers with bistable reaction, two fronts | 1024 | 0.582 | 0.153 | 0.0901 | 0.378 | 0.188 | 0.175 | 0.179 | 0.429 | Nt 192, ARK3, 0.582 | Nt 192, ARK3, 0.582 |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | 0.718 | 0.225 | 0.111 | 0.375 | 0.196 | 0.215 | 0.195 | 0.485 | Nt 128, ARK3, 0.718 | Nt 128, ARK3, 0.718 |
| Cubic-flux transport | 256 | 0.287 | 0.0973 | 0.0441 | 0.824 | 0.14 | 0.321 | 0.064 | 0.201 | Nt 32, SSPRK3, 0.824 | Nt 32, SSPRK3, 0.824 |
| Cubic-flux transport | 1024 | 0.329 | 0.101 | 0.0549 | 0.469 | 0.167 | 0.306 | 0.0789 | 0.231 | Nt 32, SSPRK3, 0.617 | Nt 32, SSPRK3, 0.617 |
| Fisher-KPP reaction-diffusion front | 256 | 0.457 | 0.132 | 0.0593 | **LOSS 1.44** | 0.0839 | 0.163 | 0.0789 | 0.282 | Nt 128, SSPRK3, **LOSS 1.44** | Nt 128, SSPRK3, **LOSS 1.44** |
| Fisher-KPP reaction-diffusion front | 1024 | 0.509 | 0.14 | 0.0736 | 0.553 | 0.124 | 0.215 | 0.093 | 0.352 | Nt 32, ARK3, **LOSS 1.23** | Nt 32, ARK3, **LOSS 1.23** |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 0.0852 | 0.0231 | 0.031 | 0.0654 | 0.036 | 0.0533 | 0.0552 | 0.165 | Nt 64, SSPRK3, 0.247 | Nt 64, SSPRK3, 0.247 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 0.0885 | 0.0234 | 0.0316 | 0.0186 | 0.0453 | 0.0652 | 0.0564 | 0.171 | Nt 128, BDF4, 0.2 | Nt 4 (flag), ROS3P, 0.169 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 0.088 | 0.0229 | 0.0347 | 0.00526 | 0.0588 | 0.0674 | 0.0586 | 0.182 | Nt 256, BDF4, 0.182 | Nt 4 (flag), ROS3P, 0.178 |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 0.0592 | 0.0154 | 0.0246 | 0.00147 | 0.0798 | 0.0571 | 0.0412 | 0.136 | Nt 256, BDF4, 0.136 | Nt 256, BDF4, 0.136 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 0.0852 | 0.0233 | 0.0302 | 0.0416 | 0.0306 | 0.0513 | 0.0523 | 0.166 | Nt 128, SSPRK3, 0.282 | Nt 4 (flag), ROS3P, 0.198 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 0.0921 | 0.0245 | 0.0322 | 0.0118 | 0.0387 | 0.0612 | 0.0553 | 0.176 | Nt 256, BDF4, 0.176 | Nt 256, BDF4, 0.176 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 0.0875 | 0.0231 | 0.0343 | 0.00335 | 0.0501 | 0.0667 | 0.0555 | 0.183 | Nt 256, BDF4, 0.183 | Nt 256, BDF4, 0.183 |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | 0.109 | 0.0295 | 0.047 | — | 0.0726 | 0.099 | 0.073 | 0.225 | Nt 256, BDF4, 0.225 | Nt 4 (flag), ROS3P, 0.212 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 0.177 | 0.0473 | 0.0799 | 0.00627 | 0.0176 | 0.0333 | 0.0906 | 0.219 | Nt 256, BDF4, 0.351 | Nt 4 (flag), ROS3P, 0.198 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 0.175 | 0.0494 | 0.0858 | 0.0018 | 0.022 | 0.0405 | 0.0928 | 0.247 | Nt 256, BDF4, 0.369 | Nt 4 (flag), ROS3P, 0.2 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 0.083 | 0.051 | 0.0968 | — | 0.0282 | 0.0499 | 0.0999 | 0.302 | Nt 64, BDF4, 0.361 | Nt 4 (flag), ROS3P, 0.21 |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | 0.0402 | 0.0529 | 0.104 | — | 0.041 | 0.0709 | 0.104 | 0.338 | Nt 64, BDF4, 0.388 | Nt 4 (flag), ROS3P, 0.212 |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | 0.212 | 0.0543 | 0.0806 | 0.162 | 0.0347 | 0.0395 | 0.127 | 0.17 | Nt 16, ARK3, 0.358 | Nt 4 (flag), ARK3, 0.208 |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | 0.22 | 0.0555 | 0.077 | 0.0383 | 0.0456 | 0.0512 | 0.125 | 0.167 | Nt 128, SSPRK3, 0.306 | Nt 4 (flag), ARK3, 0.215 |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 0.227 | 0.0564 | 0.0875 | 0.00962 | 0.0598 | 0.0672 | 0.134 | 0.188 | Nt 256, BDF4, 0.265 | Nt 4 (flag), ROS3P, 0.117 |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 0.225 | 0.0548 | 0.085 | 0.00227 | 0.0871 | 0.103 | 0.128 | 0.187 | Nt 256, BDF4, 0.258 | Nt 4 (flag), ROS3P, 0.115 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 0.142 | 0.0479 | 0.0284 | 0.41 | 0.269 | 0.029 | 0.0347 | 0.119 | Nt 256, SSPRK3, 0.41 | Nt 256, SSPRK3, 0.41 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 0.147 | 0.0456 | 0.0302 | 0.471 | 0.312 | 0.0159 | 0.0365 | 0.115 | Nt 256, SSPRK3, 0.471 | Nt 256, SSPRK3, 0.471 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 0.145 | 0.0424 | 0.0341 | 0.52 | 0.331 | — | 0.0425 | 0.133 | Nt 256, SSPRK3, 0.52 | Nt 256, SSPRK3, 0.52 |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 0.157 | 0.0422 | 0.0329 | 0.162 | 0.36 | — | 0.0416 | 0.12 | Nt 128, ETDRK4, 0.415 | Nt 128, ETDRK4, 0.415 |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | 0.143 | 0.0481 | 0.0284 | 0.411 | 0.265 | 0.029 | 0.0347 | 0.119 | Nt 256, SSPRK3, 0.411 | Nt 256, SSPRK3, 0.411 |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 0.147 | 0.0459 | 0.0302 | 0.472 | 0.306 | 0.0159 | 0.0365 | 0.115 | Nt 256, SSPRK3, 0.472 | Nt 256, SSPRK3, 0.472 |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 0.146 | 0.0427 | 0.0341 | 0.383 | 0.326 | — | 0.0425 | 0.133 | Nt 64, SSPRK3, 0.475 | Nt 64, SSPRK3, 0.475 |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 0.158 | 0.0424 | 0.0329 | 0.112 | 0.353 | — | 0.0416 | 0.12 | Nt 128, ETDRK4, 0.408 | Nt 128, ETDRK4, 0.408 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | 0.238 | 0.0875 | 0.0303 | 0.411 | 0.133 | 0.302 | 0.0443 | 0.171 | Nt 64, SSPRK3, 0.527 | Nt 64, SSPRK3, 0.527 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 0.242 | 0.0853 | 0.0318 | 0.115 | 0.125 | 0.258 | 0.0469 | 0.166 | Nt 64, EXPRB43, 0.258 | Nt 64, EXPRB43, 0.258 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 0.25 | 0.0818 | 0.0386 | 0.0369 | 0.146 | 0.271 | 0.0552 | 0.195 | Nt 64, EXPRB43, 0.271 | Nt 64, EXPRB43, 0.271 |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 0.287 | 0.09 | 0.0429 | 0.0109 | 0.195 | 0.363 | 0.0597 | 0.228 | Nt 64, EXPRB43, 0.363 | Nt 64, EXPRB43, 0.363 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | 0.146 | 0.053 | 0.0348 | 0.201 | 0.0746 | 0.128 | 0.0524 | 0.175 | Nt 128, SSPRK3, 0.257 | Nt 128, SSPRK3, 0.257 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 0.151 | 0.0524 | 0.0365 | 0.063 | 0.0682 | 0.101 | 0.0565 | 0.185 | Nt 128, BDF4, 0.185 | Nt 128, BDF4, 0.185 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 0.152 | 0.0492 | 0.0423 | 0.0195 | 0.0776 | 0.104 | 0.0652 | 0.217 | Nt 128, BDF4, 0.217 | Nt 128, BDF4, 0.217 |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 0.162 | 0.0503 | 0.0426 | 0.00647 | 0.101 | 0.129 | 0.0654 | 0.215 | Nt 128, BDF4, 0.215 | Nt 128, BDF4, 0.215 |
| Viscous Burgers, decaying sine wave | 256 | 0.217 | 0.0729 | 0.0341 | 0.482 | 0.0915 | 0.189 | 0.0447 | 0.0118 | Nt 512, SSPRK3, 0.482 | Nt 512, SSPRK3, 0.482 |
| Viscous Burgers, decaying sine wave | 512 | 0.225 | 0.0716 | 0.0357 | 0.515 | 0.111 | 0.202 | 0.0481 | 0.0409 | Nt 512, SSPRK3, 0.53 | Nt 512, SSPRK3, 0.53 |
| Viscous Burgers, decaying sine wave | 1024 | 0.24 | 0.0726 | 0.0362 | 0.17 | 0.14 | 0.219 | 0.0483 | 0.139 | Nt 128, ARK3, 0.357 | Nt 128, ARK3, 0.357 |
| Viscous Burgers, decaying sine wave | 2048 | 0.248 | 0.0719 | 0.0403 | 0.0514 | 0.18 | 0.225 | 0.0521 | 0.0484 | Nt 512, ARK3, 0.248 | Nt 512, ARK3, 0.248 |
| Viscous Burgers, steep shock | 512 | 0.48 | 0.153 | 0.0829 | 0.681 | 0.117 | 0.212 | 0.13 | 0.41 | Nt 48, SSPRK3, 0.747 | Nt 48, SSPRK3, 0.747 |
| Viscous Burgers, steep shock | 1024 | 0.514 | 0.155 | 0.0851 | 0.212 | 0.145 | 0.237 | 0.131 | 0.415 | Nt 64, ARK3, 0.514 | Nt 64, ARK3, 0.514 |
| Zeldovich combustion front | 256 | 0.118 | 0.0333 | 0.0381 | 0.641 | 0.0735 | 0.125 | 0.0466 | 0.218 | Nt 128, SSPRK3, 0.641 | Nt 128, SSPRK3, 0.641 |
| Zeldovich combustion front | 1024 | 0.127 | 0.0349 | 0.0492 | 0.733 | 0.0954 | 0.14 | 0.0566 | 0.265 | Nt 16, ARK3, 0.886 | Nt 16, ARK3, 0.886 |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | 0.511 | 0.144 | 0.0912 | **LOSS 2.5** | 0.102 | 0.169 | 0.142 | 0.346 | Nt 48, SSPRK3, **LOSS 2.5** | Nt 48, SSPRK3, **LOSS 2.5** |

Cells marked — (no exact pair at any fair rung):
- Heated rod (nonlinear conduction with switched-on source), n = 1, M = 2048, SSPRK3: its ladder hit the step-count cap before reaching the HERM error (explicit RK3 stable from N = 245588, but not accurate enough by the cap).
- Heated rod (nonlinear conduction with switched-on source), n = 3, M = 1024, SSPRK3: its ladder hit the step-count cap before reaching the HERM error (explicit RK3 unstable up to its cap N = 262 144).
- Heated rod (nonlinear conduction with switched-on source), n = 3, M = 2048, SSPRK3: its ladder hit the step-count cap before reaching the HERM error (explicit RK3 unstable up to its cap N = 262 144).
- Low-Mach heated gas (temperature equation), n = 0.7, M = 1024, EXPRB43: this comparator was not run for this case (no runs, no search file).
- Low-Mach heated gas (temperature equation), n = 0.7, M = 2048, EXPRB43: this comparator was not run for this case (no runs, no search file).
- Low-Mach heated gas (temperature equation), n = 1, M = 1024, EXPRB43: this comparator was not run for this case (no runs, no search file).
- Low-Mach heated gas (temperature equation), n = 1, M = 2048, EXPRB43: this comparator was not run for this case (no runs, no search file).

**Losses against the strongest competitor (fair rungs): 7 of 52 cells.**

- Buckley-Leverett two-phase flow, T = 0.25, M = 1024: best fair rung Nt 128, strongest competitor SSPRK3, ratio 1.19 (with start 1.24), limited by accuracy.
- Buckley-Leverett two-phase flow, longer window T = 0.5, M = 1024: best fair rung Nt 48, strongest competitor ARK3, ratio 2.06 (with start 2.09), limited by accuracy.
- Buckley-Leverett, low diffusion, sharp fronts, M = 1024: best fair rung Nt 64, strongest competitor SSPRK3, ratio 8.31 (with start 8.43), limited by stability (N* < 2× explicit limit).
- Burgers with bistable reaction, two fronts, M = 256: best fair rung Nt 192, strongest competitor SSPRK3, ratio 1.38 (with start 1.4), limited by accuracy.
- Fisher-KPP reaction-diffusion front, M = 256: best fair rung Nt 128, strongest competitor SSPRK3, ratio 1.44 (with start 1.49), limited by accuracy.
- Fisher-KPP reaction-diffusion front, M = 1024: best fair rung Nt 32, strongest competitor ARK3, ratio 1.23 (with start 1.33), limited by accuracy.
- Zeldovich combustion front, stiff reaction r = 40, M = 256: best fair rung Nt 48, strongest competitor SSPRK3, ratio 2.5 (with start 2.68), limited by accuracy.

With flagged rungs allowed: 7 loss cells: Buckley-Leverett two-phase flow, T = 0.25, M = 1024; Buckley-Leverett two-phase flow, longer window T = 0.5, M = 1024; Buckley-Leverett, low diffusion, sharp fronts, M = 1024; Burgers with bistable reaction, two fronts, M = 256; Fisher-KPP reaction-diffusion front, M = 256; Fisher-KPP reaction-diffusion front, M = 1024; Zeldovich combustion front, stiff reaction r = 40, M = 256.

## Table B. Details of each best pair (HERM's best fair rung against its strongest competitor)

| case | M | HERM Nt | Δt | Δt/h_RK3 | HERM err L2 | HERM cost (no start) | HERM start | HERM total | competitor | N* | N*−1 | comp err L2 at N* | comp err L2 at N*−1 | comp cost at N* | ratio (no start) | ratio with start | wall ratio | Linf: competitor at that rung, N*, ratio | competitor limited by | comparators with no exact pair at this rung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Buckley-Leverett two-phase flow, T = 0.25 | 256 | 128 | 0.00195 | 0.242 | 2.79e-10 | 3121 | 140 | 3261 | SSPRK3 | 1445 | 1444 | 2.79e-10 | 2.79e-10 | 4400 | 0.709 | 0.739 | 1.63 | SSPRK3: N* 1413, 0.726; strongest in Linf SSPRK3 0.726 | accuracy | none |
| Buckley-Leverett two-phase flow, T = 0.25 | 1024 | 128 | 0.00195 | 4.13 | 2.93e-10 | 5137 | 214 | 5351 | SSPRK3 | 1415 | 1414 | 2.92e-10 | 2.93e-10 | 4316 | **LOSS 1.19** | 1.24 | 12 | SSPRK3: N* 1358, 1.24; strongest in Linf SSPRK3 1.24 | accuracy | none |
| Buckley-Leverett two-phase flow, longer window T = 0.5 | 1024 | 48 | 0.0104 | 22.1 | 5.15e-07 | 6343 | 269.7 | 6613 | ARK3 | 191 | 190 | 5.14e-07 | 5.22e-07 | 3087 | **LOSS 2.06** | 2.09 | 7.29 | ARK3: N* 188, 2.09; strongest in Linf ARK3 2.09 | accuracy | none |
| Buckley-Leverett, low diffusion, sharp fronts | 1024 | 64 | 0.00391 | 3.31 | 2.1e-07 | 8495 | 249.1 | 8744 | SSPRK3 | 336 | 335 | 2.09e-07 | 2.1e-07 | 1022 | **LOSS 8.31** | 8.43 | 31 | SSPRK3: N* 352, 7.93; strongest in Linf SSPRK3 7.93 | stability (N* < 2× explicit limit) | none |
| Burgers with bistable reaction, two fronts | 256 | 192 | 0.0104 | 2.79 | 2.59e-08 | 8489 | 139.3 | 8628 | SSPRK3 | 2020 | 2019 | 2.59e-08 | 2.6e-08 | 6153 | **LOSS 1.38** | 1.4 | 3.19 | SSPRK3: N* 1784, 1.56; strongest in Linf SSPRK3 1.56 | accuracy | none |
| Burgers with bistable reaction, two fronts | 1024 | 192 | 0.0104 | 43.1 | 2.54e-08 | 1.388e+04 | 212.5 | 1.409e+04 | ARK3 | 1497 | 1496 | 2.53e-08 | 2.54e-08 | 2.385e+04 | 0.582 | 0.589 | 1.74 | ARK3: N* 1312, 0.664; strongest in Linf ARK3 0.664 | accuracy | none |
| Burgers with bistable reaction, two fronts, more diffusive | 1024 | 128 | 0.0156 | 67.9 | 6.56e-08 | 1.058e+04 | 245.3 | 1.083e+04 | ARK3 | 926 | 925 | 6.55e-08 | 6.57e-08 | 1.474e+04 | 0.718 | 0.73 | 2.72 | ARK3: N* 841, 0.79; strongest in Linf ARK3 0.79 | accuracy | none |
| Cubic-flux transport | 256 | 32 | 0.0109 | 0.125 | 4.72e-10 | 677.5 | 133.4 | 810.9 | SSPRK3 | 271 | 270 | 4.69e-10 | 4.74e-10 | 822.7 | 0.824 | 0.968 | 1.99 | SSPRK3: N* 240, 0.93; strongest in Linf SSPRK3 0.93 | accuracy | none |
| Cubic-flux transport | 1024 | 32 | 0.0109 | 19.2 | 4.72e-10 | 1169 | 213.4 | 1382 | SSPRK3 | 620 | 619 | 3.21e-10 | 6.79e-08 | 1895 | 0.617 | 0.724 | 7.24 | SSPRK3: N* 620, 0.617; strongest in Linf SSPRK3 0.617 | stability (N* < 2× explicit limit) | none |
| Fisher-KPP reaction-diffusion front | 256 | 128 | 0.00391 | 0.445 | 3.52e-10 | 6377 | 278.4 | 6655 | SSPRK3 | 1419 | 1418 | 3.51e-10 | 3.52e-10 | 4442 | **LOSS 1.44** | 1.49 | 3.08 | SSPRK3: N* 1437, 1.42; strongest in Linf SSPRK3 1.42 | accuracy | none |
| Fisher-KPP reaction-diffusion front | 1024 | 32 | 0.0156 | 32.8 | 1.43e-07 | 3143 | 477.5 | 3620 | ARK3 | 80 | 79 | 1.42e-07 | 1.47e-07 | 2562 | **LOSS 1.23** | 1.33 | 9.55 | ARK3: N* 92, 1.06; strongest in Linf ARK3 1.06 | accuracy | none |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 256 | 64 | 0.00469 | 42.2 | 1.14e-09 | 2327 | 338.8 | 2666 | SSPRK3 | 3038 | 3037 | 7.35e-10 | 2.29e-09 | 9420 | 0.247 | 0.283 | 0.552 | SSPRK3: N* 3040, 0.247; strongest in Linf SSPRK3 0.247 | stability (N* < 2× explicit limit) ; non-monotone near N* (first crossing) | none |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 512 | 128 | 0.00234 | 84.8 | 4.07e-11 | 4854 | 386.8 | 5241 | BDF4 | 890 | 889 | 4.06e-11 | 4.07e-11 | 2.426e+04 | 0.2 | 0.216 | 0.243 | BDF4: N* 891, 0.2; strongest in Linf BDF4 0.2 | accuracy | none |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 1024 | 256 | 0.00117 | 170 | 1.43e-12 | 1.082e+04 | 432.4 | 1.126e+04 | BDF4 | 2058 | 2057 | 1.42e-12 | 1.44e-12 | 5.947e+04 | 0.182 | 0.189 | 1.17 | BDF4: N* 2096, 0.179; strongest in Linf BDF4 0.179 | accuracy ; non-monotone near N* (first crossing) | none |
| Heated rod (nonlinear conduction with switched-on source), n = 0.7 | 2048 | 256 | 0.00117 | 681 | 4.16e-13 | 1.215e+04 | 473.7 | 1.262e+04 | BDF4 | 2818 | 2817 | 4.15e-13 | 4.2e-13 | 8.935e+04 | 0.136 | 0.141 | 0.417 | BDF4: N* 2795, 0.137; strongest in Linf BDF4 0.137 | accuracy ; non-monotone near N* (first crossing) | SSPRK3 (not reached) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 256 | 128 | 0.00234 | 27.8 | 4.02e-11 | 4206 | 338.8 | 4545 | SSPRK3 | 4809 | 4808 | 3.31e-12 | 0.263 | 1.491e+04 | 0.282 | 0.304 | 0.644 | SSPRK3: N* 4806, 0.282; strongest in Linf SSPRK3 0.282 | stability (N* < 2× explicit limit) ; non-monotone near N* (first crossing) | none |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 512 | 256 | 0.00117 | 63 | 1.69e-12 | 9444 | 386.8 | 9830 | BDF4 | 1960 | 1959 | 1.68e-12 | 1.7e-12 | 5.362e+04 | 0.176 | 0.183 | 0.201 | BDF4: N* 1974, 0.175; strongest in Linf BDF4 0.175 | accuracy | none |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 1024 | 256 | 0.00117 | 244 | 1.38e-12 | 1.086e+04 | 432.4 | 1.13e+04 | BDF4 | 2056 | 2055 | 1.38e-12 | 1.39e-12 | 5.94e+04 | 0.183 | 0.19 | 1.61 | BDF4: N* 2069, 0.182; strongest in Linf BDF4 0.182 | accuracy | SSPRK3 (not reached) |
| Heated rod (nonlinear conduction with switched-on source), n = 1 | 2048 | 256 | 0.00117 | 959 | 2.94e-12 | 1.219e+04 | 473.7 | 1.267e+04 | BDF4 | 1707 | 1706 | 2.92e-12 | 2.94e-12 | 5.409e+04 | 0.225 | 0.234 | 1.28 | BDF4: N* 1621, 0.237; strongest in Linf BDF4 0.237 | accuracy | SSPRK3 (not reached) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 256 | 256 | 0.00117 | 141 | 2.63e-11 | 1.163e+04 | 338.8 | 1.197e+04 | BDF4 | 1266 | 1265 | 2.62e-11 | 2.63e-11 | 3.31e+04 | 0.351 | 0.362 | 0.406 | BDF4: N* 1142, 0.389; strongest in Linf BDF4 0.389 | accuracy | none |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 512 | 256 | 0.00117 | 575 | 2.63e-11 | 1.365e+04 | 386.8 | 1.404e+04 | BDF4 | 1266 | 1265 | 2.63e-11 | 2.63e-11 | 3.7e+04 | 0.369 | 0.379 | 0.406 | BDF4: N* 1142, 0.409; strongest in Linf BDF4 0.409 | accuracy | none |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 1024 | 64 | 0.00469 | — | 3.03e-08 | 3847 | 432.4 | 4279 | BDF4 | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.065e+04 | 0.361 | 0.402 | 2.36 | BDF4: N* 207, 0.38; strongest in Linf BDF4 0.38 | accuracy | SSPRK3 (not reached) |
| Heated rod (nonlinear conduction with switched-on source), n = 3 | 2048 | 64 | 0.00469 | — | 3.03e-08 | 4325 | 473.7 | 4798 | BDF4 | 220 | 219 | 2.98e-08 | 3.03e-08 | 1.116e+04 | 0.388 | 0.43 | 1.86 | BDF4: N* 207, 0.408; strongest in Linf BDF4 0.408 | accuracy | SSPRK3 (not reached) |
| Hot spot spreading by nonlinear conduction, n = 1 | 256 | 16 | 0.00625 | 54.4 | 1.09e-07 | 474.3 | 302 | 776.2 | ARK3 | 69 | 68 | 1.07e-07 | 1.11e-07 | 1326 | 0.358 | 0.545 | 0.766 | ARK3: N* 69, 0.358; strongest in Linf ARK3 0.358 | accuracy | none |
| Hot spot spreading by nonlinear conduction, n = 1 | 512 | 128 | 0.000781 | 31.3 | 1.18e-10 | 4055 | 277.7 | 4333 | SSPRK3 | 4291 | 4290 | 1.4e-11 | 5.63e-10 | 1.325e+04 | 0.306 | 0.327 | 0.853 | SSPRK3: N* 4291, 0.306; strongest in Linf SSPRK3 0.306 | stability (N* < 2× explicit limit) | none |
| Hot spot spreading by nonlinear conduction, n = 1 | 1024 | 256 | 0.000391 | 68.1 | 6.72e-12 | 8647 | 273.4 | 8920 | BDF4 | 1365 | 1364 | 6.71e-12 | 6.73e-12 | 3.268e+04 | 0.265 | 0.273 | 2.37 | BDF4: N* 1366, 0.264; strongest in Linf BDF4 0.264 | accuracy | none |
| Hot spot spreading by nonlinear conduction, n = 1 | 2048 | 256 | 0.000391 | 285 | 6.32e-12 | 8385 | 262.8 | 8648 | BDF4 | 1386 | 1385 | 6.32e-12 | 6.34e-12 | 3.25e+04 | 0.258 | 0.266 | 1.71 | BDF4: N* 1395, 0.256; strongest in Linf BDF4 0.256 | accuracy | none |
| Low-Mach heated gas (temperature equation), n = 0.7 | 256 | 256 | 0.00195 | 0.0156 | 3.11e-11 | 3321 | 133.6 | 3455 | SSPRK3 | 2680 | 2679 | 3.1e-11 | 3.11e-11 | 8096 | 0.41 | 0.426 | 0.809 | SSPRK3: N* 2692, 0.408; strongest in Linf SSPRK3 0.408 | accuracy ; non-monotone near N* (first crossing) | none |
| Low-Mach heated gas (temperature equation), n = 0.7 | 512 | 256 | 0.00195 | 0.0156 | 3.11e-11 | 3816 | 149.2 | 3965 | SSPRK3 | 2678 | 2677 | 3.11e-11 | 3.12e-11 | 8096 | 0.471 | 0.489 | 0.691 | SSPRK3: N* 2692, 0.469; strongest in Linf SSPRK3 0.469 | accuracy | none |
| Low-Mach heated gas (temperature equation), n = 0.7 | 1024 | 256 | 0.00195 | 1.23 | 3.11e-11 | 4206 | 158.6 | 4365 | SSPRK3 | 2678 | 2677 | 3.11e-11 | 3.12e-11 | 8088 | 0.52 | 0.539 | 5.27 | SSPRK3: N* 2692, 0.517; strongest in Linf SSPRK3 0.517 | accuracy | EXPRB43 (missing) |
| Low-Mach heated gas (temperature equation), n = 0.7 | 2048 | 128 | 0.00391 | 2.89 | 7.84e-10 | 2983 | 236.6 | 3219 | ETDRK4 | 141 | 140 | 7.82e-10 | 8.04e-10 | 7180 | 0.415 | 0.437 | 1.5 | ETDRK4: N* 142, 0.412; strongest in Linf ETDRK4 0.412 | accuracy | EXPRB43 (missing) |
| Low-Mach heated gas (temperature equation), n = 1 | 256 | 256 | 0.00195 | 0.0156 | 3.07e-11 | 3321 | 133.6 | 3455 | SSPRK3 | 2672 | 2671 | 3.07e-11 | 3.07e-11 | 8072 | 0.411 | 0.427 | 0.775 | SSPRK3: N* 2683, 0.41; strongest in Linf SSPRK3 0.41 | accuracy | none |
| Low-Mach heated gas (temperature equation), n = 1 | 512 | 256 | 0.00195 | 0.418 | 3.07e-11 | 3816 | 149.2 | 3965 | SSPRK3 | 2672 | 2671 | 3.07e-11 | 3.08e-11 | 8077 | 0.472 | 0.49 | 0.859 | SSPRK3: N* 2683, 0.47; strongest in Linf SSPRK3 0.47 | accuracy | none |
| Low-Mach heated gas (temperature equation), n = 1 | 1024 | 64 | 0.00781 | 2.02 | 1.89e-08 | 1284 | 183.6 | 1468 | SSPRK3 | 896 | 895 | 3.12e-09 | 3.24e-07 | 2704 | 0.475 | 0.54 | 5.37 | SSPRK3: N* 896, 0.475; strongest in Linf SSPRK3 0.475 | accuracy | EXPRB43 (missing) |
| Low-Mach heated gas (temperature equation), n = 1 | 2048 | 128 | 0.00391 | 2.23 | 7.7e-10 | 2983 | 236.6 | 3219 | ETDRK4 | 142 | 141 | 7.52e-10 | 7.74e-10 | 7318 | 0.408 | 0.429 | 1.49 | ETDRK4: N* 143, 0.405; strongest in Linf ETDRK4 0.405 | accuracy | EXPRB43 (missing) |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 256 | 64 | 0.0156 | 8.08 | 3e-10 | 1338 | 137.3 | 1475 | SSPRK3 | 839 | 838 | 2.99e-10 | 3e-10 | 2540 | 0.527 | 0.577 | 1.09 | SSPRK3: N* 854, 0.518; strongest in Linf SSPRK3 0.518 | stability (N* < 2× explicit limit) | none |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 512 | 64 | 0.0156 | 31.1 | 2.75e-10 | 1591 | 156.4 | 1747 | EXPRB43 | 60 | 59 | 2.73e-10 | 2.91e-10 | 6155 | 0.258 | 0.267 | 0.328 | EXPRB43: N* 57, 0.268; strongest in Linf EXPRB43 0.268 | accuracy | none |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 1024 | 64 | 0.0156 | 124 | 2.75e-10 | 1942 | 183.1 | 2125 | EXPRB43 | 60 | 59 | 2.73e-10 | 2.91e-10 | 7164 | 0.271 | 0.276 | 1.46 | EXPRB43: N* 57, 0.283; strongest in Linf EXPRB43 0.283 | accuracy | none |
| Transport by a varying velocity with nonlinear diffusion, n = 0.7 | 2048 | 64 | 0.0156 | 497 | 3.79e-10 | 2480 | 244.4 | 2724 | EXPRB43 | 56 | 55 | 3.59e-10 | 3.85e-10 | 6839 | 0.363 | 0.363 | 1.08 | EXPRB43: N* 52, 0.393; strongest in Linf EXPRB43 0.393 | accuracy | none |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 256 | 128 | 0.00781 | 24.3 | 1.56e-10 | 2456 | 130.2 | 2586 | SSPRK3 | 3159 | 3158 | 5.25e-11 | 1.96e-09 | 9572 | 0.257 | 0.27 | 0.495 | SSPRK3: N* 3159, 0.257; strongest in Linf SSPRK3 0.257 | stability (N* < 2× explicit limit) ; non-monotone near N* (first crossing) | none |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 512 | 128 | 0.00781 | 100 | 1.49e-10 | 2939 | 148.1 | 3087 | BDF4 | 635 | 634 | 1.48e-10 | 1.49e-10 | 1.584e+04 | 0.185 | 0.195 | 0.248 | BDF4: N* 529, 0.216; strongest in Linf BDF4 0.216 | accuracy | none |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 1024 | 128 | 0.00781 | 410 | 1.24e-10 | 3742 | 172.9 | 3915 | BDF4 | 665 | 664 | 1.24e-10 | 1.24e-10 | 1.728e+04 | 0.217 | 0.227 | 1.12 | BDF4: N* 499, 0.28; strongest in Linf BDF4 0.28 | accuracy | none |
| Transport by a varying velocity with nonlinear diffusion, n = 3 | 2048 | 128 | 0.00781 | 1.65e+03 | 1.23e-10 | 4631 | 213.1 | 4844 | BDF4 | 666 | 665 | 1.23e-10 | 1.24e-10 | 2.15e+04 | 0.215 | 0.225 | 1.02 | BDF4: N* 501, 0.278; strongest in Linf BDF4 0.278 | accuracy | none |
| Viscous Burgers, decaying sine wave | 256 | 512 | 0.00195 | 0.844 | 2.84e-11 | 7375 | 85.27 | 7461 | SSPRK3 | 5036 | 5035 | 2.83e-11 | 2.84e-11 | 1.532e+04 | 0.482 | 0.487 | 1.27 | SSPRK3: N* 5124, 0.473; strongest in Linf SSPRK3 0.473 | accuracy | BDF4 (not reached) |
| Viscous Burgers, decaying sine wave | 512 | 512 | 0.00195 | 3.27 | 2.83e-11 | 8127 | 90.86 | 8218 | SSPRK3 | 5040 | 5039 | 2.82e-11 | 2.83e-11 | 1.532e+04 | 0.53 | 0.536 | 1.38 | SSPRK3: N* 5142, 0.52; strongest in Linf SSPRK3 0.52 | accuracy | BDF4 (not reached) |
| Viscous Burgers, decaying sine wave | 1024 | 128 | 0.00781 | 51.1 | 1.38e-09 | 4002 | 155.7 | 4158 | ARK3 | 893 | 892 | 1.38e-09 | 1.39e-09 | 1.12e+04 | 0.357 | 0.369 | 2.67 | ARK3: N* 900, 0.354; strongest in Linf ARK3 0.354 | accuracy | none |
| Viscous Burgers, decaying sine wave | 2048 | 512 | 0.00195 | 50.4 | 2.71e-11 | 1.153e+04 | 143.6 | 1.167e+04 | ARK3 | 3304 | 3303 | 2.71e-11 | 2.71e-11 | 4.642e+04 | 0.248 | 0.251 | 1.67 | ARK3: N* 3491, 0.235; strongest in Linf ARK3 0.235 | accuracy | none |
| Viscous Burgers, steep shock | 512 | 48 | 0.0208 | 23.1 | 4.28e-08 | 2530 | 147.4 | 2678 | SSPRK3 | 1115 | 1114 | 2.71e-08 | 2.15e-06 | 3387 | 0.747 | 0.787 | 1.92 | SSPRK3: N* 1115, 0.747; strongest in Linf SSPRK3 0.747 | stability (N* < 2× explicit limit) | none |
| Viscous Burgers, steep shock | 1024 | 64 | 0.0156 | 67.9 | 1.07e-08 | 3355 | 168.5 | 3523 | ARK3 | 521 | 520 | 1.07e-08 | 1.07e-08 | 6532 | 0.514 | 0.534 | 2.7 | ARK3: N* 539, 0.496; strongest in Linf ARK3 0.496 | accuracy | none |
| Zeldovich combustion front | 256 | 128 | 0.00391 | 0.445 | 3.08e-11 | 6117 | 264.9 | 6382 | SSPRK3 | 3066 | 3065 | 3.08e-11 | 3.08e-11 | 9537 | 0.641 | 0.668 | 1.35 | SSPRK3: N* 2897, 0.679; strongest in Linf SSPRK3 0.679 | accuracy | none |
| Zeldovich combustion front | 1024 | 16 | 0.0312 | 65.7 | 8.17e-07 | 2417 | 576.5 | 2993 | ARK3 | 84 | 83 | 8.09e-07 | 8.39e-07 | 2729 | 0.886 | 1.03 | 5.29 | ARK3: N* 81, 0.919; strongest in Linf ARK3 0.919 | accuracy | none |
| Zeldovich combustion front, stiff reaction r = 40 | 256 | 48 | 0.0104 | 1.33 | 9.59e-08 | 3606 | 299 | 3905 | SSPRK3 | 465 | 464 | 9.54e-08 | 9.61e-08 | 1444 | **LOSS 2.5** | 2.68 | 4.81 | SSPRK3: N* 457, 2.54; strongest in Linf SSPRK3 2.54 | accuracy | none |

## Table C. HERM rung ladders, error against cost, per (case, M)

**Buckley-Leverett two-phase flow, T = 0.25, M = 256** (T = 0.25, h_RK3 = 0.008065)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 7.75 | 3.34e-06 | 743.6 | 1960 | 75 % | rejected regime | — | — |
| 6 | 5.17 | 1.02e-05 | 673.5 | 618.1 | 50 % | rejected regime | — | — |
| 8 | 3.88 | 3.34e-06 | 3077 | 442.9 | 38 % | rejected regime | — | — |
| 10 | 3.1 | 3.93e-05 | 2653 | 363.7 | 30 % | flag (start ≥ 25 %) | ETDRK4 0.609 | SSPRK3 **LOSS 24.9** |
| 12 | 2.58 | 1.75e-05 | 1971 | 321.6 | 25 % | flag (start ≥ 25 %) | SDIRK3 0.38 | SSPRK3 **LOSS 17** |
| 14 | 2.21 | 8.49e-06 | 1755 | 298 | 21 % | fair | SDIRK3 0.27 | SSPRK3 **LOSS 12** |
| 16 | 1.94 | 4.52e-06 | 1680 | 281.2 | 19 % | fair | SDIRK3 0.219 | SSPRK3 **LOSS 9.34** |
| 20 | 1.55 | 1.59e-06 | 1590 | 212.4 | 15 % | fair | SDIRK3 0.209 | SSPRK3 **LOSS 6.36** |
| 24 | 1.29 | 6.83e-07 | 1640 | 180.4 | 12 % | fair | SDIRK3 0.162 | SSPRK3 **LOSS 4.99** |
| 32 | 0.969 | 1.63e-07 | 1827 | 170.3 | 9 % | fair | SDIRK3 0.126 | SSPRK3 **LOSS 3.45** |
| 40 | 0.775 | 5.65e-08 | 2044 | 156.8 | 8 % | fair | SDIRK3 0.11 | SSPRK3 **LOSS 2.72** |
| 128 | 0.242 | 2.79e-10 | 3121 | 140 | 2 % | fair | SDIRK3 0.0438 | SSPRK3 0.709 |

**Buckley-Leverett two-phase flow, T = 0.25, M = 1024** (T = 0.25, h_RK3 = 0.0004726)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 132 | 3.17e-06 | 994.4 | 2642 | 75 % | rejected regime | — | — |
| 6 | 88.2 | 9.61e-06 | 907.5 | 844.9 | 50 % | rejected regime | — | — |
| 8 | 66.1 | 3.17e-06 | 4903 | 651.5 | 38 % | rejected regime | — | — |
| 10 | 52.9 | 3.59e-05 | 3638 | 561 | 30 % | flag (start ≥ 25 %) | EXPRB43 0.358 | ARK3 **LOSS 10.2** |
| 12 | 44.1 | 1.57e-05 | 3067 | 488.8 | 25 % | flag (start ≥ 25 %) | ETDRK4 0.274 | ARK3 **LOSS 6.51** |
| 14 | 37.8 | 7.93e-06 | 2866 | 455.9 | 21 % | fair | ETDRK4 0.248 | ARK3 **LOSS 4.77** |
| 16 | 33.1 | 4.17e-06 | 2856 | 435.3 | 19 % | fair | ETDRK4 0.229 | ARK3 **LOSS 3.82** |
| 20 | 26.4 | 1.46e-06 | 2912 | 331.8 | 15 % | fair | ETDRK4 0.224 | ARK3 **LOSS 2.76** |
| 24 | 22 | 6.25e-07 | 2943 | 269.7 | 12 % | fair | SDIRK3 0.206 | ARK3 **LOSS 2.11** |
| 32 | 16.5 | 1.52e-07 | 3349 | 257.3 | 9 % | fair | SDIRK3 0.161 | SSPRK3 **LOSS 2** |
| 40 | 13.2 | 5.12e-08 | 3781 | 240.9 | 8 % | fair | SDIRK3 0.133 | SSPRK3 **LOSS 2.25** |
| 128 | 4.13 | 2.93e-10 | 5137 | 214 | 2 % | fair | SDIRK3 0.0501 | SSPRK3 **LOSS 1.19** |

**Buckley-Leverett two-phase flow, longer window T = 0.5, M = 1024** (T = 0.5, h_RK3 = 0.0004721)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 16 | 66.2 | 2.69e-06 | 1.274e+04 | 651.5 | 19 % | rejected regime | — | — |
| 20 | 53 | 2.94e-05 | 9354 | 561 | 15 % | fair | EXPRB43 0.426 | ARK3 **LOSS 11.5** |
| 24 | 44.1 | 1.3e-05 | 7433 | 488.8 | 12 % | fair | ETDRK4 0.309 | ARK3 **LOSS 7.04** |
| 32 | 33.1 | 3.43e-06 | 6551 | 435.3 | 9 % | fair | ETDRK4 0.247 | ARK3 **LOSS 3.99** |
| 48 | 22.1 | 5.15e-07 | 6343 | 269.7 | 6 % | fair | SDIRK3 0.205 | ARK3 **LOSS 2.06** |
| 64 | 16.5 | 1.25e-07 | 7066 | 257.3 | 5 % | fair | SDIRK3 0.161 | SSPRK3 **LOSS 2.09** |

**Buckley-Leverett, low diffusion, sharp fronts, M = 1024** (T = 0.25, h_RK3 = 0.001179)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 24 | 8.83 | 1.56e-05 | 2.449e+04 | 505.3 | 12 % | fair | ETDRK4 1.26 | SSPRK3 **LOSS 35.2** |
| 32 | 6.62 | 5.42e-06 | 1.037e+04 | 439.4 | 9 % | fair | SDIRK3 0.487 | SSPRK3 **LOSS 14.9** |
| 40 | 5.3 | 1.93e-06 | 8871 | 328.8 | 8 % | fair | SDIRK3 0.396 | SSPRK3 **LOSS 12.7** |
| 48 | 4.42 | 8.26e-07 | 8473 | 265.6 | 6 % | fair | SDIRK3 0.304 | SSPRK3 **LOSS 12.2** |
| 64 | 3.31 | 2.1e-07 | 8495 | 249.1 | 5 % | fair | SDIRK3 0.213 | SSPRK3 **LOSS 8.31** |

**Burgers with bistable reaction, two fronts, M = 256** (T = 2, h_RK3 = 0.003731)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 48 | 11.2 | 2.78e-05 | 9340 | 258.2 | 6 % | fair | EXPRB43 0.269 | ARK3 **LOSS 6.37** |
| 64 | 8.38 | 6.55e-06 | 6655 | 178.3 | 5 % | fair | EXPRB43 0.196 | SSPRK3 **LOSS 3.76** |
| 80 | 6.7 | 2.13e-06 | 6208 | 162.8 | 4 % | fair | EXPRB43 0.166 | SSPRK3 **LOSS 3.51** |
| 96 | 5.58 | 8.54e-07 | 6208 | 147.2 | 3 % | fair | SDIRK3 0.137 | SSPRK3 **LOSS 3.24** |
| 128 | 4.19 | 2.02e-07 | 6530 | 139.3 | 2 % | fair | SDIRK3 0.0961 | SSPRK3 **LOSS 2.11** |
| 160 | 3.35 | 6.58e-08 | 7051 | 139.3 | 2 % | fair | SDIRK3 0.078 | SSPRK3 **LOSS 1.56** |
| 192 | 2.79 | 2.59e-08 | 8489 | 139.3 | 2 % | fair | SDIRK3 0.0702 | SSPRK3 **LOSS 1.38** |

**Burgers with bistable reaction, two fronts, M = 1024** (T = 2, h_RK3 = 0.0002418)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 48 | 172 | 2.74e-05 | 1.398e+04 | 396.1 | 6 % | fair | EXPRB43 0.242 | ARK3 **LOSS 6.49** |
| 64 | 129 | 6.41e-06 | 1.028e+04 | 261.7 | 5 % | fair | EXPRB43 0.192 | ARK3 **LOSS 2.85** |
| 80 | 103 | 2.08e-06 | 1.005e+04 | 247.2 | 4 % | fair | EXPRB43 0.187 | ARK3 **LOSS 1.88** |
| 96 | 86.2 | 8.22e-07 | 1.011e+04 | 239.9 | 3 % | fair | SDIRK3 0.176 | ARK3 **LOSS 1.38** |
| 128 | 64.6 | 1.96e-07 | 1.067e+04 | 219.8 | 2 % | fair | SDIRK3 0.121 | ARK3 0.891 |
| 160 | 51.7 | 6.43e-08 | 1.153e+04 | 212.5 | 2 % | fair | SDIRK3 0.1 | ARK3 0.661 |
| 192 | 43.1 | 2.54e-08 | 1.388e+04 | 212.5 | 2 % | fair | SDIRK3 0.0901 | ARK3 0.582 |

**Burgers with bistable reaction, two fronts, more diffusive, M = 1024** (T = 2, h_RK3 = 0.00023)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 32 | 272 | 2.84e-06 | 1.166e+04 | 439.9 | 9 % | rejected regime | — | — |
| 48 | 181 | 8.65e-06 | 1.38e+04 | 290.8 | 6 % | fair | EXPRB43 0.332 | ARK3 **LOSS 4.97** |
| 64 | 136 | 2.08e-06 | 1.011e+04 | 276.2 | 5 % | fair | SDIRK3 0.262 | ARK3 **LOSS 2.22** |
| 96 | 90.6 | 2.74e-07 | 9966 | 252.6 | 3 % | fair | SDIRK3 0.155 | ARK3 **LOSS 1.09** |
| 128 | 67.9 | 6.56e-08 | 1.058e+04 | 245.3 | 2 % | fair | SDIRK3 0.111 | ARK3 0.718 |

**Cubic-flux transport, M = 256** (T = 0.35, h_RK3 = 0.0875)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 3.05e-07 | 140 | 196.9 | 75 % | rejected regime | — | — |
| 6 | 0.667 | 4.66e-07 | 638 | 165.1 | 50 % | rejected regime | — | — |
| 8 | 0.5 | 3.44e-07 | 298.6 | 149.5 | 38 % | flag (start ≥ 25 %) | SDIRK3 0.106 | SSPRK3 **LOSS 2.58** |
| 12 | 0.333 | 5.11e-08 | 398.9 | 141.5 | 25 % | flag (start ≥ 25 %) | SDIRK3 0.0831 | SSPRK3 **LOSS 2.34** |
| 16 | 0.25 | 1.24e-08 | 491.7 | 141.5 | 19 % | fair | SDIRK3 0.0718 | SSPRK3 **LOSS 1.77** |
| 32 | 0.125 | 4.72e-10 | 677.5 | 133.4 | 9 % | fair | SDIRK3 0.0441 | SSPRK3 0.824 |
| 128 | 0.0312 | 2.5e-11 | 1978 | 93.04 | 2 % | fair | SDIRK3 0.052 | SSPRK3 0.903 |

**Cubic-flux transport, M = 1024** (T = 0.35, h_RK3 = 0.0005691)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 154 | 4.76e-07 | 331.6 | 455.8 | 75 % | rejected regime | — | — |
| 6 | 102 | 1.28e-07 | 1037 | 335.4 | 50 % | rejected regime | — | — |
| 8 | 76.9 | 2.96e-07 | 3251 | 310.5 | 38 % | flag (start ≥ 25 %) | SDIRK3 0.875 | ARK3 **LOSS 7.83** |
| 12 | 51.2 | 4.99e-08 | 818.6 | 261.9 | 25 % | flag (start ≥ 25 %) | SDIRK3 0.134 | ARK3 **LOSS 1.1** |
| 16 | 38.4 | 1.24e-08 | 888.7 | 227.1 | 19 % | fair | SDIRK3 0.0942 | ARK3 0.743 |
| 32 | 19.2 | 4.72e-10 | 1169 | 213.4 | 9 % | fair | SDIRK3 0.0549 | SSPRK3 0.617 |
| 128 | 4.8 | 2.5e-11 | 3406 | 145.1 | 2 % | fair | SDIRK3 0.0642 | SSPRK3 **LOSS 1.55** |

**Fisher-KPP reaction-diffusion front, M = 256** (T = 0.5, h_RK3 = 0.008772)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 14.2 | 5.62e-05 | 375.1 | 961.8 | 75 % | rejected regime | — | — |
| 6 | 9.5 | 0.000177 | 3938 | 681.2 | 50 % | flag (start ≥ 25 %) | ETDRK4 0.733 | ARK3 **LOSS 24.9** |
| 8 | 7.12 | 6.6e-05 | 919.6 | 514.3 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.139 | SSPRK3 **LOSS 4.98** |
| 12 | 4.75 | 5.17e-06 | 929.4 | 431.9 | 25 % | flag (start ≥ 25 %) | ETDRK4 0.0923 | SSPRK3 **LOSS 4.94** |
| 16 | 3.56 | 8.74e-07 | 1136 | 401.4 | 19 % | fair | ETDRK4 0.0845 | SSPRK3 **LOSS 3.7** |
| 32 | 1.78 | 1.43e-07 | 1962 | 314.4 | 9 % | fair | ETDRK4 0.103 | SSPRK3 **LOSS 3.37** |
| 128 | 0.445 | 3.52e-10 | 6377 | 278.4 | 2 % | fair | SDIRK3 0.0593 | SSPRK3 **LOSS 1.44** |

**Fisher-KPP reaction-diffusion front, M = 1024** (T = 0.5, h_RK3 = 0.0004762)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 262 | 5.63e-05 | 516.9 | 1346 | 75 % | rejected regime | — | — |
| 6 | 175 | 0.000177 | 6316 | 991.4 | 50 % | flag (start ≥ 25 %) | ETDRK4 1.08 | ARK3 **LOSS 27.8** |
| 8 | 131 | 6.6e-05 | 1479 | 759.5 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.21 | ARK3 **LOSS 4.56** |
| 12 | 87.5 | 5.17e-06 | 1491 | 628.9 | 25 % | flag (start ≥ 25 %) | ETDRK4 0.138 | ARK3 **LOSS 2.42** |
| 16 | 65.6 | 8.74e-07 | 1822 | 593.3 | 19 % | fair | ETDRK4 0.124 | ARK3 **LOSS 1.4** |
| 32 | 32.8 | 1.43e-07 | 3143 | 477.5 | 9 % | fair | SDIRK3 0.141 | ARK3 **LOSS 1.23** |
| 128 | 8.2 | 3.52e-10 | 1.019e+04 | 421.1 | 2 % | fair | SDIRK3 0.0736 | SSPRK3 **LOSS 2.3** |

**Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 256** (T = 0.3, h_RK3 = 0.0001112)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 675 | 8.38e-05 | 54.37 | 381.8 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.00583 | ARK3 0.258 |
| 8 | 337 | 8.65e-06 | 240.5 | 364.8 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.0257 | ARK3 0.484 |
| 16 | 169 | 5.97e-07 | 612.8 | 336.6 | 19 % | fair | ETDRK4 0.036 | ARK3 0.485 |
| 32 | 84.3 | 2.88e-08 | 1357 | 338.8 | 9 % | fair | ETDRK4 0.04 | ARK3 0.386 |
| 64 | 42.2 | 1.14e-09 | 2327 | 338.8 | 5 % | fair | ARK3-NI 0.0433 | SSPRK3 0.247 |
| 128 | 21.1 | 4.06e-11 | 4147 | 338.8 | 2 % | fair | ARK3-NI 0.0354 | SSPRK3 0.439 |
| 256 | 10.5 | 1.55e-12 | 8040 | 338.8 | 1 % | fair | ARK3-NI 0.0231 | SSPRK3 0.588 |

**Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 512** (T = 0.3, h_RK3 = 2.763e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 2.71e+03 | 8.37e-05 | 62.91 | 431.4 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.00163 | ROS3P 0.169 |
| 8 | 1.36e+03 | 8.65e-06 | 281.3 | 413.8 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00727 | ARK3 0.319 |
| 16 | 679 | 5.97e-07 | 718.2 | 384.5 | 19 % | fair | SSPRK3 0.0186 | ARK3 0.506 |
| 32 | 339 | 2.88e-08 | 1592 | 386.8 | 9 % | fair | SSPRK3 0.0411 | ARK3 0.403 |
| 64 | 170 | 1.14e-09 | 2726 | 386.8 | 5 % | fair | ARK3-NI 0.0454 | BDF4 0.25 |
| 128 | 84.8 | 4.07e-11 | 4854 | 386.8 | 2 % | fair | ARK3-NI 0.0359 | BDF4 0.2 |
| 256 | 42.4 | 1.55e-12 | 9409 | 386.8 | 1 % | fair | ARK3-NI 0.0234 | SSPRK3 0.242 |

**Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 1024** (T = 0.3, h_RK3 = 6.891e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.09e+04 | 8.37e-05 | 70.91 | 475.6 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000452 | ROS3P 0.178 |
| 8 | 5.44e+03 | 8.65e-06 | 322.6 | 458.5 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00206 | ROS3P 0.339 |
| 16 | 2.72e+03 | 5.97e-07 | 826.1 | 430 | 19 % | fair | SSPRK3 0.00526 | ROS3P 0.345 |
| 32 | 1.36e+03 | 2.88e-08 | 1833 | 432.4 | 9 % | fair | SSPRK3 0.0117 | ARK3 0.41 |
| 64 | 680 | 1.14e-09 | 3138 | 432.4 | 5 % | fair | SSPRK3 0.02 | BDF4 0.275 |
| 128 | 340 | 4.04e-11 | 5585 | 432.4 | 2 % | fair | SSPRK3 0.0355 | BDF4 0.217 |
| 256 | 170 | 1.43e-12 | 1.082e+04 | 432.4 | 1 % | fair | ARK3-NI 0.0229 | BDF4 0.182 |

**Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 2048** (T = 0.3, h_RK3 = 1.721e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 4.36e+04 | 8.37e-05 | 78.22 | 516.6 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000124 | ROS3P 0.179 |
| 8 | 2.18e+04 | 8.65e-06 | 361.3 | 516.8 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.000573 | ROS3P 0.347 |
| 16 | 1.09e+04 | 5.97e-07 | 927.5 | 471.4 | 19 % | fair | SSPRK3 0.00147 | ROS3P 0.354 |
| 32 | 5.45e+03 | 2.88e-08 | 2060 | 473.7 | 9 % | fair | SSPRK3 0.00326 | BDF4 0.355 |
| 64 | 2.72e+03 | 1.14e-09 | 3524 | 473.7 | 5 % | fair | SSPRK3 0.00558 | BDF4 0.282 |
| 128 | 1.36e+03 | 4.19e-11 | 6270 | 473.7 | 2 % | fair | SSPRK3 0.00993 | BDF4 0.224 |
| 256 | 681 | 4.16e-13 | 1.215e+04 | 473.7 | 1 % | fair | ARK3-NI 0.0154 | BDF4 0.136 |

**Heated rod (nonlinear conduction with switched-on source), n = 1, M = 256** (T = 0.3, h_RK3 = 8.425e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 890 | 0.00016 | 54.37 | 404.4 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.0037 | ROS3P 0.198 |
| 8 | 445 | 1.14e-05 | 240.5 | 376.2 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.0163 | ARK3 0.547 |
| 16 | 223 | 6.46e-07 | 612.8 | 342.2 | 19 % | fair | ETDRK4 0.0306 | ARK3 0.508 |
| 32 | 111 | 2.95e-08 | 1357 | 338.8 | 9 % | fair | ETDRK4 0.0314 | ARK3 0.39 |
| 64 | 55.6 | 1.14e-09 | 2846 | 338.8 | 5 % | fair | ETDRK4 0.0424 | BDF4 0.285 |
| 128 | 27.8 | 4.02e-11 | 4206 | 338.8 | 2 % | fair | ARK3-NI 0.0285 | SSPRK3 0.282 |
| 256 | 13.9 | 1.53e-12 | 8069 | 338.8 | 1 % | fair | ARK3-NI 0.0233 | SSPRK3 0.54 |

**Heated rod (nonlinear conduction with switched-on source), n = 1, M = 512** (T = 0.3, h_RK3 = 1.86e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 4.03e+03 | 0.00016 | 62.91 | 454.8 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.00103 | ROS3P 0.2 |
| 8 | 2.02e+03 | 1.14e-05 | 281.3 | 425.5 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00462 | ROS3P 0.34 |
| 16 | 1.01e+03 | 6.46e-07 | 718.2 | 390.4 | 19 % | fair | SSPRK3 0.0118 | ARK3 0.522 |
| 32 | 504 | 2.95e-08 | 1592 | 386.8 | 9 % | fair | SSPRK3 0.0261 | ARK3 0.407 |
| 64 | 252 | 1.14e-09 | 3339 | 386.8 | 5 % | fair | ETDRK4 0.0519 | BDF4 0.299 |
| 128 | 126 | 4.02e-11 | 4924 | 386.8 | 2 % | fair | ARK3-NI 0.0295 | BDF4 0.204 |
| 256 | 63 | 1.69e-12 | 9444 | 386.8 | 1 % | fair | ARK3-NI 0.0245 | BDF4 0.176 |

**Heated rod (nonlinear conduction with switched-on source), n = 1, M = 1024** (T = 0.3, h_RK3 = 4.806e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.56e+04 | 0.00016 | 70.91 | 685.1 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000287 | ROS3P 0.21 |
| 8 | 7.8e+03 | 1.14e-05 | 322.6 | 469.9 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00131 | ROS3P 0.362 |
| 16 | 3.9e+03 | 6.46e-07 | 826.1 | 435.7 | 19 % | fair | SSPRK3 0.00335 | ROS3P 0.336 |
| 32 | 1.95e+03 | 2.95e-08 | 1833 | 432.4 | 9 % | fair | SSPRK3 0.00742 | ARK3 0.414 |
| 64 | 975 | 1.14e-09 | 3847 | 432.4 | 5 % | fair | SSPRK3 0.0156 | BDF4 0.331 |
| 128 | 488 | 3.98e-11 | 5666 | 432.4 | 2 % | fair | SSPRK3 0.0229 | BDF4 0.221 |
| 256 | 244 | 1.38e-12 | 1.086e+04 | 432.4 | 1 % | fair | ARK3-NI 0.0231 | BDF4 0.183 |

**Heated rod (nonlinear conduction with switched-on source), n = 1, M = 2048** (T = 0.3, h_RK3 = 1.222e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 6.14e+04 | 0.00016 | 78.22 | 556.6 | 75 % | flag (start ≥ 25 %) | ARK3 0.00918 | ROS3P 0.212 |
| 8 | 3.07e+04 | 1.14e-05 | 361.3 | 511.2 | 38 % | flag (start ≥ 25 %) | ARK3 0.0424 | ROS3P 0.371 |
| 16 | 1.53e+04 | 6.46e-07 | 927.5 | 482.1 | 19 % | fair | ETDRK4 0.0726 | ROS3P 0.345 |
| 32 | 7.67e+03 | 2.95e-08 | 2060 | 473.7 | 9 % | fair | ETDRK4 0.0736 | BDF4 0.335 |
| 64 | 3.84e+03 | 1.14e-09 | 4325 | 473.7 | 5 % | fair | ARK3-NI 0.0579 | BDF4 0.342 |
| 128 | 1.92e+03 | 4.26e-11 | 6361 | 473.7 | 2 % | fair | ARK3-NI 0.0311 | BDF4 0.231 |
| 256 | 959 | 2.94e-12 | 1.219e+04 | 473.7 | 1 % | fair | ARK3-NI 0.0295 | BDF4 0.225 |

**Heated rod (nonlinear conduction with switched-on source), n = 3, M = 256** (T = 0.3, h_RK3 = 8.329e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 9e+03 | 0.00149 | 54.37 | 551.1 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000486 | ROS3P 0.198 |
| 8 | 4.5e+03 | 5.54e-05 | 299.9 | 469.3 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00268 | ROS3P 0.325 |
| 16 | 2.25e+03 | 2.85e-05 | 701.9 | 364.8 | 19 % | fair | SSPRK3 0.00627 | ROS3P 0.599 |
| 32 | 1.13e+03 | 1.3e-06 | 1357 | 338.8 | 9 % | fair | SSPRK3 0.0121 | ARK3 0.682 |
| 64 | 563 | 3.03e-08 | 2846 | 338.8 | 5 % | fair | ETDRK4 0.0178 | ARK3 0.48 |
| 128 | 281 | 8.54e-10 | 5810 | 338.8 | 2 % | fair | ETDRK4 0.0207 | BDF4 0.387 |
| 256 | 141 | 2.63e-11 | 1.163e+04 | 338.8 | 1 % | fair | ETDRK4 0.0282 | BDF4 0.351 |

**Heated rod (nonlinear conduction with switched-on source), n = 3, M = 512** (T = 0.3, h_RK3 = 2.037e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 3.68e+04 | 0.00149 | 62.91 | 616.5 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000138 | ROS3P 0.2 |
| 8 | 1.84e+04 | 5.52e-05 | 351.4 | 530 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.000769 | ROS3P 0.333 |
| 16 | 9.21e+03 | 2.86e-05 | 823.3 | 413.8 | 19 % | fair | SSPRK3 0.0018 | ROS3P 0.614 |
| 32 | 4.6e+03 | 1.3e-06 | 1592 | 386.8 | 9 % | fair | SSPRK3 0.00348 | ROS3P 0.413 |
| 64 | 2.3e+03 | 3.03e-08 | 3339 | 386.8 | 5 % | fair | SSPRK3 0.0073 | ARK3 0.5 |
| 128 | 1.15e+03 | 8.54e-10 | 6817 | 386.8 | 2 % | fair | SSPRK3 0.0149 | BDF4 0.41 |
| 256 | 575 | 2.63e-11 | 1.365e+04 | 386.8 | 1 % | fair | SSPRK3 0.0298 | BDF4 0.369 |

**Heated rod (nonlinear conduction with switched-on source), n = 3, M = 1024** (T = 0.3, h_RK3 = none)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | — | 0.00149 | 70.91 | 672 | 75 % | flag (start ≥ 25 %) | ETDRK4 0.00597 | ROS3P 0.21 |
| 8 | — | 5.52e-05 | 403.7 | 584.2 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.0151 | ROS3P 0.355 |
| 16 | — | 2.86e-05 | 947.7 | 458.5 | 19 % | fair | ETDRK4 0.0299 | ROS3P 0.657 |
| 32 | — | 1.3e-06 | 1833 | 432.4 | 9 % | fair | ETDRK4 0.0286 | ROS3P 0.442 |
| 64 | — | 3.03e-08 | 3847 | 432.4 | 5 % | fair | ETDRK4 0.0282 | BDF4 0.361 |
| 128 | — | 8.55e-10 | 7854 | 432.4 | 2 % | fair | ETDRK4 0.0325 | BDF4 0.457 |
| 256 | — | 2.67e-11 | 1.573e+04 | 432.4 | 1 % | fair | ETDRK4 0.0414 | BDF4 0.407 |

**Heated rod (nonlinear conduction with switched-on source), n = 3, M = 2048** (T = 0.3, h_RK3 = none)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | — | 0.00149 | 78.22 | 718.2 | 75 % | flag (start ≥ 25 %) | ARK3 0.00295 | ROS3P 0.212 |
| 8 | — | 5.52e-05 | 452.8 | 926 | 38 % | flag (start ≥ 25 %) | ARK3 0.0171 | ROS3P 0.364 |
| 16 | — | 2.86e-05 | 1065 | 500.5 | 19 % | fair | ARK3 0.0402 | ROS3P 0.674 |
| 32 | — | 1.3e-06 | 2060 | 473.7 | 9 % | fair | ETDRK4 0.0411 | ROS3P 0.454 |
| 64 | — | 3.03e-08 | 4325 | 473.7 | 5 % | fair | ETDRK4 0.041 | BDF4 0.388 |
| 128 | — | 8.54e-10 | 8831 | 473.7 | 2 % | fair | ETDRK4 0.0456 | BDF4 0.475 |
| 256 | — | 2.78e-11 | 1.768e+04 | 473.7 | 1 % | fair | ARK3-NI 0.0529 | BDF4 0.422 |

**Hot spot spreading by nonlinear conduction, n = 1, M = 256** (T = 0.1, h_RK3 = 0.0001148)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 218 | 1.28e-05 | 48.66 | 330.5 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.0167 | ARK3 0.208 |
| 8 | 109 | 6.47e-07 | 222.8 | 312.9 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.0265 | ARK3 0.317 |
| 16 | 54.4 | 1.09e-07 | 474.3 | 302 | 19 % | fair | ETDRK4 0.0347 | ARK3 0.358 |
| 32 | 27.2 | 1.52e-08 | 963.3 | 295.4 | 9 % | fair | ETDRK4 0.0504 | ARK3 0.366 |
| 64 | 13.6 | 1.57e-09 | 1914 | 295.4 | 5 % | fair | ETDRK4 0.0702 | SSPRK3 0.651 |
| 128 | 6.8 | 1.17e-10 | 3815 | 264.9 | 2 % | fair | ARK3-NI 0.0712 | SSPRK3 **LOSS 1.3** |
| 256 | 3.4 | 6.59e-12 | 7617 | 249.7 | 1 % | fair | ARK3-NI 0.0543 | SSPRK3 **LOSS 1.05** |

**Hot spot spreading by nonlinear conduction, n = 1, M = 512** (T = 0.1, h_RK3 = 2.497e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1e+03 | 1.28e-05 | 51.72 | 343.5 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.00394 | ARK3 0.215 |
| 8 | 501 | 6.46e-07 | 237.4 | 326.6 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.018 | ARK3 0.329 |
| 16 | 250 | 1.09e-07 | 504.7 | 316 | 19 % | fair | SSPRK3 0.0383 | ARK3 0.37 |
| 32 | 125 | 1.52e-08 | 1025 | 309.7 | 9 % | fair | ETDRK4 0.0633 | ARK3 0.379 |
| 64 | 62.6 | 1.58e-09 | 2035 | 309.7 | 5 % | fair | ETDRK4 0.0838 | ARK3 0.348 |
| 128 | 31.3 | 1.18e-10 | 4055 | 277.7 | 2 % | fair | ARK3-NI 0.0726 | SSPRK3 0.306 |
| 256 | 15.6 | 6.66e-12 | 8096 | 261.7 | 1 % | fair | ARK3-NI 0.0555 | SSPRK3 0.609 |

**Hot spot spreading by nonlinear conduction, n = 1, M = 1024** (T = 0.1, h_RK3 = 5.739e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 4.36e+03 | 1.28e-05 | 54.49 | 355.7 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000977 | ROS3P 0.117 |
| 8 | 2.18e+03 | 6.46e-07 | 253.1 | 340 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00452 | ARK3 0.338 |
| 16 | 1.09e+03 | 1.09e-07 | 538.8 | 330.2 | 19 % | fair | SSPRK3 0.00962 | ARK3 0.381 |
| 32 | 545 | 1.53e-08 | 1094 | 324.3 | 9 % | fair | SSPRK3 0.0195 | ARK3 0.39 |
| 64 | 272 | 1.58e-09 | 2173 | 324.3 | 5 % | fair | SSPRK3 0.0388 | ARK3 0.358 |
| 128 | 136 | 1.18e-10 | 4331 | 290.3 | 2 % | fair | ARK3-NI 0.0736 | ARK3 0.297 |
| 256 | 68.1 | 6.72e-12 | 8647 | 273.4 | 1 % | fair | ARK3-NI 0.0564 | BDF4 0.265 |

**Hot spot spreading by nonlinear conduction, n = 1, M = 2048** (T = 0.1, h_RK3 = 1.371e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.82e+04 | 1.28e-05 | 52.99 | 339.9 | 75 % | flag (start ≥ 25 %) | SSPRK3 0.000231 | ROS3P 0.115 |
| 8 | 9.12e+03 | 6.46e-07 | 246 | 325.8 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.00107 | ROS3P 0.188 |
| 16 | 4.56e+03 | 1.09e-07 | 523.1 | 317 | 19 % | fair | SSPRK3 0.00227 | ARK3 0.32 |
| 32 | 2.28e+03 | 1.53e-08 | 1062 | 311.8 | 9 % | fair | SSPRK3 0.0046 | ARK3 0.395 |
| 64 | 1.14e+03 | 1.58e-09 | 2108 | 311.8 | 5 % | fair | SSPRK3 0.00914 | ARK3 0.362 |
| 128 | 570 | 1.18e-10 | 4200 | 279.2 | 2 % | fair | SSPRK3 0.0182 | ARK3 0.301 |
| 256 | 285 | 6.32e-12 | 8385 | 262.8 | 1 % | fair | SSPRK3 0.0363 | BDF4 0.258 |

**Low-Mach heated gas (temperature equation), n = 0.7, M = 256** (T = 0.5, h_RK3 = 0.125)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 5.39e-05 | 111.3 | 199.8 | 75 % | rejected regime | — | — |
| 8 | 0.5 | 3e-06 | 123.1 | 176.4 | 38 % | flag (start ≥ 25 %) | SDIRK3 0.0316 | SSPRK3 0.741 |
| 16 | 0.25 | 1.88e-06 | 291.2 | 156.9 | 19 % | fair | EXPRB43 0.0602 | SSPRK3 **LOSS 1.48** |
| 32 | 0.125 | 2.91e-07 | 570.3 | 153.5 | 9 % | fair | EXPRB43 0.0589 | SSPRK3 **LOSS 1.52** |
| 64 | 0.0625 | 1.92e-08 | 1008 | 153.5 | 5 % | fair | EXPRB43 0.0471 | SSPRK3 **LOSS 1.07** |
| 128 | 0.0312 | 7.73e-10 | 1777 | 153.5 | 2 % | fair | EXPRB43 0.0354 | SSPRK3 0.643 |
| 256 | 0.0156 | 3.11e-11 | 3321 | 133.6 | 1 % | fair | SDIRK3 0.0284 | SSPRK3 0.41 |

**Low-Mach heated gas (temperature equation), n = 0.7, M = 512** (T = 0.5, h_RK3 = 0.125)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 5.37e-05 | 276.2 | 220 | 75 % | rejected regime | — | — |
| 8 | 0.5 | 2.94e-06 | 268.8 | 195.7 | 38 % | flag (start ≥ 25 %) | EXPRB43 0.0493 | SSPRK3 0.766 |
| 16 | 0.25 | 1.87e-06 | 1783 | 175.4 | 19 % | fair | EXPRB43 0.182 | SSPRK3 **LOSS 5.04** |
| 32 | 0.125 | 2.91e-07 | 654.9 | 171.9 | 9 % | fair | EXPRB43 0.0327 | SSPRK3 **LOSS 1.75** |
| 64 | 0.0625 | 1.92e-08 | 1158 | 171.9 | 5 % | fair | EXPRB43 0.0259 | SSPRK3 **LOSS 1.23** |
| 128 | 0.0312 | 7.84e-10 | 2049 | 171.9 | 2 % | fair | EXPRB43 0.0195 | SSPRK3 0.745 |
| 256 | 0.0156 | 3.11e-11 | 3816 | 149.2 | 1 % | fair | EXPRB43 0.0159 | SSPRK3 0.471 |

**Low-Mach heated gas (temperature equation), n = 0.7, M = 1024** (T = 0.5, h_RK3 = 0.001592)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 78.5 | 5.38e-05 | 569.1 | 229.6 | 75 % | rejected regime | — | — |
| 8 | 39.2 | 2.32e-06 | 945 | 206.3 | 38 % | rejected regime | — | — |
| 16 | 19.6 | 1.87e-06 | 2764 | 186.9 | 19 % | fair | SDIRK3 0.561 | ARK3 **LOSS 4.12** |
| 32 | 9.81 | 2.91e-07 | 1050 | 183.6 | 9 % | fair | SDIRK3 0.121 | ARK3 0.8 |
| 64 | 4.91 | 1.92e-08 | 1284 | 183.6 | 5 % | fair | SDIRK3 0.0741 | SSPRK3 0.679 |
| 128 | 2.45 | 7.84e-10 | 2258 | 183.6 | 2 % | fair | SDIRK3 0.0511 | SSPRK3 0.821 |
| 256 | 1.23 | 3.11e-11 | 4206 | 158.6 | 1 % | fair | SDIRK3 0.0341 | SSPRK3 0.52 |

**Low-Mach heated gas (temperature equation), n = 0.7, M = 2048** (T = 0.5, h_RK3 = 0.001351)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 92.5 | 5.35e-05 | 504.1 | 588.2 | 75 % | rejected regime | — | — |
| 8 | 46.2 | 2.34e-06 | 1162 | 263.3 | 38 % | rejected regime | — | — |
| 16 | 23.1 | 1.86e-06 | 2711 | 240.5 | 19 % | fair | SSPRK3 0.327 | ARK3 **LOSS 3.31** |
| 32 | 11.6 | 2.92e-07 | 1355 | 236.6 | 9 % | fair | SDIRK3 0.114 | ARK3 0.846 |
| 64 | 5.78 | 1.93e-08 | 1951 | 236.6 | 5 % | fair | SDIRK3 0.0807 | ETDRK4 0.6 |
| 128 | 2.89 | 7.84e-10 | 2983 | 236.6 | 2 % | fair | SDIRK3 0.0481 | ETDRK4 0.415 |
| 256 | 1.45 | 3.11e-11 | 5556 | 203.8 | 1 % | fair | SDIRK3 0.0329 | SSPRK3 0.65 |

**Low-Mach heated gas (temperature equation), n = 1, M = 256** (T = 0.5, h_RK3 = 0.125)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 3.46e-05 | 39.1 | 199.8 | 75 % | flag (start ≥ 25 %) | EXPRB43 0.0205 | SSPRK3 0.588 |
| 8 | 0.5 | 2.92e-06 | 123.1 | 176.4 | 38 % | flag (start ≥ 25 %) | SDIRK3 0.0318 | SSPRK3 0.741 |
| 16 | 0.25 | 1.84e-06 | 291.2 | 156.9 | 19 % | fair | EXPRB43 0.0595 | SSPRK3 **LOSS 1.48** |
| 32 | 0.125 | 2.86e-07 | 570.3 | 153.5 | 9 % | fair | EXPRB43 0.0586 | SSPRK3 **LOSS 1.52** |
| 64 | 0.0625 | 1.89e-08 | 1015 | 153.5 | 5 % | fair | EXPRB43 0.0473 | SSPRK3 **LOSS 1.08** |
| 128 | 0.0312 | 7.69e-10 | 1783 | 153.5 | 2 % | fair | EXPRB43 0.0355 | SSPRK3 0.649 |
| 256 | 0.0156 | 3.07e-11 | 3321 | 133.6 | 1 % | fair | SDIRK3 0.0284 | SSPRK3 0.411 |

**Low-Mach heated gas (temperature equation), n = 1, M = 512** (T = 0.5, h_RK3 = 0.004673)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 26.8 | 5.31e-05 | 264 | 220 | 75 % | rejected regime | — | — |
| 8 | 13.4 | 2.79e-06 | 268.8 | 195.7 | 38 % | flag (start ≥ 25 %) | EXPRB43 0.0431 | ARK3 0.522 |
| 16 | 6.69 | 1.84e-06 | 1164 | 175.4 | 19 % | fair | EXPRB43 0.118 | SSPRK3 **LOSS 2.2** |
| 32 | 3.34 | 2.86e-07 | 654.9 | 171.9 | 9 % | fair | EXPRB43 0.0327 | SSPRK3 **LOSS 1.23** |
| 64 | 1.67 | 1.89e-08 | 1166 | 171.9 | 5 % | fair | EXPRB43 0.0261 | SSPRK3 **LOSS 1.24** |
| 128 | 0.836 | 7.7e-10 | 2049 | 171.9 | 2 % | fair | EXPRB43 0.0195 | SSPRK3 0.745 |
| 256 | 0.418 | 3.07e-11 | 3816 | 149.2 | 1 % | fair | EXPRB43 0.0159 | SSPRK3 0.472 |

**Low-Mach heated gas (temperature equation), n = 1, M = 1024** (T = 0.5, h_RK3 = 0.003876)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 32.2 | 5.31e-05 | 510.9 | 229.6 | 75 % | rejected regime | — | — |
| 8 | 16.1 | 2.17e-06 | 914.7 | 206.3 | 38 % | rejected regime | — | — |
| 16 | 8.06 | 1.82e-06 | 2635 | 186.9 | 19 % | fair | SDIRK3 0.532 | ARK3 **LOSS 3.93** |
| 32 | 4.03 | 2.86e-07 | 1026 | 183.6 | 9 % | fair | SDIRK3 0.119 | ARK3 0.782 |
| 64 | 2.02 | 1.89e-08 | 1284 | 183.6 | 5 % | fair | SDIRK3 0.0707 | SSPRK3 0.475 |
| 128 | 1.01 | 7.7e-10 | 2258 | 183.6 | 2 % | fair | SDIRK3 0.0509 | SSPRK3 0.813 |
| 256 | 0.504 | 3.07e-11 | 4206 | 158.6 | 1 % | fair | SDIRK3 0.0341 | SSPRK3 0.521 |

**Low-Mach heated gas (temperature equation), n = 1, M = 2048** (T = 0.5, h_RK3 = 0.001748)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 71.5 | 5.28e-05 | 531.5 | 542.5 | 75 % | rejected regime | — | — |
| 8 | 35.8 | 2.18e-06 | 1166 | 263.3 | 38 % | rejected regime | — | — |
| 16 | 17.9 | 1.81e-06 | 3029 | 240.5 | 19 % | fair | SSPRK3 0.257 | ARK3 **LOSS 3.7** |
| 32 | 8.94 | 2.86e-07 | 1324 | 236.6 | 9 % | fair | SSPRK3 0.112 | ARK3 0.832 |
| 64 | 4.47 | 1.9e-08 | 1919 | 236.6 | 5 % | fair | SDIRK3 0.075 | ETDRK4 0.571 |
| 128 | 2.23 | 7.7e-10 | 2983 | 236.6 | 2 % | fair | SDIRK3 0.048 | ETDRK4 0.408 |
| 256 | 1.12 | 3.07e-11 | 5556 | 203.8 | 1 % | fair | SDIRK3 0.0329 | SSPRK3 0.462 |

**Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 256** (T = 1, h_RK3 = 0.001934)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 129 | 4.38e-06 | 229.1 | 861.8 | 75 % | rejected regime | — | — |
| 8 | 64.6 | 2.07e-06 | 1811 | 266.3 | 38 % | rejected regime | — | — |
| 16 | 32.3 | 2.93e-07 | 658.8 | 178.5 | 19 % | fair | SDIRK3 0.0933 | ARK3 **LOSS 1.18** |
| 32 | 16.2 | 4e-09 | 936.7 | 144.4 | 9 % | fair | SDIRK3 0.0453 | SSPRK3 0.578 |
| 64 | 8.08 | 3e-10 | 1338 | 137.3 | 5 % | fair | SDIRK3 0.0303 | SSPRK3 0.527 |
| 128 | 4.04 | 1.47e-10 | 1771 | 130.2 | 2 % | fair | SDIRK3 0.0319 | SSPRK3 0.549 |

**Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 512** (T = 1, h_RK3 = 0.0005028)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 497 | 4.38e-06 | 242.5 | 1008 | 75 % | rejected regime | — | — |
| 8 | 249 | 3.17e-06 | 1761 | 302.6 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.262 | ARK3 **LOSS 6.32** |
| 16 | 124 | 2.93e-07 | 778.5 | 202.4 | 19 % | fair | SDIRK3 0.103 | ARK3 **LOSS 1.23** |
| 32 | 62.2 | 4e-09 | 1108 | 164.8 | 9 % | fair | SDIRK3 0.0468 | ARK3 0.412 |
| 64 | 31.1 | 2.75e-10 | 1591 | 156.4 | 5 % | fair | SDIRK3 0.0318 | EXPRB43 0.258 |
| 128 | 15.5 | 1.44e-10 | 2105 | 148.1 | 2 % | fair | SDIRK3 0.0348 | SSPRK3 0.31 |

**Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 1024** (T = 1, h_RK3 = 0.0001259)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.99e+03 | 4.38e-06 | 272.4 | 1091 | 75 % | rejected regime | — | — |
| 8 | 993 | 3.15e-06 | 2046 | 351.4 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.0742 | ARK3 **LOSS 6.21** |
| 16 | 497 | 2.91e-07 | 1018 | 247.4 | 19 % | fair | SSPRK3 0.0369 | ARK3 **LOSS 1.36** |
| 32 | 248 | 6.08e-09 | 1430 | 210.1 | 9 % | fair | SSPRK3 0.0517 | ARK3 0.518 |
| 64 | 124 | 2.75e-10 | 1942 | 183.1 | 5 % | fair | SDIRK3 0.0386 | EXPRB43 0.271 |
| 128 | 62.1 | 1.44e-10 | 2567 | 172.9 | 2 % | fair | SDIRK3 0.042 | EXPRB43 0.306 |

**Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 2048** (T = 1, h_RK3 = 3.147e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 7.94e+03 | 4.38e-06 | 317.6 | 1319 | 75 % | rejected regime | — | — |
| 8 | 3.97e+03 | 3.17e-06 | 2717 | 576.5 | 38 % | flag (start ≥ 25 %) | SSPRK3 0.0243 | ARK3 **LOSS 3.34** |
| 16 | 1.99e+03 | 2.91e-07 | 1221 | 397.8 | 19 % | fair | SSPRK3 0.0109 | ARK3 **LOSS 1.41** |
| 32 | 993 | 5.11e-09 | 1693 | 249.5 | 9 % | fair | SSPRK3 0.0151 | ARK3 0.5 |
| 64 | 497 | 3.79e-10 | 2480 | 244.4 | 5 % | fair | SSPRK3 0.0221 | EXPRB43 0.363 |
| 128 | 248 | 1.39e-10 | 3237 | 213.1 | 2 % | fair | SSPRK3 0.0289 | EXPRB43 0.373 |

**Transport by a varying velocity with nonlinear diffusion, n = 3, M = 256** (T = 1, h_RK3 = 0.0003213)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 778 | 5.55e-07 | 552.6 | 1741 | 75 % | rejected regime | — | — |
| 8 | 389 | 5.38e-07 | 1810 | 548 | 38 % | rejected regime | — | — |
| 16 | 194 | 1.88e-07 | 2841 | 178.5 | 19 % | rejected regime | — | — |
| 32 | 97.2 | 4.24e-08 | 1916 | 144.4 | 9 % | fair | SDIRK3 0.115 | ARK3 0.757 |
| 64 | 48.6 | 1.9e-09 | 2023 | 137.3 | 5 % | fair | SDIRK3 0.0513 | ARK3 0.278 |
| 128 | 24.3 | 1.56e-10 | 2456 | 130.2 | 2 % | fair | SDIRK3 0.0348 | SSPRK3 0.257 |
| 256 | 12.2 | 1.38e-10 | 3551 | 94.61 | 1 % | fair | SDIRK3 0.0484 | SSPRK3 0.371 |

**Transport by a varying velocity with nonlinear diffusion, n = 3, M = 512** (T = 1, h_RK3 = 7.774e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 3.22e+03 | 6.29e-07 | 657.8 | 2030 | 75 % | rejected regime | — | — |
| 8 | 1.61e+03 | 6.17e-07 | 1636 | 1015 | 38 % | rejected regime | — | — |
| 16 | 804 | 2.21e-07 | 4386 | 202.4 | 19 % | rejected regime | — | — |
| 32 | 402 | 6.28e-08 | 3442 | 164.8 | 9 % | fair | SSPRK3 0.0877 | ARK3 **LOSS 1.37** |
| 64 | 201 | 1.9e-09 | 2480 | 156.4 | 5 % | fair | SDIRK3 0.0564 | ARK3 0.299 |
| 128 | 100 | 1.49e-10 | 2939 | 148.1 | 2 % | fair | SDIRK3 0.0365 | BDF4 0.185 |
| 256 | 50.2 | 1.38e-10 | 4206 | 106.4 | 1 % | fair | SDIRK3 0.051 | BDF4 0.26 |

**Transport by a varying velocity with nonlinear diffusion, n = 3, M = 1024** (T = 1, h_RK3 = 1.907e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.31e+04 | 5.82e-07 | 1174 | 2165 | 75 % | rejected regime | — | — |
| 8 | 6.56e+03 | 5.83e-07 | 2302 | 1010 | 38 % | rejected regime | — | — |
| 16 | 3.28e+03 | 1.19e-07 | 4630 | 567.3 | 19 % | rejected regime | — | — |
| 32 | 1.64e+03 | 2.64e-08 | 4157 | 205.9 | 9 % | fair | SSPRK3 0.0261 | ARK3 **LOSS 1.03** |
| 64 | 819 | 1.9e-09 | 3107 | 183.1 | 5 % | fair | SSPRK3 0.0195 | BDF4 0.325 |
| 128 | 410 | 1.24e-10 | 3742 | 172.9 | 2 % | fair | SSPRK3 0.0234 | BDF4 0.217 |
| 256 | 205 | 1.38e-10 | 5129 | 122.2 | 1 % | fair | SSPRK3 0.0321 | BDF4 0.305 |

**Transport by a varying velocity with nonlinear diffusion, n = 3, M = 2048** (T = 1, h_RK3 = 4.729e-06)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 5.29e+04 | 3.04e-07 | 982.6 | 3088 | 75 % | rejected regime | — | — |
| 8 | 2.64e+04 | 2.88e-07 | 2403 | 1927 | 38 % | rejected regime | — | — |
| 16 | 1.32e+04 | 9.62e-08 | 5631 | 1233 | 19 % | rejected regime | — | — |
| 32 | 6.61e+03 | 2.26e-08 | 5630 | 361.7 | 9 % | fair | SSPRK3 0.00874 | ARK3 **LOSS 1.15** |
| 64 | 3.3e+03 | 1.77e-09 | 4173 | 252.1 | 5 % | fair | SSPRK3 0.00647 | ARK3 0.358 |
| 128 | 1.65e+03 | 1.23e-10 | 4631 | 213.1 | 2 % | fair | SSPRK3 0.00718 | BDF4 0.215 |
| 256 | 826 | 2.69e-10 | 6842 | 183.4 | 1 % | fair | SSPRK3 0.0106 | BDF4 0.379 |

**Viscous Burgers, decaying sine wave, M = 256** (T = 1, h_RK3 = 0.002315)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 108 | 2.27e-06 | 853.8 | 2002 | 75 % | rejected regime | — | — |
| 8 | 54 | 2.26e-06 | 2083 | 668.6 | 38 % | rejected regime | — | — |
| 16 | 27 | 1.83e-06 | 2772 | 181 | 19 % | rejected regime | — | — |
| 32 | 13.5 | 1.54e-06 | 5275 | 137.1 | 9 % | fair | SDIRK3 0.476 | ARK3 **LOSS 5.68** |
| 64 | 6.75 | 5.14e-08 | 2380 | 129.7 | 5 % | fair | SDIRK3 0.0831 | SSPRK3 **LOSS 1.79** |
| 128 | 3.38 | 1.39e-09 | 2952 | 122.3 | 2 % | fair | BDF4 0.0151 | SSPRK3 0.705 |
| 256 | 1.69 | 8.73e-10 | 3668 | 85.27 | 1 % | fair | BDF4 0.0118 | SSPRK3 0.751 |
| 512 | 0.844 | 2.84e-11 | 7375 | 85.27 | 1 % | fair | SDIRK3 0.0341 | SSPRK3 0.482 |

**Viscous Burgers, decaying sine wave, M = 512** (T = 1, h_RK3 = 0.0005981)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 418 | 2.26e-06 | 819.5 | 1937 | 75 % | rejected regime | — | — |
| 8 | 209 | 2.26e-06 | 1981 | 618.6 | 38 % | rejected regime | — | — |
| 16 | 104 | 1.83e-06 | 2633 | 232.6 | 19 % | rejected regime | — | — |
| 32 | 52.2 | 1.53e-06 | 6050 | 185.4 | 9 % | fair | SDIRK3 0.563 | ARK3 **LOSS 6.14** |
| 64 | 26.1 | 5.12e-08 | 2627 | 139.3 | 5 % | fair | SDIRK3 0.0938 | ARK3 0.882 |
| 128 | 13.1 | 1.38e-09 | 3270 | 131.3 | 2 % | fair | SDIRK3 0.0469 | SSPRK3 0.641 |
| 256 | 6.53 | 7.83e-10 | 4261 | 90.86 | 1 % | fair | BDF4 0.0409 | SSPRK3 0.835 |
| 512 | 3.27 | 2.83e-11 | 8127 | 90.86 | 1 % | fair | SDIRK3 0.0357 | SSPRK3 0.53 |

**Viscous Burgers, decaying sine wave, M = 1024** (T = 1, h_RK3 = 0.000153)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.63e+03 | 2.02e-06 | 940.6 | 2417 | 75 % | rejected regime | — | — |
| 8 | 817 | 1.83e-06 | 2260 | 1179 | 38 % | rejected regime | — | — |
| 16 | 409 | 1.83e-06 | 3067 | 455.7 | 19 % | rejected regime | — | — |
| 32 | 204 | 1.53e-06 | 7809 | 260.6 | 9 % | fair | SSPRK3 0.393 | ARK3 **LOSS 6.99** |
| 64 | 102 | 5.13e-08 | 3382 | 184.1 | 5 % | fair | SDIRK3 0.102 | ARK3 **LOSS 1** |
| 128 | 51.1 | 1.38e-09 | 4002 | 155.7 | 2 % | fair | SDIRK3 0.0483 | ARK3 0.357 |
| 256 | 25.5 | 6.75e-10 | 5471 | 116.9 | 1 % | fair | SDIRK3 0.0525 | ARK3 0.385 |
| 512 | 12.8 | 2.82e-11 | 9836 | 107.2 | 1 % | fair | SDIRK3 0.0362 | SSPRK3 0.495 |

**Viscous Burgers, decaying sine wave, M = 2048** (T = 1, h_RK3 = 3.878e-05)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 6.45e+03 | 1.84e-06 | 1040 | 2933 | 75 % | rejected regime | — | — |
| 8 | 3.22e+03 | 1.83e-06 | 2487 | 1429 | 38 % | rejected regime | — | — |
| 16 | 1.61e+03 | 1.83e-06 | 3425 | 459.6 | 19 % | rejected regime | — | — |
| 32 | 806 | 1.53e-06 | 8620 | 269 | 9 % | fair | SSPRK3 0.11 | ARK3 **LOSS 4.32** |
| 64 | 403 | 5.04e-08 | 4024 | 216.9 | 5 % | fair | SSPRK3 0.0514 | ARK3 **LOSS 1.06** |
| 128 | 201 | 2.07e-09 | 4647 | 182.7 | 2 % | fair | SSPRK3 0.0593 | ARK3 0.424 |
| 256 | 101 | 6.94e-10 | 6304 | 167.2 | 1 % | fair | SDIRK3 0.0586 | ARK3 0.4 |
| 512 | 50.4 | 2.71e-11 | 1.153e+04 | 143.6 | 1 % | fair | SDIRK3 0.0403 | ARK3 0.248 |

**Viscous Burgers, steep shock, M = 512** (T = 1, h_RK3 = 0.0009009)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 24 | 46.2 | 1.28e-06 | 2722 | 186.2 | 12 % | fair | ETDRK4 0.227 | ARK3 **LOSS 2.34** |
| 32 | 34.7 | 3.2e-07 | 2305 | 161.5 | 9 % | fair | ETDRK4 0.162 | ARK3 **LOSS 1.25** |
| 48 | 23.1 | 4.28e-08 | 2530 | 147.4 | 6 % | fair | SDIRK3 0.112 | SSPRK3 0.747 |
| 64 | 17.3 | 1.07e-08 | 2763 | 139.3 | 5 % | fair | SDIRK3 0.0829 | SSPRK3 0.815 |

**Viscous Burgers, steep shock, M = 1024** (T = 1, h_RK3 = 0.00023)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 24 | 181 | 1.28e-06 | 3282 | 219.4 | 12 % | fair | SSPRK3 0.248 | ARK3 **LOSS 2.49** |
| 32 | 136 | 3.2e-07 | 2801 | 196.9 | 9 % | fair | SDIRK3 0.181 | ARK3 **LOSS 1.34** |
| 48 | 90.6 | 4.29e-08 | 3073 | 184.4 | 6 % | fair | SDIRK3 0.115 | ARK3 0.748 |
| 64 | 67.9 | 1.07e-08 | 3355 | 168.5 | 5 % | fair | SDIRK3 0.0851 | ARK3 0.514 |

**Zeldovich combustion front, M = 256** (T = 0.5, h_RK3 = 0.008772)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 14.2 | 2.73e-05 | 425.3 | 1190 | 75 % | rejected regime | — | — |
| 6 | 9.5 | 5.74e-06 | 866.6 | 682.7 | 50 % | rejected regime | — | — |
| 8 | 7.12 | 2.26e-05 | 2834 | 583.1 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.313 | SSPRK3 **LOSS 14.9** |
| 12 | 4.75 | 3.34e-06 | 1271 | 397.8 | 25 % | flag (start ≥ 25 %) | ETDRK4 0.108 | SSPRK3 **LOSS 6.48** |
| 16 | 3.56 | 8.35e-07 | 1404 | 358 | 19 % | fair | ETDRK4 0.104 | SSPRK3 **LOSS 4.47** |
| 32 | 1.78 | 2.86e-08 | 2217 | 299 | 9 % | fair | SDIRK3 0.0882 | SSPRK3 **LOSS 2.28** |
| 128 | 0.445 | 3.08e-11 | 6117 | 264.9 | 2 % | fair | ARK3-NI 0.0333 | SSPRK3 0.641 |

**Zeldovich combustion front, M = 1024** (T = 0.5, h_RK3 = 0.0004757)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 4 | 263 | 2.71e-05 | 597.6 | 1674 | 75 % | rejected regime | — | — |
| 6 | 175 | 5.71e-06 | 1369 | 1040 | 50 % | rejected regime | — | — |
| 8 | 131 | 2.21e-05 | 4923 | 921.7 | 38 % | flag (start ≥ 25 %) | ETDRK4 0.367 | ARK3 **LOSS 5.55** |
| 12 | 87.6 | 3.27e-06 | 2189 | 618.1 | 25 % | flag (start ≥ 25 %) | ETDRK4 0.137 | ARK3 **LOSS 1.28** |
| 16 | 65.7 | 8.17e-07 | 2417 | 576.5 | 19 % | fair | ETDRK4 0.121 | ARK3 0.886 |
| 32 | 32.8 | 2.8e-08 | 3867 | 483.8 | 9 % | fair | ETDRK4 0.121 | SSPRK3 **LOSS 1.17** |
| 128 | 8.21 | 3.04e-11 | 1.049e+04 | 426.6 | 2 % | fair | ARK3-NI 0.0349 | SSPRK3 **LOSS 1.09** |

**Zeldovich combustion front, stiff reaction r = 40, M = 256** (T = 0.5, h_RK3 = 0.007812)

| Nt | Δt/h_RK3 | err L2 | cost (no start) | start | start share (steps) | rung | lowest ratio (most favourable comparator) | ratio vs strongest competitor |
|---|---|---|---|---|---|---|---|---|
| 16 | 4 | 2.31e-05 | 7052 | 603 | 19 % | fair | ETDRK4 0.443 | SSPRK3 **LOSS 31** |
| 20 | 3.2 | 8.03e-06 | 3280 | 558.2 | 15 % | fair | ETDRK4 0.175 | SSPRK3 **LOSS 10** |
| 24 | 2.67 | 3.32e-06 | 2869 | 407.8 | 12 % | fair | ETDRK4 0.142 | SSPRK3 **LOSS 6.54** |
| 32 | 2 | 8.18e-07 | 2964 | 377.9 | 9 % | fair | ETDRK4 0.113 | SSPRK3 **LOSS 4.22** |
| 48 | 1.33 | 9.59e-08 | 3606 | 299 | 6 % | fair | SDIRK3 0.0912 | SSPRK3 **LOSS 2.5** |

## Integrity checks

- Assertions over every exact pair at every HERM rung (2816 L2 + 2811 Linf): N* meets the HERM error and equals that run's stored error — 5627 pass; N* − 1 misses — 5565 pass, plus 62 where N* − 1 is unstable. Violations: 0.
- Search files equal the records embedded in the case json: 5720 of 5720.
- All reductions (minimum, maximum) are over finite ratios only; costs at N* are positive and finite in every pair used.
- Cross-check against SUMMARY.md section 4, 10 random exact L2 pairs (seed 20261105), fields N*, N*−1, both errors, both costs, ratio, wall ratio, Linf N*, Linf ratio, compared to the printed precision (a Linf search that hit the ladder floor is printed there as a bound (≥) and has no exact pair here; that counts as agreement):
  - Fisher-KPP reaction-diffusion front, M = 1024, HERM Nt 8 vs BDF4: match (section 4: N* 27, ratio 0.71, wall 4.47, Linf ratio 0.739; recomputed ratio 0.71)
  - Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 1024, HERM Nt 16 vs SDIRK3: match (section 4: N* 73, ratio 0.136, wall 0.501, Linf ratio 0.136; recomputed ratio 0.136)
  - Viscous Burgers, steep shock, M = 512, HERM Nt 24 vs SDIRK3: match (section 4: N* 92, ratio 0.302, wall 0.35, Linf ratio 0.309; recomputed ratio 0.302)
  - Heated rod (nonlinear conduction with switched-on source), n = 3, M = 512, HERM Nt 256 vs SDIRK3: match (section 4: N* 2558, ratio 0.0858, wall 0.0842, Linf ratio 0.0964; recomputed ratio 0.0858)
  - Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 256, HERM Nt 16 vs BDF4: match (section 4: N* 67, ratio 0.321, wall 0.511, Linf ratio 0.32; recomputed ratio 0.321)
  - Hot spot spreading by nonlinear conduction, n = 1, M = 1024, HERM Nt 256 vs SSPRK3: match (section 4: N* 18268, ratio 0.154, wall 3.84, Linf ratio 0.154; recomputed ratio 0.154)
  - Heated rod (nonlinear conduction with switched-on source), n = 0.7, M = 512, HERM Nt 8 vs ARK3: match (section 4: N* 42, ratio 0.319, wall 0.951, Linf ratio 0.312; recomputed ratio 0.319)
  - Transport by a varying velocity with nonlinear diffusion, n = 0.7, M = 256, HERM Nt 32 vs ARK3-NI: match (section 4: N* 277, ratio 0.115, wall 0.11, Linf ratio 0.104; recomputed ratio 0.115)
  - Hot spot spreading by nonlinear conduction, n = 1, M = 512, HERM Nt 16 vs ROS3P: match (section 4: N* 102, ratio 0.204, wall 0.351, Linf ratio 0.217; recomputed ratio 0.204)
  - Heated rod (nonlinear conduction with switched-on source), n = 1, M = 1024, HERM Nt 16 vs ARK3-NI: match (section 4: N* 64, ratio 0.0875, wall 0.802, Linf ratio 0.103; recomputed ratio 0.0875)
- Full sweep of the same comparison over all 2362 exact L2 pairs at ok rungs: 2362 match, 0 differ.
- Identities: the strongest-competitor ratio at the chosen rung is ≥ each comparator's best ratio in that cell, and allowing flagged rungs never raises it — 457 checks pass, 0 fail.
- Comparator EXPRB43 has no runs and no search file in 4 cells (low-Mach heated gas, n = 0.7 and n = 1, M = 1024 and 2048); 408 + 4 missing = the 412 search files.
- (case, M) cells with no fair rung holding an exact pair: 0.

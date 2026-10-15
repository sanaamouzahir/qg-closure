# E31 DXA: grid differences, fine grid restricted to the coarse grid vs the coarse grid

Both RK3 h/4 references, same reconstruction; the fine state conservatively averaged (2x2x2) to the coarse grid; the coarse reference interpolated linearly in time to the fine time (nearest saved state beside it; hot bump: exact times). Relative L2 per conserved variable; scheme norm = the norm of every E31 error (coarse scales). e_ref = the coarse reference's temporal error bar; ratio = scheme-norm difference / e_ref.

## KHr: not computed yet

## B2: not computed yet

## Taylor-Green, 128^3 restricted to 64^3 (existing references) (TGVr_128 -> TGVr_64)

t0 fine 1.200025024, h fine 0.000102; t0 coarse 1.200002503, h coarse 0.00040802.

### linear upwind-5

| c fine | t | scheme norm (used) | nearest (offset) | rho | rho u | rho v | rho w | E | e_ref (src) | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.200025 | 0.00096 (interp) | 0.00096 (2.3e-05) | 0.000152 | 0.00217 | 0.00362 | 0.00588 | 0.000148 | 2.8e-12 (stage-0 at T) | 3.43e+08 |
| 100 | 1.210225 | 0.000989 (interp) | 0.000989 (2.2e-05) | 0.000152 | 0.00222 | 0.00377 | 0.00602 | 0.000147 | 2.8e-12 (stage-0 at T) | 3.53e+08 |
| 200 | 1.2204249 | 0.00102 (interp) | 0.00102 (2.2e-05) | 0.000157 | 0.00225 | 0.00392 | 0.00619 | 0.000153 | 2.8e-12 (stage-0 at T) | 3.64e+08 |
| 300 | 1.2306248 | 0.00105 (interp) | 0.00105 (2.1e-05) | 0.00016 | 0.0023 | 0.00408 | 0.00637 | 0.000156 | 2.8e-12 (stage-0 at T) | 3.76e+08 |
| 400 | 1.2408247 | 0.00109 (interp) | 0.00109 (2.1e-05) | 0.000161 | 0.00235 | 0.00425 | 0.00656 | 0.000156 | 2.8e-12 (stage-0 at T) | 3.89e+08 |
| 500 | 1.2510247 | 0.00113 (interp) | 0.00113 (2e-05) | 0.000165 | 0.0024 | 0.00443 | 0.00676 | 0.000158 | 2.8e-12 (stage-0 at T) | 4.03e+08 |
| 600 | 1.2612246 | 0.00117 (interp) | 0.00117 (2e-05) | 0.00017 | 0.00247 | 0.00462 | 0.00696 | 0.000161 | 2.8e-12 (stage-0 at T) | 4.18e+08 |
| 700 | 1.2714245 | 0.00121 (interp) | 0.00121 (1.9e-05) | 0.000176 | 0.00254 | 0.00481 | 0.00718 | 0.000164 | 2.8e-12 (stage-0 at T) | 4.33e+08 |
| 800 | 1.2816244 | 0.00126 (interp) | 0.00126 (1.9e-05) | 0.000181 | 0.00261 | 0.005 | 0.0074 | 0.000168 | 2.8e-12 (stage-0 at T) | 4.49e+08 |
| 900 | 1.2918244 | 0.0013 (interp) | 0.0013 (1.8e-05) | 0.000186 | 0.0027 | 0.00519 | 0.00764 | 0.000172 | 2.8e-12 (stage-0 at T) | 4.65e+08 |
| 1000 | 1.3020243 | 0.00135 (interp) | 0.00135 (1.8e-05) | 0.00019 | 0.00278 | 0.00537 | 0.00789 | 0.000175 | 2.8e-12 (stage-0 at T) | 4.82e+08 |
| 1100 | 1.3122242 | 0.00139 (interp) | 0.00139 (1.8e-05) | 0.000195 | 0.00287 | 0.00556 | 0.00814 | 0.000179 | 2.8e-12 (stage-0 at T) | 4.98e+08 |
| 1200 | 1.3224241 | 0.00144 (interp) | 0.00144 (1.7e-05) | 0.0002 | 0.00297 | 0.00575 | 0.00839 | 0.000184 | 2.8e-12 (stage-0 at T) | 5.15e+08 |

Identity (restriction preserves mass and E_total): max relative 2.1426716380503761e-16.

## H1: not computed yet

## Q1a: not computed yet

## HOT: not computed yet


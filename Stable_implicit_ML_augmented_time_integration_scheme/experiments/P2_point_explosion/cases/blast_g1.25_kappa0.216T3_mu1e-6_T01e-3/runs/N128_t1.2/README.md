# blast_g1.25_kappa0.216T3_mu1e-6_T01e-3 / N128_t1.2

| | |
|---|---|
| case | `blast_g1.25_kappa0.216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N128_t1.2`: N = 128^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_g125` (this run = the lane at 128^3; `LANE = "C3_g125"` kept, as Q1_128 kept "Q1") |
| gamma, R | 1.25, 0.8 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_g125_128.json` |
| 64^3 reference | [`../N64_t1.2/README.md`](../N64_t1.2/README.md) (job 23691655) |

**What it is.** The one change vs N64_t1.2: grid 64^3 -> 128^3.
Question: is the 64^3 stiffness ratio lambda_diff/lambda_ac (c_v) of 4.6-5.3 over t = 0.5-1.2 physical?
Physical (grid law): the ratio about doubles (lambda_diff ~ dx^-2, lambda_ac ~ dx^-1), and centre rho, T, alpha converge.
Resolution-controlled: min rho and max alpha change strongly with the grid.
The same test Q1 (Qgauss_P1.646e-3) and Q10 passed.

## Files (real copies of `../N64_t1.2/`)
- `build_case.py`, `preflight.py`, `diagnostics.py`: byte copies of N64_t1.2's (they already carry the 128^3 expectations:
  heat_cp first dt 5.65e-5).
- `setup/case_C3_g125_{32,64,128}.json`, `setup/numerical_setup.json`: byte copies of N64_t1.2's setup.
  `case_C3_g125_128.json` vs `_64.json` differ only in `domain/{x,y,z}/cells` (64 -> 128), `general/case_name` and the
  historical `general/save_path` (./results_64 -> ./results_128; overridden at runtime to `<run>/output`).
- `run_pilot.py`: N64_t1.2's, plus the HARDENED L018 guard from lane K0 (abort on dt_next <= 0, non-finite dt/t, or any
  non-finite field reduction).
- `P2_C3_g125_run128.slurm`: `--N 128`, L40S, `-c 8 --mem=128G -t 06:00:00`, `--wall-budget-s 19800` (5.5 h);
  `build_case.py --check` and a `cmp` of the 128 case JSON against the N64_t1.2 setup copy before the run.
- `P2_C3_g125_diag128.slurm`: diagnostics on CPU, then `compare_centre.py`.
- `compare_centre.py`: the Q1_128 template (8 centre cells, global min rho / max alpha_cv, shell means over the same
  physical bins of width 1/64 on both grids, mass in r < 0.05 / 0.10), plus a merge of both runs' `tables/diagnostics.csv`
  per output -> `tables/compare_diag_64_128.csv` (ratio c_v and its 128/64 ratio, max alpha_cv, min rho, max T, max Mach,
  shock and thermal radii, limiter counts).
- `deploy.sh`: N64_t1.2's, target `.../runs/N128_t1.2/code`.

## Expected numbers (128^3, dx = 7.8125e-3, CFL 0.5; numpy on the case IC)
- Sampled T_peak 0.9999999928. First dt 5.651403e-5 = heat (c_p) limit 0.05 dx^2 c_p/(kappa0 T_peak^3), c_p = 4.0.
  Acoustic 1.3021e-3 (x23.0).
- Steps about 4 x 1373 = 5500 if heat binds throughout. At about 145 ms/step, about 15 min. No restart chaining needed.

## Status
Code and setup prepared locally 2026-09-26. Not deployed: the ORCD socket probe (`ssh -O check orcdw`) failed.

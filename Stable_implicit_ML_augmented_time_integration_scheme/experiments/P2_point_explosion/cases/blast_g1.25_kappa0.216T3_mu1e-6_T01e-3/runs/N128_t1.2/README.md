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

## Jobs
- Deploy (2026-09-26, commit c297374 in PROVENANCE.txt): 12 files match by sha256 on both sides.
- Run 24020964 (L40S, node3007; 23 min total; simulate 1357 s). Status ok, one job, no restart needed.
  - build_case --check IDENTICAL; the 128 case byte-equals the N64_t1.2 setup copy (cmp on ORCD).
  - First dt 5.651403e-5, heat (c_p) limit (formula 5.6514035e-5). Acoustic 1.3021e-3.
  - 6088 steps to t = 1.2002433 (64^3: 1373; x4.43). Heat (c_p) binds at every step. Limiter counts 0 throughout.
  - 25 outputs finite. t=0 conversion vs the manager buffer 0.0. Wall 204 ms/step (steps >= 10). t_f 43.92 +- 0.29 ms.
- Diagnostics + compare_centre 24023651 (CPU, 32 s): 25/25 outputs finite, 0 failed checks, 0 null fields.
  Conservation (max over outputs): mass 4.4e-14, energy 2.5e-13, momentum/mass0 2.7e-20.
- runplots 24023791 (run.json by make_runjson.py + --add-setup-keys, lane C3_g125_128); check_plots PASS
  (37 png/pdf, 25+25 frames, 2 mp4 at VIDEO_FPS 2, ratio 34.56 -> 11.05, interp gaussian 45/45, defs 87/87).
- Videos copied to experiments/videos_group_meeting/blast_g1.25_kappa0.216T3_mu1e-6_T01e-3__N128_t1.2/ (sha256 equal).

## Result (64^3 -> 128^3)
- lambda_diff/lambda_ac (c_v, 3|v|max+c) at t = 1.2: 5.223 -> 11.049 (x2.115). From t = 0.45 on, x1.99-2.14.
  At t = 0 x2.000 exactly.
- The excess over 2 is explained, not unexplained: ratio128/ratio64 = 2 x (alpha ratio) / (lambda_ac ratio / 2)
  = 2 x 1.0754 / 1.0167 = 2.115 at t = 1.2 (identity holds).
- max alpha_cv 0.008415 -> 0.009049 (+7.5%) at t = 1.2. It sits in the 8 centre cells on both grids.
  Shell means over the same physical bins show the same +7.4-7.7% in every shell [0,4)/64.
  The centre is a flat plateau (rho 0.0383-0.0393 across r < 4/64 at 128^3). The +7.5% is T +2.1% (T^3 +6.4%) and rho -1.1%.
  It is not a single-cell floor effect.
- Centre-8 rho 0.03874 -> 0.03831 (-1.1%), T 0.1690 -> 0.1725 (+2.1%). min rho 0.03874 -> 0.03831.
- Verdict: the stiffness ratio follows the physical grid law (about x2). The centre quantities agree to 1-2% (rho, T),
  7.5% in alpha. Convergence is weaker than Q1 (which gave x2.001 and equal alpha).

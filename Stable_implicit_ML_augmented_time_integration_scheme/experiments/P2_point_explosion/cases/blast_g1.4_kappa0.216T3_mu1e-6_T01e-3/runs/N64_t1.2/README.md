<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.4_kappa0.216T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.4_kappa0.216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_g140` (old folder `experiments/P2_point_explosion/C3_g140/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.4, 0.7142857142857143 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_g140_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `4cd6d9d4a62224c321a9bc9f4e389d8bac9a9197` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline gas changed to gamma = 1.4 (R = 1/1.4, c_s = 1 kept), kappa0 = 0.216 held.

**Jobs.** pre-flight 23691491 (CPU 32^3, 26/26 pass); production 23691634 (L40S).

**First dt.** 1.412851e-4 (heat c_p). Heat binds at all 853 steps.

**Headline numbers.** 853 steps to t = 1.20068; lambda_diff/lambda_ac (c_v) 31.0 (t=0), 15.1 (t=0.30), 3.37 (t=1.2); min rho 0.0399; wall 20.2 ms/step; t_f 6.16 +- 0.31 ms.

## Folder guide (layout v2)
- `code/` the lane's scripts for this run (`*.py`, `*.slurm`, `deploy.sh`, `PROVENANCE.txt`). Submit the Slurm files
  from `code/` (`cd code && sbatch <file>`); logs go to `../logs/`.
- `setup/` case JSONs (bytes unchanged, sha256 pinned in run_meta), `numerical_setup.json`, and the run's
  `run_meta.json` / `conversion.json`.
- `output/` the JAX-Fluids case folder(s) with `domain/data_*.h5` and `output.log` (ORCD only).
- `snapshots/` conservative `.npy` snapshots + sidecars (ORCD; a few runs also carry a local copy).
- `tables/` step logs, timing, run summary, diagnostics csv/json.
- `plots/` runplots layout v2 (`png/`, `pdf/`, `json/`, `animation/`) and `lane_diagnostics_png/` (the lane's own
  diagnostics PNGs, PNG only).
- `logs/` Slurm logs of this run (ORCD).
- `preflight/N32/tables/preflight.json` the 32^3 CPU pre-flight.

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P2 point explosion, lane C3_g140 (kappa0 = 0.216, mu = 1.0e-6, gamma = 1.4)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`, gamma = 5/3) at 64^3 with gamma = 1.4 (the "neutral point").
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Its sec. 2 gamma = 5/3, R = 0.6 and sec. 4 mu column are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: gamma 5/3 -> 1.4, R = 1/gamma (user-approved, 2026-09-24)
- R = 1/1.4 = 0.7142857142857143, so c_s = sqrt(gamma R T_s) = 1 stays. c_v = R/(gamma-1) = 1.7857, c_p = gamma c_v = 2.5.
- p = rho R T: the p lambda's leading coefficient 0.6 -> 0.7142857142857143 (= repr(R), generated in `build_case.py`).
  p_s = 0.7143, p_0 = 7.143e-4.
- Unchanged: kappa0 = 0.216 (`"lambda T: 0.216 * T**3"`), mu = 1.0e-6, rho = 1, v = 0, T profile (T_s = 1, T_0 = 1e-3,
  r0 = 0.08, delta = 1/128), numerics (`numerical_setup.json` is a byte copy of C3_mu1em6's), end_time 1.2, save_dt 0.05.
- Case files differ from C3_mu1em6 only in `case_name`, the p-lambda coefficient, `specific_heat_ratio` (1.4) and
  `specific_gas_constant` (0.7142857142857143).

## Code changes vs `../C3_mu1em6/` (grep for 0.6, 5/3, 1.6666, c_v = 0.9, c_p = 1.5, 9e-4, 6e-4, 1.928e-3, 8.48e-5)
- `build_case.py`: `LANE = "C3_g140"`; new `GAMMA = 1.4`, `RGAS = 1.0/GAMMA`; EOS block and p-lambda coefficient
  written from them (were literals 1.6666666666666667 / 0.6).
- `preflight.py`: E_bg nominal and E0_sharp were `0.6*...` -> `RGAS*...`; IC check `p == 0.6*T` -> `p == R*T`
  (key `max_abs_p_minus_RT`, verdict `a_p_eq_RT(1e-15)`); verdict `c_their_cp_eq_1.5` renamed
  `c_their_cp_eq_gamma_R_over_gamma_m1` (the value was already CP from the JSON). New verdicts: `k_gamma_1.4`,
  `k_gamma_R_eq_1(1e-15)`, `k_plambda_coef_eq_repr_R`. dt limits, sound speed, c_v/c_p were already read from the case JSON.
- `run_pilot.py`: hard-coded `EXPECTED_S6` table (5/3 values) -> `expected_s6()` computed from CFL, c_p, kappa0, mu of
  the case (sharp spot). Everything else (T via their buffer, reduce_fn c = sqrt(gamma p/rho), alpha_cv/cp, limits) was
  already parameterized from the case JSON.
- `diagnostics.py`: hard-coded `EXPECTED_FIRST_DT` (8.48e-5) -> CFL*0.1*dx^2*c_p/kappa0 from run_meta; comments on
  p0 / E_bg and the pressure-jump convention string (was the literal 1.2e-3 = 2 p0 at 5/3) now state/compute the 1.4 values.
  Primitives (p = (gamma-1)(E - ke), T = p/(rho R), c = sqrt(gamma R T)), energy partition, lambda_diff and dt limits
  were already read from run_meta (gamma, R, c_v, c_p).
- Slurm files renamed `P2_C3_g140_*.slurm` (job names `p2_C3g140_*`, lane path); `deploy.sh` target path.
  No other changes.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected numbers (hand-verified 2026-09-24; CFL 0.5 incl.; grid-sampled at the cell centres)
- beta = kappa0/(r0 c_v) = 1.512. alpha_cp,s = kappa0/c_p = 0.0864, alpha_cv,s = 0.1210.
- E0 = (p_s - p_0)/(gamma-1)(4/3) pi r0^3 = 3.826e-3 (sharp); tanh adds pi^2 delta^2/(4 r0^2) = 2.35%.
  Background thermal energy p_0/(gamma-1) = 1.786e-3 (unit box).
- Strong-shock compression (gamma+1)/(gamma-1) = 6 (reference only; no exact comparison in this lane).

| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 5.6514e-4 | 1.4129e-4 | 3.5321e-5 |
| heat dt (c_v) | 4.0367e-4 | 1.0092e-4 | 2.5230e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 9.22 | 18.43 | 36.86 |
| lambda_diff/lambda_ac (c_v) | 15.5 | 31.0 | 61.9 |
| E0 excl. background (grid sum) | 3.837e-3 | 3.919e-3 | 3.916e-3 |

Heat (c_p) binds at t = 0. Risk: interior emptying is stronger than at 5/3 (rho ~ r^7.5 near the centre in the
inviscid limit), so alpha_cv = kappa T^3/(rho c_v) may spike and collapse dt. Watch min rho, max T, max alpha_cv, dt.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g140/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23691491 (CPU, 32^3, node3114): all 26 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL.
  Deploy: sha256 of all 12 files identical local vs remote.
  - Constants: gamma = 1.4, gamma*R = 1.0 exactly, p-lambda coefficient = repr(R) = 0.7142857142857143, c_s(T_s) = 1.0.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly;
    p - R T = 0; v = 0; T field vs numpy analytic 3.9e-16. E_thermal total 5.6225e-3 = E0 3.8368e-3 + background 1.7857e-3.
    E0 vs sharp sphere 3.8259e-3: +0.28% (as at 5/3, +0.3%).
  - First dt 5.65143e-4 = heat (c_p) limit, rel 2.5e-15 vs the formula (hand value 5.6514e-4). Acoustic 5.2083e-3 (x9.22),
    viscous 104.63, heat (c_v) 4.0367e-4. Dt stored after step 1 matches the formula to 2.7e-15.
  - 20 RK3 steps, finite (t = 1.504e-2). Mass rel -2.2e-16, energy (incl. background) rel -6.2e-16, momentum/mass0 < 3e-20.
    Limiter counts 0 in all 60 stages and at t=0. min p over stages = p_0 = 7.1429e-4. After 20 steps: max T 0.794,
    min rho 0.766, max Mach 0.372, dt 1.07e-3.
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 9.4e-15; least-squares dt equals the
    stepper's dt to 3.9e-16. Wrapper counters non-None for both limiters. f eager vs jit 1.4e-15. jvp finite (norm 1.46e4).
- 64^3 production job 23691634 (L40S, node3002, 1 min 52 s total; simulate 74.2 s). Status ok. 853 steps to
  t = 1.20068 (C3_mu1em6: 430). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 of 286 consistency checks failed.
  - First dt 1.412851e-4, heat (c_p) limit. Sharp-spot formula 1.412851e-4; rel 1.2e-7 = 3(1 - Tmax), Tmax = 0.99999996.
    Acoustic 2.6042e-3 (x18.4), viscous 26.16, heat (c_v) 1.0092e-4.
  - Heat (c_p) binds at ALL 853 steps (C3_mu1em6: heat to step 383, acoustic from t = 0.821). Viscous never binds.
  - dt: 1.41e-4 -> 6.6e-4 (t=0.05) -> 1.16e-3 (0.20) -> dip to 5.03e-4 (t = 0.306, step 441) -> 2.0e-3 (0.5) -> 3.56e-3 (1.2).
    The dip coincides with the centre emptying: min rho 0.0399 (t = 0.296, centre cell r = 0.0135), max alpha_cv 0.0340
    there (T = 0.226). No collapse: dt recovers from t = 0.31. (C3_mu1em6: no such dip before t = 0.37.)
  - lambda_diff/lambda_ac (c_v): 31.0 (t=0), 6.40 (0.05), 4.14 (0.10), 5.64 (0.20), 15.1 (0.30), 4.35 (0.50), 3.48 (0.80),
    3.37 (1.2). c_p version: 22.1, 4.57, 2.95, 4.03, 10.8, 3.11, 2.48, 2.41. alpha max at the centre cell (r = 0.0135)
    except t = 0.10-0.25 and 0.40-0.45 (shell r = 0.026-0.064).
  - Extremes: max rho 3.72 (t = 0.95, r = 0.330); 3.58 at t = 0.5 (r = 0.250). Min rho 0.0399 (t = 0.296, centre); 0.0463 at t = 1.2.
    Max T 0.206 (t=0.5), 0.122 (1.2). Max Mach 1.57 (t = 0.45); 1.46 at t = 1.2. Min p = p_0 = 7.143e-4 at every output.
  - Fronts: pressure-jump radius 0.285 (t=0.5), 0.392 (1.2); max-|drho/dr| (neg) radius 0.273 / 0.383.
    Thermal front (T = 0.1) 0.198 (t=0.5), 0.200 (1.2); present at every output.
  - Energy: E0 (thermal minus background, t=0) 3.919e-3. Kinetic 7.81e-4 at t = 0.5 (19.9% of E0), 7.76e-4 at 1.2.
    Thermal minus background 3.138e-3 (t=0.5). Thermal + kinetic - background = 3.919e-3 at every output (identity holds).
  - Conservation (max over outputs): mass 8.3e-15, energy (incl. background) 3.6e-14, momentum/mass0 < 1.5e-19.
  - Limiter counts zero at every step (all 3 RK stages). Min p over all stages 7.143e-4; min rho over all stages 0.03987.
  - Sphericity (14 rays, max/min): t=0.5 thermal 1.033, rho peak 1.015, p jump 1.032; t=1.2 thermal 1.002, rho peak 1.011, p jump 1.017.
  - Wall 20.2 ms per step (steps >= 10). t_f (E1 wrapper, limiters in the graph, t = 0.500) 6.16 +- 0.31 ms.
  - Field dt vs JAX-Fluids dt_next <= 6.4e-14; h5 T vs p/(rho R) <= 5.2e-16.
  - Max T over post-step states 1.0000129 (step 3; 4 steps above 1). C3_mu1em6 shows the same: 1.0000146 (step 1).
  - Max rho per output computed separately from the snapshots with numpy (not a diagnostics.csv column), both lanes.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.25_kappa0.216T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.25_kappa0.216T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_g125` (old folder `experiments/P2_point_explosion/C3_g125/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.25, 0.8 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_g125_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `30698a521389aa67d084ede98963d14050ed7d84` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline gas changed to gamma = 1.25 (R = 0.8 = 1/gamma, c_s = 1 kept), kappa0 = 0.216 held (beta 0.84).

**Jobs.** pre-flight 23691213 (CPU 32^3, 23/23 pass); production 23691655 (L40S).

**First dt.** 2.260562e-4 (heat c_p). Heat binds at every step.

**Headline numbers.** 1373 steps to t = 1.20164; lambda_diff/lambda_ac (c_v) 17.3 (t=0), peak 27.8 (t=0.25), 5.22 (t=1.2); min rho 0.0251; wall 21.0 ms/step; t_f 6.33 +- 0.29 ms.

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

# P2 point explosion, lane C3_g125 (kappa0 = 0.216, mu = 1.0e-6, gamma = 1.25)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`) at 64^3 with gamma = 5/3 -> 1.25 (user-approved, 2026-09-24).
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Its sec. 2 gas constants (gamma = 5/3, R = 0.6) and the sec. 4 mu column are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: the gas
| quantity | C3_mu1em6 | C3_g125 |
|---|---|---|
| gamma | 5/3 | 1.25 |
| R | 0.6 | 0.8 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1 is kept) |
| c_v = R/(gamma-1) | 0.9 | 3.2 |
| c_p = gamma c_v | 1.5 | 4.0 |
| p lambda coefficient (p = rho R T) | 0.6 | 0.8 (p_s = 0.8, p_0 = 8e-4) |
| kappa | 0.216 T^3 | 0.216 T^3 (held fixed) |
| mu | 1.0e-6 | 1.0e-6 |
| beta = kappa0/(r0 c_v) | 3.0 | 0.84 |
| alpha_cp,s / alpha_cv,s | 0.144 / 0.240 | 0.054 / 0.0675 |
| E0 sharp sphere = R(Ts-T0)/(gamma-1) (4/3) pi r0^3 | 1.928e-3 | 6.856e-3 (tanh profile adds ~2.35%) |
| background p_0/(gamma-1) (unit box) | 9.0e-4 | 3.2e-3 |
| strong-shock compression (gamma+1)/(gamma-1) | 4 | 9 |
| inviscid centre law rho ∝ r^(3/(gamma-1)) | r^4.5 | r^12 |

T profile, rho = 1, v = 0, grid, numerics, positivity block, horizon: unchanged. No Sedov comparison in this lane.

## Code edits vs C3_mu1em6 (literal grep for 0.6, 5/3, 1.6667, 0.9, 1.5, 9e-4, 6e-4, 1.928, 8.48e-5)
- `build_case.py`: `LANE = "C3_g125"`; new `GAMMA = 1.25`, `RGAS = 0.8` feed the EOS block (was the literal 1.6666666666666667 / 0.6);
  p lambda coefficient 0.6 -> 0.8. Case JSONs differ from C3_mu1em6's in exactly 4 lines (case_name, p lambda, gamma, R).
- `preflight.py`: LANE; `E_BG_NOMINAL` and `E0_SHARP` used the literal 0.6 -> now `RGAS` (from the case JSON);
  the IC check `p == 0.6*T` -> `p == RGAS*T` (key renamed `max_abs_p_minus_RT`, verdict `a_p_eq_RT(1e-15)`);
  verdict name `c_their_cp_eq_1.5` -> `c_their_cp_eq_gammaR_over_gm1` (the test itself already used CP from the JSON). Docstring numbers updated.
- `run_pilot.py`: LANE; printed sec.-6 expectation `EXPECTED_S6` heat_cp 8.48e-5 -> 2.26e-4 (64), 2.12e-5 -> 5.65e-5 (128).
  All physics (c = sqrt(gamma p/rho), c_v, c_p, alpha, dt limits) was already read from the case JSON.
- `diagnostics.py`: `EXPECTED_FIRST_DT` 8.48e-5 -> 2.26e-4 (64), 5.65e-5 (128); default lane label; comments on p0 / E_bg
  and the pressure-jump convention string (2 p0 = 1.6e-3, was "1.2e-3"; the code always used 2*p0 with p0 = R T0 from run_meta).
  Primitives, T = p/(rho R), c, alpha_cv/cp, lambda_diff, dt limits, energy partition: already parameterized from run_meta (gamma, R, cv, cp).
- `e1_wrapper.py` (read-only import): contains no gas constants.
- Slurm files renamed `P2_C3_g125_*.slurm` (job names `p2_C3g125_*`, lane path); `deploy.sh` target path.
- `numerical_setup.json`: byte copy of C3_mu1em6's (identical numerics).

## Positivity block (unchanged, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected first-step limits (CFL 0.5 incl.; T = 1 peak; the grid-sampled peak is slightly below 1)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p = 4.0) | 9.0422e-4 | 2.2606e-4 | 5.6514e-5 |
| heat dt (c_v = 3.2) | 7.2338e-4 | 1.8084e-4 | 4.5211e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 5.76 | 11.5 | 23.0 |
| lambda_diff/lambda_ac (c_v) | 8.64 | 17.3 | 34.6 |

Heat (c_p) binds at t = 0. Risk: the centre empties much more strongly than at 5/3 (r^12); alpha = kappa T^3/(rho c_v) may spike and collapse dt.
A dt collapse is let run within the 4 h slot (wall budget 3.5 h then clean post-steps).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g125/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json,
snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23691213 (CPU, 32^3): all 23 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL. Deployed sha256 match on all 12 files.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 1.1e-16); min T = 1e-3 exactly;
    p - 0.8 T = 0; v = 0; T field vs numpy analytic 3.9e-16. Their c_p = 4.0.
  - Energy at t=0: thermal total 1.00755e-2 = background 3.2e-3 + E0 6.8755e-3. E0 is +0.28% above the sharp sphere 6.856e-3
    (continuum tanh correction pi^2 delta^2/(4 r0^2) = +2.35%; the 32^3 grid under-samples it, as in C3_mu1em6 at 32^3: +0.31%).
  - First dt 9.04228e-4 = heat (c_p) limit, rel 4.1e-15 vs the formula (hand: 9.0422e-4 / T_peak^3 = 9.04228e-4).
    Acoustic 5.20834e-3 (x5.76), viscous 104.63 (x1.16e5), heat (c_v) 7.2338e-4 (= 0.8 x heat c_p). Stored dt after step 1 matches to 4.0e-15.
  - 20 RK3 steps finite (t = 2.300e-2). Mass rel 0, energy (incl. background) rel -8.6e-16, momentum/mass0 < 1.4e-20.
    Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.811, min rho 0.645, max Mach 0.590, dt 1.565e-3.
    (C3_mu1em6: 0.760, 0.860, 0.209, 7.33e-4 at t = 9.7e-3.)
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 5.1e-15; least-squares dt equals the stepper's dt
    to 4.0e-16. Wrapper counters non-None for both limiters. f eager vs jit 1.3e-15. jvp finite (norm 1.92e4).
- 64^3 production job 23691655 (L40S, node3510, 2 min 7 s total; simulate 86.3 s). Status ok, COMPLETED. 1373 steps to
  t = 1.20164 (C3_mu1em6: 430). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks, 0 null fields.
  - First dt 2.260562e-4, heat (c_p) limit (hand 2.2606e-4 / T_peak^3, T_peak = 0.99999996). Acoustic 2.6042e-3 (x11.5), viscous 26.16,
    heat (c_v) 1.8084e-4.
  - Heat (c_p) binds at EVERY step, 1-1373 (C3_mu1em6: heat to step 383 / t = 0.81, then acoustic). Viscous never binds.
  - dt: 2.26e-4 -> 7.2e-4 (t=0.10) -> minimum 1.817e-4 (step 625, t = 0.251) -> 1.43e-3 (0.5) -> 1.81e-3 (1.2). No collapse.
  - lambda_diff/lambda_ac (c_v): 17.3 (t=0), 5.02 (0.05), 4.81 (0.10), 16.9 (0.20), 27.8 (0.25, peak), 6.02 (0.30), 4.60 (0.50),
    5.03 (0.80), 5.27 (1.0), 5.22 (1.2). c_p version = 0.8 x. alpha_cv max in the centre cell (r = 0.0135) at t = 0, 0.05, 0.25, >= 0.4.
  - Centre emptying: min rho 0.0251 (t = 0.25, centre); max alpha_cv 0.0840 at t = 0.251 (above t=0 0.0675). min rho 0.0387 at t = 1.2.
    Max T at outputs > 0: 0.658 (0.05) -> 0.315 (0.25) -> 0.337 (0.30) -> 0.248 (0.5) -> 0.169 (1.2), centre.
  - Flow: max Mach 1.13 (0.05), 1.75 (0.20), peak 1.887 (t = 0.55), 1.77 (1.2). Max rho 3.71 (0.25), 4.28 (0.5, r = 0.257), 4.40 (0.90),
    4.26 (1.2, r = 0.370). Max p/p0 45.4 (0.5), 20.9 (1.0), 17.0 (1.2).
  - Fronts (axis mean): pressure jump 0.288 (0.5) / 0.397 (1.2); neg-grad shock 0.273 / 0.383; thermal front (T=0.1) 0.215 / 0.270,
    present at every output.
  - Energy: E0 (64^3, excl. background) 7.023e-3 (+2.4% vs sharp 6.856e-3). Kinetic 1.00e-3 (0.4-0.6), 1.027e-3 at 1.2 (max, 14.6% of E0).
    Thermal minus background 7.023e-3 -> 6.00e-3. Conservation (max over outputs): mass 1.5e-14, energy (incl. background) 5.8e-14,
    momentum/mass0 < 1.8e-19.
  - Limiter counts zero at every step (all 3 RK stages). min p over all stages 8.0e-4; min rho over all stages 0.02508.
  - Sphericity (max/min over 14 rays) <= 1.09 at t = 0.5 and 1.2 for every front.
  - Wall 21.0 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.500) 6.33 +- 0.29 ms.
  - Field dt vs JAX-Fluids dt_next <= 3.3e-14; h5 temperature vs p/(rho R) <= 5.4e-16.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

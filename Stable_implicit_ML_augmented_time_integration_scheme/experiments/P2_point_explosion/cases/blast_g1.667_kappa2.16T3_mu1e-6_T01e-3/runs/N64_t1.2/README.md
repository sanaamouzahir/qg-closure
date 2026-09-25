<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa2.16T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa2.16T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C30` (old folder `experiments/P2_point_explosion/C30/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 2.16 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C30_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `d1d67855feae4fc159f68eee45d778ff82c69409` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline with 10x the conductivity (kappa0 = 2.16, beta 30): conduction-dominated blast.

**Jobs.** pre-flight 23692148 (CPU 32^3, 24/24 pass); production 23692420 (L40S).

**First dt.** 8.477106e-6 (heat c_p). Heat binds at every step.

**Headline numbers.** 819 steps to t = 1.20002; lambda_diff/lambda_ac (c_v) 614 (t=0) -> 3.74 (t=1.2); thermal front absent from t = 0.30; wall 21.0 ms/step; t_f 6.39 +- 0.32 ms.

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

# P2 point explosion, lane C30 (kappa0 = 2.16, beta = 30, mu = 1.0e-6)

Variant of the baseline lane C3_mu1em6 (`../C3_mu1em6/`) with 10x the conductivity. Spec: [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md)
(lane row C30) and [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md). Its sec. 4 kappa0 / mu columns are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: kappa = "lambda T: 0.216 * T**3" -> "lambda T: 2.16 * T**3"
- Why (variants spec): conduction-dominated blast (RMTV-like). Does the thermal wave (T = 0.1 front) outrun the shock,
  and does the stiffness ratio persist at 10x the baseline kappa0?
- beta = kappa0 Ts^3/(rho0 c_v r0 c_s) = 2.16/(0.9*0.08) = 30.
- Unchanged: gamma = 5/3, R = 0.6 (c_v = 0.9, c_p = 1.5), mu = 1.0e-6, rho = 1, v = 0, T profile (T_s = 1, T_0 = 1e-3,
  r0 = 0.08, delta = 1/128), p = 0.6 T, numerics (`numerical_setup.json` is a byte copy of C3_mu1em6's), end_time 1.2,
  save_dt 0.05, 64^3.
- Case files differ from C3_mu1em6 only in `case_name` and the kappa lambda (checked by diff).

## Code changes vs `../C3_mu1em6/` (grep for 0.216, 8.48e-5, 2.12e-5, EXPECTED, C3_mu1em6)
- `build_case.py`: `LANE = "C30"`; `KAPPA0_LITERAL = "2.16"` (was "0.216"). Docstring notes the change.
- `preflight.py`: `LANE`; new verdict `k_kappa_lambda_eq_2.16_T3`. dt limits, kappa0, c_v/c_p were already read from the case JSON.
  The E1-wrapper check (not required in variant lanes) is kept unchanged.
- `run_pilot.py`: `LANE`; hard-coded `EXPECTED_S6` table (kappa0 = 0.216 values) -> `expected_s6()` computed from CFL, c_p,
  kappa0, mu of the case (sharp spot), as in lane C3_g140. kappa0 was already parsed from the case lambda.
- `diagnostics.py`: hard-coded `EXPECTED_FIRST_DT` (8.48e-5 / 2.12e-5) -> CFL*0.1*dx^2*c_p/kappa0 from run_meta; lane default label.
- Slurm files renamed `P2_C30_*.slurm` (job names `p2_C30_*`, lane path); `deploy.sh` target path. No other changes.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected numbers (hand-verified 2026-09-24; CFL 0.5 incl.; grid-sampled at the cell centres)
alpha_cp,s = kappa0/c_p = 1.44, alpha_cv,s = 2.40. E0 and background energy as baseline (1.928e-3 sharp; 9.0e-4).

| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 3.3909e-5 | 8.4771e-6 (spec 8.48e-6) | 2.1193e-6 |
| heat dt (c_v) | 2.0345e-5 | 5.0863e-6 | 1.2716e-6 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 153.6 | 307.2 (spec x307) | 614.4 |
| lambda_diff/lambda_ac (c_v) | 307.2 | 614.4 (spec 614) | 1229 |
| lambda_diff/lambda_ac (c_p) | 184.3 | 368.6 | 737.3 |
| E0 excl. background (grid sum) | 1.934e-3 | 1.975e-3 | 1.974e-3 |

Heat (c_p) binds at t = 0, 10x tighter than the baseline. Step count may be large while heat-bound (~1e-5 early);
the 4 h slot is the budget (run_pilot's wall budget stops simulate() cleanly at 3.5 h so the post-steps run); partial
outputs are a result.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C30/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Deploy: sha256 of all 12 files identical local vs remote.
- Pre-flight job 23692148 (CPU, 32^3, node3308): all 24 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly;
    p - 0.6 T = 0; v = 0; T field vs numpy analytic 3.9e-16. E_thermal 2.8337e-3 = E0 1.9337e-3 + background 9.0e-4
    (as baseline).
  - First dt 3.390855e-5 = heat (c_p) limit, rel 0 vs the formula (hand value 3.3909e-5). Acoustic 5.2083e-3 (x153.6),
    viscous 104.63, heat (c_v) 2.0345e-5. Dt stored after step 1 matches the formula to 2.0e-16.
  - 20 RK3 steps, finite (t = 9.618e-4; dt 3.39e-5 -> 7.13e-5). Mass rel -1.1e-16, energy (incl. background) rel -1.1e-15,
    momentum/mass0 < 3.4e-24. Limiter counts 0 in all 60 stages and at t=0. min p over stages = p_0 = 6.0e-4.
    After 20 steps: max T 0.769, min rho 0.985, max Mach 0.024. (Baseline after 20 steps, t = 9.73e-3: max T 0.760 --
    same kappa0*t = 2.1e-3.)
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 2.5e-14; least-squares dt equals the
    stepper's dt to 2.4e-15. Wrapper counters non-None. f eager vs jit 1.1e-15. jvp finite (norm 1.06e6).
- 64^3 production job 23692420 (L40S, node3205, 1 min 51 s total; simulate 74.1 s). Status ok. 819 steps to
  t = 1.20002 (baseline: 430). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks (286).
  - First dt 8.477106e-6, heat (c_p) limit (sharp-spot 8.4771e-6, rel 1.2e-7 = 3(1 - Tmax)). Acoustic 2.6042e-3 (x307.2), viscous 26.16.
  - Heat (c_p) binds at EVERY step (1-819). Acoustic and viscous never bind. (Baseline: heat 1-383, acoustic from 384.)
    dt: 8.48e-6 (steps 1-10) -> 2.35e-5 (step 100) -> 6.5e-5 (step 200) -> 4.1e-4 (t = 0.05, step 433) -> 5.15e-3 (t = 0.5)
    -> 5.78e-3 (t = 0.65) -> 4.40e-3 (t = 0.95) -> 5.57e-3 (t = 1.2). Steps to t = 1e-3 / 1e-2 / 0.05: 82 / 254 / 433.
  - dt_acoustic/dt_heat_cp: 307 (t=0), 11.9 (0.05), 6.2 (0.10), 2.9 (0.30), 1.64 (0.50), 1.61 (min, t = 0.56), 1.90 (1.2).
  - lambda_diff/lambda_ac (c_v): 614 (t=0), 21.8 (0.05), 11.0 (0.10), 3.63 (0.30), 2.89 (0.50), 2.86 (min, 0.55), 4.44 (0.95), 3.74 (1.2).
    c_p version: 369, 13.1, 6.57, 2.18, 1.74, 1.72, 2.66, 2.25. alpha max in the centre cell (r = 0.0135) at t <= 0.10 and
    t >= 0.80; on a shell r = 0.05-0.105 for t = 0.15-0.75.
  - Min rho 1 -> 0.088 (t = 0.705, centre cell r = 0.0135; global min over steps 0.0880) -> 0.126 (t = 1.2, r = 0.118).
    Max T 1 (step-1 overshoot 1.0000146) -> 0.270 (0.05) -> 0.094 (0.30) -> 0.0555 (0.80) -> 0.0635 (1.0) -> 0.0598 (1.2).
    Max alpha_cv 2.40 -> 0.0493 (0.05) -> 0.00352 (min, 0.65) -> 0.00462 (0.95) -> 0.00365 (1.2). No dt collapse.
  - Flow: max Mach 0.53 (0.05), > 1 from t ~ 0.2, peak 1.185 (t = 0.55), 1.13 at 1.2. Max rho 2.97 at t = 0.5 (r = 0.248),
    peak 2.99 (t = 0.55). Max p/p0 41.5 (0.5), 22.6 (1.0), 18.9 (1.2). Pressure-jump radius 0.276 (0.5), 0.380 (1.2);
    neg-grad radius 0.273 / 0.367.
  - Thermal front (T = 0.1) vs pressure-jump radius: 0.137 vs 0.163 (0.05), 0.144 vs 0.180 (0.10), 0.150 vs 0.195 (0.15),
    0.149 vs 0.210 (0.20), 0.136 vs 0.225 (0.25); absent from t = 0.30 on (max T < 0.1). T = 0.1 iso-surface at 0.5 empty.
  - Energy: kinetic 1.06e-4 (0.05), 5.06e-4 (0.5), peak 5.27e-4 (t = 0.90-1.0) = 26.7% of E0 1.975e-3. Thermal minus
    background 1.975e-3 -> 1.45e-3. Conservation (max over outputs): mass 5.6e-15, energy (incl. background) 3.4e-14,
    momentum/mass0 < 1.4e-19.
  - Limiter counts zero at every step (all 3 RK stages). min p over all stages 6.0e-4; min rho over all stages 0.08799.
  - Sphericity (max/min over 14 rays): t = 0.5 shock neg-grad 1.038, rho-peak 1.016, p-jump 1.013; t = 1.2 1.005 / 1.011 / 1.021.
  - Wall 21.0 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.503) 6.39 +- 0.32 ms.
  - JAX-Fluids dt_next vs dt used by the next step: max rel 2.3e-14.
  - Diagnostics + snapshots copied locally to `results_64/` (not committed).

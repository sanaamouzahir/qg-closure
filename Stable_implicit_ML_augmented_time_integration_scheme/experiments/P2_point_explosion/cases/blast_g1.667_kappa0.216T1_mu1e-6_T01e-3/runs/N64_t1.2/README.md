<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T1_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T1_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `K1` (old folder `experiments/P2_point_explosion/K1/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_K1_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `4644107a9e254d332b29b6ddb9166ab76ddff1d7` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline with a linear conductivity law kappa = 0.216 T.

**Jobs.** pre-flight 23692266 (CPU 32^3, 24/24 pass); production 23692561 (L40S).

**First dt.** 8.477105e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 2511 steps to t = 1.20043; lambda_diff/lambda_ac (c_v) 61.4 (t=0), min 25.1 (t=0.10), 40.2 (t=1.2); wall 20.6 ms/step; t_f 6.35 +- 0.31 ms.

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

# P2 point explosion, lane K1 (kappa = 0.216*T, exponent 1; mu = 1.0e-6)

Variant lane of the P2 set ([`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md), row K1). Baseline = lane C3_mu1em6 (`../C3_mu1em6/`).
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md) (sec. 8 diagnostics, sec. 10 rules).

## The one change: kappa = 0.216*T**3 -> 0.216*T
- Why (spec row): weaker temperature sensitivity. The conduction stiffness should decay more slowly as the core cools.
  Compare the lambda-ratio history and the T = 0.1 front with the baseline.
- Case file: `thermal_conductivity` CUSTOM `"lambda T: 0.216 * T"`. Everything else equals the baseline
  (mu = 1.0e-6, gamma = 5/3, R = 0.6, IC, grid, t_end 1.2, save_dt 0.05, TGV numerics, positivity + logging blocks).
- Code:
  - `build_case.py`: `LANE = "K1"`, `KAPPA_LAW = "lambda T: 0.216 * T"`. Case files differ from the baseline only in
    `case_name` and the kappa string. `numerical_setup.json` is a byte copy of the baseline's.
  - NEW `kappa_law.py`: the single source of kappa(T) for every diagnostic (L009). `parse_kappa(case string)` returns
    (kappa0, n); it accepts `"lambda T: k * T"` (n = 1) or `"... * T**<int>"` and raises on anything else.
  - `preflight.py`: the numpy dt limits (heat c_p and c_v) and the CUSTOM-kappa check use the parsed law
    (the baseline hard-coded `T**3` and asserted the `T**3` form). New verdict `c_kappa_law_K1` (kappa0 = 0.216, n = 1).
  - `run_pilot.py`: the on-device step recorder (alpha_cv, alpha_cp, heat dt limits) uses the parsed law (baseline regex
    required `T**3`). `kappa_exp` is written to run_meta.json and to every snapshot sidecar.
  - `diagnostics.py`: alpha_cv, alpha_cp, lambda_diff and the field dt limits use the law parsed from run_meta["kappa"]
    (baseline: `kappa0 * T**3`). It asserts that run_meta kappa0 equals the kappa0 in that string.
    summary.json now records kappa_exp and the kappa string.
  - Labels only: slurm names/paths (`P2_K1_*.slurm`), deploy target, docstrings, expected-number comments.
  - The E1-wrapper check in the pre-flight is not required in variant lanes. It is kept, with its code unchanged.

## Expected numbers (CFL 0.5 incl.; sampled at the cell centres)
Identical to the baseline at t = 0, because T_s = 1 gives T = T**3. The small differences come from the sampled max T < 1.
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| max T sampled | 0.99999870 | 0.99999996 | 0.99999999 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p), binds | 3.390846e-4 (baseline 3.390855e-4) | 8.477105e-5 (spec 8.48e-5) | 2.1193e-5 |
| heat dt (c_v) | 2.034508e-4 | 5.086263e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.2 | 6.54 |
| lambda_diff/lambda_ac (c_v) | 30.7 | 61.4 | 122.9 |

The 32^3 value tells the two exponents apart (rel 2.6e-6 > the 1e-10 pre-flight tolerance).
Later times: kappa(T)/kappa_baseline = 1/T^2. At T = 0.1 that is 100x, and in the background (T0 = 1e-3) it is 1e6x
(alpha_cv(T0) = 2.4e-4 vs 2.4e-10). The heat limit is expected to bind longer, so more steps than the baseline's 430.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/K1/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json,
timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23692266 (CPU, 32^3, node3308): all 24 checks pass. `build_case --check` IDENTICAL.
  - IC as the baseline: rho = 1 exactly; max T 0.9999986995 = the sampled value; min T 1e-3; p - 0.6 T = 0; v = 0.
  - The CUSTOM kappa matches the numpy exponent-1 law exactly (max rel 0.0).
  - First dt 3.3908464e-4 = heat (c_p), rel 1.6e-15 vs the exponent-1 formula. The exponent-3 value is 3.390855e-4.
    Acoustic 5.2083e-3, viscous 104.6, heat (c_v) 2.0345e-4. The dt stored after step 1 matches the formula to 1.6e-15.
  - 20 RK3 steps, finite (t = 8.64e-3). Mass rel 0, energy (incl. background) rel -7.7e-16, momentum/mass0 < 1.4e-20.
    Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.578, min rho 0.966, max Mach 0.119,
    min p 5.9994e-4 (baseline: 0.760, 0.860, 0.209, 6.0e-4).
  - E1 check (kept): rel err 2.4e-14, dt fit 3.7e-16, eager vs jit 1.2e-15, jvp finite.
- 64^3 production job 23692561 (L40S, node4106, 2 min 33 s total; simulate 113 s). Status ok. 2511 steps to t = 1.20043
  (baseline: 430). All 25 outputs finite. t=0 conversion 0.0. 0 failed consistency checks.
  - First dt 8.477105e-5, heat (c_p). Heat (c_p) binds at EVERY step (1-2511). dt 8.48e-5 -> 3.39e-4 (t=0.05)
    -> 4.9e-4 (t=0.2) -> 3.7e-4 (t=0.45) -> 8.06e-4 (t=1.2).
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 28.7 (0.05), 25.1 (0.10, min), 39.1 (0.30), 56.1 (0.50), 43.7 (0.80), 40.2 (1.2).
  - Thermal front (T = 0.1) last present at step 471, t = 0.1425 (baseline: t = 0.860).
  - Limiter counts 0. min p over all RK stages 5.9895e-4 (0.17% below p0), first below p0 at t = 2.3e-3.
    At t = 0.5 the sub-p0 shells are at r = 0.33-0.36, just outside the p-jump radius 0.303. The baseline never went below p0.
  - Wall 20.6 ms/step; t_f 6.35 +- 0.31 ms (t = 0.500).

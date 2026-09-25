<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa2.16T1_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa2.16T1_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `K1_30` (old folder `experiments/P2_point_explosion/K1_30/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 2.16 * T` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_K1_30_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `98df62f5217153dd9d9aa32205166800e0c7d2ec` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline with kappa = 2.16 T (10x kappa0, exponent 1): strong, slowly decaying conduction.

**Jobs.** pre-flight 23692244 (CPU 32^3, 23/23 pass); production 23692450 (L40S).

**First dt.** 8.477105e-6 (heat c_p). Heat binds at every step.

**Headline numbers.** 4066 steps to t = 1.20024; lambda_diff/lambda_ac (c_v) 614 (t=0) -> 95.5 (t=1.2), min 93.0; kinetic 7.2% of E0; wall 20.3 ms/step; t_f 6.22 +- 0.33 ms.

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

# P2 point explosion, lane K1_30 (kappa = 2.16*T, mu = 1.0e-6)

Variant lane of the P2 set ([`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md), row K1_30). BASELINE = `../C3_mu1em6/` (kappa = 0.216*T^3).
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md); its sec. 4 kappa0 / mu columns are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: kappa = 0.216*T**3 -> 2.16*T
- Exponent 3 -> 1 and kappa0 x10. At T = 1 the conductivity is 10x the baseline; it decays only linearly with T.
- Why (variants spec): strong AND slowly decaying conduction stiffness, the persistence candidate.
- Case files differ from C3_mu1em6 only in `case_name` and `thermal_conductivity.value` = `"lambda T: 2.16 * T"`.
  `numerical_setup.json` is a byte copy of C3_mu1em6's (identical numerics, positivity and logging blocks).

## Code changes vs `../C3_mu1em6/` (grep for `**3`, `T**3`, `T ** 3`, `0.216`, `8.48e-5`, `2.12e-5`)
Every place that evaluates kappa(T) now uses the SAME law as the case file: kappa0 and the exponent n are
parsed from the case string with `lambda T: <kappa0> \* T(\*\*<n>)?` (bare `T` -> n = 1), and a lane assert pins
(kappa0, n) = (2.16, 1).
- `build_case.py`: `LANE = "K1_30"`, `KAPPA0_LITERAL = "2.16"`, new `KAPPA_LAW = "lambda T: 2.16 * T"` written to the case.
- `preflight.py`: was `KAPPA0 * T**3` (dt limits) and `KAPPA0 * Tb**3` (CUSTOM-kappa check), and an assert that the
  string ends in `* T**3`. Now `KAPPA0 * T**KAPPA_EXP` (both places), regex parse + lane assert; `kappa`,
  `kappa_exponent` added to `preflight.json`. `LANE`, docstring.
- `run_pilot.py`: regex required `\* T\*\*3`; reduce_fn used `kappa0 * Ti**3` (alpha_cv / alpha_cp -> heat limits and
  binding per step). Now `kappa0 * Ti**kexp`; `kappa_exponent` written to `run_meta.json` and the snapshot sidecars.
  `EXPECTED_S6` heat_cp 8.48e-5 / 2.12e-5 -> 8.48e-6 / 2.12e-6. `LANE`, docstring.
- `diagnostics.py`: `kap = kappa0 * T ** 3` (lambda_diff, alpha, dt limits) -> `kappa0 * T ** kappa_exponent`, read from
  `run_meta.json` (no default: missing key fails). `EXPECTED_FIRST_DT` -> {64: 8.48e-6, 128: 2.12e-6}. Convention
  string, summary physics block (adds `kappa`, `kappa_exponent`), lane default label.
- Slurm files renamed `P2_K1_30_*.slurm` (job names `p2_K1_30_*`, lane path); `deploy.sh` target path. No other changes.
  The preflight still runs the E1-wrapper check (baseline code; not required in variant lanes).

## Positivity block (unchanged, see `../C3/README.md`)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}`.

## Expected numbers (hand-computed on the cell-centre grid; CFL 0.5 incl.)
alpha_cp,s = 2.16/1.5 = 1.44, alpha_cv,s = 2.4 (baseline 0.144 / 0.24). beta = alpha_cv,s/(r0 c_s) = 30.
| quantity | 32^3 | 64^3 | 128^3 | baseline 64^3 |
|---|---|---|---|---|
| sampled max T | 0.9999986995 | 0.9999999593 | 0.9999999928 | same |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 | 2.6042e-3 |
| heat dt (c_p) | 3.3909e-5 | 8.4771e-6 (spec 8.48e-6) | 2.1193e-6 | 8.4771e-5 |
| heat dt (c_v) | 2.0345e-5 | 5.0863e-6 | 1.2716e-6 | 5.0863e-5 |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 | 26.16 |
| acoustic / heat_cp | 153.6 | 307.2 | 614.4 | 30.7 |
| lambda_diff/lambda_ac (c_v) | 307 | 614 (spec 614) | 1229 | 61.4 |
| lambda_diff/lambda_ac (c_p) | 184 | 369 | 737 | 36.9 |
| E0 excl. background (grid sum) | 1.934e-3 | 1.975e-3 | 1.974e-3 | 1.975e-3 |

Heat (c_p) binds at t = 0. Budget: at the t = 0 heat dt, t = 1.2 needs 1.4e5 steps (~52 min at the baseline 22 ms/step).
The 4 h slot (3.5 h wall budget in run_pilot) is the limit; partial outputs are a result.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/K1_30/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23692244 (CPU, 32^3, node3305): all 23 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL.
  Deploy: sha256 of all 12 files identical local vs remote.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly; p - 0.6 T = 0;
    v = 0; T field vs numpy analytic 3.9e-16. E0 (excl. background) 1.9337e-3 (+0.28% vs sharp sphere, as baseline).
  - CUSTOM kappa (their path) vs numpy 2.16*T: rel 0.
  - First dt 3.39085e-5 = heat (c_p) limit, rel 2.0e-16 vs the formula (hand value 3.3909e-5). Acoustic 5.2083e-3 (x153.6),
    viscous 104.63, heat (c_v) 2.0345e-5. Dt stored after step 1 matches the formula to 2.0e-16.
  - 20 RK3 steps, finite (t = 8.627e-4). Mass rel -1.1e-16, energy (incl. background) rel -1.1e-15, momentum/mass0 < 1e-21.
    Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.582, min rho 0.997, max Mach 0.0123, dt 5.66e-5.
    (Baseline after 20 steps, at t = 9.73e-3, not equal times: max T 0.760, min rho 0.860, Mach 0.209, dt 7.33e-4.)
  - E1 wrapper (kept from the baseline): EULER step vs u + dt f(u) rel err 2.6e-14; least-squares dt = stepper dt to 8e-16;
    counters non-None; f eager vs jit 1.4e-16; jvp finite (norm 2.73e6).
- 64^3 production job 23692450 (L40S, node3403; simulate 147 s). Status ok. 4066 steps to t = 1.20024 (baseline 430).
  All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks.
  - First dt 8.477105e-6, heat (c_p) limit (= hand value; spec 8.48e-6). Acoustic 2.6042e-3 (x307), viscous 26.16.
  - Heat (c_p) binds at EVERY step (1-4066). No acoustic or viscous binding. dt 8.48e-6 -> 1.33e-4 (t=0.05) -> 3.84e-4 (0.5)
    -> 4.86e-4 (1.2). Smallest dt 8.4770e-6 (step 2).
  - dt_acoustic/dt_heat_cp: 307 (t=0), 77.7 (0.05), 63.7 (0.10), 51.4 (0.30), 51.6 (0.50), 55.6 (0.80), 55.4 (1.0), 53.9 (1.2).
  - lambda_diff/lambda_ac (c_v): 614 (t=0), 151 (0.05), 122 (0.10), 94.9 (0.30), 93.8 (0.50), 99.6 (0.80), 98.6 (1.0), 95.5 (1.2);
    minimum 93.0 at t = 0.40. c_p version: 369, 90.5, 73.0, 57.0, 56.3, 59.7, 59.2, 57.3.
    alpha max in the centre cell (r = 0.0135) except t = 0.20-0.40 (r = 0.026-0.041). lambda_ac max on a shell
    r = 0.081 (t=0.05) -> 0.167 (0.5) -> 0.257 (1.2).
  - Centre: min rho 1 -> 0.636 (t=0.5) -> 0.432 (t=1.2, centre, still falling). Max T 1 -> 0.062 (t=0.05) -> 0.0141 (0.5)
    -> 0.0075 (1.2), always at the centre. Max T over all post-step states 1.0000182 (step 1; IC max 0.99999996).
    Max alpha_cv 2.40 -> 0.153 (0.05) -> 0.053 (0.5) -> 0.042 (1.2).
  - Flow: max Mach 0.109 (0.05), 0.305 (0.5), 0.406 (1.2; still rising). Max |v| 0.033. Max rho 1.047 at t=0.5 (cell max); shell-mean peak 1.09 at t=1.0
    (shell r ~ 0.41). rho = 2 iso-surface empty. Max p/p0 60 (t=0.05), 10.9 (0.5), 6.4 (1.0), 5.6 (1.2).
    Pressure-jump radius (p = 2 p0) 0.283 (0.05), 0.439 (0.5), 0.490 (0.8); from t = 0.85 p > 2 p0 reaches the box face
    along all 6 axis rays (flag 'edge'); only the 8 diagonals stay 'ok'. Shell-mean T at r = 0.5 is 1.84e-3 at t = 1.0.
    Max-|drho/dr| radius 0.148 (0.5), 0.258 (1.2).
    Thermal front (T = 0.1): present only at t = 0 (0.092); absent from t = 0.05 on (max T < 0.1 on every ray).
  - Energy: kinetic 9.3e-6 (0.05), 7.7e-5 (0.5), 1.42e-4 (1.2; still rising) = 7.2% of E0 = 1.975e-3 (baseline peak 5.34e-4, 27%).
    Thermal minus background 1.975e-3 -> 1.833e-3. Conservation (max over outputs): mass 1.7e-13, energy (incl. background)
    2.1e-13, momentum/mass0 < 6.1e-20.
  - Limiter counts zero at every step (all 3 RK stages). min p over all stages 5.986e-4; min rho over all stages 0.4318.
  - Sphericity (max/min over 14 rays): p-jump 1.001 (0.5), 1.055 (1.2); max-|drho/dr| 1.039 (0.5), 1.076 (1.2).
  - Wall 20.3 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.500) 6.22 +- 0.33 ms.
  - Field dt vs JAX-Fluids dt_next <= 8.9e-15 at every output.
  - Diagnostics copied locally to `results_64/` (not committed).

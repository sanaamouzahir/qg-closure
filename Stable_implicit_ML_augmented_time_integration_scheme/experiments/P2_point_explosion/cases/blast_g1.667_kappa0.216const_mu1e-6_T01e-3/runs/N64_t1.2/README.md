<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216const_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216const_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `K0` (old folder `experiments/P2_point_explosion/K0/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | constant kappa = 0.216 |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_K0_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `3b6670bc2aa17299433905b8ef09f22c2303233c` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline with CONSTANT kappa = 0.216 (conduction stiffness grows as the core empties).

**Jobs.** pre-flight 23692321 (CPU 32^3, FAILED: non-finite after step 1, under-resolved front); triage 23692778 (CPU); pre-flight 23693071 (CPU 64^3, 25/25 pass, accepted in place of 32^3); production 23693916 (L40S).

**First dt.** 8.477105e-5 (heat c_p). Heat binds all 52804 steps.

**Headline numbers.** 52804 steps to t = 1.2; lambda_diff/lambda_ac (c_v) 61.4 (t=0) -> 6524 (t=1.2); min rho 0.1236; no dt collapse (min dt 1.048e-5); wall 20.3 ms/step; t_f 5.94 +- 0.25 ms.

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
- `preflight/N32/tables/preflight.json` the 32^3 CPU pre-flight (+ `preflight/N64/` for the 64^3 CPU pre-flight).
- `triage/tables/triage_{32,64}.json` the NaN triage of the failed 32^3 pre-flight.

<!-- end layout-v2 run header -->
## Lane README (historical text)

The text below is the lane README as written before the 2026-09-25 restructure. Paths in it such as
`results_<N>/...`, `logs/`, `../<lane>/`, `experiments/P2_point_explosion/<lane>/` are old paths
(old path, pre-2026-09-25); the folder guide above gives the new locations and `PATH_MAP.md` at the project
root maps every file. Spec links were updated to `spec/`.

# P2 point explosion, lane K0 (constant kappa = 0.216, mu = 1.0e-6)

Variant lane of the P2 set ([`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md), row K0). Baseline = lane C3_mu1em6 (`../C3_mu1em6/`).
Everything is identical to the baseline except the conductivity law.

## The one change: kappa = 0.216*T**3 -> kappa = 0.216 (constant)
- Case files: `thermal_conductivity` CUSTOM `"value": 0.216` (a JSON float).
- Why: with constant kappa, alpha = kappa/(rho c_v) is proportional to 1/rho. It GROWS as the Sedov core empties.
  So the conduction stiffness may grow instead of decaying, and dt may collapse
  (baseline min rho ~0.07; pure blast 0.014 -> alpha_cv ~ 17 -> heat dt ~ 7e-7).
- The reader accepts a float. JAX-Fluids 819edcd `read_material_manager.py:305-317` reads the CUSTOM value as
  `(float, str)`. A float goes through `create_wrapper_for_callable(..., is_scalar=True)` and returns the scalar 0.216
  (`setup_reader.py:168-207`). The float `dynamic_viscosity` uses the same path.

## Code changes vs `../C3_mu1em6/` (kappa law + labels + paths + expected numbers only)
Every place that evaluates kappa(T) now uses the case file's law (grep for `T**3` / `**3` done in all four .py files):
- `build_case.py`: `KAPPA0 = 0.216` written as the float CUSTOM value (was the string `"lambda T: 0.216 * T**3"`); `LANE = "K0"`.
- `preflight.py`: asserts the case value is a float; `kappa_law(T) = 0.216` (constant) in the numpy dt limits and in the
  check of their CUSTOM kappa against numpy. Records the shape of their returned kappa.
- `run_pilot.py`: asserts a float case value; the per-step jitted reduction uses `kappa0 * ones_like(T)`
  (feeds max alpha_cv / alpha_cp and the heat dt limits in `steps.csv`). Writes `kappa_law: "constant"` to `run_meta.json`.
- `diagnostics.py`: `kappa_of_T()` follows `run_meta["kappa_law"]` (asserts `constant` and the float value equal to kappa0);
  alpha, lambda_diff and the heat dt limits use it. Convention strings updated.
- Slurm job names `p2_K0_*`, lane path, `deploy.sh` target path. `numerical_setup.json` is a byte copy of the baseline's.
- The E1-wrapper check in `preflight.py` is kept unchanged (not required in variant lanes).
- The 3.5 h wall-budget loop guard in `run_pilot.py` is unchanged: if dt collapses, the loop stops cleanly and the
  post-steps (snapshot conversion, t_f, diagnostics) run on whatever outputs exist.

## Expected first-step limits (CFL 0.5 incl.). At t = 0 rho = 1, so alpha is UNIFORM (0.144 c_p, 0.24 c_v)
| quantity | 32^3 | 64^3 |
|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 |
| heat dt (c_p) = 0.05 dx^2 c_p/kappa | 3.3908e-4 | 8.4771e-5 (spec 8.48e-5) |
| heat dt (c_v) | 2.0345e-4 | 5.0863e-5 |
| viscous dt | 104.6 | 26.2 |
| lambda_diff/lambda_ac (c_v) | 30.7 | 61.4 |

Heat (c_p) binds at t = 0, same as the baseline. The t=0 numbers equal the baseline's because max T ~ 1 there.

## Jobs
- Pre-flight job 23692321 (CPU, 32^3, node1614): **FAILED (deviation; GPU run not launched).** `build_case --check` IDENTICAL.
  - IC passes (rho = 1, max T = sampled 0.9999987, min T = 1e-3, p = 0.6 T, v = 0). Limiter counts 0 at t=0.
  - First dt 3.390842e-4 = heat (c_p), rel 1.6e-15 vs the formula (acoustic 5.2083e-3, x15.4; heat c_v 2.0345e-4; viscous 104.6).
  - Stage 1 of step 1: min p = -2.65e-4. Stage 2: 48 interpolation-limiter hits. After step 1: 1808 non-finite cells
    (r = 0.027-0.267). Their dt stays 3.39e-4 for steps 2-4, then becomes -0.0 (finite). The E1 check then fails (division by dt = 0).
- Triage job 23692778 (CPU, `triage_nan.py`): a heat-flux-only rhs at t=0 (convection and viscosity off).
  - 32^3: the energy rhs in the cold gas (r > r0 + 4 delta) is negative, min -3.83 at r = 0.142 (outside the hot sphere).
    E + dt rhs_E < 0 in 48 cells (min -3.98e-4; background E 9e-4). These are the same 48 cells the limiter hit.
  - 64^3: min rhs_E in the cold gas is -2.33 (r = 0.118), and E + dt rhs_E stays > 0 (min 7.6e-4). The full scheme runs 6 finite steps.
  - Reading: at 32^3 the T step (delta = dx/4, contrast 1e3) is under-resolved. The heat-flux gradient stencil then drains cold
    cells next to the front. With constant kappa the cold gas has kappa = 0.216; the baseline has 0.216 T^3 ~ 2e-10 there.
    So this is a blow-up of the discretisation, not a code bug.
- Guard fix in `run_pilot.py` (L018): abort also when dt <= 0 or any per-step reduction is non-finite
  (at 32^3 the fields were NaN while dt stayed finite and then became -0.0, which isfinite(dt) misses).
- Pre-flight job 23693071 (CPU, **64^3**, `P2_K0_preflight64.slurm`, same checks): all 25 checks pass (`all_pass` true).
  - First dt 8.477105e-5 = heat (c_p) = 0.05 dx^2 c_p/kappa exactly (rel 1.6e-15). Acoustic 2.6042e-3 (x30.7), heat c_v 5.0863e-5, viscous 26.16.
  - Stored dt after step 1 vs the formula: 1.6e-15. Their kappa is a scalar, equal to 0.216 (rel 0).
  - 20 steps finite (t = 1.693e-3). Mass rel -2.2e-16, energy (incl. background) rel -6.0e-16, momentum/mass0 < 4.4e-22.
    Limiter counts 0 in all 60 stages. Min p over stages 5.07e-4. Max T 0.927, min rho 0.9977, max Mach 0.036.
  - E1 wrapper: EULER-step rel err 5.3e-14; fitted dt vs dt 6.4e-16; limiter counters present; eager vs jit 3.4e-15; jvp finite.
- 64^3 GPU run: first held after the 32^3 deviation. The coordinator then accepted the 64^3 CPU pre-flight in its place (option 1).
- 64^3 production job 23693916 (L40S, node3008, 21 min 28 s total; simulate 1249 s). Status ok. 52804 steps to t = 1.20000
  (baseline: 430). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks. Deployed run_pilot.py
  has the hardened guard (sha256 abc6d8b2... on both sides).
  - First dt 8.477105e-5, heat (c_p) (expected 8.4771e-5). Acoustic 2.6042e-3 (x30.7), viscous 26.16.
  - Heat (c_p) binds all 52804 steps. dt falls monotonically: 8.48e-5 -> 7.62e-5 (t=0.05) -> 3.02e-5 (0.5) -> 1.38e-5 (1.0)
    -> 1.048e-5 (1.2, minimum). No collapse to ~7e-7; min rho stays >= 0.124.
  - dt_acoustic/dt_heat_cp: 30.7 (t=0), 165 (0.05), 272 (0.10), 673 (0.30), 1092 (0.50), 1957 (0.81), 2685 (1.0), 3684 (1.2).
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 297 (0.05), 470 (0.10), 1104 (0.30), 1805 (0.50), 3277 (0.80), 4676 (1.0), 6524 (1.2).
    c_p version: 36.9, 178, 282, 662, 1083, 1966, 2806, 3915. The alpha max sits at the min-rho cell: r = 0.041-0.056 up to t = 0.65,
    0.034 (0.7-0.85), 0.026 (0.9-1.0), centre cell r = 0.0135 from t = 1.05.
  - Min rho 1 -> 0.899 (0.05) -> 0.356 (0.5) -> 0.162 (1.0) -> 0.1236 (1.2, centre; global minimum, last step; monotone decreasing).
    Max alpha_cv 0.24 -> 0.674 (0.5) -> 1.477 (1.0) -> 1.942 (1.2; = 0.216/(0.1236*0.9)). Max alpha_cp 1.165 at t = 1.2.
  - Max T 1 -> 0.034 (0.05) -> 0.0039 (0.3) -> 0.00319 (0.8-1.2). From t ~ 0.5 T is nearly uniform (0.00308-0.00327 at t=0.5);
    the mean T from the thermal energy, (2/3)*0.002875/0.6 = 0.00319, agrees.
  - Flow: max Mach 0.717 (t = 0.35), 0.673 (0.5), 0.435 (1.0), 0.353 (1.2); never > 1. Max rho 1.044 (t = 0.5); the rho = 2
    iso-surface is empty. Max p/p0: 30.8 (0.05), 3.41 (0.5 and 1.0), 3.42 (1.2).
  - Fronts: thermal front (T = 0.1) absent from t = 0.05 on (T = 0.1 iso-surface empty). Pressure-jump radius (p >= 2 p0) = 0.428 (0.05)
    and at the box edge 0.492 (flag "edge") from t = 0.10 on. Max -drho/dr radius 0.164 (0.5), 0.195 (1.0), 0.211 (1.2);
    max |drho/dr| radius 0.102 / 0.133 / 0.148.
  - Energy: kinetic peaks at 1.18e-5 (t = 0.20-0.25), 0.6% of E0 = 1.975e-3 (baseline 5.34e-4, 27%); 6.77e-6 at t = 1.2.
    Thermal minus background 1.975e-3 -> 1.968e-3.
  - Conservation (max over outputs): mass 3.2e-12, energy (incl. background) 2.4e-12, momentum/mass0 < 2.2e-20. Both drift linearly with
    step count (about 6e-17 per step).
  - Limiter counts are zero at every step (all 3 RK stages). Min p over all stages 2.35e-4; min rho over all stages 0.12358.
  - Sphericity (max/min over 14 rays): t = 0.5 absgrad 1.057, neggrad 1.039, rho-peak 1.027, p-jump 1.730 (edge-clipped);
    t = 1.2: 1.069 / 1.010 / 1.087 / 1.730. Thermal: n/a.
  - Wall time 20.3 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.500) is 5.94 +- 0.25 ms.
  - Field dt vs JAX-Fluids dt_next: <= 1.6e-15 at every step. h5 T vs p/(rho R): <= 5.2e-16.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

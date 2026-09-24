# P2 point explosion, lane C3 (kappa0 = 0.216, beta = 3, mu = 1.008e-1)

Spec: `../P2_SPEC.md`. Only kappa0 and mu differ from lanes S and C03.

## Files
- `build_case.py` writes `case_C3_{32,64,128}.json` and `numerical_setup.json`. It builds the numerical setup
  from JAX-Fluids' own `examples/examples_3D/01_tgv/numerical_setup.json`. `--check` rebuilds from the REMOTE
  clone and byte-compares; every job runs it first.
- `preflight.py` + `P2_C3_preflight.slurm`: the sec. 7.1 CPU pre-flight at 32^3, including the E1-wrapper check
  with CUSTOM kappa and both limiters active. Output: `results_32_preflight/preflight.json`.
- `run_pilot.py` + `P2_C3_run64.slurm`: the sec. 7.2 GPU run (L40S), then the sec. 8 diagnostics in the same job.
- `diagnostics.py` (+ `P2_C3_diag.slurm` to rerun it alone on CPU): sec. 8 CSV, summary and PNGs.
- `deploy.sh` (E1 pattern, prints sha256 on both sides), `PROVENANCE.txt` (source commit, L017).

## Case (sec. 2-3)
- Unit box [0,1]^3, PERIODIC on all six faces (as P1). The shock stays inside r < 0.36 up to t = 1.2.
- rho = 1.0 (float), u = v = w = 0.0, p = the sec. 3 lambda verbatim (T = 1e-3 + 0.999*0.5*(1 - tanh((r-0.08)*128))).
- Ideal gas, gamma = 1.6666666666666667, R = 0.6 (c_v = 0.9, c_p = 1.5). All nondimensionalization references 1.0.
- `thermal_conductivity`: CUSTOM `"lambda T: 0.216 * T**3"`. `dynamic_viscosity`: CUSTOM 0.1008. bulk_viscosity 0.0.
- end_time 1.2, save_dt 0.05. Output primitives: density, velocity, pressure, temperature.

## Numerical setup (sec. 5)
TGV file unchanged except: all three physics flags true (volume force false), double precision compute and
output, plus the two blocks below.

**Positivity block (inside `conservatives`), exact:**
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Source read at JAX-Fluids 819edcd:
- `input/numerical_setup/read_positivity.py` reads seven keys: `flux_limiter` (str, one of
  `TUPLE_POSITIVITY_FIXES` = SIMPLE / NASA / HAS; default False = off), `flux_partition` (UNIFORM / CELLSIZE /
  WAVESPEED; default UNIFORM), `is_interpolation_limiter` (default False), `limit_velocity` (default False), and
  three diffuse-interface-only keys (`is_thinc_interpolation_limiter`, `is_volume_fraction_limiter`,
  `is_acdi_flux_limiter`). The last three are left absent, so they default to False.
- `data_types/numerical_setup/conservatives.py:76-83` defines the `PositivitySetup` NamedTuple with those 7 fields.
- `solvers/positivity/limiter_flux.py`: NASA (Wong et al. 2021) and SIMPLE are binary switches to a first-order
  WENO1/HLLC flux. The HAS branch is marked "TODO NEEDS UPDATE", so it is not used.
- `solvers/positivity/limiter_interpolation.py`: with `limit_velocity` false, only density and pressure of the
  WENO face values are replaced by WENO1 values where they fall below the threshold.
- Thresholds in double precision (`config/precision.py:54-55`): density 1e-12, pressure 1e-10, for both
  limiters. The background p0 = 6e-4 and rho0 = 1 are far above these, so the limiters fire only if a state
  nearly vanishes. Zero counts are therefore possible.

**Logging block (inside `output`):** `{"is_positivity": true, "is_only_last_stage": false}`. With this,
`step_information.positivity` holds one entry per RK3 stage, so all three stages are counted. The counts are not
in the h5 files. `run_pilot.py`'s `after_step_end` callback sums them per step into `steps.csv`.

## Expected numbers (sec. 6), and grid-sampled values from the cell centres (i+0.5)/N
No cell centre sits on the sphere centre (0.5 is a cell face for even N). The sampled peak is T = 1 - 4e-8
at 64^3, so the "sampled-peak correction" is below 1e-7.

| quantity | spec 64^3 | sampled 32^3 | sampled 64^3 | sampled 128^3 |
|---|---|---|---|---|
| max T | 1 | 0.9999987 | 0.99999996 | 0.99999999 |
| acoustic dt | 2.60e-3 | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 8.48e-5 | 3.3909e-4 | 8.4771e-5 | 2.1193e-5 |
| heat dt (c_v) | - | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 |
| viscous dt | 2.6e-4 | 1.0380e-3 | 2.5950e-4 | 6.4876e-5 |
| acoustic / heat_cp | ~31 | 15.4 | 30.7 | 61.4 |
| viscous / heat_cp | ~3 | 3.06 | 3.06 | 3.06 |
| lambda_diff (c_v) = 12 alpha_max/dx^2 | - | 2.95e3 | 1.18e4 | 4.72e4 |
| lambda_ac = 3 c_max/dx | - | 96 | 192 | 384 |

Energy at t=0 (cell sums): the thermal total is 2.875e-3 at 64^3 and 2.834e-3 at 32^3. Minus the 9.0e-4
background, E0 = 1.975e-3 (64^3) and 1.934e-3 (32^3). The spec's sharp-sphere E0 is 1.928e-3. The continuous tanh
edge adds pi^2 delta^2/(4 r0^2) = +2.4%; 64^3 reproduces that (+2.4%). At 32^3, dx = 4 delta, so cell sampling
of the edge gives only +0.3%. The Sedov numbers in sec. 3 use the sharp E0.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3/)
- `results_32_preflight/preflight.json`
- `results_64/point_explosion_C3_64*/domain/data_*.h5` (JAX-Fluids) and `output.log`
- `results_64/steps.csv`, `wall_steps.csv`, `run_meta.json`, `conversion.json`, `timing.json`
- `results_64/snapshots_npy/cons_t*.npy` ((5,N,N,N) float64) + `.json` sidecars
- `results_64/diagnostics/` (diagnostics.csv, summary.json, PNGs)
- `logs/*.log` (Slurm)

## Jobs
- Pre-flight job 23686224 (CPU, 32^3): all 23 checks pass (`preflight.json` `all_pass` true).
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly;
    p - 0.6 T = 0; v = 0; T field vs numpy analytic 3.9e-16.
  - First dt 3.39086e-4 = heat (c_p) limit, rel 1.4e-15 vs the formula. Acoustic 5.2083e-3 (x15.4), viscous
    1.0380e-3 (x3.06), heat (c_v) 2.0345e-4. The dt stored after step 1 matches the formula to 1.6e-15.
  - 20 RK3 steps, finite (t = 9.72e-3). Mass rel -4.4e-16, energy (incl. background) rel -9.2e-16, momentum
    / mass0 < 1e-20. Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.760, min rho 0.880,
    max Mach 0.40, dt 7.65e-4 (the peak has cooled).
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 5.5e-14; least-squares dt equals the
    stepper's dt exactly. The wrapper's compute_rhs returns non-None counters for both limiters, so the limiters
    are in its graph. f eager vs jit 1.2e-15. jvp finite (norm 1.68e4).

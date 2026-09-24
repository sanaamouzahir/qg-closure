# P2 point explosion, lane C3_mu1em6 (kappa0 = 0.216, beta = 3, mu = 1.0e-6)

Rerun of lane C3 (`../C3/`) at 64^3 with the viscosity DECOUPLED from the conduction.
Spec: `../P2_SPEC.md`. Its sec. 4 mu column (mu = 0.7 kappa0/c_p = 1.008e-1 for C3) is SUPERSEDED for this lane.

## The one change: mu = 1.008e-1 -> 1.0e-6 (user-approved, 2026-09-24)
- Why: at mu = 0.7 kappa0/c_p the C3 64^3 run (job 23687584) was viscous-bound from step 97 (t = 0.0133) to the end.
  Max Mach was 0.46, max rho 1.19, and the kinetic share stayed below 1%. So there was no blast.
- This rerun keeps everything else identical, so it isolates the conduction effect.
- mu = 1.0e-6 is the value lane S already uses, so the viscous path still runs.
- Code: `build_case.py` sets `MU = 1.0e-6`. Only `dynamic_viscosity.value` and `case_name` differ from the C3 case files.
- Other edits vs `../C3/` (labels only): `LANE = "C3_mu1em6"` (file names `case_C3_mu1em6_*.json`),
  slurm job names / lane path, deploy target path, and the printed sec.-6 viscous expectation in `run_pilot.py`.
  `numerical_setup.json` is a byte copy of C3's (identical numerics, incl. the positivity and logging blocks).

## Files
Same roles as in `../C3/README.md`: `build_case.py` (`--check` rebuilds from the REMOTE JAX-Fluids TGV file
and byte-compares), `preflight.py` + `P2_C3_mu1em6_preflight.slurm` (sec. 7.1, 32^3 CPU, incl. the E1-wrapper
check with CUSTOM kappa and both limiters), `run_pilot.py` + `P2_C3_mu1em6_run64.slurm` (sec. 7.2 L40S run
plus the sec. 8 diagnostics), `diagnostics.py` (+ `P2_C3_mu1em6_diag.slurm`), `deploy.sh`, `PROVENANCE.txt`.

## Case
As C3: unit periodic box, rho = 1.0, v = 0, p = the sec. 3 lambda verbatim, ideal gas gamma = 5/3, R = 0.6
(c_v = 0.9, c_p = 1.5), `thermal_conductivity` CUSTOM `"lambda T: 0.216 * T**3"`,
`dynamic_viscosity` CUSTOM **1.0e-6**, bulk viscosity 0. end_time 1.2, save_dt 0.05.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected first-step limits (CFL 0.5 incl.; grid-sampled at the cell centres)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p) | 3.3909e-4 | 8.4771e-5 (spec 8.48e-5) | 2.1193e-5 |
| heat dt (c_v) | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.2 | 6.54 |
| acoustic / heat_cp | 15.4 | 30.7 | 61.4 |

Heat (c_p) binds at t = 0. At 64^3 dt_visc = 26.2 min rho, so viscous binds only if that falls below the other two limits (min rho < 3.2e-6 against the t=0 heat limit).
Risk (sec. 6): with mu tiny the centre may empty as in lane S (min rho 0.015). alpha = kappa T^3/(rho c_v) could then spike and collapse dt.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_mu1em6/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23688832 (CPU, 32^3, node3103): all 23 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 0); min T = 1e-3 exactly;
    p - 0.6 T = 0; v = 0; T field vs numpy analytic 3.9e-16. E0 (excl. background) 1.934e-3.
  - First dt 3.39086e-4 = heat (c_p) limit, rel 1.4e-15 vs the formula. Acoustic 5.2083e-3 (x15.4),
    viscous 104.63 (x3.1e5; C3 had x3.06), heat (c_v) 2.0345e-4. Dt stored after step 1 matches the formula to 1.4e-15.
  - 20 RK3 steps, finite (t = 9.731e-3). Mass rel 0, energy (incl. background) rel -9.2e-16, momentum/mass0 < 2e-20.
    Limiter counts 0 in all 60 stages and at t=0. After 20 steps: max T 0.760, min rho 0.860, max Mach 0.209,
    dt 7.33e-4. (C3: 0.760, 0.880, 0.40, 7.65e-4.)
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 1.9e-14; least-squares dt equals the
    stepper's dt to 5.6e-16. Wrapper counters non-None for both limiters. f eager vs jit 2.4e-15. jvp finite (norm 1.70e4).
- 64^3 production job 23689824 (L40S): submitted.

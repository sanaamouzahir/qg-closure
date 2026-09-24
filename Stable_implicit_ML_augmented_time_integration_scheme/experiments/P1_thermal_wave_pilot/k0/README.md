# P1 thermal-wave pilot: lane k0 (kappa0 = 4.5e-7)

The spec is `../P1_SPEC.md`. This lane runs 64^3 first, then 128^3.

## What is set up
- `build_case.py` builds `case_thermal_wave_pilot_k0_{32,64,128}.json` and `numerical_setup.json`. The numerical setup is the TGV file from JAX-Fluids 819edcd, with convective, viscous and heat flux all on, volume force off, and float64 compute and output. The rho lambda is checked byte for byte against the spec string.
- Physics: gamma 5/3, R = 0.6, p0 = 0.6, rho = 1/T at t=0, mu = 2.1e-7 (constant), kappa(T) = 4.5e-7 T^3. All four reference values are 1. The box is periodic and runs to end_time 2.0, saving every 0.1.
- Numerics: RK3 with CFL 0.5, WENO5-Z / HLLC / EINFELDT / CHAR-PRIMITIVE, CENTRAL4 dissipative stencils, 5 halo cells.
- **Positivity knob: OFF.** The TGV file has no positivity block, so JAX-Fluids uses its defaults (all limiters False). The run logs this and writes it to `run_meta.json`. Revisit if min rho gets close to 0.
- `preflight.py` (CPU, 32^3) runs checks a to e from spec section 6. `run_pilot.py` (GPU) runs the simulation, converts snapshots and times t_f. `diagnostics.py` produces the section 8 CSVs and PNGs.
- Slurm scripts: `P1_k0_preflight.slurm` (mit_normal, CPU), and `P1_k0_run64.slurm` / `P1_k0_run128.slurm` (mit_normal_gpu, one L40S, 8 cores, 64G, 4 h).

## Expected numbers (spec section 5, recomputed on the cell-centre grid)
| grid | acoustic dt | heat dt (c_p) | heat dt (c_v) | viscous dt | sampled max T |
|---|---|---|---|---|---|
| 32^3 | 1.649e-3 | 1.641e-2 | 9.85e-3 | 49.9 | 9.9794 |
| 64^3 | 8.249e-4 (spec 8.23e-4) | 4.122e-3 (spec 4.07e-3) | 2.47e-3 | 12.5 (spec "~25") | 9.9674 |
| 128^3 | 4.118e-4 (spec 4.12e-4) | 1.018e-3 (spec 1.02e-3) | 6.11e-4 | 3.11 (spec "~6") | 9.9987 |

Notes on the table:
- The spec's viscous column leaves out the CFL factor 0.5. The other two columns include it. This does not change which limit binds.
- Cell-centre sampling misses the exact peak T = 10. At 32^3 the sampled peak is 9.979, which is outside the spec's literal "10 ± 1e-3". The pre-flight therefore checks the IC against the exact sampled value (tolerance 1e-12) and reports the literal tolerance separately.
- Face tail: the analytic value on the face plane is 8.0e-3. The boundary cell layer sits dx/2 inside the face, so it reads 1.6e-2 at 32^3, 1.1e-2 at 64^3 and 9.5e-3 at 128^3. The IC Gaussians are not periodised, so the field has a small jump across each periodic face.

## Outputs (remote, mirroring this folder)
- `results_<N>/thermal_wave_pilot_k0_<N>/domain/data_*.h5`: JAX-Fluids output (21 files).
- `results_<N>/step_history.csv`, `run_meta.json`, `conversion.json`, `timing.json`.
- `results_<N>/snapshots_npy/cons_t*.npy`: (5,N,N,N) float64, interior only, each with a sidecar json.
- `results_<N>/diagnostics/`: `diagnostics.csv`, `fronts.csv`, `summary.json` and PNGs.
- `logs/`: the Slurm logs.

## Jobs
- Pre-flight: 23680028 (CPU, node1622). PASS. The two spec-literal peak tolerances fail by design, as explained above.
- 64^3: 23680258 (L40S, node3006). 2109 steps, simulate took 84 s. t_f = 3.49 ms, wall per step 11.5 ms.
- 128^3: 23680627 (L40S, node3006). 4218 steps, simulate took 398 s. t_f = 30.5 ms, wall per step 82.8 ms.
- First dt: 8.2485e-4 (64^3) and 4.1178e-4 (128^3). Both equal the recomputed section 5 values, and the acoustic limit binds throughout both runs.

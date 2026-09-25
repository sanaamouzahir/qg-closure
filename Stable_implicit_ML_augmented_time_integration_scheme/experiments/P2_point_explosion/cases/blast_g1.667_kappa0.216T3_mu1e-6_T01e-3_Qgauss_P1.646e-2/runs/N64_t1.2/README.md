<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `Q10` (old folder `experiments/P2_point_explosion/Q10/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | `lambda x, y, z, t: 8.36 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)` (steady total-energy source, discrete power P = 1.6458342e-2) |
| case JSON | `setup/case_Q10_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `ad6cc3ce2f7699acbb8d89409f4e5224db83d4c1` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline plus a 10x steady Gaussian energy source (Q0 = 8.36, P = 1.646e-2 = 10 E0/t_end): a driven blast.

**Jobs.** pre-flight 23693175 (CPU 32^3, all_pass; expected-fail E1 check excluded); production 23693394 (L40S).

**First dt.** 8.477106e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 63405 steps to t = 1.200005; lambda_diff/lambda_ac (c_v) 61.4 (t=0) -> 509 (t=1.0) -> 563 (t=1.2); interpolation limiter active from t = 1.175 (shock at the box face); budget <= 2.65e-12; wall 20.9 ms/step; t_f 6.35 +- 0.32 ms.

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

# P2 point explosion, lane Q10 (baseline + sustained Gaussian heat source: a driven blast)

Variant lane of the P2 set ([`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md)). Baseline = lane C3_mu1em6 (`../C3_mu1em6/`):
gamma 5/3, R 0.6, kappa = 0.216*T^3, mu = 1e-6, 64^3, t_end 1.2, save_dt 0.05, TGV numerics, NASA flux limiter +
interpolation limiter. Everything is identical to the baseline except the items below.

## The change: a steady total-energy source at the centre (JAX-Fluids built-in custom_forcing)
Q(x) = Q0 exp(-r^2/(2 s^2)), s = 0.05, centre (0.5, 0.5, 0.5), r = |x - centre|.
- Power P = 10 E0 / t_end = 1.6458e-2 (E0 = 1.975e-3 = the baseline's tanh-profile blast energy at 64^3).
- Q0 = P / ((2 pi)^1.5 s^3) = 8.36 (written as the literal 8.36; 2 s^2 = 0.005).
- Why: a hot core by construction. It tests whether lambda_diff/lambda_ac stays >= 10 over the horizon, and what the
  explicit step then costs.

### Case file (`build_case.py`: `FORCINGS`, `SOURCE_LAMBDA`)
```json
"forcings": {"custom_forcing": {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0,
  "p": "lambda x, y, z, t: 8.36 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)"}}
```

### Numerical setup: ONE NUMERICS-SETUP CHANGE vs the baseline
```json
"active_forcings": {"is_custom_forcing": true}
```
All other keys of `numerical_setup.json` are byte-identical to the baseline's (checked with a JSON diff; the only
difference is this block). `build_case.py --check` rebuilds both files from the remote JAX-Fluids TGV file.

### How JAX-Fluids 819edcd uses it (re-read in a clone at 819edcd2f496e1719d1f7db751d06b9fd9a1f3cc)
- `input/case_setup/read_forcing.py:320-360`: one entry per primitive (rho, u, v, w, p), all five required, each a
  float or a `"lambda x, y, z, t: ..."` string. The lambda's argument names must be exactly (x, y, z, t)
  (`input/setup_reader.py:170-176`, co_varnames check). `jnp` is the only module in scope. A float becomes
  `ones_like(x) * value` (`setup_reader.py:203-206`). Non-dimensionalisation is identity (all reference values are 1).
- `data_types/numerical_setup/active_forcings.py:3-13` + `input/numerical_setup/read_active_forcings.py`: key `is_custom_forcing`.
- `forcing/forcing.py:700-720`: the source is evaluated on the cell-centre mesh grid, stacked in primitive order.
- `solvers/space_solver.py:394-410`: the stack is added straight to the CONSERVATIVE rhs. So the "p" slot is a
  total-energy source dE/dt, and rho/u/v/w are zero.
- `simulation_manager.py:585-595`: forcings are computed once per step at the step-start state and time, then held
  fixed across the RK stages. This is exact for a steady source. SSP-RK3 adds exactly dt*S per step.
- `compute_time_step_size` (`simulation_manager.py:611-625`) takes no forcing input, so the source does not change dt directly.

## Code changes vs `../C3_mu1em6/`
- `build_case.py`: `LANE = "Q10"`; `FORCINGS` block in the case; `ACTIVE_FORCINGS` in the numerical setup.
- `preflight.py`: new block (s): active_forcings as parsed; source from JAX-Fluids' own `compute_custom_forcing` vs numpy
  (independent path); P_discrete both ways vs the continuum and target values. Block (d) adds the ENERGY BUDGET over 20
  steps: E(t20) - E(0) = P_discrete t20, residual relative to P t < 1e-6 (the lane STOPS if it fails).
  Block (e): the E1-wrapper check FAILS BY DESIGN, because `e1_wrapper.Residual.f` passes no forcing_buffers. It is run
  and reported, but kept out of `all_pass`. An extra check tests the EULER step against u + dt (f(u) + S), with S from
  JAX-Fluids' own source buffer. `e1_wrapper.py` is not modified.
- `run_pilot.py`: records P_discrete (JAX-Fluids buffer at t=0 and numpy) and E_total(0) in `run_meta.json`. The per-step
  jitted reduction also returns E_total, written to the `steps.csv` column `E_total`, so the budget can be checked at
  every step. The progress lines print the budget residual (also at steps 1, 2 and 20). `timing.json` records
  `t_f_excludes_source: true`, because the E1 wrapper f has no source add.
- `diagnostics.py`: adds per-output E_injected = P t, the budget residual (absolute and relative to P t; checked < 1e-6),
  and the per-step budget from `steps.csv`. Also a log-log fit R = A t^n of the shock radius (pressure jump and
  max(-drho/dr), windows t >= 0.3 and t >= 0.6, only outputs where the shock is inside the box on all 6 axis rays),
  xi = R/(P t^3/rho0)^(1/5) per output, and `ts_energy_budget.png` / `ts_shock_radius_loglog.png`.
  Note: `E_total_rel` now includes P t, so it is not a conservation error. The conservation statement is the budget residual.
- Slurm job names `p2_Q10_*`, lane path, `deploy.sh` target path. Everything else is a byte copy of the baseline.

## Expected numbers
| quantity | 32^3 | 64^3 |
|---|---|---|
| P_discrete = sum(Q dV) (cell centres) | 1.6458342e-2 | 1.6458342e-2 |
| P continuum of the 8.36 literal, Q0 (2 pi)^1.5 s^3 | 1.6458342e-2 (equal to 1e-15) | same |
| P target 10 E0/t_end | 1.6458333e-2 (literal rounding +5.5e-7) | same |
| max Q on the grid (cell nearest the centre) | 7.22 | 8.06 |
| first dt (heat c_p binds; source does not enter dt) | 3.3909e-4 | 8.4771e-5 (baseline 8.477106e-5) |
| acoustic / viscous / heat c_v dt at t=0 | 5.2083e-3 / 104.6 / 2.0345e-4 | 2.6042e-3 / 26.2 / 5.0863e-5 |
| lambda_diff/lambda_ac (c_v) at t=0 | 30.7 | 61.4 |
| energy injected by t | P t (1.6e-4 after the 20 pre-flight steps, t ~ 9.7e-3) | 1.975e-2 at t = 1.2 (10 E0) |

Rough estimates (orders of magnitude only):
- Initial heating rate at the centre: Q/(rho c_v) = 9 per unit time at rho = 1.
- If conduction carries P out of r ~ s: T_core^4 ~ P/(4 pi s kappa0), so T_core ~ 0.6.
- If the core empties to rho ~ 1e-2 at T ~ 0.6: alpha_cp ~ 3, heat dt ~ 4e-6, i.e. ~3e5 steps (~2 h at the
  baseline's 22 ms/step). A dt collapse is possible and is a result. The 3.5 h wall-budget guard stops the loop cleanly,
  and the post-steps run on whatever outputs exist.
- Shock: R = xi (P t^3/rho0)^(1/5), exponent 0.6. (P t^3)^(1/5) = 0.491 at t = 1.2. If xi >~ 1, the shock reaches the box
  faces (r = 0.5, periodic images) near t_end. The p-jump 'edge' flag marks it, and those outputs are excluded from the fit.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/Q10/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json,
timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23693175 (CPU, 32^3, node1622): `all_pass` true (the expected-fail E1 check is excluded). `build_case --check` IDENTICAL.
  - Source: active_forcings parsed with only is_custom_forcing true. Their source buffer has rho/u/v/w slots exactly 0,
    and the p slot vs numpy is 8.9e-16. P_discrete = 1.6458342e-2 (JAX-Fluids buffer = numpy = continuum of the literal, rel 2e-16).
  - IC as the baseline. First dt 3.39086e-4 = heat (c_p), rel 1.4e-15 vs the formula.
  - 20 steps (t = 8.882e-3), finite. Energy gain 1.46181e-4 vs P t = 1.46181e-4, residual -1.7e-14 relative to P t.
    Mass rel -5.6e-16. Limiter counts 0. Max T 0.812, min rho 0.873, max Mach 0.185.
  - E1 wrapper: EULER step vs u + dt f(u) gives rel err 0.158 (EXPECTED FAIL: no forcing in the wrapper; |S|/|f| = 0.161).
    EULER step vs u + dt (f + S) gives rel err 4.4e-14. Eager vs jit 1.7e-15. jvp finite.
- 64^3 production job 23693394 (L40S, node4107): status ok. 63405 steps to t = 1.200005 (baseline: 430). Simulate 1520 s.
  25/25 outputs finite. 0 failed consistency checks.
  - First dt 8.477106e-5, heat (c_p) bound (= baseline). Heat (c_p) binds at EVERY step. dt peaks at 3.15e-4 (t = 0.059),
    falls to 2.0e-5 (t = 0.25), 2.4e-5 (t = 0.5), and 1.07e-5 at t = 1.2 (the minimum).
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 17.7 (0.05), 22.2 (0.1), 220 (0.2), 254 (0.5), 509 (1.0), 563 (1.2).
    The alpha max sits in the centre cell (r = 0.0135) at every output except t = 0.1 and 0.3 (r = 0.034).
  - Energy budget |E(t) - E(0) - P t|/(P t): at most 2.65e-12 over all outputs and all steps (largest at the last step).
    Mass rel at most 1.95e-12. Momentum/mass0 < 5e-19.
  - Interpolation limiter ACTIVE from step 61079 (t = 1.175): 2.61e6 counts over 2327 steps (at most 2160 per step).
    The flux limiter count stays 0. At that time the p-jump radius on the axes is 0.486-0.492, against the box face at 0.5.
  - Wall 20.9 ms/step (steps >= 10). t_f = 6.35 +- 0.32 ms (t = 0.5, without the source add).
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

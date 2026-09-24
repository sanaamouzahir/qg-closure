# P2 point explosion, lane C3_T0 (kappa0 = 0.216, mu = 1.0e-6, T_0 = 1e-4)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`, T_0 = 1e-3) at 64^3 with a ten times colder ambient.
Spec: `../P2_SPEC.md` + `../P2_VARIANTS_SPEC.md` (lane row C3_T0). P2_SPEC sec. 3 T0 = 1e-3 and the sec. 4 mu column
are SUPERSEDED for this lane.

## The one change vs C3_mu1em6: T_0 1e-3 -> 1e-4 (P2_VARIANTS_SPEC.md, 2026-09-24)
- p lambda (verbatim):
  `"lambda x, y, z: 0.6*(1.0e-4 + 0.9999*0.5*(1.0 - jnp.tanh((jnp.sqrt((x-0.5)**2+(y-0.5)**2+(z-0.5)**2) - 0.08)*128.0)))"`
  (T0 literal 1.0e-3 -> 1.0e-4; the (T_s - T_0) literal 0.999 -> 0.9999; 1.0e-4 + 0.9999 == 1.0 exactly in float64).
- p_0 = 6e-5, c_0 = sqrt(gamma R T_0) = 0.01. p_0 is still far above the limiter eps (1e-10 for p).
- Why: a colder ambient gives a stronger shock (Mach x3.16), a stronger rarefaction behind it, and a chance that
  the positivity limiters fire. It also tests whether the thermal front behaves differently.
- Unchanged: gamma = 5/3, R = 0.6, kappa0 = 0.216 (`"lambda T: 0.216 * T**3"`), mu = 1.0e-6, rho = 1, v = 0,
  T_s = 1, r0 = 0.08, delta = 1/128, numerics (`numerical_setup.json` is a byte copy of C3_mu1em6's), end_time 1.2,
  save_dt 0.05. Case files differ from C3_mu1em6 only in `case_name` and the two p-lambda literals.

## Code changes vs `../C3_mu1em6/` (grep for 1.0e-3, 1e-3, 0.999, 6e-4, 9e-4, 1.2e-3, 1.928e-3, T0, T_FRONT, 8.48e-5)
- `build_case.py`: `LANE = "C3_T0"`; new `T0_LITERAL = "1.0e-4"`, `DT_LITERAL = "0.9999"` (asserted to sum to 1.0);
  the p lambda is written from them.
- `preflight.py`: new `parse_p_lambda()` (regex fullmatch of the sec.-3 lambda) reads R coefficient, T0, T_s - T0, r0,
  1/delta from the case JSON. Replaced the hard-coded `T0_BG, TS, R0, INV_DELTA = 1.0e-3, 1.0, 0.08, 128.0`.
  E_bg nominal and E0_sharp were `0.6*...` -> `RGAS*...` with the parsed T0. IC check `min T == 1e-3 (+-1e-9)` ->
  `min T == T0 (rel 1e-6)` (verdict `a_minT_eq_T0(rel1e-6)`); `p == 0.6*T` -> `p == R*T` (`a_p_eq_RT(1e-15)`);
  `c_their_cp_eq_1.5` renamed `c_their_cp_eq_gamma_R_over_gamma_m1` (same value test). New verdicts: `k_T0_eq_1e-4`,
  `k_T0_plus_dT_eq_1_exactly`, `k_plambda_coef_eq_R`, `k_r0_invdelta_unchanged`. New block `case_constants`
  (T0, p0, c0, E_bg, E0_sharp).
- `run_pilot.py`: same `parse_p_lambda()`; asserts coefficient == R and T0 + dT == 1; writes `T0`, `Ts`, `r0`,
  `inv_delta`, `p_lambda` into `run_meta.json`. Hard-coded `EXPECTED_S6` table -> `expected_s6()` from CFL, c_p,
  kappa0, mu (sharp spot; same values as the baseline because the spot sets them).
- `diagnostics.py`: `T0 = 1.0e-3` constant removed; T0 read from `run_meta.json` (required key, no default).
  p0 = R T0 and E_bg = p0/(gamma-1) follow. Thermal front: primary level `100*T0` = **0.01** (quantity `thermal`,
  column `thermal_r_axis_mean`, `sph_thermal_maxmin`), plus the baseline's absolute level **T = 0.1** (quantity
  `thermal_abs`, columns `thermal_abs_r_axis_mean`, `sph_thermal_abs_maxmin`) on the same axis lines and 14 rays.
  The axis-line vs trilinear-ray L003 check covers both. Iso-surfaces at t = 0.5: rho = 2, T = 0.01 and T = 0.1.
  Pressure-jump level 2 p0 (= 1.2e-4 here) and its convention string now come from p0. `EXPECTED_FIRST_DT` table ->
  CFL*0.1*dx^2*c_p/kappa0 from run_meta.
- Slurm files renamed `P2_C3_T0_*.slurm` (job names `p2_C3T0_*`, lane path); `deploy.sh` target path. No other changes.
- Local smoke test of `diagnostics.py` on a synthetic 32^3 run dir (stub h5py): runs, both front levels written,
  axis-vs-ray check 0.0.

## Positivity block (unchanged from C3, see `../C3/README.md` for the 819edcd source reading)
```json
"positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
               "is_interpolation_limiter": true, "limit_velocity": false}
```
Logging: `{"is_positivity": true, "is_only_last_stage": false}` (all 3 RK stages counted).

## Expected numbers (hand-computed 2026-09-24, numpy on the cell centres; CFL 0.5 incl.)
| quantity | 32^3 | 64^3 | 128^3 | baseline (T_0 = 1e-3) |
|---|---|---|---|---|
| sampled max T | 0.9999986984 | 0.9999999593 | 0.9999999928 | 0.9999986995 / ...593 / ...928 |
| min T | 1e-4 | 1e-4 | 1e-4 | 1e-3 |
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 | same |
| heat dt (c_p) | 3.3909e-4 | 8.4771e-5 | 2.1193e-5 | same |
| heat dt (c_v) | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 | same |
| viscous dt (nu = 1e-6/rho) | 104.6 | 26.16 | 6.54 | same |
| acoustic / heat_cp | 15.36 | 30.72 | 61.44 | same |
| lambda_diff/lambda_ac (c_v) | 30.7 | 61.4 | 122.9 | same |
| E_thermal total (grid) | 2.0255e-3 | 2.0670e-3 | 2.0654e-3 | 2.8337e-3 / 2.8752e-3 / 2.8736e-3 |
| background p0/(gamma-1) | 9.0e-5 | 9.0e-5 | 9.0e-5 | 9.0e-4 |
| E0 excl. background (grid) | 1.9355e-3 | 1.9770e-3 | 1.9754e-3 | 1.9337e-3 / 1.9752e-3 / 1.9736e-3 |

E0 sharp sphere = 1.9300e-3 (baseline 1.9283e-3). Heat (c_p) binds at t = 0 at every grid.
Sedov estimates (gamma = 5/3, xi0 = 1.152; reference only): r_s = 0.330 t^0.4 as before; shock Mach = 13.2 t^-0.6
(52.6 / 20.0 / 13.2 / 11.8 at t = 0.1 / 0.5 / 1.0 / 1.2; baseline 16.6 / 6.3 / 4.2 / 3.7);
post-shock p2/p0 = 3450 / 500 / 218 / 175 (baseline 345 / 50 / 22 / 17.5).
Risks to watch: min p and min rho in the rarefied centre; limiter counts per output; dt collapse if alpha_cv spikes.

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_T0/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json,
conversion.json, timing.json, snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
(filled in as they run)

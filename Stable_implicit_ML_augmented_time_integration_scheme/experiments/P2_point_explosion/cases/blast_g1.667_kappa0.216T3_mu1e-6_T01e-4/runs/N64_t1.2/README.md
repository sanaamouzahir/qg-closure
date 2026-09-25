<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-4 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-4` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_T0` (old folder `experiments/P2_point_explosion/C3_T0/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.0001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_T0_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `ce5d5e76f0b9fa7c08860d8893e2071713e16e39` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline with a 10x colder ambient, T_0 = 1e-4 (stronger shock).

**Jobs.** pre-flight 23692569 (CPU 32^3, 27/27 pass); production 23692830 (L40S).

**First dt.** 8.477106e-5 (heat c_p); heat binds steps 1-380, acoustic from step 381 (t = 0.812).

**Headline numbers.** 428 steps to t = 1.20374; max p/p0 493 (t=0.5); limiters 0; lambda_diff/lambda_ac (c_v) 61.4 -> 1.37 (t=1.2); wall 20.1 ms/step; t_f 6.07 +- 0.31 ms.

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

# P2 point explosion, lane C3_T0 (kappa0 = 0.216, mu = 1.0e-6, T_0 = 1e-4)

Rerun of lane C3_mu1em6 (`../C3_mu1em6/`, T_0 = 1e-3) at 64^3 with a ten times colder ambient.
Spec: [`spec/P2_SPEC.md`](../../../../spec/P2_SPEC.md) + [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md) (lane row C3_T0). P2_SPEC sec. 3 T0 = 1e-3 and the sec. 4 mu column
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
- Deploy: sha256 of all 12 files identical local vs remote (PROVENANCE sha ce5d5e7).
- Pre-flight job 23692569 (CPU, 32^3, node1604): all 27 checks pass (`all_pass` true). `build_case --check` IDENTICAL.
  - Constants parsed from the case JSON: R coefficient 0.6 = R, T0 = 1e-4, T_s - T0 = 0.9999, T0 + (T_s - T0) = 1.0 exactly,
    r0 = 0.08, 1/delta = 128. p0 = 6e-5, c0 = 0.01.
  - IC: rho = 1 exactly; max T = 0.9999986984 = the sampled analytic value (diff 0); min T = 1e-4 exactly; p - R T = 0;
    v = 0; T field vs numpy analytic 3.9e-16. E_thermal total 2.02547e-3 = E0 1.93547e-3 + background 9.0e-5.
    E0 vs the sharp sphere 1.9300e-3: +0.28% (baseline +0.3%).
  - First dt 3.39086e-4 = heat (c_p) limit, rel 1.6e-15 vs the formula. Acoustic 5.2083e-3 (x15.36), viscous 104.63,
    heat (c_v) 2.0345e-4. Dt stored after step 1 matches the formula to 1.6e-15.
  - 20 RK3 steps, finite (t = 9.730e-3). Mass rel -1.1e-16, energy (incl. background) rel -1.1e-15, momentum/mass0 < 1.1e-20.
    Limiter counts 0 in all 60 stages and at t=0. min p over the stages = p0 = 6e-5. After 20 steps: max T 0.760,
    min rho 0.860, max Mach 0.211 (baseline 0.760 / 0.860 / 0.209).
  - E1 wrapper (limiters on, CUSTOM kappa): EULER step vs u + dt f(u) rel err 2.0e-14; dt fit vs dt 2.8e-16; counters
    non-None; f eager vs jit 1.4e-15; jvp finite (norm 1.70e4).
- 64^3 production job 23692830 (L40S, node3403). Status ok. 428 steps to t = 1.20374 (baseline 430).
  All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks out of 286.
  - 1 min 40 s total; simulate 64.6 s.
  - First dt 8.477106e-5, heat (c_p) limit (sharp-spot formula 8.477105e-5, rel 1.2e-7). Acoustic 2.6042e-3, viscous 26.16.
  - Heat (c_p) binds steps 1-380 (t <= 0.8044). Acoustic binds from step 381 (t = 0.812) to the end. Viscous never binds.
    (Baseline: heat 1-383, acoustic from step 384, t = 0.821.)
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 8.45 (0.05), 3.59 (0.10), 1.96 (0.30), 2.95 (0.50), 1.91 (0.80), 1.37 (1.2).
  - Extremes: min rho 0.0652 (t = 1.204, centre cell; baseline 0.0673). min p over the outputs 5.99999999976e-5 and over all
    RK stages 5.99999999850e-5 (= p0 to 2.5e-10 rel; no cell below 0.9999 p0 at any output). Max rho 2.99 at t = 0.5
    (r = 0.243), 3.07 at t = 1.0. Max p/p0 493 (t = 0.5), 224 (t = 1.0), 180 (t = 1.2). Max local Mach 1.25.
  - Fronts: p-jump radius (p = 2 p0 = 1.2e-4) 0.284 (t = 0.5), 0.363 (t = 1.0), 0.382 (t = 1.2). Thermal front T = 100 T0 = 0.01:
    0.254 (t = 0.5), 0.288 (t = 1.0), 0.294 (t = 1.2), present to the end. Front at the baseline level T = 0.1:
    0.136 (t = 0.5), 0.093 (t = 0.80), absent from t = 0.85 on.
  - Energy: kinetic peaks at 5.42e-4 (t = 0.55-0.60), 27.4% of E0 = 1.977e-3. Conservation (max over outputs): mass 3.1e-15,
    energy incl. background 2.4e-14, momentum/mass0 < 1.3e-19.
  - Limiter counts are zero at every step (all 3 RK stages).
  - Wall time 20.1 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.503) is 6.07 +- 0.31 ms.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

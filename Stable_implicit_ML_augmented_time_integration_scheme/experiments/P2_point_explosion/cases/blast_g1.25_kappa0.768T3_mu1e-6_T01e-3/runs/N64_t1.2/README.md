<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.25_kappa0.768T3_mu1e-6_T01e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.25_kappa0.768T3_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `C3_g125_b3` (old folder `experiments/P2_point_explosion/C3_g125_b3/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.25, 0.8 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.768 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | none |
| case JSON | `setup/case_C3_g125_b3_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `a0d982d173a89f633d66f1733b54fb38a317b5ca` (path-only edits of 2026-09-25 are noted there) |

**What it is.** gamma = 1.25 (R = 0.8 = 1/gamma) with beta = 3 held (kappa0 = 0.768).

**Jobs.** pre-flight 23692032 (CPU 32^3, 23/23 pass); production 23692260 (L40S).

**First dt.** 6.357830e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 1579 steps to t = 1.20059; lambda_diff/lambda_ac (c_v) 61.4 (t=0) -> 6.06 (t=1.2), min 5.69; wall 20.9 ms/step; t_f 6.35 +- 0.31 ms.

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

# P2 point explosion, lane C3_g125_b3 (gamma = 1.25, beta = 3 held: kappa0 = 0.768, mu = 1.0e-6)

Variant lane of [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md) (row C3_g125_b3). Baseline = `../C3_mu1em6/` (gamma = 5/3).
Code = real copies of lane `../C3_g125/` (gamma = 1.25, kappa0 = 0.216 held), which already parameterized gamma, R, c_v, c_p
and the p lambda coefficient. The ONLY physics change vs C3_g125 is kappa0.

## Change and reason
| quantity | C3_mu1em6 (baseline) | C3_g125 | C3_g125_b3 |
|---|---|---|---|
| gamma / R | 5/3 / 0.6 | 1.25 / 0.8 | 1.25 / 0.8 |
| c_v / c_p | 0.9 / 1.5 | 3.2 / 4.0 | 3.2 / 4.0 |
| p lambda coefficient (p_s, p_0) | 0.6 (0.6, 6e-4) | 0.8 (0.8, 8e-4) | 0.8 (0.8, 8e-4) |
| kappa | 0.216 T^3 | 0.216 T^3 | **0.768 T^3** |
| beta = kappa0/(r0 c_v) | 3.0 | 0.84 | **3.0** (0.768 = 3 * 0.08 * 3.2) |
| alpha_cp,s / alpha_cv,s | 0.144 / 0.240 | 0.054 / 0.0675 | 0.192 / 0.240 |
| E0 sharp sphere / background (unit box) | 1.928e-3 / 9.0e-4 | 6.856e-3 / 3.2e-3 | 6.856e-3 / 3.2e-3 |

Reason: low gamma at EQUAL initial conduction-to-hydro ratio. Paired with C3_g125 (kappa0 held, beta 0.84) it separates the
gamma effect from the beta effect. alpha_cv,s = 0.240 equals the baseline, so lambda_diff/lambda_ac (c_v) at t=0 is the baseline's.

## Code edits vs `../C3_g125/` (grep for 0.216, 2.26e-4, 5.65e-5, 0.84, C3_g125)
- Label/paths: `C3_g125` -> `C3_g125_b3` in LANE, file names, case_name, slurm job names (`p2_C3g125b3_*`), lane path, deploy target.
- `build_case.py`: `KAPPA0_LITERAL = "0.216"` -> `"0.768"`. Case JSONs differ from C3_g125's in exactly 2 lines (case_name, kappa lambda).
- `run_pilot.py`: printed expectation heat_cp 2.26e-4 -> 6.36e-5 (64), 5.65e-5 -> 1.59e-5 (128).
- `diagnostics.py`: `EXPECTED_FIRST_DT` 2.26e-4 -> 6.36e-5 (64), 5.65e-5 -> 1.59e-5 (128).
- `preflight.py`: label only (kappa0, gamma, R, c_v, c_p all read from the case JSON).
- `numerical_setup.json`: byte copy (identical numerics, positivity NASA + interpolation limiter, logging every stage).

## Expected first-step limits (CFL 0.5 incl.; T = 1 peak; the grid-sampled peak 0.9999987 raises them by ~4e-6 rel)
| quantity | 32^3 | 64^3 | 128^3 |
|---|---|---|---|
| acoustic dt | 5.2083e-3 | 2.6042e-3 | 1.3021e-3 |
| heat dt (c_p = 4.0) | 2.5431e-4 | 6.3578e-5 (spec 6.36e-5) | 1.5895e-5 |
| heat dt (c_v = 3.2) | 2.0345e-4 | 5.0863e-5 | 1.2716e-5 |
| viscous dt (nu = 1e-6 / rho) | 104.6 | 26.16 | 6.54 |
| acoustic / heat_cp | 20.5 | 41.0 | 81.9 |
| lambda_diff/lambda_ac (c_v) = 0.96/dx | 30.7 | 61.4 | 122.9 |

Heat (c_p) binds at t = 0. c_v values equal the baseline's (same alpha_cv).

## Remote outputs (~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/C3_g125_b3/)
`results_32_preflight/preflight.json`; `results_64/` (h5, steps.csv, wall_steps.csv, run_meta.json, conversion.json, timing.json,
snapshots_npy/, diagnostics/); `logs/*.log`.

## Jobs
- Pre-flight job 23692032 (CPU, 32^3, node1603): all 23 checks pass (`preflight.json` `all_pass` true). `build_case --check` IDENTICAL. Deployed sha256 match on all 12 files.
  - IC: rho = 1 exactly; max T = 0.9999986995 = the sampled analytic value (diff 1.1e-16); min T = 1e-3 exactly;
    p - 0.8 T = 0; v = 0; T field vs numpy analytic 3.9e-16. Their c_p = 4.0. kappa CUSTOM vs numpy 2.7e-16.
  - Energy at t=0: thermal total 1.00755e-2 = background 3.2e-3 + E0 6.8755e-3 (+0.28% vs the sharp sphere 6.856e-3; same IC as C3_g125).
  - First dt 2.543141e-4 = heat (c_p) limit, rel 1.1e-15 vs the formula (hand: 2.543131e-4 / T_peak^3 = 2.543141e-4).
    Acoustic 5.20834e-3 (x20.48), viscous 104.63 (x4.1e5), heat (c_v) 2.03451e-4 (= 0.8 x heat c_p).
    lambda_diff/lambda_ac (c_v) = 30.7. Stored dt after step 1 matches to 1.1e-15.
  - 20 RK3 steps finite (t = 6.417e-3). Mass rel -1.1e-16, energy (incl. background) rel -1.0e-15, momentum/mass0 < 6.8e-21.
    Limiter counts 0 in all 60 stages and at t=0. min p over stages 8.0e-4 (= p_0). After 20 steps: max T 0.827, min rho 0.884,
    max Mach 0.209, dt 4.34e-4.
  - E1 wrapper (not required in variant lanes; ran as part of the copied pre-flight): EULER step vs u + dt f(u) rel 9.5e-15, dt fit 7.2e-16,
    f eager vs jit 2.4e-15, jvp finite.
- 64^3 production job 23692260 (L40S, node3510, 2 min 8 s total; simulate 91.3 s). Status ok, COMPLETED. 1579 steps to
  t = 1.20059 (C3_g125: 1373; C3_mu1em6: 430). All 25 outputs finite. t=0 conversion vs manager buffer 0.0. 0 failed consistency checks, 0 null fields.
  - First dt 6.357830e-5, heat (c_p) limit (hand 0.05 dx^2 c_p/kappa0 = 6.35783e-5; T_peak = 0.99999996). Acoustic 2.6042e-3 (x41.0),
    viscous 26.16, heat (c_v) 5.0863e-5. lambda_diff/lambda_ac (c_v) 61.44 = baseline (c_p version 49.15).
  - Heat (c_p) binds at EVERY step, 1-1579 (as C3_g125). Viscous never binds.
  - dt: 6.36e-5 -> 4.6e-4 (0.05) -> 6.3e-4 (0.10) -> local minimum 2.567e-4 (step 779, t = 0.284) -> 1.27e-3 (0.5) -> 1.68e-3 (1.2).
    Global minimum 6.3576e-5 (step 3). No collapse.
  - lambda_diff/lambda_ac (c_v): 61.4 (t=0), 8.92 (0.05), 6.78 (0.10), 12.5 (0.20), 21.9 (0.25), 25.3 (0.30), 9.67 (0.35), 6.56 (0.50),
    5.69 (0.80, min), 5.87 (1.0), 6.06 (1.2). c_p version = 0.8 x. alpha_cv max in the centre cell (r = 0.0135) at t = 0, 0.05, 0.25, 0.30, >= 0.5;
    on a shell r = 0.026-0.071 at t = 0.10-0.20 and 0.35-0.45.
  - Centre emptying: min rho 0.0438 at the t = 0.30 output (centre), 0.0414 over all steps (t = 0.286). Max alpha_cv (t > 0.15) 0.0594 at t = 0.284
    (below the t=0 value 0.240). min rho 0.0503 at t = 1.2 (centre).
    Max T at outputs > 0: 0.493 (0.05) -> 0.217 (0.30) -> 0.191 (0.5) -> 0.124 (1.2), centre from t = 0.30 on.
    Max T over steps 1.0000128 (step 2) vs t=0 0.99999996 (C3_g125 1.0000123, C3_mu1em6 1.0000145: same early overshoot in all three).
  - Flow (from the conservative snapshots): max Mach 0.997 (0.05), 1.66 (0.20), peak 1.888 (t = 0.55, r = 0.266), 1.77 (1.2).
    Max rho 3.67 (0.25), 4.29 (0.5, r = 0.257), 4.45 (0.85, r = 0.321, max), 4.31 (1.2, r = 0.370). Max p/p0 45.1 (0.5), 21.2 (1.0), 17.3 (1.2).
  - Fronts (axis mean): pressure jump 0.288 (0.5) / 0.397 (1.2); neg-grad shock 0.273 / 0.383; thermal front (T = 0.1) 0.212 / 0.226,
    present at every output.
  - Energy: E0 (64^3, excl. background) 7.023e-3. Kinetic 9.9e-4 (0.5), 1.010e-3 at 1.2 (max, 14.4% of E0).
    Thermal minus background 7.023e-3 -> 6.013e-3. Conservation (max over outputs): mass 1.7e-14, energy (incl. background) 6.7e-14,
    momentum/mass0 < 1.9e-19.
  - Limiter counts zero at every step (all 3 RK stages). min p over all stages 8.0e-4; min rho over all stages 0.04144.
  - Sphericity (max/min over 14 rays) <= 1.09 at t = 0.5 and 1.2 for every front.
  - Wall 20.9 ms per step (steps >= 10). t_f (E1 wrapper, t = 0.501) 6.35 +- 0.31 ms.
  - Field dt vs JAX-Fluids dt_next <= 3.1e-14.
  - Diagnostics copied locally to `results_64/diagnostics/` (not committed).

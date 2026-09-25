<!-- layout-v2 run header (restructure 2026-09-25) -->
# blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3 / N64_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3` ([case README](../../README.md)) |
| run | `N64_t1.2`: N = 64^3, end_time 1.2, save_dt 0.05 |
| old lane id | `Q1` (old folder `experiments/P2_point_explosion/Q1/results_64/`; old path, pre-2026-09-25) |
| gamma, R | 1.6666666666666667 (5/3), 0.6 (= 1/gamma, so c_s = sqrt(gamma R T_s) = 1) |
| conductivity | `lambda T: 0.216 * T**3` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 0.001 (ambient), hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| source Q | `lambda x, y, z, t: 0.836 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)` (steady total-energy source, discrete power P = 1.6458342e-3) |
| case JSON | `setup/case_Q1_64.json` |
| provenance | `code/PROVENANCE.txt` LOCAL_GIT_COMMIT `a7d67f24b0a95605367065f08b2b7c57dc2916d6` (path-only edits of 2026-09-25 are noted there) |

**What it is.** Baseline plus a steady Gaussian energy source (Q0 = 0.836, s = 0.05, P = 1.646e-3 = E0/t_end).

**Jobs.** pre-flight 23693073 (CPU 32^3, 29 pass + 1 expected fail); production 23693205 (L40S).

**First dt.** 8.477106e-5 (heat c_p). Heat binds at every step.

**Headline numbers.** 15338 steps to t = 1.20003; energy budget |E_gain - P t|/(P t) <= 4.5e-12 over all steps; lambda_diff/lambda_ac (c_v) 209.2 at t = 1.2 (from the Q1_128 README).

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

# P2 point explosion, lane Q1 (baseline C3_mu1em6 + sustained Gaussian heat source)

Variant lane of [`spec/P2_VARIANTS_SPEC.md`](../../../../spec/P2_VARIANTS_SPEC.md). Baseline = `../C3_mu1em6/` (gamma 5/3, R 0.6, kappa 0.216*T^3,
mu 1e-6, 64^3, t_end 1.2, save_dt 0.05, TGV numerics, NASA flux limiter + interpolation limiter).
Everything not listed below is identical to the baseline.

## The change: a steady energy source at the centre
Q(x) = Q0 exp(-r^2/(2 s^2)), s = 0.05, centre (0.5, 0.5, 0.5), Q0 = 0.836.
- Power P = E0/t_end = 1.975e-3/1.2 = 1.646e-3 (E0 = the baseline's tanh-profile blast energy at 64^3).
  Continuum normalisation (2 pi)^1.5 s^3 = 1.9687e-3, so Q0 = 0.836.
- Why: tests whether a modest sustained source holds the core hot enough for the T^3 conduction stiffness
  (lambda_diff/lambda_ac) to persist over the horizon, and what it does to the blast.
- Mechanism: JAX-Fluids' built-in `custom_forcing` (819edcd, re-read in a clone):
  - Case file: `"forcings": {"custom_forcing": {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0,
    "p": "lambda x, y, z, t: 0.836 * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) / 0.005)"}}`.
    `read_forcing.py:320-360`: all five primitive keys required, float or lambda string, arguments exactly (x, y, z, t).
  - `forcing.py:700-720` stacks the five entries; `space_solver.py:394-410` adds the stack to the CONSERVATIVE rhs.
    So the "p" slot is a total-energy source dE/dt. All reference values are 1, so no unit conversion.
  - Computed once per step at the step-start time (`simulation_manager.py:584-595`), frozen over the 3 RK stages.
    Exact for a steady source. The source does not enter `compute_time_step_size`.
- **Numerics-setup change (recorded explicitly):** `numerical_setup.json` gains
  `"active_forcings": {"is_custom_forcing": true}` (key from `data_types/numerical_setup/active_forcings.py:11`).
  Without it the forcing block is ignored. The TGV-derived rest of the numerical setup is byte-identical to the baseline.
  `build_case.py` adds the key and asserts the TGV file does not already carry it.

## Discrete power (the number that counts)
P_discrete = sum(Q) dx^3 over the cell centres (i + 0.5)/N:
| grid | P_discrete | rel. vs continuum 1.6458342e-3 | max Q on grid |
|---|---|---|---|
| 32^3 | 1.6458342393e-3 | -1.1e-16 | 0.722 |
| 64^3 | 1.6458342393e-3 | -1.1e-16 | 0.806 |
| 128^3 | 1.6458342393e-3 | -1.1e-16 | 0.828 |

Discrete and continuum values agree to round-off. The midpoint sum of a periodic smooth Gaussian converges
exponentially (error ~ exp(-2 pi^2 s^2/dx^2), about e^-200 at s = 3.2 dx). The periodic tail exp(-0.25/0.005) = e^-50 is negligible.
The max-Q column differs from Q0 because the centre sits on a cell corner (for even N).
Injected energy by t = 1.2: P t = 1.9750e-3 (= E0).

## Other edits vs the baseline (labels and diagnostics only)
- `LANE = "Q1"` (files `case_Q1_*.json`), slurm job names, lane path, deploy target.
- `preflight.py`:
  - (a2) new. P_discrete two ways: numpy, and JAX-Fluids' own `ForcingsComputer.compute_custom_forcing`.
    Also checks the non-energy slots are 0 and the source is steady.
  - (d) energy budget after every one of the 20 steps: E(t) - E(0) = P_discrete t, relative residual < 1e-6.
    If this fails, the forcing is not entering as assumed, and the lane stops.
  - (e) E1 check 0 is EXPECTED TO FAIL, because `e1_wrapper.py` calls `compute_rhs` without `forcing_buffers`.
    That file is not modified, and this failure is excluded from `all_pass`. Positive control added:
    the EULER step equals u + dt (f(u) + F) to < 1e-11.
- `run_pilot.py`: steps.csv gains `E_total` and `E_budget_rel_resid` for every step. `run_meta.json` gains
  `source` and `P_discrete`. t_f (E1 wrapper) excludes the source term; the source is one exp per cell.
- `diagnostics.py`: diagnostics.csv gains `E_gain`, `P_t`, `E_budget_rel_resid`, `E_total_rel_after_source`.
  There is a per-output consistency check |E_gain - P t|/(P t) <= 1e-9, and summary.json gains `source_Q1`.

## Expected numbers
- IC unchanged from the baseline: E0 (excl. background) 1.934e-3 at 32^3 and 1.975e-3 at 64^3.
- First dt unchanged: 3.39086e-4 at 32^3 and 8.4771e-5 at 64^3, heat (c_p) binding. Acoustic 5.2083e-3 / 2.6042e-3.
- Energy: E_total(t) - E_total(0) = 1.6458342e-3 t. The residual should be at round-off level.
  Mass and momentum are conserved as in the baseline (the rho, u, v, w slots are 0.0).
- Local heating-rate scale: Q0/(rho c_v) = 0.93 per unit time at rho = 1, rising as 1/rho if the core empties.
  (Baseline centre min rho was 0.067.)

## Jobs
- Deploy: all 12 files match by sha256 on both sides.
- Pre-flight job 23693073 (CPU, 32^3, node1622). `build_case --check` IDENTICAL against the remote TGV file.
  ALL_PASS: 29 checks pass, and 1 check fails as expected (below).
  - P_discrete: numpy 1.6458342393e-3 = JAX-Fluids' own forcing stack (rel diff 0; max |dQ| 1e-19).
    Non-energy slots are 0; the source is identical at t = 0 and t = 0.3.
  - First dt 3.390855e-4, heat (c_p) limit, rel 1.4e-15 vs the formula. After step 1: 1.6e-15.
  - 20 steps (t = 9.634e-3), all finite. **Energy gain 1.585645e-5 vs P t 1.585645e-5**: the relative residual is
    at most 4.2e-13 over the 20 steps. Mass 4e-16, momentum/mass0 < 1.4e-20. Limiter counts 0 in all 60 stages and at t=0.
    After 20 steps: max T 0.766, min rho 0.862, max Mach 0.207 (baseline 0.760 / 0.860 / 0.209).
  - E1 check 0 FAILS as expected: rel err 1.70e-2, equal to |F|/|f| = 1.80e-2 at dt_used.
    With the source added, the EULER step matches u + dt (f + F) to 3.8e-14. f eager vs jit 1.4e-15, jvp finite.
- 64^3 production job 23693205 (L40S, node3208; job 7 min 31 s; simulate 413 s). Status ok.
  15338 steps to t = 1.20003 (baseline 430). All 25 outputs finite. t=0 conversion vs the buffer 0.0.
  0 failed consistency checks.
  - Energy budget: |E_gain - P t|/(P t) <= 1.6e-12 over the outputs and <= 4.5e-12 over all 15338 steps.
    E_gain(1.2) = 1.975e-3 = P t.
  - First dt 8.477106e-5, heat (c_p) limit. Heat (c_p) binds at EVERY step (baseline: acoustic from step 384).
  - Results copied locally to `results_64/` (not committed). Tables are in the lane report.

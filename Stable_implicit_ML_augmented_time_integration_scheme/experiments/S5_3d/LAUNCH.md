# Launch order: the 3-D JAX-Fluids lane on ORCD

**Scope (Sanaa).** Only the six linear-weight (upwind-5) 64³ cases:
- strong heater H1_64;
- weak heater Q1a_64;
- hot conduction bump HOT_64;
- Taylor–Green TGVL_64;
- Kelvin–Helmholtz, lowest stiffness, KHr_64;
- slab with pressure SLABprm_64.

The WENO paths stay in the code but are in no default job list. The 128³ cases are used only for the price tables of the cost job (stage 2).

Every job below is ONE Slurm submission that loops over its cases inside. Submit them one at a time and wait for each to finish before the next. The account may have at most 5 jobs at once, and this lane uses one.

All commands run on ORCD, from `~/Stable_implicit_ML_augmented_time_integration_scheme`, reached only through `wsl.exe -e bash -c 'ssh orcdw "..."'`. Never start JAX on the login node.

How a run is priced: see `PRICING.md`. In short, counts × component prices; the wall is reported, never used as the cost.

## How the three-step scheme runs: the 1-D data-lane rules

Every three-step arm (S5 runs, diagnostics, step profiles, the stability probe, the data lane) runs the scheme exactly as the 1-D data generation does (`integrators/scheme/RHEM3.md`, section "The S5 and data-lane rules"):
- rational predictor; the first step = the estimate at the predictor, then Picard passes;
- L re-formed at the iterate after every pass, plus up to 3 refreshes when a pass is slow (rate > 0.9);
- no Newton anywhere; at 60 passes the iterate is kept;
- a step that fails is redone by one-step sub-steps h/16, h/16, h/8, h/4, h/2 (halved at most 4 times); if a sub-step still fails, the RUN fails (status `failed_run` with the reason), as in 1-D: no dt halving, no restart;
- a run with sub-step fallbacks on more than half of its steps is in the **rejected regime** (the 1-D definition): it counts for dt_max_stable, not for dt_max_formula, and gives no order. The S5 table ends with both limits per (case, scheme);
- the start is included in the cost and also shown apart (f start, C start, T_start), as the 1-D cost_start;
- the 1-D ramp start: levels at t₀ + dt, t₀ + 2dt, t₀ + 3dt.

Every row records the sub-step fallbacks (`nsubfb`), the L refreshes (`nLrefresh`) and the Newton switches (`nswitch`, always 0). The one difference from 1-D: the shifted solves are multigrid-GMRES to 10⁻¹⁰, not exact.

The earlier rule (no Newton; a failing step halves Δt) remains an option: add `S5_RULES=nonewton` to the `--export` of a job.

## Time limit: UNKNOWN, read it on ORCD before the first launch

No script sets `--time` / `-t`, so the partition's default limit applies. That default is **UNKNOWN**. Read it on ORCD before launching:

    scontrol show partition mit_normal_gpu | grep -i -E 'DefaultTime|MaxTime'

It was deliberately not read while these scripts were prepared. Every job is resume-safe (next section), so a job stopped by the limit loses at most the cell or rung it was running.

## Resuming: submit exactly the same sbatch line again

| job | writes to | what a rerun skips |
|---|---|---|
| `s5_rhem3` | `results/rhem3/` | every finished (case, scheme, M) cell |
| `s5_comparators` | `results/comparators/` | every finished cell |
| `s5_diag` | `results_diag/main/` | every finished cell |
| `s5_cost` | `prices/`, `tables/`, `plots/`, `costs/`, `profiles/` `…/step_profile_20261022/` | a price table that exists; a scaling case whose `scaling_<case>.csv` exists; a profile whose json exists. The key check and the re-pricing are cheap and always rerun |
| `s5_probe` | `probes/stability_probe_20261022/` | every finished rung; a recorded failure ends that case's ladder |
| `ml3d_lane` | its pool | every finished stage item (B's job) |

- A finished cell's marker is its JSON `cells/<case>__<scheme>__x<M>.json`. It is written only when the cell completed (status ok, ok_halved, not_run, failed_step or failed_run). A cell that raised an exception has no marker and is retried.
- `S5_TAG=<name>` puts `s5_rhem3` / `s5_comparators` / `s5_diag` results in another folder.
- Every result is written atomically (to `<file>.tmp.<pid>`, then renamed), so a killed job never leaves a half-written file.

## Rungs land exactly on T

Every rung of every scheme (three-step, two-step, RK3, ARK3) takes Nt = round(c_end / M) constant steps of dt = T / Nt, so every march ends exactly on the window end T. Each row records:
- M_requested and M_effective = c_end / Nt;
- Nt and last_step (= dt, constant);
- t_end − T.

Orders use M_effective.

## Folders of the cost and probe jobs (rule `<what>/<campaign>/<sub>`, under `experiments/S5_3d/`)

| folder | holds |
|---|---|
| `prices/step_profile_20261022/<case>/N<size>/{csv,json}` | one price table per (case, N, GPU model); the json has the raw timings, the solve fits and the provenance. The scaling tables (`<case>_scaling`) sit in the same folders |
| `tables/step_profile_20261022/scaling/{md,csv}` | the scaling table (time per call and t/t_f at N = 32, 64, 128, exponent p) |
| `plots/step_profile_20261022/scaling/{png,md}` | one PNG of every component against N³, and its caption |
| `costs/step_profile_20261022/recost/{md,json}` | Cmeas, T_model, coverage and the share per component for every re-priced row |
| `profiles/step_profile_20261022/<case>/{json,md}` | the step profile of one rung per case |
| `logs/step_profile_20261022/` | the cost job's Slurm log |
| `probes/stability_probe_20261022/<case>/{json,md,dumps}` | per rung a json and the per-step log (jsonl), the summary json and md; failure dumps only with `--dumps on` |
| `logs/stability_probe_20261022/` | the probe job's Slurm log |

## Laptop dry run

`python -B experiments/S5_3d/code/dryrun_jobs.py` checks every script:
- LF only, `bash -n`, the Slurm header (one L40S on mit_normal_gpu; plots on CPU), the log-folder comment;
- the sha256 gates are current;
- every python entry point answers `--help`, or imports, without loading JAX;
- the ML jobs' own `DRYRUN=1` mode.

## 0. Deploy (before any job)

- Commit first.
- If the ML jobs will run: `mkdir -p ml3d/jobs/logs && bash ml3d/jobs/make_sha.sh` from the SI root, then commit `ml3d/jobs/SHA256.txt`.
- Then `bash experiments/S5_3d/deploy.sh --dry-run` (list and sha256 only, sends nothing), then `bash experiments/S5_3d/deploy.sh`.
- It ships committed bytes only, refuses CR bytes, checks every sha256 after unpacking and again in place, and prints `DEPLOY OK <n> files`.
- Re-run `python -B experiments/S5_3d/code/stamp.py` after any edit to a gated file, then commit and deploy again.

## 1. Stability probe: `s5_probe.slurm`

    cd experiments/S5_3d && mkdir -p logs/stability_probe_20261022 && sbatch s5_probe.slurm

- Per case: the three-step scheme under the 1-D rules, from t₀ with the 1-D ramp start, then 20 steps of dt = M h_RK3.
- Ladders: Taylor–Green 40, 60, 80, 98, 120, 150, 190; Kelvin–Helmholtz 30, 50, 75, 94, 118, 150; slab 10, 20, 25, 32, 40, 50; strong heater 754, 940, 1180, 1470, 1840, 2300; weak heater 135, 170, 210, 265, 330, 410; hot bump 2450, 3000, 3750, 4700, 5900. When every listed rung completes, the ladder grows by ×1.25 (at most 4 more rungs).
- A rung fails when the run fails (a sub-step still failing after 4 halvings, the blow-up guard, or a crash), its state is not finite, or it does not complete. The case's ladder stops at its first failing rung.
- A rung in the rejected regime (sub-step fallbacks on more than half of its steps, the 1-D definition) is NOT a failure: the ladder climbs past it. It counts for dt_max_stable, not for dt_max_formula.
- Per rung: status, steps done, sub-step fallbacks, L refreshes, passes per step, acoustic CFL at t₀, wall. Per step: the cheap log below.
- **Cheap logs only (Sanaa 2026-10-22).** The probe reads NO reference file: its preflight runs with `--no-refs`, its cases are built without references, and no error against the reference is computed. No extras: no estimate-versus-true-error check, no residual history of slow steps, no per-pass residual norms.
- **Failure dumps are ON** (`--dumps on`, passed explicitly by the job; Sanaa 22 Oct); `--dumps off` disables them.
- `probes/stability_probe_20261022/<case>/md/summary.md`: dt_max_stable (the largest completed, finite M) and dt_max_formula (the largest such M not in the rejected regime), as M and dt; the rejected-regime rungs marked; the first failing M and its reason. These fix the production rungs of the data lane.

### What the probe and the cost job record, and what it costs

| record | file | cost |
|---|---|---|
| per step: t, dt, step index, passes, q per pass, median q and its band, e_est, e_bound, sub-step fallbacks, L refreshes and their triggers (pass, rate), floor flags | `probes/.../<case>/json/steps_M<M>.jsonl` | cheap: values the step already has |
| per step: the step wall (synchronised) | same | cheap: one device sync per step, which a probe run accepts (a priced run does not sync per step) |
| per step: GMRES iterations of each shifted solve (= its V-cycles, one per iteration), real or complex, the largest true residual | same | cheap: the solver already logs them |
| per step: min ρ, min p, min E; the acoustic CFL; drift of total mass, momentum (3) and energy relative to t₀ | same | cheap: 3 minima, 1 maximum, 5 sums over the grid, on the host |
| per step: predictor error ‖u_P − u*‖ | same | cheap: one extra norm (the scheme's `step_diag` switch; never on a priced run) |
| per step: stop-rule margin θ e_prev / bound at the accepting pass | same | cheap: values the step already has |
| failure dump (with `--dumps on`, the default): last good state, first bad state when there is one (float64), reason, pass trace | `probes/.../<case>/dumps/M<M>/` | disk only on failure (2 states of 5N³ doubles, 10 MB at 64³) |
| per rung: compile seconds per jitted kernel (JAX monitoring events), retrace counts per kernel | `json/rung_M<M>.json` | cheap: listener on events JAX emits anyway |
| per case process: context build seconds and its compile events, peak GPU memory | `json/summary.json` (`process`) | cheap |
| per job, start and end: node, job, GPU model / clocks / temperature / memory / driver, jax / jaxlib / jax-fluids versions and commit, XLA flags, sha256 of every code file, the deployed commit | `logs/<campaign>/env_<job>_{start,end}.json` | cheap: one nvidia-smi call, ~100 file hashes |

## 2. Diagnose the low orders: `s5_diag.slurm`

    cd experiments/S5_3d && mkdir -p logs && sbatch s5_diag.slurm

Each 64³ case runs four ways at the same rungs, once each, with errors against the RK3 reference:
- the production two-step scheme (the control);
- the three-step scheme under the 1-D rules;
- the same with every correction loop converged to 1e-11 (no solver error);
- the same started from the exact reference states (no start error).

The heaters get a third rung. `results_diag/main/S5_TABLE.md` shows whether the start, the step or the solver causes the low orders.

## 3. Prices, scaling, re-pricing and profiles: `s5_cost.slurm`

    cd experiments/S5_3d && mkdir -p logs/step_profile_20261022 && sbatch --export=ALL,S5_RUNS=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/results/26560873 s5_cost.slurm

`S5_RUNS` defaults to `results/rhem3`; the first job's results are in `results/26560873`. Stages:
- **0. Gates and key coverage.** sha256 gates, the JAX-free preflight, a GPU check, then the key-coverage test: every key any 3-D path charges is priced, solves are priced per GMRES iteration, and nothing is priced twice. Any failure is a STOP.
- **1. Price tables, the six 64³ cases,** at the reference state in the middle of the window, every component measured by itself (`PRICING.md`). The trained nets are NOT in these tables: the ML lane's `price` stage appends them after training (section 5).
- **2. Price tables, five 128³ cases** (Taylor–Green, Kelvin–Helmholtz, both heaters, hot bump; the slab has no 128³ state), at the 128³ reference state nearest the middle of each window.
- **3. Scaling** at N = 32, 64, 128: each 64³ case's mid-window state, Fourier-resampled to 32³ and 128³. Then the scaling table, one PNG and its caption.
- **4. Re-pricing of `S5_RUNS`** (Cmeas and T_model from the exact counts; any row with an unpriced key is refused; coverage = T_model/wall per row), then the step profiles at 64³ (first S5 rung of each case).

## 4. Comparators: `s5_comparators.slurm`

    cd experiments/S5_3d && mkdir -p logs && sbatch s5_comparators.slurm

- RK3 at M = 1, 1.25, 1.5, 2, 3 (RK3 counted per component), and ARK3 at the case rungs. Same six cases and references; every rung lands on T.
- Results: `results/comparators/`. Re-price them by resubmitting step 3 with `S5_RUNS=.../results/comparators`.

## 5. The ML lane: `ml3d/jobs/ml3d_lane.slurm` (B's job; one stage set per submission; the same command resumes)

    mkdir -p ml3d/jobs/logs && bash ml3d/jobs/make_sha.sh
    PRICE_CLI="<cmd>" STAGES="data train price apriori" sbatch ml3d/jobs/ml3d_lane.slurm
    PRICE_CLI="<cmd>" STAGES="loopdata train_loop price inloop arms" sbatch ml3d/jobs/ml3d_lane.slurm

- **Gates:** the code must match `ml3d/jobs/SHA256.txt`, the leak audit must pass, and a GPU must be visible.
- **`price` stage** (the trained nets' prices, after training, before the arms). `<cmd>` is:

      $PY -B experiments/S5_3d/code/s5_cost.py netprices --case TGVL_64,KHr_64,SLABprm_64,Q1a_64,H1_64,HOT_64 --models-root $ML3D_MODELS --out experiments/S5_3d

  `--out` is the `experiments/S5_3d` folder itself; the rows go into `prices/step_profile_20261022/<case>/N64/`. It appends one `nn[<manifest name>]` row per trained net (the keys the arms charge) to each case's 64³ table. A net already priced is skipped; a net not yet trained is skipped and reported. It needs the cost job's stage 1 tables first. Without these rows, the re-pricing of the arms refuses them.

## 6. Plots: `ml3d/jobs/ml3d_plots.slurm` (CPU, mit_normal)

    MODELS=... DATA=... EVAL=... ROWS="..." OUT=... sbatch ml3d/jobs/ml3d_plots.slurm

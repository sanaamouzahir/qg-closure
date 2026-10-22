# Launch order: the 3-D JAX-Fluids lane on ORCD

Every job below is ONE Slurm submission that loops over its cases inside. Submit them one at a time, and wait for each to finish before the next: the account may have at most 5 jobs at once, and this lane uses one.

All commands run on ORCD, from `~/Stable_implicit_ML_augmented_time_integration_scheme`, reached only through `wsl.exe -e bash -c 'ssh orcdw "..."'`. Never start JAX on the login node; the jobs start it on the GPU node.

Every script was dry-run on the laptop by `python -B experiments/S5_3d/code/dryrun_jobs.py`, which checks:
- LF-only bytes and `bash -n`;
- the Slurm header (one L40S on mit_normal_gpu; the plots job is CPU-only);
- the log-folder comment;
- the sha256 gates are current;
- every python entry point answers `--help`, or at least imports, without loading JAX;
- for the two ML jobs, their own `DRYRUN=1` mode.

## 0. Deploy (before any job)

- Commit first.
- If the ML jobs will run: `bash ml3d/jobs/make_sha.sh` from the SI root, then commit `ml3d/jobs/SHA256.txt`.
- Then, from the laptop: `bash experiments/S5_3d/deploy.sh --dry-run`. It lists the committed files and their sha256 and sends nothing.
- Then `bash experiments/S5_3d/deploy.sh`.
- The deploy ships only committed bytes. It refuses any file with CR bytes. It checks every sha256 after unpacking and again in place, and prints `DEPLOY OK <n> files`.
- Re-run `python -B experiments/S5_3d/code/stamp.py` after any edit to a gated file. Commit and deploy again before resubmitting a job.

## 1. Diagnose the low orders: `s5_diag.slurm` (about 1–2 h)

    cd experiments/S5_3d && mkdir -p logs && sbatch s5_diag.slurm

Each 64³ case runs four ways at the same step sizes, once each, with errors taken against the RK3 reference at every saved time:
- the production two-step scheme, as the control;
- the three-step scheme as in the first job;
- the three-step scheme with every correction loop solved to 1e-12, which removes the solver error;
- the three-step scheme started from the exact reference states, which removes the start error.

The heaters get a third, larger step size. Every start sub-step records how its Newton solve stopped (converged, or accepted at the round-off floor).

Results go to `experiments/S5_3d/results_diag/<job>/S5_TABLE.md`. The table answers whether the low orders come from the start, the step itself, or the solver.

## 2. Cost tables and re-pricing: `s5_cost.slurm` (about 2–3 h)

    cd experiments/S5_3d && mkdir -p logs && sbatch --export=ALL,S5_RUNS=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/results/26560873 s5_cost.slurm

- It first checks that every key any 3-D scheme can charge has a price, and stops if one does not.
- It measures the price tables of the six 64³ cases (mid-window state) and five 128³ cases (initial state), including the nets.
- It re-prices the saved runs of job 26560873: Cmeas from their exact counts, with coverage = priced time / measured wall printed per row.
- It profiles one step size per 64³ case, step by step.
- Results: `results_cost/<job>/recost/RECOST_TABLE.md`, `prices/csv/`, `profile/`.

## 3. Comparators: `s5_comparators.slurm` (about 3–5 h)

    cd experiments/S5_3d && mkdir -p logs && sbatch s5_comparators.slurm

- RK3 runs at M = 1, 1.25, 1.5, 2, 3 times the RK3 step; ARK3 runs at the case step sizes. Same six cases, same references.
- Wall time is 1 warm-up plus the median of 3 runs, with compile time kept separate.
- Results: `results/<job>/S5_TABLE.md`. Re-price them with step 2's `recost` command: `--runs <that folder> --prices <the step-2 prices folder>`.

## 4. The ML lane: `ml3d/jobs/ml3d_lane.slurm` (one stage set per submission; resubmitting continues where it stopped)

    mkdir -p ml3d/jobs/logs && STAGES="data train apriori" sbatch ml3d/jobs/ml3d_lane.slurm
    STAGES="loopdata train_loop inloop" sbatch ml3d/jobs/ml3d_lane.slurm
    STAGES="arms" sbatch ml3d/jobs/ml3d_lane.slurm

- **Gates:** the code must match `ml3d/jobs/SHA256.txt`, the leak audit must pass, and a GPU must be visible.
- **data:** the data generator writes step and pass records from 64³ runs solved to their fixed point.
- **train:** fits the pass-correction net (full and separable), the estimator, the older estimator and the Step-1 predictor.
- **apriori:** a-priori validation tables.
- **loopdata / train_loop / inloop:** in-loop data and retraining, then the in-loop evaluation.
- **arms:** the ML arms run exactly like the S5 rows.
- Before the data stage, see the review note on its scheme options (the review findings section of the report).

## 5. Plots: `ml3d/jobs/ml3d_plots.slurm` (CPU, mit_normal)

    MODELS=<models> DATA=<data> EVAL=<lane results> ROWS="<s5 rows> <arms rows>" OUT=<plots> sbatch ml3d/jobs/ml3d_plots.slurm

- Training artefacts, network inputs, fields, and comparator-style performance plots.
- PNG only, with captions in Markdown.

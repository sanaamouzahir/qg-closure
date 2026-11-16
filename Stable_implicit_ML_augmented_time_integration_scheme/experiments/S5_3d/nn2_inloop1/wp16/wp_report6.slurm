#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH -J wp16_rep6
# wp_report6.slurm -- equal error on the Pareto lower envelope (wp_report6.py, pure python on report/runs_all.csv).
# The ladder-interpolation tables are kept as superseded copies (cp -n, never deleted):
#   equal_error_v5.csv -> equal_error_interp.csv, summary_v5.md -> summary_interp.md,
#   equal_error.csv / .md -> equal_error_interp_base.csv / .md
# Env: RUN (run_1, -D), S5_CODE_ROOT.
set -u
echo "== wp16_rep6 START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
R=$RUN/report
cp -n $R/equal_error_v5.csv $R/equal_error_interp.csv
cp -n $R/summary_v5.md $R/summary_interp.md
cp -n $R/equal_error.csv $R/equal_error_interp_base.csv
cp -n $R/equal_error.md $R/equal_error_interp_base.md
$PY -B -I $W/wp_report6.py --out $RUN > $RUN/log/report6.log 2>&1
rc=$?; echo "== report6 rc $rc"; tail -2 $RUN/log/report6.log
echo "$rc $(date +%F\ %T) job_${SLURM_JOB_ID:-x}" > $RUN/done/report6.rc
echo "== wp16_rep6 END $(date)"

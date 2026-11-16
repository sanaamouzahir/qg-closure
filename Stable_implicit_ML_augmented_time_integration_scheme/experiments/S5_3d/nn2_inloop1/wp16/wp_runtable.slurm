#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -J wp16_rtab
# wp_runtable.slurm -- the per-run table per flow (wp_runtable.py, pure python, reads the run folder + report/runs_all.csv
# written by wp_report5b).  Env: RUN (run_1, -D), S5_CODE_ROOT.  No env script: the table reads no pool and no jax.
set -u
echo "== wp16_rtab START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ -f $RUN/report/runs_all.csv ] || { echo "== STOP: no runs_all.csv"; exit 2; }
$PY -B -I $W/wp_runtable.py --out $RUN > $RUN/log/runtable.log 2>&1
rc=$?; echo "== runtable rc $rc"; tail -3 $RUN/log/runtable.log
echo "$rc $(date +%F\ %T) job_${SLURM_JOB_ID:-x}" > $RUN/done/runtable.rc
echo "== wp16_rtab END $(date)"

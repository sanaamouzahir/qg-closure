#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2sf_highq
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_smoothflux_retrain/run_n2sf/log/%x.%j.log
# Record-only high-q report (code/n2sf_highq_report.py): larger steps / pieces with the new nets?  CPU, no jax.
#   sbatch --export=ALL,S5_CODE_ROOT=<tree>[,N2SF_HQ_ARGS="--out X --runs-dir Y --plain-dir Z"] n2sf_highq_report.slurm
set -u
D=${S5_CODE_ROOT:?}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
export N2SF_OUT=${N2SF_OUT:-$MAIN/experiments/S5_3d/nn2_smoothflux_retrain/run_n2sf}
export N2SF_POOL=${N2SF_POOL:-/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/run_n2sf}
cd "$D"
echo "== n2sf high-q report on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
$PY -B $D/experiments/S5_3d/nn2_smoothflux_retrain/code/n2sf_highq_report.py ${N2SF_HQ_ARGS:-}
echo "== rc $? $(date)"

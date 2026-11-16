#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH -J wp16_fit
# wp_fit_gpu.slurm = wp_check.slurm's fit check on ONE L40S (the production wiring asserts a GPU: the CPU run of
# wp_check.slurm job 29363252 stopped with 'no GPU visible to JAX'; its arith check passed). Checks (coordinator STOP 16 Nov): wp_check.py arith (the scorecard's own arithmetic net cost, recomputed on round 5's
# champion rows) and fit (the V2 quadratic fit on real solve points, full tolerance list). Env: RUN, S5_CODE_ROOT.
set -u
echo "== wp16_chk START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log
. $R2/il2_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache_gpu IL_FAULT_LOG=$RUN/log/faulthandler RCS_NO_POOL=1
unset FOC_LASTFIELD LTJ_DUMP LTJ_MON
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
cd $S5_CODE_ROOT
$PY -B $W/wp_check.py fit --case KHr_64 --reps 2
echo "== fit rc $?"
echo "== wp16_chk END $(date)"

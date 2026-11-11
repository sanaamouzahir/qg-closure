#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH -J nof_smoke
# Smoke of task (c) (net ON / net OFF): test_nof on the cluster's numpy; then nof_task.sh with NOF_SMOKE_STEPS=2 on the
# real cases (KHr_64 N80, TGVL_64 N65; plain and net, 4 processes on the one GPU); then the 16^3 wiring case on CPU.
# Submit from the deployed tree:
#   sbatch -o <O>/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,NOF_OUT=<O> nof_smoke.slurm
set -u
D=${S5_CODE_ROOT:?}
O=${NOF_OUT:?}
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
C=$D/experiments/S5_3d/nn2_netonoff/code
mkdir -p "$O"
echo "== nof smoke $(hostname) $(date) tree $(head -1 $D/DEPLOY_COMMIT.txt)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
( cd "$C" && "$PY" -B test_nof.py > "$O/test_nof.log" 2>&1 ); echo "== test_nof rc $? ($(tail -1 $O/test_nof.log))"
NOF_SMOKE_STEPS=2 NOF_OUT=$O/gpu bash "$C/nof_task.sh"; r1=$?
echo "== real cases, 2 steps each arm: rc $r1"
NOF_SMOKE_STEPS=2 NOF_TOY16=1 NOF_CASES="KHr_64:6" NOF_OUT=$O/toy16 JAX_PLATFORMS=cpu bash "$C/nof_task.sh"; r2=$?
echo "== toy16 (CPU), 2 steps each arm: rc $r2"
w=$r1; [ $r2 -gt $w ] && w=$r2
echo "== smoke worst rc $w"
exit $w

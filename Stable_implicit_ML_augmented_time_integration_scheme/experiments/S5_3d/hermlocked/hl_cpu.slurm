#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J hl3d_stage
#SBATCH --open-mode=append
# hl_cpu.slurm -- hermLOCKED 3-D STAGE (CPU, no jax): hl_job.py stage.  The ONE job that reads /orcd/pool (the Part I
# case's setup records + start state, ONCE, copied to scratch with sha256 source == copy); every later job reads scratch
# only (trace_pool --fail).  Also records the tree (TREE_hl.txt) and the sha256 of every file the later jobs run
# (CODE_SHA256_hl.txt, list hl_code_files.txt); hl_gpu.slurm checks both before any work.
# Env (sbatch --export): HL (scratch run folder), S5_CODE_ROOT (the deployed tree), HL_EXPECT_COMMIT (full sha), RUN1.
set -u
echo "== hl3d stage START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${HL:?}" "${S5_CODE_ROOT:?}" "${HL_EXPECT_COMMIT:?}" "${RUN1:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
C=$S5_CODE_ROOT/experiments/S5_3d/hermlocked
TC=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ "$TC" = "$HL_EXPECT_COMMIT" ] || { echo "== STOP: deployed tree $TC != expected $HL_EXPECT_COMMIT"; exit 2; }
mkdir -p $HL/done $HL/log
if [ -f $HL/TREE_hl.txt ] && [ "$(cat $HL/TREE_hl.txt)" != "$TC" ]; then echo "== STOP: $HL is staged for another tree"; exit 2; fi
echo "$TC" > $HL/TREE_hl.txt
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $C/hl_code_files.txt) ) > $HL/CODE_SHA256_hl.txt || { echo "== STOP: code list"; exit 2; }
export RUN_TREE_COMMIT=$TC JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
cd $S5_CODE_ROOT
$PY -B $C/hl_job.py stage --hl $HL --run1 $RUN1 >> $HL/log/stage.log 2>&1
rc=$?
echo "== hl3d stage END rc $rc $(date)"
exit $rc

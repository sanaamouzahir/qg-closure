#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH -J il_ladder_pre
set -u
DATA=/orcd/scratch/orcd/010/sanaamz/inloop1/run_1
export IL_DATA_ROOT=$DATA S5_CODE_ROOT=/home/sanaamz/s5_trees/${LAD_TREE:?LAD_TREE}/Stable_implicit_ML_augmented_time_integration_scheme
. /orcd/pool/005/sanaamz/S5_3d/nn2_inloop1/job_e1084680/il_env.sh
export JAX_PLATFORMS=cpu
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
cd $S5_CODE_ROOT; head -1 COMMIT.txt
$PY -B experiments/S5_3d/nn2_inloop1/ladder/lad.py preflight --out $DATA/ladder; echo "== preflight rc $?"
$PY -B -c "import sys; sys.path[:0]=['experiments/S5_3d/g10p_test/code','experiments/S5_3d/code']; import g10p as G1; L,H=G1.wire(); print('wire OK', hasattr(H,'wire_case'))"; echo "== wire rc $?"

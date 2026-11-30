#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH -J hn_lin
#SBATCH --open-mode=append
# hn_lin.slurm -- HERMES night J1 first task (spec v4.1 section 3): the closed-form LIN fits a, b, c x4 + AA1 / LIN rows of
# t2_r_by_band.csv.  CPU only, numpy only (lin_fit.py).  Reads arm A data_r0 / sel / plan and Test 1's csv in place; writes
# only $NIGHT/lin.  On failure writes $NIGHT/lin/FAILED (the GPU job then skips T3, T5..T7).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE (full sha the tree must carry).
set -u
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
echo "== hn_lin START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
OUT=$NIGHT/lin
mkdir -p $OUT
[ -e $OUT/DONE ] && { echo "== DONE already"; exit 0; }
trap 'echo "== USR1: requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
CT=$S5_CODE_ROOT/COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE"; echo tree > $OUT/FAILED; exit 2; }
A=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA
T1CSV=/orcd/scratch/orcd/010/sanaamz/test1_geometry/run_1/test1_records.csv
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1 RCS_NO_POOL=1
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/test1_geometry_20261124/t1_geom.py ) > $OUT/CODE_SHA256.txt
$PY -B $T/lin_fit.py --data $A/data_r0 --plan $A/train_r0/plan.json --sel $A/sel/selected_passes_netoff.csv \
    --test1 $T1CSV --out $OUT --workers 16 --commit $HN_TREE > $OUT/lin_fit.log 2>&1 &
wait $!
rc=$?
tail -15 $OUT/lin_fit.log
[ $rc = 0 ] || echo "rc $rc $(date)" > $OUT/FAILED
echo "== hn_lin rc $rc $(date)"
exit $rc

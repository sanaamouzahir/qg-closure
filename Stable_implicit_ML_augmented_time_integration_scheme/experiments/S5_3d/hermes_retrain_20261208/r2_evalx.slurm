#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -J r2_evalx
#SBATCH --open-mode=append
# r2_evalx.slurm -- the FULL selection set after a finished retrain RUN: the extra selection sources (the four new selection
# cases) evaluated with zero, baseline and every seed; champion and tables on the full set (r2_train.py evalx).  Writes
# only RUN/extra, RUN/eval_extra, RUN/eval_full, RUN/tables_full, RUN/done/select_full.json, RUN/champion_full_*.pkl.
# Env: RUN (a FINISHED retrain run: done/DONE), S5_CODE_ROOT, R2_TREE, XSOURCES (the extra sources json).
set -u
echo "== r2_evalx START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${R2_TREE:?}" "${XSOURCES:?}"
S=/orcd/scratch/orcd/010/sanaamz
WARM=$S/big1/train_1c_1/train/LPW_s2/params_final.pkl
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_retrain_20261208
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ -f $RUN/done/DONE ] || { echo "== STOP: $RUN has no done/DONE (the retrain is not finished)"; exit 2; }
[ -e $RUN/done/select_full.json ] && { echo "== select_full.json exists already"; exit 0; }
CT=$S5_CODE_ROOT/COMMIT.txt
[ "$(head -1 $CT)" = "commit $R2_TREE" ] || { echo "== STOP: tree != R2_TREE"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c $T/r2_code_files.sha256 ) > $RUN/log/CODE_SHA256_evalx_${SLURM_JOB_ID:-x}.txt 2>&1 \
  || { echo "== STOP: code sha256"; exit 2; }
sha256sum $WARM | grep -q ^5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b || { echo "== STOP: warm start"; exit 2; }
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q L40S || { echo "== STOP: no L40S"; exit 3; }
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 B1_SLAB_REL_TOL=1e-2
cp -n "$XSOURCES" $RUN/extra_sources.json
$PY -B $T/r2_train.py probe --run $RUN/extra_probe --sources $RUN/extra_sources.json --probe-timeout 120 >> $RUN/log/r2_evalx.log 2>&1 \
  || { echo "== STOP: pool read probe (extra sources)"; tail -3 $RUN/log/r2_evalx.log; exit 9; }
$PY -B $T/r2_train.py evalx --run $RUN --sources $RUN/extra_sources.json --init $WARM >> $RUN/log/r2_evalx.log 2>&1
rc=$?
tail -5 $RUN/log/r2_evalx.log
echo "== r2_evalx rc $rc $(date)"
exit $rc

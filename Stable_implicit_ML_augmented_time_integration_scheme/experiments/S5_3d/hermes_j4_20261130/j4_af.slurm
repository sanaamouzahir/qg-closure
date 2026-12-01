#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH -J j4_af
#SBATCH --open-mode=append
# j4_af.slurm -- S-after (TO_LANE_025 section 4): one short job, two steps.
#   Step 1, the card alone: j4_prof.py as cleared (the card profile of TO_LANE_024 section 3) -> done/prof_card.json.
#           Under `timeout 600`; its failure is logged and ignored: it never stops step 2.
#   Step 2, the CPUs: j4_af.py = task AF, closed-form fits on the records after a fire (numpy only, no card, no solver
#           run).  Its check is gating: the ladder's W must reproduce r_lin of the S-X3 records.csv to 1e-6 on every
#           record, else exit 5 and no fit.
# Not requeued (30 minutes; a second submission is cheap).  No dependency on any other job.
# Reads in place (never written): $NIGHT/${SX_SUB:-sx}/sx3 (S-record's records after a fire), $NIGHT/${CF_SUB:-j4a/cf}/W
# (A-L1.npz, LIN5.npz), $NIGHT/lin/lin_W.npz (the ladder's fit a).  Writes only $NIGHT/${AF_SUB:-af}.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional AF_SUB, SX_SUB, CF_SUB.
set -u
echo "== j4_af START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SUB=${AF_SUB:-af}
H=$NIGHT/$SUB
SX3=$NIGHT/${SX_SUB:-sx}/sx3
CF=$NIGHT/${CF_SUB:-j4a/cf}
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
mkdir -p $H/log $H/done
[ -e $H/done/DONE ] && { echo "== DONE already"; exit 0; }
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -d $SX3 ] || { echo "== STOP: the S-X3 records are missing ($SX3)"; exit 2; }
for f in $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz; do [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H/log/gpu_${SLURM_JOB_ID:-x}.txt
sha256sum $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz | tee $H/log/STENCIL_SHA256_${SLURM_JOB_ID:-x}.txt
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/test1_geometry_20261124/t1_geom.py ml3d/g7/models.py \
    > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env OMP_NUM_THREADS=4 $PY -B $T/test_j4_af.py && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_j4_prof.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
echo "== step 1: card profile $(date)"
timeout -k 15 600 $PY -B $T/j4_prof.py --out $H/done/prof_card.json >> $H/log/j4_prof.log 2>&1 || echo "== NOTE: card profile (j4_prof.py) failed or timed out: ignored, step 2 runs"
echo "== step 2: task AF $(date)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -B $T/j4_af.py --night $NIGHT --sub $SUB --sx ${SX_SUB:-sx} --cf $CF --workers 12 >> $H/log/j4_af.log 2>&1
rc=$?
tail -20 $H/log/j4_af.log
echo "== j4_af rc $rc $(date)"
exit $rc

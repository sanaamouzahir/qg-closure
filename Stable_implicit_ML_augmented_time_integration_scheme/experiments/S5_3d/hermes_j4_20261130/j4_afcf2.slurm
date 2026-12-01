#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH -J j4_afcf2
#SBATCH --open-mode=append
# j4_afcf2.slurm -- S-after with task CF2 (TO_LANE_028 section 3): one job, three steps.  j4_af.slurm (the S-after job
# cleared in TO_LANE_026) is kept unchanged beside it; this file is that job plus step 3, the 1 h limit, and a done
# marker per step (so that, if S-after already ran on 84a14225, this job does only what is missing).
#   Step 1, the card alone: j4_prof.py as cleared -> done/prof_card.json.  `timeout 600`; failure logged and ignored.
#           Skipped when done/prof_card.json exists.
#   Step 2, the CPUs: j4_af.py = task AF (as in j4_af.slurm; gating check, exit 5).  Skipped when done/DONE exists.
#           Its failure does not stop step 3.
#   Step 3, the CPUs: j4_cf2.py = task CF2, closed-form fits on the A-L1 feature set (C-1 ... C-7) with J4a's records,
#           sets V and H, recipe, scoring and verdict rule (j4_cf / j4_common imported as they are).  Gating checks:
#           no V / H record in any fit; J4a's LIN5 / A-L1 files re-scored reproduce J4a's per-record r to 1e-8; else
#           exit 5 and no table.  Skipped when cf2/done/DONE exists.
# Exit code: the first nonzero of steps 2 and 3 (0 if both are done).
# Not requeued.  No dependency on any other job.
# Reads in place (never written): $NIGHT/${SX_SUB:-sx}/sx3, $NIGHT/${CF_SUB:-j4a/cf} (W/, rec/, fit_info.json),
# $NIGHT/j4a/score/rec/B_s0.csv, $NIGHT/j4a/taskp/taskp.csv, $NIGHT/j4a/later8, $NIGHT/j1/later, $NIGHT/lin/lin_W.npz,
# Test 2's run_2 (first gate-open records) and arm A's data_r0/record_index.csv (the seed index of the fit points).
# Writes only $NIGHT/${AF_SUB:-af} (CF2: $NIGHT/${AF_SUB:-af}/cf2).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional AF_SUB, SX_SUB, CF_SUB.
set -u
echo "== j4_afcf2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SUB=${AF_SUB:-af}
H=$NIGHT/$SUB
SX3=$NIGHT/${SX_SUB:-sx}/sx3
CF=$NIGHT/${CF_SUB:-j4a/cf}
J4A=$NIGHT/j4a
FIRST=/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2
DATA=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/data_r0
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
mkdir -p $H/log $H/done
[ -e $H/done/DONE ] && [ -e $H/cf2/done/DONE ] && { echo "== DONE already (AF and CF2)"; exit 0; }
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -d $SX3 ] || { echo "== STOP: the S-X3 records are missing ($SX3)"; exit 2; }
for f in $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz $CF/rec/A-L1.csv $CF/rec/LIN5.csv $CF/fit_info.json \
         $J4A/score/rec/B_s0.csv $DATA/record_index.csv $FIRST/prep/KHr_64.csv $NIGHT/j1/later/prep/KHr_64.csv; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H/log/gpu_${SLURM_JOB_ID:-x}.txt
sha256sum $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz $CF/rec/A-L1.csv $CF/rec/LIN5.csv $J4A/score/rec/B_s0.csv \
    | tee $H/log/STENCIL_SHA256_${SLURM_JOB_ID:-x}.txt
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/test1_geometry_20261124/t1_geom.py ml3d/g7/models.py \
    > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests_cf2.ok ]; then
  ( cd /tmp && env OMP_NUM_THREADS=4 $PY -B $T/test_j4_af.py && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_j4_prof.py \
      && env OMP_NUM_THREADS=4 $PY -B $T/test_j4_cf2.py ) \
      > $H/log/unit_tests_cf2.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests_cf2.log; exit 3; }
  tail -1 $H/log/unit_tests_cf2.log; date > $H/done/unit_tests_cf2.ok
fi
if [ -e $H/done/prof_card.json ]; then echo "== step 1: done already"; else
  echo "== step 1: card profile $(date)"
  timeout -k 15 600 $PY -B $T/j4_prof.py --out $H/done/prof_card.json >> $H/log/j4_prof.log 2>&1 || echo "== NOTE: card profile (j4_prof.py) failed or timed out: ignored, steps 2 and 3 run"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rc2=0
if [ -e $H/done/DONE ]; then echo "== step 2: task AF done already"; else
  echo "== step 2: task AF $(date)"
  $PY -B $T/j4_af.py --night $NIGHT --sub $SUB --sx ${SX_SUB:-sx} --cf $CF --workers 12 >> $H/log/j4_af.log 2>&1
  rc2=$?
  tail -20 $H/log/j4_af.log
  echo "== j4_af rc $rc2 $(date)"
fi
echo "== step 3: task CF2 $(date)"
$PY -B $T/j4_cf2.py --night $NIGHT --out $H/cf2 --j4a $J4A --first $FIRST --later $NIGHT/j1/later --data $DATA \
    --workers 14 >> $H/log/j4_cf2.log 2>&1
rc3=$?
grep -v "chunk\|score pass: [0-9]* /" $H/log/j4_cf2.log | tail -25
echo "== j4_cf2 rc $rc3 $(date)"
rc=$rc2; [ $rc -eq 0 ] && rc=$rc3
echo "== j4_afcf2 rc $rc (AF $rc2, CF2 $rc3) $(date)"
exit $rc

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4a
#SBATCH --open-mode=append
# j4a.slurm -- J4a (TO_LANE_012 Part A): closed-form tasks, trainings in tier order, task P; records only, no solver run
# (the solver's import chain is used only by t2_prep 'case' for the TGVk0p8_64 later records and by the V2 pricer).
# Modelled on hn_j1b.slurm: tree check (HN_TREE vs COMMIT.txt), staged-inputs sha, trace_pool, unit tests, gpu monitor,
# USR1 600 s before the 4 h limit -> every training writes its checkpoint, the job requeues itself, until done/DONE.
# The smoke stage is the driver's first stage: any failure exits the job (rc 4).  No dependency on any other job.
# Reads in place: Test 2's run_2, arm A data_r0 / sel, $NIGHT/lin, $NIGHT/j1/later, $NIGHT/j1b logs.
# Writes only $NIGHT/${J4_SUB:-j4a} and /dev/shm/${J4_SUB:-j4a}_$SLURM_JOB_ID (removed when the job stops or ends).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (the smoke stage and the identity of step 1 only, results in $NIGHT/j4a_smoke/smoke/results, no
# training, exit), J4_SUB (a fresh output folder for a resubmit), J4_NO_MPS=1, J4_SMOKE_ONLY=1.
set -u
echo "== j4a START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-${J4_SMOKE_ONLY:-}}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${J4_SUB:-j4a${SMOKE:+_smoke}}        # SMOKE_ONLY=1: its own folder (j4a_smoke); the full job smokes again
J=$NIGHT/$SUB
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
A=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA
FIRST=/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
SHM=/dev/shm/${SUB}_${SLURM_JOB_ID:-local}
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$J/il_data
mkdir -p $J/log $J/done
[ -e $J/done/DONE ] && { echo "== DONE already"; exit 0; }
DRV=""
cleanup() { [ -f $J/done/mps_dir.txt ] && { echo quit | CUDA_MPS_PIPE_DIRECTORY=$(cat $J/done/mps_dir.txt) nvidia-cuda-mps-control 2>/dev/null; rm -f $J/done/mps_dir.txt; }
  rm -rf "$SHM"; }
stop_requeue() { echo "== $1 $(date): checkpoint + requeue"; trap '' USR1 TERM
  if [ -n "$DRV" ]; then kill -TERM -- -$DRV 2>/dev/null
    for i in $(seq 1 60); do kill -0 $DRV 2>/dev/null || break; sleep 3; done; fi
  cleanup; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: $NIGHT/lin/DONE missing (identity and F1 need lin_W.npz)"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$J/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c L40S)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | tee $J/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
[ "$NG" -ge 1 ] || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/test2_net_first_gate_20261125/t2_prep.py \
    experiments/S5_3d/test2_net_first_gate_20261125/t2_core.py experiments/S5_3d/test1_geometry_20261124/t1_geom.py \
    experiments/S5_3d/v2_trainer_20261122/v2_unroll.py experiments/S5_3d/v2_trainer_20261122/v2_net.py ml3d/g7/models.py ) \
    > $J/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
cd $S5_CODE_ROOT
if [ ! -e $J/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_j4_cf.py && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_j4_train.py ) \
      > $J/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $J/log/unit_tests.log; exit 3; }
  tail -1 $J/log/unit_tests.log; date > $J/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $J/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; free -g | sed -n 2p >> $J/log/host_mem_${SLURM_JOB_ID:-x}.txt; sleep 60; done ) &
MONP=$!
setsid $PY -B $T/j4a.py --night $NIGHT --first $FIRST --data $A/data_r0 --sel $A/sel/selected_passes_netoff.csv \
    --config $B/bn_config_v2.json --sub $SUB ${SMOKE:+--smoke-only} >> $J/log/j4a.log 2>&1 &
DRV=$!
wait $DRV
rc=$?
kill $MONP 2>/dev/null
cleanup
tail -30 $J/log/j4a.log
echo "== j4a rc $rc $(date)"
exit $rc

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4b
#SBATCH --open-mode=append
# j4b.slurm -- J4b (TO_LANE_012 A6, the J4b column): the loss trainings on B and the pair L-T4 / T1 (N2 alone, L_E
# against L_log, to 20,000 steps, parameters kept at 5,000 / 10,000 / 15,000 / 20,000); records only, no solver run.
# Modelled on hn_j1b.slurm / j4a.slurm: tree check, trace_pool, unit tests, gpu monitor, USR1 600 s before the 4 h
# limit -> every training writes its checkpoint, the job requeues itself, until done/DONE.  The smoke stage is the
# driver's first stage: any failure exits the job (rc 4).  No dependency on any other job: L-T4 starts at once; the
# rows that need J4a's LIN5 file and TGVk0p8_64 later records start when $NIGHT/$J4A_SUB holds them (polled).
# Reads in place: Test 2's run_2, $NIGHT/lin, $NIGHT/j1 (later records, T1 / T2 checkpoints), $NIGHT/j1b (T1 seed 0),
# $NIGHT/${J4A_SUB:-j4a} (cf/, later8/, score/, taskp/).
# Writes only $NIGHT/${J4_SUB:-j4b} and /dev/shm/${J4_SUB:-j4b}_$SLURM_JOB_ID (removed when the job stops or ends).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (the smoke stage only, results in $NIGHT/j4b_smoke/smoke/results, no
# training, exit), J4_SUB, J4A_SUB (J4a's folder name), J4_NO_MPS=1, J4_SMOKE_ONLY=1.
set -u
echo "== j4b START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-${J4_SMOKE_ONLY:-}}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${J4_SUB:-j4b${SMOKE:+_smoke}}        # SMOKE_ONLY=1: its own folder (j4b_smoke); the full job smokes again
J=$NIGHT/$SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
FIRST=/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2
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
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: $NIGHT/lin/DONE missing (the smoke stand-in needs lin_W.npz)"; exit 2; }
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
  ( cd /tmp && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_j4_train.py ) \
      > $J/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $J/log/unit_tests.log; exit 3; }
  tail -1 $J/log/unit_tests.log; date > $J/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $J/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; free -g | sed -n 2p >> $J/log/host_mem_${SLURM_JOB_ID:-x}.txt; sleep 60; done ) &
MONP=$!
setsid $PY -B $T/j4b.py --night $NIGHT --first $FIRST --sub $SUB --j4a ${J4A_SUB:-j4a} ${SMOKE:+--smoke-only}     >> $J/log/j4b.log 2>&1 &
DRV=$!
wait $DRV
rc=$?
kill $MONP 2>/dev/null
cleanup
tail -30 $J/log/j4b.log
echo "== j4b rc $rc $(date)"
exit $rc

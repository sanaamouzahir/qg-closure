#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=144G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J t2_net_first_gate
#SBATCH --open-mode=append
# t2_job.slurm -- Test 2 (DRAFT spec SPEC_test2_net_first_gate_20261125): the present network trained on arm A's records at
# the first gate-open iteration only, scored on held-out steps beside Test 1's r_AA / r_lin.  ONE job, ONE L40S (Sanaa
# 25 Nov: "test 2 should ask for just one gpu"; the per-user cap of mit_normal_gpu is 2 cards / 32 CPUs, so the former
# 3-card request could never start): the three seeds train one after another on the card (t2_run --train-per-card 1),
# prep runs at most 3 cases at once on it.  Every stage resumable (RUN/done); per seed: train/<arm>_s<seed>/DONE.json =
# skipped, a cut seed resumes from its per-epoch fit state.  USR1 600 s before the limit -> the driver's process group is
# stopped and the job requeued; the 6 h segments + requeues cover the longer total.  No afterok chain.
# Resources: 8 CPUs; memory 144G = the ~84 GB of memmaps kept in the page cache during training + one training process
# + margin (host peak of the 3-card layout was estimated ~70 GB with 7 prep processes at once; now at most 3).
# Env (sbatch --export): RUN (new output folder), S5_CODE_ROOT (deployed tree), T2_TREE (full sha the tree must carry),
#   optional T2_ARMS (default W), T2_SEEDS (default 0,1,2).
# Order: tree / staged-inputs / pool / GPU checks -> unit tests (CPU) -> Test 1's identity check on 10 records (STOP on
# failure) -> plan -> per-case prep -> training -> scoring -> report.  Reads /orcd/scratch only; writes only $RUN.
set -u
echo "== t2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${T2_TREE:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/test2_net_first_gate_20261125
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
A=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA
T1CSV=/orcd/scratch/orcd/010/sanaamz/test1_geometry/run_1/test1_records.csv
PARENT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2/stage/champ_r5_b8x64/model
PARENT_SHA=01cd5f9e70d8c396268ed91718fab7001b83976528a4ab25e9d713a11bc87a0f
PARENT_ZM_SHA=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log
# T2_RESUME=1 (explicit opt-in): continue an existing RUN on a fresh submit; the driver's done markers skip finished
# stages and t2_prep skips every case whose prep/<case>.csv exists, so nothing finished is overwritten.
if [ "${SLURM_RESTART_COUNT:-0}" = 0 ] && [ -e $RUN/done ] && [ "${T2_RESUME:-0}" != 1 ]; then echo "== STOP: $RUN already has a run (never overwritten; T2_RESUME=1 to continue it)"; exit 2; fi
[ "${T2_RESUME:-0}" = 1 ] && echo "== RESUME of $RUN (done: $(ls $RUN/done 2>/dev/null | tr '\n' ' '))"
DRV=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  [ -n "$DRV" ] && kill -TERM -- -$DRV 2>/dev/null; sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $T2_TREE" ] || { echo "== STOP: tree != T2_TREE ($CT)"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c L40S)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
[ "$NG" -ge 1 ] || { echo "== STOP: no L40S"; exit 3; }
echo "== L40S cards: $NG (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/test2_net_first_gate_20261125/*.py experiments/S5_3d/test1_geometry_20261124/*.py \
    experiments/S5_3d/v2_trainer_20261122/v2_unroll.py experiments/S5_3d/v2_trainer_20261122/v2_train.py \
    experiments/S5_3d/nn2_inloop1/round2/il_train2.py experiments/S5_3d/nn2_retrain_v2/code/n2v2_train.py \
    ml3d/g7/models.py ml3d/g7/train.py ) > $RUN/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt
cd $S5_CODE_ROOT
if [ ! -e $RUN/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu $PY -B $T/test_t2.py ) > $RUN/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $RUN/log/unit_tests.log; exit 3; }
  tail -1 $RUN/log/unit_tests.log; mkdir -p $RUN/done; date > $RUN/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
setsid $PY -B $T/t2_run.py all --run $RUN --config $B/bn_config_v2.json --data $A/data_r0 --plan-json $A/train_r0/plan.json \
    --sel $A/sel/selected_passes_netoff.csv --test1 $T1CSV --parent $PARENT --parent-sha $PARENT_SHA \
    --parent-zm-sha $PARENT_ZM_SHA --arms ${T2_ARMS:-W} --seeds ${T2_SEEDS:-0,1,2} --train-per-card 1 --prep-per-card 3 \
    --commit $T2_TREE >> $RUN/log/t2_run.log 2>&1 &
DRV=$!
wait $DRV
rc=$?
kill $MONP 2>/dev/null
tail -25 $RUN/log/t2_run.log
[ -f $RUN/TEST2_REPORT.md ] && tail -8 $RUN/TEST2_REPORT.md
echo "== t2 rc $rc $(date)"
exit $rc

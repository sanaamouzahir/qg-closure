#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J d1
#SBATCH --open-mode=append
# d1.slurm -- job D1 (TO_LANE_032): records for four more 3-D cases, in order KHk0p048_64, TGVk0p4_64, TGC_64,
# KHk0p024_64: smoke stage (one rung of KHk0p048_64 through generation, prep and the LIN5 score; gate failure = exit 5)
# -> selection at HALF the FIT quotas -> generation (packed, byte budget; the census of TGC_64 beside it) -> index -> prep
# (first, later; the count table after every case) -> merged record index -> report.  ONE job, ONE L40S.  Modelled on j4a.slurm (tree check, staged-inputs sha, trace_pool, unit tests,
# gpu / host monitor, USR1 600 s before the limit -> children stopped, the job requeues itself, until done/DONE) and on
# v2_job.slurm (the generation environment).  Every phase resumes from its markers ($NIGHT/d1/done, the pool's task
# markers, gen_stat files, prep csvs).  No dependency on any other job.
# Reads in place: arm A (census_v2_steps.csv, data_r0/record_index.csv), inloop1/khk6_1 (census, case roots),
# inloop1/cs16/run_1 (TGVk0p4_64 roots), hermlocked3d/run_1 (TGC_64 roots), test2 run_2/prep (column reference),
# $NIGHT/j4a/cf/W/LIN5.npz.  Writes ONLY $NIGHT/${D1_SUB:-d1}.
# Env: NIGHT, S5_CODE_ROOT, D1_TREE (the stamped tree's full commit), V2_GEN_FREE_GB (REQUIRED: the DISK BUDGET OF D1 in
# GB = the smaller of 180 and (free space read right before submission - 150), TO_LANE_033 section 1; absolute: it
# includes what D1 already wrote).  The job reserves 12 GB per case + 5 GB for the prepared memmaps and the small folders
# (D1_RESERVE_GB overrides) and lets the generation write (budget - reserve) x cases / 4 under run/data*; v2_budget's byte
# cap enforces it (a task that would cross it stops cleanly, exit 8).  V2_GEN_MARGIN_GB is computed by the job.
# Optional: V2_GEN_RETRY=<k> (fresh pool ids for generation tasks the pool gave up on), SMOKE_ONLY=1 (stage and smoke
# only, in $NIGHT/d1_smoke), D1_TGC=0 (TGC_64 not run; its budget share stays unused), D1_SUB (another output folder).
set -u
echo "== d1 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
echo "== disk budget of D1: V2_GEN_FREE_GB=${V2_GEN_FREE_GB:-unset} GB (D1_RESERVE_GB=${D1_RESERVE_GB:-default})"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${D1_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
[ -n "$SMOKE" ] || : "${V2_GEN_FREE_GB:?}"      # no start without the disk budget of D1
unset V2_GEN_MARGIN_GB                           # computed by d1_job from the budget
SUB=${D1_SUB:-d1${SMOKE:+_smoke}}         # SMOKE_ONLY=1: its own folder (d1_smoke); the full job smokes again
J=$NIGHT/$SUB
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_d1_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$J/il_data
mkdir -p $J/log $J/done
[ -e $J/done/DONE ] && { echo "== DONE already"; exit 0; }
DRV=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  if [ -n "$DRV" ]; then kill -TERM -- -$DRV 2>/dev/null
    for i in $(seq 1 60); do kill -0 $DRV 2>/dev/null || break; sleep 3; done; fi
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused"; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $D1_TREE" ] || { echo "== STOP: tree != D1_TREE ($CT)"; exit 2; }
[ -f $NIGHT/j4a/cf/W/LIN5.npz ] || { echo "== STOP: $NIGHT/j4a/cf/W/LIN5.npz missing (the smoke identity needs it)"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$J/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm       # as v2_job.slurm / bn_khk.slurm (keys only; HERM never evaluates it)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c L40S)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | tee $J/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
[ "$NG" -ge 1 ] || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_d1_20261130/*.py experiments/S5_3d/hermes_d1_20261130/*.slurm \
    experiments/S5_3d/nn2_inloop1/benign_v1/*.py experiments/S5_3d/nn2_inloop1/benign_v1/*.json \
    experiments/S5_3d/v2_trainer_20261122/*.py experiments/S5_3d/hermes_j4_20261130/j4_prep8.py \
    experiments/S5_3d/hermes_j4_20261130/j4_cf.py experiments/S5_3d/hermes_j4_20261130/j4_data.py \
    experiments/S5_3d/hermes_j4_20261130/j4_common.py experiments/S5_3d/test2_net_first_gate_20261125/t2_prep.py \
    experiments/S5_3d/test2_net_first_gate_20261125/t2_core.py experiments/S5_3d/hermlocked/*.py \
    experiments/S5_3d/nn2_inloop1/cs16/*.py integrators/scheme/hermlocked.py integrators/scheme/hermlocked_rec.py \
    integrators/scheme/rhem3.py integrators/rhs/jaxfluids_heat.py ) \
    > $J/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
cd $S5_CODE_ROOT
if [ ! -e $J/done/unit_tests.ok ]; then
  ( cd /tmp && env -u V2_GEN_FREE_GB -u D1_RESERVE_GB -u V2_GEN_MARGIN_GB JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_d1.py ) > $J/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $J/log/unit_tests.log; exit 3; }
  tail -1 $J/log/unit_tests.log; date > $J/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $J/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $J/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    free -g | sed -n 2p >> $J/log/host_mem_${SLURM_JOB_ID:-x}.txt; sleep 60; done ) &
MONP=$!
setsid $PY -B $T/d1_job.py all --night $NIGHT --sub $SUB ${SMOKE:+--smoke-only} >> $J/log/d1_job.log 2>&1 &
DRV=$!
wait $DRV
rc=$?
kill $MONP 2>/dev/null
tail -30 $J/log/d1_job.log
echo "== d1 rc $rc $(date)"
exit $rc

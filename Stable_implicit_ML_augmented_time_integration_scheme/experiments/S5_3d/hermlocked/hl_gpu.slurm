#!/bin/bash
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# hl_gpu.slurm -- hermLOCKED 3-D GPU steps, one per job (HL_MODE): ref (reference rebuild + sha check) | dry (price-key
# dry run) | smoke | campaign (identity first, then the 56 runs, then the V2 pricing).  Header / stop path / environment /
# watchdog OFF = r4.slurm (rules4, 18 Nov): USR1 + TERM -> the recorded child TERMed, bounded wait on that PID only,
# requeue; resumable through HL/done markers.  Startup: tree == TREE_hl.txt and code sha == CODE_SHA256_hl.txt (both
# written by the stage job), staged inputs sha, il2_env.sh (the rules4 HERM environment) with every input overridden to
# scratch, trace_pool --fail (no /orcd/pool), L40S + GPU smoke.  scancel of a RUNNING job triggers the TERM trap
# (requeue): cancel twice.
# Env (sbatch --export): HL, S5_CODE_ROOT, HL_MODE, RUN1 (campaign: the sweep's run_1 = identity inputs, read only).
set -u
echo "== hl3d START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} mode ${HL_MODE:-?}"
: "${HL:?}" "${S5_CODE_ROOT:?}" "${HL_MODE:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/hermlocked
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$HL/il_data
mkdir -p $HL/done $HL/log
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap "" USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 60); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"
  exit 0
}
trap "stop_requeue USR1" USR1
trap "stop_requeue TERM" TERM
export RUN_TREE_COMMIT=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ "$RUN_TREE_COMMIT" = "$(cat $HL/TREE_hl.txt)" ] || { echo "== STOP: tree $RUN_TREE_COMMIT != TREE_hl.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $HL/CODE_SHA256_hl.txt ) || { echo "== STOP: deployed code sha (hl)"; exit 2; }
( cd $HL && sha256sum -c --quiet $HL/STAGED_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
export LTJ_CASE_ROOT=$HL/cases G10P_SRC_OUT=$HL/ref_out G10P_SRC_WORK=$HL/ref_work
unset G10P_PRICE_ROOT                                    # in-run pricing OFF for this case (GO 18 Nov): V2 by hl_v2price
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$HL/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
echo "mode $HL_MODE tree $RUN_TREE_COMMIT job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $HL/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $HL/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $HL/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $HL/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {
  local n=$1; shift
  "$@" >> $HL/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
case $HL_MODE in
  ref|dry|smoke)
    export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
    step $HL_MODE $PY -B $C/hl_job.py $HL_MODE --hl $HL; rc=$? ;;
  nettable)
    # ruling 7 (19 Nov): the Part I case's own V2 table WITH the net timing, ALONE on the card (wp_table.py unchanged,
    # via hl_table.py's wiring); the champion net sha-checked here
    export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
    export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
    [ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; kill $MONP; exit 2; }
    export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
    step nettable $PY -B $C/hl_table.py table --case TGC_64 --out $HL/nettable --work $HL/nettable/work         --dts hermes:57,260,1821 --tag net; rc=$? ;;
  dry7|smoke7|campaign7)
    # ruling 7 (19 Nov): HERMES on the lock; the champion net sha-checked here (cs.solver_cmd reads WP_NET_ZM)
    export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
    export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
    [ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; kill $MONP; exit 2; }
    if [ $HL_MODE = campaign7 ]; then
      : "${RUN1:?}"
      step campaign7 $PY -B $C/hl_job7.py campaign7 --hl $HL --run1 $RUN1; rc=$?
    else
      export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
      step $HL_MODE $PY -B $C/hl_job7.py $HL_MODE --hl $HL; rc=$?
    fi ;;
  campaign)
    : "${RUN1:?}"
    step campaign $PY -B $C/hl_job.py campaign --hl $HL --run1 $RUN1; rc=$? ;;
  *) echo "== STOP: HL_MODE ref | dry | smoke | nettable | campaign | dry7 | smoke7 | campaign7"; rc=2 ;;
esac
kill $MONP 2>/dev/null
echo "== hl3d $HL_MODE END rc $rc $(date)"
exit $rc

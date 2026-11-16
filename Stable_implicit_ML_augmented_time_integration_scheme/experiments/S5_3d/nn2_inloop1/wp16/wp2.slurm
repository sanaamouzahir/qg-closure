#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J wp16
#SBATCH --open-mode=append
# WORK-PRECISION JOB (16 Nov; Sanaa's rulings + RULING (3)): HERM, HERMES (round-5 champion), RK4, ARK3 / ARK4 warm,
# ARK4 cold extension, TGV RK3 on KH + TGV, the V2 component price table per flow (alone), the report.  One job,
# resumable phases (done markers; USR1 -> the scheduler TERMs its children, requeue):
#   R  wp.py runs     every plan.json task, WP_NPROC processes at a time, caps WP_MF_SOLVER / WP_MF_CMP
#   T  wp.py tables   per flow alone (cap WP_MF_TABLE): 3 dts per method, agreement, per-rung if needed
#   P  wp_report2.py  tables (no jax; = wp_report.py + the nzm projection charged with the net, coordinator 16 Nov)
# wp2.slurm = wp.slurm with the report entry wp_report2.py (new file; wp.slurm unchanged).
# WP_MODE=dry: the dry-run task list instead (every arm type on both flows, short; the table step per flow), then stop.
# Env (sbatch --export): RUN (the job folder on scratch, -D), S5_CODE_ROOT (the stamped tree), WP_MODE (run | dry).
set -u
echo "== wp16 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} mode ${WP_MODE:-run}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data                             # il2_env.sh's default would be the round-2 root
mkdir -p $RUN/done $RUN/log $RUN/work $RUN/report
ok() { [ -f $RUN/done/phase_$1 ]; }
mark() { date > $RUN/done/phase_$1; }
CH=""
trap 'echo "== USR1 $(date): requeue"; for p in $CH; do kill -TERM $p 2>/dev/null; done; wait; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
( cd $W && sha256sum -c --quiet $RUN/CODE_SHA256.txt ) || { echo "== STOP: wp16 code sha"; exit 2; }
. $R2/il2_env.sh
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache            # own cache (not shared with the running in-loop round)
export IL_FAULT_LOG=$RUN/log/faulthandler
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
export RCS_NO_POOL=1
unset FOC_LASTFIELD LTJ_DUMP LTJ_MON                         # no states, no dumps, no monitor series files
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
if [ "${WP_MODE:-run}" = dry ]; then
  $PY -B $W/wp.py dry --out $RUN --work $RUN/work > $RUN/log/dry.log 2>&1 &
  CH=$!; wait $CH; echo "== dry rc $? $(date)"; CH=""
  kill $MONP 2>/dev/null
  echo "== wp16 END (dry) $(date)"; exit 0
fi
if ! ok runs; then
  $PY -B $W/wp.py runs --out $RUN --work $RUN/work >> $RUN/log/runs.log 2>&1 &
  CH=$!; wait $CH; rc=$?; CH=""
  echo "== runs rc $rc $(date)"
  $PY -B $W/wp.py check --out $RUN --work $RUN/work | tail -1
  mark runs
fi
if ! ok tables; then
  $PY -B $W/wp.py tables --out $RUN --work $RUN/work >> $RUN/log/tables.log 2>&1 &
  CH=$!; wait $CH; rc=$?; CH=""
  echo "== tables rc $rc $(date)"
  [ -f $RUN/tables/KHr_64__main.json ] && [ -f $RUN/tables/TGVL_64__main.json ] && mark tables
fi
$PY -B $W/wp_report2.py report --out $RUN --census $RUN/inputs/comparator_runs_KH_TGV.csv > $RUN/log/report.log 2>&1
echo "== report rc $? $(tail -1 $RUN/log/report.log)"
kill $MONP 2>/dev/null
echo "== wp16 END $(date)"

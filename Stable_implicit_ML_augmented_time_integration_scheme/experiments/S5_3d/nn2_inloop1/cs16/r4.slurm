#!/bin/bash
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# r4.slurm = the rules4 job (Sanaa 18 Nov): 4 arms (A1 / A2 HERMES rules fixed, floor / Eref pieces; A3 / A4 HERM + exit
# rule, floor / Eref pieces) x the 48 cells of r4_cells.json, round-5 champion, in RUN/rules4 (RUN = cs16/run_1: cases,
# references, start states, V2 tables REUSED).  Header / stop path (USR1 + TERM -> children TERMed, bounded wait on the
# recorded PID only, requeue; no bare wait) / environment / watchdog OFF = cs11.slurm.  A held PENDING job (scontrol hold)
# simply waits; a requeue re-enters through the phase markers.  NOTE: scancel of a RUNNING job triggers the TERM trap
# (requeue): cancel twice.
#   R4_MODE=pre    r4.py pre: the GATE (A1 fixes off / A3 exit off on the gate cell, full window, vs the sweep's records,
#                  bit for bit) + the SMOKE (each arm, --max-steps 3) -> RUN/rules4/done/r4_gate.json, r4_smoke.json
#   R4_MODE=main   r4.py runs (refused unless both are ok at THIS tree / budget / net) -> r4.py report (no jax)
# Env (sbatch --export): RUN, S5_CODE_ROOT, R4_MODE; CS_NPROC / CS_MF_SOLVER (packing; cs9's card-total check refuses
# an overpacked pool).
set -u
echo "== rules4 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} mode ${R4_MODE:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${R4_MODE:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
R4=$RUN/rules4
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$R4/il_data
mkdir -p $R4/done $R4/log
ok() { [ -f $R4/done/phase_$1 ]; }
mark() { date > $R4/done/phase_$1; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 15); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
export RUN_TREE_COMMIT=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ "$RUN_TREE_COMMIT" = "$(cat $R4/TREE_r4.txt)" ] || { echo "== STOP: tree $RUN_TREE_COMMIT != TREE_r4.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
( cd $RUN/inputs && sha256sum -c --quiet $RUN/RUN_INPUTS_SHA256.txt ) || { echo "== STOP: run inputs sha"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $R4/CODE_SHA256_r4.txt ) || { echo "== STOP: deployed code sha (r4)"; exit 2; }
. $R2/il2_env.sh
export LTJ_CASE_ROOT=$RUN/cases G10P_SRC_OUT=$RUN/ref_out G10P_SRC_WORK=$RUN/ref_work G10P_PRICE_ROOT=$RUN/prices
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export CS_SPIN_OVERRIDE=$RUN/spinup_override.json
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                          # watchdog OFF (17 Nov incident); PYTHONFAULTHANDLER=1 below
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
export PYTHONFAULTHANDLER=1
export R4_BUDGET_JSON=$C/r4_budget.json
echo "net $WP_NET_ZM sha $WP_NET_ZM_SHA256 (verified at job start) mode $R4_MODE tree $RUN_TREE_COMMIT budget $(python3 -c "import json; print(json.load(open('$R4_BUDGET_JSON'))['BUDGET'])") job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $R4/log/provenance.txt
export CS_PROBE=${CS_PROBE:-/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/probe_2}
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $R4/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $R4/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $R4/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {   # name, then the command; waits on the recorded child PID only
  local n=$1; shift
  "$@" >> $R4/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
case $R4_MODE in
  pre)
    step r4_pre $PY -B $C/r4.py pre --run $RUN --r4 $R4; rc=$?
    kill $MONP 2>/dev/null; echo "== rules4 pre END rc $rc $(date)"; exit $rc ;;
  main)
    if ! ok r4_runs; then
      step r4_runs $PY -B $C/r4.py runs --run $RUN --r4 $R4; rc=$?
      [ $rc = 2 ] && { echo "== STOP: runs refused (gate / smoke / tree / budget / net)"; kill $MONP; exit 2; }
      mark r4_runs
    fi
    export JAX_PLATFORMS=cpu
    step r4_report $PY -B $C/r4.py report --run $RUN --r4 $R4
    kill $MONP 2>/dev/null; echo "== rules4 END $(date)" ;;
  *) echo "== STOP: R4_MODE pre | main"; kill $MONP; exit 2 ;;
esac

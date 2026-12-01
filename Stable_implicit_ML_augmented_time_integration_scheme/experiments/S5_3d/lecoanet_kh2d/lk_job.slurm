#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# lk_job.slurm -- ONE grid (LK_GRID = 128 | 256 | 512) of the Lecoanet slab sweep (lk_job.py): 6 conductions through the
# production chain (build -> reference -> V2 table -> locked HERM + RK3 / RK4 / ARK3 / ARK4 -> pricing -> delivery).  ONE
# L40S, packed processes (caps from the smoke peaks, <= 0.9 card, <= 9 processes).  Resumable: phases by
# $RUN/done/phase_<p>.json, tasks by the pool's markers, spin-up / reference by their checkpoints.  USR1 (600 s before
# the 6 h limit) / TERM -> children stopped, the job requeues itself.  No afterok chains.
#   gate (CPU: V_VERDICT V_PASS) -> stage (CPU) -> build -> plan (CPU) -> smoke -> vtable (alone) -> runs -> cmptable
#   (alone) -> price (CPU) -> deliver (CPU) -> $RUN/deliver/lecoanet_slab_<N>_<date>/
# Header / stop path / watchdog OFF / pool trace / L40S + GPU smoke / code sha = kc_job.slurm's.
# Env (sbatch --export): RUN (a NEW scratch folder per grid), S5_CODE_ROOT (the deployed tree), LK_TREE (its full commit),
# LK_GRID, LK_V_RUN (phase V's RUN folder: V_VERDICT.json), LK_CONFIG_SHA256 (sha256 of lk_config.json).
# Optional: LK_CHI_SUBSET=chi,.. (only those conductions; default all six; recorded in provenance).
# Optional: LK_V_ACCEPT=<acceptance json> (a V run with V_PASS false accepted by ruling; lk_job.gate_v checks it).
# Optional: LK_RESUME_FROM=<the RUN's TREE_lk.txt commit> (continue a RUN on a new tree: lk_job.resumeaudit).
set -u
echo "== lk_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} grid ${LK_GRID:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${LK_TREE:?}" "${LK_GRID:?}" "${LK_V_RUN:?}" "${LK_CONFIG_SHA256:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export LK_TREE LK_GRID LK_V_RUN
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/report
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
case "$LK_GRID" in 128|256|512) ;; *) echo "== STOP: LK_GRID $LK_GRID"; exit 2 ;; esac
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 240); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $LK_TREE" ] || { echo "== STOP: tree != LK_TREE"; exit 2; }
[ "$(sha256sum $K/lk_config.json | cut -c1-64)" = "$LK_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
if [ ! -f $RUN/TREE_lk.txt ]; then
  echo "$LK_TREE" > $RUN/TREE_lk.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/lk_chain_code_files.txt) ) > $RUN/CODE_SHA256_lk.txt || { echo "== STOP: code list"; exit 2; }
fi
if [ "$LK_TREE" != "$(cat $RUN/TREE_lk.txt)" ]; then   # another tree: only by the declared, audited resume rule
  if [ -n "${LK_RESUME_FROM:-}" ]; then
    JAX_PLATFORMS=cpu $PY -B $K/lk_job.py resumeaudit --grid $LK_GRID --out $RUN >> $RUN/log/resumeaudit.log 2>&1       || { echo "== STOP: resume audit refused ($RUN/checks/resume_*.json)"; exit 2; }
    echo "== resumed on tree $LK_TREE from $LK_RESUME_FROM (audit $RUN/checks/resume_*.json)"
  else echo "== STOP: tree $LK_TREE != TREE_lk.txt (set LK_RESUME_FROM for the audited resume rule)"; exit 2; fi
fi
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_lk.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
export JAX_ENABLE_X64=1                                 # float64 in every child (job 30355373; lk_chain.force_x64 too)
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
echo "lk_job grid $LK_GRID chi subset ${LK_CHI_SUBSET:-all} V accept ${LK_V_ACCEPT:-none} tree $LK_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
case "$LK_V_RUN" in /orcd/pool*) echo "== STOP: LK_V_RUN on the pool"; exit 2 ;; esac
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # cs_prices / cs_table / wp_table keys only (never evaluated)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
A="--grid $LK_GRID --out $RUN"
J=$K/lk_job.py
if ! ok gate;     then JAX_PLATFORMS=cpu step gate $PY -B $J gate $A --v-run $LK_V_RUN || stop "phase V not passed ($RUN/checks/gate.json): the sweep may not run" 5; fi
if ! ok stage;    then JAX_PLATFORMS=cpu step stage $PY -B $J stage $A || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok build;    then step build $PY -B $J build $A || stop "a case build FAILED or no measured build cap ($RUN/done/build.json, done/pool_failures.jsonl, done/buildcaps.json)" 4; fi
if ! ok plan;     then JAX_PLATFORMS=cpu step plan $PY -B $J plan $A || stop "plan" 2; fi
if ! ok smoke;    then step smoke $PY -B $J smoke $A || stop "smoke failed ($RUN/done/smoke.json): no runs" 3; fi
if ! ok vtable;   then step vtable $PY -B $J vtable $A || echo "== vtable: a table FAILED ($RUN/done/vtable.json)"; fi
if ! ok runs;     then step runs $PY -B $J runs $A || echo "== runs: pool rc != 0 (failed tasks recorded)"; fi
if ! ok cmptable; then step cmptable $PY -B $J cmptable $A || echo "== cmptable FAILED ($RUN/done/cmptable.json)"; fi
if ! ok price;    then JAX_PLATFORMS=cpu step price $PY -B $J price $A || echo "== price FAILED ($RUN/price_hl)"; fi
if ! ok deliver;  then JAX_PLATFORMS=cpu step deliver $PY -B $J deliver $A || echo "== deliver: a check FAILED (checks.json)"; fi
kill $MONP 2>/dev/null
echo "== lk_job END $(date): grid $LK_GRID deliverable $RUN/deliver/"

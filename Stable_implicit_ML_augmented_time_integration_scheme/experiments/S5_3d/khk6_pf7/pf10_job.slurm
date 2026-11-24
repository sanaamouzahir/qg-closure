#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J sw10_pf7
#SBATCH --open-mode=append
# pf10_job.slurm -- the locked conduction sweep (sweep10: TGV kappa0 0.2 0.252 0.317 0.4 0.8, KH kappa0 0.0336) with
# "HERM lock6 (exit rule on) + piece floor 1e-7" (NOT the lock; pf10_job.py / pf_lock.py).  PREPARE ONLY (24 Nov).  ONE
# job, ONE L40S, <= 9 processes (caps from the smoke peak, cs9 packing check).  Resumable phases ($RUN/done/phase_<p>.json;
# USR1 600 s before the limit / TERM -> children stopped, requeue; interrupted runs moved aside and rerun).  No afterok chains.
#   stage (CPU) -> smoke -> controls -> ctlcheck (CPU; identity controls, a mismatch = STOP, exit 5, no requeue)
#   -> ladders -> price (CPU) -> deliver (CPU) -> $RUN/deliver/tgv_sweep_pf1e-7_<date>/
# Header / stop path / watchdog OFF / pool trace / L40S + GPU smoke / code sha = pf_job.slurm.  cs16 run_1 and sweep10 read
# only (inputs pinned by sha at stage; size + mtime listing compared at deliver).
# float64: the solver sets jax_enable_x64 itself (row.json x64 True in every locked run); this script ALSO exports
# JAX_ENABLE_X64=1 (never inherited from a submitting shell: sbatch --export lists only RUN, S5_CODE_ROOT, PF_TREE) and
# every run's bn_pf.json / row.json x64 is audited.
# Env (sbatch --export): RUN (new folder on scratch, = -D), S5_CODE_ROOT (the deployed tree), PF_TREE (its full commit).
set -u
echo "== sw10_pf7 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PF_TREE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/khk6_pf7
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export PF_TREE
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PF_TREE" ] || { echo "== STOP: tree != PF_TREE"; exit 2; }
if [ ! -f $RUN/TREE_pf.txt ]; then
  echo "$PF_TREE" > $RUN/TREE_pf.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/pf10_code_files.txt) ) > $RUN/CODE_SHA256_pf.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$PF_TREE" = "$(cat $RUN/TREE_pf.txt)" ] || { echo "== STOP: tree $PF_TREE != TREE_pf.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_pf.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per case in the child env (hl_job10.child10 = sweep10's); in-run pricing OFF
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
export JAX_ENABLE_X64=1                                 # float64, set here (not inherited); the solver also sets it
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
echo "${XLA_FLAGS:-}" | grep -q "xla_gpu_deterministic_ops=true" || { echo "== STOP: deterministic ops not set (identity controls need them)"; exit 2; }
echo "sw10_pf7 tree $PF_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date) XLA_FLAGS=${XLA_FLAGS:-} JAX_ENABLE_X64=$JAX_ENABLE_X64" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # as the locked job (cs keys only; never evaluated: no net in HERM)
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
A="--out $RUN"
J=$K/pf10_job.py
if ! ok stage;    then JAX_PLATFORMS=cpu step stage $PY -B $J stage $A || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok smoke;    then step smoke $PY -B $J smoke $A || stop "smoke failed ($RUN/done/smoke.json): no runs" 3; fi
if ! ok controls; then step controls $PY -B $J controls $A || echo "== controls: pool rc != 0 (ctlcheck decides)"; fi
if ! ok ctlcheck; then JAX_PLATFORMS=cpu step ctlcheck $PY -B $J ctlcheck $A || stop "IDENTITY CONTROLS FAILED vs sweep10 ($RUN/checks/identity_controls.json): no variant ladder run" 5; fi
if ! ok ladders;  then step ladders $PY -B $J ladders $A || echo "== ladders: pool rc != 0 (failed tasks recorded)"; fi
if ! ok price;    then JAX_PLATFORMS=cpu step price $PY -B $J price $A || echo "== price FAILED ($RUN/price_hl/pf_priced/done.json)"; fi
if ! ok deliver;  then JAX_PLATFORMS=cpu step deliver $PY -B $J deliver $A || echo "== deliver: a check FAILED (see checks.json)"; fi
kill $MONP 2>/dev/null
echo "== sw10_pf7 END $(date): deliverable $RUN/deliver/"

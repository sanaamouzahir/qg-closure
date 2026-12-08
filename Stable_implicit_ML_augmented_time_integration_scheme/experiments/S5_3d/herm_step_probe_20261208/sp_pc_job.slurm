#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
# sp_pc_job.slurm -- HERM step probe, former Part C (sp_pc_run.py header).  Partition / GPU / --time on the sbatch line;
# any GPU model (pa_gpu_smoke.py).  Env (sbatch --export=ALL): RUN (a NEW folder under .../herm_step_probe/pc_<n>),
# S5_CODE_ROOT (the deployed tree), PC_TREE (its commit), optional PC_CASES (comma list; default all 7: C0 C1 A3 A1 A2 A4
# A5).  Self-requeue: USR1 (300 s before the limit) or TERM (preemption) -> pool / children stop at their next step
# (pa_run's rolling checkpoint), the job requeues itself; every phase and every run is resumable from its markers.
# Environment block = pa_job.slurm's, line for line (il2_env.sh: S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9; x64).
set -u
echo "== sp_pc START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0} cases ${PC_CASES:-all}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PC_TREE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/herm_step_probe_20261208
PAK=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC PA_TIGHTEN PA_CASES
unset PC_TEST_OVERRIDES PC_SRC_2D PC_SRC_3D
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 280); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PC_TREE" ] || { echo "== STOP: tree != PC_TREE"; exit 2; }
if [ ! -f $RUN/TREE_pc.txt ]; then
  echo "$PC_TREE" > $RUN/TREE_pc.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/sp_pc_code_files.txt) ) > $RUN/CODE_SHA256_pc.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$PC_TREE" = "$(cat $RUN/TREE_pc.txt)" ] || { echo "== STOP: tree $PC_TREE != TREE_pc.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_pc.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
echo "pc tree $PC_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} cases ${PC_CASES:-all} S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAK/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/sp_pc_run.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if ! ok stage; then JAX_PLATFORMS=cpu step stage $PY -B $J stage --out $RUN || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok measure; then step measure $PY -B $J measure --out $RUN || stop "measure failed ($RUN/log/measure_*.log)" 3; fi
if ! ok pool; then
  step pool $PY -B $J pool --out $RUN; rc=$?
  [ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
  [ $rc = 0 ] || echo "== pool rc $rc (failed runs recorded; see done/phase_pool.json)"
fi
JAX_PLATFORMS=cpu step rows $PY -B $J rows --out $RUN
kill $MONP 2>/dev/null
echo "== sp_pc END $(date)"

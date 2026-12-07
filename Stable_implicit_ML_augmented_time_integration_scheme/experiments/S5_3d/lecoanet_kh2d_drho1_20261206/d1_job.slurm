#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J lk_drho1
#SBATCH --open-mode=append
# d1_job.slurm -- the Lecoanet 2016 density-contrast KH case (drho 1, Fig. 8) at 512 x 1024 (x 5), locked HERM (exit rule
# ON), t 0 -> 8, dye beside HERM, snapshots t 0 / 2 / 4 / 6 / 8 + end state (d1_run.py).  ONE job, ONE L40S, one process.
# --time is set on the sbatch line (estimate + evidence in the lane report).  The run spans segments: USR1 (600 s before
# the limit) / TERM (preemption) -> the child stops (records of the segment written), the job requeues itself; the next
# segment resumes from the last 0.1-grid checkpoint.  No afterok chains.
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), D1_TREE (its full commit),
# D1_PHASES ("smoke" = stage + smoke only; "all" = stage, smoke, run, report).
# Environment = lk_v.slurm's / lk_job.slurm's (il2_env.sh: S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9, deterministic XLA ops;
# the same unsets; x64), so HERM runs under the sweep's settings.
set -u
echo "== lk_drho1 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} phases ${D1_PHASES:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${D1_TREE:?}" "${D1_PHASES:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d_drho1_20261206
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export D1_TREE
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 300); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $D1_TREE" ] || { echo "== STOP: tree != D1_TREE"; exit 2; }
if [ ! -f $RUN/TREE_d1.txt ]; then
  echo "$D1_TREE" > $RUN/TREE_d1.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/d1_code_files.txt) ) > $RUN/CODE_SHA256_d1.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$D1_TREE" = "$(cat $RUN/TREE_d1.txt)" ] || { echo "== STOP: tree $D1_TREE != TREE_d1.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_d1.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
export JAX_ENABLE_X64=1
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
echo "lk_drho1 tree $D1_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} phases $D1_PHASES S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
J=$K/d1_run.py
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
if ! ok stage; then JAX_PLATFORMS=cpu step stage $PY -B $J stage --out $RUN || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok smoke; then step smoke $PY -B $J smoke --out $RUN || stop "smoke failed ($RUN/smoke/smoke.json)" 3; fi
if [ "$D1_PHASES" = "smoke" ]; then kill $MONP 2>/dev/null; echo "== lk_drho1 END (smoke only) $(date)"; exit 0; fi
if ! ok run; then
  step run $PY -B $J run --out $RUN; rc=$?
  [ $rc = 75 ] && stop_requeue "the run stopped on TERM"
  [ $rc = 0 ] || stop "run rc $rc ($RUN/herm/fail.json)" 4
fi
if ok run && ! ok report; then JAX_PLATFORMS=cpu step report $PY -B $J report --out $RUN; fi
kill $MONP 2>/dev/null
echo "== lk_drho1 END $(date): $RUN/report/report.json"

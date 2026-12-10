#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# pa_job.slurm -- the paper-anchored HERM campaign (pa_run.py header).  Partition / GPU / --time on the sbatch line.
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), PA_TREE (its commit), PA_PART
# (2d | 3d | both), PA_PHASES (smoke = stage + smoke only; all = stage, smoke, pool, errors).  Self-requeue: USR1 (600 s
# before the limit) or TERM (preemption) -> pool / children stop at their next step (rolling checkpoint every 0.1 time
# unit), the job requeues itself; every phase and every task is resumable from its markers.  No afterok chains.
# Environment = d1_job.slurm's (il2_env.sh: S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9, deterministic XLA ops; x64).
set -u
echo "== pa START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0} part ${PA_PART:-?} phases ${PA_PHASES:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_TREE:?}" "${PA_PART:?}" "${PA_PHASES:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 400); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PA_TREE" ] || { echo "== STOP: tree != PA_TREE"; exit 2; }
if [ ! -f $RUN/TREE_pa.txt ]; then
  echo "$PA_TREE" > $RUN/TREE_pa.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/pa_code_files.txt) ) > $RUN/CODE_SHA256_pa.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$PA_TREE" = "$(cat $RUN/TREE_pa.txt)" ] || { echo "== STOP: tree $PA_TREE != TREE_pa.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_pa.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
echo "pa tree $PA_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} part $PA_PART cases ${PA_CASES:-all} t_end ${PA_T_END:-spec} phases $PA_PHASES S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $K/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }   # any GPU model (wp_smoke is L40S-only: job 32022951)
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/pa_run.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PARTS=$PA_PART; [ "$PA_PART" = both ] && PARTS="2d 3d"
for P in $PARTS; do
  if ! ok stage_$P; then
    JAX_PLATFORMS=cpu step stage_$P $PY -B $J stage --out $RUN --part $P || stop "stage $P refused" 2
    cp $RUN/done/phase_stage.json $RUN/done/phase_stage_$P.json
  fi
  if ! ok smoke_$P; then step smoke_$P $PY -B $J smoke --out $RUN --part $P || stop "smoke $P failed ($RUN/smoke/smoke_$P.json)" 3; fi
done
if [ "$PA_PHASES" = "smoke" ]; then kill $MONP 2>/dev/null; echo "== pa END (smoke only) $(date)"; exit 0; fi
for P in $PARTS; do
  if ! ok pool_$P; then
    step pool_$P $PY -B $J pool --out $RUN --part $P; rc=$?
    [ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
    [ $rc = 0 ] || echo "== pool $P rc $rc (failed tasks recorded; see done/phase_pool_$P.json)"
  fi
  JAX_PLATFORMS=cpu step errors_$P $PY -B $J errors --out $RUN --part $P
done
kill $MONP 2>/dev/null
echo "== pa END $(date)"

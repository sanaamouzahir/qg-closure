#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# paa_job.slurm -- the comparator jobs of 14 Dec (pa_ark.py header).  Partition / GPU / --time on the sbatch line.
#   PAA_JOB=2  ARK3 + ARK4 on the completed paper-anchored HERM cases (3-D TGV A0-A5, 2-D C0-C5, V1), errors against each
#              campaign's own ref_h2; the campaigns are read only.
#   PAA_JOB=1  family B cut (pab_spec, PAB_CUT=1: 64^3, t 5, B0 B1 B2 B4, rungs 0.3834 / 0.1917): HERM + SSP-RK3 refs
#              through pa_run (pab_run.py), then ARK3 + ARK4 (pa_ark), the reference check, ONE finer leg for a failing
#              case, the check redone.
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), PA_TREE (its commit), PAA_DIR (the
# deployed folder of this job's files, MANIFEST.sha256 inside), PAA_JOB.  Environment = pa_job.slurm's (il2_env.sh:
# S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9, deterministic XLA ops; x64) -- the six-KH comparator job sourced the same file.
# Self-requeue: USR1 (600 s before the limit) or TERM (preemption) -> the running phase stops its children at their next
# step (rolling checkpoints), the job requeues itself; every phase / task resumes from its markers.  No afterok chains.
set -u
echo "== paa START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0} job-kind ${PAA_JOB:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_TREE:?}" "${PAA_DIR:?}" "${PAA_JOB:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC PA_T_END PA_TIGHTEN
if [ "$PAA_JOB" = 1 ]; then export PAB_CUT=1 PA_CASES=B0,B1,B2,B4; else unset PAB_CUT PA_CASES; fi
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
( cd $PAA_DIR && sha256sum -c --quiet MANIFEST.sha256 ) || { echo "== STOP: deployed job files != MANIFEST"; exit 2; }
if [ ! -f $RUN/TREE_pa.txt ]; then
  echo "$PA_TREE" > $RUN/TREE_pa.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $PAA_DIR/paa_tree_files.txt) ) > $RUN/CODE_SHA256_paa.txt || { echo "== STOP: code list"; exit 2; }
  cp $PAA_DIR/MANIFEST.sha256 $RUN/MANIFEST_paa.sha256
fi
[ "$PA_TREE" = "$(cat $RUN/TREE_pa.txt)" ] || { echo "== STOP: tree $PA_TREE != TREE_pa.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_paa.txt ) || { echo "== STOP: deployed tree sha"; exit 2; }
cmp -s $PAA_DIR/MANIFEST.sha256 $RUN/MANIFEST_paa.sha256 || { echo "== STOP: job files changed since segment 0"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
echo "paa tree $PA_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} kind $PAA_JOB cut ${PAB_CUT:-no} cases ${PA_CASES:-plan} S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $K/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$PAA_DIR/pa_ark.py
H=$PAA_DIR/pab_run.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ "$PAA_JOB" = 1 ]; then
  # HERM + SSP-RK3 references, pa_run's phases unchanged (the cut in memory)
  if ! ok stage_3d; then
    JAX_PLATFORMS=cpu step stage_3d $PY -B $H stage --out $RUN --part 3d || stop "stage 3d refused" 2
    cp $RUN/done/phase_stage.json $RUN/done/phase_stage_3d.json
  fi
  if ! ok smoke_3d; then step smoke_3d $PY -B $H smoke --out $RUN --part 3d || stop "smoke 3d failed ($RUN/smoke/smoke_3d.json)" 3; fi
  if ! ok pool_3d; then
    step pool_3d $PY -B $H pool --out $RUN --part 3d; rc=$?
    [ $rc = 75 ] && stop_requeue "the HERM/ref pool stopped on TERM"
    [ $rc = 0 ] || echo "== pool 3d rc $rc (failed tasks recorded; see done/phase_pool_3d.json)"
  fi
  JAX_PLATFORMS=cpu step errors_3d $PY -B $H errors --out $RUN --part 3d
  JAX_PLATFORMS=cpu step hermfailed $PY -B $J hermfailed --out $RUN
fi
if ! ok stage_ark; then JAX_PLATFORMS=cpu step stage_ark $PY -B $J stage --out $RUN || stop "stage ark refused (checks/stage_ark.json)" 2; fi
if ! ok smoke_ark; then step smoke_ark $PY -B $J smoke --out $RUN || stop "smoke ark failed (smoke_ark/smoke_ark.json)" 3; fi
if ! ok pool_ark; then
  step pool_ark $PY -B $J pool --out $RUN; rc=$?
  [ $rc = 75 ] && stop_requeue "the ARK pool stopped on TERM"
  [ $rc = 0 ] || echo "== pool ark rc $rc (FAILED_TASKS.json)"
fi
JAX_PLATFORMS=cpu step errors_ark $PY -B $J errors --out $RUN
if [ "$PAA_JOB" = 1 ]; then
  if ! ok pool_ref4; then
    step ref4 $PY -B $J ref4pool --out $RUN; rc=$?
    [ $rc = 75 ] && stop_requeue "the h/4 reference pool stopped on TERM"
    [ -f $RUN/done/phase_pool_ref4.json ] || echo '{"ok": true, "note": "no case needed the h/4 leg"}' > $RUN/done/phase_pool_ref4.json
    JAX_PLATFORMS=cpu step errors_ark_recheck $PY -B $J errors --out $RUN
  fi
fi
kill $MONP 2>/dev/null
echo "== paa END $(date)"

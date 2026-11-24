#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J lk_V
#SBATCH --open-mode=append
# lk_v.slurm -- PHASE V of the Lecoanet 2-D KH lane (lk_valid.py): the hard validation gate, ONE job (Sanaa 23 Nov late):
# mit_preemptable, ONE L40S, 3 h segments, requeue on.  No HERM in V (RK3 + dye at 256 / 512 to t 8, HLLC diagnostics).
# The independent runs are parallel processes, each with XLA_PYTHON_CLIENT_PREALLOCATE=false and its own
# XLA_PYTHON_CLIENT_MEM_FRACTION from the smoke peak (1.3 x peak + 512 MiB), sum <= 0.9 of the card, <= 9 processes.
# Every phase resumes after preemption: phases by RUN/done/phase_<p>.json, the download by md5 (skip if present),
# RK3 tasks by checkpoints (15 min + every output time + on TERM).  USR1 (600 s before the limit) / TERM (preemption)
# -> children checkpoint and stop, the job requeues itself.  No afterok chains.
#   download (CPU: Zenodo 5803759 -> $LK_REF, md5; rc 4 + message if Zenodo is unreachable) -> layout -> prep
#   -> stage (CPU) -> smoke (each task alone, 5 steps) -> runs (pool) -> compare (CPU) -> RUN/V_VERDICT.json
# compare exits 0 = V PASSED, 5 = V FAILED (the sweep job then refuses to start).
# Header / stop path / pool trace / L40S + GPU smoke = kc_job.slurm's.  Env (sbatch --export): RUN (a NEW scratch
# folder), S5_CODE_ROOT (the deployed tree), LK_TREE (its full commit); LK_REF optional (default $RUN/ref, scratch).
set -u
echo "== lk_V START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${LK_TREE:?}"
LK_REF=${LK_REF:-$RUN/ref}
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export LK_TREE LK_REF
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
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
if [ ! -f $RUN/TREE_lk.txt ]; then
  echo "$LK_TREE" > $RUN/TREE_lk.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/lk_code_files.txt) ) > $RUN/CODE_SHA256_lk.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$LK_TREE" = "$(cat $RUN/TREE_lk.txt)" ] || { echo "== STOP: tree $LK_TREE != TREE_lk.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_lk.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
echo "lk_V tree $LK_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
case "$LK_REF" in /orcd/pool*) echo "== STOP: LK_REF on the pool"; exit 2 ;; esac
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
J=$K/lk_valid.py
okj() { [ -f $LK_REF/$1.json ] && grep -q '"ok": true' $LK_REF/$1.json; }
mkdir -p $LK_REF
if ! okj fetch; then
  if ! curl -sSI -L -A research-client --connect-timeout 30 --max-time 60 https://zenodo.org/api/records/5803759 >/dev/null 2>&1; then
    stop "download: this compute node ($(hostname)) cannot reach zenodo.org (curl failed); fetch the 4 files into $LK_REF by another route, then resubmit" 4
  fi
  JAX_PLATFORMS=cpu step download $PY -B $K/lk_ref.py fetch --ref $LK_REF || stop "download: md5 / fetch failed ($LK_REF/fetch.json)" 4
fi
okj layout || { JAX_PLATFORMS=cpu step layout $PY -B $K/lk_ref.py layout --ref $LK_REF || stop "reference layout ($LK_REF/layout.json)" 2; }
okj prep   || { JAX_PLATFORMS=cpu step prep $PY -B $K/lk_ref.py prep --ref $LK_REF --grids 256 512 || stop "reference prep ($LK_REF/prep.json)" 2; }
if ! ok stage; then JAX_PLATFORMS=cpu step stage $PY -B $J stage --out $RUN || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok smoke; then step smoke $PY -B $J smoke --out $RUN || stop "smoke failed ($RUN/done/smoke.json): no runs" 3; fi
if ! ok runs; then
  step runs $PY -B $J runs --out $RUN; rc=$?
  [ $rc = 75 ] && stop_requeue "a child stopped on TERM"
fi
if ok runs && ! ok compare; then
  JAX_PLATFORMS=cpu step compare $PY -B $J compare --out $RUN; echo "== compare rc $? (0 = V PASSED, 5 = V FAILED)"
fi
kill $MONP 2>/dev/null
echo "== lk_V END $(date): verdict $RUN/V_VERDICT.json, deliverable $RUN/deliver/"

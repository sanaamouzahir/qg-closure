#!/bin/bash
#SBATCH -J "HERMES 3-D test"
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
# is_job.slurm -- the IN-SOLVER SCREEN (Sanaa's GO 16 Dec 2026, SPEC_insolver_screen_20261216): family G = the lab 2-D TG2
# slab and 3-D TGV windows from their stored developed starts (is_spec), arms HERM / HERMES-LPW_s2 / HERMES-W_s0 /
# HERMES-W_s2 (exit rule ON), every window rung of the 2 training cases' in-loop ladders and the 3 unseen cases' selection
# rows + 4 long runs to t = 8 (57 runs per arm, 228 runs) + 10 SSP-RK3 reference legs (h, h/2 per case, branch states at
# every save time).  1-D HELD (is_spec.HELD); KH not in this job.
# Phases: checks (tree, code sha, env, threads) -> GPU smoke (pa_gpu_smoke) -> nets copied + sha -> GATE once (tests T1 /
# T4 / unit, then the smoke pool: per dimension the stored lab step's rung x 4 arms (HERMES --check) + a short reference
# leg, then T2 / T3 / T5 on it; ANY failure stops the job, exit 3, no requeue: the smoke-OK rule) -> fire prices ->
# stage -> pool (packed, <= 6 workers, thread cap) -> errors table + field plots (CPU).
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), IS_TREE (its commit).
# Self-requeue: USR1 (900 s before the limit) or TERM -> pool + children stop (rolling checkpoints), scontrol requeue;
# every phase / task resumable from its markers.  No afterok chains.
set -u
echo "== is job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${IS_TREE:?}"
S=/orcd/scratch/orcd/010/sanaamz
K=$S5_CODE_ROOT/experiments/S5_3d/insolver_test_20261216
HTD=$S5_CODE_ROOT/experiments/S5_3d/hermes_test_eqs_20261207
PAK=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
# ---- environment: pa_job.slurm's block, verbatim (as ht_job2.slurm)
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC
unset IS_TEST_TEND IS_TEST_SAVES IS_START_DIR IS_LAB_DIR IS_SMOKE_DIMS IS_SMOKE_JOB HT_TRACE_IMPORTS IS_POOL_POLL_S
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/ckpt $RUN/timing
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
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $IS_TREE" ] || { echo "== STOP: tree != IS_TREE"; exit 2; }
if [ ! -f $RUN/TREE_is.txt ]; then
  echo "$IS_TREE" > $RUN/TREE_is.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/is_code_files.txt) ) > $RUN/CODE_SHA256_is.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$IS_TREE" = "$(cat $RUN/TREE_is.txt)" ] || { echo "== STOP: tree $IS_TREE != TREE_is.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_is.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# ---- end of pa_job's environment block
# ---- thread cap: CPUs / workers per process, XLA-CPU eigen single-thread; asserted below
export IS_WORKERS=6
NT=$(( ${SLURM_CPUS_PER_TASK:-16} / IS_WORKERS )); [ $NT -ge 1 ] || NT=1
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_cpu_multi_thread_eigen=false"
$PY -B -c "
import os, sys
n = int(os.environ['OMP_NUM_THREADS']); w = int(os.environ['IS_WORKERS']); c = int(os.environ.get('SLURM_CPUS_PER_TASK', 16))
ok = (os.environ['MKL_NUM_THREADS'] == os.environ['OPENBLAS_NUM_THREADS'] == str(n) and n == c // w and w <= 6
      and '--xla_cpu_multi_thread_eigen=false' in os.environ['XLA_FLAGS'] and c / w >= 2.5)
print('thread cap: OMP/MKL/OPENBLAS %d, workers %d, CPUs %d, XLA_FLAGS %r -> %s' % (n, w, c, os.environ['XLA_FLAGS'], ok))
sys.exit(0 if ok else 2)" | tee $RUN/checks/thread_cap_${SLURM_JOB_ID:-x}.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "== STOP: thread cap"; exit 2; }
echo "is tree $IS_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} threads $NT x $IS_WORKERS $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
( cd $S5_EXPERIMENTS && sha256sum $(grep -v "^#" $HTD/ht_overlay_files.txt) ) > $RUN/OVERLAY_SHA256_is_${SLURM_JOB_ID:-x}.txt || { echo "== STOP: overlay code list ($S5_EXPERIMENTS)"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAK/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
# ---- the three nets (sha256 = is_spec.NETS = the files on ORCD at deploy, 16 Dec)
[ -f $RUN/ckpt/LPW_s2_params_final.pkl ] || cp $S/big1/train_1c_1/train/LPW_s2/params_final.pkl $RUN/ckpt/LPW_s2_params_final.pkl
[ -f $RUN/ckpt/W_s0_params_final.pkl ] || cp $S/hermes_inloop_retrain/run_1/train/W_s0/params_final.pkl $RUN/ckpt/W_s0_params_final.pkl
[ -f $RUN/ckpt/W_s2_params_final.pkl ] || cp $S/hermes_retrain/run_1/train/W_s2/params_final.pkl $RUN/ckpt/W_s2_params_final.pkl
echo "5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b  $RUN/ckpt/LPW_s2_params_final.pkl
41cd333313f58c147ee440222637ef44be039be3c808047860e734df93ba625e  $RUN/ckpt/W_s0_params_final.pkl
d2cff13d8f1d65caf0648c8b66f8fcf2e9fa0cf08a9c172f74d942479bd0b702  $RUN/ckpt/W_s2_params_final.pkl" | sha256sum -c || { echo "== STOP: checkpoint sha"; exit 2; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/is_pool.py
T=$K/test_is.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH="$!"; wait $!; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
gate_fail() { echo "{\"ok\": false, \"why\": \"$1\", \"job\": \"${SLURM_JOB_ID:-x}\", \"utc\": \"$(date -u +%FT%TZ)\"}" > $RUN/done/gate_failed.json
  echo "== STOP: gate failed: $1 (smoke-OK rule: no pool)"; kill $MONP 2>/dev/null; exit 3; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# ---- GATE (once): T1 / T4 / unit on this card, then the smoke pool + T2 / T3 / T5
if ! ok gate; then
  [ -f $RUN/done/gate_failed.json ] && { echo "== STOP: an earlier gate failed ($RUN/done/gate_failed.json)"; kill $MONP; exit 3; }
  JAX_PLATFORMS=cpu step gate_unit $PY -B $T unit || gate_fail "unit"
  JAX_PLATFORMS=cpu step gate_t4 $PY -B $T t4 --ckpt-dir $RUN/ckpt || gate_fail "T4"
  for c in TG2k0p2_64 TG2k0p4_64 TGVk0p2_64 TGVk0p4_64; do
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 step gate_t1 $PY -B $T t1 --case $c --out $RUN/checks/t1_$c.json || gate_fail "T1 $c"
  done
  JAX_PLATFORMS=cpu step gate_stage $PY -B $J stage --run $RUN --smoke || gate_fail "stage smoke"
  step gate_pool $PY -B $J pool --run $RUN --smoke --ckpt-dir $RUN/ckpt; rc=$?
  [ $rc = 75 ] && stop_requeue "the smoke pool stopped on TERM"
  [ $rc = 0 ] || gate_fail "smoke pool rc $rc"
  JAX_PLATFORMS=cpu step gate_t2 $PY -B $T t2 --case TG2k0p4_64 --rung 0 --run $RUN/smoke/arm_HERM --lab-census $S/big1/tg2_B_val/census/steps.csv || gate_fail "T2 2-D"
  JAX_PLATFORMS=cpu step gate_t2 $PY -B $T t2 --case TGVk0p4_64 --rung 0 --run $RUN/smoke/arm_HERM --lab-census $S/hermes_night_20261129/d1/run/census_v2_steps.csv || gate_fail "T2 3-D"
  JAX_PLATFORMS=cpu step gate_t3 $PY -B $T t3 --run $RUN/smoke || gate_fail "T3"
  JAX_PLATFORMS=cpu step gate_t5 $PY -B $T t5 --run $RUN/smoke || gate_fail "T5"
  echo "{\"ok\": true, \"job\": \"${SLURM_JOB_ID:-x}\", \"utc\": \"$(date -u +%FT%TZ)\"}" > $RUN/done/phase_gate.json
  echo "== GATE OK $(date)"
fi
# ---- price per fire in f, per case (f and every net's fire timed alone on this card)
JAX_PLATFORMS=cpu step stage_full $PY -B $J stage --run $RUN || { echo "== STOP: stage refused"; kill $MONP; exit 2; }
for c in TGVk0p4_64 TGVk0p2_64 TG2k0p4_64 TG2k0p2_64 TG2k0p252_64; do
  [ -f $RUN/timing/is_price_$c.json ] && continue
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 step ftime $PY -B $K/is_run.py ftime --ckpt-dir $RUN/ckpt --run $RUN/arm_HERM --case $c --out $RUN/timing || echo "== ftime $c failed (log/ftime.log)"
done
# ---- the work queue (GPU)
if ! ok pool_full; then
  step pool_full $PY -B $J pool --run $RUN --ckpt-dir $RUN/ckpt; rc=$?
  [ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
  [ $rc = 0 ] || echo "== pool rc $rc (failed tasks recorded; done/phase_pool_full.json)"
fi
# ---- errors table + plots (CPU)
JAX_PLATFORMS=cpu step errors $PY -B $J errors --run $RUN; rc=$?
JAX_PLATFORMS=cpu step plots $PY -B $K/is_plots.py --run $RUN || echo "== plots failed (log/plots.log)"
kill $MONP 2>/dev/null
echo "== is job END rc $rc $(date)"
exit $rc

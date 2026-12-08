#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# ht_job2.slurm -- HERMES-vs-HERM test, JOB 2 (FINAL PLAN 7 Dec 2026): all 3-D KH (family K: 8 kappa0 x 19 rungs x 3
# arms = 456 runs, Sanaa 7 Dec: from the windowed runs' STORED DEVELOPED START t0 ~ 1.60-1.63 (ht_spec.K_START: path, sha,
# t0, h_RK3, record d; f = their f: ljc build + smooth flux d + smooth positivity, fingerprint-checked) to t = 8, one
# constant dt = (8 - t0) / ceil((8 - t0) / dt_native), saves at t0, the steps nearest to 2, 4, 6, and 8) + 16 reference
# legs = HERM SELF-REFERENCES (locked HERM lock6, exit rule ON, same build / flux / start, at h_ref = dt_finest / 4 and
# h_ref / 2; NOT independent; the RK3 legs are dropped for K).  HERMES fires on full steps AND in fallback pieces.
# HT_K_START (stage): window (default) | u0 (the previous rule: u(0), HT_K_FLUX smooth | stock).
# Partition / GPU / --time on the sbatch line (L40S: 64^3 is launch-bound).  Queue (ht_pool.py, pa_run.pool's packing
# rule): the 16 href legs at the HEAD (group 0, never overtaken), then the 456 runs, longest first.
# The body is ht_job1.slurm's (HTJ=2: no C0 / U / R, no 1-D runner).
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), HT_TREE (its commit),
#   optional: HT_SMOKE=1 (smoke: two short K rungs, 3 arms + the HERM identity reference + short reference legs, then
#   the verdict; + one short href pair and the errors / floor phase on it), HT_K_FLUX (stage only: smooth default here |
#   stock = the cs16/ljc build's f), HT_CHECK (1 default: the first 20 fires of every HERMES child
#   checked against numpy), HT_C0_RUN (the reused campaign RUN; default campaign_2d_2).
# Self-requeue: USR1 (600 s before the limit) or TERM (preemption) -> pool + children + the 1-D runner stop (rolling
# checkpoints), the job requeues itself; every phase / task resumable from its markers.  No afterok chains.
set -u
HTJ=2
export HT_K_FLUX=${HT_K_FLUX:-smooth} HT_K_START=${HT_K_START:-window}
echo "== ht job $HTJ START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0} smoke ${HT_SMOKE:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${HT_TREE:?}"
S=/orcd/scratch/orcd/010/sanaamz
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_test_eqs_20261207
PAK=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
SM=${HT_SMOKE:-0}
SMF=""; [ "$SM" = 1 ] && SMF="--smoke"
TAG=job${HTJ}; [ "$SM" = 1 ] && TAG=job${HTJ}_smoke
C0RUN=${HT_C0_RUN:-$S/paper_anchored_herm/campaign_2d_2}
# ---- environment: pa_job.slurm's block, verbatim (lines 21-23 and 42-47 of pa_job.slurm; test_ht_fam T4 diff-checks)
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC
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
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $HT_TREE" ] || { echo "== STOP: tree != HT_TREE"; exit 2; }
if [ ! -f $RUN/TREE_ht.txt ]; then
  echo "$HT_TREE" > $RUN/TREE_ht.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/ht_code_files.txt) ) > $RUN/CODE_SHA256_ht.txt || { echo "== STOP: code list"; exit 2; }
fi
if [ -n "${HT_RESUME_FROM:-}" ] && [ "$HT_TREE" != "$(cat $RUN/TREE_ht.txt)" ]; then   # declared, audited resume on a new tree
  $PY -B $K/ht_resume.py audit --run $RUN || { echo "== STOP: resume audit refused (RUN/checks/resume_*.json)"; exit 2; }
fi
[ "$HT_TREE" = "$(cat $RUN/TREE_ht.txt)" ] || { echo "== STOP: tree $HT_TREE != TREE_ht.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_ht.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# ---- end of pa_job's environment block
unset HT_TRACE_IMPORTS HT_POOL_POLL_S
echo "ht tree $HT_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $TAG S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} HT_ORDER=${HT_ORDER:-unset} HT_RESUME_FROM=${HT_RESUME_FROM:-unset} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
( cd $S5_EXPERIMENTS && sha256sum $(grep -v "^#" $K/ht_overlay_files.txt) ) > $RUN/OVERLAY_SHA256_ht_${SLURM_JOB_ID:-x}.txt || { echo "== STOP: overlay code list ($S5_EXPERIMENTS)"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAK/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
# ---- the two stage-1c checkpoints (big1/train_1c_1, sha256 = SHA256_outputs.txt of job 31988172)
[ -f $RUN/ckpt/LPC_s0_params_final.pkl ] || cp $S/big1/train_1c_1/train/LPC_s0/params_final.pkl $RUN/ckpt/LPC_s0_params_final.pkl
[ -f $RUN/ckpt/LPW_s2_params_final.pkl ] || cp $S/big1/train_1c_1/train/LPW_s2/params_final.pkl $RUN/ckpt/LPW_s2_params_final.pkl
echo "c883e01a0a11d0e6b436a0ba351837ed62ccac7b27e9e16e9fa608e5e506b018  $RUN/ckpt/LPC_s0_params_final.pkl
5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b  $RUN/ckpt/LPW_s2_params_final.pkl" | sha256sum -c || { echo "== STOP: checkpoint sha"; exit 2; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/ht_pool.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH="$! ${H1D:-}"; wait $!; local rc=$?; CH="${H1D:-}"
  echo "== $n rc $rc $(date)"; return $rc
}
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# ---- stage (CPU)
if ! ok stage_$TAG; then
  JAX_PLATFORMS=cpu step stage_$TAG $PY -B $J stage --run $RUN --job $HTJ $SMF || { echo "== STOP: stage refused"; kill $MONP; exit 2; }
fi
# ---- the 1-D runner on the CPU cores (job 1 only; another agent's command line in HT1D_CMD)
H1D=""
if [ "$HTJ" = 1 ] && [ "$SM" != 1 ]; then
  if [ -f $RUN/done/ht1d.json ] && grep -q '"rc": 0' $RUN/done/ht1d.json; then
    echo "== 1-D runner already done"
  elif [ -z "${HT1D_CMD:-}" ]; then
    echo "{\"skipped\": true, \"why\": \"HT1D_CMD empty\", \"job\": \"${SLURM_JOB_ID:-x}\", \"seg\": \"${SLURM_RESTART_COUNT:-0}\", \"utc\": \"$(date -u +%FT%TZ)\"}" >> $RUN/log/ht1d_skipped.jsonl
    echo "== 1-D runner: HT1D_CMD empty, skipped (recorded in log/ht1d_skipped.jsonl)"
  else
    echo "$HT1D_CMD" >> $RUN/log/ht1d_cmd.txt
    ( env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= bash -c "$HT1D_CMD" >> $RUN/log/ht1d.log 2>&1; rc=$?
      echo "{\"rc\": $rc, \"job\": \"${SLURM_JOB_ID:-x}\", \"utc\": \"$(date -u +%FT%TZ)\"}" > $RUN/done/ht1d.json ) &
    H1D=$!
    CH="$H1D"
    echo "== 1-D runner launched (pid $H1D) $(date)"
  fi
fi
# ---- price per fire in f, per case, at job start (net-price-measured rule; ht_run ftime: f and both fires alone)
for c in $($PY -B -c "import sys; sys.path.insert(0, '$K'); import ht_pool as H; print(' '.join(H.job_case_ids($HTJ, '$SM' == '1')))"); do
  [ -f $RUN/timing/ht_price_$c.json ] && continue
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 step ftime_$TAG $PY -B $K/ht_run.py ftime --ckpt-dir $RUN/ckpt --run $RUN/arm_HERM --case $c --out $RUN/timing || echo "== ftime $c failed (recorded in log/ftime_$TAG.log)"
done
# ---- the work queue (GPU)
if ! ok pool_$TAG; then
  step pool_$TAG $PY -B $J pool --run $RUN --job $HTJ $SMF --ckpt-dir $RUN/ckpt; rc=$?
  [ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
  [ $rc = 0 ] || echo "== pool rc $rc (failed tasks recorded; see done/phase_pool_$TAG.json)"
fi
# ---- the 1-D runner: the job ends after it (its own markers make it resumable on a requeue)
if [ -n "$H1D" ]; then echo "== waiting for the 1-D runner $(date)"; wait $H1D; echo "== 1-D runner done $(date)"; fi
# ---- errors (CPU) / smoke verdict
if [ "$SM" = 1 ]; then
  JAX_PLATFORMS=cpu step errors_$TAG $PY -B $J errors --run $RUN --job $HTJ --smoke
  JAX_PLATFORMS=cpu step report_$TAG $PY -B $K/ht_jobs_report.py --run $RUN --job $HTJ; rc=$?
  tail -40 $RUN/log/report_$TAG.log
else
  JAX_PLATFORMS=cpu step errors_$TAG $PY -B $J errors --run $RUN --job $HTJ --c0-run $C0RUN; rc=0
fi
kill $MONP 2>/dev/null
echo "== ht job $HTJ END rc $rc $(date)"
exit $rc

#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# hm_c0.slurm -- locked HERMES on 2-D C0 beside the HERM C0 campaign (hm_c0_run.py header).  Partition / GPU / --time on
# the sbatch line.  Env (sbatch --export): RUN (new scratch folder), HM_TREE (this lab tree's commit) and S5_CODE_ROOT
# (its deployed root), HH_ROOT + HH_COMMIT (the pinned herm_hermes checkout), LAB_ROOT (the C0 campaign's tree, for the
# G1 identity's lab side and il2_env.sh), HM_ARMS (B, or A,B), NET_B [NET_A] (weights), SHA_B [SHA_A] (file sha256), HM_PHASES
# (gate | all).  Self-requeue: USR1 (600 s before the limit) or TERM -> children stop after their current step, the
# job requeues itself; the gate runs once (its gate.json is the marker), every task resumes from its 0.1 checkpoint.
set -u
echo "== hm START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0} phases ${HM_PHASES:-?}"
: "${RUN:?}" "${HM_TREE:?}" "${S5_CODE_ROOT:?}" "${HH_ROOT:?}" "${HH_COMMIT:?}" "${LAB_ROOT:?}" "${NET_B:?}" "${HM_ARMS:?}" "${HM_PHASES:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_c0_20261210
[ -n "${HM_SMOKE:-}" ] || unset HM_TEST_NSCALE HM_TEST_TEND HM_G1_NSCALE HM_G2_STEPS
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
mkdir -p $RUN/log $RUN/gate
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 400); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $HM_TREE" ] || { echo "== STOP: tree != HM_TREE"; exit 2; }
[ "$(cat $HH_ROOT/COMMIT.txt)" = "$HH_COMMIT" ] || { echo "== STOP: herm_hermes checkout != HH_COMMIT"; exit 2; }
if [ ! -f $RUN/PINS.txt ]; then
  printf "HM_TREE %s\nHH_COMMIT %s\nLAB_ROOT %s\nHM_ARMS %s\nNET_B %s %s\nNET_A %s\n" $HM_TREE $HH_COMMIT $LAB_ROOT \
    $HM_ARMS $NET_B "$(sha256sum $NET_B | cut -c1-64)" "${NET_A:-none}" > $RUN/PINS.txt
fi
grep -q "^HM_TREE $HM_TREE$" $RUN/PINS.txt && grep -q "^HH_COMMIT $HH_COMMIT$" $RUN/PINS.txt || { echo "== STOP: RUN pinned to other code"; exit 2; }
R2=$LAB_ROOT/experiments/S5_3d/nn2_inloop1/round2
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export HH_ROOT HH_COMMIT HM_TREE PYTHONPATH=$HH_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
echo "hm tree $HM_TREE hh $HH_COMMIT job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} phases $HM_PHASES $(date)" >> $RUN/log/provenance.txt
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/hm_c0_run.py
NETS="--net-b $NET_B"; [ -n "${SHA_B:-}" ] && NETS="$NETS --sha-b $SHA_B"
[ -n "${NET_A:-}" ] && NETS="$NETS --net-a $NET_A"; [ -n "${SHA_A:-}" ] && NETS="$NETS --sha-a $SHA_A"
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
gok() { [ -f $RUN/gate/gate.json ] && grep -q '"ok": true' <(tail -3 $RUN/gate/gate.json); }
if ! gok; then
  step gate $PY -B $J gate --out $RUN --arms $HM_ARMS --lab $LAB_ROOT $NETS
  gok || { echo "== STOP: gate failed ($RUN/gate/gate.json)"; kill $MONP; exit 3; }
fi
# PARKED (HM_EXACT_RESUME=1 only): the in-job exact-resume test (5 + 2 steps vs 7, bitwise) once, before any real step
if [ "${HM_EXACT_RESUME:-0}" = 1 ] && ! grep -q '"ok": true' $RUN/gate/resumetest.json 2>/dev/null; then
  step resumetest $PY -B $J resumetest --out $RUN --arms $HM_ARMS $NETS
  grep -q '"ok": true' $RUN/gate/resumetest.json 2>/dev/null || { echo "== STOP: exact-resume test failed ($RUN/gate/resumetest.json)"; kill $MONP; exit 3; }
fi
if [ "$HM_PHASES" = gate ]; then kill $MONP; echo "== hm END (gate only) $(date)"; exit 0; fi
step pool $PY -B $J pool --out $RUN --arms $HM_ARMS $NETS; rc=$?
[ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
[ $rc = 6 ] && { echo "== STOP: exact resume not bitwise (resume_fail.json); no requeue"; kill $MONP; exit 3; }
JAX_PLATFORMS=cpu step post $PY -B $J post --out $RUN --arms $HM_ARMS --herm ${HERM_RUN:-/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/campaign_2d_2}
kill $MONP 2>/dev/null
echo "== hm END rc_pool $rc $(date)"

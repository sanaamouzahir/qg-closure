#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# hm_kh2d_all.slurm -- the "HERMES 2-D test" all-cases job (hm_kh2d_all.py header): HERMES-noexit, HERM-noexit, then
# HERMES-locked on C1 r0-r3 and C2 C3 C4 C5 V1 r0-r2, to t 4.  Partition / GPU / -c / --mem / --time on the sbatch line.
# Env (sbatch --export): RUN, HM_TREE + S5_CODE_ROOT, HH_ROOT + HH_COMMIT, LAB_ROOT (G1 lab side + il2_env.sh), NET + NET_SHA.
# Self-requeue on USR1 (600 s before the limit) or TERM; gate / G10 run once (their json files are the markers); every
# task resumes exactly from its latest checkpoint.  The job exits non-zero when a task is unfinished.
# [nowd] hm_*_nowd.slurm = the slurm above + watchdog OFF + no core files (incident 20 Dec 2026, 2nd occurrence of
# [nowd] 17 Nov: 12 workers rc -11 at the 600 s faulthandler all-thread dumps, ~4 GB core.<pid> each in /home).
# [nowd] Lines tagged [nowd] are the only difference (test_no_watchdog.py checks it; machine check in the preflight).
set -u
ulimit -c 0                                            # [nowd] no core files from any child
echo "== hm-all START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${HM_TREE:?}" "${S5_CODE_ROOT:?}" "${HH_ROOT:?}" "${HH_COMMIT:?}" "${LAB_ROOT:?}" "${NET:?}" "${NET_SHA:?}"
cd "$RUN" || { echo "== STOP: cd $RUN"; exit 2; }         # [nowd] working dir on scratch, never /home
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_c0_20261210
unset HM_TEST_NSCALE HM_TEST_TEND HM_G1_NSCALE HM_TASKS HM_G_STEPS HM_PRIO HM_SMOKE HM_CASE HM_ALL_CASE HM_PA_ROOT
unset HM_TEST_CKPT_DT HM_TEST_STOP_AT_K HM_TEST_STOP_CKPT_T HM_TEST_STOP_PAST HM_TEST_G10_DUMP HM_TEST_RESUME_OLD HM_T_END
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
[ "$(sha256sum $NET | cut -c1-64)" = "$NET_SHA" ] || { echo "== STOP: network sha"; exit 2; }
if [ ! -f $RUN/PINS.txt ]; then
  printf "HM_TREE %s\nHH_COMMIT %s\nLAB_ROOT %s\nNET %s %s\nDRIVER hm_kh2d_all\n" $HM_TREE $HH_COMMIT $LAB_ROOT $NET $NET_SHA > $RUN/PINS.txt
fi
grep -q "^HM_TREE $HM_TREE$" $RUN/PINS.txt && grep -q "^HH_COMMIT $HH_COMMIT$" $RUN/PINS.txt \
  && grep -q "^DRIVER hm_kh2d_all$" $RUN/PINS.txt || { echo "== STOP: RUN pinned to other code"; exit 2; }
R2=$LAB_ROOT/experiments/S5_3d/nn2_inloop1/round2
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident) # [nowd]
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_cpu_multi_thread_eigen=false"
export HH_ROOT HH_COMMIT HM_TREE PYTHONPATH=$HH_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
echo "hm-all tree $HM_TREE hh $HH_COMMIT job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $RUN/log/provenance.txt
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
J=$K/hm_kh2d_all.py
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
# machine checks first (CPU, seconds): L032 gate lint on the new module + the all-cases contract, both negative fixtures
JAX_PLATFORMS=cpu step nowd $PY -B $K/test_no_watchdog.py --runtime || { echo "== STOP: test_no_watchdog failed (watchdog env / core limit / cwd)"; kill $MONP; exit 3; }  # [nowd]
JAX_PLATFORMS=cpu step gatelint $PY -B $K/test_kh2d_all_gates.py || { echo "== STOP: test_kh2d_all_gates failed"; kill $MONP; exit 3; }
JAX_PLATFORMS=cpu step unittest $PY -B $K/test_kh2d_all_unit.py || { echo "== STOP: test_kh2d_all_unit failed"; kill $MONP; exit 3; }
JAX_PLATFORMS=cpu step g10fresh $PY -B $K/test_kh2d_g10_fresh.py || { echo "== STOP: test_kh2d_g10_fresh failed"; kill $MONP; exit 3; }
JAX_PLATFORMS=cpu step oneproc $PY -B $K/test_kh2d_all_oneproc.py || { echo "== STOP: test_kh2d_all_oneproc failed"; kill $MONP; exit 3; }
gok() { [ -f $RUN/gate/gate.json ] && grep -q '"ok": true' <(tail -3 $RUN/gate/gate.json); }
if ! gok; then
  step gate $PY -B $J gate --out $RUN --lab $LAB_ROOT --net $NET --sha $NET_SHA
  gok || { echo "== STOP: gate failed ($RUN/gate/gate.json)"; kill $MONP; exit 3; }
fi
g10ok() { [ -f $RUN/gate/g10_v2.json ] && $PY -c "import json,sys; g=json.load(open(sys.argv[1])); sys.exit(0 if g.get('ok') is True and g.get('lab_tree') == sys.argv[2] else 1)" $RUN/gate/g10_v2.json $HM_TREE; }
if ! g10ok; then
  # a G10 rerun (new tree) starts from an EMPTY working dir: finished cells of an earlier run (end.json) would return
  # at once and fail (18 Dec, 33614009).  Move (never delete) the old dir and json aside.
  TS=$(date +%Y%m%d_%H%M%S)
  [ -e $RUN/gate10_v2 ] && mv $RUN/gate10_v2 $RUN/gate10_v2_prev_$TS && echo "== G10 dir moved to gate10_v2_prev_$TS"
  [ -f $RUN/gate/g10_v2.json ] && cp -p $RUN/gate/g10_v2.json $RUN/gate/g10_v2_prev_$TS.json
  step gate10 $PY -B $J gate10 --out $RUN --net $NET
  g10ok || { echo "== STOP: G10 exact resume failed ($RUN/gate/g10_v2.json)"; kill $MONP; exit 3; }
fi
step pool $PY -B $J pool --out $RUN --net $NET; rc=$?
[ $rc = 3 ] && { echo "== STOP: checkpoint footprint check ($RUN/log/ckpt_footprint.json)"; kill $MONP; exit 3; }
[ $rc = 75 ] && stop_requeue "the pool stopped on TERM"
JAX_PLATFORMS=cpu step post $PY -B $J post --out $RUN; prc=$?
kill $MONP 2>/dev/null
echo "== hm-all END rc_pool $rc rc_post $prc $(date)"
exit $rc

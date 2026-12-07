#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# rc_job.slurm -- ONE grid stage (RC_GRID = 64 | 128 | 256; 512 is built but on hold, TO_LANE_2D_003) of the radiative-
# conduction slab sweep (rc_job.py): K = lambda T^3 / rho, lambda 0.01 .. 0.05.  ONE L40S on mit_preemptable (outside the
# mit_normal cap, TO_LANE_013 section 4), packed processes (rc_pool: per-kind caps 1.8 x the smoke peaks, <= 0.9 card,
# <= 9 processes).  Resumable: phases by $RUN/done/phase_<p>.json, tasks by the pool's markers, the spin-up / reference
# legs by rc_ckpt checkpoints; HERM / cmp20 runs restart from step 0 (TO_LANE_2D_004).  USR1 / TERM (preemption) ->
# children stopped, the job requeues itself.  No afterok chains.
#   gate (rc_valid) -> stage -> build -> expected -> plan -> smoke [RC_SMOKE_ONLY=1 stops here] -> vtable -> runs ->
#   cmptable -> price -> ratelog -> deliver
# Exit codes: 2 refused / T^3 stop, 3 GPU / smoke, 4 build, 5 rc_valid, 6 rc_expected crashed (no verdict).
# RCD, not D: il2_env.sh -> il_env.sh sets D=$S5_CODE_ROOT (job 31093418 died on it, 30 Nov).
# Env (sbatch --export): RUN (a NEW scratch folder per grid; a smoke-only RUN is continued by the full job), S5_CODE_ROOT
# (the deployed tree), RC_TREE (its full commit), RC_GRID, RC_CONFIG_SHA256 (sha256 of rc_config.json).
# Optional: RC_SMOKE_ONLY=1; RC_LAM_SUBSET=lam,..; RC_P_SOURCE=<the 128 RUN ref_out> (256 / 512: p without leg C).
set -u
echo "== rc_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} grid ${RC_GRID:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${RC_TREE:?}" "${RC_GRID:?}" "${RC_CONFIG_SHA256:?}"
RCD=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d_radcond_20261130
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export RC_TREE RC_GRID LK_TREE=$RC_TREE
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/report
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
case "$RC_GRID" in
  64|128|256) ;;
  512) [ "${RC_GO_512:-}" = "sanaa" ] || { echo "== STOP: 512 on hold (TO_LANE_2D_003)"; exit 2; } ;;
  *) echo "== STOP: RC_GRID $RC_GRID"; exit 2 ;;
esac
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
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
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $RC_TREE" ] || { echo "== STOP: tree != RC_TREE"; exit 2; }
[ "$(sha256sum $RCD/rc_config.json | cut -c1-64)" = "$RC_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
if [ ! -f $RUN/TREE_rc.txt ]; then
  echo "$RC_TREE" > $RUN/TREE_rc.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $RCD/rc_code_files.txt) ) > $RUN/CODE_SHA256_rc.txt || { echo "== STOP: code list"; exit 2; }
fi
# rc fix5 ruling 4 (Sanaa 3 Dec): a RUN continues on a NEW tree only when both trees are named (RC_CONTINUE_FROM = the
# RUN's TREE_rc.txt, RC_CONTINUE_TO = RC_TREE); rc_resume.py audits the changed files against its declared set, records
# both trees (checks/tree_continue_<old8>_<new8>.json, TREES_rc.txt), renames the old pins (*.<old8>) and writes new ones
if [ "$RC_TREE" != "$(cat $RUN/TREE_rc.txt)" ] && [ -n "${RC_CONTINUE_FROM:-}${RC_CONTINUE_TO:-}" ]; then
  [ "${RC_CONTINUE_TO:-}" = "$RC_TREE" ] || { echo "== STOP: RC_CONTINUE_TO '${RC_CONTINUE_TO:-}' != RC_TREE $RC_TREE"; exit 2; }
  $PY -I -B $RCD/rc_resume.py --run $RUN --root $S5_CODE_ROOT --old "${RC_CONTINUE_FROM:-}" --new "$RC_TREE" \
    || { echo "== STOP: tree continue refused ($RUN/checks/tree_continue_*.json)"; exit 2; }
  echo "rc_job tree continue ${RC_CONTINUE_FROM:-} -> $RC_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $RUN/log/provenance.txt
fi
[ "$RC_TREE" = "$(cat $RUN/TREE_rc.txt)" ] || { echo "== STOP: tree $RC_TREE != TREE_rc.txt (a RUN is never continued on another tree without RC_CONTINUE_FROM / RC_CONTINUE_TO)"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_rc.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset IL_FAULT_LOG IL_FAULT_EVERY
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export S5_SOLVE_TOL=1e-12
echo "rc_job grid $RC_GRID smoke-only ${RC_SMOKE_ONLY:-0} lam subset ${RC_LAM_SUBSET:-all} tree $RC_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $RUN/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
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
A="--grid $RC_GRID --out $RUN"
J=$RCD/rc_job.py
if ! ok gate;     then step gate $PY -B $J gate $A || stop "rc_valid failed ($RUN/checks/gate.json)" 5; fi
if ! ok stage;    then JAX_PLATFORMS=cpu step stage $PY -B $J stage $A || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok build;    then step build $PY -B $J build $A || stop "a case build FAILED ($RUN/done/build.json)" 4; fi
# expected: rc_job exit 2 = a T^3 stop verdict (confirmed in the record), anything else non-zero = a CRASH, no verdict
# (FROM_LANE_2D_014: job 31120412 printed "a T^3 check stopped the stage" for a crashed child)
if ! ok expected; then step expected $PY -B $J expected $A; erc=$?
  case $erc in
    0) ;;
    2) grep -q '"verdict": "stop"' $RUN/checks/expected_check.json 2>/dev/null &&
         stop "a T^3 check stopped the stage ($RUN/checks/expected_check.json)" 2
       stop "expected phase rc 2 but no T^3 stop verdict in $RUN/checks/expected_check.json (refused? see $RUN/log/expected.log)" 6 ;;
    *) stop "rc_expected CRASHED (expected phase rc $erc): no T^3 verdict; $RUN/log/rc_expected_<case>.log, $RUN/checks/expected_check.json" 6 ;;
  esac
fi
if ! ok plan;     then JAX_PLATFORMS=cpu step plan $PY -B $J plan $A || stop "plan" 2; fi
if ! ok smoke;    then step smoke $PY -B $J smoke $A || stop "smoke failed ($RUN/done/smoke.json): no runs" 3; fi
if [ "${RC_SMOKE_ONLY:-0}" = 1 ]; then kill $MONP 2>/dev/null; echo "== SMOKE-ONLY: stopped after the smoke $(date)"; exit 0; fi
if ! ok vtable;   then step vtable $PY -B $J vtable $A || echo "== vtable: a table FAILED"; fi
if ! ok runs;     then step runs $PY -B $J runs $A || echo "== runs: pool rc != 0 (failed tasks recorded)"; fi
if ! ok cmptable; then step cmptable $PY -B $J cmptable $A || echo "== cmptable FAILED"; fi
if ! ok price;    then JAX_PLATFORMS=cpu step price $PY -B $J price $A || echo "== price FAILED ($RUN/price_hl)"; fi
if ! ok ratelog;  then JAX_PLATFORMS=cpu step ratelog $PY -B $J ratelog $A || echo "== ratelog FAILED"; fi
if ! ok deliver;  then JAX_PLATFORMS=cpu step deliver $PY -B $J deliver $A || echo "== deliver: a check FAILED"; fi
kill $MONP 2>/dev/null
echo "== rc_job END $(date): grid $RC_GRID deliverable $RUN/deliver/"

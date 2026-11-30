#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J hn_j23
#SBATCH --open-mode=append
# hn_j23.slurm -- HERMES night J2 + J3 packed (spec v4.1 sections 4-5): hn_inloop.py all: smoke (7 three-step runs incl.
# the identities I1 == HERM and K1 (shadow u* + recorder) == HERM bit for bit; any failure stops, exit 5) -> the runs
# packed by cs.run_dag (<= 9 processes, caps from the smoke peak) -> priced (V2, case tables read in place) -> tables.
# Resumable; USR1 600 s before the limit -> requeue.  Needs $NIGHT/lin/DONE.  Writes only $NIGHT/j2 (or $NIGHT/j3 with HN_ONLY=j3).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, optional HN_ONLY (j2 | j3).
set -u
echo "== hn_j23 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
H=$NIGHT/${HN_ONLY:-j2}; [ "${HN_ONLY:-j2}" = j3 ] || H=$NIGHT/j2
if [ -n "${HN_SUB:-}" ]; then H=$NIGHT/$HN_SUB; export HN_SUB; fi   # resubmit into a fresh folder (hn_inloop reads HN_SUB)
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
mkdir -p $H/log
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/eqerr_20261122/eq_passes.py \
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_job10.py \
    experiments/S5_3d/hermlocked/hl_driver.py > $H/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  mkdir -p $H/done
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_hn_inloop.py ) > $H/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/hn_inloop.py all --night $NIGHT ${HN_ONLY:+--only $HN_ONLY} >> $H/log/hn_inloop.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/hn_inloop.log
echo "== hn_j23 rc $rc $(date)"
exit $rc

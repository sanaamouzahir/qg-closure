#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sc
#SBATCH --open-mode=append
# j4_sc.slurm -- S-cheap (TO_LANE_023 section 3) = j4_sc.py all: the cheap stencil A-L1 (offsets 0, +-1) in the solver;
# plain priced runs, no recorder, no field stored.  Smoke stage first (three-step runs of every run class; the new
# stencil path loaded with the ladder's own W (fit a, 19 offsets) == hn_inloop's LIN ONE 0.5 bit for bit, and the same
# at gate 0.4; any failure stops, exit 5), then the stencil maps and N2 timed alone on the card (the price of a fire),
# then 121 runs packed on the card by cs.run_dag (<= 9 processes): C1 A-L1 ALT 0.5, C2 A-L1 ALT 0.4, C3 A-L1 ONE 0.4,
# C4 A-L1 ALT 0.5 with the exit rule OFF (cap 60), each on the ladder's 28 rungs; C5 (control) LIN5 ALT 0.5 on the
# nine rungs of S-X4; then table A next to the ladder's HERM, Anderson, LIN ONE 0.4, LIN ALT 0.5 and S-quick's LIN ALT
# 0.4.  Exit rule ON except C4; no solver file is edited.  Modelled on j4_sq.slurm.  Resumable (done/*.rc per run);
# USR1 600 s before the limit -> requeue.  No dependency on any other job.
# Reads in place (never written): $NIGHT/lin, $NIGHT/${CF_SUB:-j4a/cf}/W/A-L1.npz and LIN5.npz (J4a's fits; sha256 in
# done/sc_stencils.json), $NIGHT/${J2_SUB:-j2r2} (the ladder's priced records), $NIGHT/${SQ_REF:-sq}/report (S-quick's
# table), the staged pricing tables.  Writes only $NIGHT/${SC_SUB:-sc}.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (the smoke stage and the timing only, results in
# $NIGHT/sc_smoke/smoke/results, exit), SC_SUB, J2_SUB, SQ_REF, CF_SUB.
set -u
echo "== j4_sc START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${SC_SUB:-sc${SMOKE:+_smoke}}
CF=$NIGHT/${CF_SUB:-j4a/cf}
H=$NIGHT/$SUB
export HN_SUB=$SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
mkdir -p $H/log $H/done
[ -e $H/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
[ -d $NIGHT/${J2_SUB:-j2r2}/runs ] || { echo "== STOP: J2 runs missing ($NIGHT/${J2_SUB:-j2r2}/runs)"; exit 2; }
for f in A-L1 LIN5; do [ -f $CF/W/$f.npz ] || { echo "== STOP: J4a's stencil $CF/W/$f.npz missing"; exit 2; }; done
[ -f $NIGHT/${SQ_REF:-sq}/report/sq_table_A.csv ] || echo "== NOTE: S-quick's table (${SQ_REF:-sq}/report/sq_table_A.csv) is missing: its reference rows will say so"
sha256sum $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz | tee $H/log/STENCIL_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/eqerr_20261122/eq_passes.py \
    experiments/S5_3d/v2_trainer_20261122/v2_rec.py experiments/S5_3d/v2_trainer_20261122/v2_stageb.py \
    experiments/S5_3d/v2_trainer_20261122/v2_ops3d.py experiments/S5_3d/v2_trainer_20261122/v2_unroll.py \
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_job10.py \
    experiments/S5_3d/hermlocked/hl_driver.py > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $TN/test_hn_inloop.py && $PY -B $T/test_j4_sx.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
timeout -k 15 600 $PY -B $T/j4_prof.py --out $H/done/prof_card.json >> $H/log/j4_prof.log 2>&1 || echo "== NOTE: card profile (j4_prof.py, TO_LANE_024 section 3) failed or timed out: ignored"
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_sc.py all --night $NIGHT --sub $SUB --j2 ${J2_SUB:-j2r2} --sq ${SQ_REF:-sq} --cf $CF \
    --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_sc.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_sc.log
echo "== j4_sc rc $rc $(date)"
exit $rc

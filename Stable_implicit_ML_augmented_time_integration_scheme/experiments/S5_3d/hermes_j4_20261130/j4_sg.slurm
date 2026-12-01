#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sg
#SBATCH --open-mode=append
# j4_sg.slurm -- S-gate (TO_LANE_042 section 3) = j4_sc.py all --job sgate: the cheap stencil A-L1 (J4a's fit, sha256
# 084780b8...) in the solver under ALT at two lower gates.  A copy of j4_sc.slurm (S-cheap), adapted; same run path.
# Smoke stage first (three-step runs on TGVk0p2_64 N 156: the new stencil path loaded with the ladder's own W (fit a,
# 19 offsets) == hn_inloop's LIN ONE 0.5 bit for bit, and the same at gate 0.4, as in S-cheap; one run of G1 and one
# of G2; any failure stops, exit 5), then the stencil maps and N2 timed alone on the card (the price of a fire), then
# 56 runs packed on the card by cs.run_dag (<= 9 processes): G1 A-L1 ALT 0.3, G2 A-L1 ALT 0.2, each on the ladder's 28
# rungs, exit rule ON on every run; then S-cheap's table A per rung (the ladder's HERM, Anderson, LIN ONE 0.4, LIN ALT
# 0.5; C1 (0.5) and C2 (0.4) READ from S-cheap's own table; G1, G2) and the attempts / rejections by number of fires
# for C1, C2, G1, G2 from each run's passes.csv.  No solver file is edited.  Resumable (done/*.rc per run); USR1 600 s
# before the limit -> requeue.  No dependency on any other job (S-cheap's results must already be there).
# Reads in place (never written): $NIGHT/lin, $NIGHT/${CF_SUB:-j4a/cf}/W/A-L1.npz and LIN5.npz (J4a's fits; sha256 in
# done/sc_stencils.json; LIN5 is only timed and recorded, no run uses it), $NIGHT/${J2_SUB:-j2r2} (the ladder's priced
# records), $NIGHT/${SC_REF:-sc}/report/sc_table_A.csv and $NIGHT/${SC_REF:-sc}/runs (S-cheap's table and passes.csv),
# the staged pricing tables.  Writes only $NIGHT/${SG_SUB:-sg}.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (the smoke stage and the timing only, results in
# $NIGHT/sg_smoke/smoke/results, exit), SG_SUB, SC_REF, J2_SUB, CF_SUB.
set -u
echo "== j4_sg START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${SG_SUB:-sg${SMOKE:+_smoke}}
SCHEAP=$NIGHT/${SC_REF:-sc}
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
[ -f $SCHEAP/report/sc_table_A.csv ] || { echo "== STOP: S-cheap's table missing ($SCHEAP/report/sc_table_A.csv)"; exit 2; }
[ -d $SCHEAP/runs ] || { echo "== STOP: S-cheap's runs missing ($SCHEAP/runs)"; exit 2; }
[ "$SCHEAP" != "$H" ] || { echo "== STOP: SG_SUB equals SC_REF ($H): S-cheap's folder is read only"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
sha256sum $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz $SCHEAP/report/sc_table_A.csv | tee $H/log/STENCIL_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_sc.py all --job sgate --night $NIGHT --sub $SUB --sc ${SC_REF:-sc} --j2 ${J2_SUB:-j2r2} --cf $CF \
    --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_sg.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_sg.log
echo "== j4_sg rc $rc $(date)"
exit $rc

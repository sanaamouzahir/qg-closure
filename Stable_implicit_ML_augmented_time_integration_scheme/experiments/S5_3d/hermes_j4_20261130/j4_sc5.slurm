#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sc5
#SBATCH --open-mode=append
# j4_sc5.slurm -- S-c5 (TO_LANE_044 section 3) = j4_sc5.py all: the C-5 form of the cheap stencil in the solver.  A copy
# of j4_sg.slurm (S-gate), adapted; same run path (hn_inloop.run_one through S-cheap's functions).
#   K1  C-5  ALT  gate 0.4  (CF2's C-5.npz, sha256 70fe1fe3...: S-norm scaling, L_log, three weight sets by CFL tercile)
#   K2  C-3  ALT  gate 0.4  (CF2's C-3.npz, sha256 b3d4e58a...: the same without the terciles)
# each on the ladder's 28 rungs, exit rule ON on every run: 56 runs.
# Order: guards; gating check 1 on 18 stored records (CPU subprocess: the child's map == j4_cf.apply_direct to 1e-12,
# C-5 and C-3; a failure stops, exit 5, no run); smoke (three-step runs: S-cheap's two identity pairs unchanged, then
# K1 and K2 on TGVk0p2_64 N 156 and K1 on KHr_64 N 271 with --check-fires; gating check 2: the tercile picked at every
# K1 smoke fire == the tercile of the stored records of that rung; any failure stops, exit 5); the K1 / K2 fire calls,
# A-L1 and N2 timed alone on the card (the price of a fire); the price check; then the 56 runs packed on the card by
# cs.run_dag (<= 9 processes); then S-gate's two tables with K1, K2 beside C2 (READ from S-cheap's table) and G1, G2
# (READ from S-gate's table when $NIGHT/sg/done/DONE exists), and the fires per tercile of every K1 run.
# No solver file is edited.  Resumable (done/*.rc per run); USR1 600 s before the limit -> requeue.  No dependency on
# any other job (S-cheap's results must already be there; S-gate's are read only if it is done).
# Reads in place (never written): $NIGHT/${CF2_SUB:-af/cf2} (W/C-5.npz, W/C-3.npz, fit_info.json,
# report/cf2_info.json and the record sources it names), $NIGHT/j4a/cf/W/A-L1.npz (timed as the reference),
# $NIGHT/lin, $NIGHT/${J2_SUB:-j2r2} (the ladder), $NIGHT/${SC_REF:-sc} (S-cheap's table and passes.csv),
# $NIGHT/${SG_REF:-sg} (S-gate's), the staged pricing tables.  Writes only $NIGHT/${SC5_SUB:-sc5}.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (check 1, the smoke stage, the timing and the price check
# only, results in $NIGHT/sc5_smoke/smoke/results, exit), SC5_SUB, SC_REF, SG_REF, J2_SUB, CF2_SUB.
set -u
echo "== j4_sc5 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${SC5_SUB:-sc5${SMOKE:+_smoke}}
SCHEAP=$NIGHT/${SC_REF:-sc}
SGATE=$NIGHT/${SG_REF:-sg}
CF2=$NIGHT/${CF2_SUB:-af/cf2}
CF=$NIGHT/j4a/cf
H=$NIGHT/$SUB
export HN_SUB=$SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$SCHEAP" "$SGATE" "$CF2" "$CF" "$NIGHT/${J2_SUB:-j2r2}" "$NIGHT/lin" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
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
[ -f $NIGHT/lin/lin_W.npz ] || { echo "== STOP: the ladder's lin_W.npz missing ($NIGHT/lin/lin_W.npz)"; exit 2; }
[ -d $NIGHT/${J2_SUB:-j2r2}/runs ] || { echo "== STOP: J2 runs missing ($NIGHT/${J2_SUB:-j2r2}/runs)"; exit 2; }
for f in C-5 C-3; do [ -f $CF2/W/$f.npz ] || { echo "== STOP: CF2's stencil $CF2/W/$f.npz missing"; exit 2; }; done
[ -f $CF2/fit_info.json ] || { echo "== STOP: CF2's fit_info.json missing ($CF2/fit_info.json)"; exit 2; }
[ -f $CF2/report/cf2_info.json ] || { echo "== STOP: CF2's record of its sources missing ($CF2/report/cf2_info.json)"; exit 2; }
[ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 (the timing reference) missing ($CF/W/A-L1.npz)"; exit 2; }
[ -f $SCHEAP/report/sc_table_A.csv ] || { echo "== STOP: S-cheap's table missing ($SCHEAP/report/sc_table_A.csv)"; exit 2; }
[ -d $SCHEAP/runs ] || { echo "== STOP: S-cheap's runs missing ($SCHEAP/runs)"; exit 2; }
sha256sum $CF2/W/C-5.npz | grep -q ^70fe1fe3 || { echo "== STOP: $CF2/W/C-5.npz is not CF2's C-5 (sha256 70fe1fe3...)"; exit 2; }
sha256sum $CF2/W/C-3.npz | grep -q ^b3d4e58a || { echo "== STOP: $CF2/W/C-3.npz is not CF2's C-3 (sha256 b3d4e58a...)"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
SGT=""; [ -e $SGATE/done/DONE ] && [ -f $SGATE/report/sg_table_A.csv ] && SGT=$SGATE/report/sg_table_A.csv
[ -n "$SGT" ] && echo "== S-gate is done: G1, G2 are read from $SGT" || echo "== S-gate is not done ($SGATE/done/DONE): G1, G2 absent from the tables"
sha256sum $CF2/W/C-5.npz $CF2/W/C-3.npz $CF2/fit_info.json $CF2/report/cf2_info.json $CF/W/A-L1.npz $NIGHT/lin/lin_W.npz \
    $SCHEAP/report/sc_table_A.csv $SGT | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_sc5.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_sc5.py all --night $NIGHT --sub $SUB --sc ${SC_REF:-sc} --sg ${SG_REF:-sg} --j2 ${J2_SUB:-j2r2} --cf2 $CF2 --cf $CF \
    --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_sc5.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_sc5.log
echo "== j4_sc5 rc $rc $(date)"
exit $rc

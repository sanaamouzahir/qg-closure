#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sl
#SBATCH --open-mode=append
# j4_sl.slurm -- S-large (TO_LANE_047 section 4) = j4_sl.py all: HERMES at the steps above the ladder.  A copy of
# j4_sc5.slurm (S-c5), adapted; same run path (hn_inloop.run_one; S-cheap's and S-c5's children, unchanged).
#   HERM  plain HERM lock6        hn_inloop's own child, as the ladder j2r2 ran it
#   AA1   Anderson depth 1        hn_inloop's own child
#   C2    A-L1 ALT gate 0.4       S-cheap's child (J4a's A-L1.npz, sha256 084780b8...)
#   K1    C-5  ALT gate 0.4       S-c5's child (CF2's C-5.npz, sha256 70fe1fe3...: three weight sets by CFL tercile)
# each on 14 rungs (TGVk0p2_64, TGVk0p252_64: N 123, 130, 138; KHr_64, KHk0p0336_64: N 151, 160, 170, 181), exit rule
# ON on every run: 56 runs.
# Order: guards; the stored records of the K1 smoke rungs; smoke (three-step runs: S-cheap's two identity pairs
# unchanged, then HERM, AA1, C2, K1 on TGVk0p2_64 N 130 and K1 on KHr_64 N 160, K1 with --check-fires; S-c5's gating
# check 2 with the stored c42 range of each K1 smoke rung; any failure stops, exit 5); the two timings alone on the
# card (j4_sc.py time: A-L1 / N2 for C2; j4_sc5.py time: C-5 / N2 for K1); the price check; then the 56 runs packed on
# the card by cs.run_dag (<= 9 processes); then the tables (per rung; fire counts; fires per tercile; consistency).
# No solver file is edited.  Resumable (done/*.rc per run); USR1 600 s before the limit -> requeue.  No dependency on
# any other job.
# Reads in place (never written): $NIGHT/${CF2_SUB:-af/cf2} (W/C-5.npz, W/C-3.npz [not run: loaded by j4_sc5.py time], fit_info.json, report/cf2_info.json and the
# prep csvs of the record sources it names), $NIGHT/j4a/cf/W/A-L1.npz and W/LIN5.npz (LIN5: S-cheap's timing times
# it), $NIGHT/lin, the staged pricing tables, and (consistency, record only, optional) sweep10's
# price10_fallback_kbar/runs10_fallback_kbar.csv.  Writes only $NIGHT/${SL_SUB:-sl}.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (the smoke stage, the timings and the price check only,
# results in $NIGHT/sl_smoke/smoke/results, exit), SL_SUB, SC_REF, SC5_REF, J2_SUB, CF2_SUB.
set -u
echo "== j4_sl START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
SUB=${SL_SUB:-sl${SMOKE:+_smoke}}
SCHEAP=$NIGHT/${SC_REF:-sc}
SC5DIR=$NIGHT/${SC5_REF:-sc5}
SGATE=$NIGHT/sg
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
for f in "$SCHEAP" "$SC5DIR" "$SGATE" "$CF2" "$CF" "$NIGHT/${J2_SUB:-j2r2}" "$NIGHT/lin" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT"; do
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
[ -f $CF2/W/C-5.npz ] || { echo "== STOP: CF2's stencil $CF2/W/C-5.npz missing"; exit 2; }
[ -f $CF2/W/C-3.npz ] || { echo "== STOP: CF2's stencil $CF2/W/C-3.npz missing (S-c5's timing loads it)"; exit 2; }
[ -f $CF2/fit_info.json ] || { echo "== STOP: CF2's fit_info.json missing ($CF2/fit_info.json)"; exit 2; }
[ -f $CF2/report/cf2_info.json ] || { echo "== STOP: CF2's record of its sources missing ($CF2/report/cf2_info.json)"; exit 2; }
[ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 (the stencil of C2) missing ($CF/W/A-L1.npz)"; exit 2; }
[ -f $CF/W/LIN5.npz ] || { echo "== STOP: J4a's LIN5 (S-cheap's timing times it) missing ($CF/W/LIN5.npz)"; exit 2; }
sha256sum $CF2/W/C-5.npz | grep -q ^70fe1fe3 || { echo "== STOP: $CF2/W/C-5.npz is not CF2's C-5 (sha256 70fe1fe3...)"; exit 2; }
sha256sum $CF2/W/C-3.npz | grep -q ^b3d4e58a || { echo "== STOP: $CF2/W/C-3.npz is not CF2's C-3 (sha256 b3d4e58a...; S-c5's timing loads it)"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
SW10=/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10/price10_fallback_kbar/runs10_fallback_kbar.csv
SW10F=""; [ -f "$SW10" ] && SW10F=$SW10
[ -n "$SW10F" ] && echo "== sweep10's priced rows are read from $SW10F (consistency, record only)" || echo "== sweep10's priced rows are absent ($SW10): consistency 4a not available"
sha256sum $CF2/W/C-5.npz $CF2/W/C-3.npz $CF2/fit_info.json $CF2/report/cf2_info.json $CF/W/A-L1.npz $CF/W/LIN5.npz $NIGHT/lin/lin_W.npz \
    $SW10F | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_sc5.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_sl.py ) > $H/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_sl.py all --night $NIGHT --sub $SUB --sc ${SC_REF:-sc} --sc5 ${SC5_REF:-sc5} --j2 ${J2_SUB:-j2r2} --cf2 $CF2 --cf $CF \
    --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_sl.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_sl.log
echo "== j4_sl rc $rc $(date)"
exit $rc

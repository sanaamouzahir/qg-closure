#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sf
#SBATCH --open-mode=append
# j4_sf.slurm -- S-fit (TO_LANE_057 section 3, TO_LANE_058 sections 3-4) = j4_sf.py all.  A copy of j4_ss.slurm (S-stop),
# adapted; same run path (hn_inloop.run_one through S-cheap's / S-c5's children, unchanged, via j4_sf_entry.py).
# Order: guards (tree, the files read and their sha256, the references, the output folder); unit tests; then j4_sf.py:
#   1 fit (CPU): held-out guard + record counts (3,132 = 2,505 + 181 + 126 + 193 + 127), the reproduction of J4a's
#     A-L1 (<= 1e-12, gating), R-1 fitted -> $NIGHT/sfit/W/R-1.npz (the one weight file)
#   2 offline rho table (CPU, record only; r per field for A-L1, R-1, C-1, C-2, C-3, C-5)
#   3 check 1 (CPU, jax): the children's maps == j4_cf.apply_direct on 9 stored records (gating)
#   4 smoke (S-cheap's two identity pairs; R-1, C-1, C-2 three steps on KHr_64 N 203; F1T3 three steps on
#     KHk0p0336_64 N 192 with --check), timing, price of a fire
#   5 the 88 runs: R-1 on 28 rungs (present stop test) and on 28 rungs under S-stop's T3 (F1T3, TO_LANE_061);
#     C-1 and C-2 on the 14 Kelvin-Helmholtz rungs + TGVk0p252_64 N 156, 165; ALT, gate 0.4, exit rule ON
#   6 the tables (references read, never rerun: HERM, AA1 of j2r2; C2 of sc; K1, K2 of sc5; A3 of sstop)
# j4_sf.py refuses to run (exit 2) while an ORCD constant is still open (j4_sf.orcd_open()).
# No solver file is edited.  Resumable (done markers; cs.run_dag per run); USR1 600 s before the limit -> requeue.
# No dependency on any other job.  Reads in place (never written): $NIGHT/j4a/cf, $NIGHT/af/cf2 (W/C-1.npz, W/C-2.npz,
# W/C-3.npz, W/C-5.npz, fit_info.json, rec/, report/cf2_info.json and the record sources it names), $NIGHT/d1/prep,
# $NIGHT/d1/index/merged, $NIGHT/sx/sx3, $NIGHT/af/report/af_records.csv, $NIGHT/lin, $NIGHT/j2r2, $NIGHT/sc,
# $NIGHT/sc5, $NIGHT/sstop (report/ss_table.csv, runs/A3_*, done/DONE), the staged inputs.  Writes only $NIGHT/sfit: scalars, json and csv, plus W/R-1.npz.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (steps 1-4, exit).
set -u
echo "== j4_sf START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
H=$NIGHT/sfit
export HN_SUB=sfit
CF=$NIGHT/j4a/cf
CF2=$NIGHT/af/cf2
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$NIGHT" "$CF" "$CF2" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT/lin" "$NIGHT/d1" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sc5" \
         "$NIGHT/sx" "$NIGHT/sstop" "$NIGHT/sg" "$NIGHT/cap"; do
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
[ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 missing ($CF/W/A-L1.npz)"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
C1SHA=$(sed -n 's/^C1_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_sf_entry.py)
C2SHA=$(sed -n 's/^C2_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_sf_entry.py)
[ -n "$C1SHA" ] && [ -n "$C2SHA" ] || { echo "== STOP: C1_SHA / C2_SHA not pinned in j4_sf_entry.py (an ORCD constant is open)"; exit 2; }
echo "$C1SHA  $CF2/W/C-1.npz" | sha256sum -c --quiet || { echo "== STOP: $CF2/W/C-1.npz is not the pinned C-1"; exit 2; }
echo "$C2SHA  $CF2/W/C-2.npz" | sha256sum -c --quiet || { echo "== STOP: $CF2/W/C-2.npz is not the pinned C-2"; exit 2; }
for f in $CF2/W/C-3.npz $CF2/W/C-5.npz $CF2/report/cf2_info.json $CF/fit_info.json $NIGHT/d1/index/merged/record_index.csv \
         $NIGHT/sc/done/DONE $NIGHT/sc/report/sc_table_A.csv $NIGHT/sc5/report/sc5_table_A.csv \
         $NIGHT/sstop/done/DONE $NIGHT/sstop/report/ss_table.csv; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
for c in KHk0p048_64 TGVk0p4_64; do for it in first later; do
  [ -f $NIGHT/d1/prep/$it/$c/prep/$c.csv ] || { echo "== STOP: D1's $it records of $c missing ($NIGHT/d1/prep/$it/$c)"; exit 2; }
done; done
[ -d $NIGHT/j2r2/runs ] || { echo "== STOP: the ladder's runs missing ($NIGHT/j2r2/runs)"; exit 2; }
sha256sum $CF/W/A-L1.npz $CF2/W/C-1.npz $CF2/W/C-2.npz $CF2/W/C-3.npz $CF2/W/C-5.npz $NIGHT/lin/lin_W.npz \
    $NIGHT/d1/index/merged/record_index.csv $NIGHT/sc/report/sc_table_A.csv $NIGHT/sc5/report/sc5_table_A.csv \
    $NIGHT/sstop/report/ss_table.csv | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/hermes_d1_20261130/d1_score.py \
    experiments/S5_3d/eqerr_20261122/eq_passes.py integrators/scheme/hermlocked.py integrators/scheme/rhem3.py \
    experiments/S5_3d/hermlocked/hl_job10.py experiments/S5_3d/hermlocked/hl_driver.py \
    > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $TN/test_hn_inloop.py && $PY -B $T/test_j4_sx.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_sc5.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SF_CF2=$CF2 $PY -B $T/test_j4_sf.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_sf.py all --night $NIGHT --cf $CF --cf2 $CF2 --cpus ${SLURM_CPUS_PER_TASK:-16} --workers 14 \
    ${SMOKE:+--smoke-only} >> $H/log/j4_sf.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_sf.log
echo "== j4_sf rc $rc $(date)"
exit $rc

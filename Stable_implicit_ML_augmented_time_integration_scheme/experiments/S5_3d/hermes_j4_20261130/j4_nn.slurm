#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_nn
#SBATCH --open-mode=append
# j4_nn.slurm -- NN-OOL (Sanaa's direct order, 1 Dec 2026): a pointwise network in place of A-L1's linear map, on R-1's
# 3,132 records, OUT OF LOOP (no solver run) = j4_nn.py all.  Guards in j4_sf.slurm's style (tree, the files read and
# their sha256, the output folder, pool, L40S), then the unit tests, then j4_nn.py:
#   gate (a) j4_sf's held-out guard and the counts 3,132 = 2,505 + 181 + 126 + 193 + 127 (exit 5)
#   gate (b) the linear layer in closed form from the network's own cache on A-L1's records == J4a's A-L1 <= 1e-10 (exit 5)
#   gate (c) the full-field device path == j4_cf.apply_direct on 3 V + 3 H records <= 1e-12 (exit 5)
#   twelve trainings (network alone NP / LP, network + frozen R-1 NS / LS; NP, NS A-L1's least squares, LP, LS L_log
#   delta 0.02 as J4b; seeds 0, 1, 2; 20,000 steps each), checkpoint every
#   1,000 steps and on USR1 / TERM; then the offline table (A10 rows and per-field rows against A-L1 and against R-1).
# Disk: j4_nn.py computes the bytes it will write first and refuses above 10 GB (exit 2).  The feature cache (about
# 20 GB) is held in RAM and on the card only, never written.
# Reads in place (never written): $NIGHT/j4a/cf (W/A-L1.npz, fit_info.json, rec/A-L1.csv), $NIGHT/af/cf2/report/
# cf2_info.json and the record sources it names, $NIGHT/d1/prep, $NIGHT/d1/index/merged, $NIGHT/sfit (R-1.npz and
# offline/rec/R-1.csv, compared when present; record only).  Writes only $NIGHT/$NN_SUB (env, default nn_ool; one plain
# folder name, also read by j4_nn.py).  An existing non-empty output folder is refused unless it is this job's own
# (done/JOB_ID == SLURM_JOB_ID, i.e. a requeue): a stale folder is never reused (its unit_tests.ok would skip the tests).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE (NN_SUB optional).  No dependency on any other job.
set -u
echo "== j4_nn START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
NN_SUB=${NN_SUB:-nn_ool}
echo "$NN_SUB" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' || { echo "== STOP: NN_SUB=$NN_SUB is not one plain folder name"; exit 2; }
export NN_SUB
H=$NIGHT/$NN_SUB
CF=$NIGHT/j4a/cf
CF2=$NIGHT/af/cf2
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$NIGHT" "$CF" "$CF2" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT/lin" "$NIGHT/d1" "$NIGHT/d1/prep" "$NIGHT/sfit" "$NIGHT/j2r2" \
         "$NIGHT/sc" "$NIGHT/sc5" "$NIGHT/sx" "$NIGHT/sstop" "$NIGHT/sg" "$NIGHT/cap"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
# >>> fresh-output guard (test_j4_nn.py (7) runs this block)
if [ -e "$H" ] && [ -n "$(ls -A "$H" 2>/dev/null)" ]; then
  [ -f "$H/done/JOB_ID" ] && [ "$(cat "$H/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: the output folder $H exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $H/log $H/done
[ -f "$H/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$H/done/JOB_ID"
# <<< fresh-output guard
[ -e $H/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): checkpoint + requeue"; trap '' USR1 TERM
  if [ -n "$CH" ]; then kill -TERM $CH 2>/dev/null
    for i in $(seq 1 60); do kill -0 $CH 2>/dev/null || break; sleep 3; done; fi
  scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 missing ($CF/W/A-L1.npz)"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
for f in $CF/fit_info.json $CF/rec/A-L1.csv $CF2/report/cf2_info.json $NIGHT/d1/index/merged/record_index.csv; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
for c in KHk0p048_64 TGVk0p4_64; do for it in first later; do
  [ -f $NIGHT/d1/prep/$it/$c/prep/$c.csv ] || { echo "== STOP: D1's $it records of $c missing ($NIGHT/d1/prep/$it/$c)"; exit 2; }
done; done
sha256sum $CF/W/A-L1.npz $CF/fit_info.json $CF2/report/cf2_info.json $NIGHT/d1/index/merged/record_index.csv \
    | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/hermes_d1_20261130/d1_score.py \
    > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 $PY -B $T/test_j4_nn.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_nn.py all --night $NIGHT --cf $CF --cf2 $CF2 --workers 14 >> $H/log/j4_nn.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_nn.log
echo "== j4_nn rc $rc $(date)"
exit $rc

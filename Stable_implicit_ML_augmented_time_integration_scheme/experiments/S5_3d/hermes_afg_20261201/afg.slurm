#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J afg
#SBATCH --open-mode=append
# afg.slurm -- job AFG (TO_LANE_038): the states one and two passes AFTER A FIRE of a corrector, made from the stored
# steps of arm A (no march): plan + size rule (above 55 GB of arrays, or free - 55 GB below 50 GB: exit 7, no array and no
# plan written) -> smoke (one S-X3 rung of TGVk0p2_64 and one of KHr_64, checks a, b, c; a failure = exit 5) -> every
# other (case, rung), one process per case on the card (count by the memory rule of TO_LANE_016) -> report.
# ONE job, ONE L40S, 2 h.  Modelled on d1.slurm / t2_job.slurm (tree check, staged-inputs sha, trace_pool, unit tests,
# gpu / host monitor, USR1 600 s before the limit -> children stopped, the job requeues itself, until done/DONE).
# Resumes from $NIGHT/afg/done/gen/<case>_N<rung>.json; the memmaps are never recreated.  No dependency on any other job.
# Reads in place (never written): arm A data_r0 (record_index.csv, steps/, recs/), Test 2's run_2 (prep/<case>.csv,
# plan.json), $NIGHT/j4a/cf (W/A-L1.npz, rec/A-L1.csv), the staged case roots of the config (the scheme builds).
# Writes ONLY $NIGHT/${AFG_SUB:-afg}.
# Env: NIGHT, S5_CODE_ROOT, AFG_TREE (the stamped tree's full commit).  Optional: AFG_SUB (another output folder),
# AFG_CORRECTOR (another <cf>/W/<task>.npz of j4_cf), AFG_UPDATE (dep | tight; default dep), AFG_NPROC (a lower cap on
# the processes on the card), AFG_ARGS (extra afg.py arguments, e.g. "--a-d-scale u").
set -u
echo "== afg START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${AFG_TREE:?}"
SUB=${AFG_SUB:-afg}
J=$NIGHT/$SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_afg_20261201
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
FIRST=/orcd/scratch/orcd/010/sanaamz/test2_net_first_gate/run_2
DATA=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/data_r0
CORR=${AFG_CORRECTOR:-$NIGHT/j4a/cf/W/A-L1.npz}
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$J/il_data
mkdir -p $J/log $J/done
[ -e $J/done/DONE ] && { echo "== DONE already"; exit 0; }
DRV=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  if [ -n "$DRV" ]; then kill -TERM -- -$DRV 2>/dev/null
    for i in $(seq 1 60); do kill -0 $DRV 2>/dev/null || break; sleep 3; done; fi
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused"; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $AFG_TREE" ] || { echo "== STOP: tree != AFG_TREE ($CT)"; exit 2; }
for f in $CORR $(dirname $(dirname $CORR))/rec/$(basename $CORR .npz).csv $FIRST/plan.json $FIRST/prep/KHr_64.csv \
         $FIRST/prep/TGVk0p2_64.csv $DATA/record_index.csv $B/bn_config_v2.json; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$J/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c L40S)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | tee $J/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
[ "$NG" -ge 1 ] || { echo "== STOP: no L40S"; exit 3; }
sha256sum $CORR $(dirname $(dirname $CORR))/rec/$(basename $CORR .npz).csv $DATA/record_index.csv $FIRST/plan.json \
    | tee $J/log/INPUT_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
df -B1 --output=avail,target $NIGHT | tee $J/log/df_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_afg_20261201/*.py experiments/S5_3d/hermes_afg_20261201/*.slurm \
    experiments/S5_3d/hermes_j4_20261130/j4_cf.py experiments/S5_3d/hermes_j4_20261130/j4_common.py \
    experiments/S5_3d/hermes_j4_20261130/j4_data.py experiments/S5_3d/hermes_j4_20261130/j4_drv.py \
    experiments/S5_3d/hermes_night_20261129/hn_common.py experiments/S5_3d/hermes_night_20261129/hn_data.py \
    experiments/S5_3d/test1_geometry_20261124/t1_geom.py experiments/S5_3d/test2_net_first_gate_20261125/t2_prep.py \
    experiments/S5_3d/test2_net_first_gate_20261125/t2_core.py experiments/S5_3d/v2_trainer_20261122/*.py \
    experiments/S5_3d/nn2_inloop1/benign_v1/*.py experiments/S5_3d/nn2_inloop1/benign_v1/bn_config_v2.json \
    experiments/S5_3d/hermlocked/*.py integrators/scheme/hermlocked.py integrators/scheme/hermlocked_rec.py \
    integrators/scheme/rhem3.py integrators/rhs/jaxfluids_heat.py ) \
    > $J/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
cd $S5_CODE_ROOT
if [ ! -e $J/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 $PY -B $T/test_afg.py ) > $J/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $J/log/unit_tests.log; exit 3; }
  tail -1 $J/log/unit_tests.log; date > $J/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $J/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $J/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    free -g | sed -n 2p >> $J/log/host_mem_${SLURM_JOB_ID:-x}.txt; sleep 60; done ) &
MONP=$!
setsid $PY -B $T/afg.py all --night $NIGHT --sub $SUB --first $FIRST --data $DATA --corrector $CORR \
    --config $B/bn_config_v2.json --update ${AFG_UPDATE:-dep} ${AFG_ARGS:-} >> $J/log/afg.log 2>&1 &
DRV=$!
wait $DRV
rc=$?
kill $MONP 2>/dev/null
grep -v "^\[afg [0-9:]*\]   " $J/log/afg.log | tail -40
[ -f $J/AFG_REPORT.md ] && head -12 $J/AFG_REPORT.md
echo "== afg rc $rc $(date)"
exit $rc

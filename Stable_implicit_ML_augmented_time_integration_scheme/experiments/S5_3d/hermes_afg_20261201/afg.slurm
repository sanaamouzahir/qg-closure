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
# Writes ONLY $NIGHT/${AFG_SUB:-afg} and $NIGHT/${AFG_SUB:-afg}_lina (and, once, $NIGHT/afg/W/LINa.npz + LINa.json).
# AFG2 addition (TO_LANE_040 section 3), SCALARS only, in the SAME job:
#   main run: beside the base columns, qD at the fire and at j = 2 (applied corrector, oracle), four scoring stencils
#     (LIN5, LIN4b, D-L4first of $NIGHT/j4a/cf/W; LINa = the ladder's fit a of $NIGHT/lin/lin_W.npz, converted by the
#     plan step into $NIGHT/afg/W/LINa.npz), the exit rule's verdict at the second-fire pass (budget 19), table f.
#     The memmaps, index / plan / prep files are those of cca1d173.
#   second run, only after the main run returned 0 (its done/DONE): LINa as the APPLIED corrector, no array
#     (--no-arrays --rec-csv none), on KHk0p0336_64 N 192, 203, 215 and the six S-X3 rungs, into $NIGHT/afg_lina
#     (log $NIGHT/afg_lina/log/afg.log); no smoke; checks a, b, c are NOT APPLICABLE there.  Same requeue rule.
#   "DONE already" needs both done/DONE files.  Exit code: the main run's if not 0, else the second run's.
# Env: NIGHT, S5_CODE_ROOT, AFG_TREE (the stamped tree's full commit).  Optional: AFG_SUB (another output folder),
# AFG_CORRECTOR (another <cf>/W/<task>.npz of j4_cf), AFG_UPDATE (dep | tight; default dep), AFG_NPROC (a lower cap on
# the processes on the card), AFG_ARGS (extra afg.py arguments, e.g. "--a-d-scale u"; given to both runs),
# AFG_SCORE_THREADS (threads for the scoring applications of one record; default 2).
set -u
echo "== afg START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${AFG_TREE:?}"
SUB=${AFG_SUB:-afg}
J=$NIGHT/$SUB
SUB2=${SUB}_lina
J2=$NIGHT/$SUB2
LIN=$NIGHT/lin/lin_W.npz
LINA=$NIGHT/afg/W/LINa.npz
SCW=$NIGHT/j4a/cf/W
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
[ -e $J/done/DONE ] && [ -e $J2/done/DONE ] && { echo "== DONE already (both runs)"; exit 0; }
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
         $FIRST/prep/TGVk0p2_64.csv $DATA/record_index.csv $B/bn_config_v2.json \
         $LIN $SCW/LIN5.npz $SCW/LIN4b.npz $SCW/D-L4first.npz; do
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
    $LIN $SCW/LIN5.npz $SCW/LIN4b.npz $SCW/D-L4first.npz \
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
grep -v "^\[afg [0-9:]*\]   " $J/log/afg.log | tail -40
[ -f $J/AFG_REPORT.md ] && head -12 $J/AFG_REPORT.md
echo "== afg rc $rc $(date)"
if [ $rc -ne 0 ]; then kill $MONP 2>/dev/null; exit $rc; fi
# ---- AFG2 second run: LINa applied, scalars only, nine rungs (only after the main run's DONE)
[ -e $J/done/DONE ] || { echo "== STOP: main rc 0 without $J/done/DONE"; kill $MONP 2>/dev/null; exit 4; }
[ -f $LINA ] || { echo "== STOP: $LINA missing after the main run"; kill $MONP 2>/dev/null; exit 2; }
mkdir -p $J2/log
export IL_DATA_ROOT=$J2/il_data
sha256sum $LINA $LIN | tee $J2/log/INPUT_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
setsid $PY -B $T/afg.py all --night $NIGHT --sub $SUB2 --first $FIRST --data $DATA --corrector $LINA --rec-csv none \
    --no-arrays --rungs KHk0p0336_64:192,203,215 TGVk0p2_64:156,165,175 KHr_64:215,226,246 \
    --config $B/bn_config_v2.json --update ${AFG_UPDATE:-dep} ${AFG_ARGS:-} >> $J2/log/afg.log 2>&1 &
DRV=$!
wait $DRV
rc2=$?
kill $MONP 2>/dev/null
grep -v "^\[afg [0-9:]*\]   " $J2/log/afg.log | tail -30
[ -f $J2/AFG_REPORT.md ] && head -12 $J2/AFG_REPORT.md
echo "== afg_lina rc $rc2 $(date)"
exit $rc2

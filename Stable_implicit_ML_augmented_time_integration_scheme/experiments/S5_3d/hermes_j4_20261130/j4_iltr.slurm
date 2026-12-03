#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_iltr
#SBATCH --open-mode=append
# j4_iltr.slurm -- in-loop training, round 1 (Sanaa 2 Dec ~23:05; spec FROM_LANE_097; data FROM_LANE_101) = j4_iltr.py all:
# the in-loop count gate on the real capture files (done/il_counts.json first), NN-OOL's R-1 universe and cache (j4_nn,
# unchanged), the in-loop caches (cap_t3, cap_net_2), closed forms F-IL / F-PO / F-X / F-B, N-PO (3 seeds x 20,000 steps,
# L_log), gates (b)-(d), the offline table (HT-V / HT-H, IL-V / IL-H per capture, the shift column).  Copy of j4_nn.slurm,
# adapted.  New file; no existing file edited.  Writes only $NIGHT/il_r1 (fresh, or this job's own).
# Time 1:30 h: NN-OOL's measured walls (job 31318733, FROM_LANE_090): cache 115 s, a training 244-305 s, evaluation 147 s
# (14 models); here 3 trainings (~900 s), the R-1 cache (~115 s) + the in-loop caches (~2,000 npz, ~120 GB read, ~10 min,
# not measured), evaluation of 11 models on HT + IL (~5 min), unit tests (~10 min): ~45 min x 1.5 -> 1:10, rounded 1:30.
# Requeue: USR1 600 s before the limit -> j4_iltr checkpoints (j4_nn's training state) and the job requeues itself.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional ILR1_TARGET (tight | dep; default tight); optional ILR1_SUB (the output
# folder under NIGHT, default il_r1; 3 Dec 2026: il_r1_b after job 31427015, whose il_r1 holds its gate files).
set -u
echo "== j4_iltr START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
ILR1_SUB=${ILR1_SUB:-il_r1}
echo "$ILR1_SUB" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' || { echo "== STOP: ILR1_SUB=$ILR1_SUB is not one plain folder name"; exit 2; }
export ILR1_SUB
H=$NIGHT/$ILR1_SUB
CF=$NIGHT/j4a/cf
CF2=$NIGHT/af/cf2
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
# >>> output guard
for f in "$NIGHT" "$CF" "$CF2" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT/lin" "$NIGHT/d1" "$NIGHT/d1/prep" "$NIGHT/sfit" "$NIGHT/j2r2" \
         "$NIGHT/sc" "$NIGHT/sc5" "$NIGHT/sx" "$NIGHT/sstop" "$NIGHT/sg" "$NIGHT/cap" "$NIGHT/cap_t3" "$NIGHT/cap_net_2" \
         "$NIGHT/cap_net" "$NIGHT/nn_ool_4" "$NIGHT/snet_2"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
if [ -e "$H" ] && [ -n "$(ls -A "$H" 2>/dev/null)" ]; then
  [ -f "$H/done/JOB_ID" ] && [ "$(cat "$H/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: the output folder $H exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $H/log $H/done
[ -f "$H/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$H/done/JOB_ID"
# <<< output guard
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
echo "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc  $NIGHT/nn_ool_4/train/LS_s2/params_final.pkl" | sha256sum -c --quiet \
    || { echo "== STOP: S-net's network is not the pinned file"; exit 2; }
for d in $NIGHT/cap_t3/runs/A3_AL1_ALT_g0p4_exiton_T3 $NIGHT/cap_net_2/runs/NETT3_NETLS_ALT_g0p4_exiton; do
  [ -d $d ] || { echo "== STOP: capture runs missing ($d)"; exit 2; }; done
sha256sum $CF/W/A-L1.npz $CF/fit_info.json $CF2/report/cf2_info.json $NIGHT/d1/index/merged/record_index.csv \
    $NIGHT/nn_ool_4/train/LS_s2/params_final.pkl | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
    experiments/S5_3d/hermes_night_20261129/*.py > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
# >>> unit tests
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 $PY -B $T/test_j4_nn.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 CAPNET_REC=$NIGHT/d1/prep/first/KHk0p048_64 $PY -B $T/test_j4_iltr.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
# <<< unit tests
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_iltr.py all --night $NIGHT --cf $CF --cf2 $CF2 --workers 14 --target ${ILR1_TARGET:-tight} >> $H/log/j4_iltr.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_iltr.log
echo "== j4_iltr rc $rc $(date)"
exit $rc

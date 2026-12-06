#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J b1_train
#SBATCH --open-mode=append
# b1_train.slurm -- big training, stage 1 (TO_LANE_BIG_TRAINING_STAGE1_20261203): N2 out of the loop on d = 1, 2, 3 =
# b1_train.py manifest + all, then b1_tables.py.  --time is set on the sbatch line from the measured smoke (see the lane's
# report); the header value is the GPU smoke's.  MODE=gpu_smoke: 300 steps of LS / LE / LP seed 0 at the REAL shapes, no
# sweep, no per-d-alone runs, 5 records per case evaluated (timing + memory gate + the whole path on the card).
# MODE=full: sweep + 3 arms x 3 seeds + LS per d alone + every non-training record evaluated.  Resumable: every training
# checkpoints every 1,000 steps and on USR1 / TERM; the job requeues itself (one job id).
# Reads in place, never written: the 3-D raw stores (arm A data_r0, D1 data_d1) and their indexes, A-L1 (J4a), R-1
# (NN-OOL's R-1_nn.npz), NN-OOL's per-record offline r (unit test R2), the 1-D / 2-D data folders when given.
# Writes only $RUN (a NEW folder; an existing non-empty one is refused unless it is this job's own requeue).
# Env: RUN, S5_CODE_ROOT, B1_TREE, MODE (gpu_smoke | full); optional B1_SLAB_REL_TOL (d = 2, default 0 = bitwise); B1_D1 / B1_D2 = "<data>|<roles.json>[;<data>|<roles.json>]".
set -u
echo "== b1_train START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${B1_TREE:?}" "${MODE:?}"
S=/orcd/scratch/orcd/010/sanaamz
NIGHT=$S/hermes_night_20261129
ARMA=$S/v2_trainer/armA/data_r0
D1=$NIGHT/d1/run/data_d1
AL1=$NIGHT/j4a/cf/W/A-L1.npz
R1=$NIGHT/nn_ool_4/W/R-1_nn.npz
NNREC=$NIGHT/nn_ool_4/offline/rec
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_big1_20261203
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
DROP=${B1_DROP_CASES:-}   # cases left out by ruling only (b1_train files_gate); empty = none
PLAN=${B1_PLAN:-1}         # 1 = stage 1; 1b = N2 alone everywhere (stage 1b, Sanaa 4 Dec)
case "$PLAN" in 1|1b|1c) ;; *) echo "== STOP: B1_PLAN=$PLAN"; exit 2;; esac
case "$MODE" in gpu_smoke) ARGS="--steps 300 --seeds 0 --sweep-steps 0 --no-alone --eval-limit 5";; full) ARGS="";;
  *) echo "== STOP: MODE=$MODE"; exit 2;; esac
case "$(readlink -m "$RUN")" in /orcd/pool*) echo "== STOP: RUN on /orcd/pool"; exit 2;; $S/*) ;; *) echo "== STOP: RUN not under $S"; exit 2;; esac
for f in "$ARMA" "$D1" "$NIGHT" "$S/v2_trainer" "$NIGHT/nn_ool_4" "$NIGHT/j4a"; do
  case "$(readlink -m "$RUN")/" in "$(readlink -m "$f")"/*) echo "== STOP: RUN $RUN is inside a folder this job reads ($f)"; exit 2;; esac
done
# >>> fresh-output guard
if [ -e "$RUN" ] && [ -n "$(ls -A "$RUN" 2>/dev/null)" ]; then
  [ -f "$RUN/done/JOB_ID" ] && [ "$(cat "$RUN/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: $RUN exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $RUN/log $RUN/done
[ -f "$RUN/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$RUN/done/JOB_ID"
# <<< fresh-output guard
[ -e $RUN/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): checkpoint + requeue"; trap '' USR1 TERM
  if [ -n "$CH" ]; then kill -TERM $CH 2>/dev/null
    for i in $(seq 1 60); do kill -0 $CH 2>/dev/null || break; sleep 3; done; fi
  scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $B1_TREE" ] || { echo "== STOP: tree != B1_TREE ($CT)"; exit 2; }
sha256sum $AL1 | grep -q ^084780b8e37a4bc0 || { echo "== STOP: $AL1 is not J4a's A-L1"; exit 2; }
sha256sum $R1 | grep -q ^c5d82c477f86aa2f || { echo "== STOP: $R1 is not NN-OOL's R-1"; exit 2; }
sha256sum $ARMA/record_index.csv | grep -q ^4246b2a3bf5b79c7 || { echo "== STOP: arm A index changed"; exit 2; }
sha256sum $D1/record_index.csv | grep -q ^ef350fe743842402 || { echo "== STOP: D1 index changed"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c $T/b1_code_files.sha256 ) > $RUN/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt 2>&1 \
  || { echo "== STOP: code sha256 (b1_code_files.sha256)"; tail -3 $RUN/log/CODE_SHA256_*; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
  || { echo "== STOP: no L40S"; exit 3; }
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export B1_SLAB_REL_TOL=${B1_SLAB_REL_TOL:-0}   # d = 2 slab rule: 0 = bitwise (refuses the real 2-D TGV records); set by ruling
# the unit tests read ONE real record of each 3-D source in place, through a symlink view (test_b1_rec.py's layout)
TI=$RUN/test_inputs; mkdir -p $TI
[ -e $TI/armA ] || { ln -s $ARMA $TI/armA; ln -s $D1 $TI/d1; ln -s $ARMA/record_index.csv $TI/armA_record_index.csv
  ln -s $D1/record_index.csv $TI/d1_record_index.csv; ln -s $S/v2_trainer/armA/sel/selected_passes_netoff.csv $TI/armA_selected_passes_netoff.csv
  ln -s $AL1 $TI/A-L1.npz; ln -s $R1 $TI/R-1_nn.npz; ln -s $NNREC $TI/nnool_rec; }
# B1_D1 / B1_D2 = "<data>|<roles.json>" items separated by ";" (several folders per d: own<d>, own<d>_2, ... in order)
X1=""; X2=""; R1D=""; R2D=""; B1_D1=${B1_D1:-}; B1_D2=${B1_D2:-}; DD1=""; DD2=""
for dd in 1 2; do eval "L=\$B1_D$dd"; i=0; IFS=";" read -ra ITEMS <<< "$L"
  for it in "${ITEMS[@]}"; do [ -n "$it" ] || continue; i=$((i + 1)); dat=${it%%|*}; rol=${it##*|}
    [ -f "$dat/record_index.csv" ] && [ -f "$rol" ] || { echo "== STOP: B1_D$dd item $it (index / roles missing)"; exit 2; }
    src=own$dd; [ $i -gt 1 ] && src=own${dd}_$i
    eval "X$dd=\"\$X$dd --idx d=$dd:$dat/record_index.csv:$rol\""; eval "R${dd}D=\"\$R${dd}D --root $src=$dat\""
    [ $i -eq 1 ] && eval "DD$dd=$dat"
  done; done
if [ ! -e $RUN/done/unit_tests.ok ]; then
  ( cd /tmp && env -i HOME=/tmp PATH=/usr/bin:/bin JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 $PY -B $T/test_b1_n2.py ) \
      > $RUN/log/unit_tests.log 2>&1 || { echo "== STOP: test_b1_n2"; tail -12 $RUN/log/unit_tests.log; exit 3; }
  ( cd /tmp && env -i HOME=/tmp PATH=/usr/bin:/bin JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 $PY -B $T/test_b1_n2c.py )       >> $RUN/log/unit_tests.log 2>&1 || { echo "== STOP: test_b1_n2c"; tail -12 $RUN/log/unit_tests.log; exit 3; }
  ( cd /tmp && env -i HOME=/tmp PATH=/usr/bin:/bin JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 B1_INPUTS=$TI B1_SLAB_REL_TOL=$B1_SLAB_REL_TOL \
      B1_REC1D=$DD1 B1_REC2D=$DD2 $PY -B $T/test_b1_rec.py ) \
      >> $RUN/log/unit_tests.log 2>&1 || { echo "== STOP: test_b1_rec"; tail -12 $RUN/log/unit_tests.log; exit 3; }
  grep -E "^(ok|FAIL|skip)|ALL OK" $RUN/log/unit_tests.log; date > $RUN/done/unit_tests.ok
fi
if [ ! -e $RUN/b1_manifest.csv ]; then
  $PY -B $T/b1_train.py manifest --run $RUN --idx3 armA=$ARMA/record_index.csv --idx3 d1=$D1/record_index.csv $X1 $X2 \
    >> $RUN/log/b1_train.log 2>&1 || { echo "== STOP: manifest"; tail -5 $RUN/log/b1_train.log; exit 2; }
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $RUN/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/b1_train.py all --run $RUN --root armA=$ARMA --root d1=$D1 $R1D $R2D --r1 $R1 --al1 $AL1 --workers 14 --drop-cases "$DROP" --plan "$PLAN" $ARGS \
  >> $RUN/log/b1_train.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
if [ $rc -eq 0 ] && [ -e $RUN/done/eval.json ]; then
  $PY -B $T/b1_tables.py --run $RUN --tests $RUN/log/unit_tests.log >> $RUN/log/b1_train.log 2>&1 && date > $RUN/done/DONE
  ( cd $RUN && find train eval tables done -type f ! -name "state.pkl" -print0 | sort -z | xargs -0 sha256sum > SHA256_outputs.txt )
fi
tail -20 $RUN/log/b1_train.log
echo "== b1_train rc $rc $(date)"
exit $rc

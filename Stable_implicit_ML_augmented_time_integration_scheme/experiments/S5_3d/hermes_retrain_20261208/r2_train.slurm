#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH --time=04:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J r2_retrain
#SBATCH --open-mode=append
# r2_train.slurm -- the 8 Dec retrain: n2w12 (565) warm-started from stage 1c's LPW_s2, out of the loop, on the present +
# new stage-2 records (r2_src rules).  Payload: r2_train.py manifest + all (b1_train's step / loss / sampler unchanged).
# Reads in place, never writes: every data folder of $SOURCES, the warm checkpoint, stage 1c's eval/LPW_s2.csv.
# Writes only $RUN (a NEW folder under scratch; a non-empty one is refused unless it is this job's own requeue).
# Env: RUN, S5_CODE_ROOT, R2_TREE (the deployed commit), SOURCES (the sources json on ORCD), MODE (gpu_smoke | full),
# R2_LR0 (the cosine peak: Sanaa's ruling for the warm start; no default), LEVELS (the D levels json of the coverage gate).
set -u
echo "== r2_train START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${R2_TREE:?}" "${SOURCES:?}" "${MODE:?}" "${R2_LR0:?}" "${LEVELS:?}"
S=/orcd/scratch/orcd/010/sanaamz
WARM=$S/big1/train_1c_1/train/LPW_s2/params_final.pkl
EV1C=$S/big1/train_1c_1/eval/LPW_s2.csv
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_retrain_20261208
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$MODE" in gpu_smoke) ARGS="--steps 300 --seeds 0";; full) ARGS="";; *) echo "== STOP: MODE=$MODE"; exit 2;; esac
case "$(readlink -m "$RUN")" in /orcd/pool*) echo "== STOP: RUN on /orcd/pool"; exit 2;; $S/*) ;; *) echo "== STOP: RUN not under $S"; exit 2;; esac
case "$(readlink -m "$RUN")/" in "$(readlink -m $S/big1)"/*|"$(readlink -m $S/herm_step_probe)"/*|"$(readlink -m $S/v2_trainer)"/*|"$(readlink -m $S/hermes_night_20261129)"/*)
  echo "== STOP: RUN inside a folder this job reads"; exit 2;; esac
if [ -e "$RUN" ] && [ -n "$(ls -A "$RUN" 2>/dev/null)" ]; then
  [ -f "$RUN/done/JOB_ID" ] && [ "$(cat "$RUN/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: $RUN exists, is not empty and is not this job's"; exit 2; }
fi
mkdir -p $RUN/log $RUN/done
[ -f "$RUN/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$RUN/done/JOB_ID"
[ -e $RUN/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): checkpoint + requeue"; trap '' USR1 TERM
  if [ -n "$CH" ]; then kill -TERM $CH 2>/dev/null
    for i in $(seq 1 60); do kill -0 $CH 2>/dev/null || break; sleep 3; done; fi
  scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $R2_TREE" ] || { echo "== STOP: tree != R2_TREE ($CT)"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c $T/r2_code_files.sha256 ) > $RUN/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt 2>&1 \
  || { echo "== STOP: code sha256 (r2_code_files.sha256)"; exit 2; }
sha256sum $WARM | grep -q ^5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b || { echo "== STOP: warm start is not stage 1c's LPW_s2"; exit 2; }
[ -f "$SOURCES" ] || { echo "== STOP: no sources json"; exit 2; }
[ -f $RUN/sources.json ] || cp "$SOURCES" $RUN/sources.json
cmp -s "$SOURCES" $RUN/sources.json || { echo "== STOP: sources json changed since the first segment"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
  || { echo "== STOP: no L40S"; exit 3; }
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 R2_TREE
if [ ! -e $RUN/done/unit_tests.ok ]; then
  ( cd /tmp && env -i HOME=/tmp PATH=/usr/bin:/bin JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 R2_WARM=$WARM \
      $PY -B $T/test_r2.py /tmp/r2test_${SLURM_JOB_ID:-x} ) > $RUN/log/unit_tests.log 2>&1 \
      || { echo "== STOP: test_r2"; tail -12 $RUN/log/unit_tests.log; exit 3; }
  rm -rf /tmp/r2test_${SLURM_JOB_ID:-x}; grep -E "^(ok|FAIL)|ALL OK" $RUN/log/unit_tests.log; date > $RUN/done/unit_tests.ok
fi
# the FIRST pool access of the job, after every code / identity gate above: one bounded read per pool source (120 s
# each); a stall stops the job (rc 9) instead of burning the allocation.  Throughput -> done/pool_probe.json + log.
$PY -B $T/r2_train.py probe --run $RUN --sources $RUN/sources.json --probe-timeout 120 >> $RUN/log/r2_train.log 2>&1
prc=$?; grep "pool probe\|POOL PROBE" $RUN/log/r2_train.log | tail -20
[ $prc -eq 0 ] || { echo "== STOP: pool read probe rc $prc (done/pool_probe.json): pool stalled or unreadable"; exit 9; }
if [ ! -e $RUN/done/manifest.json ]; then
  $PY -B $T/r2_train.py manifest --run $RUN --sources $RUN/sources.json >> $RUN/log/r2_train.log 2>&1 \
    || { echo "== STOP: manifest (missing files or a source error)"; tail -5 $RUN/log/r2_train.log; exit 5; }
fi
[ -f $RUN/levels.json ] || cp "$LEVELS" $RUN/levels.json
$PY -B $T/r2_gate.py --run $RUN --levels $RUN/levels.json >> $RUN/log/r2_train.log 2>&1   || { echo "== STOP: coverage gate FAIL (RUN/GATE.md) -- the submit is held, nothing trained"; grep -E "^- (FAIL|note)" $RUN/GATE.md | head -20; exit 8; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $RUN/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/r2_train.py all --run $RUN --sources $RUN/sources.json --init $WARM --stage1c-eval $EV1C --workers 6 --lr0 $R2_LR0 $ARGS \
  >> $RUN/log/r2_train.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
if [ $rc -eq 0 ] && [ -e $RUN/done/select.json ]; then
  date > $RUN/done/DONE
  ( cd $RUN && find train eval tables done -type f ! -name "state.pkl" -print0 | sort -z | xargs -0 sha256sum > SHA256_outputs.txt
    sha256sum manifest.csv TRAIN_PARAMS.json champion_params_final.pkl sources.json >> SHA256_outputs.txt )
fi
tail -20 $RUN/log/r2_train.log
echo "== r2_train rc $rc $(date)"
exit $rc

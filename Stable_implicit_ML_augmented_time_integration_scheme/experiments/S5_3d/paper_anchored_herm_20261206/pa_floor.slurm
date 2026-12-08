#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# pa_floor.slurm -- floor test (Sanaa 8 Dec): case A3, HERM rungs 1 and 2 (the 2nd and 3rd step sizes), stop threshold
# (newton_tol + piece_floor) AND start tolerance divided by PA_TIGHTEN (100); everything else as campaign_3d_2.  Both
# runs in parallel on one GPU; each keeps the campaign's rolling checkpoint; USR1 / TERM -> children stop (rc 75) and the
# job requeues; a rerun resumes.  Env: RUN (new folder holding scaled.json + inputs/), S5_CODE_ROOT, PA_TREE, PA_TIGHTEN.
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_TREE:?}" "${PA_TIGHTEN:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
K=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
mkdir -p $RUN/log
echo "== pa_floor START $(date) $(hostname) job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} tighten $PA_TIGHTEN"
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PA_TREE" ] || { echo "== STOP: tree != PA_TREE"; exit 2; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 400); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC PA_CASES
export JAX_ENABLE_X64=1 JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1
export PA_TIGHTEN
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $RUN/log/gpu.txt
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $K/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
for T in herm:A3:1 herm:A3:2; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 $PY -B $K/pa_run.py child --task $T --out $RUN >> $RUN/log/${T//:/_}.log 2>&1 &
  CH="$CH $!"
done
rc=0
for p in $CH; do wait $p; r=$?; echo "== child $p rc $r $(date)"; [ $r = 75 ] && stop_requeue "child stopped on TERM"; [ $r = 0 ] || rc=4; done
CH=""
echo "== pa_floor END rc $rc $(date)"
exit $rc

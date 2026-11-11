#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203   # node3006: CUDA init fails; node4207 by order; node4203 hung (10 Nov)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --time-min=01:30:00
#SBATCH --requeue                     # preempted / requeued: each run resumes from its last saved state
#SBATCH --signal=B:USR1@300           # 5 min before the limit: requeue (trap below)
#SBATCH -J vmark3
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110/logs/%x.%j.log
#SBATCH --open-mode=append
# The three GPU movie runs, ONE solver per movie (11 Nov fix; no join onto frames of another solver), as three parallel
# processes on the one L40S, no preallocation (per-process peak GPU memory logged; ARK3 64^3 ~10 GiB per process):
#   KHr_64  ARK3 t = 0 -> 16.94 (the stored long window's end) at its frame times, dt 10 h_RK3   (vmark3.py)
#   TGC_64  ARK3 t = 0 -> 11.4 at the high-q Taylor-Green movie's frame times (unchanged)         (vmark3.py)
#   Q1a_64  RK3 h_RK3/4 window t 0.6 -> 0.694 from the pre-run's OWN landing state, the stored
#           window's 1011 frame times; continuity gate at the join (seam_gate, factor 10)        (vwin.py)
# Done markers per run (DONE.json / FAILED.json).
#   cd <tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<tree> vmark3.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}/experiments/S5_3d/plots_vorticity_samples/code
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
W=/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110
OUT=$W/ark3
WIN=$W/window_rerun
mkdir -p $OUT $WIN $W/logs
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments
PY=$MAIN/env/bin/python
echo "== $(hostname) $(date) job ${SLURM_JOB_ID:-none} restarts ${SLURM_RESTART_COUNT:-0}  tree $S5_CODE_ROOT ($(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null))"
sha256sum $D/vmark3.py $D/vwin.py $D/seam_gate.py $D/vortpre.py
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || { echo "== STOP: no GPU"; exit 4; }
cd $D
for c in KHr_64 TGC_64; do $PY -B vmark3.py plan --case $c; done
$PY -B vwin.py plan
pids=()
trap 'echo "== USR1: requeue"; kill ${pids[@]} 2>/dev/null; wait; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
for c in KHr_64 TGC_64; do
  $PY -B vmark3.py run --case $c --out $OUT > $W/logs/vmark3_${c}.${SLURM_JOB_ID:-x}.log 2>&1 &
  pids+=($!)
done
$PY -B vwin.py run --out $WIN > $W/logs/vwin_Q1a_64.${SLURM_JOB_ID:-x}.log 2>&1 &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait $p || { r=$?; [ $r -gt $rc ] && rc=$r; }; done
for c in KHr_64 TGC_64; do echo "== $c: $(ls $OUT/$c/DONE.json $OUT/$c/FAILED.json 2>/dev/null)"; tail -3 $W/logs/vmark3_${c}.${SLURM_JOB_ID:-x}.log; done
echo "== Q1a_64 window: $(ls $WIN/Q1a_64/DONE.json $WIN/Q1a_64/FAILED.json 2>/dev/null)"; tail -3 $W/logs/vwin_Q1a_64.${SLURM_JOB_ID:-x}.log
nvidia-smi --query-gpu=memory.used --format=csv
echo "== done $(date) worst rc $rc"
exit $rc

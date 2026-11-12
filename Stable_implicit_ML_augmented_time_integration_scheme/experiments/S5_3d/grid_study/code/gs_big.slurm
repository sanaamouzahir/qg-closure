#!/bin/bash
# Grid study, ONE big run per job: GS_CASE (TGV | TGC | KH) at GS_N (256; 512 only once a single device can hold it, see
# grid_study_plan.txt section 5).  One process owns the whole GPU (memory fraction set deliberately).  256^3 estimate from
# the smoke: 53 GB peak -> does not fit an L40S (46 GB); fits an H100 80 GB or an H200 141 GB.
# Resumable: checkpoint every CKPT_S of wall; a requeue / resubmission resumes bit for bit.  No chains: resubmit only after
# this job has ended.  GS_MAXSTEPS (optional) = a probe of that many steps (profile + memory at this N).
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha>,GS_CASE=KH,GS_N=256 gs_big.slurm
# TIMEOUT (C5): --requeue covers preemption and node failure ONLY. A job that reaches --time is NOT requeued: resubmit
#   it by hand AFTER it has ENDED (the same sbatch line; no afterok chains). Complete runs are skipped, unfinished ones
#   resume from their last checkpoint (<= 600 s of work lost), guard-stopped ones are skipped (guard_stopped.json).
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -J gs_big
#SBATCH -o /home/%u/logs/%x.%j.log
#SBATCH --open-mode=append
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95          # deliberate: one process owns the GPU (JAX's default cap is 0.75)
unset JAX_PLATFORMS
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export GS_MAIN_COMMIT=$(git -C "$MAIN" rev-parse HEAD 2>/dev/null || echo unknown)
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
: "${GS_CASE:?GS_CASE}" "${GS_N:?GS_N}"
OUT=/orcd/pool/005/sanaamz/S5_3d/grid_study/${GS_OUTSUB:-runs}
mkdir -p "$OUT"
echo "== $(date) host $(hostname) job $SLURM_JOB_ID case $GS_CASE N $GS_N commit ${GS_COMMIT:-unset} main $GS_MAIN_COMMIT"
sha256sum "$GS_CODE"/*.py; nvidia-smi --query-gpu=name,memory.total --format=csv
EXTRA=""; [ -n "${GS_MAXSTEPS:-}" ] && EXTRA="--max-steps $GS_MAXSTEPS"
echo "===== start: job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} host $(hostname)"   # job log is appended
$PY -B $GS_CODE/grid_study.py run --out "$OUT" --case "$GS_CASE" --N "$GS_N" $EXTRA; rc=$?   # guard-stopped: skips, rc 3
echo "rc run $rc"
$PY -B $GS_CODE/check_outputs.py "$OUT/${GS_CASE}_N${GS_N}_dtx1"; echo "rc checker $?"
echo "== END $(date)"
exit $rc

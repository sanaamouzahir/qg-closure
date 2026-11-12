#!/bin/bash
# Grid study, SMALL grids of all three flows on ONE L40S as parallel processes (the standard for independent runs; wall
# is shared and recorded as such): 64^3 and 128^3 at dt, and at dt/2 (the time-error size at fixed N).
# Wave 1 (~26 GB): 6 x 64^3 (dt, dt/2) + 3 x 128^3 (dt).  Wave 2 (~20 GB): 3 x 128^3 (dt/2).
# Measured (smoke 28710279): 64^3 0.85 GB / process, 128^3 6.7 GB / process; step 0.14 s (64^3 alone) / 0.78 s (128^3).
# Resumable: every run checkpoints (CKPT_S) and resumes bit for bit; resubmit only after this job has ended.
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> gs_small.slurm
# TIMEOUT (C5): --requeue covers preemption and node failure ONLY. A job that reaches --time is NOT requeued: resubmit
#   it by hand AFTER it has ENDED (the same sbatch line; no afterok chains). Complete runs are skipped, unfinished ones
#   resume from their last checkpoint (<= 600 s of work lost), guard-stopped ones are skipped (guard_stopped.json).
# Per-run logs are APPENDED (>>): a requeue never overwrites one. Guard-stopped runs skip themselves (rc 3).
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -J gs_small
#SBATCH -o /home/%u/logs/%x.%j.log
#SBATCH --open-mode=append
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.30          # deliberate: up to 3 x 128^3 + 6 x 64^3 processes share the 46 GB
unset JAX_PLATFORMS
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export GS_MAIN_COMMIT=$(git -C "$MAIN" rev-parse HEAD 2>/dev/null || echo unknown)
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
OUT=/orcd/pool/005/sanaamz/S5_3d/grid_study/runs
mkdir -p "$OUT"
echo "== $(date) host $(hostname) job $SLURM_JOB_ID commit ${GS_COMMIT:-unset} main $GS_MAIN_COMMIT"; sha256sum "$GS_CODE"/*.py
G="$PY -B $GS_CODE/grid_study.py run --out $OUT"
for c in TGV TGC KH; do
  for f in 1 0.5; do $G --case $c --N 64 --dt-factor $f >> "$OUT/log_${c}_64_$f.$SLURM_JOB_ID.txt" 2>&1 & done
  $G --case $c --N 128 >> "$OUT/log_${c}_128_1.$SLURM_JOB_ID.txt" 2>&1 &
done
wait
echo "== wave 1 done $(date)"
for c in TGV TGC KH; do $G --case $c --N 128 --dt-factor 0.5 >> "$OUT/log_${c}_128_0.5.$SLURM_JOB_ID.txt" 2>&1 & done
wait
echo "== wave 2 done $(date)"
$PY -B $GS_CODE/check_outputs.py "$OUT"/*_N64_dtx* "$OUT"/*_N128_dtx*; echo "rc checker $?"
for f in "$OUT"/*_N64_dtx*/result.json "$OUT"/*_N128_dtx*/result.json; do
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); p=r['profile']; print(sys.argv[1].split('/')[-2], r['status'], r['steps_done'], '/', r['n_total'], 'wall', round(r['wall_s']), 'step_s(shared)', p['step_mean_s'], 'peak_GB', r['peak_mem_GB'])" "$f"
done
echo "== END $(date)"

#!/bin/bash
# TRUTH CAMPAIGN (TRUTH_RUNS_SPEC.md, Sanaa 11 Nov 2026): every truth run in ONE job, as lanes on 4 x H200 of one node
# (truth_campaign.py: GPU 0 KH 256^3 + its dt/2 window; GPU 1 TGV 256^3 + window, beside E1 128^3; GPU 2 TGC 256^3 +
# window, beside E2 128^3; GPU 3 every 64^3 / 128^3 task, 6 at a time).  Each run = grid_study.run() unchanged + the
# truth recorders (truth_run.py).  Resumable: finished tasks (truth_done.json) and guard-stopped ones are skipped,
# unfinished ones resume from their checkpoint (<= 600 s lost).  Per-task logs appended (OUT/logs/<task>.log).
# TIMEOUT: --requeue covers preemption and node failure ONLY. A job that reaches --time is NOT requeued: resubmit by
#   hand AFTER it has ENDED (the same sbatch line; no afterok chains).
# Caps: 4 GPUs = the whole per-user preemptable cap: nothing else of the account may hold a preemptable GPU.
#   GS_NGPU=3 (fallback): the small-run pool shares GPU 1.
# Dry run (no GPU work; verifies every input, prints the lanes and the estimates):
#   cd <code dir> && GS_TREE=... INTEGRATORS_EXPERIMENTS=... $PY -B truth_campaign.py dry --out <OUT>
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> truth_all.slurm
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:4
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=384G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -J truth_all
#SBATCH -o /home/%u/logs/%x.%j.log
#SBATCH --open-mode=append
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
unset JAX_PLATFORMS XLA_PYTHON_CLIENT_MEM_FRACTION
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export GS_MAIN_COMMIT=$(git -C "$MAIN" rev-parse HEAD 2>/dev/null || echo unknown)
export OMP_NUM_THREADS=2
: "${GS_CODE:?GS_CODE}"
PY=${GS_PY:-$MAIN/env/bin/python}
POOL=${GS_POOL:-/orcd/pool/005/sanaamz/S5_3d/grid_study}
OUT=${GS_TRUTH_OUT:-$POOL/truth_runs}
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
mkdir -p "$OUT"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} commit ${GS_COMMIT:-unset} main $GS_MAIN_COMMIT"
( cd "$GS_CODE" && sha256sum -c DEPLOY_MANIFEST.sha256 ) || { echo "STOP: deploy manifest check failed"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
cd "$GS_CODE" && "$PY" -B truth_campaign.py dry --out "$OUT" --ngpu "${GS_NGPU:-4}" --python "$PY" || { echo "STOP: dry failed"; exit 4; }
"$PY" -B truth_campaign.py run --out "$OUT" --ngpu "${GS_NGPU:-4}" --python "$PY"
RC=$?                       # captured at once: '$?' inside a "$(date)" echo is the date's status (12 Nov: printed rc 0)
echo "== END $(date) rc $RC"
# job exit = the campaign's rc (non-zero on a crash or any failed task); the copy-back below still runs, then a
#   copy-back failure is reported (exit 6) only when the campaign itself was clean.
CPRC=0
# ONE GPU (Sanaa 12 Nov: one job per GPU): resources overridden on the sbatch line (-p, --gres, -c, --mem, --time) and
#   GS_LAYOUT=single (truth_campaign.py: 256^3 runs one at a time + a memory-budgeted pool on the same GPU).
# Output root = GS_TRUTH_OUT (e.g. scratch).  GS_TRUTH_KEEP set: at the end, copy the tables, manifests, scalars, spectra,
#   steps and logs (NOT the full states *.npy, NOT work/) of OUT and of post_truth to GS_TRUTH_KEEP.  Unset = no copy.
#   A preempted or timed-out job never reaches this line: rerun the same rsync by hand after the last job.
if [ -n "${GS_TRUTH_KEEP:-}" ]; then
  for d in "$OUT" "$(dirname "$OUT")/post_truth"; do
    [ -d "$d" ] || continue
    mkdir -p "$GS_TRUTH_KEEP/$(basename "$d")"
    rsync -a --prune-empty-dirs --exclude='work/' --exclude='*.npy' --exclude='*.tmp.npz' --include='*/' \
      --include='*.json' --include='*.npz' --include='*.csv' --include='*.txt' --include='*.log' --exclude='*' \
      "$d/" "$GS_TRUTH_KEEP/$(basename "$d")/"
    r=$?
    [ $r -eq 0 ] || CPRC=6
    echo "== copy-back $d -> $GS_TRUTH_KEEP/$(basename "$d") rc $r"
  done
  du -sh "$GS_TRUTH_KEEP"
fi
[ $RC -ne 0 ] && { echo "== JOB EXIT $RC (campaign failed; copy-back rc $CPRC)"; exit $RC; }
echo "== JOB EXIT $CPRC"
exit $CPRC

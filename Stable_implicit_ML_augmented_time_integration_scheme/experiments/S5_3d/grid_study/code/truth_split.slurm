#!/bin/bash
# TRUTH CAMPAIGN, SPLIT (Sanaa 12 Nov 2026): truth_all.slurm's job, unchanged, on a subset of the 36 tasks chosen by
#   GS_SPLIT (truth_split.py wraps truth_campaign.py; nothing else is edited).
#   big   (header defaults): the six 256^3 tasks, mit_preemptable, 3 x H200 on one node, layout 'lanes'
#         (GPU 0 KH, GPU 1 TGV, GPU 2 TGC; each the full run then its dt/2 window, alone on the card, fraction 0.90).
#   small (resources overridden on the sbatch line): the 30 64^3 / 128^3 tasks, mit_normal_gpu, ONE L40S, layout
#         'single' with L40S caps (truth_split.py), 7 processes at most.
# Resumable as truth_all: finished tasks (truth_done.json) and guard-stopped ones are skipped, unfinished ones resume from
#   their checkpoint (<= 600 s lost).  --requeue covers preemption / node failure; a TIMEOUT is not requeued: resubmit the
#   same line by hand after the job has ENDED (no afterok chains).
# Output roots are per split (GS_TRUTH_OUT, GS_TRUTH_KEEP set on the sbatch line), so the two jobs never share a folder.
#   cd <code dir> && sbatch -D <scratch> -J truth_big   --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha>,GS_SPLIT=big,GS_TRUTH_OUT=...,GS_TRUTH_KEEP=... truth_split.slurm
#   cd <code dir> && sbatch -D <scratch> -J truth_small -p mit_normal_gpu --gres=gpu:l40s:1 -c 16 --mem=128G --time=06:00:00 \
#        --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha>,GS_SPLIT=small,GS_TRUTH_OUT=...,GS_TRUTH_KEEP=... truth_split.slurm
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:3
#SBATCH -N 1
#SBATCH -c 24
#SBATCH --mem=256G
#SBATCH --time=04:45:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402
#SBATCH -J truth_big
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
# 12 Nov fix (28855059 died: "No module named 'sfc'"): truth_run.main imports sfc BEFORE grid_study, and grid_study is what
#   puts the reused-tree dirs on sys.path at import.  Give every process those same three dirs, in grid_study's order
#   (it inserts SI, S5/code, smooth_flux_cmp/code each at position 0).  No code file is changed.
export PYTHONPATH="$GS_TREE/experiments/S5_3d/smooth_flux_cmp/code:$GS_TREE/experiments/S5_3d/code:$GS_TREE${PYTHONPATH:+:$PYTHONPATH}"
: "${GS_CODE:?GS_CODE}"
: "${GS_SPLIT:?GS_SPLIT (small | big)}"
: "${GS_TRUTH_OUT:?GS_TRUTH_OUT (per-split output root)}"
case "$GS_SPLIT" in
  small) LAYOUT=single; NGPU=1 ;;
  big)   LAYOUT=lanes;  NGPU=${GS_NGPU:-3} ;;
  *) echo "STOP: GS_SPLIT=$GS_SPLIT"; exit 4 ;;
esac
PY=${GS_PY:-$MAIN/env/bin/python}
OUT=$GS_TRUTH_OUT
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
mkdir -p "$OUT"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} commit ${GS_COMMIT:-unset} main $GS_MAIN_COMMIT split $GS_SPLIT layout $LAYOUT ngpu $NGPU out $OUT"
( cd "$GS_CODE" && sha256sum -c DEPLOY_MANIFEST.sha256 ) || { echo "STOP: deploy manifest check failed"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
cd "$GS_CODE" && "$PY" -B truth_split.py check || { echo "STOP: split check failed"; exit 4; }
# IMPORT PREFLIGHT (machine check, 12 Nov: second "dry passed, real run failed on env"): a fresh process imports the real
#   task entry chain exactly as truth_run.main does (sfc FIRST, then jax, grid_study, the reused integrator modules and every
#   truth module), on CPU so no GPU memory is taken.  Any failure stops the job before a task starts.
JAX_PLATFORMS=cpu "$PY" -B -c "
import sys; sys.argv = ['preflight']
import sfc
import jax; jax.config.update('jax_enable_x64', True)
import grid_study, ctx16, truth_run, truth_cases, truth_manifest, truth_predictions, rec_steps, rec_fields, check_outputs
from integrators.baseline import ark3
from integrators.rhs import jaxfluids_heat
print('IMPORT PREFLIGHT OK sfc=%s ark3=%s' % (sfc.__file__, ark3.__file__))
" || { echo "STOP: IMPORT PREFLIGHT FAILED (truth_run's import chain; check PYTHONPATH / GS_TREE / venv)"; exit 4; }
"$PY" -B truth_split.py dry --split "$GS_SPLIT" --out "$OUT" --ngpu "$NGPU" --layout "$LAYOUT" --python "$PY" || { echo "STOP: dry failed"; exit 4; }
"$PY" -B truth_split.py run --split "$GS_SPLIT" --out "$OUT" --ngpu "$NGPU" --layout "$LAYOUT" --python "$PY"
RC=$?
echo "== END $(date) rc $RC"
CPRC=0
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

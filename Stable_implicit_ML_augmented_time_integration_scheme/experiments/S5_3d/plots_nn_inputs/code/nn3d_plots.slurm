#!/bin/bash
#SBATCH -J nn3d_inputs_plots
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH --exclude=node3006
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/plots_nn_inputs/log/%x.%j.log
# 3-D lane: plots of the network inputs and targets of NN1, NN2, NN3 (CPU only, the plot env env_plots; no jax, no GPU).
# Prepared 28 Oct; NOT submitted until Sanaa approves the samples.  Payloads are .py files (no heredocs).
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/plots_nn_inputs/log
#   sbatch --export=ALL,S5_CODE_ROOT=<tree with ml3d at c770c326>,RUNGS=r1 experiments/S5_3d/plots_nn_inputs/code/nn3d_plots.slurm
#   DRYRUN=1 ... : the selection and plan only (nothing rendered), plan_dry.json.
# Outputs: $OUT/{NN1,NN2,NN3}/ (PNG + CAPTIONS.md only), $OUT_JSON/plan.json (selection, skips, checks).
# NN2 is gated on Job 1's data_oof.ok.json (skipped with a recorded reason when it is missing).
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:-$MAIN}
CODE=$MAIN/experiments/S5_3d/plots_nn_inputs/code
OUT=${OUT:-/orcd/pool/005/sanaamz/S5_3d/plots_nn_inputs/png_${SLURM_JOB_ID:-dry}_final}   # 29 Oct v3: a NEW folder (make_all refuses a non-empty one)
OUT_JSON=${OUT_JSON:-$MAIN/experiments/S5_3d/plots_nn_inputs/json/run_${SLURM_JOB_ID:-dry}_final}
GATE=${GATE:-$MAIN/experiments/S5_3d/g7port/run_v4/status/data_oof.ok.json}
RUNGS=${RUNGS:-r1}
NETS=${NETS:-nn1,nn2,nn3}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  code $CODE  ml3d tree $D  out $OUT  rungs $RUNGS"
( cd "$CODE" && sha256sum -c --quiet SHA256.txt ) || { echo "== STOP: plotting code differs from SHA256.txt"; exit 4; }
[ -d "$D/ml3d/g7" ] || { echo "== STOP: no ml3d/g7 under $D"; exit 4; }
[ -f "$GATE" ] && echo "== gate ok: $GATE" || echo "== gate MISSING: $GATE (NN2 will be skipped)"
: "${PYTHONPATH:=}"                  # plotenv.sh expands $PYTHONPATH (unset in batch): set -u would abort (job 27164222)
source $MAIN/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
PY=${PLOT_PY:-python}
DRY=""
[ "${DRYRUN:-0}" = 1 ] && DRY="--dry-run"
# DRYRUN_IGNORE_GATE=1: the dry run selects NN2 records on the Job 1 runs already finished; honoured ONLY with DRYRUN=1
# (make_all.py refuses --ignore-gate without --dry-run); the real job keeps the strict gate file test
[ "${DRYRUN:-0}" = 1 ] && [ "${DRYRUN_IGNORE_GATE:-0}" = 1 ] && DRY="$DRY --ignore-gate"
$PY -B "$CODE/make_all.py" --si-root "$D" --out "$OUT" --json "$OUT_JSON" --rungs "$RUNGS" --nn "$NETS" \
    --gate "$GATE" $DRY
rc=$?
echo "== done rc $rc  $(date)"
exit $rc

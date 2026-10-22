#!/bin/bash
#SBATCH -J ml3d_plots
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/inloop_20261022/%x.%j.log
# The plots of the 3-D ML lane (CPU, the plot venv env_plots of tools/runplots: no GPU, no jax needed).  NOT submitted by
# the agent that wrote it.  Log directory (Slurm does not create it):  mkdir -p ml3d/jobs/logs/inloop_20261022   then from
# the SI root (defaults = the save tree of V:/PLAN_3D_SAVE_TREE.md under ML3D_POOL):
#     ROWS="experiments/S5_3d/runs/comparators_20261022 <S5 three-step rows>" sbatch ml3d/jobs/ml3d_plots.slurm
# Writes $POOL/results/plots/{training_20261022/<model>, fields_20261022/<case>, performance_20261022/<case>}/{png,md}
# (PNG-only png/, captions.md + perf_rows.md in md/): training artefacts, network inputs, fields (ml3d/plots3d.py) and the
# comparator-style performance plots (ml3d/perf3d.py; the ML arm rows from results/inloop_20261022).  DRYRUN=1 prints and
# runs nothing.
# No time request (partition default).  Resume: rerun the same command; every plot is rewritten from the records.
set -u
# code may run from a separately deployed tree (S5_CODE_ROOT, the s5_probe.slurm pattern); the plot env, the price tables and
# the logs are the MAIN tree's
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:-$MAIN}
run() { echo "== $*"; if [ "${DRYRUN:-0}" = 1 ]; then return 0; fi; "$@"; }
if [ "${DRYRUN:-0}" != 1 ]; then
  source $MAIN/tools/runplots/tools/plotenv.sh
  cd $D
  ( sha256sum -c --quiet ml3d/jobs/SHA256.txt ) || { echo "== STOP: code differs from ml3d/jobs/SHA256.txt"; exit 4; }
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
PY=${PLOT_PY:-python}
POOL=${ML3D_POOL:-/orcd/pool/005/sanaamz/ml3d}
MODELS=${MODELS:-$POOL/models/nets_20261022} DATA=${DATA:-$POOL/data/training_data_20261022}
INLOOP=${INLOOP:-$POOL/results/inloop_20261022} OUT=${OUT:-$POOL/results/plots}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-dry}  out ${OUT:-unset}"
run $PY -B -m ml3d.plots3d all --models "$MODELS" --root "$DATA" --split ${SPLIT:-val} --eval "$INLOOP" \
    --names "${NAMES:-n2_dil4_full,n2_dil4_sep,n3_v1,est2_v1,p1_small}" --out "${OUT:?}"
run $PY -B -m ml3d.perf3d ${ROWS:?} "$INLOOP" --out "$OUT" --sub performance_20261022 --prices "${PRICES:-$MAIN/experiments/S5_3d/prices/step_profile_20261022}"
echo "== done $(date)"
exit 0

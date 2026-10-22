#!/bin/bash
#SBATCH -J ml3d_plots
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/%x.%j.log
# The plots of the 3-D ML lane (CPU, the plot venv env_plots of tools/runplots: no GPU, no jax needed).  NOT submitted by
# the agent that wrote it.  Log directory (Slurm does not create it):  mkdir -p ml3d/jobs/logs   then from the SI root
#     MODELS=<models dir> DATA=<data root> EVAL=<lane results dir> ROWS="<s5 rows dir> <arms rows dir>" OUT=<plots dir> \
#     sbatch ml3d/jobs/ml3d_plots.slurm
# Writes OUT/png/<sub>/*.png (PNG only) and OUT/md/<sub>/captions.md (+ perf_rows.md): training artefacts, network inputs,
# fields (ml3d/plots3d.py) and the comparator-style performance plots (ml3d/perf3d.py).  DRYRUN=1 prints and runs nothing.
# No time request (partition default).  Resume: rerun the same command; every plot is rewritten from the records.
set -u
D=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
run() { echo "== $*"; if [ "${DRYRUN:-0}" = 1 ]; then return 0; fi; "$@"; }
if [ "${DRYRUN:-0}" != 1 ]; then
  source $D/tools/runplots/tools/plotenv.sh
  cd $D
  ( sha256sum -c --quiet ml3d/jobs/SHA256.txt ) || { echo "== STOP: code differs from ml3d/jobs/SHA256.txt"; exit 4; }
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
PY=${PLOT_PY:-python}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-dry}  out ${OUT:-unset}"
run $PY -B -m ml3d.plots3d all --models "${MODELS:?}" --root "${DATA:?}" --split ${SPLIT:-val} --eval "${EVAL:?}/inloop" \
    --names "${NAMES:-n2_dil4_full,n2_dil4_sep,n3_v1,est2_v1,p1_small}" --out "${OUT:?}"
run $PY -B -m ml3d.perf3d ${ROWS:?} --out "${OUT:?}" --sub performance --prices "${PRICES:-experiments/S5_3d/prices/step_profile_20261022}"
echo "== done $(date)"
exit 0

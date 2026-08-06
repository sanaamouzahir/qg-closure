#!/bin/bash
# nr_plots_orcd.sbatch -- v4-NR input/target inspection figures (CPU only).
# Renders through the PRODUCTION dataset path (nr_plot_training_fields.py).
# Submit: sbatch -J nrplots_<case> scripts/orcd/nr_plots_orcd.sbatch \
#            --config conf_piff_nr_fpc_v4.yaml --outdir plots_v4nr/FPC --case FPC
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[nr_plots] node=$(hostname)"
echo "[nr_plots] cmd: python -u nr_plot_training_fields.py $*"
python -u nr_plot_training_fields.py "$@"

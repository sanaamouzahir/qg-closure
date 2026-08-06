#!/bin/bash
# nr_gate_orcd.sbatch -- v4-NR launch gate: one-batch smoke test THEN the
# input/target inspection figures, in one CPU job. `set -e` means a failed
# smoke test stops the job before any figure is written, so a figure folder
# existing implies its gate passed.
# Submit: sbatch -J nrgate_FPC scripts/orcd/nr_gate_orcd.sbatch \
#            conf_piff_nr_fpc_v4.yaml plots_v4nr/FPC FPC
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 3:00:00
#SBATCH -o %x.%j.log

set -e
CONF="$1"; OUT="$2"; CASE="$3"
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[nr_gate] node=$(hostname) case=$CASE conf=$CONF out=$OUT"
echo "[nr_gate] sha256(dataset_piff.py)=$(sha256sum dataset_piff.py | cut -c1-16)"
echo "[nr_gate] sha256(nr_plot_training_fields.py)=$(sha256sum nr_plot_training_fields.py | cut -c1-16)"

echo "=========== GATE 1: one-batch smoke ==========="
python -u nr_smoke.py --config "$CONF" --case "$CASE"

echo "=========== GATE 2: inspection figures ==========="
python -u nr_plot_training_fields.py --config "$CONF" --outdir "$OUT" --case "$CASE"
echo "[nr_gate] COMPLETE"

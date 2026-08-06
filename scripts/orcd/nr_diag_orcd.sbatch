#!/bin/bash
# nr_diag_orcd.sbatch -- v4-NR a-priori diagnostic suite (CPU; the GPUs stay
# free for training under the 2-GPU QOS cap).
# Submit: sbatch -J nrdiag_FPC scripts/orcd/nr_diag_orcd.sbatch \
#            runs_piff/nr_fpc_v4/best.pt diagnostics_v4nr/FPC FPC
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 4:00:00
#SBATCH -o %x.%j.log

set -e
CKPT="$1"; OUT="$2"; CASE="$3"
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[nr_diag] node=$(hostname) case=$CASE ckpt=$CKPT"
echo "[nr_diag] sha256(nr_apriori_diag.py)=$(sha256sum nr_apriori_diag.py | cut -c1-16)"
echo "[nr_diag] sha256(metrics.py)=$(sha256sum metrics.py | cut -c1-16)"
python -u nr_apriori_diag.py --ckpt "$CKPT" --outdir "$OUT" --case "$CASE" \
       --device cpu --max-frames-per-member 100
echo "[nr_diag] COMPLETE"

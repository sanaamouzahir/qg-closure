#!/bin/bash
# ood_gate_orcd.sbatch -- METHOD 3 input-space density gate on ORCD.
# CPU (evaluation/fitting stage; the diagnostics-never-GPU ruling and the
# 2-GPU QOS cap both point at mit_normal). First arg = subcommand
# ('fit' or 'score'), rest forwarded to ood_gate.py verbatim.
#
# Submit (via the mseas cm-orcd relay, NEVER direct):
#   sbatch -J oodgate_fpc scripts/orcd/ood_gate_orcd.sbatch fit \
#       --config conf_piff_nr_fpc_v4_ens.yaml --out gates/fpc_gate.npz
#   sbatch -J oodscore_fpc scripts/orcd/ood_gate_orcd.sbatch score \
#       --gate gates/fpc_gate.npz \
#       --run-dir "$HOME/qg-data/SGS_closure_ensemble_noreflection/FPC-telS-A" \
#       --out gates/scores_fpc_telSA
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 3:00:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export QG_SGS_DATA_ROOT="$HOME/qg-data/SGS_closure_ensemble"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
CMD=$1; shift
echo "[ood_gate] node=$(hostname) cmd=$CMD args=$*"
for f in ood_gate.py ood_gmm.py ood_summaries.py dataset_piff.py; do
  echo "[ood_gate] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done
python -u ood_gate.py "$CMD" "$@"
echo "[ood_gate] COMPLETE"

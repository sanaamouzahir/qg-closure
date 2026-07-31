#!/bin/bash
# orcd_env_setup.sh -- ONE-TIME environment build on MIT ORCD (Engaging).
# Run ON an ORCD login node from the repo root:  bash scripts/orcd/orcd_env_setup.sh
#
# Layout it assumes/creates (ORCD migration, 2026-07-31):
#   $HOME/qg-closure                      repo checkout (branch exp/sgs-closure)
#   $HOME/qg-data/SGS_closure_ensemble/   member data (rsync'd from mseas)
#   $HOME/qg-data/runs_piff_champions/    v3 + gpres champion run dirs from mseas
#   $HOME/qg-env-piff                     python venv (this script builds it)
# The mseas-absolute run paths inside conf_piff_*.yaml are remapped at load
# time via QG_SGS_DATA_ROOT (see dataset_piff.load_conf) -- confs stay
# byte-identical across clusters.
set -euo pipefail

ENV="$HOME/qg-env-piff"

# python: prefer an ORCD miniforge module, fall back to system python3
if command -v module >/dev/null 2>&1; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
PY=$(command -v python3)
echo "[setup] python: $PY ($($PY --version 2>&1))"

if [ ! -d "$ENV" ]; then
    $PY -m venv "$ENV"
fi
source "$ENV/bin/activate"
pip install --upgrade pip
# torch default wheel is CUDA-enabled (cu12) -- right for H200/H100/L40S
pip install torch numpy scipy matplotlib pyyaml gpytorch tqdm

# champion ckpts into the repo's runs_piff (the ladder addresses them there)
M="$HOME/qg-closure/ml_closure"
mkdir -p "$M/runs_piff"
for d in "$HOME"/qg-data/runs_piff_champions/*/; do
    n=$(basename "$d")
    [ -e "$M/runs_piff/$n" ] || cp -r "$d" "$M/runs_piff/$n"
done

echo "[setup] smoke: conf load + data remap + one RunData"
cd "$M"
QG_SGS_DATA_ROOT="$HOME/qg-data/SGS_closure_ensemble" python - <<'EOF'
import dataset_piff as dp
conf = dp.load_conf('conf_piff_fpc_cnn_v3r.yaml')
print('remapped run[0]:', conf['data']['runs'][0])
rd = dp.RunData(conf['data']['runs'][0], conf)
print('SMOKE_OK member frames:', len(rd.times))
EOF
echo "[setup] DONE"

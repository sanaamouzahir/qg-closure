#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
# env pick: prefer qg-env-piff, fall back to qg-env if cuda is absent
PY=$ROOT/qg-env-piff/bin/python
if ! $PY -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  PY=$ROOT/qg-env/bin/python
fi
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
cd $ROOT/qg-sgs-closure/ml_closure
$PY nr_twin_fine.py $ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/FPC-const \
  DNS_LES_s8_specg_jac32_dl15.npz 45.0 15.0 200

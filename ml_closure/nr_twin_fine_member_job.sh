#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# Parameterized twin-fine decorrelation ladder (ORDER 4b method, byte-same
# payload nr_twin_fine.py).  Usage:
#   qsub -q ibgpu.q -l gpu=1 -N <name> nr_twin_fine_member_job.sh \
#        <MEMBER> <t0> <horizon> <metric_every>
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
PY=$ROOT/qg-env-piff/bin/python
if ! $PY -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  PY=$ROOT/qg-env/bin/python
fi
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
MEMBER=$1
T0=$2
HORIZON=$3
METRIC_EVERY=$4
cd $ROOT/qg-sgs-closure/ml_closure && \
$PY nr_twin_fine.py \
  $ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/$MEMBER \
  DNS_LES_s8_specg_jac32_dl15.npz $T0 $HORIZON $METRIC_EVERY

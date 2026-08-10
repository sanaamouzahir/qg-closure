#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# Truth-leg audit (Sanaa 2026-08-07): prove every delivered truth leg is
# the STORED product, and measure the arm IC against it.  CPU only.
# L017: the payload is the tracked .py file -- never a heredoc.
set +e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python
OUT=${OUT:-$ROOT/qg-sgs-closure/reports/fp_extract}

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) truth-leg audit"
sha256sum audit_truth_leg.py audit_truth_job.sh

nice -n 19 ionice -c3 $PY audit_truth_leg.py \
  --ens "$ENS" --expect "$CODE/fp_stage/audit_expect.json" \
  --arm "FPC-const:SMAG=NR_ref_smag_cs0.15_houli_20p" \
  --arm "FPC-const:LES=NR_ref_none_houli" \
  --arm "FPCape-const:SMAG=NR_ref_smag_cs0.15_houli_11p" \
  --arm "FPCape-const:LES=NR_ref_none_houli_t45" \
  --arm "FPSub-sail_3900:SMAG=NR_ref_smag_cs0.15_houli_8p" \
  --arm "FPSub-sail_3900:LES=NR_ref_none_houli_t45_8p" \
  --out "$OUT/audit_truth_leg.json"
echo "[job] done $(date -Is) rc=$?"

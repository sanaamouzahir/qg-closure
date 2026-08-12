#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# FPSq-chirp delivery pulls, steps 2+3 continuation (job 1853146's step 1
# completed: forces_dns_FPSq-chirp written, [V] corr 1.0000; its step 2
# died on an argparse slip -- the --ref-D edit had displaced --out, fixed
# and redeployed).  Same payloads and constants as pull_sq_delivery_job.sh.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
PY=$ROOT/qg-env-piff/bin/python
M=$ENS/FPSq-chirp
TS=3.712797236995479
RD=1.256637061435918
RDSRC="DATASET_MANIFEST.md square_prism: side = mask.side (Adopted D), the frontal reference length"

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) sq delivery pulls steps 2+3"
sha256sum nr_force_extract.py nr_force_window.py extract_forces_probes.py \
          force_extraction.py nr_common.py nr_force_acc.py

echo "[job] --- 2. Cd/Cl stage (LES + SMAG + DNS + LES-CNN) ---"
nice -n 19 ionice -c3 $PY nr_force_extract.py \
    --member "$M" \
    --arm "LES=$M/NR_ref_none_houli_25p:$M/NR_ref_none_houli_25p" \
    --arm "SMAG=$M/NR_ref_smag_cs0.15_houli_25p:$M/NR_ref_smag_cs0.15_houli_25p" \
    --lockstep-forces "$M/NR_SGSBRINK_25P/forces.csv" \
    --dns-forces "$CODE/fp_stage/forces_dns_FPSq-chirp.npz" \
    --dns-scalars "$M/scalars.npz" \
    --t-shed $TS \
    --ref-D $RD --ref-D-source "$RDSRC" \
    --out "$ROOT/nn_rollout_pull/final7_geom/cdcl_stage_sq"

echo "[job] --- 3. forces + probes stage (fDNS/SMAG/LES) ---"
nice -n 19 ionice -c3 $PY extract_forces_probes.py \
    --member "$M" \
    --probe-meta "$M/NR_SGSBRINK_25P/meta.json" \
    --arm "SMAG=$M/NR_ref_smag_cs0.15_houli_25p" \
    --arm "LES=$M/NR_ref_none_houli_25p" \
    --t-shed $TS \
    --ref-D $RD --ref-D-source "$RDSRC" \
    --out "$ROOT/nn_rollout_pull/final7_geom/fp_stage_sq"

echo "[job] done $(date -Is)"

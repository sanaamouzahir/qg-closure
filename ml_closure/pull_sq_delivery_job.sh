#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# FPSq-chirp delivery pulls, mseas leg -- one CPU job, tracked payloads
# (L017).  The pull_sub6_delivery_job.sh pattern with sq constants:
#   t_shed 3.712797236995479 (mean_shed_period, all three arms' meta),
#   25p reference arms, lockstep force record relayed from ORCD
#   (NR_SGSBRINK_25P, Slurm 20289456; sha256-verified hop).
# Steps 1 (sq01/sq05 bundles: job 1853140) and the sq07 lockstep bundle
# (ORCD Slurm 20308318) run elsewhere; this job does the FORCE/PROBE
# stages:
#   1. extract_forces_dns.py     DNS body-force leg (fine field record)
#   2. nr_force_extract.py       4-leg Cd/Cl stage (LES+SMAG+DNS+LES-CNN)
#   3. extract_forces_probes.py  C2/C4 stage (fDNS + SMAG + LES legs)
#
# REFERENCE LENGTH (the one sq-specific ruling): the square prism's
# drag/lift coefficients are normalised by the manifest-certified SIDE
#   D_ref = 1.256637061435918   (DATASET_MANIFEST.md: "Adopted: D =
#   1.256637"; machine-block table.meta.D)
# NOT by the chi circle-equivalent 1.4229738718645 -- the frontal length
# of a square is its side.  Passed via --ref-D on all three extractors
# alike (L009: one override, every producer), recorded in every json.
# The coarse arms' own forces.csv header normalisation note is advisory;
# Cd/Cl are recomputed here from the raw I_u/I_v integrals.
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
echo "[job] $JOB_ID $(date -Is) sq delivery pulls (forces/probes)"
echo "[job] deployed file hashes:"
sha256sum extract_forces_dns.py nr_force_extract.py nr_force_window.py \
          extract_forces_probes.py force_extraction.py nr_common.py \
          nr_force_acc.py metrics.py pull_sq_delivery_job.sh

echo "[job] --- 1. DNS force leg (fine field record) ---"
nice -n 19 ionice -c3 $PY extract_forces_dns.py \
    --member "$M" --t-shed $TS \
    --ref-D $RD --ref-D-source "$RDSRC" \
    --out "$CODE/fp_stage"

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

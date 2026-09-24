#!/bin/bash
#SBATCH -J p2_K0_triage
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x.%j.log
# P2 lane K0 (C3_mu1em6 rerun, constant kappa = 0.216) NaN triage after pre-flight 23692321 (CPU; triage_nan.py).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/K0
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$PY triage_nan.py
r=$?
echo "== exit $r  $(date)"
exit $r

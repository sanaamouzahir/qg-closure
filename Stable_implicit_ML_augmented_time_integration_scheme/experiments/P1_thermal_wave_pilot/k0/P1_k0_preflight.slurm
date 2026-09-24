#!/bin/bash
#SBATCH -J p1k0pre
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x.%j.log
# P1 lane k0 pre-flight (spec section 6): CPU, 32^3, no GPU.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P1_thermal_wave_pilot/k0
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$D/env/bin/python preflight.py
r=$?
echo "== exit $r  $(date)"
exit $r

#!/bin/bash
#SBATCH -J p1_10k0_pre
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x.%j.log
# P1 lane 10k0 pre-flight (P1_SPEC.md sec. 6): CPU, 32^3, no GPU.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P1_thermal_wave_pilot/10k0
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
echo "== committed JSONs vs rebuild from the REMOTE JAX-Fluids TGV file"
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
$PY preflight.py
r=$?
echo "== exit $r  $(date)"
exit $r

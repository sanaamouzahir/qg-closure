#!/bin/bash
#SBATCH -J p3_BLOBc_k3_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_BLOBc_k3_diag.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6 (BLOBc_k3): diagnostics.py (CPU) on this run, then the compare_grid.py smoke test on the REAL tables
# (this run against itself -> tables/compare_grid_selftest/; G1 is expected to fail there: same grid, ratio 1).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done
cd $E
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit + sha256 of every deployed payload file)"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
$PY compare_grid.py --coarse .. --fine .. --out-dir ../tables/compare_grid_selftest
r2=$?
echo "== compare_grid self-test exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2

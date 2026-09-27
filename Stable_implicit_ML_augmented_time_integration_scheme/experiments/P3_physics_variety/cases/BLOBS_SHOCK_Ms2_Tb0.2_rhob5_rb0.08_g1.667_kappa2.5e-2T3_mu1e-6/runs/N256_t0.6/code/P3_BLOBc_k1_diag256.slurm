#!/bin/bash
#SBATCH -J p3_BLOBc_k1_diag256
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder after the chain: sbatch P3_BLOBc_k1_diag256.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1) 256^3: dedupe_restart_h5.py (moves bitwise-equal forced restart outputs to
# output/restart_forced_h5/), diagnostics.py, then compare_grid.py 128 vs 256 (P3_DESIGN sec. 3/7 gates, unchanged).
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
$PY dedupe_restart_h5.py ..
r0=$?
echo "== dedupe exit $r0  $(date)"
[ $r0 -ne 0 ] && exit $r0
$PY diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
$PY compare_grid.py --coarse ../../N128_t1.0 --fine ..
r2=$?
echo "== compare_grid (128 vs 256) exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2

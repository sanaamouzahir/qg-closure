#!/bin/bash
#SBATCH -J p3_SLABp_k2_limmap32
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_SLABp_k2_limmap32.slurm
# P3 SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6 (SLABp_k2): limiter_map.py on the 32^3 SCAN run of the same case (../../N32_t1.0,
# read-only), snapshots t >= 0.7 (where the 32^3 limiter counts are); output in THIS run's tables/.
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
$PY limiter_map.py --run-dir ../../N32_t1.0 --out ../tables/limiter_map_N32.json --t-min 0.7
r=$?
echo "== limiter_map (N32 scan) exit $r  $(date)"
exit $r

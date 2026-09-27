#!/bin/bash
#SBATCH -J p3_BLOBc_k1_pooltest
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder BEFORE the chain: sbatch P3_BLOBc_k1_pooltest.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1) 256^3: output/ and snapshots/ live on ORCD POOL (/orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/{output,snapshots}, coordinator
# approval 2026-09-26: HOME at 189.7/200 GB).  This job (compute node) creates the POOL dirs and the two symlinks if
# absent (never replaces an existing path), then pool_check.py: write/read through each link, and the consumers' glob
# patterns (run_chain/dedupe/diagnostics, runplots paths.h5_files, snapshots) through directory symlinks.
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
mkdir -p /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/output /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/snapshots
for s in output snapshots; do
  if [ -L ../$s ]; then echo "== ../$s already a symlink -> $(readlink ../$s)";
  elif [ -e ../$s ]; then echo "== FATAL ../$s exists and is not a symlink (not replacing it)"; exit 2;
  else ln -s /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/$s ../$s && echo "== linked ../$s -> /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/$s"; fi
done
ls -la ../ | grep -E "output|snapshots"
$PY pool_check.py --pool-root /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6 --runplots $D/tools
r=$?
echo "== pool_check exit $r  $(date)"
exit $r

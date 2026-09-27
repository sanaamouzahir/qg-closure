#!/bin/bash
#SBATCH -J p3_BLOBc_k1_mem256
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_BLOBc_k1_mem256.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1) 256^3 MEMORY PRE-FLIGHT on one L40S: run_chain.py, 20 steps from the IC into a fresh
# ~/scratch/p3_mem256_<jobid>/ root (--no-post), peak device memory from jax memory_stats (--mem-report) and from
# nvidia-smi sampled every 0.5 s.  XLA preallocation off so the numbers are the real footprint.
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
export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
S=$HOME/scratch/p3_mem256_${SLURM_JOB_ID}
mkdir -p "$HOME/scratch" && mkdir "$S" || { echo "== FATAL cannot create fresh $S"; exit 2; }
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits -lms 500 > "$S/nvsmi.csv" &
NV=$!
$PY run_chain.py --N 256 --run-root "$S/probe" --stop-after-steps 20 --no-post --mem-report --wall-budget-s 2400
r=$?
kill $NV 2>/dev/null
echo "== nvidia-smi peak memory.used (MiB): $(awk -F, 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$S/nvsmi.csv") of $(head -1 "$S/nvsmi.csv" | awk -F, '{print $3}')"
echo "== run_chain exit $r  $(date)"
exit $r

#!/bin/bash
#SBATCH -J p3_BLOBc_k1_chain256
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (HOME) ; output/ and snapshots/ are POOL symlinks (/orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6).  Submit FROM this code/ folder; chain links with sbatch --dependency=afterany:<prev>.
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1) 256^3 to t_end = 0.6: ONE link of the restart chain (the same script for every
# link; run_chain.py decides from on-disk state: segment 1 from the IC, later segments restart from the LAST h5; a link
# after completion runs the post-steps or exits 0; after an abort exits 3).  Wall guard 5.5 h (19800 s) of the 6 h
# slot, checked before every step.  Status: ../tables/chain_status.json, ../setup/chain_state.json.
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
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
cmp ../setup/numerical_setup.json $EXP/P2_point_explosion/cases/blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/setup/numerical_setup.json && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || { echo "== FATAL numerical_setup differs from P2"; exit 3; }
for s in output snapshots; do [ -L ../$s ] || { echo "== FATAL ../$s is not a symlink to POOL (the big data must not go to HOME)"; exit 2; }; echo "== ../$s -> $(readlink ../$s)"; done
export PYTHONDONTWRITEBYTECODE=1
$PY run_chain.py --N 256 --ntimed 3 --wall-budget-s 19800
r=$?
echo "== run_chain exit $r  $(date)"
cat ../tables/chain_status.json 2>/dev/null
exit $r

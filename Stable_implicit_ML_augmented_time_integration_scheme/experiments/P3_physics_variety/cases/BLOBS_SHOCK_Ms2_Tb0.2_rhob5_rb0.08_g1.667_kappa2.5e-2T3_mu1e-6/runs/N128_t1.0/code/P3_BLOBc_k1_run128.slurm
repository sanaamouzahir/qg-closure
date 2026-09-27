#!/bin/bash
#SBATCH -J p3_BLOBc_k1_run128
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs (mkdir -p ../logs before sbatch).  Submit FROM this code/ folder: sbatch P3_BLOBc_k1_run128.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1): 128^3 production run to t_end = 1.0 (P3_DESIGN sec. 2/6), hardened L018 guard,
# wall budget 19800 s of the slot so the post-steps (h5 -> npy, t_f) always run.  One P3 GPU job at a time.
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
$PY run_pilot.py --N 128 --ntimed 10 --wall-budget-s 19800
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r

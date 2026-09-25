#!/bin/bash
#SBATCH -J p2_Q1_128_run
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane Q1_128 (lane Q1 = baseline C3_mu1em6 + sustained Gaussian energy source, at 128^3): simulate() to t=1.2,
# h5 -> conservative .npy, t_f on the t=0.5 snapshot. Sec.-8 diagnostics run afterwards in P2_Q1_128_diag.slurm (CPU).
# Wall budget 5.5 h of the 6 h slot (as C3_128) so the post-steps still run.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/Q1_128
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
cmp case_Q1_128.json ../Q1/case_Q1_128.json && echo "== case_Q1_128.json byte-equals ../Q1/case_Q1_128.json" || { echo "== FATAL case differs from ../Q1"; exit 3; }
$PY run_pilot.py --N 128 --ntimed 10 --tf-time 0.5 --wall-budget-s 19800
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r

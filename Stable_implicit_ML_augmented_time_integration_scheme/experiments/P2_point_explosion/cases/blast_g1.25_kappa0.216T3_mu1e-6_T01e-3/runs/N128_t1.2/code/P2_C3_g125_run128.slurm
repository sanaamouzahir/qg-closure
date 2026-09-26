#!/bin/bash
#SBATCH -J p2_C3g125_run128
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 case blast_g1.25_kappa0.216T3_mu1e-6_T01e-3 (lane C3_g125) run N128_t1.2: 128^3 simulate() to t=1.2 (grid test of the 64^3 stiffness ratio),
# h5 -> conservative .npy, t_f on the t=0.5 snapshot. Diagnostics + compare_centre run afterwards in P2_C3_g125_diag128.slurm (CPU). Wall budget 5.5 h of the 6 h slot.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"   # 2026-09-25 fix: this run's code/ = the submit dir
# (no absolute archive path: a scratch copy of <run>/{code,setup} is self-contained and never touches the archive)
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done   # same walk-up as the python E1_CODE
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
cmp ../setup/case_C3_g125_128.json ../../N64_t1.2/setup/case_C3_g125_128.json && echo "== case_C3_g125_128.json byte-equals the N64_t1.2 setup copy" || { echo "== FATAL case differs from N64_t1.2/setup"; exit 3; }
$PY run_pilot.py --N 128 --ntimed 10 --tf-time 0.5 --wall-budget-s 19800
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r

#!/bin/bash
#SBATCH -J p3_BLOBS_cold_scan32
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs (mkdir -p logs before sbatch).  Submit FROM family_jobs/: sbatch P3_BLOBS_cold_scan32.slurm
# P3 family BLOBS_cold: GPU 32^3 scans of its 3 kappa0 tries to t_end = 1.0, sequentially (P3_DESIGN sec. 2).
# Wall budget per try = (7200 - 300 - elapsed)/(tries left) - 150 s, so a slow try cannot starve the later ones of
# more than their share and the post-steps (h5 -> npy, t_f) always run.  One P3 GPU job at a time (P3_SPEC).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
F="${SLURM_SUBMIT_DIR:?sbatch this file from family_jobs/}"
[ "$(basename "$F")" = family_jobs ] || { echo "== FATAL submit dir $F is not family_jobs/"; exit 2; }
P3=$(dirname "$F")
EXP=$(dirname "$P3")
PY=$D/env/bin/python
RUNS=(
  "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N32_t1.0"
  "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa5.0e-2T3_mu1e-6/runs/N32_t1.0"
  "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa1.0e-1T3_mu1e-6/runs/N32_t1.0"
)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum $F/*.slurm
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
rc_all=0
export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for k in 0 1 2; do
  R=$P3/cases/${RUNS[$k]}
  echo "==================== try $((k+1)): $R"
  cd $R/code || { echo "== FATAL no $R/code"; rc_all=2; continue; }
  mkdir -p ../logs
  cat PROVENANCE.txt
  sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
  $PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; rc_all=3; continue; }
  B=$(( (7200 - 300 - SECONDS) / (3 - k) - 150 ))
  echo "== wall budget for this try: $B s (elapsed $SECONDS s)"
  $PY run_pilot.py --N 32 --ntimed 10 --wall-budget-s $B
  r=$?
  echo "== try $((k+1)) run_pilot exit $r  $(date)"
  [ $r -ne 0 ] && rc_all=$r
done
echo "== all tries done rc_all=$rc_all  $(date)"
exit $rc_all

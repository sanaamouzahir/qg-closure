#!/bin/bash
#SBATCH -J p3_SLAB_pres_pre3
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs (mkdir -p logs before sbatch).  Submit FROM family_jobs/: sbatch P3_SLAB_pres_preflight.slurm
# P3 family SLAB_pres: CPU 32^3 pre-flights of its 3 kappa0 tries, sequentially (each try's own code/, byte copies).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
F="${SLURM_SUBMIT_DIR:?sbatch this file from family_jobs/}"
[ "$(basename "$F")" = family_jobs ] || { echo "== FATAL submit dir $F is not family_jobs/"; exit 2; }
P3=$(dirname "$F")
EXP=$(dirname "$P3")
PY=$D/env/bin/python
RUNS=(
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6/runs/N32_t1.0"
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N32_t1.0"
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa1.944T3_mu1e-6/runs/N32_t1.0"
)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum $F/*.slurm
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
rc_all=0
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
for k in 0 1 2; do
  R=$P3/cases/${RUNS[$k]}
  echo "==================== try $((k+1)): $R"
  cd $R/code || { echo "== FATAL no $R/code"; rc_all=2; continue; }
  mkdir -p ../logs
  cat PROVENANCE.txt
  sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
  $PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; rc_all=3; continue; }
  cmp ../setup/numerical_setup.json $EXP/P2_point_explosion/cases/blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/setup/numerical_setup.json && echo "== numerical_setup.json byte-equals P2 N64_t1.2" || { echo "== FATAL numerical_setup differs from P2"; rc_all=3; continue; }
  $PY preflight.py
  r=$?
  echo "== try $((k+1)) preflight exit $r  $(date)"
  [ $r -ne 0 ] && rc_all=$r
done
echo "== all tries done rc_all=$rc_all  $(date)"
exit $rc_all

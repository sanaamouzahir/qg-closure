#!/bin/bash
#SBATCH -J p3_preflight_equiv
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs (mkdir -p logs before sbatch).  Submit FROM family_jobs/: sbatch P3_preflight_equiv.slurm
# P3 pre-flight equivalence (condition (a) of the cold-cloud deploy): the REFRESHED shared P3 code (byte copies in the
# newly deployed BLOBc_k1 N32 run's code/) runs build_case --check and preflight.py on a SCRATCH copy of one archived
# N32 run per family (TGV_k1, SLABi_k1, SLABp_k1, KH_k1, BLOB_k1); preflight.json is compared key by key with the
# archived one (preflight_equiv_cmp.py; ignored only: build_s, devices, case_json).  Archived runs are read-only:
# only setup/*.json and preflight/N32/tables/preflight.json are READ; everything is written under ~/scratch.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
F="${SLURM_SUBMIT_DIR:?sbatch this file from family_jobs/}"
[ "$(basename "$F")" = family_jobs ] || { echo "== FATAL submit dir $F is not family_jobs/"; exit 2; }
P3=$(dirname "$F"); EXP=$(dirname "$P3")
PY=$D/env/bin/python
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
NEW=$P3/cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N32_t1.0/code
[ -f $NEW/p3_cases.py ] || { echo "== FATAL refreshed code not deployed at $NEW"; exit 2; }
S=~/scratch/p3_preflight_equiv_${SLURM_JOB_ID}/experiments
mkdir -p $S/P3_physics_variety/cases
ln -s $EXP/E1_ad_rung_cost $S/E1_ad_rung_cost          # read-only import path of preflight.py (e1_wrapper)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  scratch $S"
echo "== sha256 of every code file this job runs (L017)"
sha256sum $F/P3_preflight_equiv.slurm $F/preflight_equiv_cmp.py $NEW/p3_cases.py $NEW/kappa_law.py $NEW/build_case.py $NEW/preflight.py $EXP/E1_ad_rung_cost/code/e1_wrapper.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RUNS=(
  "TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6/runs/N32_t4.5"
  "SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa6e-5T3_mu1e-6/runs/N32_t1.0"
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6/runs/N32_t1.0"
  "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa1e-3T3_mu1e-6/runs/N32_t2.0"
  "BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa1.2e-2T3_mu1e-6/runs/N32_t1.0"
)
rc_all=0
for r in "${RUNS[@]}"; do
  A=$P3/cases/$r; W=$S/P3_physics_variety/cases/$r
  echo "==================== $r"
  mkdir -p $W/code $W/setup
  cp $NEW/p3_cases.py $NEW/kappa_law.py $NEW/build_case.py $NEW/preflight.py $W/code/
  cp $A/setup/case_*.json $A/setup/numerical_setup.json $W/setup/
  (cd $W/code && sha256sum *.py ../setup/*.json)
  (cd $W/code && $PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check) || { echo "== build_case MISMATCH"; rc_all=3; continue; }
  (cd $W/code && $PY preflight.py > ../preflight_stdout.txt 2>&1); r1=$?
  echo "== new preflight exit $r1 ($(grep ALL_PASS $W/preflight_stdout.txt))"
  $PY $F/preflight_equiv_cmp.py $A/preflight/N32/tables/preflight.json $W/preflight/N32/tables/preflight.json; r2=$?
  [ $r1 -ne 0 ] && rc_all=$r1
  [ $r2 -ne 0 ] && rc_all=5
done
echo "== preflight equivalence done rc_all=$rc_all  $(date)"
exit $rc_all

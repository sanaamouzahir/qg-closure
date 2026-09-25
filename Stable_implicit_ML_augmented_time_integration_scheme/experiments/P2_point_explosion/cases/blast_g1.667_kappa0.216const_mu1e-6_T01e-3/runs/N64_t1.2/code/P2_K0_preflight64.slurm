#!/bin/bash
#SBATCH -J p2_K0_pre64
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane K0 (C3_mu1em6 rerun, constant kappa = 0.216) pre-flight (P2_SPEC.md sec. 7.1): CPU, 64^3 (env P2_PREFLIGHT_N=64), no GPU; includes the E1-wrapper check (not required in variant lanes; kept unchanged).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216const_mu1e-6_T01e-3/runs/N64_t1.2/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
echo "== committed JSONs vs rebuild from the REMOTE JAX-Fluids TGV file"
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
P2_PREFLIGHT_N=64 $PY preflight.py
r=$?
echo "== exit $r  $(date)"
exit $r

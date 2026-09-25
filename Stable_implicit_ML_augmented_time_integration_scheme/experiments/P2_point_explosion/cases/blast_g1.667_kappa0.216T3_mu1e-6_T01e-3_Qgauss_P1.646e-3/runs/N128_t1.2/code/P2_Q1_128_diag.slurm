#!/bin/bash
#SBATCH -J p2_Q1_128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane Q1_128: sec.-8 diagnostics + compare_centre.py (CPU) on this run (run root = ..).  From code/: sbatch P2_Q1_128_diag.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3/runs/N128_t1.2/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
# lane Q1_128: centre/cavity comparison vs lane Q1 = run ../../N64_t1.2 of this case (read-only), same physical shell bins on both grids
$D/env/bin/python compare_centre.py --r64 ../../N64_t1.2 --r128 ..
r2=$?
echo "== compare_centre exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2

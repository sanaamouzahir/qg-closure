#!/bin/bash
#SBATCH -J p2_Q10_128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane Q10_128: move the bitwise-equal forced restart outputs out of the h5 set (dedupe_restart_h5.py), then the
# sec.-8 diagnostics (CPU) on this run (run root = ..).  From code/: sbatch P2_Q10_128_diag.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N128_t1.1/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python dedupe_restart_h5.py .. || { echo "== FATAL dedupe"; exit 4; }
$D/env/bin/python diagnostics.py --run-dir ..
r=$?
echo "== exit $r  $(date)"
exit $r

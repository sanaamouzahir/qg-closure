#!/bin/bash
#SBATCH -J p2_C3g125_diag128
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 case blast_g1.25 (lane C3_g125) run N128_t1.2: sec.-8 diagnostics + compare_centre.py (CPU) on this run (run root = ..).  From code/: sbatch P2_C3_g125_diag128.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"   # 2026-09-25 fix: this run's code/ = the submit dir
# (no absolute archive path: a scratch copy of <run>/{code,setup} is self-contained and never touches the archive)
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done   # same walk-up as the python E1_CODE
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python diagnostics.py --run-dir ..
r=$?
echo "== diagnostics exit $r  $(date)"
# centre/cavity + diagnostics comparison vs run ../../N64_t1.2 of this case (read-only), same physical shell bins on both grids
$D/env/bin/python compare_centre.py --r64 ../../N64_t1.2 --r128 ..
r2=$?
echo "== compare_centre exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2

#!/bin/bash
#SBATCH -J p2S128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane S_128 sec.-8 diagnostics (CPU, no jax) incl. the Sedov comparison (sec. 8.5). Arg 1: run root (default .. = this run, layout v2).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"   # 2026-09-25 fix: this run's code/ = the submit dir
# (no absolute archive path: a scratch copy of <run>/{code,setup} is self-contained and never touches the archive)
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done   # same walk-up as the python E1_CODE
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
RUN=${1:-..}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  run ${RUN}"
echo "== provenance (L017)"; cat PROVENANCE.txt; sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python -c "import exactpack, numpy; print('exactpack', getattr(exactpack,'__file__',None), 'numpy', numpy.__version__)" || echo "== exactpack not importable"
$D/env/bin/python sedov_ref.py
$D/env/bin/python diagnostics.py --run-dir $RUN --sedov
r=$?
echo "== diagnostics exit $r  $(date)"
exit $r

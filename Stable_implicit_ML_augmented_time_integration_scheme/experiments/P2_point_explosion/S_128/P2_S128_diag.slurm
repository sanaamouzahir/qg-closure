#!/bin/bash
#SBATCH -J p2S128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane S_128 sec.-8 diagnostics (CPU, no jax) incl. the Sedov comparison (sec. 8.5). Arg 1: run dir (default results_128).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/S_128
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
RUN=${1:-results_128}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  run ${RUN}"
echo "== provenance (L017)"; cat PROVENANCE.txt; sha256sum *.py *.slurm *.json
$D/env/bin/python -c "import exactpack, numpy; print('exactpack', getattr(exactpack,'__file__',None), 'numpy', numpy.__version__)" || echo "== exactpack not importable"
$D/env/bin/python sedov_ref.py
$D/env/bin/python diagnostics.py --run-dir $RUN --sedov
r=$?
echo "== diagnostics exit $r  $(date)"
exit $r

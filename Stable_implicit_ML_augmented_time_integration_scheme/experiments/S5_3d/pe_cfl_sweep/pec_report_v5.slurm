#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J pec_rep5
# The ADDITIVE table rebuild (code/pec_report_v5.py; LOG.md D13), CPU, no jax.  Writes <PEC_OUT>/tables_v5; old tables kept.
#   sbatch -o <PEC_OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_OUT=<run folder>,PEC_POOL=<pool> pec_report_v3.slurm
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?}; CD=$D/experiments/S5_3d/pe_cfl_sweep/code; PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export JAX_PLATFORMS=cpu LTJ_JOB=pec LTJ_CASE_ROOT=${PEC_CASE_ROOT:-$PEC_POOL/cases}
cd "$D"
( cd $CD && timeout 300 $PY -B test_pec_v3.py && timeout 300 $PY -B test_pec_v4.py && timeout 300 $PY -B test_pec_relax.py ) || { echo "== STOP: test_pec_v3 failed"; exit 4; }
timeout 600 $PY -X faulthandler -B $CD/pec_report_v5.py --out "$PEC_OUT" --case-root "$LTJ_CASE_ROOT" --price-root "$PEC_POOL/prices" --final; rc=$?
[ $rc = 0 ] && ( cd "$PEC_OUT/tables_v5" && find . -type f -exec sha256sum {} + | sort -k2 > "$PEC_OUT/tables_v5.sha256" ) && echo "== tables_v5 sha256: $(wc -l < $PEC_OUT/tables_v5.sha256) files"
echo "== report v5 rc $rc"
exit $rc

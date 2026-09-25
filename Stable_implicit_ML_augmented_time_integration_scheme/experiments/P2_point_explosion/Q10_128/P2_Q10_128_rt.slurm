#!/bin/bash
#SBATCH -J p2_Q10_128_rt
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane Q10_128: restart-mechanics test (CPU, 32^3): straight 40 steps vs 20 + restart-from-h5 + 20 (restart_test.py),
# then the post-steps (--force-post) and the sec.-8 diagnostics on the chained test directory (smoke test of the
# multi-segment conversion / diagnostics path).  No GPU.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/Q10_128
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
echo "== case_Q10_128.json vs ../Q10/case_Q10_128.json:"; diff case_Q10_128.json ../Q10/case_Q10_128.json
echo "== numerical_setup.json vs ../Q10:"; cmp numerical_setup.json ../Q10/numerical_setup.json && echo IDENTICAL
rm -rf results_32_rt_straight results_32_rt_chain results_32_restart_test   # the test needs fresh dirs (own lane only)
$PY restart_test.py
r=$?
echo "== restart_test exit $r  $(date)"
$PY run_pilot.py --N 32 --results-dir results_32_rt_chain --save-step 20 --force-post --ntimed 3
echo "== force-post exit $?  $(date)"
$PY diagnostics.py --run-dir results_32_rt_chain
echo "== diagnostics (smoke) exit $?  $(date)"
exit $r

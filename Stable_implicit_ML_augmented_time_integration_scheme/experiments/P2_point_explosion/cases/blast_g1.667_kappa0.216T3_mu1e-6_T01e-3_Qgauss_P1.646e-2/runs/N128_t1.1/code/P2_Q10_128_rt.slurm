#!/bin/bash
#SBATCH -J p2_Q10_128_rt
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane Q10_128: restart-mechanics test (CPU, 32^3): straight 40 steps vs 20 + restart-from-h5 + 20 (restart_test.py),
# then the post-steps (--force-post) and the sec.-8 diagnostics on the chained test directory (smoke test of the
# multi-segment conversion / diagnostics path).  No GPU.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N128_t1.1/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
Q10S=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N64_t1.2/setup   # lane Q10 (64^3) setup, layout v2
echo "== case_Q10_128.json vs lane Q10 (N64_t1.2/setup):"; diff ../setup/case_Q10_128.json $Q10S/case_Q10_128.json
echo "== numerical_setup.json vs lane Q10:"; cmp ../setup/numerical_setup.json $Q10S/numerical_setup.json && echo IDENTICAL
rm -rf ../preflight/rt_straight_N32 ../preflight/rt_chain_N32 ../preflight/restart_test_N32   # the test needs fresh dirs (own run only)
$PY restart_test.py
r=$?
echo "== restart_test exit $r  $(date)"
$PY run_pilot.py --N 32 --run-root ../preflight/rt_chain_N32 --save-step 20 --force-post --ntimed 3
echo "== force-post exit $?  $(date)"
$PY diagnostics.py --run-dir ../preflight/rt_chain_N32
echo "== diagnostics (smoke) exit $?  $(date)"
exit $r

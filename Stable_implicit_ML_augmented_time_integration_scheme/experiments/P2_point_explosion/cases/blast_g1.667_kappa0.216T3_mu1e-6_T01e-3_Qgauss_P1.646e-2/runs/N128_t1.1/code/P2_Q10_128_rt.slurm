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
# multi-segment conversion / diagnostics path).  No GPU.  All outputs: a fresh ~/scratch/rt_<ts>_<jobid>/ (see below).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"   # 2026-09-25 fix: this run's code/ = the submit dir
# (no absolute archive path: a scratch copy of <run>/{code,setup} is self-contained and never touches the archive)
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done   # same walk-up as the python E1_CODE
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
Q10S=$EXP/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N64_t1.2/setup   # lane Q10 (64^3) setup, layout v2
echo "== case_Q10_128.json vs lane Q10 (N64_t1.2/setup):"; diff ../setup/case_Q10_128.json $Q10S/case_Q10_128.json
echo "== numerical_setup.json vs lane Q10:"; cmp ../setup/numerical_setup.json $Q10S/numerical_setup.json && echo IDENTICAL
# 2026-09-25 fix (deletion hazard): NO rm of anything.  Every test output goes to a FRESH scratch tree created here,
#   S = ~/scratch/rt_<YYYYmmdd_HHMMSS>_<jobid>/ ; the code and the setup/ inputs are COPIED into
#   S/experiments/<same relative path>/{code,setup} (+ E1's e1_wrapper.py, the python walks up to experiments/),
#   and the three tests run from that copy with --base-dir S / --run-root S/rt_chain_N32 / --run-dir S/rt_chain_N32.
#   Nothing under the submit dir's experiments/ tree is written (except this job's Slurm log in ../logs/).
TS=$(date +%Y%m%d_%H%M%S)
S=$HOME/scratch/rt_${TS}_${SLURM_JOB_ID}
mkdir -p "$HOME/scratch" && mkdir "$S" || { echo "== FATAL cannot create fresh $S"; exit 2; }   # mkdir (no -p): fails if it exists
T=$S/experiments/${E#$EXP/}                  # scratch copy of <run>/code
mkdir -p "$T" "$T/../setup" "$S/experiments/E1_ad_rung_cost/code"
cp -p *.py PROVENANCE.txt "$T/"
cp -p ../setup/case_*.json ../setup/numerical_setup.json "$T/../setup/"
cp -p $EXP/E1_ad_rung_cost/code/e1_wrapper.py "$S/experiments/E1_ad_rung_cost/code/"
echo "== scratch tree $S (copied inputs, sha256 source vs copy):"
(sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json $EXP/E1_ad_rung_cost/code/e1_wrapper.py | awk '{print $1}') > "$S/sha_src.txt"
(cd "$T" && sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json "$S/experiments/E1_ad_rung_cost/code/e1_wrapper.py" | awk '{print $1}') > "$S/sha_copy.txt"
cmp "$S/sha_src.txt" "$S/sha_copy.txt" && echo "== copies IDENTICAL" || { echo "== FATAL copy sha mismatch"; exit 2; }
cd "$T"
$PY restart_test.py --base-dir "$S"
r=$?
echo "== restart_test exit $r  $(date)"
$PY run_pilot.py --N 32 --run-root "$S/rt_chain_N32" --save-step 20 --force-post --ntimed 3
echo "== force-post exit $?  $(date)"
$PY diagnostics.py --run-dir "$S/rt_chain_N32"
echo "== diagnostics (smoke) exit $?  $(date)"
echo "== outputs in $S"
exit $r

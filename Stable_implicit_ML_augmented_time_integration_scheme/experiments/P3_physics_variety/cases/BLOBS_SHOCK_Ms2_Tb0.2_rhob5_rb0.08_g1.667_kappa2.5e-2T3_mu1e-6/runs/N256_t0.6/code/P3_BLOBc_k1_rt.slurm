#!/bin/bash
#SBATCH -J p3_BLOBc_k1_rt
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# log directory: <run>/logs.  Submit FROM this code/ folder: sbatch P3_BLOBc_k1_rt.slurm
# P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6 (BLOBc_k1): restart-mechanics test of run_chain.py (CPU, 32^3; copy of the P2 Q10_128 rt job):
# straight 40 steps vs 20 + restart-from-h5 + 20 (restart_test.py), then --force-post and diagnostics.py on the chained
# test directory (smoke test of the multi-segment conversion / diagnostics path).  All outputs in a FRESH
# ~/scratch/rt_<ts>_<jobid>/ tree (code + setup copied, sha-checked); nothing under experiments/ is written or deleted.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done
cd $E
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
echo "== provenance (L017: local git commit + sha256 of every deployed payload file)"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
TS=$(date +%Y%m%d_%H%M%S)
S=$HOME/scratch/rt_${TS}_${SLURM_JOB_ID}
mkdir -p "$HOME/scratch" && mkdir "$S" || { echo "== FATAL cannot create fresh $S"; exit 2; }
T=$S/experiments/${E#$EXP/}
mkdir -p "$T" "$T/../setup" "$S/experiments/E1_ad_rung_cost/code"
cp -p *.py PROVENANCE.txt "$T/"
cp -p ../setup/case_*.json ../setup/numerical_setup.json "$T/../setup/"
cp -p $EXP/E1_ad_rung_cost/code/e1_wrapper.py "$S/experiments/E1_ad_rung_cost/code/"
(sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json $EXP/E1_ad_rung_cost/code/e1_wrapper.py | awk '{print $1}') > "$S/sha_src.txt"
(cd "$T" && sha256sum *.py PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json "$S/experiments/E1_ad_rung_cost/code/e1_wrapper.py" | awk '{print $1}') > "$S/sha_copy.txt"
cmp "$S/sha_src.txt" "$S/sha_copy.txt" && echo "== copies IDENTICAL" || { echo "== FATAL copy sha mismatch"; exit 2; }
cd "$T"
$PY restart_test.py --base-dir "$S"
r=$?
echo "== restart_test exit $r  $(date)"
$PY run_chain.py --N 32 --run-root "$S/rt_chain_N32" --save-step 20 --force-post --ntimed 1
echo "== force-post exit $?  $(date)"
$PY diagnostics.py --run-dir "$S/rt_chain_N32"
echo "== diagnostics (smoke) exit $?  $(date)"
$PY dedupe_restart_h5.py "$S/rt_chain_N32"
echo "== dedupe (smoke) exit $?  $(date)"
echo "== outputs in $S"
exit $r

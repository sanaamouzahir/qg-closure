#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --exclude=node3006,node4207,node4203
#SBATCH -J n2v2_speedtest
# CPU test of the trainer speed fixes A / B (Sanaa 10 Nov; LOG.md D8).  No GPU.  Needs jax (ORCD's venv), so never on the
# laptop or the login node.  Work dir W is kept.
#   sbatch -o <W>/n2v2_speedtest.%j.log --export=ALL,S5_CODE_ROOT=<tree>,W=<work dir> n2v2_speed_test.slurm
# 1. test_n2v2.py (numpy) writes the toy records through the real data path and keeps them (N2V2_KEEP_RECORDS_TO)
# 2. test_n2v2_fit_overlap.py on CPU: fix B bit identity vs the original train.fit (own subprocesses), train_stage both
#    fit paths, resume == uninterrupted, fix A flag handling
set -u
D=${S5_CODE_ROOT:?}
W=${W:?}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
mkdir -p "$W"
echo "== n2v2 speed-fix test on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments JAX_PLATFORMS=cpu
cd "$D/experiments/S5_3d/nn2_retrain_v2/code"
( sha256sum -c --quiet N2V2_MANIFEST.sha256 ) && echo "== code manifest OK" || echo "== code manifest FAILS"
rm -rf "$W/rec"
N2V2_KEEP_RECORDS_TO=$W/rec $PY -B test_n2v2.py > "$W/t1_test_n2v2.log" 2>&1; a=$?
tail -2 "$W/t1_test_n2v2.log"; echo "== RESULT test_n2v2 rc $a"
$PY -B test_n2v2_fit_overlap.py "$W/rec" "$W/fo" > "$W/t2_fit_overlap.log" 2>&1; b=$?
cat "$W/t2_fit_overlap.log" | grep -E "^(OK|FAIL|SKIP|records|platform|ALL|[0-9]+ FAILED)" ; echo "== RESULT test_n2v2_fit_overlap rc $b"
[ $a = 0 ] && [ $b = 0 ] && echo "== ALL OK" || echo "== FAILED"

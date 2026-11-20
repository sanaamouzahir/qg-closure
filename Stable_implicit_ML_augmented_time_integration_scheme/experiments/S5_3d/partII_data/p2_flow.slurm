#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -J p2_flow
#SBATCH --open-mode=append
# p2_flow.slurm -- Part II J3 (flow numbers + CFL_a, CPU, numpy only, no jax), then J10 (regime table) when J5's runs.csv
# is given.  Read-only on every input (reference records + their 18 states, sha-checked; the repo's setup files).
# Env (sbatch --export): S5_CODE_ROOT (the deployed tree), P2_EXPECT_COMMIT (full sha), P2_OUT (new output folder),
#                        P2_RUNS (optional: PartII_data_J5 runs.csv copied to ORCD; J10 is skipped when unset)
set -u
echo "== p2_flow START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${S5_CODE_ROOT:?}" "${P2_EXPECT_COMMIT:?}" "${P2_OUT:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
C=$S5_CODE_ROOT/experiments/S5_3d/partII_data
TC=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ "$TC" = "$P2_EXPECT_COMMIT" ] || { echo "== STOP: deployed tree $TC != expected $P2_EXPECT_COMMIT"; exit 2; }
[ -e "$P2_OUT/flow/flow_numbers.csv" ] && { echo "== STOP: $P2_OUT/flow exists (never overwritten)"; exit 2; }
mkdir -p $P2_OUT
export RUN_TREE_COMMIT=$TC PYTHONFAULTHANDLER=1
cd $C
$PY -B test_p2_flow_numbers.py > $P2_OUT/test.log 2>&1
rc=$?
echo "== test rc $rc (0 = every check passed on the real Kelvin-Helmholtz state)"
[ $rc = 0 ] || { echo "== STOP: test"; exit 2; }
$PY -B p2_flow_numbers.py run --cases $C/cases_flow_numbers.csv --out $P2_OUT/flow > $P2_OUT/flow.log 2>&1
rc=$?
echo "== J3 rc $rc"
[ $rc = 0 ] || exit $rc
if [ -n "${P2_RUNS:-}" ]; then
  $PY -B p2_regime.py --runs $P2_RUNS --flow $P2_OUT/flow --out $P2_OUT/regime > $P2_OUT/regime.log 2>&1
  rc=$?
  echo "== J10 rc $rc"
fi
( cd $P2_OUT && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > $P2_OUT/SHA256SUMS
echo "== p2_flow END $(date) rc $rc"
exit $rc

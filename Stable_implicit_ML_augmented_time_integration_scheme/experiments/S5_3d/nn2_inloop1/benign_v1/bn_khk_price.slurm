#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH -J bn_khk_price
#SBATCH --open-mode=append
# bn_khk_price.slurm -- CPU only: V2 pricing per solve of the six-KH locked HERM runs (RUN = khk6_1, job 29901526) with
# sweep10's own pricers (hl_price10i: DRY matcher first, then decisions 13-15 pricing; hl_price10kb: the mean-count
# cross-check), each case priced by its own in-job V2 table; then runs_by_rung.csv, cross_checks.json, envelope_targets.csv.
# Read only on the run folders; writes RUN/price_hl only.  Resumable (each step skipped when its output exists).
# Env (sbatch --export): RUN, S5_CODE_ROOT (stamped tree), BN_TREE (its full commit).
set -u
echo "== bn_khk_price START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${BN_TREE:?}"
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $BN_TREE" ] || { echo "== STOP: tree != BN_TREE"; exit 2; }
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export RUN_TREE_COMMIT=$BN_TREE JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
mkdir -p $RUN/price_hl/log
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/nn2_inloop1/benign_v1/bn_khk*.py experiments/S5_3d/hermlocked/*.py \
    experiments/S5_3d/nn2_inloop1/wp16/wp_report.py experiments/S5_3d/nn2_inloop1/wp16/wp_solvek.py > $RUN/price_hl/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
$PY -B experiments/S5_3d/nn2_inloop1/benign_v1/bn_khk_price.py all --run $RUN
rc=$?
echo "== bn_khk_price END rc $rc $(date)"
exit $rc

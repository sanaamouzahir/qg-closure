#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -J t1_geom
# t1_job.slurm -- Test 1 (spec SPEC_test1_target_geometry_20261124): CPU only, ONE job, no training, no solver, no GPU.
# Env (sbatch --export): RUN (new output folder), S5_CODE_ROOT (deployed tree), T1_TREE (full sha the tree must carry).
# Order: light unit tests -> the spec's 10-record identity check (STOP on failure) -> pass 1 / Q8 fit / pass 2 / tables.
# Reads only /orcd/scratch (arm-A data_r0, its sel/ and train_r0/plan.json, the A' census); writes only $RUN.
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${T1_TREE:?}"
echo "== t1 START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
[ -e $RUN/test1_records.csv ] && { echo "== STOP: $RUN already has outputs (never overwrite)"; exit 2; }
mkdir -p $RUN
CT=$S5_CODE_ROOT/COMMIT.txt
[ "$(head -1 $CT)" = "commit $T1_TREE" ] || { echo "== STOP: tree != T1_TREE ($CT)"; exit 2; }
A=/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA
DATA=$A/data_r0
PLAN=$A/train_r0/plan.json
SEL=$A/sel/selected_passes_netoff.csv
CENSUS=$A/census_v2_steps.csv          # arm A's own census (26,548 rows: aprime_1 + the added rungs; sel/select_summary.json)
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
T=$S5_CODE_ROOT/experiments/S5_3d/test1_geometry_20261124
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/test1_geometry_20261124/*.py experiments/S5_3d/v2_trainer_20261122/v2_unroll.py ) > $RUN/CODE_SHA256.txt
( cd /tmp && $PY -B $T/test_t1_geom.py ) > $RUN/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $RUN/unit_tests.log; exit 3; }
tail -1 $RUN/unit_tests.log
$PY -B $T/t1_run.py identity --data $DATA --plan $PLAN --out $RUN || { echo "== STOP: identity check failed (spec 2)"; exit 5; }
$PY -B $T/t1_run.py main --data $DATA --plan $PLAN --sel $SEL --census $CENSUS --out $RUN --workers 16 \
    --seed 20261124 --commit $T1_TREE
rc=$?
echo "== t1 rc $rc $(date)"
exit $rc

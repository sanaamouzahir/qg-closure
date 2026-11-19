#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J hl3d_stage
#SBATCH --open-mode=append
# hl_cpu.slurm -- hermLOCKED 3-D STAGE (CPU, no jax): hl_job.py stage.  The ONE job that reads /orcd/pool (the Part I
# case's setup records + start state, ONCE, copied to scratch with sha256 source == copy); every later job reads scratch
# only (trace_pool --fail).  Also records the tree (TREE_hl.txt) and the sha256 of every file the later jobs run
# (CODE_SHA256_hl.txt, list hl_code_files.txt); hl_gpu.slurm checks both before any work.
# Env (sbatch --export): HL (scratch run folder), S5_CODE_ROOT (the deployed tree), HL_EXPECT_COMMIT (full sha), RUN1.
set -u
echo "== hl3d stage START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${HL:?}" "${S5_CODE_ROOT:?}" "${HL_EXPECT_COMMIT:?}" "${RUN1:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
C=$S5_CODE_ROOT/experiments/S5_3d/hermlocked
TC=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ "$TC" = "$HL_EXPECT_COMMIT" ] || { echo "== STOP: deployed tree $TC != expected $HL_EXPECT_COMMIT"; exit 2; }
mkdir -p $HL/done $HL/log
RESTAGE=0
if [ -f $HL/TREE_hl.txt ] && [ "$(cat $HL/TREE_hl.txt)" != "$TC" ]; then
  # HL_RESTAGE=1 (a newer code tree over the same staged data): the old stamps are MOVED (kept, never overwritten) to
  # done/prev_tree_<old>/, then stage re-verifies every staged file in place (identical bytes: nothing copied; a
  # difference: STOP) and refcheck re-compares the EXISTING rebuilt reference with a8b44bab (never rebuilds)
  [ "${HL_RESTAGE:-0}" = 1 ] || { echo "== STOP: $HL is staged for another tree (HL_RESTAGE=1 to re-stamp)"; exit 2; }
  OLD=$(cat $HL/TREE_hl.txt); P=$HL/done/prev_tree_$OLD
  [ -e $P ] && { echo "== STOP: $P exists already"; exit 2; }
  mkdir -p $P
  for f in TREE_hl.txt CODE_SHA256_hl.txt STAGED_SHA256.txt done/stage.json done/ref_check.json; do
    [ -e $HL/$f ] && mv $HL/$f $P/$(basename $f)
  done
  echo "== re-stamp: tree $OLD -> $TC, old stamps in $P"; RESTAGE=1
fi
echo "$TC" > $HL/TREE_hl.txt
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $C/hl_code_files.txt) ) > $HL/CODE_SHA256_hl.txt || { echo "== STOP: code list"; exit 2; }
export RUN_TREE_COMMIT=$TC JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
cd $S5_CODE_ROOT
$PY -B $C/hl_job.py stage --hl $HL --run1 $RUN1 >> $HL/log/stage.log 2>&1
rc=$?
if [ $rc = 0 ] && [ $RESTAGE = 1 ]; then
  $PY -B $C/hl_job.py refcheck --hl $HL >> $HL/log/refcheck.log 2>&1
  rc=$?
  echo "== refcheck rc $rc"
fi
if [ $rc = 0 ] && [ "${HL_STAGE7:-0}" = 1 ]; then
  # ruling 7 (19 Nov): the net price from the price-only table, the trained case's inputs, the WP pricer reproduced
  $PY -B $C/hl_job7.py stage7 --hl $HL >> $HL/log/stage7.log 2>&1
  rc=$?
  echo "== stage7 rc $rc"
fi
echo "== hl3d stage END rc $rc $(date)"
exit $rc

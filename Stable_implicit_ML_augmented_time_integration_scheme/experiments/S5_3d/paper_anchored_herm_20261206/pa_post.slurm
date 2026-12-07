#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --open-mode=append
# pa_post.slurm -- CPU: the anchor checks (pa_anchor_post.py) of one finished campaign RUN, from its saved states only.
# Env: RUN, S5_CODE_ROOT (a deployed tree that contains pa_anchor_post.py), PA_PART (2d -> C; 3d -> A and B).
# Writes RUN/anchor/<family>/anchor_<family>.json (+ PNGs).  Reads nothing else; changes no run file.
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_PART:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
P=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206/pa_anchor_post.py
echo "== pa_post START $(date) $(hostname) job ${SLURM_JOB_ID:-x} part $PA_PART tree $(head -1 $S5_CODE_ROOT/COMMIT.txt)"
FAMS="C"; [ "$PA_PART" = 3d ] && FAMS="A B"
rc=0
for F in $FAMS; do
  JAX_PLATFORMS=cpu $PY -B $P --run $RUN --family $F --out $RUN/anchor/$F || rc=1
  echo "== family $F rc $rc $(date)"
done
echo "== pa_post END rc $rc $(date)"
exit $rc

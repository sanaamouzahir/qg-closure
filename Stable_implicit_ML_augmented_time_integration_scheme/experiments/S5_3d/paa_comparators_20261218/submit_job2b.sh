#!/bin/bash
# submit_job2b.sh -- comparator JOB 2b (Sanaa GO 18 Dec): JOB 2 of 14 Dec + C1 rungs 1-3 (pa_ark.py header), on ONE L40S
# on mit_preemptable, x64 (paa_job.slurm exports JAX_ENABLE_X64=1), replacing the never-started H200 job 33298591.
# Run from the deployed tree: ~/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/
# paa_comparators_20261218/submit_job2b.sh.  PAA_DIR = this folder (MANIFEST.sha256 inside), S5_CODE_ROOT = its tree,
# PA_TREE = the tree's COMMIT.txt.
# --time 6:00 = one segment: the work (456k 2-D steps per scheme + the 3-D TGV ladders) is far longer than any segment,
# so every segment runs to its limit; USR1 600 s before it / TERM on preemption -> checkpoint + self-requeue (900 s
# rolling checkpoints).  The first segment's smoke writes s/step per (case, scheme) to RUN/smoke_ark/smoke_ark.json.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd $D/../../.. && pwd)
TREE=$(head -1 $ROOT/COMMIT.txt | sed -n "s/^commit //p")
[ -n "$TREE" ] || { echo "no commit in $ROOT/COMMIT.txt"; exit 2; }
( cd $D && sha256sum -c --quiet MANIFEST.sha256 ) || { echo "job files != MANIFEST"; exit 2; }
RUN=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/paa_job2_run_2
[ -e $RUN ] && { echo "RUN $RUN exists: pick a new folder"; exit 2; }
[ -n "${TEST_ONLY:-}" ] || mkdir -p $RUN
sbatch ${TEST_ONLY:+--test-only} -p mit_preemptable --gres=gpu:l40s:1 --time=06:00:00 -J "HERM campaign 2-D" \
  -o $RUN/slurm_%j.out \
  --export=ALL,RUN=$RUN,S5_CODE_ROOT=$ROOT,PA_TREE=$TREE,PAA_DIR=$D,PAA_JOB=2 \
  $D/paa_job.slurm

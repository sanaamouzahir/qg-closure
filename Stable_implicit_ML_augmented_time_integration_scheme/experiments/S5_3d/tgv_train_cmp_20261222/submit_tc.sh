#!/bin/bash
# submit_tc.sh -- submits tc_job.slurm ("HERM campaign 2-D", mit_normal_gpu, 1 L40S, 11:30, requeue) ONLY when fewer than
# 3 of our jobs (pending included) are on mit_normal / mit_normal_gpu, the tree stamp matches, and OUT does not exist.
# NOT from s5_trees/dd71a089: a partial deploy of an earlier commit (the 90 s wrapper timeout cut the upload; its
# COMMIT.txt still names the base tree, so the stamp check below refuses it anyway).
# Run on the ORCD login node:  bash <deployed tree>/.../tgv_train_cmp_20261222/submit_tc.sh <full commit sha>
set -u
TC_TREE=${1:?usage: submit_tc.sh <full commit sha>}
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/tgv_train_cmp_1
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $TC_TREE" ] || { echo "REFUSED: $S5_CODE_ROOT/COMMIT.txt != commit $TC_TREE"; exit 2; }
[ ! -e "$OUT" ] || { echo "REFUSED: $OUT exists"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3, pending included)"; squeue -u "$U" -o "%i %P %j %T"; exit 3; }
export OUT S5_CODE_ROOT TC_TREE                    # passed by --export=ALL (no commas in --export)
mkdir -p "$OUT" && sbatch -o "$OUT/slurm-%j.out" --export=ALL "$K/tc_job.slurm"

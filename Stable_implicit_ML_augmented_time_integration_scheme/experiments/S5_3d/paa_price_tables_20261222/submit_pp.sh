#!/bin/bash
# submit_pp.sh -- submits pp_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, 1:45) ONLY when fewer than 3 of our jobs
# (pending included) are on mit_normal / mit_normal_gpu, the tree stamp matches, and OUT does not exist yet.
# Run on the ORCD login node:  bash <deployed tree>/.../paa_price_tables_20261222/submit_pp.sh <full commit sha>
set -u
PP_TREE=${1:?usage: submit_pp.sh <full commit sha>}
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/paa_price_tables_1
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $PP_TREE" ] || { echo "REFUSED: $S5_CODE_ROOT/COMMIT.txt != commit $PP_TREE"; exit 2; }
[ ! -e "$OUT" ] || { echo "REFUSED: $OUT exists"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3, pending included)"; squeue -u "$U" -o "%i %P %j %T"; exit 3; }
export OUT S5_CODE_ROOT PP_TREE                    # passed by --export=ALL (no commas in --export)
mkdir -p "$OUT" && sbatch -o "$OUT/slurm-%j.out" --export=ALL "$K/pp_job.slurm"

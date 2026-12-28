#!/bin/bash
# submit_s8_stage2.sh -- submits s8_stage2_job.slurm ("Step probe", mit_normal_gpu, 1 L40S) ONLY when fewer than 3 of our
# jobs (pending included) are on mit_normal(_gpu), the tree stamp matches, the tree is not on the never-submit list and OUT
# is a NEW folder.  No python (login node).
#   bash <deployed tree>/.../section8_20261228/submit_s8_stage2.sh <full commit sha> [--test-only]
set -u
S8_TREE=${1:?usage: submit_s8_stage2.sh <full commit sha> [--test-only]}; T=""; [ "${2:-}" = --test-only ] && T=--test-only
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/section8_stage2_20261228/run_1
[ ${#S8_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
case "${S8_TREE:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree"; exit 2 ;; esac
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE"; exit 2; }
grep -q "__TIME__" "$K/s8_stage2_job.slurm" && { echo "REFUSED: --time not set in the job script"; exit 2; }
[ -e "$OUT" ] && [ -z "$T" ] && { echo "REFUSED: $OUT exists (every run writes a NEW folder)"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
[ -z "$T" ] && mkdir -p "$OUT"
export OUT S5_CODE_ROOT S8_TREE                      # --export=ALL (no commas)
if [ -z "$T" ]; then
  sbatch -o "$OUT/slurm-%j.out" --export=ALL "$K/s8_stage2_job.slurm"
else
  sbatch --test-only -o "/dev/null" --export=ALL "$K/s8_stage2_job.slurm"
fi

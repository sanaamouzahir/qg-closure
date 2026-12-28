#!/bin/bash
# submit_ts.sh -- submits ts_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, 0:30) ONLY when fewer than 3 of our jobs
# (pending included) are on mit_normal(_gpu), the tree stamp matches, the tree is not on the never-submit list and OUT is
# new.  No python (login node).
#   bash <deployed tree>/experiments/S5_3d/tgv3d_spectra_20261228/submit_ts.sh <full commit sha> [--test-only]
set -u
TS_TREE=${1:?usage: submit_ts.sh <full commit sha> [--test-only]}; T=""; [ "${2:-}" = --test-only ] && T=--test-only
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/tgv3d_spectra_20261228/run_1
[ ${#TS_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
case "${TS_TREE:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree"; exit 2 ;; esac
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $TS_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $TS_TREE"; exit 2; }
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists (a NEW folder is required)"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
echo "jobs on mit_normal(_gpu) now: $n (cap 3)"
if [ -z "$T" ]; then
  mkdir -p "$OUT"
  LOGO="$OUT/slurm-%j.out"
else
  LOGO="/dev/null"
fi
export OUT S5_CODE_ROOT TS_TREE                                     # --export=ALL (no commas)
sbatch $T -o "$LOGO" --export=ALL "$K/ts_job.slurm"

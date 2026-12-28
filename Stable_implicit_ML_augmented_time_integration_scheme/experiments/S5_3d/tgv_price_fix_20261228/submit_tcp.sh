#!/bin/bash
# submit_tcp.sh -- submits tcp_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, 0:30) ONLY when fewer than 3 of our jobs
# (pending included) are on mit_normal(_gpu), the tree stamp matches, the tree is not on the never-submit list, the
# OUT of job 34485223 exists with its 12 finished tables unchanged.  No python (login node).
#   bash <deployed tree>/.../tgv_price_fix_20261228/submit_tcp.sh <full commit sha> [--test-only]
set -u
TCP_TREE=${1:?usage: submit_tcp.sh <full commit sha> [--test-only]}; T=""; [ "${2:-}" = --test-only ] && T=--test-only
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/tgv_train_cmp_1
[ ${#TCP_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
case "${TCP_TREE:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree"; exit 2 ;; esac
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $TCP_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $TCP_TREE"; exit 2; }
[ -d "$OUT/cmp" ] && [ -f "$OUT/CODE_SHA256_tc.txt" ] || { echo "REFUSED: $OUT is not job 34485223's output"; exit 2; }
( cd "$S5_CODE_ROOT" && sha256sum -c --quiet "$OUT/CODE_SHA256_tc.txt" ) || { echo "REFUSED: run-time code differs"; exit 2; }
( cd "$OUT" && sha256sum -c --quiet "$K/TABLES12_SHA256.txt" ) || { echo "REFUSED: a finished table changed"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
export OUT S5_CODE_ROOT TCP_TREE                      # --export=ALL (no commas)
sbatch $T -o "$OUT/slurm-fix-%j.out" --export=ALL "$K/tcp_job.slurm"

#!/bin/bash
# submit_s8_cheap.sh -- submits s8_cheap_job.slurm ("Step probe", mit_normal_gpu, 1 L40S) into a NEW OUT, ONLY when fewer than
# 3 of our jobs are on mit_normal(_gpu) AND fewer than 5 in total (pending included), and the tree stamp matches.  No python
# (login node).  No afterok.  --time = S8_TIME (default 04:30:00 = the laptop-derived estimate 3.0 h x 1.5, REPORT.md).
#   bash <deployed tree>/.../section8_20261228/submit_s8_cheap.sh <full commit sha> [--test-only] [run name, default run_1]
set -u
S8_TREE=${1:?usage: submit_s8_cheap.sh <full sha> [--test-only] [run_N]}
MODE=${2:-}
RUN=${3:-run_1}
case "$RUN" in run_[0-9]*) ;; *) echo "REFUSED: run name $RUN"; exit 2 ;; esac
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUT=/orcd/scratch/orcd/010/sanaamz/herm_partI_cheaper_20261229/$RUN
ST3=/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228/run_2_L0mu
ST3_RUNS=${S8_ST3_RUNS_FILE:-/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228/runs.csv}
TIME=${S8_TIME:-04:30:00}
[ ${#S8_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE"; exit 2; }
[ -d "$ST3/inputs" ] && [ -d "$ST3/ref" ] || { echo "REFUSED: Stage 3 inputs/ref missing under $ST3"; exit 2; }
[ -f "$ST3_RUNS" ] || { echo "NOTE: no Stage 3 runs.csv at $ST3_RUNS: T5 is then done on the laptop from the pulled runs.csv"; ST3_RUNS=none; }
case "$MODE" in --test-only|"") ;; *) echo "REFUSED: mode $MODE"; exit 2 ;; esac
[ "$MODE" = --test-only ] || { [ -e "$OUT" ] && { echo "REFUSED: $OUT exists"; exit 2; }; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal'); nt=$(printf "%s\n" "$Q" | grep -c .)
case "$n$nt" in ''|*[!0-9]*) echo "REFUSED: job count unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
[ "$nt" -lt 5 ] || { echo "REFUSED: $nt of our jobs in total (cap 5)"; exit 3; }
export OUT S5_CODE_ROOT S8_TREE ST3 ST3_RUNS      # --export=ALL (no commas)
if [ "$MODE" = --test-only ]; then
  sbatch --test-only --time=$TIME -o "/dev/null" --export=ALL "$K/s8_cheap_job.slurm"
else
  mkdir -p "$OUT"
  sbatch --time=$TIME -o "$OUT/slurm-%j.out" --export=ALL "$K/s8_cheap_job.slurm"
fi

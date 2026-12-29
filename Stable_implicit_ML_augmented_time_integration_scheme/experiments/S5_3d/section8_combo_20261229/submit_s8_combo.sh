#!/bin/bash
# submit_s8_combo.sh -- submits s8_combo_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, -c 16, --mem 128G, --time 6:00)
# ONLY when fewer than 3 of our jobs are on mit_normal(_gpu) AND fewer than 5 in total (pending included) and the tree
# stamp matches.  NEW run: ROOT must not exist; ROOT/TREE_NEXT.txt = this sha, ROOT/EXPECT_MORE created (grid code still
# pending; main removes it when the grid is complete).  --resume: ROOT must exist; TREE_NEXT.txt is NOT changed here (main
# rewrites it only after a guarded deploy + tree check).  No python (login node).  No afterok.
#   bash <deployed tree>/.../section8_combo_20261229/submit_s8_combo.sh <full sha> [--test-only|--resume] [run_N]
set -u
S8_TREE0=${1:?usage: submit_s8_combo.sh <full sha> [--test-only|--resume] [run_N]}
MODE=${2:-}
RUN=${3:-run_1}
case "$RUN" in run_[0-9]*) ;; *) echo "REFUSED: run name $RUN"; exit 2 ;; esac
KC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$KC/../../.." && pwd)"
ROOT=/orcd/scratch/orcd/010/sanaamz/section8_combo_20261229/$RUN
TIME=${S8_TIME:-06:00:00}
[ ${#S8_TREE0} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE0" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE0"; exit 2; }
case "$MODE" in
  --resume) [ -d "$ROOT" ] || { echo "REFUSED: --resume but $ROOT does not exist"; exit 2; }
            T=$(head -1 "$ROOT/TREE_NEXT.txt" 2>/dev/null); [ ${#T} = 40 ] || { echo "REFUSED: $ROOT/TREE_NEXT.txt unreadable"; exit 2; }
            [ "$(head -1 "$HOME/s5_trees/${T:0:8}/Stable_implicit_ML_augmented_time_integration_scheme/COMMIT.txt")" = "commit $T" ] \
              || { echo "REFUSED: TREE_NEXT $T not deployed"; exit 2; } ;;
  --test-only) ;;
  "") [ -e "$ROOT" ] && { echo "REFUSED: $ROOT exists (--resume to continue it)"; exit 2; } ;;
  *) echo "REFUSED: mode $MODE"; exit 2 ;;
esac
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal'); nt=$(printf "%s\n" "$Q" | grep -c .)
case "$n$nt" in ''|*[!0-9]*) echo "REFUSED: job count unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
[ "$nt" -lt 5 ] || { echo "REFUSED: $nt of our jobs in total (cap 5)"; exit 3; }
export ROOT S8_TREE0      # --export=ALL (no commas)
if [ "$MODE" = --test-only ]; then
  sbatch --test-only --time=$TIME -o "/dev/null" --export=ALL "$KC/s8_combo_job.slurm"
else
  if [ -z "$MODE" ]; then mkdir -p "$ROOT"; echo "$S8_TREE0" > "$ROOT/TREE_NEXT.txt"; date -u +%FT%TZ > "$ROOT/EXPECT_MORE"; fi
  sbatch --time=$TIME -o "$ROOT/slurm-%j.out" --export=ALL "$KC/s8_combo_job.slurm"
fi

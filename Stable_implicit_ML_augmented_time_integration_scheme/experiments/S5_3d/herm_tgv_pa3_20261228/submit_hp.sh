#!/bin/bash
# submit_hp.sh -- submits hp_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, 3:45) ONLY when fewer than 3 of our jobs
# (pending included) are on mit_normal(_gpu), both tree stamps match, neither tree is on the never-submit list, the
# comparator OUT tgv_train_cmp_1 (read only) is job 34485223's, and OUT is new.  No python (login node).
#   bash <deployed tree>/experiments/S5_3d/herm_tgv_pa3_20261228/submit_hp.sh <full commit sha> [--test-only]
set -u
HP_TREE=${1:?usage: submit_hp.sh <full commit sha> [--test-only]}; T=""; [ "${2:-}" = --test-only ] && T=--test-only
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
SRC=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
OUT=$SRC/herm_tgv_pa3_1
TC_OUT=$SRC/tgv_train_cmp_1
HP_PP_TREE=4e9226de29fff6ee09f8cc22728c1b57478d4dc7
HP_PP_ROOT=$HOME/s5_trees/4e9226de/Stable_implicit_ML_augmented_time_integration_scheme
[ ${#HP_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
for t in "${HP_TREE:0:8}" "${HP_PP_TREE:0:8}"; do
  case "$t" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree $t"; exit 2 ;; esac
done
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $HP_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $HP_TREE"; exit 2; }
[ "$(head -1 "$HP_PP_ROOT/COMMIT.txt")" = "commit $HP_PP_TREE" ] || { echo "REFUSED: $HP_PP_ROOT COMMIT.txt != $HP_PP_TREE"; exit 2; }
[ "$(cat "$TC_OUT/TREE_tc.txt")" = "3ab2ae40b347d773f8c2a2a9f0f81729902226bf" ] || { echo "REFUSED: $TC_OUT not job 34485223's"; exit 2; }
[ -e "$OUT/log/provenance.txt" ] && { echo "REFUSED: $OUT already used (a rerun: move it or resume by hand)"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
echo "jobs on mit_normal(_gpu) now: $n (cap 3)"
[ -z "$T" ] && mkdir -p "$OUT"
export OUT S5_CODE_ROOT HP_TREE HP_PP_ROOT HP_PP_TREE              # --export=ALL (no commas)
sbatch $T -o "$OUT/slurm-%j.out" --export=ALL "$K/hp_job.slurm"

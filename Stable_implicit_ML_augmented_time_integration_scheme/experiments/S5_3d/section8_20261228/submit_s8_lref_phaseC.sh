#!/bin/bash
# submit_s8_lref_phaseC.sh -- submits s8_lref_phaseC_job.slurm (L_ref Phase C; S8_LREF=a|b from the 2nd argument) ("Step probe", mit_normal_gpu, 1 L40S) for ONE linear part, ONLY when
# fewer than 3 of our jobs (pending included) are on mit_normal(_gpu), the tree stamp matches and the tree is not on the
# never-submit list.  A NEW OUT is created; --resume submits into the EXISTING OUT of that part (finished runs skipped).
# --time per part = the plan's estimate x 1.5 (STAGE3_REPORT.md), under the 6:00 partition max; the job requeues
# itself while runs are left and each segment makes progress (s8_lref_phaseC_job.slurm).  No python (login node).  No afterok.
#   bash <deployed tree>/.../section8_20261228/submit_s8_stage3.sh <full commit sha> <lambda0|lambda0+mu> [--test-only|--resume|--new] [run name, default run_1]
set -u
S8_TREE=${1:?usage: submit_s8_lref_phaseC.sh <full sha> <a|b> [--test-only|--resume] [run_N]}
S8_PART=lambda0+mu
S8_LREF=${2:?variant: a or b}
case "$S8_LREF" in a|b) ;; *) echo "REFUSED: variant $S8_LREF"; exit 2 ;; esac
MODE=${3:-}
RUN=${4:-run_1}
case "$RUN" in run_[0-9]*) ;; *) echo "REFUSED: run name $RUN"; exit 2 ;; esac
[ "$MODE" = --new ] && MODE=
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
ROOT=/orcd/scratch/orcd/010/sanaamz/section8_lref_20261228
S8_COEF_SRC=/orcd/scratch/orcd/010/sanaamz/section8_stage2_20261228/run_1/report/coefficients.json
S8_COEF_SHA256=4a379751f543f4af856be5526cbb2e3cef89d904deca92c8f8da2254ef8c5781
case "$S8_PART" in
  lambda0) echo "REFUSED"; exit 2 ;;
  lambda0+mu) OUT=$ROOT/phaseC_${RUN}_Lref$S8_LREF; TIME=${S8_TIME:-03:00:00} ;;
  *) echo "REFUSED: part $S8_PART"; exit 2 ;;
esac
[ ${#S8_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
case "${S8_TREE:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree"; exit 2 ;; esac
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE"; exit 2; }
[ "$(sha256sum "$S8_COEF_SRC" | cut -d' ' -f1)" = "$S8_COEF_SHA256" ] || { echo "REFUSED: Stage 2 coefficients sha"; exit 2; }
case "$MODE" in
  --resume) [ -d "$OUT" ] || { echo "REFUSED: --resume but $OUT does not exist"; exit 2; }
            [ "$(cat "$OUT/TREE_lrefC.txt" 2>/dev/null)" = "$S8_TREE" ] || { echo "REFUSED: $OUT ran another tree"; exit 2; } ;;
  --test-only) ;;
  "") [ -e "$OUT" ] && { echo "REFUSED: $OUT exists (a new run writes a NEW folder; --resume to continue it)"; exit 2; } ;;
  *) echo "REFUSED: mode $MODE"; exit 2 ;;
esac
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
nt=$(printf "%s\n" "$Q" | grep -c .); [ "$nt" -lt 5 ] || { echo "REFUSED: $nt of our jobs in total (cap 5)"; exit 3; }
export OUT S5_CODE_ROOT S8_TREE S8_PART S8_LREF S8_COEF_SRC S8_COEF_SHA256      # --export=ALL (no commas)
if [ "$MODE" = --test-only ]; then
  sbatch --test-only --time=$TIME -o "/dev/null" --export=ALL "$K/s8_lref_phaseC_job.slurm"
else
  mkdir -p "$OUT"
  sbatch --time=$TIME -o "$OUT/slurm-%j.out" --export=ALL "$K/s8_lref_phaseC_job.slurm"
fi

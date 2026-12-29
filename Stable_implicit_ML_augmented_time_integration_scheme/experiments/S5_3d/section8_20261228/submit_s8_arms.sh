#!/bin/bash
# submit_s8_arms.sh -- submits s8_arms_job.slurm ("Step probe", mit_normal_gpu, 1 L40S): the Section 8 d = 2 HERM arms
# (s8_arms.py), ONE job for both parts, ONLY when fewer than 3 of our jobs (pending included) are on mit_normal(_gpu), the
# tree stamp matches, the Stage 2 coefficients sha matches and both Stage 3 OUTs (the references) exist.  A NEW OUTB is
# created; --resume submits into the EXISTING OUTB (finished runs skipped).  No python (login node).  No afterok.
#   bash <deployed tree>/.../section8_20261228/submit_s8_arms.sh <full commit sha> [--test-only|--resume|--new] [run name, default run_1]
set -u
S8_TREE=${1:?usage: submit_s8_arms.sh <full sha> [--test-only|--resume|--new] [run_N]}
MODE=${2:-}
RUN=${3:-run_1}
case "$RUN" in run_[0-9]*) ;; *) echo "REFUSED: run name $RUN"; exit 2 ;; esac
[ "$MODE" = --new ] && MODE=
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
OUTB=/orcd/scratch/orcd/010/sanaamz/section8_arms_20261228/$RUN
S8_COEF_SRC=/orcd/scratch/orcd/010/sanaamz/section8_stage2_20261228/run_1/report/coefficients.json
S8_COEF_SHA256=4a379751f543f4af856be5526cbb2e3cef89d904deca92c8f8da2254ef8c5781
S8_REF_FROM_L0=/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228/run_2_L0
S8_REF_FROM_L0mu=/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228/run_2_L0mu
TIME=04:00:00
[ ${#S8_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
case "${S8_TREE:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "REFUSED: never-submit tree"; exit 2 ;; esac
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE"; exit 2; }
[ "$(sha256sum "$S8_COEF_SRC" | cut -d' ' -f1)" = "$S8_COEF_SHA256" ] || { echo "REFUSED: Stage 2 coefficients sha"; exit 2; }
for R in "$S8_REF_FROM_L0" "$S8_REF_FROM_L0mu"; do
  for D in 2 10 50; do for L in h h2; do
    [ -f "$R/ref/D${D}_$L/state_tf.npy" ] || { echo "REFUSED: Stage 3 reference $R/ref/D${D}_$L/state_tf.npy missing"; exit 2; }
  done; done
done
case "$MODE" in
  --resume) [ -d "$OUTB" ] || { echo "REFUSED: --resume but $OUTB does not exist"; exit 2; }
            [ "$(cat "$OUTB/TREE_s8arms.txt" 2>/dev/null)" = "$S8_TREE" ] || { echo "REFUSED: $OUTB ran another tree"; exit 2; } ;;
  --test-only) ;;
  "") [ -e "$OUTB" ] && { echo "REFUSED: $OUTB exists (a new run writes a NEW folder; --resume to continue it)"; exit 2; } ;;
  *) echo "REFUSED: mode $MODE"; exit 2 ;;
esac
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3)"; exit 3; }
export OUTB S5_CODE_ROOT S8_TREE S8_COEF_SRC S8_COEF_SHA256 S8_REF_FROM_L0 S8_REF_FROM_L0mu      # --export=ALL (no commas)
if [ "$MODE" = --test-only ]; then
  sbatch --test-only --time=$TIME -o "/dev/null" --export=ALL "$K/s8_arms_job.slurm"
else
  mkdir -p "$OUTB"
  sbatch --time=$TIME -o "$OUTB/slurm-%j.out" --export=ALL "$K/s8_arms_job.slurm"
fi

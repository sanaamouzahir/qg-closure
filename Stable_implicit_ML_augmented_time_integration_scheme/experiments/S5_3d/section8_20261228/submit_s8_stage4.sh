#!/bin/bash
# submit_s8_stage4.sh -- submits s8_stage4_job.slurm ("Step probe", 1 L40S).  No python (login node).  No afterok.
#   bash <deployed tree>/.../section8_20261228/submit_s8_stage4.sh <full sha> <pace|short|long> <run name run_N|pace_N> [--test-only|--resume] [--time HH:MM:SS]
# pace  -> mit_normal_gpu (or S8_PACE_PART=mit_preemptable for a twin), 2:30, S8_PACE_STEPS 200, rungs D = 0.01 r0 r9 and D = 50 r4 r9, children alone.
# short -> mit_normal_gpu, --time (default 5:50, the 6:00 max) with self-requeue segments, S8_TASKSET short.
# long  -> mit_preemptable (2-day max), --time (default 47:00), S8_TASKSET long, requeued by Slurm on preemption.
# Caps: < 3 of our jobs (pending included) on mit_normal(_gpu); < 2 on mit_preemptable.  33944027 is never touched.
set -u
S8_TREE=${1:?usage}; MODE=${2:?pace|short|long}; RUN=${3:?run name}; FLAG=${4:-}; TOPT=${5:-}; TVAL=${6:-}
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT="$(cd "$K/../../.." && pwd)"
ROOT=/orcd/scratch/orcd/010/sanaamz/section8_stage4_20261228
S8_COEF_SRC=/orcd/scratch/orcd/010/sanaamz/section8_stage2_20261228/run_1/report/coefficients.json
S8_COEF_SHA256=4a379751f543f4af856be5526cbb2e3cef89d904deca92c8f8da2254ef8c5781
case "$RUN" in run_[0-9]*|pace_[0-9]*) ;; *) echo "REFUSED: run name $RUN"; exit 2 ;; esac
# S8_PARTS (29 Dec): one linear part per job ("lambda0" or "lambda0+mu"); unset = both (pace).  OUTB gets _L0 / _L0mu.
S8_PARTS=${S8_PARTS:-lambda0 lambda0+mu}
case "$S8_PARTS" in "lambda0 lambda0+mu") PSUF="" ;; lambda0) PSUF=_L0 ;; lambda0+mu) PSUF=_L0mu ;; *) echo "REFUSED: S8_PARTS $S8_PARTS"; exit 2 ;; esac
OUTB=$ROOT/${RUN}_${MODE}${PSUF}
[ ${#S8_TREE} = 40 ] || { echo "REFUSED: not a full sha"; exit 2; }
[ "$(head -1 "$S5_CODE_ROOT/COMMIT.txt")" = "commit $S8_TREE" ] || { echo "REFUSED: COMMIT.txt != commit $S8_TREE"; exit 2; }
[ "$(sha256sum "$S8_COEF_SRC" | cut -d' ' -f1)" = "$S8_COEF_SHA256" ] || { echo "REFUSED: Stage 2 coefficients sha"; exit 2; }
[ "$TOPT" = "" ] || [ "$TOPT" = --time ] || { echo "REFUSED: option $TOPT"; exit 2; }
case "$MODE" in
  pace)  PART=${S8_PACE_PART:-mit_normal_gpu}; TIME=02:30:00; S8_MODE=pace; S8_TASKSET=all; S8_PACE_STEPS=200; S8_PACE_RUNGS="0.01:0;0.01:9;50:4;50:9"
         S8_NPROC=1; S8_MEM_FRAC=0.5; REQ=--no-requeue
         case "$RUN" in pace_*) ;; *) echo "REFUSED: pace runs into pace_N"; exit 2 ;; esac
         case "$PART" in mit_normal_gpu|mit_preemptable) ;; *) echo "REFUSED: pace partition $PART"; exit 2 ;; esac ;;
  short) PART=mit_normal_gpu; TIME=${TVAL:-05:50:00}; S8_MODE=prod; S8_TASKSET=short; S8_NPROC=${S8_NPROC:-3}; S8_MEM_FRAC=${S8_MEM_FRAC:-0.2}; REQ=--requeue
         S8_EST_JSON=${S8_EST_JSON:-$K/s8_stage4_est_short.json} ;;
  long)  PART=mit_preemptable; TIME=${TVAL:-47:00:00}; S8_MODE=prod; S8_TASKSET=long; S8_NPROC=${S8_NPROC:-2}; S8_MEM_FRAC=${S8_MEM_FRAC:-0.3}; REQ=--requeue
         S8_EST_JSON=${S8_EST_JSON:-$K/s8_stage4_est_long.json} ;;
  *) echo "REFUSED: mode $MODE"; exit 2 ;;
esac
case "$FLAG" in
  --resume) [ -d "$OUTB" ] || { echo "REFUSED: --resume but $OUTB does not exist"; exit 2; }
            [ "$(cat "$OUTB/TREE_s8st4.txt" 2>/dev/null)" = "$S8_TREE" ] || { echo "REFUSED: $OUTB ran another tree"; exit 2; } ;;
  --test-only) ;;
  "") [ -e "$OUTB" ] && { echo "REFUSED: $OUTB exists (--resume to continue it)"; exit 2; } ;;
  *) echo "REFUSED: flag $FLAG"; exit 2 ;;
esac
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
nn=$(printf "%s\n" "$Q" | grep -c '^mit_normal'); np=$(printf "%s\n" "$Q" | grep -c '^mit_preemptable')
if [ "$PART" = mit_normal_gpu ]; then [ "$nn" -lt 3 ] || { echo "REFUSED: $nn of our jobs on mit_normal (cap 3)"; exit 3; }
else [ "$np" -lt 2 ] || { echo "REFUSED: $np of our jobs on mit_preemptable (cap 2)"; exit 3; }; fi
export OUTB S5_CODE_ROOT S8_TREE S8_MODE S8_TASKSET S8_COEF_SRC S8_COEF_SHA256 S8_NPROC S8_MEM_FRAC
[ "$MODE" = pace ] && export S8_PACE_STEPS S8_PACE_RUNGS
if [ "$MODE" != pace ]; then
  [ "$S8_PARTS" = lambda0 ] || [ "$S8_PARTS" = lambda0+mu ] || { echo "REFUSED: prod jobs run ONE part (S8_PARTS)"; exit 2; }
  [ -f "$S8_EST_JSON" ] || { echo "REFUSED: no $S8_EST_JSON"; exit 2; }
  S8_LONG_D=${S8_LONG_D:-0.01}
  export S8_EST_JSON S8_LONG_D
fi
export S8_PARTS
echo "submit: mode $MODE part(s) $S8_PARTS partition $PART time $TIME nproc $S8_NPROC mem $S8_MEM_FRAC OUTB $OUTB est ${S8_EST_JSON:-none} long_D ${S8_LONG_D:-none}"
GRES=--gres=gpu:l40s:1
if [ "$FLAG" = --test-only ]; then
  sbatch --test-only -p $PART $GRES $REQ --time=$TIME -o /dev/null --export=ALL "$K/s8_stage4_job.slurm"
else
  mkdir -p "$OUTB"
  sbatch -p $PART $GRES $REQ --time=$TIME -o "$OUTB/slurm-%j.out" --export=ALL "$K/s8_stage4_job.slurm"
fi

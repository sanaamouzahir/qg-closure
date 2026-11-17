#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# HERMES-LONG MAIN JOBS (spec REPRO_3D_HERMES_truth_long_spec.md v1 + Sanaa's rulings of 16 Nov).
#   REPRO_JOB=A: HT1, HK1 (256^3), one per H200, lanes HT1;HK1 (-p mit_preemptable --gres=gpu:h200:2 -N 1 -c 16
#   --mem=256G --time=04:45:00).  REPRO_JOB=B: HT4, HK4, HT2, HK2, HT3, HK3 packed on one L40S (-p mit_normal_gpu
#   --gres=gpu:l40s:1 -c 16 --mem=128G --time=06:00:00, slots 6, caps >= 1.8x the measured peaks).
# Both write $SCR/hermes_long/run; post (spec 5) at the end of whichever job finishes last (every run DONE or
#   FAILED by the guard, lock file).  Resumable: settled runs skipped; others resume from work/ckpt_u.npy.
#   USR1 (900 s before the limit) or TERM (preemption): children checkpoint, then the job requeues itself.
echo "== hl_job_nowd START $(date) $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} kind ${REPRO_JOB:-unset}"
set -u
. $REPRO_CODE/repro_env.sh
. $REPRO_CODE/hermes_long/hl_env.sh
# 17 Nov: periodic all-thread faulthandler watchdog OFF (two segfaults began 2-3 s after a 600 s dump: HT4 here,
#   HERM KH in the sweep lane); native-crash stacks via PYTHONFAULTHANDLER=1 instead
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
echo "== watchdog off (IL_FAULT_LOG unset), PYTHONFAULTHANDLER=1"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
OUT=$SCR/hermes_long/run
mkdir -p $OUT/logs
cd $REPRO_CODE/hermes_long
# job A lanes (dry-run load balance, LOG 15 Nov 18:01); REPRO_LANES=0 on the sbatch line -> dynamic slots
ASSIGN=()
if [ "$REPRO_JOB" = A ] && [ "${REPRO_LANES:-1}" = 1 ]; then ASSIGN=(--assign "HT1;HK1"); fi
CH=""
requeue() { echo "== signal $(date): checkpoint + requeue"; [ -n "$CH" ] && kill -USR1 $CH 2>/dev/null; wait $CH; \
            scontrol requeue $SLURM_JOB_ID; exit 0; }
trap requeue USR1 TERM
$PY -B hl_campaign.py --job $REPRO_JOB --out $OUT --python $PY --slots-per-gpu ${REPRO_SLOTS:-1} \
    ${REPRO_FRAC:+--frac $REPRO_FRAC} --ckpt-s ${REPRO_CKPT_S:-1800} "${ASSIGN[@]}" &
CH=$!
wait $CH
RC=$?
echo "== hl_job_nowd END $(date) rc $RC"
if [ $RC = 99 ]; then scontrol requeue $SLURM_JOB_ID; exit 0; fi
exit $RC

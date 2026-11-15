#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# MAIN JOBS (Sanaa's amendment 15 Nov 17:10).  REPRO_JOB=A: the seven 256^3 runs (resources = truth_big 28861220:
#   -p mit_preemptable --gres=gpu:h200:3 -N 1 -c 24 --mem=256G --time=04:45:00), one run per GPU (slots from the dry
#   run).  REPRO_JOB=B: the nine 64^3/128^3 runs (resources = truth_small 28861221: -p mit_normal_gpu
#   --gres=gpu:l40s:1 -c 16 --mem=128G --time=06:00:00), packed as parallel processes on the one GPU.
# Both write the SAME output root $SCR/run; post-processing (spec 5) runs at the end of whichever job finishes last
#   (all 16 DONE.json, lock file).  Resumable: DONE runs skipped; in-progress runs resume from work/ckpt.npz.
#   USR1 (900 s before the limit) or TERM (preemption): children checkpoint, then the job requeues itself.
echo "== repro_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} kind ${REPRO_JOB:-unset}"
set -u
. $REPRO_CODE/repro_env.sh
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
OUT=$SCR/run
mkdir -p $OUT/logs
cd $REPRO_CODE
# job A lanes (dry-run load balance, LOG 15 Nov 18:01); REPRO_LANES=0 on the sbatch line -> dynamic slots
ASSIGN=()
if [ "$REPRO_JOB" = A ] && [ "${REPRO_LANES:-1}" = 1 ]; then ASSIGN=(--assign "KS1,KS3;KS2,TP2;TP1,TP3,TP4"); fi
CH=""
requeue() { echo "== signal $(date): checkpoint + requeue"; [ -n "$CH" ] && kill -USR1 $CH 2>/dev/null; wait $CH; \
            scontrol requeue $SLURM_JOB_ID; exit 0; }
trap requeue USR1 TERM
$PY -B repro_campaign.py --job $REPRO_JOB --out $OUT --python $PY --slots-per-gpu ${REPRO_SLOTS:-1} \
    ${REPRO_FRAC:+--frac $REPRO_FRAC} --ckpt-s ${REPRO_CKPT_S:-1800} "${ASSIGN[@]}" &
CH=$!
wait $CH
RC=$?
echo "== repro_job END $(date) rc $RC"
if [ $RC = 99 ]; then scontrol requeue $SLURM_JOB_ID; exit 0; fi
exit $RC

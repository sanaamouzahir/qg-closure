#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# HIGH-Re TGV MAIN JOBS (spec REPRO_3D_TGV_highRe_DFGY2007 v1; same layout as the 15 Nov campaign).
#   REPRO_JOB=A: TH5, TH1, TH4 (256^3), one per H200, lanes TH5;TH1;TH4 (-p mit_preemptable --gres=gpu:h200:3 -N 1
#   -c 24 --mem=256G --time=04:45:00).  REPRO_JOB=B: TH6, TH2, TH3 packed on one L40S (-p mit_normal_gpu
#   --gres=gpu:l40s:1 -c 16 --mem=128G --time=06:00:00).
# Both write the SAME output root $SCR/tgvh_run; post-processing (spec 4.5) runs at the end of whichever job finishes
#   last (all 6 DONE.json, lock file).  Resumable: DONE runs skipped; in-progress runs resume from work/ckpt.npz.
#   USR1 (900 s before the limit) or TERM (preemption): children checkpoint, then the job requeues itself.
echo "== tgvh_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} kind ${REPRO_JOB:-unset}"
set -u
. $REPRO_CODE/repro_env.sh
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
OUT=$SCR/tgvh_run
mkdir -p $OUT/logs
cd $REPRO_CODE/tgvh
# job A lanes (dry-run load balance, LOG 15 Nov 18:01); REPRO_LANES=0 on the sbatch line -> dynamic slots
ASSIGN=()
if [ "$REPRO_JOB" = A ] && [ "${REPRO_LANES:-1}" = 1 ]; then ASSIGN=(--assign "TH5;TH1;TH4"); fi
CH=""
requeue() { echo "== signal $(date): checkpoint + requeue"; [ -n "$CH" ] && kill -USR1 $CH 2>/dev/null; wait $CH; \
            scontrol requeue $SLURM_JOB_ID; exit 0; }
trap requeue USR1 TERM
$PY -B tgvh_campaign.py --job $REPRO_JOB --out $OUT --python $PY --slots-per-gpu ${REPRO_SLOTS:-1} \
    ${REPRO_FRAC:+--frac $REPRO_FRAC} --ckpt-s ${REPRO_CKPT_S:-1800} "${ASSIGN[@]}" &
CH=$!
wait $CH
RC=$?
echo "== tgvh_job END $(date) rc $RC"
if [ $RC = 99 ]; then scontrol requeue $SLURM_JOB_ID; exit 0; fi
exit $RC

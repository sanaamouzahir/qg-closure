#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509 # = diag job 3's list (node3006 CUDA init; node4207 foreign GPU memory; 4203 Sanaa; 4106 / 1319 hung; 3509)
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:00:00           # 3-h segments, requeued (USR1 600 s before the limit); stages resume from DONE.json
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J inloop1_3d
#SBATCH --open-mode=append
# IN-LOOP ROUND 1 (Sanaa 12 Nov, SPEC inloop1 + her binding structure): ONE job, five stages; stage N starts only when
# stage N-1's check file $IL_DATA_ROOT/stage<N-1>/DONE.json exists AND its own script $JOBDIR/stage<N>.sh exists (a
# stage script deployed later is waited for, never skipped).  Each stage script is read when its stage starts.
#   1 generation (built in: dj_sched.py + tasks_stage1.json; every start-up check passes before any generation run)
#   2 exact roots + records (stage2.sh)  3 per-cell share table (stage3.sh)
#   4a training to 20 epochs (stage4a.sh)  5a projected per-cell scores + solver runs vs net off and vs 28774270 FA (stage5a.sh)
#   4b training resumed to 60 epochs (stage4b.sh)  5b the same as 5a on it (stage5b.sh); 5a / 5b copy small products to the pool
# Order: 1, 2, 3, 4a, 5a, 4b, 5b; each waits on the PREVIOUS one's DONE.json.
# A stage is done when ITS DONE.json exists (written last by the stage); a requeue resumes at the first stage without one.
# Required exports: IL_DATA_ROOT (a FRESH folder on /orcd/scratch), S5_CODE_ROOT (the deployed tree), IL_JOBDIR.
# Submit (from the deployed job dir):
#   cd $JOBDIR && sbatch -o $IL_DATA_ROOT/log/%x.%j.log --export=ALL,IL_DATA_ROOT=$DATA,IL_JOBDIR=$JOBDIR,S5_CODE_ROOT=$TREE il.slurm
set -u
JOBDIR=${IL_JOBDIR:-${SLURM_SUBMIT_DIR:-$PWD}}
DATA=${IL_DATA_ROOT:?IL_DATA_ROOT must be set}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=${DJ_PY:-$MAIN/env/bin/python}
WAIT_S=${IL_STAGE_WAIT_S:-60}
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
mkdir -p "$DATA/log"
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
echo "== inloop1  data $DATA  jobdir $JOBDIR  tree ${S5_CODE_ROOT:-unset}  host $(hostname)  $(date)  segment $SEG"
( cd "$JOBDIR" && sha256sum -c --quiet JOB_SHA256.txt ) || { echo "== STOP: job files do not match JOB_SHA256.txt"; exit 2; }
cp "$JOBDIR/JOB_SHA256.txt" "$DATA/log/job_sha_$SEG.txt"
case "$DATA" in /orcd/scratch/*|/home/sanaamz/orcd/scratch/*) ;; *) [ "${IL_ALLOW_NON_SCRATCH:-0}" = 1 ] || { echo "== STOP: IL_DATA_ROOT is not on scratch"; exit 2; } ;; esac
if [ "${IL_CPU_SMOKE:-0}" != "1" ]; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || { echo "== STOP: nvidia-smi failed"; exit 3; }
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q L40S || { echo "== STOP: no L40S"; exit 3; }
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi
df -h "$DATA" | tail -1
. "$JOBDIR/il_env.sh"
export DJ_PY=$PY IL_JOBDIR=$JOBDIR
USR1=0
trap 'USR1=1' USR1

done_of() { [ -f "$DATA/stage$1/DONE.json" ]; }

# ---------------------------------------------------------------- stage 1 (built in)
if ! done_of 1; then
  mkdir -p "$DATA/stage1/queue" "$DATA/stage1/log"
  : > "$DATA/stage1/queue/SEALED"                                   # fixed task list: no open queue
  "$PY" -B "$JOBDIR/dj_sched.py" run --tasks "$JOBDIR/tasks_stage1.json" --out "$DATA/stage1" --code "$S5_CODE_ROOT" \
        --jobdir "$JOBDIR" --py "$PY" &
  wait $!; rc=$?
  if [ $USR1 = 1 ]; then echo "== USR1 during stage 1: dj_sched requeued the job"; exit 0; fi
  if [ $rc -ne 0 ]; then echo "== STOP: stage 1 rc $rc"; echo $rc > "$DATA/stage1/FAILED"; exit 1; fi
  ( cd "$S5_CODE_ROOT" && "$PY" -B -c "import sys; sys.path[:0] = ['experiments/S5_3d/nn2_inloop1/code', 'experiments/S5_3d/nn2_netonoff/code']; import il_rec; il_rec.write_stage_done('$DATA')" )     && done_of 1 || { echo "== STOP: stage 1 DONE.json not written"; echo 1 > "$DATA/stage1/FAILED"; exit 1; }
fi

# ---------------------------------------------------------------- stages 2..5 (scripts deployed while stage 1 runs)
P=1
for N in 2 3 4a 5a 4b 5b; do                                      # Sanaa 12 Nov night: 4a = 20 epochs -> 5a on it; 4b = resume to 60 -> 5b
  if done_of $N; then echo "== stage $N: done (resume)"; P=$N; continue; fi
  while ! done_of $P || [ ! -f "$JOBDIR/stage$N.sh" ]; do
    [ $USR1 = 1 ] && { echo "== USR1 while waiting for stage $N: requeue"; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
    [ -f "$DATA/stage$P/FAILED" ] && { echo "== STOP: stage $P FAILED"; exit 1; }
    echo "== $(date +%T) waiting: stage$P/DONE.json $(done_of $P && echo ok || echo missing), stage$N.sh $([ -f "$JOBDIR/stage$N.sh" ] && echo ok || echo missing)"
    sleep "$WAIT_S" & wait $!
  done
  mkdir -p "$DATA/stage$N"
  sha256sum "$JOBDIR/stage$N.sh" | tee "$DATA/stage$N/script_sha_$SEG.txt"
  echo "== stage $N start $(date)"
  bash "$JOBDIR/stage$N.sh" > "$DATA/log/stage${N}_$SEG.log" 2>&1 &
  wait $!; rc=$?
  if [ $USR1 = 1 ]; then echo "== USR1 during stage $N (rc $rc): requeue"; scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
  if [ $rc -ne 0 ] || ! done_of $N; then echo "== STOP: stage $N rc $rc, DONE.json $(done_of $N && echo ok || echo missing)"
    echo $rc > "$DATA/stage$N/FAILED"; exit 1; fi
  echo "== stage $N done $(date)"
  P=$N
done
echo "== inloop1 all stages done $(date)"
exit 0

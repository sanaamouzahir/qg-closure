#!/bin/bash
#SBATCH -J e10r_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 rerun stage (user request 2026-10-06, conditional).  Submit FROM code/ only after results/rerun_best/BEST.json
# exists:  sbatch e10r_chain.slurm.  One fresh python process per entry; entries recorded atomically, skipped on resume.
# Queues ONE successor (afterany) if entries remain; generations capped at 15; no new entry after E10R_GUARD_S (4 h).
# Stop: touch ../results/rerun_best/STOP.  Never touches E8 / E9 jobs or files, or PAUSE_J10.
set -u
export E10R_JOB_T0=$(date +%s)
export E10R_GEN=${E10R_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
RR=$E10/results/rerun_best
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e10r_chain}
GUARD=${E10R_GUARD_S:-14400}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  generation ${E10R_GEN}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt; cat $RR/BEST.json
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
[ -e $RR/BEST.json ] || { echo "== BEST.json missing: stage not released"; exit 0; }
N=$($PY e10_rerun.py --remaining)
echo "== unfinished entries: $N"
if [ ! -e "$RR/STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E10R_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E10R_GEN=$((E10R_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e10r_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E10R_GEN+1)) $(date)" >> $RR/CHAIN_JOBS
  fi
fi
for g in $($PY e10_rerun.py --entries); do
  [ -e "$RR/STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E10R_JOB_T0 ))
  if [ $el -gt $GUARD ]; then echo "== guard reached before entry $g"; break; fi
  [ -e "$RR/entries/$g.json" ] && continue
  echo "== entry $g  $(date)"
  $PY e10_rerun.py --entry $g
  echo "== entry $g exit $?  $(date)"
done
N=$($PY e10_rerun.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  $PY e10r_tables.py --out $E10/report/E10_rerun_tables.md
  date > $RR/ALL_DONE
fi
exit 0

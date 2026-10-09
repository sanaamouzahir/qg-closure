#!/bin/bash
#SBATCH -J e10r2_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 step C (Addendum 1 + Addendum 2 sequencing).  Submit FROM code/ after results/rerun_best2/CONFIG.json exists:
#   sbatch e10r2_chain.slurm
# 1. Confirmation: the combination vs the production baseline on the two lever cells (e10_confirm.py, 10 steps each).
#    If the combination fails the error-relative answer check, records results/rerun_best2/CONFIRM_FAILED and stops.
# 2. The rerun (e10_rerun2.py, 26 cells or 23 without the blast), one fresh process per entry, skipped on resume.
# Queues ONE successor (afterany) while entries remain; generations capped at 15; no new entry after 4 h.
# Stop: touch ../results/rerun_best2/STOP.  Never touches other experiments' jobs or files, or PAUSE_J10.
set -u
export E10R2_JOB_T0=$(date +%s)
export E10R2_GEN=${E10R2_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
RR=$E10/results/rerun_best2
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e10r2_chain}
GUARD=${E10R2_GUARD_S:-14400}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  generation ${E10R2_GEN}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt; cat $RR/CONFIG.json
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
[ -e $RR/CONFIG.json ] || { echo "== CONFIG.json missing"; exit 0; }
cancel_succ() { for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done; }
[ -e $RR/CONFIRM_FAILED ] && { echo "== confirmation failed earlier"; cancel_succ; exit 0; }
N=$(( $($PY e10_confirm.py --remaining) + $($PY e10_rerun2.py --remaining) ))
echo "== unfinished entries: $N"
if [ ! -e "$RR/STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E10R2_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E10R2_GEN=$((E10R2_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e10r2_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E10R2_GEN+1)) $(date)" >> $RR/CHAIN_JOBS
  fi
fi
for g in $($PY e10_confirm.py --entries); do
  [ -e "$RR/STOP" ] && { echo "== STOP present"; exit 0; }
  echo "== confirm $g  $(date)"; $PY e10_confirm.py --entry $g; echo "== confirm $g exit $?"
done
V=$($PY e10_confirm.py --verdict); echo "== confirmation verdict: $V"
if [ "$V" != "pass" ]; then
  [ "$V" = "fail" ] && { date > $RR/CONFIRM_FAILED; cancel_succ; }
  exit 0
fi
for g in $($PY e10_rerun2.py --entries); do
  [ -e "$RR/STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E10R2_JOB_T0 ))
  if [ $el -gt $GUARD ]; then echo "== guard reached before entry $g"; break; fi
  [ -e "$RR/entries/$g.json" ] && continue
  echo "== entry $g  $(date)"; $PY e10_rerun2.py --entry $g; echo "== entry $g exit $?  $(date)"
done
N=$($PY e10_rerun2.py --remaining)
echo "== unfinished rerun entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then cancel_succ; date > $RR/ALL_DONE; fi
exit 0

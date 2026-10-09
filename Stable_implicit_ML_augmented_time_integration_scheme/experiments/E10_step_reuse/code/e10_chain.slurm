#!/bin/bash
#SBATCH -J e10_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 chain (spec/SPEC.md).  Submit FROM code/:  sbatch e10_chain.slurm
# Order: the gate entry first; if the gate is not "pass" the chain records results/GATE_FAILED, cancels its own queued
# successor and stops BEFORE the variant matrix.  Then the cells, one fresh python process per entry; every entry is
# recorded atomically and skipped on resume.  If entries remain at start, queues ONE successor (afterany) under the same
# name; generations capped at 6.  A new entry is not started after E10_GUARD_S (default 4.5 h) of wall.
# Stop: touch ../results/STOP.  Never touches other experiments' jobs or files, E8, E9, or PAUSE_J10.
set -u
export E10_JOB_T0=$(date +%s)
export E10_GEN=${E10_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
cd $E10/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e10_chain}
GUARD=${E10_GUARD_S:-16200}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E10_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E10 payload and the read-only E8 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H" 2>/dev/null
STOP=$E10/results/STOP
cancel_succ() {
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
}
GS=$($PY e10_gpu.py --gate-status)
if [ "$GS" = "fail" ]; then
  echo "== gate FAILED earlier: matrix not run"; date > $E10/results/GATE_FAILED; cancel_succ; exit 0
fi
N=$($PY e10_gpu.py --remaining)
echo "== unfinished entries: $N   gate: $GS"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E10_GEN" -lt 6 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E10_GEN=$((E10_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e10_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E10_GEN+1)) $(date)" >> $E10/results/CHAIN_JOBS
  fi
fi
for g in $($PY e10_gpu.py --groups); do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E10_JOB_T0 ))
  if [ $el -gt $GUARD ]; then echo "== guard reached before entry $g"; break; fi
  echo "== entry $g  $(date)"
  $PY e10_gpu.py --group $g
  echo "== entry $g exit $?  $(date)"
  if [ "$g" = "G__Q1a_128__x20" ]; then
    GS=$($PY e10_gpu.py --gate-status)
    echo "== gate status: $GS"
    if [ "$GS" != "pass" ]; then
      echo "== gate not passed: stopping before the variant matrix"; date > $E10/results/GATE_FAILED; cancel_succ; exit 0
    fi
  fi
done
N=$($PY e10_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  cancel_succ
  $PY e10_tables.py --entries $E10/results/entries --out $E10/report/E10_tables.md
  date > $E10/results/ALL_DONE
fi
exit 0

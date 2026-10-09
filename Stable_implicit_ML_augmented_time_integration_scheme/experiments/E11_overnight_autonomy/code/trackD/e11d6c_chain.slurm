#!/bin/bash
#SBATCH -J e11d6c_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy/logs/trackD/slurm/%x.%j.log
# E11 Track D follow-up D-6c chain (copy of e11d_chain.slurm: D_SET=6c, results/trackD/d6c, name e11d6c_chain; smoke = weak
# heater 60x, 2 steps, with the l6c preconditioner).  Submit FROM code/trackD:  sbatch e11d6c_chain.slurm
# Generation 1 first runs the smoke (hot-bump build + two 2-step cells, results/trackD/smoke); only if it passes does
# the chain queue a successor and run the production groups (D1, then D3, then D2; one python process per group, every
# entry recorded atomically and skipped on resume).  Each generation queues ONE successor (afterany) while entries
# remain; generations capped at 6.  Stop: touch ../../results/trackD/STOP.  Touches nothing outside E11 trackD folders;
# no other job and PAUSE_J10 untouched.
set -u
export D_JOB_T0=$(date +%s)
export D_GEN=${D_GEN:-1}
export D_SET=6c
ROOT=~/Stable_implicit_ML_augmented_time_integration_scheme
E11=$ROOT/experiments/E11_overnight_autonomy
RD=$E11/results/trackD/d6c
cd $E11/code/trackD
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$ROOT/env/bin/python
NAME=${SLURM_JOB_NAME:-e11d6c_chain}
STOP=$E11/results/trackD/STOP
GUARD=${D_GUARD_S:-16200}
mkdir -p $RD $E11/logs/trackD/slurm
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${D_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the trackD payload and of the read-only E8 / E8b imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $ROOT/experiments/E8_implicit_slope_first_march/code/*.py $ROOT/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $ROOT/experiments/E8b_order_diagnosis/code/e8b_gpu.py $ROOT/experiments/E8b_order_diagnosis/code/e8b_gpu2.py
sha256sum $ROOT/experiments/E10_step_reuse/code/{e10_prec,e10_lev6,e10_gpu,e10_reuse,e10_ab}.py
git -C $ROOT/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
if [ ! -e $RD/SMOKE_PASSED ]; then
  echo "== smoke  $(date)"
  for g in $(D_SMOKE=1 $PY d_paths.py --groups); do
    [ -e "$STOP" ] && { echo "== STOP present"; exit 0; }
    echo "== smoke group $g  $(date)"; D_SMOKE=1 $PY d_worker.py --group $g; echo "== smoke group $g exit $?  $(date)"
  done
  D_SMOKE=1 $PY d_tables.py > /dev/null 2>&1
  if D_SMOKE=1 $PY d_paths.py --smoke-pass > $RD/smoke_check.${SLURM_JOB_ID}.json; then
    date > $RD/SMOKE_PASSED; echo "== smoke PASS"; cat $RD/smoke_check.${SLURM_JOB_ID}.json
  else
    echo "== smoke FAIL: chain stops, nothing queued"; cat $RD/smoke_check.${SLURM_JOB_ID}.json; exit 1
  fi
fi
N=$($PY d_paths.py --remaining)
echo "== unfinished entries: $N"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$D_GEN" -lt 6 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,D_GEN=$((D_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e11d6c_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((D_GEN+1)) $(date)" >> $RD/CHAIN_JOBS
  fi
fi
for g in $($PY d_paths.py --groups); do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - D_JOB_T0 ))
  if [ $el -gt $GUARD ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY d_worker.py --group $g
  echo "== group $g exit $?  $(date)"
  $PY d_tables.py > /dev/null 2>&1
done
$PY d_tables.py --full > /dev/null 2>&1
N=$($PY d_paths.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $RD/ALL_DONE
fi
exit 0

#!/bin/bash
#SBATCH -J e8b_chain2
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E8b_order_diagnosis/logs/slurm/%x.%j.log
# E8b chain 2 (SPEC.md Addendum 2, 2026-10-06, Parts 1-4; copy of e8b_chain.slurm, names changed).  Submit FROM code/:  sbatch e8b_chain2.slurm
# Runs the groups of e8b_gpu2.py in order, one python process per group; every entry is recorded atomically and skipped
# on resume.  If entries remain at start, queues ONE successor (afterany) under the same name; generations capped at 5.
# Stop: touch ../results/STOP.  Never touches E8 files/jobs or PAUSE_J10.
set -u
export E8B_JOB_T0=$(date +%s)
export E8B_GEN=${E8B_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E8B=$D/experiments/E8b_order_diagnosis
cd $E8B/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e8b_chain2}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E8B_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E8b payload and the read-only E8 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $D/experiments/E9_sound_in_L/code/partA/e9a_gpu.py $D/experiments/cost_step_count_run_stats/code/e2_wrapper.py
echo "== limiter switch source (read-only grep)"; grep -n "limiters ==" $D/experiments/cost_step_count_run_stats/code/e2_wrapper.py
grep -rn "def read_positivity" -A30 $D/JAXFLUIDS/src/jaxfluids/input 2>/dev/null | head -45
echo "== reconstruction stencil registry (read-only grep)"; grep -rn "DICT\[\|\": " $D/JAXFLUIDS/src/jaxfluids/stencils/reconstruction/shock_capturing/__init__.py $D/JAXFLUIDS/src/jaxfluids/stencils/reconstruction/shock_capturing/weno/__init__.py 2>/dev/null | head -60
STOP=$E8B/results/STOP
N=$($PY e8b_gpu2.py --remaining)
echo "== unfinished entries: $N"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E8B_GEN" -lt 5 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E8B_GEN=$((E8B_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e8b_chain2.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E8B_GEN+1)) $(date)" >> $E8B/results/CHAIN_JOBS2
  fi
fi
for g in $($PY e8b_gpu2.py --groups); do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E8B_JOB_T0 ))
  if [ $el -gt ${E8B_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e8b_gpu2.py --group $g
  echo "== group $g exit $?  $(date)"
done
N=$($PY e8b_gpu2.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E8B/results/ALL_DONE2
fi
exit 0

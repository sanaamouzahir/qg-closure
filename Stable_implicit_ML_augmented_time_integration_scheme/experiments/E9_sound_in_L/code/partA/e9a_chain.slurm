#!/bin/bash
#SBATCH -J e9a_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA/slurm/%x.%j.log
# E9 Part A chain (copy of the E8b chain, names changed).  Submit FROM code/partA:  sbatch e9a_chain.slurm
# Runs the groups of e9a_gpu.py in order, one python process per group; every entry is recorded atomically and skipped
# on resume.  If entries remain at start, queues ONE successor (afterany) under the same name; generations capped at 5.
# Stop: touch ../../results/partA/STOP.  Never touches E8 / E8b files or jobs, or PAUSE_J10.  Slope = FD (c = 1e-7).
set -u
export E9A_JOB_T0=$(date +%s)
export E9A_GEN=${E9A_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partA
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e9a_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E9A_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E9 Part A payload and the read-only E8 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
STOP=$E9/results/partA/STOP
N=$($PY e9a_gpu.py --remaining)
echo "== unfinished entries: $N"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E9A_GEN" -lt 5 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E9A_GEN=$((E9A_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e9a_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E9A_GEN+1)) $(date)" >> $E9/results/partA/CHAIN_JOBS
  fi
fi
for g in $($PY e9a_gpu.py --groups); do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E9A_JOB_T0 ))
  if [ $el -gt ${E9A_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e9a_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
$PY e9a_tables.py || true
N=$($PY e9a_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E9/results/partA/ALL_DONE
fi
exit 0

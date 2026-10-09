#!/bin/bash
#SBATCH -J e11s2b_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy/logs/trackS2b/slurm/%x.%j.log
# E11 Track S2b chain (coordinator follow-up 2026-10-07; copy of e11s_chain.slurm; copy of E8b's e8b_chain2.slurm with names changed).  Submit FROM code/trackS:
#   sbatch e11s2b_chain.slurm
# Runs the groups of e11s2b_gpu.py in order (L, Z6, W), one python process per group; every entry is recorded atomically and
# skipped on resume.  If entries remain at start, queues ONE successor (afterany) under the same name; generations capped
# at 5.  Stop: touch ../../results/trackS2b/STOP.  Never touches E8/E9/E10 files or jobs, or PAUSE_J10.
set -u
export E11S_JOB_T0=$(date +%s)
export E11S2B_GEN=${E11S2B_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E11=$D/experiments/E11_overnight_autonomy
cd $E11/code/trackS
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e11s2b_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E11S2B_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the Track S payload and the read-only E8b / E8 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/E8b_order_diagnosis/code/e8b_gpu.py $D/JAXFLUIDS/src/jaxfluids/stencils/reconstruction/shock_capturing/weno/weno5_z.py
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
echo "== JAX-Fluids upwind folder (read-only)"; ls -la $D/JAXFLUIDS/src/jaxfluids/stencils/reconstruction/upwind/
STOP=$E11/results/trackS2b/STOP
N=$($PY e11s2b_gpu.py --remaining)
echo "== unfinished entries: $N"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E11S2B_GEN" -lt 5 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E11S2B_GEN=$((E11S2B_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e11s2b_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j gen $((E11S2B_GEN+1)) $(date)" >> $E11/results/trackS2b/CHAIN_JOBS
  fi
fi
for g in $($PY e11s2b_gpu.py --groups); do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E11S_JOB_T0 ))
  if [ $el -gt ${E11S_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e11s2b_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
N=$($PY e11s2b_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E11/results/trackS2b/ALL_DONE
fi
exit 0

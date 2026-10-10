#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=1000
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 Part B' lane O2 GPU chain.  Submit FROM code/:  sbatch -J o2_<GROUP> --export=ALL,O2_GROUP=<GROUP> o2_job.slurm
# One fresh python process per entry.  Work left at the guard -> ONE successor (afterany), generation cap 4; an entry
# that ends without a record stops the job (the successor retries; <= 3 attempts per entry).  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19000}
GEN=${O2_GEN:-1}
G=${O2_GROUP:?O2_GROUP}
PROG=${O2_PROG:-o2_gpu.py}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
R=$E27/results/O2
mkdir -p $R
cd $E27/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  group $G  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum o2_gpu.py o2_cg.py e27_gpu.py e27_krylov.py o2_job.slurm $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
N=$($PY $PROG --remaining $G); echo "== remaining before: $N"
if [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 4 ] && [ -z "$(squeue -u $USER -h -n o2_$G -t PD)" ]; then
  j=$(sbatch --parsable --nice=${O2_NICE:-1000} -J o2_$G --export=ALL,O2_GROUP=$G,O2_PROG=$PROG,O2_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} o2_job.slurm) \
    && echo "== successor $j" && echo "$j $G gen $((GEN+1)) $(date)" >> $R/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY $PROG --next $G)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run: stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY $PROG --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY $PROG --remaining $G); echo "== remaining after: $N"
exit 0

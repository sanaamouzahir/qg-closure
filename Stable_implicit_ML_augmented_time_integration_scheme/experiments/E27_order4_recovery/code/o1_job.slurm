#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=100
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 lane O1 GPU chain (submit FROM code/: sbatch -J e27_O1 o1_job.slurm).  Candidate weight sets in the A4 cell (Taylor-Green 128^3,
# linear weights): per set a preconditioner smoke + one-step smoke, then 20x and 10x cells (results/O1/sets/*.json).
# ONE FRESH PYTHON PROCESS PER ENTRY.  A failed smoke writes SMOKE_FAIL__<set> -> that set's cells are skipped;
# work left -> ONE successor (afterany), generation cap 4; an entry that ends without a record stops
# the job (successor retries; <= 3 attempts per entry); tables are built on the laptop from the fetched entries.
# nice 100 (Sanaa 2026-10-09: order-4 recovery first).  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GEN=${O1_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
R=$E27/results/O1
mkdir -p $R
cd $E27/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh ../results/O1/sets/*.json $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
N=$($PY o1_gpu.py --remaining); echo "== remaining before: $N"
if [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 4 ] && [ -z "$(squeue -u $USER -h -n e27_O1 -t PD)" ]; then
  j=$(sbatch --parsable --nice=100 -J e27_O1 --export=ALL,O1_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} o1_job.slurm) \
    && echo "== successor $j" && echo "$j O1 gen $((GEN+1)) $(date)" >> $R/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY o1_gpu.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY o1_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY o1_gpu.py --remaining); echo "== remaining after: $N"
if { [ "${N:-0}" -eq 0 ] || [ "$GEN" -ge 4 ]; } && mkdir $R/END_SUBMITTED 2>/dev/null; then
  rmdir $R/END_SUBMITTED; echo "== chain done (tables are built on the laptop)"
fi
exit 0

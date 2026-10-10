#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --requeue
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
sha256sum o2_gpu.py o2_cg.py o2_stall.py e27_gpu.py e27_krylov.py o2_job.slurm $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
# GPU visibility (incident 2026-10-10: a node gave JAX no GPU -> every entry recorded error:context 'cpu'): check first;
# without a GPU run NO entry, resubmit this same link once more (gen-capped) and exit
if ! $PY -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform != 'cpu' else 1)"; then
  echo "== JAX sees no GPU on $(hostname): no entry run"
  if [ -n "${O2_CHAIN+x}" ] && [ "$GEN" -lt 8 ]; then
    j=$(sbatch --parsable --nice=1000 -J o2_$G --export=ALL,O2_PROG=$PROG,O2_GROUP=$G,O2CG_KINDS=${O2CG_KINDS:-},O2_CHAIN="$O2_CHAIN",O2_GEN=$((GEN+1)) o2_job.slurm)       && echo "== resubmitted same link $j" && echo "$j nogpu-resubmit $PROG $G gen $((GEN+1)) $(date)" >> $R/JOBS
  fi
  exit 3
fi
N=$($PY $PROG --remaining $G); echo "== remaining before: $N"
if [ -z "${O2_CHAIN+x}" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 4 ] && [ -z "$(squeue -u $USER -h -n o2_$G -t PD)" ]; then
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
# chain mode (coordinator 2026-10-10: at most ONE O2 GPU job at a time): resubmit the same link if work is left (guard
# hit), else the next link; always afterany on this job, always nice 1000
if [ -n "${O2_CHAIN+x}" ]; then
  if [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 6 ]; then NEXT="$PROG:$G:${O2CG_KINDS:-} $O2_CHAIN"; else NEXT="$O2_CHAIN"; fi
  if [ -z "$(echo $NEXT)" ] && [ -s $R/CHAIN_APPEND ]; then        # dynamic extension: first line = next link list
    NEXT=$(head -n 1 $R/CHAIN_APPEND); tail -n +2 $R/CHAIN_APPEND > $R/CHAIN_APPEND.tmp && mv $R/CHAIN_APPEND.tmp $R/CHAIN_APPEND
    echo "== chain extended from CHAIN_APPEND: $NEXT"
  fi
  set -- $NEXT
  if [ $# -gt 0 ]; then
    IFS=: read -r p g k <<< "$1"; shift; REST="$*"
    j=$(sbatch --parsable --nice=1000 -J o2_$g --export=ALL,O2_PROG=$p,O2_GROUP=$g,O2CG_KINDS=$k,O2_CHAIN="$REST",O2_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} o2_job.slurm)       && echo "== chain next $j ($p $g $k) rest: $REST" && echo "$j chain $p $g $k gen $((GEN+1)) $(date)" >> $R/JOBS
  fi
fi
exit 0

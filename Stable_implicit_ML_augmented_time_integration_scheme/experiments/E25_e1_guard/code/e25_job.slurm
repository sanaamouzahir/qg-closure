#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=100
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E25_e1_guard/logs/%x.%j.log
# E25 GPU chain job for ONE group (submit FROM code/: sbatch -J e25_<G> --export=ALL,E25_GRP=<G> e25_job.slurm).
# Groups: H = strong heater; W = weak heater + blast 128^3 + blast 64^3; T = hot conduction bump.  S = smoke (run by the
# same script, no successor).  ONE FRESH PYTHON PROCESS PER ENTRY (binding, 2026-10-09 state-leak incident).
# Entries are recorded atomically; a rerun skips recorded ones; long marches checkpoint at the 5 h guard (E15 resume).
# Decision rules inside the job: no SMOKE_PASS -> nothing runs, no successor.  Work left -> ONE successor per generation
# (afterany), generation cap 4.  An entry that ends without a record stops this job (its successor retries; at most 3
# attempts per entry, then it is recorded as not_run:attempts_exhausted).  When this group is finished (or at the cap) it
# writes GROUP_DONE_<G>; the job that sees every group finished submits the CPU end job once (atomic mkdir marker).
# Never cancels any job.  No scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GRP=${E25_GRP:?E25_GRP missing}
GEN=${E25_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E25=$D/experiments/E25_e1_guard
PY=$D/env/bin/python
cd $E25/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  group $GRP  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh $D/experiments/E16_positivity_and_heat_limit/code/e16_gpu.py $D/experiments/E15_final_config_validation/code/e15_gpu.py \
  $D/experiments/E12_cheap_variant_decisive/code/e12_gpu.py $D/experiments/E14_solve_limit/code/e14_gpu.py \
  $D/experiments/cost_step_count_run_stats/code/e2_weno_tangent.py
if [ "$GRP" != "S" ] && [ ! -e $E25/results/SMOKE_PASS ]; then echo "== no SMOKE_PASS: not running, no successor"; exit 0; fi
N=$($PY e25_gpu.py --remaining $GRP); echo "== remaining before: $N"
if [ "$GRP" != "S" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 4 ] && [ -z "$(squeue -u $USER -h -n e25_$GRP -t PD)" ]; then
  j=$(sbatch --parsable -J e25_$GRP --export=ALL,E25_GRP=$GRP,E25_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e25_job.slurm) \
    && echo "== successor $j" && echo "$j group $GRP gen $((GEN+1)) $(date)" >> $E25/results/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e25_gpu.py --next $GRP)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e25_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"      # fresh process per entry
  last=$e
done
[ "$GRP" = "S" ] && { echo "== smoke done: $(ls $E25/results | grep SMOKE_)"; [ -e $E25/results/SMOKE_PASS ] && exit 0 || exit 1; }
N=$($PY e25_gpu.py --remaining $GRP); echo "== remaining after: $N"
if [ "${N:-0}" -eq 0 ] || [ "$GEN" -ge 4 ]; then
  echo "$(date) job ${SLURM_JOB_ID} gen $GEN remaining $N" > $E25/results/GROUP_DONE_$GRP
fi
alld=1; for g in $($PY e25_gpu.py --groups); do [ -e $E25/results/GROUP_DONE_$g ] || alld=0; done
if [ $alld -eq 1 ] && mkdir $E25/results/END_SUBMITTED 2>/dev/null; then
  e=$(sbatch --parsable -J e25_end e25_end.slurm) && echo "$e" > $E25/results/END_SUBMITTED/job && echo "== end job $e"
fi
exit 0

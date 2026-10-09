#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=400
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E26_linear_weights_fair/logs/%x.%j.log
# E26 GPU chain job for ONE group (submit FROM code/: sbatch -J e26_<G> --export=ALL,E26_GRP=<G> e26_job.slurm).
# Ruling 2026-10-09: our scheme's production cells are PAUSED (order-4 recovery first); comparators + diagnostic kept.
# Groups: T = Taylor-Green 128^3 + 64^3 (+ the diagnostic arms); W = weak heater; H = strong heater; B = hot bump;
# S = smoke (same script, no successor; exit 1 without SMOKE_PASS so the afterok chains never start).
# ONE FRESH PYTHON PROCESS PER ENTRY (binding, 2026-10-09 state-leak incident).  Entries are recorded atomically; a rerun
# skips recorded ones; long marches / references checkpoint at the 5 h guard and resume in the successor.
# Decision rules inside the job: no SMOKE_PASS -> nothing runs, no successor.  Work left -> ONE successor per generation
# (afterany), generation cap 6.  An entry that ends without a record stops this job (its successor retries; at most 3
# attempts per entry, then not_run:attempts_exhausted).  A failed reference / prerequisite records its dependants as
# not_run (cheap) instead of running them.  When the group is finished (or at the cap) it writes GROUP_DONE_<G>; the job
# that sees every group finished submits the CPU end job (tables, STATUS.md, FINAL_DONE) once (atomic mkdir marker).
# nice 400: queued behind the E23 / E25 GPU jobs (per-user GPU limit 2).  Never cancels any job.  No scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GRP=${E26_GRP:?E26_GRP missing}
GEN=${E26_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E26=$D/experiments/E26_linear_weights_fair
PY=$D/env/bin/python
cd $E26/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  group $GRP  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh $D/experiments/E17_tgv_linear_weights/code/e17_gpu.py $D/experiments/E16_positivity_and_heat_limit/code/e16_gpu.py \
  $D/experiments/E19_split_order/code/e19_gpu.py $D/experiments/E15_final_config_validation/code/e15_gpu.py \
  $D/experiments/E12_cheap_variant_decisive/code/e12_gpu.py $D/experiments/E14_solve_limit/code/e14_gpu.py \
  $D/experiments/cost_step_count_run_stats/code/e2_weno_tangent.py
if [ "$GRP" != "S" ] && [ ! -e $E26/results/SMOKE_PASS ]; then echo "== no SMOKE_PASS: not running, no successor"; exit 0; fi
N=$($PY e26_gpu.py --remaining $GRP); echo "== remaining before: $N"
if [ "$GRP" != "S" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 6 ] && [ -z "$(squeue -u $USER -h -n e26_$GRP -t PD)" ]; then
  j=$(sbatch --parsable --nice=400 -J e26_$GRP --export=ALL,E26_GRP=$GRP,E26_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e26_job.slurm) \
    && echo "== successor $j" && echo "$j group $GRP gen $((GEN+1)) $(date)" >> $E26/results/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e26_gpu.py --next $GRP)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e26_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"      # fresh process per entry
  last=$e
done
[ "$GRP" = "S" ] && { echo "== smoke done: $(ls $E26/results | grep SMOKE_)"; [ -e $E26/results/SMOKE_PASS ] && exit 0 || exit 1; }
N=$($PY e26_gpu.py --remaining $GRP); echo "== remaining after: $N"
# order diagnostic for experiments/E27_order4_recovery: results/order_diag/ rebuilt by every T generation (DONE when complete)
if [ "$GRP" = "T" ] && [ ! -e $E26/results/order_diag/DONE ]; then $PY e26_tables.py --order-diag $E26/results || echo "== order_diag FAILED"; fi
if [ "${N:-0}" -eq 0 ] || [ "$GEN" -ge 6 ]; then
  echo "$(date) job ${SLURM_JOB_ID} gen $GEN remaining $N" > $E26/results/GROUP_DONE_$GRP
fi
alld=1; for g in $($PY e26_gpu.py --groups); do [ -e $E26/results/GROUP_DONE_$g ] || alld=0; done
if [ $alld -eq 1 ] && mkdir $E26/results/END_SUBMITTED 2>/dev/null; then
  e=$(sbatch --parsable -J e26_end e26_end.slurm) && echo "$e" > $E26/results/END_SUBMITTED/job && echo "== end job $e"
fi
exit 0

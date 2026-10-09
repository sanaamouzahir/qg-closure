#!/bin/bash
# E26 submission (run ON ORCD from code/): smoke group S, then the four chains afterok on the smoke.  Records the ids in
# results/JOBS.  Never cancels anything.
set -eu
cd "$(dirname "$0")"
R=../results
s=$(sbatch --parsable --nice=400 -J e26_S --export=ALL,E26_GRP=S e26_job.slurm)
echo "$s smoke $(date)" >> $R/JOBS
for g in T W H B; do
  j=$(sbatch --parsable --nice=400 -J e26_$g --export=ALL,E26_GRP=$g,E26_GEN=1 --dependency=afterok:$s e26_job.slurm)
  echo "$j group $g gen 1 (afterok $s) $(date)" >> $R/JOBS
done
cat $R/JOBS

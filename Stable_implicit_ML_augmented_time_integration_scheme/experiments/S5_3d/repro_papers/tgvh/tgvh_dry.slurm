#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J tgvh_dry
#SBATCH --open-mode=append
# GPU dry run (spec 1.4). DRY_KIND=B (1 L40S): the full 64^3 run TH3 alone (fraction 0.9), then a 128^3 probe of TH2.
# DRY_KIND=A (1 H200): a 256^3 probe of TH1.  Probes: 3 warm-up steps (both compiles) discarded, then 20 timed steps,
# no preallocation (measured peak_bytes_in_use).  Output $SCR/dry_tgvh/<kind>_<job>/
echo "== tgvh_dry START $(date) $(hostname) job ${SLURM_JOB_ID:-none} kind ${DRY_KIND:-unset}"
set -u
. $REPRO_CODE/repro_env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
OUT=$SCR/dry_tgvh/${DRY_KIND}_${SLURM_JOB_ID:-x}
mkdir -p $OUT
cd $REPRO_CODE/tgvh
RC=0
if [ "$DRY_KIND" = B ]; then
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY -B tgvh_run.py run --run TH3 --out $OUT || RC=1
  XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -B tgvh_run.py probe --run TH2 --out $OUT --warm 3 --steps 20 || RC=1
else
  XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -B tgvh_run.py probe --run TH1 --out $OUT --warm 3 --steps 20 || RC=1
fi
echo "== tgvh_dry END $(date) rc $RC"
exit $RC

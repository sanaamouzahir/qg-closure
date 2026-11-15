#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J repro_dry
#SBATCH --open-mode=append
# GPU dry run (spec 1.6). DRY_KIND=B: on job B's hardware (1 L40S): the full 64^3 runs TP10 (TGV) and KS5 (KH), each
#   alone, fraction 0.9, then 128^3 probes (TP9, KS4, TP5, 20 steps + every product, no preallocation) for the packing.
# DRY_KIND=A: on job A's GPU type (H200): 256^3 probes TP1 (TGV, viscous + heat flux) and KS2 (KH, Euler), 20 steps +
#   every product, no preallocation (measured peak_bytes_in_use, spec 1.4), one at a time.
# Resources on the sbatch line (job B: -p mit_normal_gpu --gres=gpu:l40s:1 -c 16 --mem=128G; job A: -p mit_preemptable
#   --gres=gpu:h200:1 -c 8 --mem=96G).  Output: $SCR/dry/<kind>_<job>/
echo "== repro_dry START $(date) $(hostname) job ${SLURM_JOB_ID:-none} kind ${DRY_KIND:-unset}"
set -u
. $REPRO_CODE/repro_env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
OUT=$SCR/dry/${DRY_KIND}_${SLURM_JOB_ID:-x}
mkdir -p $OUT
cd $REPRO_CODE
RC=0
if [ "$DRY_KIND" = B ]; then
  for r in TP10 KS5; do
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY -B repro_run.py run --run $r --out $OUT || RC=1
  done
  for r in TP9 KS4 TP5; do
    XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -B repro_run.py probe --run $r --out $OUT --steps 20 || RC=1
  done
else
  for r in TP1 KS2; do
    XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -B repro_run.py probe --run $r --out $OUT --steps 20 || RC=1
  done
fi
echo "== repro_dry END $(date) rc $RC"
exit $RC

#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=01:15:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J hl_dry
#SBATCH --open-mode=append
# ONE short GPU dry job (spec 1.4 "64^3 dry run first"; main: one job): on one H200, each process alone, no
# preallocation (measured peak_bytes_in_use):
#   64^3: HT3 to t* = 0.5 and HK3 to t = 0.2 through the full run path (--t-stop: checkpoint, exit 98);
#   probes (3 warm-up steps discarded, 10 timed, every product once): HT2, HK2 (128^3), HT1, HK1 (256^3).
echo "== hl_dry START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
set -u
. $REPRO_CODE/repro_env.sh
. $REPRO_CODE/hermes_long/hl_env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
OUT=$SCR_HL/dry_${SLURM_JOB_ID:-x}
mkdir -p $OUT
cd $REPRO_CODE/hermes_long
RC=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY -B hl_run.py run --run HT3 --out $OUT --t-stop 0.2273642044169934; r=$?; [ $r = 98 ] || RC=1
$PY -B hl_run.py run --run HK3 --out $OUT --t-stop 0.2; r=$?; [ $r = 98 ] || RC=1
for r in HT2 HK2 HT1 HK1; do $PY -B hl_run.py probe --run $r --out $OUT --warm 3 --steps 10 || RC=1; done
echo "== hl_dry END $(date) rc $RC"
exit $RC

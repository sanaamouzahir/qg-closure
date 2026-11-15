#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J repro_smoke
#SBATCH --open-mode=append
# CPU smoke (no GPU): numpy unit tests + end-to-end JAX-Fluids tests of the driver at 32^3 on CPU (real modules).
#   sbatch -D $SCR/smoke -o $SCR/logs/%x.%j.log --export=ALL,REPRO_CODE=<deploy dir> repro_smoke.slurm
echo "== repro_smoke START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
set -u
. $REPRO_CODE/repro_env.sh
cd $REPRO_CODE
REPRO_MAIN_EXPERIMENTS=$MAIN/experiments $PY -B test_repro_np.py; R1=$?
JAX_PLATFORMS=cpu $PY -B test_repro_jxf.py $SCR/smoke/out_${SLURM_JOB_ID:-x}; R2=$?
echo "== repro_smoke END $(date) np rc $R1 jxf rc $R2"
[ $R1 = 0 ] && [ $R2 = 0 ] || exit 1

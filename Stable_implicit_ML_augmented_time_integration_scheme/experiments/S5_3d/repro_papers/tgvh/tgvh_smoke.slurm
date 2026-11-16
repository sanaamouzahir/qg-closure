#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J tgvh_smoke
#SBATCH --open-mode=append
# CPU smoke of the high-Re TGV additions: numpy tests + real JAX-Fluids at 32^3 on CPU (incl. bit-for-bit resume),
# plus the 15 Nov numpy tests (unchanged code paths still pass).
#   sbatch -D $SCR/smoke -o $SCR/logs/%x.%j.log --export=ALL,REPRO_CODE=<deploy dir> tgvh/tgvh_smoke.slurm
echo "== tgvh_smoke START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
set -u
. $REPRO_CODE/repro_env.sh
cd $REPRO_CODE
REPRO_MAIN_EXPERIMENTS=$MAIN/experiments $PY -B test_repro_np.py > /dev/null; R0=$?
cd $REPRO_CODE/tgvh
$PY -B test_tgvh_np.py; R1=$?
JAX_PLATFORMS=cpu $PY -B test_tgvh_jxf.py $SCR/smoke/tgvh_${SLURM_JOB_ID:-x}; R2=$?
echo "== tgvh_smoke END $(date) repro_np rc $R0 tgvh_np rc $R1 tgvh_jxf rc $R2"
[ $R0 = 0 ] && [ $R1 = 0 ] && [ $R2 = 0 ] || exit 1

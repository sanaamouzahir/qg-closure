#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -J hl_smoke
#SBATCH --open-mode=append
# CPU smoke of HERMES-long: numpy tests + the real truth code (grid_study ARK3, sfc, recorders) on CPU at 32^3 with
# the end times shortened (bit-for-bit resume, rule-1 sha check against the truth's run_info).
echo "== hl_smoke START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
set -u
. $REPRO_CODE/repro_env.sh
. $REPRO_CODE/hermes_long/hl_env.sh
cd $REPRO_CODE/hermes_long
$PY -B test_hl_np.py; R1=$?
JAX_PLATFORMS=cpu HL_TGV_TSTAR_END=0.05 HL_KH_T_END=0.05 $PY -B test_hl_jxf.py $SCR_HL/smoke_${SLURM_JOB_ID:-x}; R2=$?
echo "== hl_smoke END $(date) np rc $R1 jxf rc $R2"
[ $R1 = 0 ] && [ $R2 = 0 ] || exit 1

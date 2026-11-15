#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J il3_stopcert
#SBATCH --open-mode=append
# ROUND 3 (15 Nov) DIAGNOSTIC: does the stop test certify the error after a net pass?  Per-pass records with u* (lad.py's
# table-B machinery via lad_pp.py) at the goal rungs x1/2 and x1/4 of both flows, HERM vs HERMES (the accuracy champion
# ctrl2, stamped 5772ef75), 3 steps each (early / mid / late window).  Scheme, dt, tolerances, gate, caps UNCHANGED.
# Tasks of $RUN/pp_tasks.txt ("case N step arm"), IL2_PP_NPROC at a time, each skipped when its CSV exists; then summarize.
set -u
echo "== il3pp START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${IL2_ROOT:?}" "${RUN:?}" "${S5_CODE_ROOT:?}" "${PP_NET:?}" "${PP_NET_SHA:?}"
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
[ "$(sha256sum $PP_NET/weights.pkl | cut -c1-64)" = "$PP_NET_SHA" ] || { echo "== STOP: net sha"; exit 2; }
echo "== tasks (sha $(sha256sum $RUN/pp_tasks.txt | cut -c1-16)):"; cat $RUN/pp_tasks.txt
. $R2/il2_env.sh
export IL_FAULT_LOG=$RUN/log/faulthandler IL_DATA_ROOT=$RUN
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | grep -q L40S || { echo "== STOP: no L40S"; exit 3; }
cd $S5_CODE_ROOT
mkdir -p $RUN/log $RUN/perpass
CH=""
trap 'echo "== USR1 $(date): requeue"; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
one() {  # case N step arm
  f=$RUN/perpass/${1}_${4}_N${2}_step$(printf %03d $3).csv
  [ -f $f ] && return 0
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${IL2_PP_MF:-0.14} \
    $PY -B $R2/lad_pp.py run --out $RUN --case $1 --N $2 --step $3 --arm $4 --net $PP_NET --net-sha $PP_NET_SHA \
    > $RUN/log/pp_${1}_${4}_N${2}_s$3.log 2>&1
  echo "== task $* rc $? $(date +%T)"
}
export -f one; export RUN PY R2 PP_NET PP_NET_SHA
grep -v '^#' $RUN/pp_tasks.txt | xargs -P ${IL2_PP_NPROC:-6} -L 1 bash -c 'one "$@"' _ &
CH=$!; wait $CH; CH=""
$PY -B $R2/lad_pp.py summarize --out $RUN; echo "== summarize rc $?"
n=$(ls $RUN/perpass/*_N*_step*.csv 2>/dev/null | wc -l); t=$(grep -vc '^#' $RUN/pp_tasks.txt)
echo "== il3pp END $(date): $n of $t task CSVs"
[ "$n" = "$t" ]

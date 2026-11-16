#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -J wp16_res
# wp_resume.slurm -- resume ONE comparator task of the work-precision job in its own run folder (RUN = the main job's
# run_1): wp_cmp.py run --task $TASK, resumable per N (rows already written are skipped).  Why: in job 29362856 the
# process of task ark4_warm_KHr_64 died by SIGSEGV (rc -11) inside its N 164 run after N 20..142 were written; the
# scheduler does not retry a signal-killed task in the same pass.  Env: RUN, S5_CODE_ROOT (the main job's tree), TASK.
set -u
echo "== wp16_res START task ${TASK:-?} $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${TASK:?}"
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
( cd $S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16 && sha256sum -c --quiet $RUN/CODE_SHA256.txt ) || { echo "== STOP: code sha"; exit 2; }
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
mkdir -p $RUN/log
. $R2/il2_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.085 JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache IL_FAULT_LOG=$RUN/log/faulthandler RCS_NO_POOL=1
unset FOC_LASTFIELD LTJ_DUMP LTJ_MON
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
cd $S5_CODE_ROOT
echo "== resume $TASK $(date)" >> $RUN/log/$TASK.log
$PY -B $W/wp_cmp.py run --plan $W/plan.json --task $TASK --out $RUN >> $RUN/log/$TASK.log 2>&1
rc=$?; echo "$rc $(date +%F\ %T) resume_job_${SLURM_JOB_ID:-x}" >> $RUN/done/$TASK.rc_resume; echo "== resume rc $rc"
echo "== wp16_res END $(date)"

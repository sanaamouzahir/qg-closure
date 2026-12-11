#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J rho_pres
# sp_rho_present.slurm -- D_window of the present 2-D / 3-D cases never measured at their record-window start (TG2 0.252, TGV
# 0.05 = TGVL_64, TGV 0.1): sp_rho_present.py (sp_tg_run, law orig, 1 step; rho by power iteration in the run's meta),
# (first run on CPU; now 1 GPU, see below).  The env block = s2_job.slurm's.
# Env: RUN (new folder under the scratch root), S5_CODE_ROOT, S2_TREE.
# 32532583 (CPU) failed: TGVL_64 runs through the E31 context, which asserts a GPU -> GPU job (1 GPU); RHO_LABELS = rerun subset.
# TIME (CPU, superseded): CPU jit of the lock6 step + <= 3000 power iterations of a 64^3 jvp per label, 3 labels sequential: ~45 min, 1 h 30 asked.
set -u
echo "== rho_present START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${S2_TREE:?}"
H=$S5_CODE_ROOT/experiments/S5_3d/herm_step_probe_20261208
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
SCR=/orcd/scratch/orcd/010/sanaamz
case "$RUN" in "$SCR"/?*) ;; *) echo "== STOP: RUN not under $SCR"; exit 2 ;; esac
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S2_TREE" ] || { echo "== STOP: tree != S2_TREE"; exit 2; }
mkdir -p $RUN/log
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset IL_FAULT_LOG IL_FAULT_EVERY
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export LK_TREE=$S2_TREE
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
cd $S5_CODE_ROOT
$PY -B $H/sp_rho_present.py --out $RUN --code-root $S5_CODE_ROOT ${RHO_LABELS:+--labels $RHO_LABELS} >> $RUN/log/rho_present.log 2>&1; rc=$?
tail -4 $RUN/log/rho_present.log
echo "== rho_present END $(date): rc $rc ($RUN/rho_present_2d3d.json)"
exit $rc

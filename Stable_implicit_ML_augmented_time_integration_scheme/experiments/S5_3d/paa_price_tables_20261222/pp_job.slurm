#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:45:00
#SBATCH --open-mode=append
# pp_job.slurm -- the V2 price tables of the 7 Lecoanet 2-D comparator cases (pp_table.py), ONE process ALONE on one
# L40S, one case at a time (each finished table is skipped on a rerun), then the CPU check (every HERM run and every
# finished ARK run of each case priced on its table: no missing key or fit).  Self-contained: no afterok, no requeue.
# Writes ONLY into $OUT.  Header / env / GPU smoke = lk_ark_tables.slurm's and pa_vtable.slurm's.
# Env (sbatch --export, no commas): OUT (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), PP_TREE (its commit).
set -u
echo "== pp_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${PP_TREE:?}"
SRC=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
K=$S5_CODE_ROOT/experiments/S5_3d/paa_price_tables_20261222
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$OUT" in /orcd/pool*) echo "== STOP: OUT on the pool"; exit 2 ;; esac
case "$OUT" in $SRC/campaign_*|$SRC/paa_job2_run_*) echo "== STOP: OUT inside a RUN"; exit 2 ;; esac
mkdir -p $OUT/log $OUT/checks
# ---- gate 1: the tree (commit stamp)
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PP_TREE" ] || { echo "== STOP: tree != PP_TREE"; exit 2; }
echo "== tree $PP_TREE; driver $(sha256sum $K/pp_table.py | cut -c1-16) job ${SLURM_JOB_ID:-x} $(date -u +%FT%TZ)" | tee -a $OUT/log/provenance.txt
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE PAB_CUT PAA_JOB PA_TIGHTEN
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export S5_CODE_ROOT PAA_SRC_ROOT=$SRC
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
# ---- gate 2: the card (L40S, nothing else on it, GPU smoke)
nvidia-smi --query-gpu=name,uuid,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt
cd $K
$PY -B pp_table.py alone --out $OUT || { echo "== STOP: another process on the card at start"; exit 6; }
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> $OUT/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
# ---- plan (CPU, json only)
JAX_PLATFORMS=cpu $PY -B pp_table.py plan --out $OUT --src-root $SRC > $OUT/log/plan.log 2>&1 || stop "plan refused ($OUT/plan.json)" 2
cat $OUT/log/plan.log
# ---- dry pass (one state, one rung, 2 tolerances) of the first case: the whole path before the long tables
$PY -B pp_table.py table --case C4 --out $OUT --dry > $OUT/log/dry_C4.log 2>&1 || stop "dry pass ($OUT/log/dry_C4.log)" 4
echo "== dry OK $(date)"
# ---- the tables (GPU, alone, one case per process, in sequence)
for C in C4 C5 C2 C3 V1 C1 C0; do
  $PY -B pp_table.py alone --out $OUT >> $OUT/log/table_$C.log 2>&1 || stop "card not empty before $C" 6
  $PY -B pp_table.py table --case $C --out $OUT >> $OUT/log/table_$C.log 2>&1; rc=$?
  echo "== table $C rc $rc $(date)"
  [ $rc = 0 ] || stop "table $C rc $rc ($OUT/log/table_$C.log)" 4
done
# ---- check (CPU): tables complete / finite / alone / L40S; every HERM run and finished ARK run priced
JAX_PLATFORMS=cpu $PY -B pp_table.py check --out $OUT > $OUT/log/check.log 2>&1; rc2=$?
cat $OUT/log/check.log
kill $MONP 2>/dev/null
( cd $OUT && sha256sum plan.json tables/*.json checks/check.json > TABLES_SHA256.txt )
[ $rc2 = 0 ] || { echo "== pp_job FAILED: check rc $rc2 ($OUT/checks/check.json)"; exit 4; }
echo "== pp_job END OK $(date): $OUT/tables, $OUT/checks/check.json, $OUT/TABLES_SHA256.txt"

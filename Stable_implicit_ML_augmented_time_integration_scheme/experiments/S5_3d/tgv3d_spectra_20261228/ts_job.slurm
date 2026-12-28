#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --open-mode=append
# ts_job.slurm -- the 3-D spectral diagnostic of the Part I theory checks spec (28 Dec 2026, Part B): ONE GPU job, the 7
# TGV conduction cases at 64^3 (kappa0 0.1 0.2 0.252 0.317 0.4 0.8 + TGC_64) x 2 states, each case one child process
# (ts_case.py), all 7 at once on the one L40S, then tgv3d_spectra.csv.  No time stepping, nothing written outside OUT;
# every input (case records, reference records, start / end states, HERM run summaries) is READ ONLY.
# Time: per case ~5-8 min imports + compiles + reference sha checks, ~1-3 min of operator work per state (<= 5000 L
#   applies 0.54 ms, <= 1500 (J v + L v) 9.7 ms, 60 Arnoldi steps; L40S alone), 7 processes sharing the card ~ 20 min
#   -> 0.33 GPU-hour (spec B4 cap 0.5).  --time = 20 min x 1.5 = 30 min.  No requeue, no afterok.
# Env block = hl10_gpu.slurm (the sweep's HERM job) line for line: il2_env.sh (S5_EXPERIMENTS / INTEGRATORS_EXPERIMENTS
#   = the ladder's experiments overlay the HERM runs used), then the per-case roots in the child (ts_case.case_env).
# Env (sbatch --export=ALL, no commas): OUT (NEW folder), S5_CODE_ROOT (this deployed tree), TS_TREE (its commit).
set -u
echo "== ts_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${TS_TREE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/tgv3d_spectra_20261228
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$OUT" in /orcd/pool*) echo "== STOP: OUT on the pool"; exit 2 ;; esac
case "$OUT" in /orcd/scratch/orcd/010/sanaamz/tgv3d_spectra_20261228/*) ;; *) echo "== STOP: OUT not under tgv3d_spectra_20261228"; exit 2 ;; esac
[ -e $OUT/cases ] && { echo "== STOP: $OUT/cases exists (new folder required)"; exit 2; }
mkdir -p $OUT/log
# ---- gate 1: the tree, the locked code (the three HERM run sets' own code sha lists), this folder's code
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $TS_TREE" ] || { echo "== STOP: tree != TS_TREE"; exit 2; }
for L in sweep10 campaign7 item7_r2; do
  ( cd $S5_CODE_ROOT && sha256sum -c --quiet $K/locked_code_sha256_$L.txt ) > $OUT/log/locked_code_$L.log 2>&1 \
      || { echo "== STOP: deployed code != the HERM lock ($L)"; cat $OUT/log/locked_code_$L.log; exit 2; }
done
echo "locked code identical to sweep10 / campaign7 / item7_r2 lists" | tee -a $OUT/log/provenance.txt
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/ts_code_files.txt) ) > $OUT/CODE_SHA256_ts.txt || { echo "== STOP: code list"; exit 2; }
echo "ts tree $TS_TREE job ${SLURM_JOB_ID:-x} $(date -u +%FT%TZ)" | tee -a $OUT/log/provenance.txt
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 $PY -B test_ts.py pure job ) > $OUT/log/unit_tests.log 2>&1 \
    || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests.log; exit 2; }
tail -1 $OUT/log/unit_tests.log
# >>> env block: hl10_gpu.slurm, line for line
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT G10P_SRC_OUT G10P_SRC_WORK
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
# <<< env block
export TS_TREE
echo "S5_EXPERIMENTS=$S5_EXPERIMENTS INTEGRATORS_EXPERIMENTS=$INTEGRATORS_EXPERIMENTS" | tee -a $OUT/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
# ---- gate 2: the card
nvidia-smi --query-gpu=name,uuid,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
cd $S5_CODE_ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.12
$PY -B $K/ts_job.py all --out $OUT --parallel 7 >> $OUT/log/ts_job.log 2>&1
rc=$?
kill $MONP 2>/dev/null
tail -30 $OUT/log/ts_job.log
( cd $OUT && sha256sum tgv3d_spectra.csv checks.json cases/*.json CODE_SHA256_ts.txt log/*.log > OUT_SHA256.txt 2>/dev/null )
echo "== ts_job END rc $rc $(date) ($OUT/tgv3d_spectra.csv)"
exit $rc

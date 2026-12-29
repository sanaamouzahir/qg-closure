#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# s8_arms_job.slurm -- Section 8 d = 2 HERM(3,1) ARMS beside Stage 3 (s8_arms.py header): set-up cache (a), full-step
# tolerance 3e-9 / 3e-8 / 3e-7 (b), budget B 40 / 80 on the 4 budget-rejection rows (c), declared bundle a + b.  ONE job,
# both parts: prices ALONE on the L40S once per part (with the cache keys for L_lambda0 + L_mu), then ONE pool of every
# arm's HERM tasks (12 children, as Stage 3), then s8_st3_post per arm OUT + OUTB/report/arms_runs.csv.  References are
# COPIED from the Stage 3 OUTs (S8_REF_FROM_L0, S8_REF_FROM_L0mu), never recomputed.  Requeue / segments as Stage 3.
# Env (sbatch --export=ALL): OUTB, S5_CODE_ROOT, S8_TREE, S8_COEF_SRC, S8_COEF_SHA256, S8_REF_FROM_L0, S8_REF_FROM_L0mu.
set -u
echo "== s8_arms START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUTB:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}" "${S8_COEF_SRC:?}" "${S8_COEF_SHA256:?}" "${S8_REF_FROM_L0:?}" "${S8_REF_FROM_L0mu:?}"
OUT=$OUTB
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/done $OUT/checks
if [ ! -f $OUT/TREE_s8arms.txt ]; then
  echo "$S8_TREE" > $OUT/TREE_s8arms.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_arms_code_files.txt) ) > $OUT/CODE_SHA256_s8arms.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$S8_TREE" = "$(cat $OUT/TREE_s8arms.txt)" ] || { echo "== STOP: tree $S8_TREE != TREE_s8arms.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_s8arms.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_s8_stage3.py && $PY -B $K/test_s8_arms.py ) \
    > $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log; exit 2; }
tail -1 $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log
# >>> env block: s8_stage2_job.slurm's (il2_env.sh: S5_SOLVE_TOL 1e-12, deterministic XLA ops; x64)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_TEST_MAXSTEPS S8_SERIAL S8_TEST_NO_REFS S8_TEST_ONLY
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
echo "s8arms tree $S8_TREE job ${SLURM_JOB_ID:-x} S5_SOLVE_TOL=$S5_SOLVE_TOL $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAD/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
cd $S5_CODE_ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
ENDT=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %e 2>/dev/null); ENDS=$(date -d "$ENDT" +%s 2>/dev/null) && export S8_DEADLINE=$((ENDS - 900))
echo "deadline ${S8_DEADLINE:-unset} (job end $ENDT)" >> $OUT/log/provenance.txt
$PY -B $K/s8_arms.py stage --outb $OUTB --coef $S8_COEF_SRC >> $OUT/log/s8_arms.log 2>&1 || { echo "== STOP: stage"; tail -5 $OUT/log/s8_arms.log; kill $MONP; exit 2; }
NEND0=$(find $OUTB/*/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
$PY -B $K/s8_arms.py pool --outb $OUTB >> $OUT/log/s8_arms.log 2>&1
rc=$?
NEND1=$(find $OUTB/*/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
echo "segment ${SLURM_RESTART_COUNT:-0}: pool rc $rc, end.json $NEND0 -> $NEND1" | tee -a $OUT/log/provenance.txt
kill $MONP 2>/dev/null
tail -12 $OUT/log/s8_arms.log
du -sh --exclude=jax_cache $OUT 2>/dev/null | tee $OUT/log/disk_${SLURM_JOB_ID:-x}.txt
( cd $OUT && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUT/OUT_SHA256_${SLURM_JOB_ID:-x}.txt 2>/dev/null
if [ "$rc" = 4 ] && [ "$NEND1" -gt "$NEND0" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${S8_MAXSEG:-6}" ]; then
  echo "== segment ${SLURM_RESTART_COUNT:-0} done, tasks left: requeue"
  scontrol requeue "${SLURM_JOB_ID:-x}" || echo "== requeue refused"
  exit 0
fi
[ "$rc" = 4 ] && echo "== STOP: tasks left but no progress this segment or segment cap reached (resubmit with --resume after a look)"
echo "== s8_arms END rc $rc $(date) ($OUTB/report/arms_runs.csv; per arm OUTB/<arm>_<part>/report)"
exit $rc

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=04:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
# s8_lref_phaseC_job.slurm -- SPEC_partI_Lref_acoustics_20261228 Phase C = the Stage 3 job run through s8_lref_phaseC.py (L_ref S8_LREF for every method; f-paired prices S8_PRICE_FPAIR=1); (d = 2 production) on ORCD, ONE job per linear part
# (S8_PART = lambda0 | lambda0+mu): prices + t = 0 spectra ALONE on the card (c_k of this node), then the run pool
# (HERM(3,1) NEW, Adams-Pade 5 (i), SBDF4, SBDF5, ARK4 on D = 2, 10, 50, every kept rung; RK3 references), then the
# tables (s8_st3_post part).  s8_stage3.py header.  --time: the default here is overridden by submit_s8_stage3.sh per part (estimate x 1.5).
# SEGMENTS: mit_normal_gpu max is 6:00.  S8_DEADLINE = job end - 15 min: no task starts unless its estimate x 1.5 fits,
# children stop cleanly (no end.json: redone).  If tasks are left (pool rc 4), this segment finished >= 1 run and
# fewer than S8_MAXSEG (6) segments ran, the job requeues ITSELF (scontrol requeue; no afterok chain) and resumes:
# every finished run (runs/<id>/end.json) and price / reference task is skipped.  No progress -> no requeue, STOP.
# Env (sbatch --export=ALL, no commas): OUT, S5_CODE_ROOT (this deployed tree), S8_TREE (its commit), S8_PART,
# S8_COEF_SRC (Stage 2 report/coefficients.json), S8_COEF_SHA256.
set -u
echo "== s8_lref phaseC START $(date) $(hostname) job ${SLURM_JOB_ID:-none} part ${S8_PART:-unset}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}" "${S8_PART:?}" "${S8_LREF:?}" "${S8_COEF_SRC:?}" "${S8_COEF_SHA256:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/done $OUT/checks
if [ ! -f $OUT/TREE_lrefC.txt ]; then
  echo "$S8_TREE" > $OUT/TREE_lrefC.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_lref_code_files.txt) ) > $OUT/CODE_SHA256_lrefC.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$S8_TREE" = "$(cat $OUT/TREE_lrefC.txt)" ] || { echo "== STOP: tree $S8_TREE != TREE_lrefC.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_lrefC.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_s8_stage3.py ) \
    > $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log; exit 2; }
tail -1 $OUT/log/unit_tests_${SLURM_JOB_ID:-x}.log
# >>> env block: s8_stage2_job.slurm's (il2_env.sh: S5_SOLVE_TOL 1e-12, deterministic XLA ops; x64)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_TEST_MAXSTEPS S8_SERIAL
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export S8_PRICE_FPAIR=1 JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
echo "s8st3 tree $S8_TREE job ${SLURM_JOB_ID:-x} part $S8_PART S5_SOLVE_TOL=$S5_SOLVE_TOL $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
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
$PY -B $K/s8_lref_phaseC.py stage --out $OUT --coef $S8_COEF_SRC >> $OUT/log/s8_stage3.log 2>&1 || { echo "== STOP: stage"; tail -5 $OUT/log/s8_stage3.log; kill $MONP; exit 2; }
NEND0=$(find $OUT/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
$PY -B $K/s8_lref_phaseC.py pool --out $OUT >> $OUT/log/s8_stage3.log 2>&1
rc=$?
NEND1=$(find $OUT/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
echo "segment ${SLURM_RESTART_COUNT:-0}: pool rc $rc, end.json $NEND0 -> $NEND1" | tee -a $OUT/log/provenance.txt
kill $MONP 2>/dev/null
tail -12 $OUT/log/s8_stage3.log
du -sh --exclude=jax_cache $OUT 2>/dev/null | tee $OUT/log/disk_${SLURM_JOB_ID:-x}.txt
( cd $OUT && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUT/OUT_SHA256_${SLURM_JOB_ID:-x}.txt 2>/dev/null
if [ "$rc" = 4 ] && [ "$NEND1" -gt "$NEND0" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${S8_MAXSEG:-6}" ]; then
  echo "== segment ${SLURM_RESTART_COUNT:-0} done, tasks left: requeue"
  scontrol requeue "${SLURM_JOB_ID:-x}" || echo "== requeue refused"
  exit 0
fi
[ "$rc" = 4 ] && echo "== STOP: tasks left but no progress this segment or segment cap reached (resubmit with --resume after a look)"
echo "== s8_stage3 END rc $rc $(date) ($OUT/report/runs.csv, limits.csv, slopes.csv, matched.csv, checks.json)"
exit $rc

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
# s8_stage4_job.slurm -- Section 8 spec (28 Dec 2026) Stage 4 (d = 3, 64^3) on ORCD.  s8_stage4.py header.
# ONE job runs BOTH linear parts (two OUT folders, OUTB/run_L0 and OUTB/run_L0mu): first the price tasks of both parts,
# one at a time, ALONE on the card (c_k of this node); then the two run pools side by side (S8_NPROC children each).
# S8_MODE = pace: every run stops after S8_PACE_STEPS steps, children one at a time (S8_SERIAL=1: card time ALONE), only
#   the (D, rung) pairs of S8_PACE_RUNGS; sizes the production (STAGE4_REPORT.md).  No requeue in pace mode.
# S8_MODE = prod: S8_TASKSET = short (mit_normal_gpu, 6:00 max: segments + self-requeue while each segment finishes a
#   run, at most S8_MAXSEG) | long (mit_preemptable: the D = 0.01 HERM / Enright tasks; a preempted run restarts from
#   zero, every restart logged in OUTB/log/preempt_restarts.txt).  RESUME: finished runs (runs/<id>/end.json) skipped.
# Env (sbatch --export=ALL, no commas): OUTB, S5_CODE_ROOT, S8_TREE, S8_MODE, S8_TASKSET, S8_COEF_SRC, S8_COEF_SHA256,
#   S8_NPROC, S8_MEM_FRAC, [S8_PACE_STEPS, S8_PACE_RUNGS, S8_EST_JSON, S8_PARTS].
# S8_PARTS (29 Dec, additive): the linear parts this job runs, "lambda0 lambda0+mu" (default) or one of them; a part's
#   reference legs run in the job that runs that part's ladders of the same D (s8_stage4.py _taskset_only).
set -u
echo "== s8_stage4 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} mode ${S8_MODE:-unset} set ${S8_TASKSET:-all} restart ${SLURM_RESTART_COUNT:-0}"
: "${OUTB:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}" "${S8_MODE:?}" "${S8_COEF_SRC:?}" "${S8_COEF_SHA256:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUTB/log
if [ ! -f $OUTB/TREE_s8st4.txt ]; then
  echo "$S8_TREE" > $OUTB/TREE_s8st4.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_stage4_code_files.txt) ) > $OUTB/CODE_SHA256_s8st4.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$S8_TREE" = "$(cat $OUTB/TREE_s8st4.txt)" ] || { echo "== STOP: tree $S8_TREE != TREE_s8st4.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUTB/CODE_SHA256_s8st4.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
[ "$(sha256sum $S8_COEF_SRC | cut -d' ' -f1)" = "$S8_COEF_SHA256" ] || { echo "== STOP: coefficients sha"; exit 2; }
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_s8_stage4.py ) \
    > $OUTB/log/unit_tests_${SLURM_JOB_ID:-x}.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUTB/log/unit_tests_${SLURM_JOB_ID:-x}.log; exit 2; }
tail -1 $OUTB/log/unit_tests_${SLURM_JOB_ID:-x}.log
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
  echo "restart ${SLURM_RESTART_COUNT} of job ${SLURM_JOB_ID:-x} at $(date -u +%FT%TZ) (set ${S8_TASKSET:-all}); runs without end.json restart from zero" >> $OUTB/log/preempt_restarts.txt
fi
# >>> env block: s8_stage3_job.slurm's
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUTB/il_data
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_TEST_MAXSTEPS S8_TEST_ONLY
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$OUTB/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
echo "s8st4 tree $S8_TREE job ${SLURM_JOB_ID:-x} mode $S8_MODE set ${S8_TASKSET:-all} $(date -u +%FT%TZ)" >> $OUTB/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUTB/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAD/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUTB/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
cd $S5_CODE_ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
ENDT=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %e 2>/dev/null); ENDS=$(date -d "$ENDT" +%s 2>/dev/null) && export S8_DEADLINE=$((ENDS - 900))
if [ "$S8_MODE" = pace ]; then
  export S8_SERIAL=1
  : "${S8_PACE_STEPS:?}" "${S8_PACE_RUNGS:?}"
else
  unset S8_PACE_STEPS S8_PACE_RUNGS S8_SERIAL
fi
PARTS=${S8_PARTS:-lambda0 lambda0+mu}
for P in $PARTS; do case "$P" in lambda0|lambda0+mu) ;; *) echo "== STOP: S8_PARTS $PARTS"; kill $MONP; exit 2 ;; esac; done
echo "parts: $PARTS" | tee -a $OUTB/log/provenance.txt
NEND0=$(find $OUTB/run_L0/runs $OUTB/run_L0mu/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
# 1. stage + prices, the job's parts, alone on the card
for P in $PARTS; do
  O=$OUTB/run_$( [ $P = lambda0 ] && echo L0 || echo L0mu ); mkdir -p $O/log
  S8_PART=$P $PY -B $K/s8_stage4.py stage --out $O --coef $S8_COEF_SRC >> $O/log/s8_stage4.log 2>&1 || { echo "== STOP: stage $P"; tail -5 $O/log/s8_stage4.log; kill $MONP; exit 2; }
  S8_PART=$P S8_TASKSET=price $PY -B $K/s8_stage4.py pool --out $O >> $O/log/s8_stage4.log 2>&1
done
# 2. the run pools of both parts side by side (pace: one after the other, one child at a time)
rcs=""
if [ "$S8_MODE" = pace ]; then
  for P in $PARTS; do
    O=$OUTB/run_$( [ $P = lambda0 ] && echo L0 || echo L0mu )
    S8_PART=$P $PY -B $K/s8_stage4.py pool --out $O >> $O/log/s8_stage4.log 2>&1; rcs="$rcs $?"
  done
else
  PIDS=""
  for P in $PARTS; do
    O=$OUTB/run_$( [ $P = lambda0 ] && echo L0 || echo L0mu )
    S8_PART=$P $PY -B $K/s8_stage4.py pool --out $O >> $O/log/s8_stage4.log 2>&1 &
    PIDS="$PIDS $!"
  done
  for q in $PIDS; do wait $q; rcs="$rcs $?"; done
fi
kill $MONP 2>/dev/null
NEND1=$(find $OUTB/run_L0/runs $OUTB/run_L0mu/runs -maxdepth 2 -name end.json 2>/dev/null | wc -l)
echo "segment ${SLURM_RESTART_COUNT:-0}: pool rc $rcs, end.json $NEND0 -> $NEND1" | tee -a $OUTB/log/provenance.txt
for O in $OUTB/run_L0 $OUTB/run_L0mu; do [ -f $O/log/s8_stage4.log ] && tail -3 $O/log/s8_stage4.log; done
du -sh --exclude=jax_cache $OUTB 2>/dev/null | tee $OUTB/log/disk_${SLURM_JOB_ID:-x}.txt
( cd $OUTB && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUTB/OUT_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt 2>/dev/null
left=0; for r in $rcs; do [ "$r" = 4 ] && left=1; done
if [ "$S8_MODE" = prod ] && [ "$left" = 1 ] && [ "$NEND1" -gt "$NEND0" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${S8_MAXSEG:-6}" ]; then
  echo "== segment ${SLURM_RESTART_COUNT:-0} done, runs left: requeue"
  scontrol requeue "${SLURM_JOB_ID:-x}" || echo "== requeue refused"
  exit 0
fi
[ "$left" = 1 ] && [ "$S8_MODE" = prod ] && echo "== STOP: runs left but no progress this segment or segment cap reached"
echo "== s8_stage4 END rc $rcs $(date)"
exit 0

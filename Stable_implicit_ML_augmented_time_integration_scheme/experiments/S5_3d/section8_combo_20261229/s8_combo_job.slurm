#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# s8_combo_job.slurm -- ONE job, one L40S, many parallel tasks (s8_combo.py; TASKLIST_FORMAT.md).  Per segment:
#  tree   ROOT/TREE_NEXT.txt (full sha, written by the submit script; main rewrites it ONLY after a guarded deploy + tree
#         check of a newer merged tree): the segment runs s5_trees/<sha8>, COMMIT.txt and the code list sha-checked.
#  lists  'lists': Phase B leftovers (70) + re-pricing (80) always; grid groups only those in ROOT/GRID_ON (main adds a
#         group after its code is merged, its tests pass on the merged tree and the tree is deployed).  Existing lists kept.
#  0      prices (start set) + alone tasks, ONE AT A TIME alone on the card (done ones skipped: valid across segments)
#  pool   WIDTH parallel tasks; then 'budget' (B = 40 / 80 reruns) and the pool again if it appended tasks
#  end    no task left AND no ROOT/EXPECT_MORE: the end price set, post (tables, Stage 4 report, prices, recost), END.
#         No task left but ROOT/EXPECT_MORE present (code still pending): post (interim tables), NO requeue (no idle
#         segment); main resubmits with --resume after the next deploy.  Tasks left: requeue ITSELF (scontrol requeue, no
#         afterok) only if this segment finished >= 1 task and fewer than S8_MAXSEG (8) segments ran; else STOP.
# Deadline S8_DEADLINE = job end - 15 min (no task starts unless 1.5 x 1.5 x its estimate fits; Stage 3 children stop
# themselves); kill time = end - 8 min.  Env (sbatch --export=ALL, no commas): ROOT, S8_TREE0 (the submitted sha).
set -u
echo "== s8_combo START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${ROOT:?}" "${S8_TREE0:?}"
S8_TREE=$(head -1 $ROOT/TREE_NEXT.txt 2>/dev/null | tr -d '[:space:]'); [ ${#S8_TREE} = 40 ] || S8_TREE=$S8_TREE0
S5_CODE_ROOT=$HOME/s5_trees/${S8_TREE:0:8}/Stable_implicit_ML_augmented_time_integration_scheme
export S8_TREE S5_CODE_ROOT
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
KC=$S5_CODE_ROOT/experiments/S5_3d/section8_combo_20261229
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: s5_trees/${S8_TREE:0:8} is not commit $S8_TREE"; exit 2; }
mkdir -p $ROOT/log $ROOT/done $ROOT/tasks
CS=$ROOT/CODE_SHA256_combo_${S8_TREE:0:8}.txt
[ -f $CS ] || ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $KC/s8_combo_code_files.txt) ) > $CS || { echo "== STOP: code list"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $CS ) || { echo "== STOP: deployed code sha"; exit 2; }
echo "segment ${SLURM_RESTART_COUNT:-0} job ${SLURM_JOB_ID:-x} tree $S8_TREE $(date -u +%FT%TZ)" >> $ROOT/log/provenance.txt
# >>> env block: s8_lref_phaseB_job.slurm's (= s8_stage3_job.slurm's)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_TEST_MAXSTEPS S8_SERIAL S8_LREF
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
ST3=/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228/run_2_L0mu
S4=/orcd/scratch/orcd/010/sanaamz/section8_stage4_20261228
export S8_COEF=$ST3/inputs/coefficients_stage2.json S8_HERM_OPTS_JSON=$ST3/inputs/herm_scheme_options.json S8_REFDIR=$ST3/ref
export S8_COEF_SRC=/orcd/scratch/orcd/010/sanaamz/section8_stage2_20261228/run_1/report/coefficients.json
export S8_COEF_SHA256=4a379751f543f4af856be5526cbb2e3cef89d904deca92c8f8da2254ef8c5781
S3D=/orcd/scratch/orcd/010/sanaamz/section8_stage3_20261228
export S8_ST3_RUNS=$S3D/run_2_L0mu/report/runs.csv
export OUTB=$ROOT/phaseB OUTG=$ROOT/grid S8_COMBO=on S8_COMBO_DROP_D=0.01
export S8_COMBO_S4_OUTS="$S4/run_1_short_L0/run_L0;$S4/run_1_short_L0mu/run_L0mu"
export S8_COMBO_STAGE_CSV="3=$S3D/run_2_L0/report/runs.csv;3=$S3D/run_2_L0mu/report/runs.csv;4=$ROOT/stage4_report/combined/runs.csv"
for f in $S8_COEF $S8_HERM_OPTS_JSON $S8_COEF_SRC $S8_ST3_RUNS $S3D/run_2_L0/report/runs.csv $S8_REFDIR/D2_h2/state_tf.npy $S8_REFDIR/D10_h2/state_tf.npy $S8_REFDIR/D50_h2/state_tf.npy; do
  [ -f $f ] || { echo "== STOP: missing $f"; exit 2; }; done
[ "$(sha256sum $S8_COEF_SRC | cut -d' ' -f1)" = "$S8_COEF_SHA256" ] || { echo "== STOP: Stage 2 coefficients sha"; exit 2; }
[ -f $ROOT/log/inputs_sha256.txt ] || sha256sum $S8_COEF $S8_HERM_OPTS_JSON $S8_COEF_SRC $S8_REFDIR/D*_h*/state_tf.npy > $ROOT/log/inputs_sha256.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $ROOT/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAD/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
ENDT=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %e 2>/dev/null); ENDS=$(date -d "$ENDT" +%s 2>/dev/null) && export S8_DEADLINE=$((ENDS - 900)) S8_COMBO_KILL_AT=$((ENDS - 480))
echo "deadline ${S8_DEADLINE:-unset} (job end $ENDT)" >> $ROOT/log/provenance.txt
C="$PY -B $KC/s8_combo.py"
LOG=$ROOT/log/s8_combo.log
$C lists --root $ROOT >> $LOG 2>&1 || { echo "== STOP: lists"; tail -5 $LOG; exit 2; }
ndone() { $C count --root $ROOT 2>/dev/null || echo 0; }
N0=$(ndone)
$C price0 --root $ROOT --set start >> $LOG 2>&1; echo "price0 start rc $?"
$C pool --root $ROOT --width ${S8_COMBO_WIDTH:-12} >> $LOG 2>&1; rc=$?
if [ "$rc" = 0 ]; then
  $C budget --root $ROOT >> $LOG 2>&1
  $C pool --root $ROOT --width ${S8_COMBO_WIDTH:-12} >> $LOG 2>&1; rc=$?
fi
N1=$(ndone)
echo "segment ${SLURM_RESTART_COUNT:-0}: pool rc $rc, finished markers $N0 -> $N1" | tee -a $ROOT/log/provenance.txt
tail -6 $LOG
if [ "$rc" = 0 ]; then
  if [ -e $ROOT/EXPECT_MORE ]; then
    $C post --root $ROOT >> $LOG 2>&1
    echo "== all listed tasks done; EXPECT_MORE present: interim post, NO requeue (resubmit --resume after the next deploy)"
    date -u +%FT%TZ > $ROOT/WAITING_FOR_CODE
  else
    $C price0 --root $ROOT --set end >> $LOG 2>&1; prc=$?
    if [ "$prc" != 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${S8_MAXSEG:-8}" ]; then
      echo "== end price set not finished (rc $prc): requeue"; scontrol requeue "${SLURM_JOB_ID:-x}" || echo "== requeue refused"; exit 0
    fi
    $C post --root $ROOT >> $LOG 2>&1
    echo "== s8_combo COMPLETE"
  fi
fi
du -sh --exclude=jax_cache $ROOT 2>/dev/null | tee $ROOT/log/disk_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
if [ "$rc" = 4 ] && [ "$N1" -gt "$N0" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "${S8_MAXSEG:-8}" ]; then
  echo "== segment ${SLURM_RESTART_COUNT:-0} done, tasks left: requeue"
  scontrol requeue "${SLURM_JOB_ID:-x}" || echo "== requeue refused"
  exit 0
fi
[ "$rc" = 4 ] && echo "== STOP: tasks left but no progress this segment or segment cap reached (resubmit --resume after a look)"
echo "== s8_combo END rc $rc $(date)"
exit 0

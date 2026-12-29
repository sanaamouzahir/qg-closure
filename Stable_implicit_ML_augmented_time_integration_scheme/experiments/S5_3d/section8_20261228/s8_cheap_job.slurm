#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
# s8_cheap_job.slurm -- SPEC HERM_partI_cheaper_20261229 (HERM(4,4) / HERM(3,3) / HERM(7,1) on L_ref + comparators on L_ref)
# on ORCD.  ONE L40S: (1) T2 (exact) and the prices ALONE on the card (S8_PRICE_FPAIR=on: f-paired ratios,
# PRICE_SPREAD_DIAGNOSIS 5.2-5.4), (2) K4 case data (lambda0 by the Stage 2 rule, lambda_ref) and the K4 RK3 reference h, h/2,
# alone, (3) T3 for H1, H3, H4 alone, (4) the ladder pool in the spec 6 priority order, S8_PAR ladders at a time on the card
# (walls shared: work C = counts x the alone prices of (1), never a wall), finished rungs skipped (resume), (5) runs.csv,
# T5, sha list.  No requeue.  A ladder left unfinished at the time limit keeps its finished rungs (end.json per rung).
# Env (--export=ALL, no commas): OUT (new folder), S5_CODE_ROOT (deployed tree), S8_TREE (its commit), ST3 (Stage 3 OUT of the
# L_lambda0 + L_mu part: inputs/, ref/ -- read only), ST3_RUNS (Stage 3 runs.csv, read only; T5; "none" = T5 on the laptop).
set -u
echo "== s8_cheap START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}" "${ST3:?}" "${ST3_RUNS:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/tests
if [ ! -f $OUT/TREE_cheap.txt ]; then
  echo "$S8_TREE" > $OUT/TREE_cheap.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_cheap_code_files.txt) ) > $OUT/CODE_SHA256_cheap.txt || { echo "== STOP: code list"; exit 2; }
fi
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_cheap.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
# >>> env block: s8_lref_phaseB_job.slurm's (= s8_stage3_job.slurm's)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_TEST_MAXSTEPS S8_SERIAL S8_LREF
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
export S8_COEF=$ST3/inputs/coefficients_stage2.json S8_HERM_OPTS_JSON=$ST3/inputs/herm_scheme_options.json
export S8_REFDIR=$ST3/ref S8_CHEAP_PRICES=$OUT/prices S8_ST3_RUNS=$ST3_RUNS
export S8_CHEAP=on S8_PRICE_FPAIR=${S8_PRICE_FPAIR:-on} S8_CHEAP_MAX_RUN_S=${S8_CHEAP_MAX_RUN_S:-1200}
for f in $S8_COEF $S8_HERM_OPTS_JSON $S8_REFDIR/D2_h2/state_tf.npy $S8_REFDIR/D10_h2/state_tf.npy $S8_REFDIR/D50_h2/state_tf.npy; do
  [ -f $f ] || { echo "== STOP: missing $f"; exit 2; }; done
sha256sum $S8_COEF $S8_HERM_OPTS_JSON $S8_REFDIR/D*_h*/state_tf.npy > $OUT/log/inputs_sha256.txt
echo "cheap tree $S8_TREE job ${SLURM_JOB_ID:-x} ST3 $ST3 fpair $S8_PRICE_FPAIR $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAD/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
P="$PY -B $K/s8_cheap.py"
# (1) T2 + prices alone
$P t2 --out $OUT/tests > $OUT/log/T2.log 2>&1 || { echo "== STOP: T2 failed (spec: T2 must pass before any run)"; tail -3 $OUT/log/T2.log; exit 4; }
[ -f $OUT/prices/prices.json ] || $P price --case K2 --out $OUT > $OUT/log/prices.log 2>&1 || echo "price rc $?"
tail -1 $OUT/log/prices.log
# (2) K4 case data + reference, alone
[ -f $OUT/cases/K4.json ] || $P case --case K4 --out $OUT > $OUT/log/case_K4.log 2>&1 || echo "case K4 rc $?"
tail -1 $OUT/log/case_K4.log
for leg in h h2; do $P ref --case K4 --leg $leg --out $OUT >> $OUT/log/ref_K4.log 2>&1 || echo "ref K4 $leg rc $?"; done
tail -2 $OUT/log/ref_K4.log
# (3) T3 alone (H1, H3, H4)
for arm in H1 H3 H4; do
  [ -f $OUT/tests/T3_$arm/T3.json ] || $P t3 --arm $arm --out $OUT/tests/T3_$arm --root $OUT > $OUT/log/T3_$arm.log 2>&1 || echo "T3 $arm rc $?"
  tail -1 $OUT/log/T3_$arm.log
done
# (4) ladder pool (spec 6 order)
$P tasks > $OUT/tasks.txt
lad1() { set -- $1; n=$1; shift 1; [ -f $OUT/ladders/$n.json ] && return 0
         $P ladder "$@" --out $OUT > $OUT/log/ladder_$n.log 2>&1; echo "$n rc $? $(date +%T)"; }
export -f lad1; export P OUT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv,noheader >> $OUT/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
tr '\n' '\0' < $OUT/tasks.txt | xargs -0 -P ${S8_PAR:-4} -I{} bash -c 'lad1 "$@"' _ {}
kill $MONP 2>/dev/null
# (5) tables
$P collect --root $OUT/runs --csv $OUT/runs.csv > $OUT/log/collect.log 2>&1; tail -1 $OUT/log/collect.log
if [ -f "$S8_ST3_RUNS" ]; then $P t5 --csv $OUT/runs.csv --out $OUT/tests > $OUT/log/T5.log 2>&1; tail -20 $OUT/log/T5.log; else echo "T5: no Stage 3 runs.csv on ORCD (laptop post)"; fi
NT=$(wc -l < $OUT/tasks.txt); ND=$(ls $OUT/ladders 2>/dev/null | wc -l)
echo "ladders $NT, finished $ND" | tee -a $OUT/log/provenance.txt
du -sh --exclude=jax_cache $OUT 2>/dev/null | tee $OUT/log/disk_${SLURM_JOB_ID:-x}.txt
( cd $OUT && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUT/OUT_SHA256_${SLURM_JOB_ID:-x}.txt 2>/dev/null
echo "== s8_cheap END $(date)"

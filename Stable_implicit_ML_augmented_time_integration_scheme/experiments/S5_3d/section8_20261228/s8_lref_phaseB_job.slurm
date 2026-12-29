#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
# s8_lref_phaseB_job.slurm -- SPEC_partI_Lref_acoustics_20261228 Phase B (sets B1, B2, B3; HERM(3,1) only) on ORCD (spec
# rule 8: the laptop estimate is > 2 h).  ONE L40S: (1) prices of every arm ALONE on the card (s8_lref_phase.py price;
# R1 = the locked L_lambda0 + L_mu, R2, R3a, R3b), (2) case data (4.1) alone, (3) the run pool: S8_PAR runs at a time on
# the card (walls shared: the reported work C is counts x the alone prices of (1), never a wall), finished runs skipped,
# (4) runs.csv (s8_lref_collect.py).  No requeue: a run left unfinished at the time limit has no end.json (listed).
# Env (--export=ALL, no commas): OUT (new folder), S5_CODE_ROOT (deployed tree), S8_TREE (its commit), ST3 (Stage 3 OUT of
# the L_lambda0 + L_mu part: inputs/coefficients_stage2.json, inputs/herm_scheme_options.json, ref/ -- read only).
set -u
echo "== s8_lref phaseB START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}" "${ST3:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/prices $OUT/case
if [ ! -f $OUT/TREE_lref.txt ]; then
  echo "$S8_TREE" > $OUT/TREE_lref.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_lref_code_files.txt) ) > $OUT/CODE_SHA256_lref.txt || { echo "== STOP: code list"; exit 2; }
fi
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_lref.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
# >>> env block: s8_stage3_job.slurm's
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
export S8_REFDIR=$ST3/ref S8_PRICES_DIR=$OUT/prices S8_PRICE_FPAIR=1
for f in $S8_COEF $S8_HERM_OPTS_JSON $S8_REFDIR/D2_h2/state_tf.npy $S8_REFDIR/D10_h2/state_tf.npy $S8_REFDIR/D50_h2/state_tf.npy; do
  [ -f $f ] || { echo "== STOP: missing $f"; exit 2; }; done
sha256sum $S8_COEF $S8_HERM_OPTS_JSON $S8_REFDIR/D*_h*/state_tf.npy > $OUT/log/inputs_sha256.txt
echo "lref tree $S8_TREE job ${SLURM_JOB_ID:-x} ST3 $ST3 $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $PAD/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
P="$PY -B $K/s8_lref_phase.py"
# (0) A1 / A2 on this card (L_ref formed by the same code; the numbers go beside the laptop's)
[ -f $OUT/case/A12_D10_gpu.json ] || $PY -B $K/test_s8_lref_A12.py 10 $OUT/case/A12_D10_gpu.json > $OUT/log/A12.log 2>&1
tail -3 $OUT/log/A12.log
# (1) prices alone
for arm in R1 R2 R3a R3b; do
  [ -f $OUT/prices/prices_$arm.json ] || $P price --arm $arm --D 10 --out $OUT/prices >> $OUT/log/prices.log 2>&1 || echo "price $arm rc $?"
done
tail -4 $OUT/log/prices.log
# (2) case data alone
for D in 2 10 50 0.01; do for arm in R2 R3a R3b; do
  [ -f $OUT/case/${arm}_D$D/case.json ] || $P case --arm $arm --D $D --out $OUT/case/${arm}_D$D >> $OUT/log/case.log 2>&1 || echo "case $arm D$D rc $?"
done; done
for M in 0.05 0.1 0.2; do for arm in R3a R3b; do
  [ -f $OUT/case/${arm}_D2_M$M/case.json ] || $P case --arm $arm --D 2 --mach $M --out $OUT/case/${arm}_D2_M$M >> $OUT/log/case.log 2>&1 || echo "case $arm M$M rc $?"
done; done
# (3) pool
$P tasks > $OUT/tasks.txt
run1() { set -- $1; s=$1; n=$2; shift 2; [ -f $OUT/$s/$n/end.json ] && return 0
         $P run "$@" --out $OUT/$s/$n > $OUT/log/run_${s}_$n.log 2>&1; tail -1 $OUT/log/run_${s}_$n.log; }
export -f run1; export P OUT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_util_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 60; done ) &
MONP=$!
tr '\n' '\0' < $OUT/tasks.txt | xargs -0 -P ${S8_PAR:-4} -I{} bash -c 'run1 "$@"' _ {}
kill $MONP 2>/dev/null
# (4) tables
$PY -B $K/s8_lref_collect.py $OUT/runs.csv $OUT/B1 $OUT/B2 $OUT/B3 > $OUT/log/collect.log 2>&1; tail -1 $OUT/log/collect.log
NT=$(wc -l < $OUT/tasks.txt); ND=$(find $OUT/B1 $OUT/B2 $OUT/B3 -maxdepth 2 -name end.json 2>/dev/null | wc -l)
echo "tasks $NT, end.json $ND" | tee -a $OUT/log/provenance.txt
du -sh --exclude=jax_cache $OUT 2>/dev/null | tee $OUT/log/disk_${SLURM_JOB_ID:-x}.txt
( cd $OUT && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUT/OUT_SHA256_${SLURM_JOB_ID:-x}.txt 2>/dev/null
echo "== s8_lref phaseB END $(date)"

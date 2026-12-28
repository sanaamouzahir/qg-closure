#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
# s8_stage2_job.slurm -- Section 8 spec (28 Dec 2026) Stage 2 on ORCD, ONE job: the calibration at t = 0 (d = 2, d = 3; the
# coefficients of every level against Table 6(b); rungs per level under the 20-step rule; c_k of one shifted solve per
# linear part on the L40S) + the d = 2 pilot (HERM(3,1) NEW, piece exit ON, L_lambda0 + L_mu, D = 0.01, three steps, RK3
# reference h and h/2).  s8_stage2.py header.  No requeue (mit_normal_gpu is not preempted; a rerun resumes per task).
# Time: calibration 3 x 64^3 / 64^2 power + Arnoldi + solve costs ~15 min; pilot (parallel on the card): HERM 1893 / 2523 /
# 3590 steps at ~0.4-0.8 s/step (A family 64^3: 0.28-0.52 s/step alone; + the momentum solve, shared card) ~1.6 h, RK3
# h / h2 = 162k / 325k steps at ~10 ms ~1.5 h (parallel) -> estimate ~2.0 h x 1.5 = 3:00.  S8_DEADLINE = job end - 15 min:
# the children stop cleanly (status wall_limit) and the errors / records are still written.
# Env (sbatch --export=ALL, no commas): OUT (a NEW scratch folder), S5_CODE_ROOT (this deployed tree), S8_TREE (its commit).
set -u
echo "== s8_stage2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${S8_TREE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/section8_20261228
PAD=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $S8_TREE" ] || { echo "== STOP: tree != S8_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/done $OUT/checks
if [ ! -f $OUT/TREE_s8st2.txt ]; then
  echo "$S8_TREE" > $OUT/TREE_s8st2.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/s8_stage2_code_files.txt) ) > $OUT/CODE_SHA256_s8st2.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$S8_TREE" = "$(cat $OUT/TREE_s8st2.txt)" ] || { echo "== STOP: tree $S8_TREE != TREE_s8st2.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_s8st2.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_s8_stage2.py ) \
    > $OUT/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests.log; exit 2; }
tail -1 $OUT/log/unit_tests.log
# >>> env block: pa_job.slurm's (il2_env.sh: S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9, deterministic XLA ops; x64)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
unset PA_TEST_NSCALE PA_TEST_TEND PA_TEST_NO_OPTS PA_SMOKE_JOB PA_HERM_OPTS_SRC S8_TEST_NSCALE S8_TEST_TEND S8_TEST_MAXIT S8_SERIAL
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
unset IL_FAULT_LOG IL_FAULT_EVERY
# <<< env block
[ "${S5_SOLVE_TOL:-unset}" = "1e-12" ] || { echo "== STOP: S5_SOLVE_TOL=${S5_SOLVE_TOL:-unset} (want 1e-12)"; exit 2; }
echo "s8st2 tree $S8_TREE job ${SLURM_JOB_ID:-x} S5_SOLVE_TOL=$S5_SOLVE_TOL S5_PIECE_FLOOR=${S5_PIECE_FLOOR:-unset} $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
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
$PY -B $K/s8_stage2.py pool --out $OUT >> $OUT/log/s8_stage2.log 2>&1
rc=$?
kill $MONP 2>/dev/null
tail -12 $OUT/log/s8_stage2.log
du -sh --exclude=jax_cache $OUT 2>/dev/null | tee $OUT/log/disk.txt
( cd $OUT && find . -path ./jax_cache -prune -o -type f ! -name "*.npy" -print | sort | xargs sha256sum ) > $OUT/OUT_SHA256.txt 2>/dev/null
echo "== s8_stage2 END rc $rc $(date) ($OUT/report/coefficients.json, rungs.csv, pilot_verdict.json; calib/)"
exit $rc

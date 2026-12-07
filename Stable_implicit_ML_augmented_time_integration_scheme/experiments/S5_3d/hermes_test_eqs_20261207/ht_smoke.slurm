#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH -J ht_smoke
#SBATCH --open-mode=append
# ht_smoke.slurm -- HERMES-vs-HERM test job, SMOKE only (Sanaa 7 Dec 2026).  On the target card (L40S):
#  1. tree + code sha guard; the two stage-1c checkpoints copied from big1/train_1c_1 and sha256-checked (ht_n2.ARMS)
#  2. unit tests (test_ht_n2: in-solver fire == stage 1c's offline path on 2 real 3-D records, slab / 1-D layouts,
#     d_k = 0 => c = 0, wrong-file guard), real records copied from arm A / D1 (sha-checked by the test)
#  3. fire timing alone (both arms; 64^3, 64 x 128 x 5, 256 x 512 x 5) and per-case f timing -> price per fire in f
#  4. short runs, t 0 -> PA_TEST_TEND, three arms (HERM, N2C, N2W), exit rule ON, --check on every HERMES fire:
#     2-D slab: C0 rung 0 (Lecoanet drho 1, 256 x 512) and C3 rung 2 (R law, D 2);  3-D: A1 rung 0, A3 rung 1 (64^3)
#     (pa cases are used for the MECHANICS of the 2-D / 3-D layouts only; no number here is a test-case result)
#  5. disk (df / du), peak memory per child (pa's end.json), s/step (steps.jsonl walls)
# Env: RUN (NEW folder), S5_CODE_ROOT (deployed tree), HT_TREE (its commit), PA2D / PA3D (pa RUNs with scaled.json).
set -u
echo "== ht_smoke START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${HT_TREE:?}" "${PA2D:?}" "${PA3D:?}"
S=/orcd/scratch/orcd/010/sanaamz
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_test_eqs_20261207
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $HT_TREE" ] || { echo "== STOP: tree != HT_TREE"; exit 2; }
mkdir -p $RUN/log $RUN/ckpt $RUN/b1_inputs/armA/recs $RUN/b1_inputs/d1/recs $RUN/timing $RUN/done
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/ht_code_files.txt) ) > $RUN/CODE_SHA256_ht.txt || { echo "== STOP: code list"; exit 2; }
cp $S/big1/train_1c_1/train/LPC_s0/params_final.pkl $RUN/ckpt/LPC_s0_params_final.pkl
cp $S/big1/train_1c_1/train/LPW_s2/params_final.pkl $RUN/ckpt/LPW_s2_params_final.pkl
echo "c883e01a0a11d0e6b436a0ba351837ed62ccac7b27e9e16e9fa608e5e506b018  $RUN/ckpt/LPC_s0_params_final.pkl
5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b  $RUN/ckpt/LPW_s2_params_final.pkl" | sha256sum -c || { echo "== STOP: checkpoint sha"; exit 2; }
cp $S/v2_trainer/armA/data_r0/recs/TGVk0p2_64_N0123_s00010_k02.npz $RUN/b1_inputs/armA/recs/
cp $S/hermes_night_20261129/d1/run/data_d1/recs/TGVk0p4_64_N0123_s00005_k03.npz $RUN/b1_inputs/d1/recs/
# environment = pa_job.slurm's, line for line (job 32109816 died in 2 s: il2_env.sh needs IL2_ROOT set first)
export IL2_ROOT=$S/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset PA_TEST_NSCALE PA_TEST_NO_OPTS PA_HERM_OPTS_SRC LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD
unset LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset D1_TEST_N D1_TEST_TEND D1_TEST_DTOUT D1_TEST_TSNAP D1_TEST_TSTATE D1_TEST_NO_OPTS D1_HERM_OPTS_SRC
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
unset IL_FAULT_LOG IL_FAULT_EVERY
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu.txt
grep -q "L40S" $RUN/log/gpu.txt || { echo "== STOP: not an L40S"; exit 3; }
cd $S5_CODE_ROOT
echo "== unit tests $(date)"
env -i PATH=/usr/bin:/bin HOME=$HOME JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 HT_CKPT=$RUN/ckpt B1_INPUTS=$RUN/b1_inputs \
  $PY -B $K/test_ht_n2.py > $RUN/log/unit_tests.log 2>&1; rc=$?
tail -3 $RUN/log/unit_tests.log; [ $rc = 0 ] || { echo "== STOP: unit tests rc $rc"; exit 4; }
echo "== fire timing $(date)"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 $PY -B $K/ht_run.py time --ckpt-dir $RUN/ckpt --out $RUN/timing > $RUN/log/time.log 2>&1 || echo "== time rc $?"
for c in C0:$PA2D A1:$PA3D; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 $PY -B $K/ht_run.py ftime --ckpt-dir $RUN/ckpt --run ${c#*:} --case ${c%%:*} --out $RUN/timing >> $RUN/log/time.log 2>&1 || echo "== ftime ${c%%:*} rc $?"
done
tail -12 $RUN/log/time.log
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_util.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
echo "== short runs $(date)"
export PA_SMOKE_JOB=1
fail=0
# two waves (memory: fraction = 2 x measured peak + margin, pa's rule; sum <= 0.8 of the card): 2-D C 2.9 GB -> 0.13, 3-D A 1.5 GB -> 0.09
for wave in "C0:0:$PA2D:0.05:0.13 C3:2:$PA2D:0.05:0.13" "A1:0:$PA3D:0.1:0.09 A3:1:$PA3D:0.1:0.09"; do
PIDS=""
for spec in $wave; do
  IFS=: read cid rung src tend frac <<< "$spec"
  for arm in HERM N2C N2W; do
    O=$RUN/arm_$arm; mkdir -p $O/inputs
    cp -n $src/scaled.json $O/scaled_${cid}.json; $PY -c "import json,sys; a=json.load(open('$O/scaled_${cid}.json')); p='$O/scaled.json'; import os; b=json.load(open(p)) if os.path.exists(p) else {}; b['$cid']=a['$cid']; json.dump(b, open(p,'w'))"
    cp -n $src/inputs/herm_scheme_options.json $O/inputs/
    chk=""; [ $arm != HERM ] && chk="--check"
    PA_TEST_TEND=$tend XLA_PYTHON_CLIENT_MEM_FRACTION=$frac $PY -B $K/ht_run.py child --arm $arm --ckpt-dir $RUN/ckpt $chk \
      --out $O --task herm:$cid:$rung > $RUN/log/child_${arm}_${cid}_${rung}.log 2>&1 &
    PIDS="$PIDS $!"
  done
done
for p in $PIDS; do wait $p || fail=$((fail+1)); done
echo "== wave done $(date)"
done
kill $MONP 2>/dev/null
echo "== children done, failed $fail $(date)"
df -h $S | tail -1 | tee $RUN/log/disk.txt; du -sh $RUN >> $RUN/log/disk.txt
$PY -B $K/ht_smoke_report.py --run $RUN > $RUN/log/report.log 2>&1; rc=$?
tail -40 $RUN/log/report.log
echo "== ht_smoke END rc $rc $(date)"
exit $rc

#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --open-mode=append
# ts_smoke_cpu.slurm -- CPU smoke of the 3-D spectral diagnostic's PRODUCTION entry (ts_job.py -> ts_case.py) before the
# GPU job: the two wiring paths (TGVk0p1_64 = the sweep's cs_wire path, TGC_64 = hl_driver.wire_case), every gate
# (record shas, fingerprint PASS, smooth positivity, h, start / end files), then only the J v checks (--fd-only: no
# eigen-estimates).  JAX on CPU.  Same env block as ts_job.slurm.  Time: 2 processes x (imports + 64^3 CPU compiles of
# f / J v / the Hessian probe ~ 10 min + reference sha checks) ~ 30 min x 1.5 = 45 min.
# Env (sbatch --export=ALL, no commas): OUT (NEW folder), S5_CODE_ROOT, TS_TREE.
set -u
echo "== ts_smoke START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${TS_TREE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/tgv3d_spectra_20261228
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$OUT" in /orcd/scratch/orcd/010/sanaamz/tgv3d_spectra_20261228/*) ;; *) echo "== STOP: OUT not under tgv3d_spectra_20261228"; exit 2 ;; esac
[ -e $OUT/cases ] && { echo "== STOP: $OUT/cases exists"; exit 2; }
mkdir -p $OUT/log
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $TS_TREE" ] || { echo "== STOP: tree != TS_TREE"; exit 2; }
for L in sweep10 campaign7 item7_r2; do
  ( cd $S5_CODE_ROOT && sha256sum -c --quiet $K/locked_code_sha256_$L.txt ) > $OUT/log/locked_code_$L.log 2>&1 \
      || { echo "== STOP: deployed code != the HERM lock ($L)"; exit 2; }
done
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/ts_code_files.txt) ) > $OUT/CODE_SHA256_ts.txt || { echo "== STOP: code list"; exit 2; }
( cd $K && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 $PY -B test_ts.py pure job ) > $OUT/log/unit_tests.log 2>&1 \
    || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests.log; exit 2; }
tail -1 $OUT/log/unit_tests.log
# >>> env block: hl10_gpu.slurm, line for line (= ts_job.slurm)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT G10P_SRC_OUT G10P_SRC_WORK
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
# <<< env block
export TS_TREE JAX_PLATFORMS=cpu
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
cd $S5_CODE_ROOT
$PY -B $K/ts_job.py all --out $OUT --parallel 2 --cases TGVk0p1_64 TGC_64 --fd-only >> $OUT/log/ts_smoke.log 2>&1
cat $OUT/log/children_rc.json
for C in TGVk0p1_64 TGC_64; do echo "-- $C"; grep "ts_case" $OUT/log/$C.log | tail -6; done
python3 -c "import json,sys; r=json.load(open('$OUT/log/children_rc.json'))['rc']; sys.exit(0 if r and all(v==0 for v in r.values()) else 4)"
rc=$?
echo "== ts_smoke END rc $rc $(date)"
exit $rc

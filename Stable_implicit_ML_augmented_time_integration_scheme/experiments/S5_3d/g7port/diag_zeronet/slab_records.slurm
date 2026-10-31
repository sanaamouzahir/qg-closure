#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J slab_records_2P
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/diag_zeronet/out_slab/log/%x.%j.log
#SBATCH --open-mode=append
# Per-record anatomy of the Picard N_2 target on Job 2P's population (slab_records.py): every SLAB record of
# train / train_loop / val / val_loop plus the non-SLAB in-loop records (--control all, the comparison population of the
# scale-fix options).  CPU only, read-only on records, models and the zero-net csv of job 27392497; writes only under $OUT.
# Never touches a running job's tree.
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/diag_zeronet/out_slab/log
#   cd <this tree>/experiments/S5_3d/g7port/diag_zeronet && sbatch --export=ALL,S5_CODE_ROOT=<this tree> slab_records.slurm
# Dry run (login node: sha gates + inputs only):  DRYRUN=1 S5_CODE_ROOT=<this tree> bash slab_records.slurm
# No python heredocs (L017).
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree of this script}
OUT=$MAIN/experiments/S5_3d/g7port/diag_zeronet/out_slab
REF=$MAIN/experiments/S5_3d/g7port/diag_zeronet/out/zeronet_val_records.csv
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
ROOT=$POOL/records
AFTER=$POOL/models/n2_v3_3d_picard
PIN=$MAIN/experiments/S5_3d/g7port/run_v4/status/picard_oof_weights.job2P.sha256
PY=$MAIN/env/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_SOLVE_TOL=1e-12 PYTHONDONTWRITEBYTECODE=1
echo "== slab_records  code root $D (deployed: $(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}${DRY:+  DRY RUN}"
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing, not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
# the trainer modules = the bytes of Job 2P (3f9ffb32, the same pins as zeronet_val.slurm)
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/data.py ff12b0afe39bd4fbf9c572e54d75d5fbe73013ba7ab5d7ce53f69cb4ac89373e
chk $D/ml3d/g7/train.py 56243601aa698e13d455530bb14bc13bf4a7f5854f3686b06308b9c7afe38006
chk $D/integrators/scheme/rhem3.py f933a3016a84ddc65d0b51e2e8c280d22872bb22d68081812034e467325a9b13
chk $D/experiments/S5_3d/g7port/diag_zeronet/slab_records.py 6d2536e3d4b0445acc7ea59ae42247f8cf8a1943dede60868659f4b065d826d8
[ -f "$PIN" ] || { echo "== STOP no pin $PIN"; exit 4; }
chk $AFTER/weights.pkl "$(head -c 64 $PIN)"
[ -f "$REF" ] || { echo "== STOP no zero-net csv $REF"; exit 4; }
[ -d $ROOT/n2_v3_3d_base/val ] && [ -d $ROOT/n2_v3_3d_picard_loop1/val ] || { echo "== STOP records missing under $ROOT"; exit 4; }
ARGS="--root $ROOT --after $AFTER --out $OUT --splits train,train_loop,val,val_loop --control all --check-csv $REF --per-run 18 --kmax 6 --seed 0 --variant picard --workers 6"
echo "== RUN $PY -B experiments/S5_3d/g7port/diag_zeronet/slab_records.py $ARGS"
[ -n "$DRY" ] && { echo "== dry run: gates passed, nothing run"; exit 0; }
mkdir -p $OUT/log
cd $D
$PY -B experiments/S5_3d/g7port/diag_zeronet/slab_records.py $ARGS
rc=$?
echo "== slab_records rc=$rc (7 = a self-check FAILED: see the PASS/FAIL lines)  $(date)"
exit $rc

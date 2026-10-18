#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -J integrators_id3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/integrators/tests/gpu/logs/%x.%j.log
# integrators package, GPU bit-identity (integrators spec section 3).  Written by the Opus code agent 2026-10-18.
# Submit FROM integrators/tests/gpu/ (the logs/ folder must exist).  ONE job, no successor, no retry loop.
# Gates, each a STOP: (1) sha256 of this script's companions (identity_3d.py) and of every reference file (inside
# identity_3d.py: the production runners e31_run_x4r2.py / e31_run_x4r2_v3.py, x4_re31_v2/v3, x4_rhem2_v2/v3,
# x3_heatpc.py); (2) jax-free preflight; (3) GPU visible to JAX.  Then one python process per run, then compare.
# Cells (one per family, as the spec asks; production entry kind RHEMP3's prelude, recon linear upwind-5):
#   H  HOT_64  x200  n3  (ramp4 start; hot bump)          H  H1_128 x1500 n2 (half2; the one clean round-1 heater rung)
#   S  TGVm_64 x1    n3  (half2)                           K  B2_64  x1    n3 (half2; K is OUTSIDE the envelope by
#      ruling 34 -- run only as the code-path identity the integrator spec section 3 demands, no physics claim)
#   baselines: rk3 (HOT_64, TGVm_64, B2_64; 4 steps at h), split (HOT_64, TGVm_64; 3 sub-steps), sbdf2 (HOT_64,
#   TGVm_64, B2_64).
# Reference for the scheme = ref_v2 (the code that produced the production results); ref_v3 compared as well.
# Expected: every compare line IDENTICAL.  Any DIFFERENT or NOT_EXERCISED = STOP, report, do not merge.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
G=$D/integrators/tests/gpu
PY=$D/env/bin/python
POOLD=/orcd/pool/005/sanaamz/integrators_identity/${SLURM_JOB_ID}
RES=$G/results/${SLURM_JOB_ID}
cd $G
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk identity_3d.py 589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009
echo "== provenance (sha256 of every package file and of the references)"
( cd $D && find integrators -type f \( -name '*.py' -o -name '*.json' -o -name 'VERSION' -o -name '*.slurm' \) -not -path '*/results/*' -not -path '*/__pycache__/*' | sort | xargs sha256sum )
sha256sum $D/experiments/E31_lock_scheme/code/e31_run_x4r2.py $D/experiments/E31_lock_scheme/code/e31_run_x4r2_v3.py \
  $D/experiments/X4_hem_novelty/scheme/code/x4_re31_v2.py $D/experiments/X4_hem_novelty/scheme/code/x4_re31_v3.py \
  $D/experiments/X4_hem_novelty/scheme/code/x4_rhem2_v2.py $D/experiments/X4_hem_novelty/scheme/code/x4_rhem2_v3.py \
  $D/experiments/X3_numerics_lane/code/item1_heatpc/x3_heatpc.py
$PY -B identity_3d.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $POOLD $RES
run() { echo "== run $*  $(date)"; $PY -B identity_3d.py run "$@"; echo "== exit $?  $(date)"; }
cmp_() { $PY -B identity_3d.py compare --a $POOLD/$1 --b $POOLD/$2 --out $RES/$3.json | tee -a $RES/SUMMARY.txt; }
# ---- scheme: the package vs the production code, one process each
for cell in "HOT_64 200 3" "TGVm_64 1 3" "B2_64 1 3" "H1_128 1500 2"; do
  set -- $cell; c=$1; M=$2; n=$3
  for p in ref_v2 ref_v3 pkg; do run --what scheme --path $p --case $c --M $M --nint $n --out $POOLD/scheme_${c}_${p}; done
  cmp_ scheme_${c}_ref_v2 scheme_${c}_pkg scheme_${c}_pkg_vs_ref_v2
  cmp_ scheme_${c}_ref_v3 scheme_${c}_pkg scheme_${c}_pkg_vs_ref_v3
done
# ---- baselines
for c in HOT_64 TGVm_64 B2_64; do
  for p in ref pkg; do run --what rk3 --path $p --case $c --M 1 --nsteps 4 --out $POOLD/rk3_${c}_${p}; done
  cmp_ rk3_${c}_ref rk3_${c}_pkg rk3_${c}
  for p in ref pkg; do run --what sbdf2 --path $p --case $c --M 1 --out $POOLD/sbdf2_${c}_${p}; done
  cmp_ sbdf2_${c}_ref sbdf2_${c}_pkg sbdf2_${c}
done
for c in HOT_64 TGVm_64; do
  for p in ref pkg; do run --what split --path $p --case $c --nsteps 3 --out $POOLD/split_${c}_${p}; done
  cmp_ split_${c}_ref split_${c}_pkg split_${c}
done
echo "== SUMMARY ($RES/SUMMARY.txt)"; cat $RES/SUMMARY.txt
n_bad=$(grep -c -v ": IDENTICAL (" $RES/SUMMARY.txt)
echo "== compare lines not IDENTICAL: $n_bad   $(date)"
exit 0

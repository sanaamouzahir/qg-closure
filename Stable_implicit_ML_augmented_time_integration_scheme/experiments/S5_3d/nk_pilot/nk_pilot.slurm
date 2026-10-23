#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J nk_pilot
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_pilot/nk_pilot_20261022/logs/%x.%j.log
# The 3-D Newton-Krylov pilot, steps 0-1 (design note ML3D_OPTIONS.md, addendum (g'')): the three-step scheme under the
# 1-D data-lane rules with its inner iteration as chord Newton-Krylov (integrators/scheme/rhem3_nk.py, inner='nk'), no
# net; and in the same cells the step-1 data (every NK iterate, its correction, the Picard increment at the same state,
# u* by a tight NK continuation, a shadow Picard loop from the same predictor).
# DEPARTURE: Newton inside the three-step step departs from the 22 Oct "no Newton anywhere" rule; Sanaa approved it for
# this pilot only.  Taylor-Green is in the TEST split: its data are marked test and are not for training.
# Cases: Taylor-Green TGVL_64 and Kelvin-Helmholtz KHr_64, 64^3, UPWIND5 linear weights, M = 20, 30, 40 (dt = M h_RK3,
# T = t0 + 200 h_RK3), + RK3 at h_RK3 on the same window (the wall comparator).  One python process per cell.
# ONE job, no successor, NO explicit time request (partition default 2 h).  Resume-safe: resubmit the SAME line; a
# finished cell (json/cell_<case>__M<M>.json) is skipped, every file is written atomically.
# CODE vs OUTPUT trees: the code runs from a SEPARATELY deployed tree (deploy.sh --dest s5_trees/<short>):
# CODE_ROOT = $S5_CODE_ROOT (default: the main tree) holds the code and the sha gates; the python env, the E31 code / X3
# heat preconditioner / references and ALL OUTPUTS are the MAIN tree's.  Outputs (<what>/<campaign>/<sub>):
#   $MAIN/experiments/S5_3d/nk_pilot/nk_pilot_20261022/{json,md,logs}; data (float64, ~10-15 GB) on the pool:
#   /orcd/pool/005/sanaamz/S5_3d/nk_pilot/nk_pilot_20261022/data, linked as .../nk_pilot_20261022/data.
# Log directory (Slurm does not create it):  mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_pilot/nk_pilot_20261022/logs
# then:  cd $S5_CODE_ROOT/experiments/S5_3d/nk_pilot && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nk_pilot.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python
FAILS=""
fail() { FAILS="$FAILS $1"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d/nk_pilot
OUT=$MAIN/experiments/S5_3d/nk_pilot/nk_pilot_20261022
DATA=/orcd/pool/005/sanaamz/S5_3d/nk_pilot/nk_pilot_20261022/data
PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
cd $C
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  outputs $OUT  data $DATA"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
echo "== DEPARTURE: Newton-Krylov in the three-step step (not the 22 Oct no-Newton rule); approved by Sanaa for this pilot only"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (nk_pilot/code/nk_stamp.py)
chk $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py 19b80cbcbd83781ee5c92449c45b38ff7451b1129740094b0fc44c174e9cec09
chk $D/integrators/scheme/rhem3_nk.py f051a9f3cfeea21d38d6c37761350bbe42c4d49019d102915bb476484de9082f
chk $D/integrators/scheme/rhem3.py 554db49aaba73dfa7629f572022c4002e34ad637bbf505e4cb1a74b74890093c
chk $D/integrators/scheme/march3.py e10644b43ac73ec8f088e9d844ccaa83e4361e3f9e833fcd0cfbe079633a05fd
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 7f2d13e5e986e3fb270f8a607ed6254753ec3b13550015dc7c2401768f98e8f4
chk $D/integrators/rhs/jaxfluids_heat.py a30176d1ed70f71b4fdacd76987e94968ffdddfd64142a7c9d1f7119efa70a1f
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
#SHA-END
$PY -B code/nk_pilot.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $OUT/json $OUT/md $OUT/logs $DATA
[ -e $OUT/data ] || ln -s $DATA $OUT/data
echo "== cases parsed: KHr_64 (train split) M 20 30 40; TGVL_64 (TEST split, data not for training) M 20 30 40; RK3 at M 1 per case"
for c in KHr_64 TGVL_64; do
  echo "== RK3 $c  $(date)"
  timeout 30m $PY -B code/nk_pilot.py rk3 --case $c --out $OUT
  rc=$?; echo "== RK3 $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "rk3_${c}(rc=$rc)"
done
for c in KHr_64 TGVL_64; do
  for m in 20 30 40; do
    echo "== cell $c M=$m  $(date)"
    timeout 100m $PY -B code/nk_pilot.py run --case $c --M $m --out $OUT --data $DATA
    rc=$?; echo "== cell $c M=$m exit $rc  $(date)"; [ $rc -eq 0 ] || fail "cell_${c}_M${m}(rc=$rc)"
  done
done
$PY -B code/nk_pilot.py table --out $OUT
du -sh $DATA 2>/dev/null
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

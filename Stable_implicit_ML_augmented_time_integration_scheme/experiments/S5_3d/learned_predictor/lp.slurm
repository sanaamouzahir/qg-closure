#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=06:00:00              # partition maximum (Sanaa 25 Oct: one campaign = ONE job)
#SBATCH -J learned_predictor
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/learned_predictor/run_20261025/log/%x.%j.log
# Campaign 'learned predictor': on top of the accepted scheme (three-step + warm-started solves + learned estimate),
# replace the predictor's E^-1 action by (a) the free quintic extrapolation (non-ML) or (b) the learned predictor
# u_P = u_Q + s_Q net (32 channels + 7 FiLM constants).  Stages: data (accepted scheme, P1 samples of every accepted step,
# full 64^3 fields, float32 on the pool) on train (KH, slab, strong heater), val (hot bump) and test (weak heater, TG) ->
# train (5000 optimizer steps, plateau protocol) -> a-priori per (case, M) -> arms accepted / quintic / learned at the
# S5 production rungs of all six cases (one process per case) -> table, plots, paths.  ONE job, 6 h, sized ~3.5 h.
# Log directory (Slurm does not create it):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/learned_predictor/run_20261025/log
# then:  cd $S5_CODE_ROOT/experiments/S5_3d/learned_predictor && sbatch --export=ALL,S5_CODE_ROOT=<code tree> lp.slurm
# Dry run (login node, jax-free path list only):  DRYRUN=1 bash lp.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python
FAILS=""
fail() { FAILS="$FAILS $1"; }
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d/learned_predictor
OUT=$MAIN/experiments/S5_3d/learned_predictor/run_20261025
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  outputs $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  partition ${SLURM_JOB_PARTITION:-none}${DRY:+  DRY RUN: nothing runs}"
chk() { local f=$1 want=$2 got; [ -n "$DRY" ] && { echo "== (dry) gate $f"; return 0; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (learned_predictor/code/lp_stamp.py)
chk $D/experiments/S5_3d/learned_predictor/code/lp.py 73cc780daf4f2498c9d7a9181ac40640ca9bd597575a3160a26bb6f4fcf7d1a4
chk $D/experiments/S5_3d/warm_start_and_learned_estimate/code/plots_wle.py 242ed04f47477822c09657fd8854b63c7e0bcf51bbd54f87fdde77f2bf38f04c
chk $D/experiments/S5_3d/warm_start_and_learned_estimate/code/wle.py 1e6bd961594c710efa3a328cea079d55e6d2ddfdc19356f7a91e66671dc9a382
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py a758bd6eaec414304e4f5d0f21c2fec9c7d97932d12cfd18f0e7f39ecbc951f0
chk $D/integrators/scheme/rhem3.py bd4a4254d7074e361f73302f7ab26efd964d16894746e0fdbf0a426befedcdeb
chk $D/integrators/scheme/march3.py e10644b43ac73ec8f088e9d844ccaa83e4361e3f9e833fcd0cfbe079633a05fd
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1
chk $D/integrators/rhs/jaxfluids_heat.py 9960fad3221bdff7090bfdbf7774f39c09adfceb51a5e5919e8244636a493fb9
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/models3d.py 3730a966ef6ee68f5c63c1b9391903d1827e8b78b2cd13b5a2e19c8957873c35
chk $D/ml3d/fit3d.py 9a02b3cb6e6a5c84786d3f89725822e6928b81cd425ff02afc2db2f8aef86f40
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
#SHA-END
if [ -z "$DRY" ]; then
  $PY -B $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p $OUT/log
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
cd $C
POOL=/orcd/pool/005/sanaamz/S5_3d/learned_predictor/run_20261025/samples
EST=$MAIN/experiments/S5_3d/warm_start_and_learned_estimate/run_20261025/models/learned_estimate
RK3D=$MAIN/experiments/S5_3d/warm_start_and_learned_estimate/run_20261025/json/rk3_comparator
if [ -z "$DRY" ]; then [ -f $EST/manifest.json ] || { echo "== STOP: no learned estimate at $EST"; exit 6; }; mkdir -p $POOL; fi
declare -A DATA=( [KHr_64]="2.5,5,10" [SLABprm_64]="2.5,5,10" [H1_64]="28.25,56.5,113" [HOT_64]="50,100,200" [Q1a_64]="33.5" [TGVL_64]="5" )
declare -A PROD=( [TGVL_64]="10,5" [KHr_64]="10,5" [SLABprm_64]="10,5" [H1_64]="113,56.5" [Q1a_64]="67,33.5" [HOT_64]="200,100" )
echo "== stage data (P1 samples)"
for c in KHr_64 SLABprm_64 H1_64 HOT_64 Q1a_64 TGVL_64; do
  run timeout 60m $PY -B code/lp.py data --out $OUT --pool $POOL --case $c --Ms ${DATA[$c]} --estimate-model $EST; rc=$?; echo "== data $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "data_$c(rc=$rc)"
done
echo "== stage train (learned predictor)"
run timeout 90m $PY -B code/lp.py train --out $OUT --pool $POOL --steps 5000; rc=$?; [ $rc -eq 0 ] || fail "train(rc=$rc)"
echo "== stage arms"
for c in KHr_64 SLABprm_64 H1_64 HOT_64 Q1a_64 TGVL_64; do
  run timeout 60m $PY -B code/lp.py arms --out $OUT --case $c --Ms ${PROD[$c]} --estimate-model $EST --repeats 3; rc=$?; echo "== arms $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "arms_$c(rc=$rc)"
done
PYP=$PY
if [ -z "$DRY" ] && ! $PY -c "import matplotlib" 2>/dev/null; then PYP=$MAIN/env_plots/bin/python; echo "== plots with $PYP"; fi
run $PYP -B code/lp.py plots --out $OUT --rk3-dir $RK3D; rc=$?; [ $rc -eq 0 ] || fail "plots(rc=$rc)"
run $PY -B code/lp.py table --out $OUT --rk3-dir $RK3D; rc=$?; [ $rc -eq 0 ] || fail "table(rc=$rc)"
[ -z "$DRY" ] && du -sh $POOL 2>/dev/null
$PY -B code/lp.py paths --out $OUT --pool $POOL
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

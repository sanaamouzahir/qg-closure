#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J guess_net_more_data
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/krylov_guess_net_more_data/run_20261024/log/%x.%j.log
# The Krylov initial-guess net RETRAINED ON MORE DATA (plan: scratchpad PLAN_3D_TRAINING_20261024.md).  Follows job
# 26659970 (KILL: underfit on 34 samples, loss still falling at the 300-epoch cap).
# ONE change vs that job: training-set size 34 -> ~206 samples (same cases, rungs, net, target, seat); every arm trained to
# plateau with the same optimizer-step budget (5000).  Taylor-Green is TEST split: never trained on, never used for selection.
# DEPARTURE (approved NK pilot): Newton-Krylov inside the three-step step.
# Scheme everywhere: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov (GCRO(10), tau_in 3e-3, heat-only pc
# 2 MG cycles, stop E1 + guard 1e-3 + stall2g); 64^3, dx = 1/64, upwind-5 linear weights; dt = M h_RK3.
# Stages (one python process each; every stage skips finished outputs -> resume-safe: resubmit the SAME line):
#   rk3      RK3 at h_RK3, KH + TG, the in-loop window (wall comparator on this node)
#   data     Kelvin-Helmholtz M = 20, 25, 35, 40 (train) and 30 (validation), window [t0, t0 + 800 h], steps recorded
#            from t0 + 200 h (the pilot holds [t0, t0 + 200 h])
#   audit    the new steps (|u* - u_k|, Picard-increment guess error, pass-1 distance, shadow Picard rates)
#   train    the all-data net (THE change) -> a-priori on train / val / test
#   inloop   no guess + the all-data net at KH M30, KH M40, TG M30, TG M40 (r0, vectors, iterations, error at T, wall)
#   train    the learning-curve arms: the old 34 samples, half the data (a-priori only)
#   plots, table, paths
# ONE job, no successor, NO explicit time request (partition default 2 h; the plan needs ~3 h: resubmit the same line,
# training resumes at the epoch).  CODE vs OUTPUT trees: code from the separately deployed $S5_CODE_ROOT
# (deploy.sh --dest s5_trees/<short>); python env, E31 code / references and ALL OUTPUTS in the MAIN tree.
# Log directory (Slurm does not create it):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/krylov_guess_net_more_data/run_20261024/log
# then:  cd $S5_CODE_ROOT/experiments/S5_3d/krylov_guess_net_more_data && sbatch --export=ALL,S5_CODE_ROOT=<code tree> gnd.slurm
# Dry run (login node, no python beyond the jax-free path list):  DRYRUN=1 bash gnd.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python
FAILS=""
fail() { FAILS="$FAILS $1"; }
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d/krylov_guess_net_more_data
OUT=$MAIN/experiments/S5_3d/krylov_guess_net_more_data/run_20261024
DATA=/orcd/pool/005/sanaamz/S5_3d/krylov_guess_net_more_data/run_20261024/data
PILOT_DATA=/orcd/pool/005/sanaamz/S5_3d/nk_pilot/nk_pilot_20261022/data
NKG_DATA=/orcd/pool/005/sanaamz/S5_3d/nk_guess/nk_guess_20261023/data
PREV_OUT=$MAIN/experiments/S5_3d/nk_guess/nk_guess_20261023
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))"
echo "== outputs $OUT  new data $DATA  old data $PILOT_DATA $NKG_DATA  previous job $PREV_OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  partition ${SLURM_JOB_PARTITION:-none}${DRY:+  DRY RUN: nothing runs}"
echo "== DEPARTURE: Newton-Krylov in the three-step step (the approved NK pilot); ONE change: training-set size"
chk() { local f=$1 want=$2 got; [ -n "$DRY" ] && { echo "== (dry) gate $f"; return 0; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (krylov_guess_net_more_data/code/gnd_stamp.py)
chk $D/experiments/S5_3d/krylov_guess_net_more_data/code/gnd.py 02f4fe28ea5fb4de19cc9d54a556c5870701572eda61a829a4e36e6e23059b35
chk $D/experiments/S5_3d/krylov_guess_net_more_data/code/plots_gnd.py e81c2a15fc5a99f3823860a28de9bc149fe1f368399404c7c749a42755091a6c
chk $D/experiments/S5_3d/nk_guess/code/nk_guess.py e0ef61d8b52ff2cf584d717fec00d84fa5fcc1155fdfbe6cb06a7164e4a9abe1
chk $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py a758bd6eaec414304e4f5d0f21c2fec9c7d97932d12cfd18f0e7f39ecbc951f0
chk $D/integrators/scheme/rhem3_nk.py 4414e934ac00db029564dbfde7349dc70f72f18b9f1dcf1a3cb8ea4fd9569770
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
  for d_ in $PILOT_DATA/KHr_64/M20 $PILOT_DATA/KHr_64/M30 $PILOT_DATA/TGVL_64__TEST_SPLIT_not_for_training/M30 $NKG_DATA/KHr_64/M25; do
    [ -d $d_ ] || { echo "== STOP: old data $d_ is missing"; exit 6; }
  done
  mkdir -p $OUT/log $DATA
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
cd $C
echo "== stage rk3 (wall comparator)"
for c in KHr_64 TGVL_64; do
  run timeout 30m $PY -B code/gnd.py rk3 --out $OUT --case $c; rc=$?; [ $rc -eq 0 ] || fail "rk3_${c}(rc=$rc)"
done
echo "== stage data: Kelvin-Helmholtz M = 20 25 35 40 (train), 30 (validation); window 800 h, recorded from 200 h"
for m in 20 25 30 35 40; do
  run timeout 50m $PY -B code/gnd.py data --out $OUT --data $DATA --case KHr_64 --M $m --cend 800 --record-from 200
  rc=$?; echo "== data KHr_64 M=$m exit $rc  $(date)"; [ $rc -eq 0 ] || fail "data_KHr_64_M${m}(rc=$rc)"
done
echo "== stage audit (new steps)"
run timeout 40m $PY -B code/gnd.py audit --out $OUT --data $DATA; rc=$?; [ $rc -eq 0 ] || fail "audit(rc=$rc)"
echo "== stage train: the all-data net (the change)"
run timeout 90m $PY -B code/gnd.py train --out $OUT --arm all --data $DATA --old-roots $PILOT_DATA $NKG_DATA --steps 5000 --patience-steps 1500
rc=$?; echo "== train all exit $rc  $(date)"; [ $rc -eq 0 ] || fail "train_all(rc=$rc)"
echo "== stage inloop: no guess + the all-data net"
for cell in KHr_64:30 KHr_64:40 TGVL_64:30 TGVL_64:40; do
  c=${cell%%:*}; m=${cell##*:}
  for arm in no_guess net; do
    run timeout 30m $PY -B code/gnd.py inloop --out $OUT --case $c --M $m --arm $arm
    rc=$?; echo "== inloop $c M=$m $arm exit $rc  $(date)"; [ $rc -eq 0 ] || fail "inloop_${c}_M${m}_${arm}(rc=$rc)"
  done
done
echo "== stage train: learning-curve arms (old 34 samples, half the data)"
for arm in old34 half; do
  run timeout 90m $PY -B code/gnd.py train --out $OUT --arm $arm --data $DATA --old-roots $PILOT_DATA $NKG_DATA --steps 5000 --patience-steps 1500
  rc=$?; echo "== train $arm exit $rc  $(date)"; [ $rc -eq 0 ] || fail "train_${arm}(rc=$rc)"
done
PYP=$PY
if [ -z "$DRY" ] && ! $PY -c "import matplotlib" 2>/dev/null; then PYP=$MAIN/env_plots/bin/python; echo "== plots with $PYP"; fi
run $PYP -B code/gnd.py plots --out $OUT --prev-out $PREV_OUT; rc=$?; [ $rc -eq 0 ] || fail "plots(rc=$rc)"
run $PY -B code/gnd.py table --out $OUT --prev-out $PREV_OUT; rc=$?; [ $rc -eq 0 ] || fail "table(rc=$rc)"
[ -z "$DRY" ] && du -sh $DATA $OUT/models 2>/dev/null
$PY -B code/gnd.py paths --out $OUT --data $DATA
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J nk_guess
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_guess/nk_guess_20261023/logs/%x.%j.log
# The 3-D Newton-Krylov pilot, step 2 (+ step 3 measured): the Krylov INITIAL-GUESS net (design note ML3D_OPTIONS.md,
# addendum (g''), seat (ii)); plan: scratchpad 3d_results_20261023/PLAN_NEXT_JOB_nk_guess.md.
# DEPARTURE: Newton-Krylov inside the three-step step departs from the 22 Oct "no Newton anywhere" rule; Sanaa approved the
# NK pilot (this is its step 2-3).  Taylor-Green is in the TEST split: never trained on, never used for selection.
# Scheme everywhere: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov (GCRO(10), tau_in 3e-3, heat-only pc
# 2 MG cycles, stop E1 + guard 1e-3 + stall2g); 64^3, dx = 1/64, upwind-5 linear weights; dt = M h_RK3, T = t0 + 200 h_RK3.
# Stages (one python process each; every stage skips finished outputs -> resume-safe, resubmit the SAME line):
#   rk3     RK3 at h_RK3 on the same window, KH + TG (the wall comparator, re-timed on this job's node)
#   data    Kelvin-Helmholtz M = 25, 35 recorded by the pilot recorder (train split) -> $DATA
#   audit   per recorded step / NK iterate: |u* - u_k|, Picard-increment guess error, NK correction error, pass-1 distance
#   train   N2-guess nets (dil4 full + sep) on KH M 20/25/35/40, validation KH M30; a-priori e_dup vs e_net on train /
#           val / TG test
#   inloop  KH M30 (val), KH M40 (train rung), TG M30/M40 (test) x arms base (x0 = 0) / dup (x0 = Picard increment) /
#           net (x0 = dup + s net): r0 per solve, vectors, NK iterations, actions, error at T vs RK3 h/4, wall
#   table   md/NK_GUESS_TABLE.md with the pre-registered verdict (kill: median r0 of the net at KH M30 > 0.3)
# ONE job, no successor, NO explicit time request (partition default 2 h).
# CODE vs OUTPUT trees: code from the SEPARATELY deployed tree $S5_CODE_ROOT (deploy.sh --dest s5_trees/<short>); python env,
# E31 code / references and ALL OUTPUTS in the MAIN tree.  Outputs: $MAIN/experiments/S5_3d/nk_guess/nk_guess_20261023/
# {json,md,logs,models,datacells}; new data on the pool $DATA; the pilot's data read-only from $PILOT_DATA.
# Log directory (Slurm does not create it):  mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_guess/nk_guess_20261023/logs
# then:  cd $S5_CODE_ROOT/experiments/S5_3d/nk_guess && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nk_guess.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python
FAILS=""
fail() { FAILS="$FAILS $1"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d/nk_guess
P=$CODE_ROOT/experiments/S5_3d/nk_pilot
OUT=$MAIN/experiments/S5_3d/nk_guess/nk_guess_20261023
DATA=/orcd/pool/005/sanaamz/S5_3d/nk_guess/nk_guess_20261023/data
PILOT_DATA=/orcd/pool/005/sanaamz/S5_3d/nk_pilot/nk_pilot_20261022/data
PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
cd $C
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  outputs $OUT  data $DATA  pilot data $PILOT_DATA"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
echo "== DEPARTURE: Newton-Krylov in the three-step step (not the 22 Oct no-Newton rule); the approved NK pilot, step 2-3"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (nk_guess/code/nkg_stamp.py)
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
$PY -B $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $OUT/json $OUT/md $OUT/logs $OUT/models $OUT/datacells $DATA
[ -e $OUT/data ] || ln -s $DATA $OUT/data
[ -d $PILOT_DATA/KHr_64/M20 ] || { echo "== STOP: the pilot data $PILOT_DATA/KHr_64/M20 is missing"; exit 6; }
echo "== stage rk3: RK3 at h_RK3 (M = 1), KHr_64 + TGVL_64, same window (wall comparator)"
for c in KHr_64 TGVL_64; do
  timeout 30m $PY -B $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py rk3 --case $c --out $OUT
  rc=$?; echo "== rk3 $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "rk3_${c}(rc=$rc)"
done
echo "== stage data: Kelvin-Helmholtz (train split) M = 25, 35, NK + recorder -> $DATA"
for m in 25 35; do
  timeout 40m $PY -B $D/experiments/S5_3d/nk_pilot/code/nk_pilot.py run --case KHr_64 --M $m --out $OUT/datacells --data $DATA --campaign nk_guess_20261023
  rc=$?; echo "== data KHr_64 M=$m exit $rc  $(date)"; [ $rc -eq 0 ] || fail "data_KHr_64_M${m}(rc=$rc)"
done
echo "== stage audit"
timeout 40m $PY -B code/nk_guess.py audit --out $OUT --data-roots $PILOT_DATA $DATA
rc=$?; echo "== audit exit $rc  $(date)"; [ $rc -eq 0 ] || fail "audit(rc=$rc)"
echo "== stage train: N2-guess dil4 full + sep; train KH M20/25/35/40, val KH M30, test (a-priori only) TG M20/30/40"
timeout 60m $PY -B code/nk_guess.py train --out $OUT --data-roots $PILOT_DATA $DATA --train KHr_64:20,25,35,40 \
  --val KHr_64:30 --test TGVL_64:20,30,40 --variants full,sep --epochs 300 --patience 60 --batch 4
rc=$?; echo "== train exit $rc  $(date)"; [ $rc -eq 0 ] || fail "train(rc=$rc)"
if [ -f $OUT/models/SELECTED.txt ]; then
  echo "== stage inloop (selected net: $(cat $OUT/models/SELECTED.txt))"
  for cell in KHr_64:30 KHr_64:40 TGVL_64:30 TGVL_64:40; do
    c=${cell%%:*}; m=${cell##*:}
    for arm in base dup net; do
      timeout 30m $PY -B code/nk_guess.py inloop --out $OUT --case $c --M $m --arm $arm
      rc=$?; echo "== inloop $c M=$m $arm exit $rc  $(date)"; [ $rc -eq 0 ] || fail "inloop_${c}_M${m}_${arm}(rc=$rc)"
    done
  done
else
  echo "== inloop SKIPPED: no selected net (train failed)"; fail "inloop_skipped"
fi
$PY -B code/nk_guess.py table --out $OUT
du -sh $DATA $OUT/models 2>/dev/null
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

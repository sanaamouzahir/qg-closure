#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J s5_warmstart
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/warmstart/warmstart_20261022/logs/%x.%j.log
# Warm-started shifted solves + the E^-1 action audit (design note item (h), no ML; Sanaa approved 22 Oct): the
# three-step scheme under the 1-D data-lane rules (no Newton, sub-step fallback, ramp start, deterministic XLA flag) on
# the six linear-weight (upwind-5) 64^3 cases, two rungs each, every rung twice: cold (every shifted solve starts at 0,
# the scheme as it is) and warm (option warm_start 'on': each solve starts from the previous solve of the same shift).
# ONE job, no successor, no retry, NO --time line (partition default).  Resume-safe: resubmit the SAME line; a finished
# (case, mode, M) json is skipped.
# CODE vs OUTPUT trees: code from S5_CODE_ROOT (a separately deployed tree, deploy.sh --dest s5_trees/<short>); env,
# E31 code and references, and ALL outputs in the main tree.
# Log directory (Slurm does not create it):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/warmstart/warmstart_20261022/logs
# then:  cd $S5_CODE_ROOT/experiments/S5_3d && sbatch --export=ALL,S5_CODE_ROOT=<code tree>,WS_OLD_ROOT=<previous tree> ws_warmstart.slurm
# Stages: 0 sha gates, preflight (reference files sha-checked), GPU visible, env snapshot.  1 SMOKE on the GPU (64^3
# Taylor-Green, M 10, ramp + 2 steps): the previous deployed tree (WS_OLD_ROOT) and this tree with the option absent must
# give the bit-identical end state, ledger and counters (else STOP: the numerics changed), then the option on (difference
# printed).  2 the 12 (case, mode) processes.  3 the table.  Outputs: experiments/S5_3d/warmstart/warmstart_20261022/
# {json,states,md,logs}.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python
FAILS=""
fail() { FAILS="$FAILS $1"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
OLD_ROOT=${WS_OLD_ROOT:-$HOME/s5_trees/6a70c3eb/Stable_implicit_ML_augmented_time_integration_scheme}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d
S=$MAIN/experiments/S5_3d
R=$S/warmstart/warmstart_20261022
PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
cd $C
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  outputs $R"
echo "== previous tree for the bit-identity smoke: $OLD_ROOT ($(head -1 $OLD_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'MISSING'))"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (code/stamp.py)
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/integrators/scheme/rhem3.py bd4a4254d7074e361f73302f7ab26efd964d16894746e0fdbf0a426befedcdeb
chk $D/integrators/scheme/march3.py e10644b43ac73ec8f088e9d844ccaa83e4361e3f9e833fcd0cfbe079633a05fd
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1
chk $D/integrators/rhs/jaxfluids_heat.py 9960fad3221bdff7090bfdbf7774f39c09adfceb51a5e5919e8244636a493fb9
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/integrators/tests/gpu/identity_3d.py 589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/experiments/S5_3d/code/ws_run.py 871eb3232da6ee2d7824f7a33cc6eee653e881fb9a06d073ec092eb749190a86
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/experiments/S5_3d/code/jaxstats.py 0ae25d120b3d6f81856c271e2d4c93a4e9315844816cbe6fc0bb66dc58c94b81
chk $D/experiments/S5_3d/code/envsnap.py 61b2b66c890de57bf34cfc26e425ad67279dad3afbb921e1055f74c38e51b56e
#SHA-END
$PY -B code/s5_run.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/json $R/states $R/md $R/logs $R/smoke
$PY -B code/envsnap.py --campaign . --tag start --root $R; rc=$?; echo "== env snapshot start exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_start(rc=$rc)"
# the cases and rungs (M = dt / h_RK3), ramp start + 20 steps each (the stability probe's march)
CASES="TGVL_64:10,20 KHr_64:10,17 SLABprm_64:20,25 Q1a_64:134,201 H1_64:754,1130 HOT_64:2000,5000"
echo "== cases parsed: $CASES  (steps 20 after the ramp, 1 timed run after the first run: partition default limit 2 h)"
# ---- stage 1: smoke (bit-identity of the option-absent path against the previous tree; then the option on)
if [ ! -f $R/smoke/PASSED ]; then
  timeout 30m $PY -B code/ws_run.py smoke --case TGVL_64 --M 10 --steps 2 --warm absent --code-root $OLD_ROOT --out $R/smoke/old_absent.json; rc=$?; echo "== smoke previous tree exit $rc"
  [ $rc -eq 0 ] || { echo "== SMOKE STOP (previous tree run failed)"; exit 6; }
  timeout 30m $PY -B code/ws_run.py smoke --case TGVL_64 --M 10 --steps 2 --warm absent --out $R/smoke/new_absent.json --save-state $R/smoke/new_absent.npy; rc=$?; echo "== smoke this tree (option absent) exit $rc"
  [ $rc -eq 0 ] || { echo "== SMOKE STOP (this tree run failed)"; exit 6; }
  $PY -B code/ws_run.py compare --a $R/smoke/old_absent.json --b $R/smoke/new_absent.json || { echo "== SMOKE STOP: option-absent path is NOT bit-identical to the previous tree"; exit 7; }
  timeout 30m $PY -B code/ws_run.py smoke --case TGVL_64 --M 10 --steps 2 --warm on --out $R/smoke/new_on.json --compare-state $R/smoke/new_absent.npy; rc=$?; echo "== smoke this tree (warm on) exit $rc"
  [ $rc -eq 0 ] || { echo "== SMOKE STOP (warm run failed)"; exit 6; }
  date > $R/smoke/PASSED
else
  echo "== smoke: PASSED earlier ($(cat $R/smoke/PASSED)), skipped"
fi
# ---- stage 2: per case, cold then warm (one process each: its own peak GPU memory)
for cm in $CASES; do
  c=${cm%%:*}; Ms=${cm#*:}
  for mode in cold warm; do
    echo "== case $c mode $mode M $Ms  $(date)"
    timeout 90m $PY -B code/ws_run.py run --case $c --mode $mode --M $Ms --steps 20 --repeats 1 --root $R; rc=$?
    echo "== case $c mode $mode exit $rc  $(date)"; [ $rc -eq 0 ] || fail "${c}_${mode}(rc=$rc)"
  done
done
# ---- stage 3: the table
$PY -B code/ws_run.py table --root $R; rc=$?; echo "== table exit $rc"; [ $rc -eq 0 ] || fail "table(rc=$rc)"
$PY -B code/envsnap.py --campaign . --tag end --root $R; rc=$?; echo "== env snapshot end exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_end(rc=$rc)"
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

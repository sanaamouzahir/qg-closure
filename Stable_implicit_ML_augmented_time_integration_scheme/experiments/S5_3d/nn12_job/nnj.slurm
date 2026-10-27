#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct)
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=24:00:00             # mit_normal_gpu allows 6 h only; the whole job needs ~17 h -> the preemptable partition
#SBATCH --requeue                   # every stage is resumable: a preempted job restarts and skips what is finished
#SBATCH -J nn1_nn2_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn12_job/run_20261026/log/%x.%j.log
#SBATCH --open-mode=append
# ONE job (Sanaa 26 Oct, orders ORDERS_3D_NN1_NN2_JOB_20261026): data for the learned start (NN1) and the learned pass
# correction (NN2) -> NN1 training, NN2 offline training (exact target and the Newton-increment ablation) -> NN2 in-loop
# round (records with the net in the loop, retrain) -> a-priori checks -> net prices -> every arm in the 3-D scheme with
# the 1-D g7 rules on the four held-out test cases vs RK3 / ARK3 -> tables, plots.  Each stage continues if an earlier
# one fails (it uses whatever exists) and writes status/<stage>.<ok|failed>.json.  Pre-registered criteria: README.md.
# Every shifted solve of the job (data, targets, all arms, ARK3) at S5_SOLVE_TOL = 1e-12 (the scheme's own GMRES + MG).
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn12_job/run_20261026/log
#   cd <code tree>/experiments/S5_3d/nn12_job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nnj.slurm
# Dry run (login node, no jax):  DRYRUN=1 bash nnj.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
FAILS=""
fail() { FAILS="$FAILS $1"; }
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
C=$CODE_ROOT/experiments/S5_3d/nn12_job
OUT=$MAIN/experiments/S5_3d/nn12_job/run_20261026
POOL=/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026
MODELS=$POOL/models
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12
export NNJ_PRICES_SRC=$MAIN/experiments/S5_3d/prices/step_profile_20261022
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  partition ${SLURM_JOB_PARTITION:-none}${DRY:+  DRY RUN}"
chk() { local f=$1 want=$2 got; [ -n "$DRY" ] && { echo "== (dry) gate $f"; return 0; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (nn12_job/code/nnj_stamp.py)
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/experiments/S5_3d/nn12_job/code/nnj_table.py e6be1d5d0ec95f174dd16da7288b97ebcd787fb21ce55e341b77da8359232129
chk $D/experiments/S5_3d/nn12_job/code/nnj_plots.py 186131a7f97a93d3c9038e98b413d5edbd20ca5985ecc7ff5e3ebf616dbefa66
chk $D/ml3d/nn12.py 61e0246560cdb09bf70d80f9b85f80a6f5d704ed3daa3a9ffd682618e763b61f
chk $D/ml3d/nn12_train.py 716f04ee2a6a5745e5bfe3108b6e8c76cd84f739ee8f867423373e465e61c15a
chk $D/integrators/scheme/rhem3.py 18fd3c212780742b9510f448b769a0d4e926eaca96d8b4dd7236c77044f959e3
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1
chk $D/integrators/rhs/jaxfluids_heat.py d6b32bf8f6a2ea929354206d03cb6c8bcf8264cbedc3bfb93a018e7eb2714ea9
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/models3d.py 951992d0528227422dfcb263143b7ff6968109722febfd805896189a249aeec8
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
#SHA-END
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p $OUT/log $POOL $MODELS
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
cd $C/code
J="$PY -B nnj.py"
T="$PY -B $D/ml3d/nn12_train.py"
mark() { [ -n "$DRY" ] && return 0; mkdir -p $OUT/status; echo "{\"stage\": \"$1\", \"rc\": $2, \"time\": \"$(date)\"}" > $OUT/status/$1.$([ $2 -eq 0 ] && echo ok || echo failed).json; }

echo "== PART 1: data (train: KH variant, slab, hot bump; val: TG variant; test: KH, TG, strong / weak heater)  $(date)"
for c in KHm_64 SLABprm_64 HOT_64 TGVm_64 KHr_64 TGVL_64 H1_64 Q1a_64; do
  case $c in KHr_64|TGVL_64|H1_64|Q1a_64) TL=1200;; *) TL=2700;; esac      # test cases: 4 anchors per rung, 20 min
  run timeout $((TL / 60 + 8))m $J data --out $OUT --pool $POOL --case $c --time-limit $TL; rc=$?
  echo "== data $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "data_${c}(rc=$rc)"
done

echo "== PART 2a: NN1 training  $(date)"
run timeout 60m $T nn1 --root $POOL --out $MODELS/nn1 --steps 10000 --time-limit-s 3000; rc=$?; mark train_nn1 $rc; [ $rc -eq 0 ] || fail "train_nn1(rc=$rc)"
echo "== PART 2b: NN2 offline training, exact target  $(date)"
run timeout 60m $T nn2 --root $POOL --out $MODELS/nn2_offline_exact --target exact --steps 5000 --time-limit-s 3000; rc=$?; mark train_nn2_exact $rc; [ $rc -eq 0 ] || fail "train_nn2_exact(rc=$rc)"
echo "== PART 2c: NN2 offline training, linearised Newton-increment target (ablation)  $(date)"
run timeout 45m $T nn2 --root $POOL --out $MODELS/nn2_offline_newton --target newton --steps 5000 --time-limit-s 2100; rc=$?; mark train_nn2_newton $rc; [ $rc -eq 0 ] || fail "train_nn2_newton(rc=$rc)"
echo "== PART 2d: NN2 in-loop records (train cases, offline net in the loop)  $(date)"
for c in KHm_64 SLABprm_64 HOT_64; do
  run timeout 40m $J inloop --out $OUT --pool $POOL --models $MODELS --case $c --time-limit 1800; rc=$?
  echo "== inloop $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "inloop_${c}(rc=$rc)"
done
echo "== PART 2e: NN2 in-loop retrain (train + in-loop records, warm from the offline net)  $(date)"
run timeout 60m $T nn2 --root $POOL --out $MODELS/nn2_inloop --target exact --train-splits train,inloop --init $MODELS/nn2_offline_exact --steps 5000 --time-limit-s 3000; rc=$?; mark train_nn2_inloop $rc; [ $rc -eq 0 ] || fail "train_nn2_inloop(rc=$rc)"

echo "== PART 2f: a-priori tables  $(date)"
mkdir -p $OUT/json/apriori 2>/dev/null
run timeout 20m $T apriori --root $POOL --model $MODELS/nn1 --kind nn1 --splits val,test --out $OUT/json/apriori/nn1.json || fail apriori_nn1
for n in nn2_offline_exact nn2_offline_newton nn2_inloop; do
  run timeout 20m $T apriori --root $POOL --model $MODELS/$n --kind nn2 --splits val,test --out $OUT/json/apriori/$n.json || fail apriori_$n
done
for c in TGVm_64 KHr_64 TGVL_64 H1_64 Q1a_64; do
  run timeout 15m $J apriori --out $OUT --pool $POOL --models $MODELS --case $c --limit 8 || fail "apriori_phi_$c"
done

echo "== PART 3: prices + evaluation on the four test cases  $(date)"
for c in KHr_64 TGVL_64 H1_64 Q1a_64; do
  run timeout 20m $J prices --out $OUT --models $MODELS --case $c || fail "prices_$c"
done
for c in KHr_64 TGVL_64 H1_64 Q1a_64; do
  run timeout 175m $J eval --out $OUT --pool $POOL --models $MODELS --case $c --repeats 1 --time-limit 9600; rc=$?
  echo "== eval $c exit $rc  $(date)"; [ $rc -eq 0 ] || fail "eval_${c}(rc=$rc)"
done

PYP=$PY
if [ -z "$DRY" ] && ! $PY -c "import matplotlib" 2>/dev/null; then PYP=$MAIN/env_plots/bin/python; echo "== plots with $PYP"; fi
run $PY -B nnj_table.py --out $OUT --models $MODELS; rc=$?; [ $rc -eq 0 ] || fail "table(rc=$rc)"
run $PYP -B nnj_plots.py --out $OUT --models $MODELS; rc=$?; [ $rc -eq 0 ] || fail "plots(rc=$rc)"
[ -n "$DRY" ] || find $OUT -maxdepth 4 -type d | sort | head -80
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

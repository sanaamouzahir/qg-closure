#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J s5_cost
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/logs/step_profile_20261022/%x.%j.log
# The 3-D step-profile (pricing) job (PRICING.md; proposal of 22 Oct): every component priced BY ITSELF per (case, N,
# GPU model), the re-pricing of saved S5 runs (Cmeas / T_model from their counts; the wall beside it, never the cost),
# step profiles, and the scaling of every component with N.  ONE job, no successor, no retry, NO explicit time request
# (the partition default applies: read it on ORCD before launch).  Resume-safe: resubmit the SAME line; finished price
# tables / scaling cases / profiles are skipped, every file is written atomically.  Written by the Opus code agent
# 2026-10-22; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p experiments/S5_3d/logs/step_profile_20261022
# then submit FROM $S5_CODE_ROOT/experiments/S5_3d/ (default: the main tree):
#     sbatch --export=ALL,S5_CODE_ROOT=<code tree>,S5_RUNS=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/results/26560873 s5_cost.slurm
#   (S5_RUNS = the S5 results folder to re-price; default results/rhem3, the fixed folder of s5_rhem3.slurm)
# Output, by the folder rule <what>/<campaign>/<sub> (campaign step_profile_20261022, under experiments/S5_3d/):
#   prices/step_profile_20261022/<case>/N<size>/{csv,json}   tables/step_profile_20261022/scaling/{md,csv}
#   plots/step_profile_20261022/scaling/{png,md}             costs/step_profile_20261022/recost/{md,json}
#   profiles/step_profile_20261022/<case>/{json,md}          logs/step_profile_20261022/
# Stages: 0 gates (sha256, jax-free preflight, GPU) + key coverage (every charged key priced; solves per iteration; no
#           double pricing; STOP on failure)
#         1 price tables, the six 64^3 cases (TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64), mid-window reference state
#         2 price tables, five 128^3 cases (TGVL_128 KHr_128 H1_128 Q1a_128 HOT_128), the 128^3 reference state nearest
#           the middle of each window (no slab at 128^3)
#         3 scaling at N = 32, 64, 128: each 64^3 case's mid-window state, Fourier-resampled to 32^3 and 128^3; then
#           the scaling table (md + csv), one PNG and its caption
#         4 re-pricing of S5_RUNS (refuses any row with an unpriced key) + step profiles at 64^3 (first S5 rung; the
#           three-step scheme under the S5 rules = the 1-D data-lane rules with the 1-D ramp start)
# The TRAINED nets' rows are appended to the 64^3 tables after training by `s5_cost.py netprices` (the ML lane's price
# stage, PRICE_CLI in ml3d/jobs/ml3d_lane.slurm).
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python (e31ctx / s5_run also set it)
FAILS=""
fail() { FAILS="$FAILS $1"; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}               # code tree (a separate deployed tree, so a running job's code is never
D=$CODE_ROOT                                   # overwritten); code + sha gates
C=$CODE_ROOT/experiments/S5_3d                 # where code/ runs from
S=$MAIN/experiments/S5_3d                      # OUTPUTS (prices/, tables/, plots/, costs/, profiles/, logs/) in the main tree
PY=$MAIN/env/bin/python                        # the main tree's env (jax, JAX-Fluids)
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments   # E31 / E6 code, X3 heatpc, references
export S5_CODE_ROOT=$CODE_ROOT
CAMP=step_profile_20261022
OPT="--root $S --campaign $CAMP"
RUNS=${S5_RUNS:-$S/results/rhem3}
cd $C
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  outputs $S"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  runs ${RUNS}"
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
chk $D/experiments/S5_3d/code/s5_cost.py c9c46709823c4857b3ff80f17b15aaf6d0314636519d848a8840a84ccb84170b
chk $D/experiments/S5_3d/code/ctx16.py ef102749106e36d62e8697deb2a224ab3dc9323ca22cb9a9f5461568607fbd71
chk $D/integrators/tools/cost3d.py 43fc7b033338e4fa8f4e9ba6f28541dd1e002b6f557120994031865f9af9768e
chk $D/integrators/tools/prices3d.py 24018bf6689da3ca4ea078d14d0e3613e153b84dee463fb6f578d0fe5e165794
chk $D/integrators/tests/test_price_keys3d.py 697607122021554f4ed44d3941ec003f762635edb7f88d4dd287840f8bf991cd
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py 3730a966ef6ee68f5c63c1b9391903d1827e8b78b2cd13b5a2e19c8957873c35
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/experiments/S5_3d/code/envsnap.py 61b2b66c890de57bf34cfc26e425ad67279dad3afbb921e1055f74c38e51b56e
#SHA-END
$PY -B code/s5_run.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -B code/envsnap.py --campaign $CAMP --tag start --root $S; rc=$?; echo "== env snapshot start exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_start(rc=$rc)"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $S/prices/$CAMP $S/tables/$CAMP/scaling $S/plots/$CAMP/scaling $S/costs/$CAMP/recost $S/profiles/$CAMP $S/logs/$CAMP
echo "== stage 0: key coverage  $(date)"
( cd $D && $PY -B integrators/tests/test_price_keys3d.py ) || { echo "== KEY COVERAGE STOP"; exit 6; }
echo "== stage 1: price tables 64^3  $(date)"
for c in TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64; do
  timeout 40m $PY -B code/s5_cost.py prices --case $c --state mid $OPT; rc=$?; echo "== prices $c exit $rc"; [ $rc -eq 0 ] || fail "prices_${c}(rc=$rc)"
done
echo "== stage 2: price tables 128^3  $(date)"
for c in TGVL_128 KHr_128 H1_128 Q1a_128 HOT_128; do
  timeout 60m $PY -B code/s5_cost.py prices --case $c --state mid $OPT; rc=$?; echo "== prices $c exit $rc"; [ $rc -eq 0 ] || fail "prices_${c}(rc=$rc)"
done
echo "== stage 3: scaling N = 32, 64, 128  $(date)"
for c in TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64; do
  timeout 60m $PY -B code/s5_cost.py scaling --case $c --N 32,64,128 $OPT; rc=$?; echo "== scaling $c exit $rc"; [ $rc -eq 0 ] || fail "scaling_${c}(rc=$rc)"
done
$PY -B code/s5_cost.py scaling-report $OPT; rc=$?; echo "== scaling report exit $rc"; [ $rc -eq 0 ] || fail "scaling_report(rc=$rc)"
echo "== stage 4: re-pricing $RUNS + step profiles  $(date)"
$PY -B code/s5_cost.py recost --runs $RUNS $OPT --strict; rc=$?; echo "== recost exit $rc"; [ $rc -eq 0 ] || fail "recost(rc=$rc)"
for cm in "TGVL_64 10" "KHr_64 10" "SLABprm_64 10" "Q1a_64 67" "H1_64 113" "HOT_64 200"; do
  set -- $cm
  timeout 40m $PY -B code/s5_cost.py profile --case $1 --scheme rhem3 --M $2 $OPT; rc=$?; echo "== profile $1 exit $rc"; [ $rc -eq 0 ] || fail "profile_${1}(rc=$rc)"
done
$PY -B code/envsnap.py --campaign $CAMP --tag end --root $S; rc=$?; echo "== env snapshot end exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_end(rc=$rc)"
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

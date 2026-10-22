#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J s5_diag
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/logs/%x.%j.log
# S5 diagnostic of the low observed orders of job 26560873: per 64^3 case, four arms at the same rungs, one run each
# (no timed repeats; errors at every reference point):
#   rhem2         the production two-step scheme (control: does the case / reference / window give order 4 there?)
#   rhem3         the three-step scheme as in S5 (now also recording the start sub-steps' Newton stops: tight / floor)
#   rhem3_tight   the three-step scheme with every pass loop converged to 1e-12 (1 + |u|) (solver error removed)
#   rhem3_oracle  the three-step scheme from the reference states at t0, t0 + M h, t0 + 2 M h (start error removed;
#                 n/a on rungs whose 2 M h is not a reference point)
# Rungs: TGVL_64 / KHr_64 10, 5; SLABprm_64 5, 2 (10 halves at the start); HOT_64 200, 100; heaters with a third
# rung: Q1a_64 134, 67, 33.5; H1_64 226, 113, 56.5.  ONE job, no successor, no retry.  Written by the Opus code agent
# 2026-10-22; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p experiments/S5_3d/logs   then submit FROM experiments/S5_3d/.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python (e31ctx / s5_run also set it)
FAILS=""
fail() { FAILS="$FAILS $1"; }
D=~/Stable_implicit_ML_augmented_time_integration_scheme
S=$D/experiments/S5_3d
PY=$D/env/bin/python
RES=$S/results_diag/${S5_TAG:-main}      # a FIXED folder: a resubmission resumes in it (finished cells skipped)
cd $S
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (code/stamp.py)
chk $D/experiments/S5_3d/code/s5_run.py 85307d28839927ccb825d33d5e82564d0a660096b51e255828beaf6d2601ca7d
chk $D/integrators/scheme/rhem3.py 2b6abb536d44583e3898bbffa5c4b6fb55adf4cb15043cc8eb91c1921b9a493c
chk $D/integrators/scheme/march3.py e10644b43ac73ec8f088e9d844ccaa83e4361e3f9e833fcd0cfbe079633a05fd
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 8e52b162bc942361cf2c2e7d23570b8fd35053c573586c63a04f52f851d62bce
chk $D/integrators/rhs/jaxfluids_heat.py a30176d1ed70f71b4fdacd76987e94968ffdddfd64142a7c9d1f7119efa70a1f
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/integrators/tests/gpu/identity_3d.py 589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009
chk $D/experiments/S5_3d/code/e31ctx.py a6be6b539053357bdf7e21ffa44041b488424866fb8b197707b344a0e64581aa
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
#SHA-END
$PY -B code/s5_run.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $RES
for cm in "TGVL_64 10,5" "KHr_64 10,5" "SLABprm_64 5,2" "HOT_64 200,100" "Q1a_64 134,67,33.5" "H1_64 226,113,56.5"; do
  set -- $cm
  for sc in rhem2 rhem3 rhem3_tight rhem3_oracle; do
    echo "== case $1 $sc M $2  $(date)"
    timeout 30m $PY -B code/s5_run.py run --case $1 --scheme $sc --M $2 --repeats 0 --out $RES
    rc=$?; echo "== case $1 $sc exit $rc  $(date)"; [ $rc -eq 0 ] || fail "case_${1}_${sc}(rc=$rc)"
  done
done
$PY -B code/s5_run.py table --out $RES
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

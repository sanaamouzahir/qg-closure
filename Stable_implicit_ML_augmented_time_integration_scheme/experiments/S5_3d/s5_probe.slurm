#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J s5_probe
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/logs/stability_probe_20261022/%x.%j.log
# The 3-D stability probe of the three-step scheme (code/s5_probe.py): per case, the 1-D data-lane rules (rules '1d',
# no Newton, a failing step redone by sub-steps) from t0 with the 1-D ramp start, then 20 steps of dt = M h_RK3, on a
# ladder that starts at the two-step scheme's limit and grows (x 1.25 after the listed rungs) until the first failure
# (a step failing after its sub-steps, a non-finite state, or sub-steps on more than 25 % of the steps).
# ONE job, cases looped inside (one python process per case), no successor, no retry, NO explicit time request (the
# partition default applies: read it on ORCD before launch).  Resume-safe: resubmit the SAME line; finished rungs are
# read back and skipped, a recorded failure ends that case's ladder, every file is written atomically.
# Written by the Opus code agent 2026-10-22; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p experiments/S5_3d/logs/stability_probe_20261022
# then submit FROM experiments/S5_3d/:   sbatch s5_probe.slurm
# Output (folder rule <what>/<campaign>/<sub>): experiments/S5_3d/probes/stability_probe_20261022/<case>/{json,md}
#   json/rung_M<M>.json (one per rung), json/steps_M<M>.jsonl (one line per step), json/summary.json, md/summary.md
#   (largest completed M, first failing M + reason).  NO reference file is read (preflight --no-refs; the probe builds
#   its cases without references).  Failure dumps are ON (--dumps on; Sanaa 22 Oct).
# Ladders (code/s5_probe.py LADDERS): Taylor-Green 40..190, Kelvin-Helmholtz 30..150, slab 10..50, strong heater
# 754..2300, weak heater 135..410, hot bump 2450..5900.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # before any python (e31ctx / s5_run also set it)
FAILS=""
fail() { FAILS="$FAILS $1"; }
D=~/Stable_implicit_ML_augmented_time_integration_scheme
S=$D/experiments/S5_3d
PY=$D/env/bin/python
cd $S
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (code/stamp.py)
chk $D/experiments/S5_3d/code/s5_run.py bddfe0e8fdaca21879bd1d2b70c69829b84a1ae6a92aba9146e570acfca248a4
chk $D/integrators/scheme/rhem3.py 7ce38cc588ec752b2715e64dc035a588aa13939dcc467f8b1d0bb851485bd141
chk $D/integrators/scheme/march3.py b22060273bce9d13cb6c5f30042672ee389bf87a6ede4eafe5a72996c55efad3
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
chk $D/experiments/S5_3d/code/s5_probe.py 9e9b698f4a847190d169bf1be5373d4cdd5e2e2ce7633a4e14db4663889fbe81
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/experiments/S5_3d/code/jaxstats.py 0ae25d120b3d6f81856c271e2d4c93a4e9315844816cbe6fc0bb66dc58c94b81
chk $D/experiments/S5_3d/code/envsnap.py 61b2b66c890de57bf34cfc26e425ad67279dad3afbb921e1055f74c38e51b56e
chk $D/ml3d/stepslog.py 23e1e13159260c2bc0835a12bb4148adf1855367675b6712e495f1d5186b2c54
#SHA-END
$PY -B code/s5_run.py preflight --no-refs || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -B code/envsnap.py --campaign stability_probe_20261022 --tag start --root $S; rc=$?; echo "== env snapshot start exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_start(rc=$rc)"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $S/probes/stability_probe_20261022 $S/logs/stability_probe_20261022
for c in TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64; do
  echo "== probe $c  $(date)"
  timeout 120m $PY -B code/s5_probe.py --case $c --dumps on --root $S --campaign stability_probe_20261022; rc=$?; echo "== probe $c exit $rc"; [ $rc -eq 0 ] || fail "probe_${c}(rc=$rc)"
done
$PY -B code/envsnap.py --campaign stability_probe_20261022 --tag end --root $S; rc=$?; echo "== env snapshot end exit $rc"; [ $rc -eq 0 ] || fail "env_snapshot_end(rc=$rc)"
if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS  $(date)"; exit 1; fi
echo "== done, ALL STAGES OK  $(date)"
exit 0

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 05:00:00
#SBATCH -J s5_cost
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/logs/%x.%j.log
# S5 cost lane in 3-D: per-(case, N, GPU) price tables, re-pricing of saved S5 runs (Cmeas from their ledgers, coverage
# T_model / wall), and per-step cost profiles.  ONE job, no successor, no retry.  Written by the Opus code agent
# 2026-10-22; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p experiments/S5_3d/logs   then submit FROM experiments/S5_3d/:
#     sbatch --export=ALL,S5_RUNS=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/results/<job> s5_cost.slurm
#   (S5_RUNS = the S5 results folder to re-price; default: the newest folder under results/)
# Stages: 0 gates (sha256, preflight, GPU) + the key-coverage test (every key any 3-D path charges is priced; STOP if not)
#         1 price tables, 64^3: TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64 at the mid-window reference state;
#           128^3: TGVL_128 KHr_128 Q1a_128 H1_128 HOT_128 at u0 (no slab at 128^3); every table with the nets' keys
#         2 recost of S5_RUNS (refuses any row with an unpriced key; --strict)
#         3 per-step profiles: the three-step scheme at the first S5 rung of each 64^3 case
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
S=$D/experiments/S5_3d
PY=$D/env/bin/python
RES=$S/results_cost/${SLURM_JOB_ID}
RUNS=${S5_RUNS:-$(ls -d $S/results/*/ 2>/dev/null | sort -V | tail -1)}
cd $S
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  runs ${RUNS}"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (code/stamp.py)
chk $D/experiments/S5_3d/code/s5_run.py b4c21b4149cf91e1d1fa6bc07acbbf9a9b69ae762e016b271049d5f16effb654
chk $D/integrators/scheme/rhem3.py c172c028694d97251d7217bfa433263b0e33f1d3153bc1c84ef361d989a8192b
chk $D/integrators/scheme/march3.py 210695675ddd2399109b675dcf47fb287f1bf9c86b345537ecc7fbd8d9dc8e6c
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/tools/ledger3d.py 634ab56339502f641e6ad45e9fac54546d3553e45379c0450c38a8ebe90985d2
chk $D/integrators/rhs/jaxfluids_heat.py a30176d1ed70f71b4fdacd76987e94968ffdddfd64142a7c9d1f7119efa70a1f
chk $D/integrators/baseline/rk3.py b42ed893396191ab26745b79ec542f411e45f451dfbc3883f158c07bebbca758
chk $D/integrators/baseline/ark3.py a8bc8966e26effa074447e415c700b8092a317adf37ae20a07dea0343a0c68b4
chk $D/integrators/tests/gpu/identity_3d.py 589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/experiments/S5_3d/code/s5_cost.py 31960e021cdab85af4ed9ed514029668487d3d0a8bb4d3e91fb8167c90ff5c1b
chk $D/experiments/S5_3d/code/ctx16.py 2721bbc1d203b64bedaf7738341c688ba39e90b34bad649b7368262774ad2944
chk $D/integrators/tools/cost3d.py 5545a45e1ef851937ca4444c4606aeacb1f58a29f411d1f1ce543301c894f455
chk $D/integrators/tools/prices3d.py 008ebbaa13803e78a4e1d02d078162eeb0ae2e51fbadadf612eb12956032a376
chk $D/integrators/tests/test_price_keys3d.py 477ab6eb84c9971ba35859532e80bff1a2e4349c6d7a3d7d47dd170e4582d1b5
chk $D/ml3d/nnprice.py 5818d33e4e63220d4e4b18ae94859541d2d7397c8a18a2d165b2a5fe0451325f
chk $D/ml3d/models3d.py d3816fd76173b45165199daccda5e27e687931d8d88cbdc50de0cf44f786c4be
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
#SHA-END
$PY -B code/s5_run.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $RES
echo "== stage 0: key coverage  $(date)"
( cd $D && $PY -B integrators/tests/test_price_keys3d.py ) || { echo "== KEY COVERAGE STOP"; exit 6; }
echo "== stage 1: price tables  $(date)"
for c in TGVL_64 KHr_64 SLABprm_64 Q1a_64 H1_64 HOT_64; do
  timeout 30m $PY -B code/s5_cost.py prices --case $c --state mid --nets --out $RES/prices; echo "== prices $c exit $?"
done
for c in TGVL_128 KHr_128 Q1a_128 H1_128 HOT_128; do
  timeout 40m $PY -B code/s5_cost.py prices --case $c --state u0 --nets --out $RES/prices; echo "== prices $c exit $?"
done
echo "== stage 2: recost $RUNS  $(date)"
$PY -B code/s5_cost.py recost --runs $RUNS --prices $RES/prices --out $RES/recost --strict; echo "== recost exit $?"
echo "== stage 3: step profiles  $(date)"
for cm in "TGVL_64 10" "KHr_64 10" "SLABprm_64 10" "Q1a_64 67" "H1_64 113" "HOT_64 200"; do
  set -- $cm
  timeout 30m $PY -B code/s5_cost.py profile --case $1 --scheme rhem3 --M $2 --out $RES/profile; echo "== profile $1 exit $?"
done
echo "== done $(date)"
exit 0

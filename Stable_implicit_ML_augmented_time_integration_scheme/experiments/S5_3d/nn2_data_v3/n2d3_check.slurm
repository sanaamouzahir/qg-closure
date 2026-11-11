#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J n2d3_check
# CPU record check of an assembled NN2 data v3 trainer root, before training (Sanaa 10 Nov).  numpy only, no GPU.
# 1. test_n2d3_check_records.py (tiny synthetic record sets from the real data path; the trainer's loader)
# 2. n2d3_check_records.py over EVERY record of N2CK_ROOT with the trainer's own modules (N2D3_TRAINER_CODE)
# Required exports: S5_CODE_ROOT (this tree), N2CK_ROOT (trainer_root, read only), N2CK_OUT (output dir),
# N2D3_TRAINER_CODE (<trainer tree>/experiments/S5_3d/nn2_retrain_v2/code), N2CK_EXPECT (train=..,select=..,...).
#   sbatch -o $N2CK_OUT/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2CK_ROOT=$R,N2CK_OUT=$O,N2D3_TRAINER_CODE=$TC,N2CK_EXPECT=$E n2d3_check.slurm
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT must be set}
PY=${N2CK_PY:-$MAIN/env/bin/python}
for v in N2CK_ROOT N2CK_OUT N2D3_TRAINER_CODE N2CK_EXPECT; do
  [ -n "${!v:-}" ] || { echo "== STOP: $v is not set"; exit 2; }
done
[ -d "$N2CK_ROOT" ] || { echo "== STOP: N2CK_ROOT=$N2CK_ROOT missing"; exit 2; }
[ -f "$N2D3_TRAINER_CODE/n2v2_data.py" ] || { echo "== STOP: no n2v2_data.py in $N2D3_TRAINER_CODE"; exit 2; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments JAX_PLATFORMS=cpu
mkdir -p "$N2CK_OUT/log"
echo "== n2d3_check  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  host $(hostname)  $(date)"
echo "== root $N2CK_ROOT  trainer code $N2D3_TRAINER_CODE  expect $N2CK_EXPECT  out $N2CK_OUT"
cd "$D/experiments/S5_3d/nn2_data_v3/code"
$PY -B test_n2d3_check_records.py; rt=$?
echo "== test rc $rt  $(date)"
[ $rt = 0 ] || { echo "== STOP: the check's own test failed; the real check is not run"; exit 1; }
$PY -B n2d3_check_records.py --root "$N2CK_ROOT" --trainer-code "$N2D3_TRAINER_CODE" --expect "$N2CK_EXPECT" \
  --workers ${SLURM_CPUS_PER_TASK:-8} --out "$N2CK_OUT"; rc=$?
echo "== CHECK rc $rc  $(date)"
exit $rc

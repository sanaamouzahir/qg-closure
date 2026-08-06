#!/bin/bash
#SBATCH -J nr_nn
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 06:00:00   # mit_normal_gpu hard cap is 6 h
#SBATCH --mem=64G
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
# NN-arm / none-arm a-posteriori rollout on the certified new-system rig.
# Parameters come in through --export (L017: the payload is a tracked .py,
# never a heredoc):
#   MEMBER  absolute member dir
#   ARM     nn | none
#   CKPT    v4-NR bare CNN checkpoint (also used by ARM=none for the
#           identical RunData target path)
#   T0      start time -- MUST be a stored frame time
#   PER     periods
#   OUT     output subdir name under MEMBER
#   EXTRA   optional extra flags (e.g. --certify-frame, --transient-periods 0)
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
mkdir -p slurm_logs
export NR_CODE_SHA=${NR_CODE_SHA:-unset}
echo "[job] $SLURM_JOB_ID $(date -Is) MEMBER=$MEMBER ARM=$ARM OUT=$OUT PER=$PER T0=$T0 EXTRA=$EXTRA"
python nr_nn_run.py --member "$MEMBER" --arm "$ARM" --ckpt "$CKPT" \
  --t-start "$T0" --periods "$PER" --out "$OUT" $EXTRA
echo "[job] done $(date -Is)"

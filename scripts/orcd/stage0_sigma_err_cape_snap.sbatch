#!/bin/bash
# stage0_sigma_err_cape_snap.sbatch -- CAPE rerun of the sigma/residual
# probe WITH per-frame snapshot dumps (Sanaa 2026-08-18e: altered-ratio
# cape joins the prism in the snapshot field figures).
#
# Same job as the cape block of stage0_sigma_err_orcd.sbatch (all 7
# members, so the frozen-noise consistency check re-runs on the pooled
# ID population) plus --snap-times.
#
# --snap-times: (t-t0)/T_shed = 3 and 20 (late time revised from 30 to
# 20, Sanaa 2026-08-18e) with FPCape-const_short's OWN registry values
# (fr_core MEMBERS: t_start=10.35, T_shed=6.3356849003810565 = the run
# meta's mean_shed_period; L004):
#   t(tau=3)  = 29.3570547,  t(tau=20) = 137.0636980
# tau=20 may still exceed the stored record (the short cape run is
# SHORT); the probe scores the NEAREST stored frame and prints the
# actual time.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J s0sigcape scripts/orcd/stage0_sigma_err_cape_snap.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[s0sig] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sig] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_cape_gpres_reg/best.pt \
  --out stage0_sigma_err/cape_reg_best --n-frames 40 \
  --map-members FPCape-const_short \
  --snap-times 29.3570547 137.0636980 \
  --labels ID ID ID ID ID ID OOD \
  --runs "$D/FPCape-const" "$D/FPCape-sine" "$D/FPCape-sine_Phalf" \
         "$D/FPCape-ramp" "$D/FPCape-ou" "$D/FPCape-tel" \
         "$D/FPCape-const_short"

echo "[s0sigC] COMPLETE"

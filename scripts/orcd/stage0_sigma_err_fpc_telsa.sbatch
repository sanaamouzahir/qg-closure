#!/bin/bash
# stage0_sigma_err_fpc_telsa.sbatch -- ISLAND-FIT telS-A snapshot probe
# (Sanaa conference-deck order 2026-09-20): FPC-telS-A scored under the
# island fit THAT HELD IT OUT (piff_fpc_gpres_reg_holdTelSA), with
# per-frame snapshot dumps for the regiongp_snapY/snapM figure pair --
# the one regiongp gap of the telS-A case (plots_IEE_conference MANIFEST).
#
# --snap-times with FPC-telS-A's OWN registry values (fr_core MEMBERS /
# pp_abcd GEOM: t_start=44.550000000000004, T_shed=2.815435513740509 =
# nr_common.mean_shed_period from the run's own meta; L004, never
# re-derived from a Strouhal number):
#   t(tau=3)  = 52.99630654122153
#   t(tau=20) = 100.85871027481019
# The probe scores the NEAREST stored frame and prints the actual time;
# if the record ends before tau=20 the dump lands on the record-max frame
# and the figure file is named by the ACTUAL tau (honest naming, same as
# the cape_ind tau12 precedent -- L010 spirit).
#
# FPC-const and FPC-ou ride along so the L003/L008 frozen-noise
# consistency check has a pooled-ID population (labels auto-resolve:
# both are in this checkpoint's trained_on, telS-A is not -> OOD).
# Precedents 0.939-1.044, band [0.8, 1.25].
# Fresh --out dir so no earlier probe's artifacts are clobbered.
# Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the WSL orcdw relay, NEVER direct, NEVER mseas):
#   sbatch -J s0sigtelSA scripts/orcd/stage0_sigma_err_fpc_telsa.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:30:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[s0sigTA] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sigTA] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt \
  --out stage0_sigma_err/fpc_reg_telsa_snap --n-frames 40 \
  --map-members FPC-telS-A \
  --snap-times 52.99630654122153 100.85871027481019 \
  --runs "$D/FPC-telS-A" "$D/FPC-const" "$D/FPC-ou"

echo "[s0sigTA] COMPLETE"

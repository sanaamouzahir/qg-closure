#!/bin/bash
# stage0_vgp_orcd.sbatch -- UQ Stage 0: epistemic-only (v_GP, likelihood noise
# EXCLUDED) probe of the residual-GP heads on in-distribution vs OOD members.
# Evaluation only: no training, no rollouts, existing checkpoints. CPU (the
# GPUs stay free under the 2-GPU QOS cap).
#
# Submit: sbatch -J s0vgp_sub scripts/orcd/stage0_vgp_orcd.sbatch \
#            runs_piff/piff_sub_gpres_v4nr/best.pt stage0_vgp/sub \
#            "$D/FPSub-sail_3900 $D/FPSub-sail_6000"
#
# Two OPTIONAL environment overrides (sbatch exports the submitting env by
# default, so `S0_N_FRAMES=40 sbatch ...` is enough). Both default to the
# previous behaviour, so existing submit lines are unchanged:
#
#   S0_N_FRAMES  frames scored per member (default 8).
#                A pixel-level AUROC has effective n = the FRAME count, not
#                the pixel count: within-member IQR/median is 0.007-0.057 on
#                a trained kernel, so the pixel curve is a step function.
#                Any run whose readout is an AUROC must therefore pass
#                S0_N_FRAMES=40 or more (UQ_PLAN_OOD R10, measurement
#                contract 1) -- 8 frames cannot resolve better than 1/8.
#   S0_LABELS    space-separated ID/OOD labels, one per run, in --runs order.
#                Required for an ID-vs-OOD readout; omitted = the script's own
#                trained-on/not-trained-on default.
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 3:00:00
#SBATCH -o %x.%j.log

set -e
CKPT="$1"; OUT="$2"; RUNS="$3"; TLO="$4"; THI="$5"
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[stage0] node=$(hostname) ckpt=$CKPT out=$OUT"
echo "[stage0] sha256(stage0_vgp_ood.py)=$(sha256sum stage0_vgp_ood.py | cut -c1-16)"
echo "[stage0] sha256(train_gp_residual.py)=$(sha256sum train_gp_residual.py | cut -c1-16)"
echo "[stage0] sha256(dataset_piff.py)=$(sha256sum dataset_piff.py | cut -c1-16)"

NF="${S0_N_FRAMES:-8}"
EXTRA=""
if [ -n "$TLO" ]; then EXTRA="--t-lo $TLO --t-hi $THI"; fi
if [ -n "$S0_LABELS" ]; then EXTRA="$EXTRA --labels $S0_LABELS"; fi
echo "[stage0] n_frames=$NF labels=${S0_LABELS:-<default>}"
# shellcheck disable=SC2086
python -u stage0_vgp_ood.py --ckpt "$CKPT" --out "$OUT" --device cpu \
       --n-frames "$NF" $EXTRA --runs $RUNS
echo "[stage0] COMPLETE"

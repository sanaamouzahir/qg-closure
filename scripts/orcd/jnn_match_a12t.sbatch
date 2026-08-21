#!/bin/bash
#SBATCH -J jnnA12t
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 36:00:00
#SBATCH -o logs/%x.%j.log
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --mail-user=sanaamz@mit.edu
# ORCD (Engaging, Slurm) port of scripts/sge/jnn_match_a12_job.sh — the
# jnnmatch a12t recipe, byte-identical trainer flags (2026-08-21 hardened:
# trust anchor, rho-hinge, probe-iters 3, premise guard + equal-care score
# are trainer defaults). GPU partition per the ORCD layout memo
# (mit_normal_gpu --gres=gpu:1; diagnostics stay on mit_normal CPU).
# Slurm --mem is required here — the "-l h_vmem ban" is an mseas/SGE rule,
# not portable. NaN policy: the trainer's own 2-consecutive NAN_ABORT
# (exit 9) is in-process; Slurm --mail-type bridges terminal states via
# the mseas orcd_note_relay cron.
#
# PRE-REQS (see the WSL deploy steps / DECISIONS 2026-08-21):
#   ~/qg-closure           repo at branch exp/wiener-conditioning (bundle)
#   ~/qg-env-wiener        venv: torch numpy + editable qg solver package
#   ~/qg-closure/training/data -> ~/qg-data/wiener   (symlink; mirrors the
#       mseas training/data layout: ensemble_N5/, ensemble_N5_7lag/ incl.
#       training_runs/deriv7_cond_local_w31/{best.pt,config.json,
#       eval_by_root_val.csv} and the anchor sweep_dT_* roots)
# Submit from the repo's training/ dir:  cd ~/qg-closure/training &&
#   mkdir -p logs && sbatch ../scripts/orcd/jnn_match_a12t.sbatch

set -euo pipefail
REPO=${WIENER_REPO:-$HOME/qg-closure}
VENV=${WIENER_ENV:-$HOME/qg-env-wiener}
source "$VENV/bin/activate"
cd "$REPO/training"
[ -e data ] || { echo "FATAL: training/data symlink missing (-> ~/qg-data/wiener)"; exit 1; }

RUN=jnn_match_a12t
CK=data/ensemble_N5_7lag/training_runs/deriv7_cond_local_w31/best.pt
BASECSV=data/ensemble_N5_7lag/training_runs/deriv7_cond_local_w31/eval_by_root_val.csv
[ -e "$CK" ] || { echo "FATAL: warm ckpt $CK missing"; exit 1; }
[ -e "$BASECSV" ] || { echo "FATAL: trust baseline $BASECSV missing"; exit 1; }

# L017 provenance stamp: repo sha + byte-hash of the load-bearing payloads
# + the warm ckpt, recorded next to the run before anything trains.
mkdir -p data/ensemble_N5_7lag/training_runs
STAMP="data/ensemble_N5_7lag/training_runs/${RUN}_PROVENANCE_${SLURM_JOB_ID:-manual}.txt"
{ echo "host=$(hostname)  slurm_job=${SLURM_JOB_ID:-manual}  date=$(date -Is)"
  echo "repo_sha=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo 'no-git (bundle checkout?)')"
  sha256sum train_deriv_rollout.py rollout_aposteriori.py model_cond_local.py \
            model_deriv_closure.py wiener_certificate.py deriv_dataset.py \
            accept_ft_gate.py "$CK" "$BASECSV"
} > "$STAMP"
echo "[provenance] $STAMP"

python -u train_deriv_rollout.py \
  --deep-roots \
    data/ensemble_N5/FRC-kf4/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-256/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b0/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b05/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b075/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b1/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b2/forced_turbulence_dT_5em3 \
  --strides 1,2,3 --init-ckpt "$CK" \
  --epochs 20 --lr 5.0e-5 \
  --vn-mode jnnmatch --vn-lambda 10 --vn-single-slot --vn-developed-steps 15 \
  --vn-probe-iters 3 --vn-rho-hinge 1.0 \
  --anchor-lambda 1.2 --anchor-mode trust --anchor-trust-tol 0.10 \
  --run-name "$RUN"
echo "[jnn_match] TRAINER EXIT $?"

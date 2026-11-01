#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=400G                  # the largest part (NN2 retrain train stage, ~255 GB peak); fbs 128G, cond3d 64G
#SBATCH --time=24:00:00
#SBATCH --requeue                   # ended parts are skipped (status markers), the running part resumes by its own markers
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (pack_parts.sh trap)
#SBATCH -J pack3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/pack_fbs_n2rt/run_20261101/log/%x.%j.log
#SBATCH --open-mode=append
# ONE job running three already-built 3-D jobs back to back, each fully independent (1 Nov 2026):
#   1 fbs     fallback study (spec FALLBACK_STUDY_3D_spec v1, tree 6e6a7660, ~1 GPU-h)
#   2 cond3d  conduction sweep (spec CONDUCTION_SWEEP_3D_spec v1, fixed tree, ~5-6 GPU-h; its finished stages skipped)
#   3 n2rt    NN2 retrain (spec NN2_RETRAIN_3D_spec v1, tree 1191d67f, ~20.4 GPU-h)
# Parts, trees and pins: code/pack_parts.tsv.  Each part = its own job script run as sbatch would run it (its gates, its
# stages), output appended to its usual log dir.  A failed part is logged and the next one runs.  Total ~27-28 h > the
# 24 h limit: the job requeues itself 15 min before the limit; ended parts are skipped, the running part resumes.
# PREPARED; submitted by the launcher:
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/pack_fbs_n2rt/run_20261101/log
#   cd <pack tree>/experiments/S5_3d/pack_fbs_n2rt && sbatch pack.slurm
# Dry run (login node; every part's dry run, no writes): cd <pack tree>/experiments/S5_3d/pack_fbs_n2rt && DRYRUN=1 bash pack.slurm
# Pins: python -B code/pack_stamp.py (restamp) / --check.
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
RUN=$MAIN/experiments/S5_3d/pack_fbs_n2rt/run_20261101
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
TABLE=$HERE/code/pack_parts.tsv
echo "== pack3d  dir $HERE  run $RUN"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
[ -f "$HERE/pack.slurm" ] && cmp -s "$0" "$HERE/pack.slurm" || { echo "== STOP the running script is not $HERE/pack.slurm (submit from that dir)"; exit 4; }
PACK_SI=$(cd "$HERE/../../.." && pwd)
if [ -f "$PACK_SI/DEPLOY_MANIFEST.sha256" ]; then
  (cd "$PACK_SI" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256) || { echo "== STOP pack tree $PACK_SI differs from its manifest"; exit 4; }
  PC=$(head -1 "$PACK_SI/DEPLOY_COMMIT.txt" | cut -c8-15)
  [ "$(basename "$(dirname "$PACK_SI")")" = "$PC" ] || { echo "== STOP pack tree dir $(dirname "$PACK_SI") is not s5_trees/$PC (its DEPLOY_COMMIT.txt)"; exit 4; }
  echo "== pack tree ok  $PACK_SI  ($(head -1 "$PACK_SI/DEPLOY_COMMIT.txt"))"
elif [ -z "$DRY" ]; then
  echo "== STOP $PACK_SI is not a deployed tree (no DEPLOY_MANIFEST.sha256)"; exit 4
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (pack_fbs_n2rt/code/pack_stamp.py)
chk $HERE/code/pack_parts.sh 4a32d458bc30703e94d33f7267ae8fda1e7f568725d30a0f80891b3a957a8b0e
chk $HERE/code/pack_parts.tsv 3e375a63e0ad95ac1b0abc41ecc847c60548866dd5f981b5f890478bb1c4c599
#SHA-END
[ "$NG" -ge 2 ] || { echo "== STOP only $NG file gates (restamp: python -B code/pack_stamp.py)"; exit 4; }
source "$HERE/code/pack_parts.sh"
exit $rc

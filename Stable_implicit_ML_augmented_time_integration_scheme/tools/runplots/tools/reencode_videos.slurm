#!/bin/bash
#SBATCH -J rp_reencode
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/logs/runplots/slurm/%x_%j.out
# usage: sbatch reencode_videos.slurm [--group-meeting] [--skip <run_dir> ...]
# Re-encodes all runs' mp4s at runplots VIDEO_FPS from the existing frames (reencode_videos.py); CPU only.
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
source $BASE/tools/runplots/tools/plotenv.sh
echo "host $(hostname)  start $(date -Is)  args: $*"
sha256sum $BASE/tools/runplots/*.py $BASE/tools/runplots/tools/reencode_videos.py
python $BASE/tools/runplots/tools/reencode_videos.py $BASE/experiments "$@"
rc=$?
echo "exit $rc  end $(date -Is)"
exit $rc

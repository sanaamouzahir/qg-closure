#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -J vmt0_dry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/logs/%x.%j.log
# CPU dry run of vmt0.slurm: gates, inputs, plan, tests on the real inputs (IC vs stored t = 0, synthetic render),
# plot venv + ffmpeg; stops before the GPU check.  No jax, no GPU.
#   cd <code tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<code tree> vmt0_dry.slurm
export DRYRUN=1
exec bash "$S5_CODE_ROOT/experiments/S5_3d/plots_vorticity_samples/vmt0_body.sh"

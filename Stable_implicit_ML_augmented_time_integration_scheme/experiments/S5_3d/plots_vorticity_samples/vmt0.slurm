#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207   # node3006: CUDA init fails (memory orcd-bad-node3006); node4207 excluded by order
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue                     # preempted / requeued: each case resumes (pre-run frames, render markers)
#SBATCH --signal=B:USR1@300           # 5 min before the limit the job requeues itself (trap in the body)
#SBATCH -J vmt0
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/logs/%x.%j.log
#SBATCH --open-mode=append
# Vorticity movies from t = 0 (Kelvin-Helmholtz, Taylor-Green, weak heater): the RK3 runs t = 0 -> window start with the
# long runs' solver, the continuity record at the window start, then the combined movies.  Body: vmt0_body.sh.
#   cd <code tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<code tree> vmt0.slurm
exec bash "$S5_CODE_ROOT/experiments/S5_3d/plots_vorticity_samples/vmt0_body.sh"

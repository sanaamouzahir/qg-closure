#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -J p1cmp
#SBATCH --exclude=node3006,node4207
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/p1/p1cmp.%j.log
D=/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/p1
R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj2/json/halves_fullT_vs_ark3_3d/runs
$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python -I -B $D/p1_compare.py $R $D/out

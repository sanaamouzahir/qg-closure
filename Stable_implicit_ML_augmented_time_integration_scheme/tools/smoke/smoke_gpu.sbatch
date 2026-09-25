#!/bin/bash
#SBATCH -J jaxsmoke
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/logs/smoke/%x.%j.log
# GPU smoke test for the JAX-Fluids + jax_fvm install (2026-09-23).
# Layout (restructure 2026-09-25, was smoke/): scripts in tools/smoke/, log + pip freeze in logs/smoke/.
# Slurm does not create the -o directory: mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/logs/smoke first.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
mkdir -p logs/smoke
echo "== host $(hostname)  $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv
echo "== provenance"; sha256sum tools/smoke/*
git -C JAXFLUIDS log -1 --format="JAXFLUIDS %H"; git -C jax_fvm log -1 --format="jax_fvm %H"
$PY -m pip freeze > logs/smoke/pip_freeze.$SLURM_JOB_ID.txt
echo "== jax"; $PY -c "import jax; print(jax.__version__, jax.devices(), jax.default_backend())"
echo "== jaxfluids"; $PY tools/smoke/smoke_jaxfluids.py; r1=$?
echo "== jax_fvm";   $PY tools/smoke/smoke_jax_fvm.py;   r2=$?
echo "== RESULT jaxfluids=$r1 jax_fvm=$r2"

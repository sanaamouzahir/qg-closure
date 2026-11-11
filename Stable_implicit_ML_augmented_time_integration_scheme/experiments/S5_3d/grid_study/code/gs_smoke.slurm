#!/bin/bash
# Grid study SMOKE (resolution lane, 11 Nov 2026): wiring, guard, outputs, and MEASURED step wall + peak GPU memory at
# 32^3 / 64^3 / 128^3 for the feasibility numbers.  Short partial runs only (except TGV 32^3, complete).
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> gs_smoke.slurm
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207,node4203,node1319
#SBATCH -J gs_smoke
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
unset XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$GS_TREE/experiments S5_SOLVE_TOL=1e-12
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
OUT=/orcd/pool/005/sanaamz/S5_3d/grid_study/smoke_${SLURM_JOB_ID}
mkdir -p "$OUT"
echo "== host $(hostname) commit ${GS_COMMIT:-unset}"; sha256sum "$GS_CODE"/*.py
nvidia-smi --query-gpu=name,memory.total --format=csv
G="$PY -B $GS_CODE/grid_study.py run --out $OUT"
$G --case TGV --N 32;                                   echo "rc TGV32 full $?"
$G --case TGV --N 32 --dt-factor 0.5 --max-steps 40;    echo "rc TGV32 dt/2 partial $?"
mkdir -p "$OUT/guard" && $PY -B $GS_CODE/grid_study.py run --out "$OUT/guard" --case TGV --N 32 --nan-at 25 --max-steps 60
echo "rc guard test (expect 3) $?"
$G --case KH --N 32 --max-steps 60;                     echo "rc KH32 partial $?"
$G --case TGC --N 32 --max-steps 60;                    echo "rc TGC32 partial $?"
$G --case TGV --N 64 --max-steps 40;                    echo "rc TGV64 partial $?"
$G --case KH --N 128 --max-steps 24;                    echo "rc KH128 partial $?"
$G --case TGC --N 128 --max-steps 24;                   echo "rc TGC128 partial $?"
$PY -B $GS_CODE/modified_wavenumber.py "$OUT/modified_wavenumber" > /dev/null; echo "rc modwave $?"
echo "== END"

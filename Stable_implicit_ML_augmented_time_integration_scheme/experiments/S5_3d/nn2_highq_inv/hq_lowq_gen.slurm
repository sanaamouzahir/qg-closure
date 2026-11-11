#!/bin/bash
#SBATCH -J hq_lowq
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node3006,node4207,node4203,node4106
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv/log/hq_lowq.%j.log
# Addition 1 (11 Nov): out-of-loop records with clean q in (0.2, 0.4), the existing generator of the data tree de0630ca
# (n2d3), useful window patched in memory only; 2 steps per rung, 4 lanes on one GPU (resumable per step), then assemble.
set -u
B=/orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
export S5_CODE_ROOT=/home/sanaamz/s5_trees/de0630ca/Stable_implicit_ML_augmented_time_integration_scheme
# ---- the generator's environment (n2d3_body.sh of the data tree, verbatim)
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$S5_CODE_ROOT/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$S5_CODE_ROOT/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1 LTJ_JOB=2
export G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2
export G10P_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2
export N2D3_OUT=$B/run_lowq N2D3_P=4
mkdir -p $N2D3_OUT/log
echo "host $(hostname) start $(date -u)"; sha256sum $B/code/hq_lowq_gen.py
( cd $S5_CODE_ROOT && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/nn2_data_v3/code/n2d3*.py )
cd $S5_CODE_ROOT
$PY -B $B/code/hq_lowq_gen.py list --per-rung 2
for C in KHr_64 TGVL_64; do for L in 0 1; do
  N2D3_WID=${C}_$L $PY -B $B/code/hq_lowq_gen.py lane --case $C --lane $L --nlanes 2 --per-rung 2 \
     > $N2D3_OUT/log/lane_${C}_$L.$SLURM_JOB_ID.log 2>&1 &
done; done
wait
ls $N2D3_OUT/steps | wc -l; ls $N2D3_OUT/steps/*/DONE.json | wc -l
$PY -B $B/code/hq_lowq_gen.py assemble; echo "assemble rc $?"
echo "end $(date -u)"

#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2sf_nkdiag
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry/n2sf_nkdiag.%j.log
# Test only (CPU): why the Newton-Krylov target solve stalls on the dry toy at dt = 10 h_RK3 (code/n2sf_nk_diag.py).
#   sbatch --export=ALL,S5_CODE_ROOT=<tree> n2sf_nk_diag.slurm
set -u
D=${S5_CODE_ROOT:?}
ND=$D/experiments/S5_3d/nn2_smoothflux_retrain
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry/wnk_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== n2sf NK diagnostic on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export N2SF_OUT=$W/out N2SF_POOL=$W/pool N2SF_PRICE_ROOT=$W/prices N2SF_SRC_OUT=$W/src_out N2SF_SRC_WORK=$W/src_work
export FOC_LASTFIELD=$W/lf LTJ_MON=$W/mon LTJ_DUMP=$W/dump
export N2SF_DRY=1 N2SF_DRY_WINDOW=60 N2SF_DRY_STEPS=6
mkdir -p $W/out $W/pool $W/src_out $W/src_work $W/prices
cd "$D"
$PY -B $ND/code/n2sf_dry_pieces.py dryprep > $W/dryprep.log 2>&1; echo "== dryprep rc $?"
$PY -B $ND/code/n2sf_dry_pieces.py seed > $W/seed.log 2>&1; echo "== seed rc $?"
$PY -B $ND/code/n2sf_nk_diag.py gen --phase out --case TGV16 2>&1 | tee $W/nk_diag.log | grep -E "\[nk_diag\]|REFUSED|Traceback|tree check"
echo "== diagnostic rc ${PIPESTATUS[0]} $(date); full log $W/nk_diag.log"

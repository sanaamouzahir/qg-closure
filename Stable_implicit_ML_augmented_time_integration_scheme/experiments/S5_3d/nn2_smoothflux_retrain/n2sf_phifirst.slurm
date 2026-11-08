#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2sf_phifirst
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry/n2sf_phifirst.%j.log
# CPU smoke (no GPU): Phi-first with a real net at the first full-step attempt after a fallback (rhem3 preset g10s), TGV16 toy.
#   sbatch --export=ALL,S5_CODE_ROOT=<tree> n2sf_phifirst.slurm      (optional: N2SF_PF_NET=<model dir>, N2SF_PF_SHA=<full sha>)
set -u
D=${S5_CODE_ROOT:?}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0
cd "$D"
echo "== n2sf phi-first smoke on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
$PY -B $D/experiments/S5_3d/nn2_smoothflux_retrain/code/n2sf_phifirst_smoke.py \
    ${N2SF_PF_NET:+--net $N2SF_PF_NET} ${N2SF_PF_SHA:+--sha $N2SF_PF_SHA}
echo "== rc $? $(date)"

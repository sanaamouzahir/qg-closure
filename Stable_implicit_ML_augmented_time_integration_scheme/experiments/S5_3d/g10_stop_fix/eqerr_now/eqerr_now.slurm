#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH -J eqerr_now
#SBATCH --open-mode=append
# CPU job (no GPU, no jax): equal error of the g10 rows (new rule g10s_plain, old rule g10_plain) against the STORED
# competitor runs only.  sbatch -o <OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree> eqerr_now.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
export JAX_PLATFORMS=cpu
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
OUT=${EQN_OUT:-$MAIN/experiments/S5_3d/g10_stop_fix/eqerr_now/out}
PRICE_HQ=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d   # job 27564772 tables (read only)
PRICE_LQ=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/prices/run_ltj1t                                       # lean job 1's L40S tables (read only)
mkdir -p "$OUT/log"
echo "== eqerr_now on $(hostname) $(date)  job ${SLURM_JOB_ID:-none}  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))  out $OUT"
cd "$D"
$PY -B $D/experiments/S5_3d/g10_stop_fix/eqerr_now/eqerr_now.py --out "$OUT" --price-root-hq "$PRICE_HQ" --price-root-lq "$PRICE_LQ"
rc=$?
echo "== eqerr_now rc $rc  $(date)"
exit $rc

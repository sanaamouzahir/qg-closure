#!/bin/bash
#SBATCH -J e1audit
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x.%j.log
# E1 step 1: CPU audit of the wrapper + jet at 16^3 (no GPU needed).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== $(hostname) $(date)"; sha256sum *.py *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python audit_jet.py; echo "== exit $?"

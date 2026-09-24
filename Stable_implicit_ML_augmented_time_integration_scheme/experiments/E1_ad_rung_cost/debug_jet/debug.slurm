#!/bin/bash
#SBATCH -J e1jetdbg
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x.%j.log
# jet scalar-vs-array debug: locate the offending rule, then verify the fix. CPU only.
set -u
D=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost/debug_jet
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== $(hostname) $(date)"; sha256sum *.py
echo "===== find_prim"
$D/env/bin/python find_prim.py; echo "== find_prim exit $?"
echo "===== test_fix"
$D/env/bin/python test_fix.py; echo "== test_fix exit $?"
echo "== done $(date)"

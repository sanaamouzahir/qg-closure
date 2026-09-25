#!/bin/bash
#SBATCH -J e1jetdbg
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/debug/jet_min_rule/logs/%x.%j.log
# restructure 2026-09-25 (was debug_jet/): E1 modules from ../../code, setups from ../../setup; mkdir -p logs before sbatch.
# jet scalar-vs-array debug: locate the offending rule, then verify the fix. CPU only.
set -u
D=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost/debug/jet_min_rule
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== $(hostname) $(date)"; sha256sum *.py
echo "===== find_prim"
$D/env/bin/python find_prim.py; echo "== find_prim exit $?"
echo "===== test_fix"
$D/env/bin/python test_fix.py; echo "== test_fix exit $?"
echo "== done $(date)"

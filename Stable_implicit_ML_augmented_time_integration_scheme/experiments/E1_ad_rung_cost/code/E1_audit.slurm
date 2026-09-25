#!/bin/bash
#SBATCH -J e1audit
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/results/audit/logs/%x.%j.log
# Layout (restructure 2026-09-25): cwd = code/; setup JSONs in ../setup/; audit.json -> ../results/audit/tables/.
# Slurm does not create the -o directory:  mkdir -p ../results/audit/logs  first.
# E1 step 1: CPU audit of the wrapper + jet at 16^3 (no GPU needed).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== $(hostname) $(date)"; sha256sum *.py ../setup/*.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python audit_jet.py; echo "== exit $?"

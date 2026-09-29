#!/bin/bash
#SBATCH -J conv_plots
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/convergence_plots/logs/%x_%j.out
# Convergence plots from EXISTING data (Sanaa 2026-09-28).  CPU only.  Writes only below experiments/convergence_plots/.
# usage: sbatch run_conv.slurm [grid|step|grids_rp|all]
export PYTHONPATH=${PYTHONPATH:-}
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
CODE=$BASE/experiments/convergence_plots/code
OUT=$BASE/experiments/convergence_plots
cd $CODE
WHAT=${1:-all}
echo "host $(hostname) start $(date -Is) what=$WHAT"
sha256sum $CODE/*.py $BASE/tools/runplots/*.py
rc=0
if [ "$WHAT" = grid ] || [ "$WHAT" = all ]; then
  python grid_plots.py || rc=1
fi
if [ "$WHAT" = step ] || [ "$WHAT" = all ]; then
  python step_plots.py || rc=1
fi
if [ "$WHAT" = grids_rp ] || [ "$WHAT" = all ]; then
  # A3: runplots --grids radial profile overlays for the P1/P2 grid-tested cases without them (Q10 already has them)
  P2=$BASE/experiments/P2_point_explosion/cases
  P1=$BASE/experiments/P1_hotspots_thermal_wave/cases
  for c in blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3 blast_g1.667_kappa0.216T1_mu1e-6_T01e-3 \
           blast_g1.25_kappa0.216T3_mu1e-6_T01e-3 blast_g1.667_kappa0.216T3_mu1e-6_T01e-3 blast_g1.667_kappa0_mu1e-6_T01e-3; do
    python -m runplots.make_plots --grids $OUT/grid/$c $P2/$c/runs/N64_t1.2 $P2/$c/runs/N128_t1.2 || rc=1
  done
  c=hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7
  python -m runplots.make_plots --grids $OUT/grid/$c $P1/$c/runs/N64_t2.0 $P1/$c/runs/N128_t2.0 || rc=1
fi
echo "exit $rc end $(date -Is)"
exit $rc

#!/bin/bash
#SBATCH -J rp_check
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/logs/runplots/slurm/%x_%j.out
# check_plots regression over every P1/P2 run that has plots/ (one line per run), the P1 and P2 family roots
# (definitions + layout), and optionally grid-comparison plots roots (make_plots --grids output).  Read-only.
# usage: sbatch check_all.slurm [<grids plots root> ...]          (absolute paths)
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
source $BASE/tools/runplots/tools/plotenv.sh
cd $BASE
echo "host $(hostname)  start $(date -Is)  args: $*"
sha256sum tools/runplots/*.py tools/runplots/tools/check_plots.py
RUNS=$(ls -d experiments/P1_*/cases/*/runs/*/plots experiments/P2_*/cases/*/runs/*/plots | xargs -n1 dirname)
OUT=$(python tools/runplots/tools/check_plots.py $RUNS); rc=$?
echo "$OUT"
echo "== runs: $(echo "$OUT" | grep -cE '^\S+ +PASS ')/$(echo "$RUNS" | wc -w) PASS (rc $rc)"
echo "== family roots"
python tools/runplots/tools/check_plots.py --family experiments/P1_hotspots_thermal_wave experiments/P2_point_explosion; echo "family rc $?"
for g in "$@"; do
  echo "== grids root $g"
  python tools/runplots/tools/check_plots.py --grids "$g"; echo "grids rc $?"
done
echo "end $(date -Is)"

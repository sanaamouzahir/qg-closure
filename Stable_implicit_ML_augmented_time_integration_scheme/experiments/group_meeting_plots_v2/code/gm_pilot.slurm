#!/bin/bash
#SBATCH -J gmv2_pilot
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v2/pilot_conventions/logs/%x_%j.out
# Pilot of the 2026-09-30 plot conventions on ONE folder (Q1 heater, N128 re-run).  CPU only.  Code: code_pilot/ (the
# production code/ is untouched, so queued production plot jobs keep the old conventions).  Output: pilot_conventions/.
#   usage: sbatch gm_pilot.slurm conv|anim|all
set -u
MODE=${1:-all}
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
GMV=$BASE/experiments/group_meeting_plots_v2
CODE=$GMV/code_pilot
export GM_OUT_BASE=$GMV/pilot_conventions
CASE=blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3
GM=${CASE}__N128_t1.2
OUT=$GM_OUT_BASE/$GM
RR=$GMV/reruns/cases/$CASE/runs
A64=$BASE/experiments/P2_point_explosion/cases/$CASE/runs/N64_t1.2
GL=$BASE/experiments/convergence_plots/grid/$CASE/png/grid_law_Q1.png
mkdir -p $OUT/convergence $OUT/json
echo "host $(hostname) start $(date -Is) mode $MODE"
sha256sum $CODE/*.py $CODE/animplots/*.py
cd $CODE
fail=0
if [ "$MODE" = conv ] || [ "$MODE" = all ]; then
  python gm_stepconv.py --case Q1 --run-dir $A64 --out $OUT/convergence || fail=1
  python gm_gridconv.py --runs $RR/N64_t1.2 $RR/N128_t1.2 --lane Q1 --out $OUT/convergence || fail=1
  cp $GL $OUT/convergence/grid_law_Q1.png && [ "$(sha256sum < $GL)" = "$(sha256sum < $OUT/convergence/grid_law_Q1.png)" ] || fail=1
fi
if [ "$MODE" = anim ] || [ "$MODE" = all ]; then
  python gm_run.py $RR/N128_t1.2 $GM || fail=1
fi
bad=$(find $OUT -path "$OUT/json" -prune -o -type f ! -name "*.png" ! -name "*.mp4" -print)
[ -z "$bad" ] || { echo "unexpected non-PNG/mp4 files: $bad"; fail=1; }
echo "exit $fail end $(date -Is)"
exit $fail

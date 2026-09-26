#!/bin/bash
# Staging test of the stable-tangent code paths on CPU (E2_ALLOW_CPU_TEST; store results_stagetest; never results/).
# Run from code_staging/:  sbatch -J e2_stage -t 03:00:00 run_py_cpu.slurm ... is not usable for a shell loop, so:
#   sbatch -J e2_stage -t 03:00:00 -p mit_normal -c 16 --mem=64G -o ../logs/slurm/%x.%j.log stage_test.sh
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code_staging
export E2_RESULTS_DIR=results_stagetest E2_ALLOW_CPU_TEST=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname) $(date)"; sha256sum *.py
for G in "M0|H1|64" "M0|B1|64"; do $D/env/bin/python e2_worker.py --group "$G"; echo "== rc $? $G"; done
for G in "M1|B1|128|G|on" "M2iST|B1|128|A|on" "M2iiST|B1|128|E|off" "M3ST|B1|128|C|on" "M3|B1|128|V|on"; do
  $D/env/bin/python e2_worker.py --group "$G" --grid-override 64; echo "== rc $? $G"; done
$D/env/bin/python dump_entries.py results_stagetest
echo "== done $(date)"

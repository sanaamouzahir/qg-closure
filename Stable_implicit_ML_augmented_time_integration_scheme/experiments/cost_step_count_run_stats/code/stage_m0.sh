#!/bin/bash
# Staging rerun of the M0 pre-flight only (CPU; E2_ALLOW_CPU_TEST; store results_stagetest2).  From code_staging/:
#   sbatch -J e2_stage0 -t 02:00:00 -p mit_normal -c 16 --mem=64G -o ../logs/slurm/%x.%j.log stage_m0.sh
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code_staging
export E2_RESULTS_DIR=results_stagetest2 E2_ALLOW_CPU_TEST=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
sha256sum m_stable.py e2_weno_tangent.py
for G in "M0|H1|64" "M0|B1|64"; do $D/env/bin/python e2_worker.py --group "$G"; echo "== rc $? $G"; done

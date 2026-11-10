#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -J vmrl
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_relabel_20261110/logs/%x.%j.log
# Re-render (10 Nov, canvas-number fix: vorticity_samples.num) from EXISTING saved states only; no simulation, CPU only.
#   from t = 0: Taylor-Green, weak heater   (run_lrf + vorticity_movies_from_t0_20261109/pre_runs, read only)
#   long window: hot conduction bump        (run_lrf, read only; its frames printed t = 2.423e-06 and a raw 1e-5 offset)
# Inputs are never written; output goes to a NEW root.
#   cd <tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<tree> vmrl.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}/experiments/S5_3d/plots_vorticity_samples/code
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
LRF=/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf
PRE=/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/pre_runs
W=/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_relabel_20261110
export PATH=$MAIN/env_plots/bin:$PATH MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(hostname) $(date) job ${SLURM_JOB_ID:-none}  tree $S5_CODE_ROOT ($(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null))"
sha256sum $D/vorticity_samples.py $D/vorticity_movies.py $D/vortfull_movies.py $D/test_canvas_numbers.py
command -v ffmpeg >/dev/null || { echo "== STOP: no ffmpeg"; exit 4; }
cd $D
rc=0
echo "== test_canvas_numbers"; python -B test_canvas_numbers.py || { echo "== STOP: canvas-number test failed"; exit 3; }
echo "== from t = 0: Taylor-Green, weak heater"
python -B vortfull_movies.py $LRF $PRE $W/from_t0 --workers 15 --cases TGVL_64,Q1a_64 || rc=$?
echo "== long window: hot conduction bump"
python -B vorticity_movies.py $LRF $W/long_window --workers 15 --cases HOT_64 || rc=$?
echo "== done $(date) rc $rc"
exit $rc

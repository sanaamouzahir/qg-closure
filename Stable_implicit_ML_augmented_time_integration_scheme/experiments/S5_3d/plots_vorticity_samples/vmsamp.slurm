#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -J vmsamp
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_samples_new_renderer_20261110/logs/%x.%j.log
# SAMPLES of the fixed renderer (10 Nov): stills + 10 s clips from EXISTING saved states only; no simulation, CPU only.
# Taylor-Green high q and weak heater from t = 0 (pre_runs + run_lrf); KH, strong heater, hot bump long windows (run_lrf).
# Inputs are read only; output goes to a NEW root.
#   cd <tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<tree> vmsamp.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}/experiments/S5_3d/plots_vorticity_samples/code
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
LRF=/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf
PRE=/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/pre_runs
W=/orcd/pool/005/sanaamz/S5_3d/vorticity_samples_new_renderer_20261110
export PATH=$MAIN/env_plots/bin:$PATH MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(hostname) $(date) job ${SLURM_JOB_ID:-none}  tree $S5_CODE_ROOT ($(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null))"
sha256sum $D/vorticity_samples.py $D/vortsamples.py $D/vorticity_movies.py $D/test_renderer_spec.py $D/test_canvas_numbers.py
command -v ffmpeg >/dev/null || { echo "== STOP: no ffmpeg"; exit 4; }
cd $D
echo "== tests"
python -B test_renderer_spec.py || { echo "== STOP: renderer spec test failed"; exit 3; }
python -B test_canvas_numbers.py || { echo "== STOP: canvas-number test failed"; exit 3; }
rc=0
for c in TGVL_64 Q1a_64 H1_64 HOT_64 KHr_64; do
  echo "== $c $(date)"
  python -B vortsamples.py $LRF $PRE $W/$c --workers 15 --cases $c || rc=$?
done
echo "== done $(date) rc $rc"
exit $rc

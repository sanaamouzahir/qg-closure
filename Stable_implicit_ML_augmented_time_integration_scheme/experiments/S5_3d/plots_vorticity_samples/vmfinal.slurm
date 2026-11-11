#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue                     # resumable: per-movie done markers
#SBATCH -J vmfinal
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110/logs/%x.%j.log
#SBATCH --open-mode=append
# The final movies of the 7 cases (Sanaa, final spec 10 Nov), CPU only, from saved states (no simulation): submitted with
# --dependency=afterok:<vmark3 job> (the ARK3 states of KH and the low-q Taylor-Green).  CPU ONLY (no
# GPU requested).  One solver per movie (11 Nov fix); every join gated (seam_gate, factor 10: refused -> not rendered,
# FAILED_<movie>.json, rc 3; the weak heater's join is recorded and WAIVED by Sanaa's order).  Inputs read only.  Output: $W/movies/<case folder>/ (the 9 Nov final/ is untouched).
#   cd <tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --dependency=afterok:<id> --export=ALL,S5_CODE_ROOT=<tree> vmfinal.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}/experiments/S5_3d/plots_vorticity_samples/code
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
P=/orcd/pool/005/sanaamz/S5_3d
W=$P/vorticity_movies_final_20261110
export PATH=$MAIN/env_plots/bin:$PATH MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(hostname) $(date) job ${SLURM_JOB_ID:-none} restarts ${SLURM_RESTART_COUNT:-0}  tree $S5_CODE_ROOT ($(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null))"
sha256sum $D/vorticity_samples.py $D/vortsamples.py $D/vortfinal.py $D/vorticity_movies.py $D/seam_gate.py
command -v ffmpeg >/dev/null || { echo "== STOP: no ffmpeg"; exit 4; }
cd $D
for t in test_renderer_spec.py test_canvas_numbers.py test_vmfinal.py; do
  python -B $t > $W/logs/${t%.py}.${SLURM_JOB_ID:-x}.log 2>&1 || { echo "== STOP: $t failed"; tail -5 $W/logs/${t%.py}.${SLURM_JOB_ID:-x}.log; exit 3; }
  echo "== $t: $(tail -1 $W/logs/${t%.py}.${SLURM_JOB_ID:-x}.log)"
done
python -B vortfinal.py $W/movies --workers 31 \
  --lrf $P/long_rk3_flow/run_lrf --pre $P/vorticity_movies_from_t0_20261109/pre_runs --ark3 $W/ark3 \
  --shc-ref $P/strong_heater_const/work/run_shc/reference/SHC_64 \
  --shc-start $P/strong_heater_const/work/run_shc/reference_start/SHC_64 \
  --shc-stock $P/strong_heater_const/cases/run_shc/SHC_64/stock/h4_000000.npy \
  --shv-ref $P/lean_two_jobs/work/run_ltj1t/reference/SHV_64 \
  --shv-start $P/lean_two_jobs/work/run_ltj1t/reference_start/SHV_64 \
  --shv-stock $P/lean_two_jobs/cases/run_ltj1t/SHV_64/stock/h4_000000.npy
rc=$?
echo "== done $(date) rc $rc"
exit $rc

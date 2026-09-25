# source'd by the runplots Slurm jobs: plot venv + ffmpeg on PATH (imageio-ffmpeg's bundled binary, linked as env_plots/bin/ffmpeg)
# Layout (restructure 2026-09-25): the package is tools/runplots/, so tools/ goes on PYTHONPATH (python -m runplots.make_plots).
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PATH=$BASE/env_plots/bin:$PATH
export MPLBACKEND=Agg
export PYTHONPATH=$BASE/tools:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

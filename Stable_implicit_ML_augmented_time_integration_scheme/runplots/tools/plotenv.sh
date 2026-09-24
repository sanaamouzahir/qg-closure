# source'd by the runplots Slurm jobs: plot venv + ffmpeg on PATH (imageio-ffmpeg's bundled binary, linked as env_plots/bin/ffmpeg)
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PATH=$BASE/env_plots/bin:$PATH
export MPLBACKEND=Agg
export PYTHONPATH=$BASE/runplots:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

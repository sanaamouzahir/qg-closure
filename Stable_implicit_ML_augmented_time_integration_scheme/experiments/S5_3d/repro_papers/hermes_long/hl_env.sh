# hl_env.sh -- sourced AFTER repro_env.sh (pool guard, faulthandler, manifest check, PY, JAX cache).  Adds the truth
# campaign's own environment (truth_split.slurm of job 28861221): the S5 tree 611337bb (home), the main experiments
# (home), S5_SOLVE_TOL 1e-12, deterministic XLA ops, the three PYTHONPATH dirs in the truth's order, and the deployed
# truth code (scratch; every module sha-checked against the git blobs of the truth commit 4a180575).
SCR_HL=/orcd/scratch/orcd/010/sanaamz/repro_papers/hermes_long
export HL_GS_CODE=${HL_GS_CODE:-/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split/code_9a86ade3}
( cd "$HL_GS_CODE" && sha256sum -c --quiet "$REPRO_CODE/hermes_long/TRUTH_CODE.sha256" ) \
  || { echo "== STOP: truth code sha (HL_GS_CODE=$HL_GS_CODE)"; exit 2; }
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export PYTHONPATH="$PYTHONPATH:$GS_TREE/experiments/S5_3d/smooth_flux_cmp/code:$GS_TREE/experiments/S5_3d/code:$GS_TREE:$HL_GS_CODE"
export HL_TRUTH_SCALARS=$SCR_HL/truth_scalars
export HL_TRUTH_RUNINFO_DIR=/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split/split_small/truth_runs
( cd "$HL_TRUTH_SCALARS" && sha256sum -c --quiet SHA256SUMS ) || { echo "== STOP: staged truth scalars sha"; exit 2; }
echo "== hl env: truth code $HL_GS_CODE (sha ok) tree $GS_TREE solve tol $S5_SOLVE_TOL truth scalars ok"

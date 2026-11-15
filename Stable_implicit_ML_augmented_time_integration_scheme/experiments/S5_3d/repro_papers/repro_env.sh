# repro_env.sh -- sourced by every repro_*.slurm AFTER the start line.  Pool-free startup (standing rule 13 Nov): code
# from the sha-checked scratch deploy ($REPRO_CODE), python + JAX-Fluids from the home venv, JAX cache on scratch, pool
# guard (sitecustomize of tree 49390bf0, sha 8ab4aac3...) + faulthandler watchdog (600 s) via PYTHONPATH.
: "${REPRO_CODE:?REPRO_CODE}"
SCR=/orcd/scratch/orcd/010/sanaamz/repro_papers
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
GUARD_DIR=$HOME/s5_trees/49390bf0/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_inloop1/ladder/pool_guard
[ "$(sha256sum $GUARD_DIR/sitecustomize.py | cut -c1-64)" = 8ab4aac3cf6e035a5bd6f3efed911d3b016c517c222e00767cfe71b5f67262a0 ] \
  || { echo "== STOP: pool guard sha"; exit 2; }
( cd "$REPRO_CODE" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 ) || { echo "== STOP: deploy manifest sha"; exit 2; }
mkdir -p $SCR/logs $SCR/jax_cache
export IL_POOL_GUARD=1 IL_FAULT_LOG=$SCR/logs/faulthandler_${SLURM_JOB_ID:-x} IL_FAULT_EVERY=600
export PYTHONPATH=$GUARD_DIR
export JAX_COMPILATION_CACHE_DIR=$SCR/jax_cache
export REPRO_COMMIT=$(head -1 $REPRO_CODE/COMMIT.txt)
export JXF_COMMIT=$(git -C $MAIN/JAXFLUIDS rev-parse HEAD 2>/dev/null || echo unknown)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_PREALLOCATE JAX_PLATFORMS
echo "== env: code $REPRO_CODE commit $REPRO_COMMIT jaxfluids $JXF_COMMIT py $PY guard ok manifest ok"

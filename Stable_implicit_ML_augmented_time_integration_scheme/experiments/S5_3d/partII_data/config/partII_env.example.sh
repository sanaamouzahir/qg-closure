# partII_env.example.sh -- EXAMPLE environment file of a Part II job (slurm.env_file), the round2/il2_env.sh pattern:
# the round-1 numerics block (il_env.sh, a STAGED scratch copy, sha-checked), then every variable it points at the
# pool overridden with a scratch copy or unset, the experiments overlay, the pool guard (sitecustomize, sha-pinned).
# The job script then runs trace_pool.py --fail over the trees: any env path or symlink resolving into /orcd/pool
# stops the job.  Every value below is an EXAMPLE to adapt (the package itself reads only its config).
: "${PARTII_ROOT:?set PARTII_ROOT (the campaign root on scratch)}" "${S5_CODE_ROOT:?set S5_CODE_ROOT (the deployed tree)}"
SCR=/orcd/scratch/orcd/010/sanaamz/inloop1
LAD=$SCR/run_1/ladder
export IL_DATA_ROOT=${IL_DATA_ROOT:-$PARTII_ROOT/il_data}
. "$PARTII_ROOT/stage/il_env.sh"                              # staged copy of nn2_inloop1/job/il_env.sh (sha-checked by the job)
export G10P_SRC_OUT=$LAD/stage_pool/run_ltj2_out G10P_SRC_WORK=$LAD/stage_pool/run_ltj2_work
export NOF_G10_ROWS=$G10P_SRC_OUT/json/halves_fullT_vs_ark3_3d/runs
export JAX_COMPILATION_CACHE_DIR=$PARTII_ROOT/jax_cache
export S5_EXPERIMENTS=$LAD/exp INTEGRATORS_EXPERIMENTS=$LAD/exp HFA_MAIN_EXPERIMENTS=$LAD/exp
export RCS_NO_POOL=1
unset IL_NET_PARENT IL_NET_PARENT_SHA256 IL_REF_FA IL_REF_NETOFF IL_POOL_ROOT NOF_G10S_ROWS N2D3_NET N2D3_NET_SHA256
unset FOC_LASTFIELD LTJ_DUMP LTJ_MON
export IL_POOL_GUARD=1 IL_FAULT_LOG=$PARTII_ROOT/log/faulthandler IL_FAULT_EVERY=600
GUARD_DIR=/home/sanaamz/s5_trees/49390bf0/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_inloop1/ladder/pool_guard
export PYTHONPATH=$GUARD_DIR${PYTHONPATH:+:$PYTHONPATH}
[ "$(sha256sum $GUARD_DIR/sitecustomize.py | cut -c1-64)" = 8ab4aac3cf6e035a5bd6f3efed911d3b016c517c222e00767cfe71b5f67262a0 ] \
  || { echo "== STOP: pool guard sha"; exit 2; }

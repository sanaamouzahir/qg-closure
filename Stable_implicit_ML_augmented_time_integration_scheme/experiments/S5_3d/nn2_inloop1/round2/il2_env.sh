# il2_env.sh -- environment of the in-loop ROUND 2 job (sourced by il2.slurm AFTER S5_CODE_ROOT / IL2_ROOT are set).
# Pool-free by construction (standing rule 13 Nov): the round-1 numerics block (il_env.sh, the ladder's scratch copy,
# staged into $IL2_ROOT/stage/il_env.sh and sha-checked by il2.slurm) is sourced, then EVERY variable it points at the
# pool is overridden with a scratch copy or unset; the experiments overlay (dead pool links ghosted, ladder's
# overlay_fix.sh) replaces the main tree's experiments; pool guard + faulthandler watchdog from tree d5e12e76.
# trace_pool.py --fail then refuses the job if any env path or overlay / tree symlink still resolves into /orcd/pool.
: "${S5_CODE_ROOT:?}" "${IL2_ROOT:?}"
SCR=/orcd/scratch/orcd/010/sanaamz/inloop1
LAD=$SCR/run_1/ladder
export IL_DATA_ROOT=${IL_DATA_ROOT:-$IL2_ROOT}          # il_env.sh requires it (round 2's data root; generation writes under it)
. "$IL2_ROOT/stage/il_env.sh"
# --- overrides (scratch copies; the pool originals untouched)
export G10P_SRC_OUT=$LAD/stage_pool/run_ltj2_out G10P_SRC_WORK=$LAD/stage_pool/run_ltj2_work
export NOF_G10_ROWS=$G10P_SRC_OUT/json/halves_fullT_vs_ark3_3d/runs
export JAX_COMPILATION_CACHE_DIR=$IL2_ROOT/jax_cache
export S5_EXPERIMENTS=$LAD/exp INTEGRATORS_EXPERIMENTS=$LAD/exp HFA_MAIN_EXPERIMENTS=$LAD/exp
export N2V2_SOLVER_WEIGHTS=$IL2_ROOT/stage/solver_weights
export N2V2_SOLVER_WEIGHTS_SHA256=KHr_64=d1ca77326735ad95f0d66c39f293b3104ac28812b4f5c469d62fca6f03bd2a43,TGVL_64=bad6b361820cdea8df482a3c8ef185d8aebcd8a41fb95e101a242867e9f38b1a
export IL_RECORDS_OUT=$SCR/ool_copy/trainer_root/out IL_RECORDS_LOOP=$SCR/run_1/stage2/records IL_OOL_FILTER=round1
export IL_SELECT_EVERY=5 IL_SELECT_OFFSET=0
# round 3+: a run may pre-set IL2_PARENT / IL2_PARENT_SHA256 / IL2_PARENT_ZM_SHA256 (the accuracy champion); default = the 60-epoch net
export IL2_PARENT=${IL2_PARENT:-$IL2_ROOT/stage/net60/model}
export IL2_PARENT_SHA256=${IL2_PARENT_SHA256:-e74cd261ac80c0fe32f5f4ed72f4ecc630c3c113f6623f593fb3a44d09aec16a}
export IL2_PARENT_ZM_SHA256=${IL2_PARENT_ZM_SHA256:-6791ddf5d9af0d134af8d49d1ca8ad9b7bb23e90d3e8b0a5a924c70c844253d1}
export IL2_MEMMAP_REUSE=$SCR/run_1/stage4/_memmap/fit IL2_MEMMAP=$IL2_ROOT/memmap
export N2D3_NET=${IL2_PARENT}_zm N2D3_NET_SHA256=$IL2_PARENT_ZM_SHA256 N2D3_V3_NET_STOP_READS=D
export N2V2_LOSS=E N2V2_FIT_PATH=overlap
# --- unset: round-1 stage inputs on the pool that no round-2 entry reads
unset IL_NET_PARENT IL_NET_PARENT_SHA256 IL_REF_FA IL_REF_NETOFF IL_POOL_ROOT NOF_G10S_ROWS
# --- pool guard + stall locator + dead-pool stat short-circuit (commit 49390bf0, sitecustomize sha256 8ab4aac3...), via PYTHONPATH
export IL_POOL_GUARD=1 IL_FAULT_LOG=$IL2_ROOT/log/faulthandler IL_FAULT_EVERY=600
export PYTHONPATH=/home/sanaamz/s5_trees/49390bf0/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_inloop1/ladder/pool_guard${PYTHONPATH:+:$PYTHONPATH}
IL2_GUARD=/home/sanaamz/s5_trees/49390bf0/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_inloop1/ladder/pool_guard/sitecustomize.py
[ "$(sha256sum $IL2_GUARD | cut -c1-64)" = 8ab4aac3cf6e035a5bd6f3efed911d3b016c517c222e00767cfe71b5f67262a0 ] || { echo "== STOP: pool guard sha"; exit 2; }

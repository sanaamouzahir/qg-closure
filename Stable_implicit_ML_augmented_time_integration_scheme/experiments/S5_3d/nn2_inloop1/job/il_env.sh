# il_env.sh -- numerics environment of every stage of the in-loop round-1 job (sourced by il.slurm). = diag job 3's dj_env.sh
# (itself nof_task.sh's block at 6ee867e7 verbatim), plus the data root on scratch and the stamped zero-mean net (lock 2).
# = nn2_netonoff/code/nof_task.sh's block at 6ee867e7 VERBATIM (the settings job 28724047 ran arm "plain" with), so arm A
# can reproduce it bit for bit.  The only difference: XLA_PYTHON_CLIENT_MEM_FRACTION is set per task by dj_sched.py
# (a cap of the allocator; numerics unchanged); PREALLOCATE stays false.
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=2
POOLR=/orcd/pool/005/sanaamz/S5_3d
export G10P_SRC_OUT=${G10P_SRC_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2}            # READ ONLY
export G10P_SRC_WORK=${G10P_SRC_WORK:-$POOLR/lean_two_jobs/work/run_ltj2}                      # READ ONLY
export G10P_PRICE_ROOT=${G10P_PRICE_ROOT:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d}
export NOF_G10_ROWS=${NOF_G10_ROWS:-$G10P_SRC_OUT/json/halves_fullT_vs_ark3_3d/runs}
export NOF_G10S_ROWS=${NOF_G10S_ROWS:-$MAIN/experiments/S5_3d/nn2_smoothflux_retrain/run_n2sf/json/halves_fullT_vs_ark3_3d/runs}
export N2D3_NET=$POOLR/nn2_lossE_eval/nets_zm/n2v2_out_E_zm                                       # stamped (532d65af), parent 8ddd6f83
export N2D3_NET_SHA256=532d65afb3a27ba3ca1e6c5376349089a1375c13f89a28ac0ee33078914a4406
export N2D3_V3_NET_STOP_READS=D                                                                 # Sanaa 11 Nov (settled)
# job 2 (Sanaa's speed-up 4): persistent JAX compilation cache, shared by every task, this job and later ones (run_2's jobs
# used none).  JAX keys an entry on the serialized HLO module + compile options (XLA flags incl. deterministic ops) +
# jax/jaxlib/backend version + device kind, so a task on another code tree can only hit an entry whose HLO is identical:
# no stale kernel across trees.  XLA's own side caches (per-fusion autotune results, kernel cache file) stay OFF, so
# kernel selection is as in run_2 (the early bit-for-bit gate checks exactly this).  Numerics unchanged.
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/orcd/pool/005/sanaamz/S5_3d/jax_cache}
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
# in-loop round 1 (Sanaa 12 Nov): every stage's bulk data on scratch (1 TB); small final products copied to the pool by stage 5
export IL_DATA_ROOT=${IL_DATA_ROOT:?IL_DATA_ROOT (the data root of the job on /orcd/scratch) must be set}
export IL_JOB=.                                                    # stage dirs directly under IL_DATA_ROOT (il_rec / il_roots: <root>/<job>/stage<N>)
export IL_POOL_ROOT=${IL_POOL_ROOT:-$POOLR/nn2_inloop1}
export IL_NET_PARENT=$POOLR/nn2_retrain_v2/run_lossE_20261111/pool/models/n2v2_out_E
export IL_NET_PARENT_SHA256=8ddd6f8350131c2b5b473ec749ee9008a1daa98b1c96b34feccaa1bbd01aa805
export DJ_OPEN_DEADLINE_S=${DJ_OPEN_DEADLINE_S:-43200}                                             # stage 1 ends when every task ends (SEALED)
# stage 5 (H2) defaults, Sanaa 12 Nov night: solver runs KH N80 + TGV N65 (the step counts of job 28774270), the trained net
# on the generation settings (arm IL2: gate caps + floor reads d), compared with the EXISTING net-off and FA outputs
export IL_SELECT_EVERY=${IL_SELECT_EVERY:-5} IL_SELECT_OFFSET=${IL_SELECT_OFFSET:-0}
export IL_S5_RUNS=${IL_S5_RUNS:-"KHr_64:80 TGVL_64:65"} IL_S5_ARM=${IL_S5_ARM:-IL2}
export IL_REF_FA=/orcd/pool/005/sanaamz/S5_3d/diag_pieces_20261111/run_5/arms                    # job 28774270 arm FA
export IL_REF_NETOFF=/orcd/pool/005/sanaamz/S5_3d/diag_pieces_20261111/run_2/arms                # run_2 arm A (net off)
export IL_RECORDS_OUT=${IL_RECORDS_OUT:-$POOLR/nn2_data_v3/run_reduced/trainer_root/out}        # the 2,608 stored out-of-loop records
export IL_OOL_FILTER=${IL_OOL_FILTER:-round1}                                                     # Sanaa 12 Nov night (H1 rule)

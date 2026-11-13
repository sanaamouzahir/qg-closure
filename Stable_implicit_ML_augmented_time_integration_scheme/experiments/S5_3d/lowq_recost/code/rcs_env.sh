#!/bin/bash
# rcs_env.sh -- the environment of the low-q Taylor-Green re-timing job (sourced by rcs_body.sh and rcs_pre.slurm).
# Numerics settings = lean job 1 (lean_two_jobs/code/ltj_body.sh) verbatim, EXCEPT the memory: one process at a time on
# the card, so PREALLOCATE false + MEM_FRACTION 0.95 (ltj_body.sh unsets the fraction; rcs.py also sets both before any
# import and re-asserts them before jax starts).
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
RD=$D/experiments/S5_3d/lowq_recost
PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=1
SCR=${RCS_SCRATCH:-/orcd/scratch/orcd/010/sanaamz/S5_3d_recost}
RUN=${RCS_RUN:-run_rcs2}
R=$SCR/$RUN
OUT=$R/out
WORK=$R/work
# 13 Nov: NO /orcd/pool reads in the job (three steps blocked at 0 CPU on pool reads).  The stage copies every pool
# input (sha-checked) to $LOCAL and writes the job's records with those paths; ljc reads the localized case root;
# RCS_NO_POOL=1 makes any pool open raise at once (the stage alone runs with it off).
LOCAL=$R/local
CASE_RAW=$R/cases
export LTJ_CASE_ROOT=$R/cases_local
export RCS_NO_POOL=1
export FOC_LASTFIELD=$R/lastfield LTJ_MON=$R/monitor LTJ_DUMP=$R/dumps
export FOC_WALL_CONDITION="alone (rcs recost job: one process at a time on one L40S; in-run timers on)"
# the JAX persistent compile cache of THIS job, shared by its sequential processes
export JAX_COMPILATION_CACHE_DIR=$R/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
LEAN_POOL=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
SRC1=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj1t
SRCG=$MAIN/experiments/S5_3d/g10_stop_fix/run_g1s
OLDPRICE_SRC=$LEAN_POOL/prices/run_ltj1t/TGC_64/N64/csv/prices3d_TGC_64_N64_gpu_NVIDIA_L40S.csv
OLDPRICE=$LOCAL/${OLDPRICE_SRC#/orcd/pool/}
RHEM3_SHA=929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048
mkdir -p "$R/log" "$OUT" "$WORK" "$CASE_RAW" "$LOCAL" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$JAX_COMPILATION_CACHE_DIR"
rcs_stage() {  # the ONLY step that reads /orcd/pool (sources, once); writes the localized copies + records
  RCS_NO_POOL=0 timeout -s ABRT 300 $PY -B $RD/code/rcs.py stage --out "$OUT" --work "$WORK" --case-root "$CASE_RAW"     --src-out1 "$SRC1" --src-pool "$LEAN_POOL" --local "$LOCAL" --old-price "$OLDPRICE_SRC"
}
rcs_gates() {   # FATAL: the stamped bytes of this study and the pinned rhem3
  ( cd "$RD/code" && sha256sum -c --quiet RCS_MANIFEST.sha256 ) || { echo "== STOP: RCS manifest fails in $D"; return 4; }
  echo "$RHEM3_SHA  $D/integrators/scheme/rhem3.py" | sha256sum -c --quiet \
    || { echo "== STOP: rhem3.py is not $RHEM3_SHA"; return 4; }
  [ -x "$PY" ] || { echo "== STOP: no venv python $PY"; return 4; }
  echo "== gates OK: RCS manifest, rhem3 ${RHEM3_SHA:0:8}, tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
}

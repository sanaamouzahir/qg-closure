#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J il1_train
#SBATCH --open-mode=append
# IN-LOOP ROUND 1, stage 4: training (il_train.py).  NOT SUBMITTED by the builder; submit only on Sanaa's go.
# 3 h segments: USR1 900 s before the limit -> requeue; the extended net is made once, the memmaps are reused (their
# json names the records), the fit resumes from models/<IL_NAME>/state/fit_state.pkl.
# Required exports (no defaults):
#   S5_CODE_ROOT       the deployed tree (.../Stable_implicit_ML_augmented_time_integration_scheme)
#   IL_JOB             the round's job folder: waits for $IL_JOB/stage3/DONE.json (IL_WAIT_S, default 0 = refuse if
#                      absent), in-loop records default to $IL_JOB/stage2/records, writes $IL_JOB/stage4/DONE.json LAST
#   IL_RECORDS_OUT     the 2,608 out-of-loop records (.../nn2_data_v3/run_reduced/trainer_root)
#   IL_SRC_NET, IL_SRC_SHA256   the UNMARKED loss-E net (n2v2_out_E, 8ddd6f83...) and its full weights sha
#   IL_OUT, IL_NAME    output folder / model name
#   N2V2_SOLVER_WEIGHTS, N2V2_SOLVER_WEIGHTS_SHA256   the pinned production solver weights (same as the loss-E run)
# Optional: IL_RECORDS_LOOP (space-separated roots; overrides the stage-2 default), IL_EPOCHS (60 = 120/2), IL_LR
# (2e-3/3), IL_SELECT_EVERY (5), IL_SELECT_OFFSET (0), IL_OOL_FILTER (round1 | none | v21), N2V2_DETERMINISTIC (0).
set -u
for v in S5_CODE_ROOT IL_JOB IL_RECORDS_OUT IL_SRC_NET IL_SRC_SHA256 IL_OUT IL_NAME N2V2_SOLVER_WEIGHTS N2V2_SOLVER_WEIGHTS_SHA256; do
  [ -n "${!v:-}" ] || { echo "== STOP: $v not set (a required job input; no default)"; exit 2; }
done
[ "${#IL_SRC_SHA256}" = 64 ] || { echo "== STOP: IL_SRC_SHA256 is not 64 hex"; exit 2; }
for v in S5_CODE_ROOT IL_RECORDS_OUT IL_SRC_NET N2V2_SOLVER_WEIGHTS; do
  [ -d "${!v}" ] || { echo "== STOP: $v=${!v} is not a folder"; exit 2; }
done
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=${IL_PY:-$MAIN/env/bin/python}
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/code
export N2V2_LOSS=E N2V2_FIT_PATH=overlap
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS
export N2V2_DETERMINISTIC=${N2V2_DETERMINISTIC:-0}
[ "$N2V2_DETERMINISTIC" = 1 ] && export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
mkdir -p "$IL_OUT/models" "$IL_OUT/log"
echo "== il1_train $(date) job ${SLURM_JOB_ID:-none} node $(hostname) tree $S5_CODE_ROOT"
( cd "$S5_CODE_ROOT" && git rev-parse HEAD 2>/dev/null ) || true
sha=$(sha256sum "$IL_SRC_NET/weights.pkl" | cut -d' ' -f1)
[ "$sha" = "$IL_SRC_SHA256" ] || { echo "== STOP: $IL_SRC_NET weights sha $sha != IL_SRC_SHA256"; exit 2; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
# ---- 1. the extended unmarked parent (once): 3 zero-weight input channels + its _zm copy
EXT=$IL_OUT/parent_ext
if [ ! -f "$EXT/manifest.json" ]; then
  $PY -B $C/il_net.py "$IL_SRC_NET" "$EXT" --expect-sha "$IL_SRC_SHA256" || { echo "== STOP: il_net.extend failed"; exit 5; }
fi
export IL_PARENT=$EXT
export IL_PARENT_SHA256=$(sha256sum "$EXT/weights.pkl" | cut -d' ' -f1)
echo "== parent (extended) $EXT sha $IL_PARENT_SHA256"
# ---- 2. the record list (no jax): counts per net / source / exclusion reason, split invariants
$PY -B $C/il_train.py list > "$IL_OUT/log/list_${SLURM_JOB_ID:-x}.json" || { echo "== STOP: record list refused"; exit 5; }
cat "$IL_OUT/log/list_${SLURM_JOB_ID:-x}.json"
# ---- 3. train (background + wait, so the USR1 trap can fire)
TPID=""
on_usr1() { echo "== USR1 $(date): time limit near: stop, requeue (fit resumes from its state)"
            [ -n "$TPID" ] && kill -TERM "$TPID" 2>/dev/null && wait "$TPID"
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $C/il_train.py train &
TPID=$!
wait $TPID; rc=$?
TPID=""
echo "== il_train rc $rc $(date)"
[ $rc = 0 ] && [ -f "$IL_JOB/stage4/DONE.json" ] && cat "$IL_JOB/stage4/DONE.json"
exit $rc

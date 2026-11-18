#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J bn_census
#SBATCH --open-mode=append
# bn_census.slurm -- HERMES benign training set, spec v1, STAGE A ONLY (census, scalars only) + checks C1-C3 first.
# Phases (resumable, done markers in $RUN/done; USR1 at the time limit / TERM -> children stopped, requeue once):
#   checks  bn_census.py checks: C1 settings record, C2 unit test (CPU toy), C3 identity (20 steps, TGV + KH:
#           HERM vs the HERMES class with the gate forced closed, and HERM vs the census entry) -> any FAIL stops the job
#   plan    bn_census.py plan (cases x rungs from the config; KH 0.0101 only if build_optional.KH_0p0101)
#   runs    bn_census.py runs (cs.run_dag + cs9 packing check vs the card total and OOM retry)
#   tables  bn_census.py tables (per-step rows, census table, C4, C5) -> $RUN/census/   then STOP (spec §6).
# Env (sbatch --export): RUN (= -D, on scratch), S5_CODE_ROOT (the stamped tree), BN_CONFIG (abs path of the config
# copy staged in $RUN/inputs, sha-pinned by BN_CONFIG_SHA256), CS16_RUN (the conduction sweep run: case roots, read only),
# BN_C3_NET / BN_C3_NET_SHA256 (a stamped zero-mean net for the C3 closed-gate run; it is never evaluated).
# Watchdog OFF (IL_FAULT_LOG / IL_FAULT_EVERY unset after il2_env.sh), PYTHONFAULTHANDLER=1.  Startup reads no /orcd/pool
# (il2_env.sh's scratch overrides + trace_pool.py --fail).  No afterok chains.
set -u
echo "== bn_census START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${BN_CONFIG:?}" "${BN_CONFIG_SHA256:?}" "${CS16_RUN:?}" "${BN_C3_NET:?}" "${BN_C3_NET_SHA256:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/census
ok() { [ -f $RUN/done/phase_$1 ]; }
mark() { date > $RUN/done/phase_$1; }
CH=""
stop_requeue() {   # USR1 (time limit) or TERM: the named child (the pool driver, which TERMs its own tasks and waits
                   # on them with a 60 s timeout) is stopped; finished runs keep their rc files; requeue once
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
( cd $B && sha256sum -c --quiet $RUN/CODE_SHA256.txt ) || { echo "== STOP: benign_v1 code sha"; exit 2; }
[ "$(sha256sum $BN_CONFIG | cut -c1-64)" = "$BN_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                          # watchdog OFF (17 Nov incident); PYTHONFAULTHANDLER=1 below
export PYTHONFAULTHANDLER=1
[ "$(sha256sum $BN_C3_NET/weights.pkl | cut -c1-64)" = "$BN_C3_NET_SHA256" ] || { echo "== STOP: C3 net sha"; exit 2; }
export BN_C3_NET BN_C3_NET_SHA256
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {   # name, then the command; waits ONLY on that named child
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
A="--config $BN_CONFIG --out $RUN --cs16-run $CS16_RUN"
if ! ok checks; then step checks $PY -B $B/bn_census.py checks $A && mark checks || { echo "== STOP: C1-C3 failed ($RUN/checks)"; kill $MONP; exit 4; }; fi
if ! ok plan; then step plan $PY -B $B/bn_census.py plan $A && mark plan; fi
if ! ok runs; then step runs $PY -B $B/bn_census.py runs $A; mark runs; fi
if ! ok tables; then JAX_PLATFORMS=cpu step tables $PY -B $B/bn_census.py tables --config $BN_CONFIG --out $RUN && mark tables; fi
kill $MONP 2>/dev/null
echo "== bn_census END $(date): STOP for Sanaa's review (spec §6); no Stage B-E here"

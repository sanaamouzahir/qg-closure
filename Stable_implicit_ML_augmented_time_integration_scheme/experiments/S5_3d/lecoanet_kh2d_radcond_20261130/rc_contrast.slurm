#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH -J rc_contrast
#SBATCH --open-mode=append
# rc_contrast.slurm -- item 6 of the 30 Nov change order (REPORT ONLY): 64^2 slab, lambda 0.01, density contrast from u(0)
# through spin-up and window (t 0 -> 3) under K = lambda T^3 / rho vs the present law K = chi rho (chi 0.01).
# Order: tree / code sha / pool / GPU checks -> rc_valid at N 64 (the radiative law's discretisation check; STOP if any
# check fails) -> the two laws in parallel on the card (cap 0.2 each) -> side-by-side summary.  Not resumable (short).
# Preemptable partition (TO_LANE_2D_001 ruling 9); a preempted / requeued segment reruns from scratch into seg_<n>.
# RCD, not D: il2_env.sh -> il_env.sh sets D=$S5_CODE_ROOT (job 31093418 died on it, 30 Nov).
# Env (sbatch --export): RUN (a NEW folder), S5_CODE_ROOT (deployed tree), RC_TREE (its full commit).
set -u
echo "== rc_contrast START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${RC_TREE:?}"
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
SEG=${SLURM_RESTART_COUNT:-0}
[ -f $RUN/done/rc.txt ] && { echo "== $RUN already finished (done/rc.txt): nothing to do"; exit 0; }
if [ "$SEG" = 0 ] && [ -e $RUN/done ]; then echo "== STOP: $RUN already used (never overwritten)"; exit 2; fi
mkdir -p $RUN/done $RUN/log
OUT=$RUN/seg_$SEG                 # preempted segments restart from u(0) in a NEW folder (nothing overwritten; short test)
mkdir -p $OUT
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d
RCD=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d_radcond_20261130
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $RC_TREE" ] || { echo "== STOP: tree != RC_TREE"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $RCD/rc_code_files.txt) ) > $RUN/CODE_SHA256_rc_$SEG.txt || { echo "== STOP: code list"; exit 2; }
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2   # il2_env.sh requires it (as lk_job.slurm)
export IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset IL_FAULT_LOG IL_FAULT_EVERY
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE LK_TASK LK_IDENTITY_DIR LK_CHAIN_TEST_GRIDS
unset IL_FAULT_LOG IL_FAULT_EVERY
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee $RUN/log/gpu_$SEG.txt | grep -q L40S || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 $PY -B $RCD/rc_chain.py entry $RCD/rc_valid.py --N 64 --out $OUT/valid64.json > $OUT/valid64.log 2>&1 \
  || { echo "== STOP: rc_valid N 64 failed ($OUT/valid64.json)"; exit 4; }
echo "== rc_valid N 64 ok $(date)"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 $PY -B $RCD/rc_chain.py entry $RCD/rc_contrast.py --law radiative --lam 0.01 --N 64 --out $OUT > $OUT/radiative.log 2>&1 &
P1=$!
XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 $PY -B $K/lk_chain.py entry $RCD/rc_contrast.py --law present --lam 0.01 --N 64 --out $OUT > $OUT/present.log 2>&1 &
P2=$!
trap 'kill -TERM $P1 $P2 2>/dev/null; echo "== preempted / USR1: requeue"; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0' TERM USR1
wait $P1; r1=$?; wait $P2; r2=$?
echo "== radiative rc $r1, present rc $r2 $(date)"
$PY -B $RCD/rc_contrast_sum.py --dir $OUT > $OUT/summary.log 2>&1
echo "$r1 $r2 seg_$SEG" > $RUN/done/rc.txt
echo "== rc_contrast END $(date): $OUT/contrast_side_by_side.csv, contrast_summary.json"

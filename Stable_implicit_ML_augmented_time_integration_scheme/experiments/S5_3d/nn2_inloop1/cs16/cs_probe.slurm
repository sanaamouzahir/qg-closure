#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -J cs16_hprobe
#SBATCH --open-mode=append
# CONDUCTION SWEEP, step 1 (16 Nov): the h_RK3 probe of the 12 new kappa0 (+ controls: the parents' kappa0 and TGC's
# 1.242), ALONE on the L40S, one flow after the other: cs_case.py hprobe (h at u(0) and at the parent's developed state
# with kappa swapped, stiffness split, RK3 step / f timings, spin-up / reference / window estimates).  No spin-up, no
# reference: a cost probe only.  Env (sbatch --export): RUN (-D), S5_CODE_ROOT (stamped tree).
set -u
echo "== cs16 hprobe START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
sha256sum -c --quiet $RUN/INPUTS_SHA256.txt || { echo "== STOP: inputs sha"; exit 2; }
( cd $C && sha256sum -c --quiet $RUN/CODE_SHA256.txt ) || { echo "== STOP: cs16 code sha"; exit 2; }
. $R2/il2_env.sh
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache
export IL_FAULT_LOG=$RUN/log/faulthandler
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | grep -q L40S || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
DEV=/orcd/scratch/orcd/010/sanaamz/inloop1/run_1/ladder/stage_pool/mirror/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2/reference_start
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
$PY -B $C/cs_case.py hprobe --flow TGV --root $RUN/cases --dev $DEV/TGVL_64/h4_000000.npy \
    --kappas 0.05 0.1 0.2 0.252 0.317 0.4 0.8 1.242 > $RUN/log/hprobe_TGV.log 2>&1
echo "== TGV rc $? $(date)"
$PY -B $C/cs_case.py hprobe --flow KH --root $RUN/cases --dev $DEV/KHr_64/h4_000000.npy \
    --kappas 0.003 0.0101 0.0336 0.0502 0.075 0.112 0.373 > $RUN/log/hprobe_KH.log 2>&1
echo "== KH rc $? $(date)"
grep -h "h(u0)\|FAILED\|REFUSED" $RUN/log/hprobe_*.log
echo "== cs16 hprobe END $(date)"

#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J cs16_spinchk
# CPU check (no GPU) of the v2 spin-up fix: KH 0.0101's last clean checkpoint of job 29411090 (COPIED from RUN_SRC, read
# only) resumed under the v2 step (0.9 sqrt(3) / |lambda_max|) for CS_CHK_STEPS steps in a separate root; nothing written
# into the job's run folder.  Env (sbatch --export): RUN (this check's folder, -D), S5_CODE_ROOT, RUN_SRC.
set -u
echo "== cs16 spincheck START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${RUN_SRC:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
. $R2/il2_env.sh
export JAX_PLATFORMS=cpu JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache IL_FAULT_LOG=$RUN/log/faulthandler
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
L=KHk0p0101_64; S=cases/$L/spinup/adaptive_k0.0101
mkdir -p $RUN/root/$S
cp $RUN_SRC/$S/ckpt.json $RUN_SRC/$S/ckpt.npy $RUN/root/$S/
sha256sum $RUN_SRC/$S/ckpt.npy $RUN/root/$S/ckpt.npy
cd $S5_CODE_ROOT
$PY -B $C/cs_case.py spincheck --case $L --root $RUN/root/cases --steps ${CS_CHK_STEPS:-200}
echo "== spincheck rc $? $(date)"
$PY -B $C/test_cs.py | tail -1

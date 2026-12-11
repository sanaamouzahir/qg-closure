#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --open-mode=append
# hm_c0_smoke.slurm -- CPU smoke of hm_c0_run.py on the REAL modules at the 16 x 32 test grid (n_scale 1/16), t 0 -> 0.3:
#   1. gate (G1 lab = repo HERM 3 steps, G2 zero corrector = HERM 20 steps, G3 networks, G4 price), all phases through
#      hm_c0.slurm's own commands; 2. pool: 2 arms x 4 rungs; 3. post; 4. resume test: arm A rung 0 into a second RUN,
#      TERM once its 0.1 checkpoint exists, resume, then the end state (checkpoint at t 0.3) against the uninterrupted one.
# Env: as hm_c0.slurm (RUN = a NEW smoke folder).
set -u
: "${RUN:?}" "${HM_TREE:?}" "${S5_CODE_ROOT:?}" "${HH_ROOT:?}" "${HH_COMMIT:?}" "${LAB_ROOT:?}" "${NET_A:?}" "${NET_B:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_c0_20261210
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $HM_TREE" ] || { echo "STOP tree"; exit 2; }
[ "$(cat $HH_ROOT/COMMIT.txt)" = "$HH_COMMIT" ] || { echo "STOP hh"; exit 2; }
R2=$LAB_ROOT/experiments/S5_3d/nn2_inloop1/round2
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache PYTHONFAULTHANDLER=1
export HH_ROOT HH_COMMIT HM_TREE PYTHONPATH=$HH_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
export HM_TEST_NSCALE=0.0625 HM_TEST_TEND=0.3 HM_G1_NSCALE=0.0625 HM_G2_STEPS=20
mkdir -p $RUN/log
J=$K/hm_c0_run.py
echo "== smoke START $(date) $(hostname)"
$PY -B $J gate --out $RUN --lab $LAB_ROOT --net-a $NET_A --net-b $NET_B --sha-a ${SHA_A:-} --sha-b ${SHA_B:-} > $RUN/log/gate.log 2>&1; echo "== gate rc $?"
tail -2 $RUN/log/gate.log
$PY -B $J pool --out $RUN --net-a $NET_A --net-b $NET_B > $RUN/log/pool.log 2>&1; echo "== pool rc $?"
$PY -B $J post --out $RUN --herm /orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/campaign_2d_2 > $RUN/log/post.log 2>&1; echo "== post rc $?"
R2N=$RUN/resume_test; mkdir -p $R2N
$PY -B $J child --out $R2N --arm A --rung 0 --net $NET_A > $RUN/log/resume_1.log 2>&1 &
P=$!
for i in $(seq 900); do [ -f $R2N/runs/C0/hermesA_rung0/ckpt.json ] && break; kill -0 $P 2>/dev/null || break; sleep 1; done
kill -TERM $P 2>/dev/null; wait $P; echo "== resume part 1 rc $?"
$PY -B $J child --out $R2N --arm A --rung 0 --net $NET_A > $RUN/log/resume_2.log 2>&1; echo "== resume part 2 rc $?"
$PY -B -c "
import numpy as np, json, sys
a = '$RUN/runs/C0/hermesA_rung0'; b = '$R2N/runs/C0/hermesA_rung0'
A, B = np.load(a + '/ckpt.npy'), np.load(b + '/ckpt.npy')
ja, jb = json.load(open(a + '/ckpt.json')), json.load(open(b + '/ckpt.json'))
rel = float(np.linalg.norm(A[:5] - B[:5]) / np.linalg.norm(A[:5]))
print('resume test: t', ja['t'], jb['t'], 'rel L2 flow', rel, 'dye', float(np.linalg.norm(A[5:] - B[5:]) / np.linalg.norm(A[5:])))
"
echo "== smoke END $(date)"

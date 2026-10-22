#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J ml3d_lane
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/%x.%j.log
# The 3-D ML lane in ONE bundled, resumable GPU job (ORCD 5-job cap: one job, no array, no chain, no retry loop).
# Written by the Opus code agent 2026-10-22; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p ml3d/jobs/logs   then  sbatch ml3d/jobs/ml3d_lane.slurm  from the SI
# root, with the stages in the environment, e.g.
#     STAGES="data train apriori" sbatch ml3d/jobs/ml3d_lane.slurm
#     STAGES="loopdata train_loop inloop" sbatch ml3d/jobs/ml3d_lane.slurm
# Resubmitting THE SAME command continues: finished runs are skipped (meta.json finished), trainers resume from their
# per-epoch state (--resume), evaluation tables are rewritten.  DRYRUN=1 prints every command and runs nothing.
# Stages:
#   data        ml3d.v3.data generate train | val       (the base records; E31 contexts, 64^3)
#   train       N2 full + N2 separable (rate-weighted), N3, the v2 estimator, the Step-1 predictor P1
#   apriori     the a-priori tables on val (band table, e_ML / e_sharp, predictor gain), per (case, N, rung)
#   loopdata    ml3d.v3.data generate train | val with the N2 net in the pass loop -> train_loop | val_loop
#   train_loop  N2 retrained with the in-loop records (--loop)
#   inloop      the nets in the loop vs the scheme without nets on val, per (case, N, rung, arm)
#   arms        the ML arms run exactly like the S5 comparator rows (error at T vs the RK3 reference, f, wall, compile),
#               one process per case (ARM_CASES, default the six non-shock 64^3 E31 cases); rows -> $RES/arms
# Every data / in-loop run is its own python process (the adapter caches compiled solves per process: ml3d/ctxguard.py).
# Gates (each a STOP, exit non-zero): sha256 of every ml3d / integrators file against ml3d/jobs/SHA256.txt (written on
# the laptop by ml3d/jobs/make_sha.sh after the last edit), the leak audit, GPU visible to JAX.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
PY=$D/env/bin/python
POOL=${ML3D_POOL:-/orcd/pool/005/sanaamz/ml3d}
export ML3D_DATA=$POOL/data ML3D_MODELS=$POOL/models
RES=$D/ml3d/jobs/results/${SLURM_JOB_ID:-dry}
STAGES=${STAGES:-"data train apriori"}
N2=${N2_NAME:-n2_dil4} N3=${N3_NAME:-n3_v1} P1=${P1_NAME:-p1_small} E2=${E2_NAME:-est2_v1}
run() { echo "== $*"; if [ "${DRYRUN:-0}" = 1 ]; then return 0; fi; "$@"; }
[ "${DRYRUN:-0}" = 1 ] || cd $D
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-dry}  stages: $STAGES  pool $POOL"
if [ "${DRYRUN:-0}" != 1 ]; then
  ( cd $D && sha256sum -c --quiet ml3d/jobs/SHA256.txt ) || { echo "== STOP: code differs from ml3d/jobs/SHA256.txt"; exit 4; }
  $PY -B -m ml3d.leak3d || { echo "== STOP: leak audit"; exit 6; }
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 PYTHONDONTWRITEBYTECODE=1
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
[ "${DRYRUN:-0}" = 1 ] || mkdir -p $RES $ML3D_DATA $ML3D_MODELS
R="--resume"
for st in $STAGES; do
  echo "== stage $st  $(date)"
  case $st in
    data)       run $PY -B -m ml3d.v3.data generate train --root $ML3D_DATA
                run $PY -B -m ml3d.v3.data generate val --root $ML3D_DATA
                run $PY -B -m ml3d.v3.data count train --root $ML3D_DATA
                run $PY -B -m ml3d.v3.data count val --root $ML3D_DATA ;;
    train)      run $PY -B -m ml3d.v3.train N2 ${N2}_full --arch dil4 --variant full --rate-weight $R
                run $PY -B -m ml3d.v3.train N2 ${N2}_sep --arch dil4 --variant sep --rate-weight $R
                run $PY -B -m ml3d.v3.train N3 $N3 $R
                run $PY -B -m ml3d.v2.train_est $E2 $R
                run $PY -B -m ml3d.v2.train_pred $P1 --arch small $R ;;
    apriori)    run $PY -B -m ml3d.v3.evaluate apriori val --n2 ${N2}_full --n3 $N3 --p1 $P1 --out $RES/eval
                run $PY -B -m ml3d.v3.evaluate apriori val --n2 ${N2}_sep --out $RES/eval_sep ;;
    loopdata)   run $PY -B -m ml3d.v3.data generate train --root $ML3D_DATA --net ${N2}_full --models $ML3D_MODELS
                run $PY -B -m ml3d.v3.data generate val --root $ML3D_DATA --net ${N2}_full --models $ML3D_MODELS ;;
    train_loop) run $PY -B -m ml3d.v3.train N2 ${N2}_full_loop --arch dil4 --variant full --rate-weight --loop $R ;;
    inloop)     run $PY -B -m ml3d.v3.evaluate inloop val --n2 ${N2}_full --n3 $N3 --p1 $P1 --out $RES/inloop --max-steps 20 ;;
    arms)       for c in ${ARM_CASES:-TGVL_64 KHr_64 SLABprm_64 H1_64 Q1a_64 HOT_64}; do
                  run timeout 90m $PY -B -m ml3d.v3.arms run --case $c --arms rhem3_N2,rhem3_N3,rhem3_P1,rhem3_all                       --models $ML3D_MODELS --n2 ${N2}_full --n3 $N3 --p1 $P1 --out $RES/arms --repeats 3
                done ;;
    *)          echo "== unknown stage $st"; exit 7 ;;
  esac
  echo "== stage $st done  $(date)"
done
echo "== done $(date)"
exit 0

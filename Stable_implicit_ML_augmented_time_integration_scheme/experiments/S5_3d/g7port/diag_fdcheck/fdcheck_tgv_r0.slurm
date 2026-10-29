#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue                   # preemption / time limit: the run restarts from its beginning (it is < 4 h)
#SBATCH --signal=B:USR1@600         # 10 min before the limit: the job requeues itself (trap below)
#SBATCH -J fdchk_tgv_r0
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/diag_fdcheck/out/log/%x.%j.log
#SBATCH --open-mode=append
# The FD-check confirmation run (job1_results/FDCHECK_DIAGNOSIS.md section 4; AUTONOMY_ORDERS_20261029.md item 1): Job 1's
# failed FD check (TGV_V00.305_k0.0286 r0, record r_0) rerun at SOLVE_TOL 1e-11 / 1e-12 / 1e-13 x 5 eps x 5 directions,
# with the code of commit 48ad6384 (the driver refuses any other bytes).  ONE GPU job.  Read-only on the records.
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/diag_fdcheck/out/log
#   cd $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/diag_fdcheck && sbatch fdcheck_tgv_r0.slurm
# Dry run (login node, no jax; every sha gate + the record inputs; exit 4 on a changed file):  DRYRUN=1 bash fdcheck_tgv_r0.slurm
# No python heredocs (L017): the payload is fdcheck_tgv_r0.py.
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:-$MAIN}
OUT=$MAIN/experiments/S5_3d/g7port/diag_fdcheck/out
ROOT=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_SOLVE_TOL=1e-12            # as Job 1; the driver sets jaxfluids_heat.SOLVE_TOL per sweep tolerance
export PYTHONDONTWRITEBYTECODE=1
echo "== fdchk_tgv_r0  code root $D (deployed: $(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  records $ROOT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (stamp_fdcheck.py)
chk $D/experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py 6d26434f8889c47d84de29c6db099c5ac41938edda199a91a89ab3a386d1f922
#SHA-END
mkdir -p $OUT/log $OUT/work
ARGS="--root $ROOT --split val --case TGV_V00.305_k0.0286 --rung 0 --record r_0 --tols 1e-11 1e-12 1e-13 --eps 1e-2 3e-3 1e-3 3e-4 1e-4 --seeds 1 2 3 4 --smooth-dir energy --verdict-seed 1 --verdict-eps 1e-3 --out $OUT/fdchk_tgv_r0.json --work $OUT/work"
cd $D
if [ -n "$DRY" ]; then
  echo "== RUN $PY -B experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py --dry-run $ARGS"
  $PY -B experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py --dry-run $ARGS
  rc=$?; echo "== dry run rc=$rc"; exit $rc
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
# the payload runs in the background and the shell waits, so the USR1 (10 min before the limit) is handled at once
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue ${SLURM_JOB_ID}; exit 0' USR1
echo "== RUN $PY -B experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py $ARGS"
$PY -B experiments/S5_3d/g7port/diag_fdcheck/fdcheck_tgv_r0.py $ARGS &
p=$!
wait $p
rc=$?
echo "== fdchk_tgv_r0 rc=$rc  $(date)"
exit $rc

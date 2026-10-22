#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:30:00
#SBATCH -J rhem3_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/integrators/tests/gpu/logs/%x.%j.log
# The three-step scheme (integrators/scheme/rhem3.py) on the 3-D stack + the 3-D lane's jax tests: ONE bundled job,
# no successor, no retry loop.  Written by the Opus code agent 2026-10-21; NOT submitted by it.
# Log directory (Slurm does not create it):  mkdir -p integrators/tests/gpu/logs   then submit FROM integrators/tests/gpu/.
# Stages, each logged; a STOP gate exits non-zero:
#   0  gates: sha256 of this job's drivers, preflight (jax-free imports, reference shas), GPU visible to JAX
#   1  laptop tests re-run with jax present: 1-D identity vs the 1-D package (needs HOI_ROOT = the HighOrderIntegration
#      folder of HighOrderIntegration_18oct_v2 on ORCD; the tests SKIP and say so when it is absent), the jax-array variant,
#      the hook tests, the ledger tests
#   2  the scheme: TGVm_64 at M = 1, 2, 5 (start half2) and HOT_64 at M = 200 (start ramp4), 5 intervals each:
#      finite / admissible states, passes, rho, ledger == counters, compile time apart from the warm wall, retraces
#   3  the price table of TGVm_64 (every ledger key incl. the nets' keys when ml3d's hook is present)
#   4  ml3d's tests (python -B -m pytest ml3d/tests -q), when the ml3d folder exists
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
G=$D/integrators/tests/gpu
PY=$D/env/bin/python
POOLD=/orcd/pool/005/sanaamz/rhem3_3d/${SLURM_JOB_ID}
RES=$G/results_rhem3/${SLURM_JOB_ID}
export HOI_ROOT=${HOI_ROOT:-$HOME/HighOrderIntegration_18oct_v2/HighOrderIntegration}
cd $G
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  HOI_ROOT $HOI_ROOT"
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk rhem3_3d.py a2e4cda1d8638fafaa64c5ecbba4c7b2a951f98dc94a2ed9db3531f9f4be81b4
chk identity_3d.py 589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009
( cd $D && find integrators ml3d -type f \( -name '*.py' -o -name '*.json' -o -name '*.slurm' \) -not -path '*/__pycache__/*' 2>/dev/null | sort | xargs sha256sum )
$PY -B rhem3_3d.py preflight || { echo "== PREFLIGHT STOP"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $POOLD $RES
echo "== stage 1: laptop tests with jax  $(date)"
for t in test_rhem3_id1d.py test_rhem3_hooks.py test_ledger3d.py; do
  ( cd $D && $PY -B integrators/tests/$t ) 2>&1 | tee -a $RES/stage1.txt; echo "== $t exit ${PIPESTATUS[0]}" | tee -a $RES/stage1.txt
done
echo "== stage 2: the scheme on the 3-D stack  $(date)"
for cell in "TGVm_64 1" "TGVm_64 2" "TGVm_64 5" "HOT_64 200"; do
  set -- $cell
  $PY -B rhem3_3d.py run --case $1 --M $2 --nint 5 --out $POOLD/rhem3_$1_x$2 2>&1 | tee -a $RES/stage2.txt
  echo "== run $1 x$2 exit ${PIPESTATUS[0]}" | tee -a $RES/stage2.txt
  cp $POOLD/rhem3_$1_x$2/records.json $RES/rhem3_$1_x$2.json 2>/dev/null
done
echo "== stage 3: price table  $(date)"
$PY -B rhem3_3d.py prices --case TGVm_64 --M 1 --out $RES 2>&1 | tee -a $RES/stage3.txt
echo "== stage 4: ml3d tests  $(date)"
if [ -d $D/ml3d/tests ]; then ( cd $D && $PY -B -m pytest ml3d/tests -q ) 2>&1 | tee -a $RES/stage4.txt; else echo "== no ml3d/tests" | tee -a $RES/stage4.txt; fi
echo "== SUMMARY"; grep -h "^== .*exit\|ALL PASS\|SKIP\|Error\|STOP" $RES/stage*.txt
echo "== done $(date)"
exit 0

#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 X3 tolerance ladder v2 (Opus judge 2026-10-16; report/TOLLADDER_WINS_20261016.md). Submit FROM code/ via
# payload_X3e1_v2.sh. ONE job, NO successor, -t 3 h = the GPU-h cap. Order of gates, each a STOP (no entry runs):
#   (1) queue pinned; (2) runner / WINS module / x1_run shas; (3) PREFLIGHT: every queue id through the runner's
#   real option path on these deployed bytes (preflight_queue.py, jax blocked); (4) identity gate after the identity
#   entry, before any OURS cell. A crashed / refused entry stops the job (no retry loop). No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=10200
export E31_LANE=R
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  queue ${E31_QUEUE:-unset}"
[ "${E31_QUEUE:-}" = "queue_R_x3_e1sweep_v2.txt" ] || { echo "== STOP wrong queue"; exit 4; }
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk e31_run_x3v2.py 7c2ae27ec11f1c17bd34a0195a77a4b4a66fa868841f73e9b8184ebcae2dd27b
chk WINS/wins_arms_x3v2.py c008bbdd16db27b7a5f9394a16a4f79bad8c85876ada379129810a30a9fcd49a
chk ../../X1_autonomous_improvements/code/x1_run.py 73670467c772b2d3e58a7147742b453bb258e4bb45903c1df4e6c77aa2969b95
chk preflight_queue.py f59774e91ea2cb4897f30bbe5a820c22bddd7db2f877131b82a7609350278909
$PY preflight_queue.py --runner e31_run_x3v2.py --queue "$E31_QUEUE" --block-jax \
  --expect WINS/wins_arms_x3v2.py=c008bbdd16db27b7 --expect ../../X1_autonomous_improvements/code/x1_run.py=73670467c772b2d3 \
  || { echo "== PREFLIGHT STOP: a queue id is refused by the deployed runner; nothing run"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run_x3v2.py e31_job_x3e1_v2.slurm "$E31_QUEUE" WINS/wins_arms_x3v2.py preflight_queue.py gatecfg/config.json
ID=SMOKE__TGVm_64__x10__n71
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_run_x3v2.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (crashed or refused): stop this job"; break; fi
  case "$e" in SMOKE*) ;; *)
    $PY - "$E31/results/R/entries/$ID.json" <<'PYEOF' || { echo "== IDENTITY STOP: chain stopped before $e"; exit 5; }
import json, sys
want = {"10": "5.218646823913908e-09", "20": "5.344722958653048e-09", "30": "5.484508254404822e-09"}
errs = json.load(open(sys.argv[1]))["row"]["errs"]
got = {k: repr(float(errs[k])) for k in want}
print("== identity", got)
sys.exit(0 if got == want else 1)
PYEOF
  esac
  echo "== entry $e  $(date)"; $PY e31_run_x3v2.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run_x3v2.py --remaining)  $(date)"
exit 0

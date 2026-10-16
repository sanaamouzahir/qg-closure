#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 X4E W-form record v2 (+wfacc; Opus judge 2026-10-16, report/ESTIMATOR_P9_WFORM_20261016.md section 3). Submit
# FROM code/ via payload_X4wf_v2.sh. ONE job, NO successor, -t 3 h = the GPU-h cap. Gates, each a STOP (no entry runs):
#   (1) queue pinned; (2) shas of runner, module, preflight, queue; (3) the module imports on the compute node and
#   knows +wfacc; (4) PREFLIGHT: every queue id through the runner's real option path on these deployed bytes
#   (preflight_queue.py, jax blocked); (5) identity gate after the identity entry, before any OURS cell. A crashed /
#   refused entry stops the job (no retry loop). No entry starts after 9000 s. No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=9000
export E31_LANE=R
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  queue ${E31_QUEUE:-unset}"
[ "${E31_QUEUE:-}" = "queue_R_x4e_wfacc.txt" ] || { echo "== STOP wrong queue"; exit 4; }
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk e31_run_x4e2.py 60893cee05acf9478728b9ce80ef3342b31901a85cd3c31af73124e177c9e1b8
chk ../../X4_hem_novelty/scheme/code/x4s_eform_v2.py ad3352c6bb3add8ba9fe07d3d128a0804575254bde46cb9d17a8b44ab74b9102
chk preflight_queue.py f59774e91ea2cb4897f30bbe5a820c22bddd7db2f877131b82a7609350278909
chk queue_R_x4e_wfacc.txt f71a02df1717fd7ce304f015c897825b63f7b5c12c6e15b3ca105286fd95dbc3
$PY -c "import sys; sys.path.insert(0, '../../X4_hem_novelty/scheme/code'); import x4s_eform_v2 as m; assert 'wfacc' in m.TOKENS and 'jax' not in sys.modules; print('== module ok', m.__file__)" || { echo "== STOP x4s_eform_v2 does not import / lacks +wfacc"; exit 5; }
$PY preflight_queue.py --runner e31_run_x4e2.py --queue "$E31_QUEUE" --block-jax \
  --expect ../../X4_hem_novelty/scheme/code/x4s_eform_v2.py=ad3352c6bb3add8b \
  || { echo "== PREFLIGHT STOP: a queue id is refused by the deployed runner; nothing run"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run_x4e2.py e31_job_x4e2.slurm "$E31_QUEUE" ../../X4_hem_novelty/scheme/code/x4s_eform_v2.py preflight_queue.py gatecfg/config.json
ID=SMOKE__TGVm_64__x10__n6
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_run_x4e2.py --next)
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
  echo "== entry $e  $(date)"; $PY e31_run_x4e2.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run_x4e2.py --remaining)  $(date)"
exit 0

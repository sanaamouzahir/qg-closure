#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 Stage-1 TGVL_128 herm2 converged cells, v1 (Opus judge 2026-10-16). Submit FROM code/ (see payload_S1h2c_v1.sh).
# One job, no successor (4 entries, ~35 min). Identity-gated: after the identity entry, its JSON must read the three
# reference errors exactly, else the job STOPS before any OURS cell. Runner sha asserted (dfcedb81). No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E31_LANE=R
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  queue ${E31_QUEUE:-unset}"
[ "${E31_QUEUE:-}" = "stage1/queue_S1h2c_TGVL_128_v1.txt" ] || { echo "== STOP wrong queue"; exit 4; }
R_SHA=$(sha256sum e31_run.py | cut -d' ' -f1)
[ "$R_SHA" = "dfcedb819ab38ef4d8fff9d9e7a01f09dce8960e88a1ea7e5fc6b8769d8dd991" ] || { echo "== STOP e31_run.py is $R_SHA, not dfcedb81"; exit 4; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run.py stage1/e31_job_s1h2c_v1.slurm "$E31_QUEUE" gatecfg/config.json
ID=SMOKE__TGVm_64__x10__n62
last=""
while true; do
  e=$($PY e31_run.py --next)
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
  echo "== entry $e  $(date)"; $PY e31_run.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run.py --remaining)  $(date)"
exit 0

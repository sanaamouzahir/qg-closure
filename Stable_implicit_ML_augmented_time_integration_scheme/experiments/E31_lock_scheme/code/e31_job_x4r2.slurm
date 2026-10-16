#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 X4R2: rHEM2(E3) W-form PRODUCTION FORM (ruling 35) round 1 / W-form cubic ceiling (ruling 36).  Written by
# X4_hem_novelty/scheme/code/make_x4r2_deploy.py (Opus code lane, 2026-10-16).  Submit FROM code/ via
# payload_X4r2_round1.sh or payload_X4r2_ceil.sh.  ONE job, NO successor, -t 3 h = the GPU-h cap per launch.
# Gates, each a STOP (no entry runs): (1) queue pinned to one of the two X4R2 queues; (2) sha256 of the runner, the two
# modules, x3_heatpc.py, preflight_queue.py and the queue; (3) the modules import on the compute node without jax and
# carry kind RHEMP / the 1.6 envelope; (4) PREFLIGHT of every queue id through the runner's real option path on these
# bytes (jax blocked); (5) identity gate after the identity entry, before any RHEMP cell.  A crashed / refused entry
# stops the job (no retry loop).  No entry starts after 9000 s.  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=9000
export E31_LANE=R
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  queue ${E31_QUEUE:-unset}"
case "${E31_QUEUE:-}" in
  queue_R_x4r2_round1.txt) QSHA=d2d1988fcb546902e0a90cbe8ca4287811ff4a530ae3a633a0de2b148a03ea59; ID=SMOKE__TGVm_64__x10__n72;;
  queue_R_x4r2_ceil.txt) QSHA=8fad8e0c1732f8aae8ef80d1cc3f2eb2387612c4400fc4de0c9a2717aa04576a; ID=SMOKE__TGVm_64__x10__n73;;
  *) echo "== STOP wrong queue"; exit 4;;
esac
chk() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
chk e31_run_x4r2.py 4387a0d51d0d136604bfa5e82c403d7c6425d7bedb8f4ba589faaa8b429f139f
chk ../../X4_hem_novelty/scheme/code/x4_re31_v2.py 668a59603e2a3ac09bd67ed61e50ab56cf8cb109a02fe17500886b9cb943d8b7
chk ../../X4_hem_novelty/scheme/code/x4_rhem2_v2.py 11526ba59b8a0c1d5004ace8a6a53a6f738287331d39c58555ca701b214eee42
chk ../../X3_numerics_lane/code/item1_heatpc/x3_heatpc.py 3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f
chk preflight_queue.py f59774e91ea2cb4897f30bbe5a820c22bddd7db2f877131b82a7609350278909
chk "$E31_QUEUE" "$QSHA"
$PY -c "import sys; sys.path.insert(0, '../../X4_hem_novelty/scheme/code'); import x4_re31_v2 as m, x4_rhem2_v2 as r; assert m.KIND == 'RHEMP' and m.ACFL_MAX == 1.6 and r.PICARD_RATE == 0.5 and 'jax' not in sys.modules; print('== modules ok', m.__file__, r.__file__)" || { echo "== STOP x4_re31_v2 / x4_rhem2_v2 do not import jax-free"; exit 5; }
$PY preflight_queue.py --runner e31_run_x4r2.py --queue "$E31_QUEUE" --block-jax \
  --expect ../../X4_hem_novelty/scheme/code/x4_re31_v2.py=668a59603e2a3ac0 --expect ../../X4_hem_novelty/scheme/code/x4_rhem2_v2.py=11526ba59b8a0c1d \
  || { echo "== PREFLIGHT STOP: a queue id is refused by the deployed runner; nothing run"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run_x4r2.py e31_job_x4r2.slurm "$E31_QUEUE" ../../X4_hem_novelty/scheme/code/x4_re31_v2.py ../../X4_hem_novelty/scheme/code/x4_rhem2_v2.py ../../X3_numerics_lane/code/item1_heatpc/x3_heatpc.py preflight_queue.py gatecfg/config.json
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_run_x4r2.py --next)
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
  echo "== entry $e  $(date)"; $PY e31_run_x4r2.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run_x4r2.py --remaining)  $(date)"
exit 0

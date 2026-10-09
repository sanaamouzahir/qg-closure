#!/bin/bash
#SBATCH -J e8_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E8_implicit_slope_first_march/logs/slurm/%x.%j.log
# E8 chain (adapted from E7 e7_chain.slurm, sha in PROVENANCE.txt).  Submit FROM code/.  Stages (env E8_STAGE):
#   smoke : sbatch --export=ALL,E8_STAGE=smoke,E8_RESULTS_SUB=smoke -J e8_smoke e8_chain.slurm
#           runs the 64^3 2-step smoke; if e8_driver.py --check-smoke passes, submits the gate chain (once).
#   gate  : Section-1 gate + synthetic states; self-resubmitting (afterany) while unfinished; when every gate entry is
#           recorded, submits the three march chains e8_A/e8_B/e8_C once (lock: results/MARCH_SUBMITTED, mkdir).
#   march : Sections 2-4; three chains share the plan via claim files; each queues its own successor at start.
# Stop everything: touch ../results/STOP.  Never touches E7 files or jobs; PAUSE_J10 (E6b) untouched.
set -u
export E8_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E8D=$D/experiments/E8_implicit_slope_first_march
K=$E8D/code
cd $K
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e8_chain}
STAGE=${E8_STAGE:-march}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  stage=${STAGE} sub=${E8_RESULTS_SUB:-}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only imports"
sha256sum *.py *.json *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/krylov_builtin_vs_own/code/{m_tarm,kb_common,kb_paths}.py
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_paths,e2_weno_tangent}.py
sha256sum $D/experiments/E4_followups/code/e4_krylov.py $D/experiments/E1_ad_rung_cost/code/{e1_wrapper,e1_ad}.py
sha256sum $D/experiments/E3_step_size_resolution/code/e3_common.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$E8D/results/STOP
if [ ! -e "$RSTOP" ] && [ "$STAGE" != "smoke" ]; then
  N=$($PY e8_driver.py --remaining)
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  echo "== unfinished groups: $N   queued successors ($NAME): $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J $NAME --export=ALL,E8_STAGE=$STAGE --dependency=afterany:${SLURM_JOB_ID} e8_chain.slurm \
      && echo "== successor submitted"
  fi
fi
$PY e8_driver.py --guard-s ${E8_GUARD_S:-19800}
r=$?
echo "== driver exit $r  $(date)"
$PY e8_report.py || true
if [ -e "$RSTOP" ]; then echo "== STOP present: no further submissions"; exit $r; fi
if [ "$STAGE" == "smoke" ]; then
  if $PY e8_driver.py --check-smoke > $E8D/logs/smoke_check.${SLURM_JOB_ID}.txt; then
    if mkdir $E8D/results/GATE_SUBMITTED 2>/dev/null; then
      j=$(sbatch --parsable -J e8_gate --export=ALL,E8_STAGE=gate,E8_RESULTS_SUB= e8_chain.slurm)
      echo "== smoke PASS: gate chain submitted ($j)"; echo "$j $(date)" > $E8D/results/GATE_SUBMITTED/job
    fi
  else
    echo "== smoke FAIL: nothing submitted (see logs/smoke_check.${SLURM_JOB_ID}.txt)"
  fi
  exit $r
fi
if [ "$STAGE" == "d2" ] && [ ! -e $E8D/results/d2/RUN_128 ]; then
  if $PY e8_driver.py --d2-check; then
    echo "== D2: condition met, 128^3 cell added (the successor queued at job start runs it)"
  fi
fi
N=$($PY e8_driver.py --remaining)
if [ "${N:-0}" -eq 0 ]; then
  echo "== stage $STAGE: all groups done: cancelling queued successor (if any)"
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j; done
  if [ "$STAGE" == "gate" ] && mkdir $E8D/results/MARCH_SUBMITTED 2>/dev/null; then
    for c in e8_A e8_B e8_C; do
      j=$(sbatch --parsable -J $c --export=ALL,E8_STAGE=march,E8_RESULTS_SUB= e8_chain.slurm)
      echo "== march chain $c submitted ($j)"; echo "$c $j $(date)" >> $E8D/results/MARCH_SUBMITTED/jobs
    done
  fi
fi
exit $r

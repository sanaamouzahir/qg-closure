#!/bin/bash
#SBATCH -J e14_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=500
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E14_solve_limit/logs/slurm/%x.%j.log
# E14 (spec/SPEC.md): lockstep cells, one fresh python process per cell (E14_CELLS = colon list of ids with __, run order of e14_gpu.ORDER).
# Lower priority than E12 (--nice=500).  No step starts after E14_GUARD_S; the history is checkpointed after every step and
# a resubmitted job resumes the cell.  Stop: touch ../results/STOP.  Submit FROM code/:  sbatch --export=ALL,E14_CELLS=... e14_chain.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E14_solve_limit
cd $E/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export E14_JOB_T0=$(date +%s)
export E14_GUARD_S=${E14_GUARD_S:-18000}
PY=$D/env/bin/python
mkdir -p $E/results/entries $E/logs/slurm
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cells ${E14_CELLS:-all}  sub ${E14_SUB:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh PROVENANCE.md 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E10_step_reuse/code/e10_gpu.py $D/experiments/E10_step_reuse/code/e10_reuse.py $D/experiments/E10_step_reuse/code/e10_prec.py $D/experiments/E10_step_reuse/code/e10_lev6.py $D/experiments/E10_step_reuse/code/e10_ab.py
sha256sum $D/experiments/E9_sound_in_L/code/partH/e9_frozen_primal_v2.py
# gate (unattended run, 2026-10-07): the smoke must have recorded status "ok" for every smoke cell
if [ "${E14_REQUIRE_SMOKE:-1}" = "1" ]; then
  for c in TGVr_64__x5 Q1a_128__x20; do
    f=$E/results/smoke/entries/$c.json
    if [ ! -e $f ] || ! grep -q '"status": "ok"' $f; then echo "== SMOKE GATE FAILED ($c)"; date > $E/results/SMOKE_GATE_FAILED; exit 0; fi
  done
  echo "== smoke gate passed"; date > $E/results/SMOKE_PASS
fi
for g in $($PY e14_gpu.py --cells); do
  [ -e $E/results/STOP ] && { echo "== STOP present"; break; }
  echo "== cell $g  $(date)"
  $PY e14_gpu.py --entry $g
  echo "== cell $g exit $?  $(date)"
  now=$(date +%s); [ $((now - E14_JOB_T0)) -gt $E14_GUARD_S ] && { echo "== guard reached"; break; }
done
R=$($PY e14_gpu.py --remaining); echo "== remaining: $R"
# successor (unattended): resubmit the same cells if some remain (timed-out cell resumes from its checkpoint); max 3 generations
GEN=${E14_GEN:-1}
if [ "$R" != "0" ] && [ ! -e $E/results/STOP ] && [ ! -e $E/results/SMOKE_GATE_FAILED ] && [ "$GEN" -lt 4 ]; then
  J=$(sbatch --parsable -J e14_chain --export=ALL,E14_CELLS=${E14_CELLS},E14_GEN=$((GEN + 1)),E14_REQUIRE_SMOKE=0 e14_chain.slurm)
  echo "== successor $J (generation $((GEN + 1)))"; echo "$J successor gen $((GEN + 1)) of ${SLURM_JOB_ID} $(date)" >> $E/results/JOBS
fi
exit 0

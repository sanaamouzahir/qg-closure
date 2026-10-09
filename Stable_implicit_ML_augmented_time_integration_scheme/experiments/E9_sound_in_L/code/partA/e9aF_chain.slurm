#!/bin/bash
#SBATCH -J e9aF_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_floor/slurm/%x.%j.log
# E9 Part A, FLOORED-MOMENTUM norm arm, schemes N and O on the seeded waves (copy of e9aO_chain.slurm, names changed).  Submit FROM code/partA:
#   sbatch e9aF_chain.slurm
# Needs Part A's wave states (built by the Part A chain's first group).  If entries remain at start, queues ONE successor
# (afterany; delayed 20 min when no wave state is built yet); generations capped at 15.  Stop: touch
# ../../results/partA_floor/STOP.  Never touches the Part A chain, E8 / E8b / E10 files or jobs, or PAUSE_J10.
set -u
export E9AF_JOB_T0=$(date +%s)
export E9AF_GEN=${E9AF_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partA
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e9aF_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E9AF_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E9 Part A payload and the read-only E8 / E6b imports"
sha256sum *.py *.slurm *.sh PROVENANCE*.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E6b_stabilised_step/code/e6b_cpu.py 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
STOP=$E9/results/partA_floor/STOP
N=$($PY e9aF_gpu.py --remaining)
R=$($PY e9aF_gpu.py --ready)
echo "== unfinished entries: $N   ready groups: ${R:-none}"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E9AF_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    if [ -n "$R" ]; then BEGIN=""; else BEGIN="--begin=now+20minutes"; fi
    j=$(sbatch --parsable -J $NAME $BEGIN --export=ALL,E9AF_GEN=$((E9AF_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e9aF_chain.slurm) \
      && echo "== successor submitted: $j $BEGIN" && echo "$j gen $((E9AF_GEN+1)) $BEGIN $(date)" >> $E9/results/partA_floor/CHAIN_JOBS
  fi
fi
for g in $R; do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E9AF_JOB_T0 ))
  if [ $el -gt ${E9AF_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e9aF_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
$PY e9aF_tables.py || true
N=$($PY e9aF_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E9/results/partA_floor/ALL_DONE
fi
exit 0

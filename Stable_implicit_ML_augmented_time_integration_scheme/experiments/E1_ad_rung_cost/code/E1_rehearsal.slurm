#!/bin/bash
#SBATCH -J e1reh
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -a 1-6
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/results/rehearsal/logs/%x.%A_%a.log
# Layout (restructure 2026-09-25): cwd = code/; setup JSONs in ../setup/; one run = ../results/<run>/{tables,configs,logs}.
# Slurm opens -o BEFORE the script runs and does not create its directory:  mkdir -p ../results/rehearsal/logs  first.
# Another run dir (E1_OUT) needs a matching  sbatch -o <that dir>/logs/%x.%A_%a.log  on the command line.
# E1 rehearsal array: the 6 configurations (weno,aldm x A,B,C) at grid 32.
# Identical body to E1.slurm; only the configs file, the out dir and the array range differ.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost/code
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
CONFIGS=${E1_CONFIGS:-configs_rehearsal.txt}
OUT=${E1_OUT:-$D/experiments/E1_ad_rung_cost/results/rehearsal}
NSTEPS=${E1_NSTEPS:-10}
NTIMED=${E1_NTIMED:-10}

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $CONFIGS)
read -r NUM TS GRID <<< "$LINE"

echo "== host $(hostname)  $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm ../setup/*.json $CONFIGS
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
echo "== config line ${SLURM_ARRAY_TASK_ID}: '$LINE' -> numerics=$NUM term_set=$TS grid=$GRID"
if [ -z "${NUM:-}" ] || [ -z "${TS:-}" ] || [ -z "${GRID:-}" ]; then
  echo "== FATAL empty config line ${SLURM_ARRAY_TASK_ID} of $CONFIGS"; exit 2
fi

$PY run_E1.py --numerics "$NUM" --term-set "$TS" --grid "$GRID" \
    --nsteps "$NSTEPS" --ntimed "$NTIMED" --out "$OUT"
r=$?
echo "== exit $r  $(date)"
exit $r

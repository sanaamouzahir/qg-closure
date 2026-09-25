#!/bin/bash
#SBATCH -J e1h200p
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=128G
# 128G not 64G: the HIT turbulent IC is synthesised on the HOST with numpy FFTs on the
# full grid, and run_E1.py additionally pulls the state back for np.save.  At 512^3 one
# float64 field is 1.07 GB and one complex128 half-spectrum 1.08 GB; with 3 velocity
# components, spectral intermediates and the 5-field 5.4 GB state buffer, 64G is not a
# safe ceiling.  Cost of over-requesting is queue time only.
#SBATCH -t 04:00:00
#SBATCH -a 1-1
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/results/h200_preempt/logs/%x.%A_%a.log
# Layout (restructure 2026-09-25): cwd = code/; setup JSONs in ../setup/; one run = ../results/<run>/{tables,configs,logs}.
# Slurm opens -o BEFORE the script runs and does not create its directory:  mkdir -p ../results/h200_preempt/logs  first.
# Another run dir (E1_OUT) needs a matching  sbatch -o <that dir>/logs/%x.%A_%a.log  on the command line.
# E1 H200 single run, PREEMPTABLE duplicate of E1_h200.slurm (identical except -J e1h200p,
# -p mit_preemptable, default run dir ../results/h200_preempt).  weno C 128 on a 141 GB H200;
# same run_E1.py as the L40S rerun.  On mit_preemptable Slurm may preempt this job.
# One task = one configuration, read from $E1_CONFIGS (default
# configs_h200.txt; lines "numerics term_set grid").  Keep --array matching the line count.
# Override at submit time:  sbatch -a 1-N --export=ALL,E1_CONFIGS=<file>,E1_OUT=<dir> E1.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E1_ad_rung_cost/code
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
CONFIGS=${E1_CONFIGS:-configs_h200.txt}
OUT=${E1_OUT:-$D/experiments/E1_ad_rung_cost/results/h200_preempt}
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

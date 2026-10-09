#!/bin/bash
#SBATCH -J u1_gpu
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/U1_weno_stable_tangent_upstream/logs/slurm/%x.%j.log
# U1 GPU runner (K2: preemptable L40S only; E6 jobs untouched).  Usage (from code/):
#   sbatch -J u1_field3d u1_gpu.slurm u1_gpu.py field3d
#   sbatch -J u1_examples u1_gpu.slurm EXAMPLES
set -u
U1=~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/U1_weno_stable_tangent_upstream
cd $U1/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$U1/venv_u1/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance"; sha256sum *.py *.slurm 2>/dev/null; sha256sum $U1/jxf/*/src/jaxfluids/stencils/reconstruction/shock_capturing/weno/weno5_z.py
if [ "$1" == "EXAMPLES" ]; then
  R=$U1/runs/c11_examples
  mkdir -p $R
  for ex in examples_1D/02_sod_shock_tube examples_1D/05_shock_density_interaction examples_1D/06_woodward_shock_tube \
            examples_1D/07_modified_sod examples_1D/09_twophase_sod examples_3D/01_tgv; do
    n=$(basename $ex)
    for tree in stock patched; do
      mkdir -p $R/$n; src=$U1/jxf/main/src; [ $tree == patched ] && src=$U1/jxf/patched/src
      echo "== $n $tree $(date)"
      PYTHONPATH=$src:$U1/code timeout 7200 $PY u1_run_example.py $U1/jxf/main/examples/$ex $R/$n/$tree > $R/$n/$tree.log 2>&1
      echo "   exit $?  $(tail -1 $R/$n/$tree.log)"
      grep -m1 "^jaxfluids" $R/$n/$tree.log
    done
  done
  PYTHONPATH=$U1/code $PY u1_compare_outputs.py $R $U1/results/c11_examples.json
  r=$?
else
  PYTHONPATH=$U1/jxf/patched/src:$U1/code $PY "$@"
  r=$?
fi
echo "== exit $r  $(date)"
exit $r

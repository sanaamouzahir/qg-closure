#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --open-mode=append
# pa_diag.slurm -- the Johnsen-anchor flux diagnostic (pa_diag_flux.py): A0 RK3 at the campaign reference dt with the
# stock HLLC flux (the one change), then the same with the campaign's smooth flux (control: must reproduce
# campaign_3d_2/runs/A0/ref_h).  Env: RUN (new folder), S5_CODE_ROOT, PA_DT, PA_TEND.  No requeue (short job).
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_DT:?}" "${PA_TEND:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
K=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
mkdir -p $RUN/log
echo "== pa_diag START $(date) $(hostname) job ${SLURM_JOB_ID:-x} tree $(head -1 $S5_CODE_ROOT/COMMIT.txt)"
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data   # as pa_job.slurm (job 32190793: il2_env.sh needs IL2_ROOT)
. $R2/il2_env.sh
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $K/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
rc=0
for F in hllc smooth; do
  $PY -B $K/pa_diag_flux.py --out $RUN/$F --dt $PA_DT --t-end $PA_TEND --flux $F > $RUN/log/$F.log 2>&1 || rc=1
  echo "== $F rc $? $(date)"; tail -1 $RUN/log/$F.log
done
echo "== pa_diag END rc $rc $(date)"
exit $rc

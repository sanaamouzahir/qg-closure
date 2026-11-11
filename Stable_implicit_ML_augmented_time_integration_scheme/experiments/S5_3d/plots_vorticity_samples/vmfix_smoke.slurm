#!/bin/bash
#SBATCH -p mit_preemptable   # mit_normal queued > 45 min (10 Nov)
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J vmfix_smoke
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110/logs/%x.%j.log
# CPU smoke (no GPU) of the one-solver movie fix (11 Nov) on the REAL inputs, before the GPU submit:
#   plans (vmark3 KH / TGC), KH and low-q TG ARK3 for one target each (5 / 4 steps from t = 0), test_vmfinal (plot venv).  Writes only under $W/smoke_<job>.
#   cd <tree>/experiments/S5_3d/plots_vorticity_samples && sbatch --export=ALL,S5_CODE_ROOT=<tree> vmfix_smoke.slurm
set -u
D=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}/experiments/S5_3d/plots_vorticity_samples/code
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
W=/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_final_20261110
S=$W/smoke_${SLURM_JOB_ID:-x}
mkdir -p $S
export JAX_PLATFORMS=cpu
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments   # the E31 runner (e31ctx) lives in the main tree
PY=$MAIN/env/bin/python
echo "== $(hostname) $(date) job ${SLURM_JOB_ID:-none} tree $S5_CODE_ROOT ($(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null))"
sha256sum $D/vmark3.py $D/seam_gate.py $D/vortfinal.py $D/test_vmfinal.py
cd $D
rc=0
for c in KHr_64 TGC_64; do $PY -B vmark3.py plan --case $c || rc=1; done
timeout 1200 $PY -B vmark3.py run --case KHr_64 --out $S/ark3 --max-targets 1 || rc=1
timeout 1200 $PY -B vmark3.py run --case TGC_64 --out $S/ark3 --max-targets 1 || rc=1
ls $S/ark3/KHr_64 $S/ark3/TGC_64
PATH=$MAIN/env_plots/bin:$PATH MPLBACKEND=Agg python -B test_vmfinal.py > $S/test_vmfinal.log 2>&1 || rc=1
grep -E "^(ok|FAIL|== ALL|== FAILED)" $S/test_vmfinal.log
echo "== smoke done $(date) rc $rc"
exit $rc

#!/bin/bash
# Grid study SMOKE (resolution lane, 11 Nov 2026): wiring, guard, every output (checker), and the PROFILE (step wall,
# diagnostics overhead, peak GPU memory) at 32^3 / 64^3 / 128^3 for the feasibility numbers.  Partial runs except TGV 32^3.
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> gs_smoke.slurm
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -J gs_smoke
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
unset XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme          # base modules + P3 setups, as ltj_body.sh
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export GS_MAIN_COMMIT=$(git -C "$MAIN" rev-parse HEAD 2>/dev/null || echo unknown)
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
OUT=/orcd/pool/005/sanaamz/S5_3d/grid_study/smoke_${SLURM_JOB_ID}
mkdir -p "$OUT"
echo "== host $(hostname) commit ${GS_COMMIT:-unset}"; sha256sum "$GS_CODE"/*.py
nvidia-smi --query-gpu=name,memory.total --format=csv
G="$PY -B $GS_CODE/grid_study.py run --out $OUT"
# --- sequential: one process on the GPU (clean per-process profile)
$G --case TGV --N 32;                                   echo "rc TGV32 full $?"
$G --case KH  --N 32 --max-steps 60;                    echo "rc KH32 partial $?"
$G --case TGC --N 32 --max-steps 60;                    echo "rc TGC32 partial $?"
$G --case TGV --N 32 --dt-factor 0.5 --max-steps 40;    echo "rc TGV32 dt/2 partial $?"
mkdir -p "$OUT/guard" && $PY -B $GS_CODE/grid_study.py run --out "$OUT/guard" --case TGV --N 32 --nan-at 30 --max-steps 120
echo "rc guard test (expect 3) $?"; ls "$OUT/guard/TGV_N32_dtx1" | grep -E "last_clean|first_bad"
$G --case TGV --N 64 --max-steps 48;                    echo "rc TGV64 partial $?"
$G --case KH  --N 128 --max-steps 36;                   echo "rc KH128 partial $?"
$G --case TGC --N 128 --max-steps 32;                   echo "rc TGC128 partial $?"
# --- packed: three 64^3 processes at once on the same GPU (the standard for independent small runs; wall is shared)
mkdir -p "$OUT/packed"
for c in TGV TGC KH; do $PY -B $GS_CODE/grid_study.py run --out "$OUT/packed" --case $c --N 64 --max-steps 48 & done; wait
echo "rc packed 64^3 x3 done"
$PY -B $GS_CODE/modified_wavenumber.py "$OUT/modified_wavenumber" > /dev/null; echo "rc modwave $?"
$PY -B $GS_CODE/check_outputs.py "$OUT"/*_N*_dtx* "$OUT"/packed/*_N*_dtx*; echo "rc checker $?"
for f in "$OUT"/*_N*_dtx*/result.json "$OUT"/packed/*/result.json; do
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); p=r['profile']; print(sys.argv[1].split('/')[-2], r['status'], r['steps_done'], 'step_s', p['step_mean_s'], 'diag_s', p['diag_per_sample_s'], 'diag_pct', p['diag_overhead_pct'], 'compile_s', p['compile_first_step_s'], 'peak_GB', r['peak_mem_GB'], 'gmres', r['gmres_iters_per_solve'])" "$f"
done
echo "== END"

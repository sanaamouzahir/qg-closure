#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J pec_rcs
#SBATCH --open-mode=append
# The sweep's COMPONENT PRICE TABLES (code/pec_rcs.py; ../LOG.md D7): rows 1, 3, 5 of each case, ONE process on the card at a
# time, AFTER the HERM job (needs each row's reference at T).  A finished table is skipped (requeue-safe).
#   sbatch -o <log dir>/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_POOL=..,PEC_OUT_TGV=<TGV run>,PEC_OUT_KH=<KH run> pec_rcs.slurm
# (one combined run folder: PEC_OUT_TGV = PEC_OUT_KH = that folder)
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?}
CD=$D/experiments/S5_3d/pe_cfl_sweep/code
PY=$MAIN/env/bin/python
for v in PEC_POOL PEC_OUT_TGV PEC_OUT_KH; do [ -n "${!v:-}" ] || { echo "== STOP: $v is not set"; exit 4; }; done
for v in PEC_POOL PEC_OUT_TGV PEC_OUT_KH; do case "$(readlink -f ${!v})" in /orcd/pool*) echo "== STOP: $v on /orcd/pool (use scratch)"; exit 4;; esac; done
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=pec LTJ_CASE_ROOT=${PEC_CASE_ROOT:-$PEC_POOL/cases} FOC_LASTFIELD=$PEC_POOL/lastfield_rcs LTJ_MON=$PEC_POOL/monitor_rcs LTJ_DUMP=$PEC_POOL/dumps
mkdir -p $FOC_LASTFIELD $LTJ_MON $LTJ_DUMP
trap 'echo "== USR1 $(date): requeue (finished tables are skipped)"; [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue $SLURM_JOB_ID; exit 0' USR1
cd "$D"
$PY -c "import jax; d = jax.devices()[0]; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU', d.device_kind)" || exit 3
JAX_PLATFORMS=cpu timeout 900 $PY -B $CD/pec.py importcheck > /dev/null 2>&1 || { echo "== STOP: import preflight failed"; exit 4; }
fail=0
for L in $($PY -B $CD/pec_rcs.py rows); do
  case $L in PT*) O=$PEC_OUT_TGV;; *) O=$PEC_OUT_KH;; esac
  t0=$(date +%s)
  timeout 3600 $PY -X faulthandler -B $CD/pec_rcs.py table --out "$O" --work "$PEC_POOL/work" --case $L > "$O/log/rcs_table_$L.log" 2>&1 & wait $!; rc=$?
  echo "== table $L rc $rc $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || fail=1
done
exit $fail

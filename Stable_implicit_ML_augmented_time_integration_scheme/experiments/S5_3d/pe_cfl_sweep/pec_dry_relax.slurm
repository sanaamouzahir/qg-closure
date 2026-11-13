#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH -J pec_dryrx
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
# CPU preflight of the KH relax start (LOG.md D13), real modules, no GPU.  All writes under PEC_DRY_ROOT:
#   sbatch -o <PEC_DRY_ROOT>/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_DRY_ROOT=<dir>,PEC_KH_START=<scratch state.npy> pec_dry_relax.slurm
#   A  test_pec_relax.py (+ test_pec_v3 / v4) on ORCD's python
#   B  the import check entered through pec_relax.py (CPU; pool-free check included)
#   C  pec_body_v6 -> pec_body_v5 to the scheduler preflight (simulated card), PEC_CASES=KH, run-folder layout of run_KH
#   D  the REAL relax setup of PK4_64 to completion on CPU: the real stored production KH state (sha-checked) block-
#      averaged to 16^3 (PEC_DRY_N=16), the real builder / case files, the relax rule, the kappa0 calibration incl. the
#      second relax at k1 (forced), Pi + the 6-rung table, setup_dry.json; want rc 0 (a timeout is a FAIL)
set -u
D=${S5_CODE_ROOT:?}
for v in PEC_DRY_ROOT PEC_KH_START; do [ -n "${!v:-}" ] || { echo "== STOP: $v is not set"; exit 4; }; done
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
CD=$D/experiments/S5_3d/pe_cfl_sweep/code
W=$PEC_DRY_ROOT/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
R=()
res() { R+=("$1 rc $2 (want $3) $(case " $3 " in *" $2 "*) echo OK;; *) echo FAIL;; esac)"); echo "== RESULT $1 rc $2 want $3"; }
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1 PEC_KH_START
cd "$CD"; ( timeout 300 $PY -B test_pec_relax.py && timeout 300 $PY -B test_pec_v3.py && timeout 300 $PY -B test_pec_v4.py ) > "$W/A.log" 2>&1
res "A tests (relax, v3, v4)" $? 0; grep -E "== test|FAIL" "$W/A.log"
cd "$D"
LTJ_JOB=pec LTJ_CASE_ROOT=$W/B/cases timeout 600 $PY -B $CD/pec_relax.py importcheck > "$W/B.log" 2>&1; res "B importcheck via pec_relax (CPU)" $? 0; tail -2 "$W/B.log"
( export PEC_DRY_BODY=1 LTJ_NO_GPU_CHECK=1 PEC_STOP_AFTER_PREFLIGHT=1 PEC_OUT=$W/C/out PEC_POOL=$W/C/pool PEC_PHASE=all PEC_CASES=KH LTJ_SIM_DIR=$W/C/sim
  source $CD/pec_body_v6.sh ) > "$W/C.log" 2>&1
res "C body v6 -> v5 to the preflight (KH)" $? 0; grep -E "pec_v3|config all|preflight|STOP" "$W/C.log" | tail -4 | cut -c1-200
mkdir -p $W/D/cases
PEC_DRY=1 PEC_DRY_N=16 PEC_DRY_FORCE_K1=1 LTJ_JOB=pec LTJ_CASE_ROOT=$W/D/cases timeout 600 $PY -B $CD/pec_relax.py setup --case PK4_64 > "$W/D.log" 2>&1
g=$?; res "D relax setup PK4_64 dry 16^3 to completion (timeout = FAIL)" $g 0; grep -E "pec |REFUSED|Traceback|Error" "$W/D.log" | tail -8
$PY -c "import json,sys; r=json.load(open(sys.argv[1])); c=r['kappa_calibration']; s=r['spinup']; ok=r.get('start_label','').startswith('start: production KH') and c.get('second_relax') is True and len(r['cfl_table'])==6 and r['start_state']['sha256'].startswith('79ff9fff'); print('setup_dry.json:', r.get('start_label'), 'T_relax', s.get('T_relax'), 'k1', c.get('k1'), 'Pi', r.get('pi_start'), 'W', r.get('window')); sys.exit(0 if ok else 9)" $W/D/cases/PK4_64/setup_dry.json
res "D setup_dry.json: relax label, second relax, 6 rungs, stored-state sha" $? 0
echo "== SUMMARY"; nf=0
for x in "${R[@]}"; do echo "  $x"; case "$x" in *FAIL) nf=$((nf+1));; esac; done
echo "== DRY FAILS $nf"; exit $nf

#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH -J pec_dry
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600
# CPU dry run of the CFL x Peclet sweep (../LOG.md).  No GPU.  All writes under PEC_DRY_ROOT:
#   sbatch -o <PEC_DRY_ROOT>/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_DRY_ROOT=<dir> pec_dry.slurm
#   A  test_pec.py on ORCD's python (real modules: patches, check_arm on the real rhem3 g10p preset, the grid, the task
#      graph, the shim, the monitor subclass, the report on synthetic rows)
#   B  the in-job import preflight (pec.py importcheck, CPU): the real chain incl. jax, ctx16, e6_core, rk3, rhem3, hfa
#   C  the job body to the scheduler preflight on a SIMULATED card (TGV and KH bodies, pilot phase), twice (requeue)
#   D  the shim: a child sees PREALLOCATE false + MEM_FRACTION = cap / card, the parent environment has none
#   E  the REAL setup path on CPU, to completion (L011: real builder ctx16 / JAX-Fluids, real case files, the real kappa0
#      calibration INCLUDING the second spin-up at k1): PEC_DRY=1 on a 16^3 grid (PEC_DRY_N=16), PEC_DRY_FORCE_K1=1, KH row 3:
#      IC checks, 2 RK3 steps per spin-up, h_RK3 + Pi + rung table, setup_dry.json written; a TIMEOUT (rc 124) is a FAIL
set -u
D=${S5_CODE_ROOT:?}
[ -n "${PEC_DRY_ROOT:-}" ] || { echo "== STOP: PEC_DRY_ROOT is not set"; exit 4; }
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
CD=$D/experiments/S5_3d/pe_cfl_sweep/code
W=$PEC_DRY_ROOT/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== pec dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
R=()
res() { R+=("$1 rc $2 (want $3) $(case " $3 " in *" $2 "*) echo OK;; *) echo FAIL;; esac)"); echo "== RESULT $1 rc $2 want $3"; }
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
cd "$CD"; $PY -B test_pec.py > "$W/A.log" 2>&1; res "A test_pec" $? 0; tail -1 "$W/A.log"; grep FAIL "$W/A.log"
cd "$D"
LTJ_JOB=pec LTJ_CASE_ROOT=$W/B/cases $PY -B $CD/pec.py importcheck > "$W/B.log" 2>&1; res "B importcheck (CPU)" $? 0; tail -3 "$W/B.log"
for c in TGV KH; do
  for k in $([ $c = TGV ] && echo 1 2 || echo 1); do
    ( export PEC_DRY_BODY=1 LTJ_NO_GPU_CHECK=1 PEC_STOP_AFTER_PREFLIGHT=1 PEC_OUT=$W/C_$c/out PEC_POOL=$W/C_pool \
             PEC_PHASE=pilot PEC_CASES=$c LTJ_SIM_DIR=$W/C_$c/sim_$k
      source $CD/pec_body.sh ) > "$W/C_${c}_$k.log" 2>&1
    res "C body $c to the preflight (pass $k)" $? 0
  done
  grep -E "config|preflight|STOP|tasks" "$W/C_${c}_2.log" | tail -3
done
cat > $W/probe.py <<'EOF'
import os, sys
print("PREALLOCATE", os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"), "FRACTION", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))
sys.exit(0 if os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION") == "%.4f" % (12800.0 / 46068) else 5)
EOF
( unset JAX_PLATFORMS; PEC_CARD_MIB=46068 $PY -B $CD/pec_shim.py --cap-mib 12800 -- $W/probe.py ) > "$W/D.log" 2>&1
res "D shim sets the per-process fraction" $? 0; cat "$W/D.log"
[ -z "${XLA_PYTHON_CLIENT_MEM_FRACTION:-}" ]; res "D parent environment has no fraction" $? 0
mkdir -p $W/E/cases
PEC_DRY=1 PEC_DRY_N=16 PEC_DRY_FORCE_K1=1 LTJ_JOB=pec LTJ_CASE_ROOT=$W/E/cases timeout 480 $PY -B $CD/pec.py setup --case PK3_64 > "$W/E.log" 2>&1
g=$?; res "E setup PK3_64 dry 16^3 to completion (CPU; timeout = FAIL)" $g "0"; grep -E "pec |REFUSED|Traceback|Error" "$W/E.log" | tail -14
$PY -c "import json,sys; r=json.load(open(sys.argv[1])); c=r['kappa_calibration']; ok=c.get('second_spinup') is True and c.get('accepted')=='k1' and len(r['cfl_table'])==6; print('setup_dry.json: k1', c.get('k1'), 'second spin-up', c.get('second_spinup'), 'Pi', r.get('pi_start'), 'h_RK3', r.get('h_rk3'), 'W', r.get('window')); sys.exit(0 if ok else 9)" $W/E/cases/PK3_64/setup_dry.json
res "E setup_dry.json: calibration took the k1 branch, 6 rungs" $? 0
echo "== SUMMARY"
nf=0
for x in "${R[@]}"; do echo "  $x"; case "$x" in *FAIL) nf=$((nf+1));; esac; done
echo "== DRY FAILS $nf"
exit $nf

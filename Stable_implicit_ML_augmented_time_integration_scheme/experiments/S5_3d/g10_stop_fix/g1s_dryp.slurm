#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH -J g1s_dryp
# CPU dry run of the Part 1 layout change only (Sanaa 8 Nov "split the job"): the body to preflight (config + stage into a temp pool), the task list, one
# arms task line per job kind to the E31 context.  sbatch --export=ALL,S5_CODE_ROOT=<tree> -o <log> g1s_dryp.slurm
D=${S5_CODE_ROOT:?}
GD=$D/experiments/S5_3d/g10_stop_fix
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=/orcd/pool/005/sanaamz/S5_3d/g10_stop_fix/dry/wp_${SLURM_JOB_ID:-x}
mkdir -p "$W"
res() { echo "== RESULT $1 rc $2 want $3"; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0
env G1S_POOL=$W/pool G1S_OUT=$W/out LTJ_NO_GPU_CHECK=1 G1S_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/sim bash $GD/code/g1s_body.sh; res "body to preflight" $? 0
$PY -c "import json,sys; c=json.load(open(sys.argv[1])); [print(t['id'], t['deps'], ' '.join(map(str,t['cmds'][0][3:]))[:150]) for t in c['tasks']]; print('n2sf in any command:', any('n2sf' in ' '.join(map(str,x)) for t in c['tasks'] for x in t['cmds']))" $W/out/state/config.json
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false FOC_LASTFIELD=$W/pool/lastfield/run_g1s LTJ_MON=$W/pool/monitor/run_g1s LTJ_DUMP=$W/pool/dumps/run_g1s G1S_SNAP=$W/pool/snapshot/run_g1s
cd "$D"
S5_TEST_STOP_AT_CONTEXT=1 LTJ_JOB=2 $PY -B $GD/code/g1s.py arms --out $W/out --work $W/pool/work/run_g1s --case KHr_64 --arm g10s_plain --rungs 80,40,20 --window-h 2000 > $W/kh.log 2>&1; res "KH check task line to the E31 context" $? 77
S5_TEST_STOP_AT_CONTEXT=1 LTJ_JOB=1 LTJ_CASE_ROOT=$W/pool/cases/run_g1s $PY -B $GD/code/g1s.py arms --out $W/out --work $W/pool/work/run_g1s --case SHV_64 --arm g10s_plain --rungs 2506,1790 --window-h auto > $W/shv.log 2>&1; res "SHV check task line to the E31 context" $? 77
G1S_CHECK=1 S5_TEST_STOP_AT_CONTEXT=1 LTJ_JOB=2 $PY -B $GD/code/g1s.py arms --out $W/out --work $W/pool/work/run_g1s --case KHr_64 --arm g10s_tight12_plain --rungs 80,20 --window-h 2000 > $W/kht.log 2>&1; res "KH tight control task line to the E31 context" $? 77
grep -h "tree check\|DISABLED" $W/kh.log $W/shv.log $W/kht.log | cut -c1-150

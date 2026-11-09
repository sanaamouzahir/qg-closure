#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH -J g1s_dry
# CPU dry run of the g10 unified-stop job (spec v2.1).  sbatch --export=ALL,S5_CODE_ROOT=<tree> -o <log> g1s_dry.slurm
#   A the real arms entry point on TGV16 for g10s_plain (2 injected fallbacks: pieces exist) and g10_plain
#   B the job body to the preflight with staging into a temp pool + the proof it does not write into the static sources
#   C every arms task failing -> the job body exits 13
#   D the fingerprint / flux d check on SHV_64 (CPU) against the staged records
#   E the arms task command line to the E31 context (exit 77)
#   F the REAL report stage on dry data (rc 0), then g1s.py verify on the output (rc 0)
#   G fallback chains in the toy row (reject -> fallback -> reject), printed
set -u
D=${S5_CODE_ROOT:?}
GD=$D/experiments/S5_3d/g10_stop_fix
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
LEAN=$MAIN/experiments/S5_3d/lean_two_jobs
LP=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
W=/orcd/pool/005/sanaamz/S5_3d/g10_stop_fix/dry/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== g1s dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt)), work $W"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3"; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0
P=$W/pool; O=$W/out
# ---- B. the body to the preflight; the finished sources must not change
sig() { find "$LEAN/run_ltj2/json" "$LP/prices/run_ltj1t" "$LP/cases/run_ltj1t" -type f -printf '%p %s %T@\n' | sort | sha256sum; }
S0=$(sig)
env G1S_POOL=$P G1S_OUT=$O LTJ_NO_GPU_CHECK=1 G1S_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/simB bash $GD/code/g1s_body.sh; res "B body to preflight (stage into temp pool)" $? 0
env G1S_POOL=$P G1S_OUT=$O LTJ_NO_GPU_CHECK=1 G1S_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/simB bash $GD/code/g1s_body.sh; res "B body again in the same folders (a requeue: stage idempotent with its own links)" $? 0
S1=$(sig); [ "$S0" = "$S1" ]; res "B staging left the read-only sources unchanged (paths, sizes, mtimes)" $? 0
find $W -maxdepth 5 -type l | head -5
env G1S_POOL=$P G1S_OUT=$O LTJ_NO_GPU_CHECK=1 G1S_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/simBx LTJ_BUDGET=0.95 bash $GD/code/g1s_body.sh; res "B body refuses budget 0.95" $? 4
# ---- C. every arms task fails -> exit 13 through the body (no jax)
mkdir -p $W/simC
env G1S_POOL=$W/poolC G1S_OUT=$W/outC LTJ_NO_GPU_CHECK=1 LTJ_SIM_DIR=$W/simC G1S_TEST_FAIL_ARMS=1 bash $GD/code/g1s_body.sh > $W/C.log 2>&1; res "C every task fails (fpcheck too): job body exit 10, non-zero; 13 when only the arms fail is the unit test" $? 10
tail -5 $W/C.log
# ---- A / D / E (CPU jax)
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false FOC_LASTFIELD=$P/lastfield/run_g1s LTJ_MON=$P/monitor/run_g1s LTJ_DUMP=$P/dumps/run_g1s
export G1S_SNAP=$P/snapshot/run_g1s
cd "$D"
for arm in g10s_plain g10_plain g10s_tight12_plain; do
  G1S_CHECK=1 LTJ_JOB=2 $PY -B $GD/code/g1s.py armsmoke --out $O --work $P/work_smoke --arm $arm > $W/A_$arm.log 2>&1; g=$?
  grep -E "armsmoke|tree check|TREE CHECK|Error|REFUSED" $W/A_$arm.log | tail -20
  grep -q "\[ltj\] tree check: OK" $W/A_$arm.log || g=91
  res "A armsmoke $arm" $g 0
done
LTJ_JOB=1 LTJ_CASE_ROOT=$P/cases/run_g1s $PY -B $GD/code/g1s.py fpcheck --out $O --work $P/work/run_g1s --case SHV_64 > $W/D.log 2>&1; g=$?; tail -3 $W/D.log; res "D fpcheck SHV_64 (CPU, record only: rc 0, verdict in the json)" $g 0
grep -E '"verdict"|"error"' $O/json/halves_fullT_vs_ark3_3d/g1s_fpcheck/SHV_64.json | head
S5_TEST_STOP_AT_CONTEXT=1 LTJ_JOB=2 $PY -B $GD/code/g1s.py arms --out $O --work $P/work/run_g1s --case KHr_64 --arm g10s_plain --rungs 100,80,65,50,40,33,25,20 --window-h 2000 > $W/E.log 2>&1; g=$?; tail -3 $W/E.log; res "E arms KHr_64 task line to the E31 context" $g 77
# ---- F. report + verify (no jax)
G1S_DRY=1 $PY -B $GD/code/g1s.py dryfake --out $O; res "F dryfake (stored rows relabelled, report stage only)" $? 0
PH=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d
$PY -B $GD/code/g1s.py report --out $O --price-root-hq $PH --price-root-lq $P/prices/run_g1s --final --toy-case TGV16 > $W/F_report.log 2>&1; res "F real report stage" $? 0
tail -5 $W/F_report.log
$PY -B $GD/code/g1s.py verify --out $O --toy-case TGV16 > $W/F_verify.log 2>&1; res "F verify on the dry output" $? 0
cut -c1-200 $W/F_verify.log
# ---- G. fallback chains on the toy
$PY -B $GD/code/g1s.py chains $O/json/halves_fullT_vs_ark3_3d/runs/g10s_plain*/TGV16_N0016.json; res "G fallback-chain record printed" $? 0
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done

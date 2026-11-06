#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -J ltj_dry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/dry/ltj_dry.%j.log
# CPU dry run of the lean jobs (spec LEAN_TWO_JOBS v2; ../LOG.md).  No GPU.  sbatch --export=ALL,S5_CODE_ROOT=<tree> ltj_dry.slurm
#   A. the scheduler on a simulated card (ltj_drytest.py): budget / measured-peak admission, retry + skip, marker
#      resume, all-fail exit 10, TERM (the USR1 path) exit 0 + rerun, foreign memory hold, preflight refusals exit 4
#   B. the job body for job 2 (and job 1) up to the preflight: the tree's full gates, the config, the preflight (sim card);
#      and the body REFUSING an oversubscribed configuration (LTJ_BUDGET 0.95 -> exit 4)
#   C. JAX on CPU: the probe + finiteness guard on the real f (selftest H1_64) and the one-step production identity
#      (ident H1_64, TGVL_64) against the stored production references
#   D. job 1 only: the new cases' setup on CPU where feasible (LJC_DRY=1: IC checks, h_RK3, rungs; no spin-up)
set -u
D=${S5_CODE_ROOT:?}
LD=$D/experiments/S5_3d/lean_two_jobs
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/dry/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt))"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3"; }
cd "$LD/code"
$PY -B ltj_drytest.py "$W/A"; res "A scheduler sim suite" $? 0
JOBS=${LTJ_DRY_JOBS:-2 1}
for J in $JOBS; do
  env LTJ_JOB=$J LTJ_OUT=$W/B$J/out LTJ_WORK=$W/B$J/work LTJ_LASTFIELD=$W/B$J/lf LTJ_MON=$W/B$J/mon LTJ_DUMP=$W/B$J/dump \
      LTJ_CASE_ROOT=$W/B$J/cases LTJ_PRICE_ROOT=$W/B$J/prices LTJ_NO_GPU_CHECK=1 LTJ_STOP_AFTER_PREFLIGHT=1 \
      LTJ_SIM_DIR=$W/B$J/sim bash $LD/code/ltj_body.sh; res "B job $J body to preflight" $? 0
  env LTJ_JOB=$J LTJ_OUT=$W/B${J}x/out LTJ_WORK=$W/B${J}x/work LTJ_LASTFIELD=$W/B${J}x/lf LTJ_MON=$W/B${J}x/mon \
      LTJ_DUMP=$W/B${J}x/dump LTJ_CASE_ROOT=$W/B${J}x/cases LTJ_PRICE_ROOT=$W/B${J}x/prices LTJ_NO_GPU_CHECK=1 \
      LTJ_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/B${J}x/sim LTJ_BUDGET=0.95 bash $LD/code/ltj_body.sh
  res "B job $J body refuses budget 0.95" $? 4
done
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0
cd "$D"
LTJ_JOB=2 $PY -B $LD/code/ltj.py selftest --case TGVL_64 --dump $W/C/dump; res "C selftest guard TGVL_64 (CPU)" $? 0
IC="TGVL_64"; case " $JOBS " in *" 1 "*) IC="TGVL_64 H1_64";; esac
for c in $IC; do
  J=2; [ $c = H1_64 ] && J=1
  LTJ_JOB=$J LTJ_CASE_ROOT=$W/C/cases $PY -B $LD/code/ltj.py ident --out $W/C/out --case $c; res "C ident $c (CPU)" $? 0
done
case " $JOBS " in *" 1 "*) NEWC="SHV_64 TGC_64";; *) NEWC="";; esac
for c in $NEWC; do
  LTJ_JOB=1 LJC_DRY=1 LTJ_CASE_ROOT=$W/D/cases $PY -B $LD/code/ltj.py setup --case $c; res "D setup $c (CPU, LJC_DRY)" $? 0
done
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done

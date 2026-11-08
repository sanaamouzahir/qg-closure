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
#   C. (none: E31 contexts need a GPU; see below)
#   D. job 1 only: the new cases' setup on CPU where feasible (LJC_DRY=1: IC checks, h_RK3, rungs; no spin-up)
#   E. the smooth-flux install check (ltj.py fluxcheck) on the real f of SHV_64 / TGC_64 at u(0)
#   F. the reference checkpoints (ltj.py refresume): uninterrupted vs SIGKILLed twice + resumed, bit identity, real f
#   G. the arms entry point (ltj.py armsmoke: 3 g10 steps + comparator steps on TGV16) and the job-2 arms task command
#      lines to the E31 context; every integrators / ml3d module from the stamped tree (7 Nov, job 28233542)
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
# C (removed after dry run 28109354): an E31 case context cannot be built on CPU (e31ctx.context asserts a GPU), so the
#   probe on the real f and the one-step identity run on the GPU at the start of each job (ident tasks, seconds); the
#   guard machinery is proven by the laptop toys (test_ltj.py) and, for job 1, by the ctx16 setup below.
case " $JOBS " in *" 1 "*) NEWC="SHV_64 TGC_64";; *) NEWC="";; esac
for c in $NEWC; do
  LTJ_JOB=1 LJC_DRY=1 LTJ_CASE_ROOT=$W/D/cases $PY -B $LD/code/ltj.py setup --case $c; res "D setup $c (CPU, LJC_DRY)" $? 0
done
# E (7 Nov, jobs 28112997 / 28121460): the smooth-flux install check of install_x(verify=True) (ident / ref / selftest
#   path) on the REAL JAX-Fluids f of the ctx16-built cases at u(0) on CPU: accepted, hvp along u recorded (blind)
for c in ${LTJ_FLUXCHECK_CASES-SHV_64 TGC_64}; do
  LTJ_JOB=1 LTJ_CASE_ROOT=$W/E/cases $PY -B $LD/code/ltj.py fluxcheck --case $c --root $W/E/fc; res "E fluxcheck $c (CPU)" $? 0
done
# F (7 Nov): the reference checkpoints on the REAL JAX-Fluids f (job 1's case at u(0), CPU, tiny window 3, checkpoint
#   every 3 steps): A uninterrupted; K SIGKILLed at its 11th step (h/4 leg), again at its 25th (h/8 leg), then run to the
#   end; A and K must be bit-identical (record, grid files, final state, monitor series) with 2 resumes
for c in ${LTJ_REFRESUME_CASES-SHV_64}; do
  FR="env LTJ_JOB=1 LTJ_CASE_ROOT=$W/F/cases $PY -B $LD/code/ltj.py refresume --case $c --root $W/F/fc_$c"
  $FR --run-dir $W/F/A_$c; res "F refresume $c uninterrupted" $? 0
  $FR --run-dir $W/F/K_$c --kill-at 11; res "F refresume $c SIGKILL at step 11" $? 137
  $FR --run-dir $W/F/K_$c --kill-at 25; res "F refresume $c resumed, SIGKILL at step 25" $? 137
  $FR --run-dir $W/F/K_$c; res "F refresume $c resumed to the end" $? 0
  env LTJ_JOB=1 LTJ_CASE_ROOT=$W/F/cases $PY -B $LD/code/ltj.py refresume --compare $W/F/A_$c $W/F/K_$c --want-resumes 2
  res "F refresume $c bit identity + 2 resumes" $? 0
done
# G (7 Nov, job 28233542: all 6 arms tasks rc 1 on `integrators.scheme.rhem3 has no attribute preset_switches` -- the
#   MAIN tree's integrators shadowed the stamped tree's; no dry run had run the arms entry point).  STANDING RULE: every
#   dry run exercises each task type's REAL entry point.
#   G1 ltj.py armsmoke: hfa's real ref + arms entry point on the 16^3 wiring case, 3 g10 steps (rhem minimum; row completed; g10_plain: expected_options
#      -> rhem3.preset_switches, nnj.run_arm, the options check), one RK4 (foc) + one RK3 (s5_run) comparator step; every
#      integrators / ml3d module from the stamped tree
#   G2 / G3 the job-2 arms task command lines (plain, netA) through ltj.py to the E31 context (S5_TEST_STOP_AT_CONTEXT:
#      exit 77; the context needs a GPU); the exit line must say "tree check: OK"
if [ -z "${LTJ_DRY_NO_ARMSMOKE:-}" ]; then
  LTJ_JOB=2 $PY -B $LD/code/ltj.py armsmoke --out $W/G/o --work $W/G/w > $W/G1.log 2>&1; g=$?
  grep -E "armsmoke|tree check|TREE CHECK|Error|REFUSED" $W/G1.log | tail -25
  grep -q "\[ltj\] tree check: OK" $W/G1.log || g=91
  res "G1 armsmoke: 3 g10 steps (completed) + one RK4 / RK3 comparator steps, tree check OK" $g 0
  KR="--rungs 100,80,65,50,40,33,25,20 --window-h 2000"
  for arm in plain netA; do
    if [ $arm = plain ]; then AA="--arm g10_plain"; else
      AA="--arm g10_net --net /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab --expect-sha 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"; fi
    S5_TEST_STOP_AT_CONTEXT=1 LTJ_JOB=2 $PY -B $LD/code/ltj.py arms --out $W/G/o_$arm --work $W/G/w_$arm --case KHr_64       $AA $KR > $W/G_$arm.log 2>&1; g=$?
    tail -4 $W/G_$arm.log
    [ $g = 77 ] && ! grep -q "\[ltj\] tree check: OK" $W/G_$arm.log && g=92
    res "G arms:KHr_64:$arm task command to the E31 context, tree check OK" $g 77
  done
fi
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done

#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2sf_dry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry/n2sf_dry.%j.log
# CPU dry run of the n2sf job (spec NN2_SMOOTHFLUX_RETRAIN v1; LOG.md D1).  No GPU.
#   sbatch --export=ALL,S5_CODE_ROOT=<tree> n2sf_dry.slurm        (mkdir -p /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry)
#   A. the laptop unit tests (test_n2sf.py) on ORCD's python
#   B. the job body to the preflight (simulated card): rc 0; and refusing LTJ budget 0.95: rc 4
#   C. the PRODUCTION path of EVERY task type on the TGV16 toy (N2SF_DRY=1: window 12 h_RK3, N 12, 2 epochs; hfa's
#      test switches for the toy window): dryprep builds a toy smooth-flux reference record (ltj.install_x verify True +
#      hfa's toy RK3 h/4 reference + sfc's smooth_flux / start fields) in a dry stand-in for run_ltj2, then
#      seed -> gen out -> train out -> gen in -> train in -> arms out -> arms in -> cmp rk4 -> report, each through
#      ltj.main -> sfc -> foc -> hfa (sfc.apply_smooth with the record, the verified install, the data hooks, write_run,
#      options_diff; foc's cmp; sfc_report / foc_report) exactly as in the job; each jax process prints "tree check: OK"
#   T. (last) code/n2sf_triplecheck.py: table of what C really wrote (quantity, file / key, value, yes / no); the work dir is kept
#   D. the PRODUCTION command lines of the job's real cases (KHr_64): gen out / gen in (the dry OUT net) / arms in /
#      cmp rk4 / cmp ark3 to the E31 context (S5_TEST_STOP_AT_CONTEXT=1: exit 77; an E31 context needs a GPU)
set -u
D=${S5_CODE_ROOT:?}
ND=$D/experiments/S5_3d/nn2_smoothflux_retrain
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/dry/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== n2sf dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3"; }
cd "$ND/code"
$PY -B test_n2sf.py > $W/A.log 2>&1; a=$?; tail -5 $W/A.log; res "A unit tests" $a 0
for B in 0.92 0.95; do
  want=0; [ $B = 0.95 ] && want=4
  env N2SF_OUT=$W/B$B/out N2SF_POOL=$W/B$B/pool N2SF_LASTFIELD=$W/B$B/lf N2SF_MON=$W/B$B/mon N2SF_DUMP=$W/B$B/dump \
      N2SF_NO_GPU_CHECK=1 N2SF_STOP_AFTER_PREFLIGHT=1 N2SF_SIM_DIR=$W/B$B/sim N2SF_BUDGET=$B bash $ND/code/n2sf_body.sh \
      > $W/B$B.log 2>&1
  r=$?; tail -3 $W/B$B.log; res "B body to preflight, budget $B" $r $want
done
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export N2SF_OUT=$W/C/out N2SF_POOL=$W/C/pool N2SF_PRICE_ROOT=$W/C/prices
export N2SF_SRC_OUT=$W/C/src_out N2SF_SRC_WORK=$W/C/src_work          # the dry stand-in for run_ltj2 (dryprep)
export FOC_LASTFIELD=$W/C/lf LTJ_MON=$W/C/mon LTJ_DUMP=$W/C/dump
mkdir -p $W/C/out $W/C/pool $W/C/src_out $W/C/src_work $W/C/prices
cd "$D"
N2="$PY -B $ND/code/n2sf.py"
step() {  # name want cmd...
  local name=$1 want=$2; shift 2
  "$@" > $W/C_${name}.log 2>&1; local r=$?
  grep -E "\[n2sf|REFUSED|Error|tree check|TREE CHECK|install check|loader isolation" $W/C_${name}.log | tail -8
  if [ $r = $want ] && ! grep -q "\[ltj\] tree check: OK" $W/C_${name}.log; then
    case $name in seed|waitdata|report) ;; *) r=91;; esac
  fi
  res "C $name" $r $want
}
export N2SF_DRY=1
step dryprep 0 $N2 dryprep
step seed 0 $N2 seed
step gen_out 0 $N2 gen --phase out --case TGV16       # stands in for the stop-fix job (the plain data + rows)
grep -h '"label"' $W/C/out/gen/out/json/*/n2sf_gen/TGV16__summary.json 2>/dev/null | head -2
step waitdata 0 $N2 waitdata
step train_out 0 $N2 train --which out
step gen_in 0 $N2 gen --phase in --case TGV16
step train_in 0 $N2 train --which in
step arms_out 0 $N2 arms --which out --case TGV16
step arms_in 0 $N2 arms --which in --case TGV16
step cmp_rk4 0 $N2 cmp --case TGV16 --scheme rk4
step report 0 $N2 report
grep -E "sfc_report rc|n2sf report rc" $W/C_report.log
ls $W/C/pool/records/*/* $W/C/pool/models 2>&1 | head -20
unset N2SF_DRY
export N2SF_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2 N2SF_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2
export S5_TEST_STOP_AT_CONTEXT=1
step D_gen_out 77 $N2 gen --phase out --case KHr_64
step D_gen_in 77 $N2 gen --phase in --case KHr_64
step D_arms_in 77 $N2 arms --which in --case KHr_64
step D_cmp_rk4 77 $N2 cmp --case KHr_64 --scheme rk4
step D_cmp_ark3 77 $N2 cmp --case KHr_64 --scheme ark3
unset S5_TEST_STOP_AT_CONTEXT
# T (Sanaa's triple check): reads the REAL outputs of C; record only, rc != 0 only for its own crash; the work dir is KEPT
$PY -B $ND/code/n2sf_triplecheck.py $W > $W/triplecheck.txt 2>&1; tc=$?; cat $W/triplecheck.txt
res "T triple check (table above; verdicts record only)" $tc 0
echo "== dry work dir KEPT: $W"
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
n_fail=$(printf '%s\n' "${R[@]}" | grep -c FAIL)
[ "$n_fail" = 0 ] && echo "== ALL OK (${#R[@]} checks)" || echo "== $n_fail FAILED of ${#R[@]}"

#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2v2_dry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry/n2v2_dry.%j.log
# CPU dry run of the n2v2 job (spec NN2_RETRAIN_V2; LOG.md).  No GPU.  The work dir is KEPT (W below).
#   mkdir -p /orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry
#   sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme n2v2_dry.slurm
#   A. laptop unit tests on ORCD's python: test_n2v2.py and v1's test_n2sf.py (old entry points)
#   B. the job body to the preflight (simulated card): rc 0; budget 0.95 refused: rc 4
#   C. the PRODUCTION path of every task type on the TGV16 toy (N2SF_DRY=1, window 60 h_RK3, rungs N 6 (training) and 5
#      (held out): dt 10 / 12 h_RK3, so fallback pieces run; 2 records per window; 2 epochs):
#      dryprep -> seed -> floorprobe (the measured floor of the toy's piece map) -> gen out KILLED after 1 target (rc 137) -> gen out RESUMED (cache hits; + the C5 unroll probe)
#      -> train out KILLED mid-memmap (137) -> KILLED after epoch 0 (137) -> RESUMED (0) -> twin clean run (same sha)
#      -> gen in (the out net in the loop) -> train in -> evalnets (+ net A, a dil2t net) -> report
#   D. the production command line of gen out on KHr_64 to the E31 context (S5_TEST_STOP_AT_CONTEXT=1: exit 77)
set -u
D=${S5_CODE_ROOT:?}
ND=$D/experiments/S5_3d/nn2_retrain_v2
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== n2v2 dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3  $(date +%T)"; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
cd "$ND/code"
$PY -B test_n2v2.py > $W/A1.log 2>&1; a=$?; tail -3 $W/A1.log; res "A test_n2v2" $a 0
( cd $D/experiments/S5_3d/nn2_smoothflux_retrain/code && $PY -B test_n2sf.py ) > $W/A2.log 2>&1; a=$?; tail -2 $W/A2.log
res "A v1 test_n2sf (old entry points)" $a 0
mkdir -p $W/C/pool/records_v2          # 10 Nov: the records root is a job input (plan full: the generator writes into it)
for B in 0.92 0.95; do
  want=0; [ $B = 0.95 ] && want=4
  env N2V2_OUT=$W/B$B/out N2V2_POOL=$W/B$B/pool N2V2_RECORDS=$W/C/pool/records_v2 N2V2_PLAN=full N2V2_PRESET=g10s \
      N2V2_COMPARE_NETS=none N2V2_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2 \
      N2V2_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2 N2V2_NO_GPU_CHECK=1 N2V2_NO_DISKCHECK=1 N2V2_STOP_AFTER_PREFLIGHT=1 N2V2_SIM_DIR=$W/B$B/sim N2V2_BUDGET=$B bash $ND/code/n2v2_body.sh \
      > $W/B$B.log 2>&1
  r=$?; tail -2 $W/B$B.log; res "B body to preflight, budget $B" $r $want
done
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export N2SF_OUT=$W/C/out N2SF_POOL=$W/C/pool N2SF_PRICE_ROOT=$W/C/prices
export N2V2_RECORDS=$W/C/pool/records_v2 N2V2_PLAN=full N2V2_PRESET=g10s   # 10 Nov: job inputs (legacy generating plan)
export N2SF_SRC_OUT=$W/C/src_out N2SF_SRC_WORK=$W/C/src_work          # the dry stand-in for run_ltj2 (dryprep)
export FOC_LASTFIELD=$W/C/lf LTJ_MON=$W/C/mon LTJ_DUMP=$W/C/dump
mkdir -p $W/C/out $W/C/pool $W/C/src_out $W/C/src_work $W/C/prices
cd "$D"
N2="$PY -B $ND/code/n2v2.py"
step() {  # name want cmd...
  local name=$1 want=$2; shift 2
  "$@" > $W/C_${name}.log 2>&1; local r=$?
  grep -E "\[n2sf|\[n2v2|n2v2 |REFUSED|Error|tree check|TREE CHECK|unroll probe|RESULT" $W/C_${name}.log | tail -6
  if [ $r = $want ] && [ $want = 0 ] && ! grep -q "\[ltj\] tree check: OK" $W/C_${name}.log; then
    case $name in seed|report) ;; *) r=91;; esac
  fi
  res "C $name" $r $want
}
export N2SF_DRY=1 N2V2_DRY_WINDOW=60 N2V2_DRY_LADDER=6,5 N2V2_PER_WINDOW=2 N2V2_EPOCHS=2
step dryprep 0 $N2 dryprep
step seed 0 $N2 seed
step floorprobe 0 $N2 floorprobe --case TGV16
cat $W/C/out/gen/out/json/*/n2v2_floor/TGV16.json 2>/dev/null | head -c 600; echo
N2V2_KILL_AFTER_TARGETS=1 step gen_out_killed 137 $N2 gen --phase out --case TGV16
N2V2_UNROLL_PROBE=1 step gen_out_resumed 0 $N2 gen --phase out --case TGV16
hits=$(grep -ho '"cache_hits": [0-9]*' $W/C/out/gen/out/json/*/n2v2_gen/TGV16_N0006.json 2>/dev/null | head -1)
echo "== restart (targets): $hits"; case "$hits" in *': 0'|'') res "C gen restart reuses the killed task's roots" 1 0;; *) res "C gen restart reuses the killed task's roots" 0 0;; esac
cat $W/C/out/gen/out/json/*/n2v2_probe/unroll_probe.json 2>/dev/null | head -40
N2V2_KILL_IN_MEMMAP=1 step train_out_killed_memmap 137 $N2 train --which out
N2V2_KILL_AFTER_EPOCH=0 step train_out_killed_epoch 137 $N2 train --which out
step train_out_resumed 0 $N2 train --which out
N2V2_MODEL_TAG=clean step train_out_clean_twin 0 $N2 train --which out
s1=$(sha256sum $W/C/pool/models/n2v2_out/weights.pkl | cut -c1-64); s2=$(sha256sum $W/C/pool/models/n2v2_out_clean/weights.pkl | cut -c1-64)
echo "== restart (training): resumed $s1 / clean twin $s2"; [ -n "$s1" ] && [ "$s1" = "$s2" ] && res "C train resume == uninterrupted" 0 0 || res "C train resume == uninterrupted" 1 0
step gen_in 0 $N2 gen --phase in --case TGV16
step train_in 0 $N2 train --which in
N2V2_COMPARE_NETS="netA=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab" step evalnets 0 $N2 evalnets
step report 0 $N2 report
ls -R $W/C/pool/records_v2 2>&1 | head -30
head -40 $W/C/out/md/N2V2_REPORT.md
unset N2SF_DRY N2V2_DRY_WINDOW N2V2_DRY_LADDER N2V2_PER_WINDOW N2V2_EPOCHS
export N2SF_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2 N2SF_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2
export S5_TEST_STOP_AT_CONTEXT=1
step D_gen_out 77 $N2 gen --phase out --case KHr_64
unset S5_TEST_STOP_AT_CONTEXT
echo "== dry work dir KEPT: $W"
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
n_fail=$(printf '%s\n' "${R[@]}" | grep -c FAIL)
[ "$n_fail" = 0 ] && echo "== ALL OK (${#R[@]} checks)" || echo "== $n_fail FAILED of ${#R[@]}"

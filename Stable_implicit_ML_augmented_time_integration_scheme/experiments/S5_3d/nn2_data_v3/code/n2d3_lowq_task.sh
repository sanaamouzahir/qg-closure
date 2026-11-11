#!/bin/bash
# n2d3_lowq_task.sh -- task (b) LOW-q RECORDS of the combined NN2 diagnostic job (spec combined_job/SPEC.txt, 11 Nov).
# Out-of-loop NN2 records whose gate rate lies in the OPEN band 0.2 < q_Phi < 0.4 (out of loop q_Phi = q_D = the plain
# rate |d_k| / |d_(k-1)|), made by the generator that built run_reduced (tree de0630ca: same scheme g10p, same rungs,
# splits, budget 10, k >= 2, floor drop, recording stop at the first q > 1, label rule, record format).  ONLY the band
# (job option N2D3_QBAND) and the step subsample (N2D3_PLAN_PER_CELL steps per case x rung x split cell of the reduced
# plan, coverage first) differ.  Then, in this same process sequence (no Slurm dependency), task (a)'s scorer on the
# new records.  Run from the deployed tree (cwd = S5_CODE_ROOT) by the job launcher:  bash <this file>
# Required env: S5_CODE_ROOT (deployed tree), N2D3_OUT (a FRESH folder, never run_reduced / run_full / run_pilot*).
# Options (defaults): N2D3_QBAND=0.2,0.4  N2D3_PLAN_PER_CELL=2  N2D3_LOWQ_P=2 (generator workers on the shared GPU)
#   N2D3_LOWQ_GEN_S=4800 (no new step starts after this many seconds; unfinished steps resume on a re-run)
#   N2D3_PLAN_ONLY='sid,...' (smoke)  N2D3_LOWQ_CHECK_BIG=1 (finite guard reads x19 / y_fd* too)
#   scorer (STEP 6): HQ_CODE, HQ_FITS (task a's tables/fits.json: damping / rescale fitted on the MAIN train split),
#   N2D3_LOWQ_FITS_WAIT_S=3600, LOWQ_SCORE_ARGS (extra args, e.g. '--limit 2' in a smoke), N2D3_LOWQ_SCORE=skip
#   (smoke without the scorer: rc 10 is NOT returned, the skip is logged); the scorer's own env (TRAINER_TREE,
#   DATA_TREE, MODEL, LSQ, NSHARD, HQ_MEM_FRACTION, PY) comes from the task env file.
# Steps: 0 inputs + COMMIT.txt; 1 GPU check; 2 queue; 3 P workers (n2d3_sched.sh, dynamic re-split, deadline);
#   4 assemble + summary; 5 finite guard / checker (n2d3_lowq_check.py); 6 SCORE (task a).  Resumable: finished steps
#   (DONE.json) are skipped; a finished score (score/LOWQ_SCORE_DONE) is skipped.
# Exit: the worst rc: 2 inputs; 3 no L40S; 1 a step failed; 5 checker violation; 9 non-finite (finite guard);
#   10 scorer not wired / fits missing; the scorer's own rc otherwise.
set -u
# ---- numerics environment: n2d3_body.sh (de0630ca) VERBATIM (test_n2d3_lowq checks these lines are identical)
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=2
POOLR=/orcd/pool/005/sanaamz/S5_3d
export G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2                     # READ ONLY
export G10P_SRC_WORK=$POOLR/lean_two_jobs/work/run_ltj2                               # READ ONLY
# ---- end of the verbatim block
WHICH=reduced                                     # the plan run_reduced was built from; subsampled per cell below
C=$D/experiments/S5_3d/nn2_data_v3/code
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
T0=$(date +%s)
export N2D3_OUT=${N2D3_OUT:?N2D3_OUT (a FRESH output folder) must be set}
case "$N2D3_OUT" in
  */run_reduced|*/run_reduced/|*/run_reduced/*|*/run_full|*/run_full/*|*/run_pilot*|*/run_reduced_inloop*)
    echo "== STOP: N2D3_OUT=$N2D3_OUT is a production data folder (never written by task b)"; exit 2;;
esac
if [ -d "$N2D3_OUT/steps" ] && [ ! -f "$N2D3_OUT/LOWQ_OUT.txt" ]; then
  echo "== STOP: $N2D3_OUT/steps exists but $N2D3_OUT/LOWQ_OUT.txt does not: not a task-b folder"; exit 2
fi
export N2D3_QBAND=${N2D3_QBAND:-0.2,0.4}
export N2D3_PLAN_PER_CELL=${N2D3_PLAN_PER_CELL:-2}
P=${N2D3_LOWQ_P:-2}
GEN_S=${N2D3_LOWQ_GEN_S:-4800}
export N2D3_DEADLINE_EPOCH=$(( T0 + GEN_S ))
export N2D3_P=$P
mkdir -p "$N2D3_OUT/log"
if [ -f "$N2D3_OUT/LOWQ_OUT.txt" ] && ! grep -q "^band $N2D3_QBAND\$" "$N2D3_OUT/LOWQ_OUT.txt"; then
  echo "== STOP: $N2D3_OUT was made with another band ($(grep '^band' $N2D3_OUT/LOWQ_OUT.txt)); refusing to mix"; exit 2
fi
[ -f "$N2D3_OUT/LOWQ_OUT.txt" ] || printf "task b low-q records\nband %s\nplan %s per_cell %s only %s\ntree %s\nstarted %s\n" \
  "$N2D3_QBAND" "$WHICH" "$N2D3_PLAN_PER_CELL" "${N2D3_PLAN_ONLY:-}" "$D" "$(date)" > "$N2D3_OUT/LOWQ_OUT.txt"
echo "== n2d3 LOW-q task b  band (open) $N2D3_QBAND  plan $WHICH x per-cell $N2D3_PLAN_PER_CELL ${N2D3_PLAN_ONLY:+only $N2D3_PLAN_ONLY}"
echo "== tree $D ($(head -1 $D/COMMIT.txt 2>/dev/null || head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no COMMIT.txt'))  out $N2D3_OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  segment $SEG  P $P  generation deadline $(date -d @$N2D3_DEADLINE_EPOCH 2>/dev/null || echo $N2D3_DEADLINE_EPOCH) (+${GEN_S} s)"
# ---- 0. COMMIT.txt of this task's code (sha256 of every file it runs), into the output folder
{ echo "commit $(head -1 $D/COMMIT.txt 2>/dev/null | awk '{print $NF}')  task b  $(date -u +%FT%TZ)"
  ( cd $D && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/nn2_data_v3/code/*.py experiments/S5_3d/nn2_data_v3/code/*.sh \
    experiments/S5_3d/nn2_data_v3/plan/*.csv experiments/S5_3d/g10p_test/code/g10p.py ) ; } > "$N2D3_OUT/log/code_sha_$SEG.txt"
cp "$N2D3_OUT/log/code_sha_$SEG.txt" "$N2D3_OUT/COMMIT_task_b.txt"
cat "$N2D3_OUT/log/code_sha_$SEG.txt"
cd "$D"
$PY -B -c "import sys; sys.path.insert(0, '$C'); import n2d3_core as K; print('== band', K.q_band())" \
  || { echo "== STOP: N2D3_QBAND=$N2D3_QBAND refused"; exit 2; }
# ---- children are stopped on TERM / INT / USR1 (the launcher TERMs the task near the time limit)
PIDS=""
on_term() { echo "== $1 $(date): stop the workers (DONE markers resume)"; for p in $PIDS; do kill -TERM $p 2>/dev/null; done; wait; exit 124; }
trap 'on_term TERM' TERM; trap 'on_term INT' INT; trap 'on_term USR1' USR1
# ---- 1. GPU check (an L40S visible to JAX)
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
# ---- 2. queue (stale claims dropped, finished samples skipped; every cell's first pick before any second)
$PY -B $C/n2d3.py plan --which $WHICH > "$N2D3_OUT/log/plan_$SEG.md" 2>&1; tail -1 "$N2D3_OUT/log/plan_$SEG.md"
$PY -B $C/n2d3.py queue --which $WHICH 2>&1 | tail -2
# ---- 3. P workers on the shared GPU, dynamic re-split; no new step / worker after the deadline
n2d3_launch() { N2D3_WID=$2 $PY -B $C/n2d3.py worker --case $1 --which $WHICH --wid $2 > "$N2D3_OUT/log/worker_$1_$2_$SEG.log" 2>&1 & }
n2d3_nextcase() { $PY -B $C/n2d3.py nextcase --which $WHICH --running "$1" 2>> "$N2D3_OUT/log/nextcase_$SEG.log" | tail -1; }
source $C/n2d3_sched.sh
NK=$(( (P + 1) / 2 )); NT=$(( P - NK ))
echo "== initial split KH $NK, TGV $NT; P $P $(date)"
n2d3_schedule "$P" "$NK" "$NT"
rk=$SCHED_RC
TG=$(date +%s)
echo "== workers done, worst rc $rk  $(date)  generation wall $(( TG - T0 )) s; queue left: $(ls $N2D3_OUT/queue_$WHICH/todo/*/ 2>/dev/null | grep -c json) todo"
# ---- 4. assemble + summary (no jax)
$PY -B $C/n2d3.py assemble > "$N2D3_OUT/log/assemble_$SEG.log" 2>&1; ra=$?
$PY -B $C/n2d3.py summary > "$N2D3_OUT/log/summary_$SEG.log" 2>&1; rs=$?
echo "== assemble rc $ra ($(tail -1 $N2D3_OUT/log/assemble_$SEG.log)), summary rc $rs (md/N2D3_SUMMARY.md); disk $(du -sh $N2D3_OUT 2>/dev/null | cut -f1)"
# ---- 5. finite guard + checker + per-record / per-step tables (no jax)
BIGF=""; [ "${N2D3_LOWQ_CHECK_BIG:-1}" = "1" ] || BIGF="--no-big"
$PY -B $C/n2d3_lowq_check.py --out "$N2D3_OUT" $BIGF > "$N2D3_OUT/log/check_$SEG.log" 2>&1; rc5=$?
cat "$N2D3_OUT/log/check_$SEG.log" | head -25
TC=$(date +%s)
echo "== check rc $rc5  ($(( TC - TG )) s)"
w=$rk; for r in $ra $rs $rc5; do [ $r -gt $w ] && w=$r; done
# ======================================================================================================================
# ---- 6. SCORE: task (a)'s scorer on the new records (both norms), in this process sequence.  INTEGRATOR: this is the
#      one wiring point.  Contract (a/READY.txt): $PY $HQ_CODE/hq_score_task.py --root <b>/trainer_root --steps <b>/steps
#      --out <b>/score with HQ_FITS=<task a out>/tables/fits.json (beta_f, alpha_f from the MAIN train split, never refitted
#      on b's records).  task (a) runs concurrently: wait (poll 60 s) up to N2D3_LOWQ_FITS_WAIT_S for its fits.json.
# ======================================================================================================================
rc6=0
if [ "${N2D3_LOWQ_SCORE:-run}" = "skip" ]; then
  echo "== STEP 6 SCORE: SKIPPED by N2D3_LOWQ_SCORE=skip (smoke only)"
elif [ $rc5 -ne 0 ]; then
  echo "== STEP 6 SCORE: not run (the checker failed rc $rc5)"
elif [ -f "$N2D3_OUT/score/LOWQ_SCORE_DONE" ]; then
  echo "== STEP 6 SCORE: done earlier ($N2D3_OUT/score/LOWQ_SCORE_DONE): skipped"
elif [ -z "${HQ_CODE:-}" ] || [ ! -f "${HQ_CODE:-/nonexistent}/hq_score_task.py" ] || [ -z "${HQ_FITS:-}" ]; then
  echo "== STEP 6 SCORE: NOT WIRED (HQ_CODE=${HQ_CODE:-unset}, HQ_FITS=${HQ_FITS:-unset}): rc 10"; rc6=10
else
  WAIT=${N2D3_LOWQ_FITS_WAIT_S:-3600}; t=0
  while [ ! -s "$HQ_FITS" ] && [ $t -lt $WAIT ]; do sleep 60 & PIDS=$!; wait $PIDS; PIDS=""; t=$((t + 60)); done
  if [ ! -s "$HQ_FITS" ]; then
    echo "== STEP 6 SCORE: task a's fits $HQ_FITS did not appear in $WAIT s: rc 10"; rc6=10
  else
    mkdir -p "$N2D3_OUT/score"
    cp "$HQ_FITS" "$N2D3_OUT/score/fits_used.json"
    sha256sum "$HQ_FITS" "$HQ_CODE"/*.py > "$N2D3_OUT/score/scorer_sha.txt"
    echo "== STEP 6 SCORE $(date) (fits waited $t s): $PY $HQ_CODE/hq_score_task.py --root $N2D3_OUT/trainer_root --steps $N2D3_OUT/steps --out $N2D3_OUT/score ${LOWQ_SCORE_ARGS:-}"
    HQ_FITS=$HQ_FITS $PY -B $HQ_CODE/hq_score_task.py --root "$N2D3_OUT/trainer_root" --steps "$N2D3_OUT/steps" \
      --out "$N2D3_OUT/score" ${LOWQ_SCORE_ARGS:-} > "$N2D3_OUT/log/score_$SEG.log" 2>&1 &
    PIDS=$!; wait $PIDS; rc6=$?; PIDS=""
    tail -15 "$N2D3_OUT/log/score_$SEG.log"
    [ $rc6 -eq 0 ] && date > "$N2D3_OUT/score/LOWQ_SCORE_DONE"
  fi
fi
echo "== STEP 6 SCORE rc $rc6  ($(( $(date +%s) - TC )) s)"
[ $rc6 -gt $w ] && w=$rc6
echo "== task b walls: generation $(( TG - T0 )) s, assemble+check $(( TC - TG )) s, total $(( $(date +%s) - T0 )) s"
echo "== task b worst rc $w"
echo "$w" > "$N2D3_OUT/log/RC_task_b_$SEG.txt"
exit $w

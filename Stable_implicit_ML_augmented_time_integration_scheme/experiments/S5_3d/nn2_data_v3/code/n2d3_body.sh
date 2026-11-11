#!/bin/bash
# n2d3_body.sh -- the body of the NN2 data v3 jobs (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md).  NOT SUBMITTED.
# Sourced by n2d3.slurm (GPU; N2D3_WHICH = pilot | full | reduced) and n2d3_dry.slurm (CPU dry run, N2D3_DRY=1) with
# S5_CODE_ROOT=<deployed tree>.  Gate: the g10p phase-1 test (job 28540274) has passed AND Sanaa said go.
#   0. environment = the phase-1 body's numerics settings (g10p_body.sh) verbatim
#   1. GPU check (an L40S visible to JAX)
#   2. smoke: ONE pilot step end to end (KH N 100, step 33) with the Newton diagnostic; a failure aborts the job with its rc
#      (marker smoke/SMOKE_OK: a requeued job does not redo it)
#   3. the shared work queue rebuilt (stale claims of an earlier segment dropped, finished samples skipped); P from the
#      smoke's measured peak GPU memory (80-85 % fill, OOM preflight may stop: rc 8); P worker processes on the one GPU,
#      split between the cases by expected cost; each claims sample groups by atomic rename, longest expected first, one
#      in-memory reference sweep per group; per-sample DONE.json (written last): a requeue redoes only unfinished samples
#   4. assemble (the trainer's layout, hard links) and summary (no jax)
# Exit: the WORST rc (smoke, lanes, assemble, summary); 3 no L40S; 6 restart cap; 7 disk.  USR1 (600 s before the limit):
# lanes stopped, requeue, exit 0.  Nothing is written outside N2D3_OUT (the reference history lives in memory).
set -u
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
WHICH=${N2D3_WHICH:-reduced}                                                         # ruling 1 (9 Nov night): reduced first
case "$WHICH" in pilot|full|reduced) ;; *) echo "== STOP: N2D3_WHICH=$WHICH (pilot | full | reduced)"; exit 2;; esac
if [ "$WHICH" = "full" ] && [ "${N2D3_FULL_APPROVED:-0}" != "1" ]; then
  echo "== STOP: N2D3_WHICH=full needs N2D3_FULL_APPROVED=1 (ruling 1: the full set only after Sanaa has looked at the reduced set)"; exit 2
fi
# merge 10 Nov: the net input is REQUIRED (no default): 'none' = plain g10p, or a v2.1 net checkpoint dir trained on
# g10p data (the label is checked by n2d3.py; a mismatch is refused with rc 2 before any scheme runs)
if [ -z "${N2D3_NET:-}" ]; then echo "== STOP: N2D3_NET is not set ('none' or a v2.1 net checkpoint directory; required)"; exit 2; fi
if [ "$N2D3_NET" != "none" ] && [ ! -f "$N2D3_NET/manifest.json" ]; then echo "== STOP: N2D3_NET=$N2D3_NET has no manifest.json"; exit 2; fi
export N2D3_NET
# Sanaa's ruling (11 Nov, SETTLED): with the net on, the stop reads D = d + c.  Job input, default D ('d' only on request)
export N2D3_V3_NET_STOP_READS=${N2D3_V3_NET_STOP_READS:-D}
case "$N2D3_V3_NET_STOP_READS" in D|d) ;; *) echo "== STOP: N2D3_V3_NET_STOP_READS=$N2D3_V3_NET_STOP_READS: D | d"; exit 2;; esac
# in-loop round (11 Nov): a net in the loop needs (a) N2D3_NET_SHA256 = the pinned weights sha256 (n2d3_core.net_input
# refuses a mismatch, rc 2) and (b) an EXPLICIT fresh N2D3_OUT (never the out-of-loop default run_$WHICH); the first
# segment writes N2D3_OUT/NET_INPUT.txt and every later segment must name the same net (one data run = one net)
if [ "$N2D3_NET" != "none" ] && [ -z "${N2D3_DRY:-}" ]; then
  case "${N2D3_NET_SHA256:-}" in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) [ ${#N2D3_NET_SHA256} -eq 64 ] || { echo "== STOP: N2D3_NET_SHA256 is not a full sha256"; exit 2; };;
    *) echo "== STOP: a net in the loop needs N2D3_NET_SHA256 (the pinned 64-hex weights sha256)"; exit 2;;
  esac
  [ -n "${N2D3_OUT:-}" ] || { echo "== STOP: a net in the loop needs an explicit fresh N2D3_OUT (no default)"; exit 2; }
  case "$(readlink -f "$N2D3_OUT" 2>/dev/null || echo "$N2D3_OUT")" in
    "$(readlink -f "$POOLR/nn2_data_v3/run_$WHICH" 2>/dev/null || echo "$POOLR/nn2_data_v3/run_$WHICH")")
      echo "== STOP: N2D3_OUT=$N2D3_OUT is the out-of-loop run's folder"; exit 2;;
  esac
  export N2D3_NET_SHA256
fi
export N2D3_OUT=${N2D3_OUT:-$POOLR/nn2_data_v3/run_$WHICH}                            # records on the pool (~420 GB free)
if [ -z "${N2D3_DRY:-}" ]; then
  NI="net $N2D3_NET sha ${N2D3_NET_SHA256:-none} which $WHICH stop_reads $N2D3_V3_NET_STOP_READS"
  if [ -f "$N2D3_OUT/NET_INPUT.txt" ]; then
    [ "$(cat "$N2D3_OUT/NET_INPUT.txt")" = "$NI" ] || { echo "== STOP: $N2D3_OUT was made with '$(cat "$N2D3_OUT/NET_INPUT.txt")', this job says '$NI'"; exit 2; }
  elif [ -d "$N2D3_OUT/steps" ] && [ "$N2D3_NET" != "none" ]; then
    echo "== STOP: $N2D3_OUT has steps but no NET_INPUT.txt: not a fresh output folder for a net in the loop"; exit 2
  else
    mkdir -p "$N2D3_OUT" && printf '%s
' "$NI" > "$N2D3_OUT/NET_INPUT.txt"
  fi
fi
DIAG=""; [ "$WHICH" = "pilot" ] && DIAG="--diag-both"
C=$D/experiments/S5_3d/nn2_data_v3/code
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$N2D3_OUT/log"
echo "== net input N2D3_NET=$N2D3_NET  sha ${N2D3_NET_SHA256:-none}  stop reads $N2D3_V3_NET_STOP_READS (net on only)"
echo "== n2d3 $WHICH  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $N2D3_OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
( cd $D && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/nn2_data_v3/code/*.py experiments/S5_3d/nn2_data_v3/code/*.sh \
  experiments/S5_3d/nn2_data_v3/plan/*.csv experiments/S5_3d/g10p_test/code/g10p.py ) | tee "$N2D3_OUT/log/code_sha_$SEG.txt"
if [ "${SLURM_RESTART_COUNT:-0}" -gt "${N2D3_MAX_RESTARTS:-50}" ]; then echo "== STOP: restart cap"; exit 6; fi
cd "$D"
if [ -n "${N2D3_DRY:-}" ]; then
  # ---- CPU dry run: (0) the preemption / restart test (numpy toy through the SAME lane loop and run_step: hard kill
  #      mid-write, resume, SIGTERM, resume; records compared with an uninterrupted run); plan; the real KH path up to the
  #      GPU check (expected stop); the 16^3 wiring case end to end; summary
  export JAX_PLATFORMS=cpu
  DRY=$N2D3_OUT/dry_$SEG; mkdir -p $DRY
  $PY -B $C/n2d3_restart_test.py --out $DRY/restart > $DRY/restart.log 2>&1; r0=$?
  echo "== restart test rc $r0"; grep "OK  \|FAIL\|SKIP\|restart test:" $DRY/restart.log
  $PY -B $C/n2d3.py plan --which $WHICH > $DRY/plan.txt 2>&1; echo "== plan rc $?"; tail -1 $DRY/plan.txt
  N2D3_OUT=$DRY/kh $PY -B $C/n2d3.py smoke > $DRY/kh_smoke.log 2>&1; r1=$?
  if grep -q "no GPU visible to JAX" $DRY/kh_smoke.log; then echo "== real KH path reached the GPU check (rc $r1): OK"; a=0
  else echo "== real KH path did NOT reach the GPU check (rc $r1):"; tail -30 $DRY/kh_smoke.log; a=1; fi
  $PY -B $C/n2d3.py toy16 --out $DRY/toy16 > $DRY/toy16.log 2>&1; r2=$?
  echo "== toy16 (2 steps through run_step + assemble on CPU) rc $r2"; grep "TGV16\|FAILED\|Traceback\|assembled" $DRY/toy16.log | head -20
  N2D3_OUT=$DRY/toy16 $PY -B $C/n2d3.py summary > $DRY/summary.log 2>&1; r3=$?
  echo "== summary rc $r3"; head -20 $DRY/toy16/md/N2D3_SUMMARY.md 2>/dev/null
  # ---- merge 10 Nov: the net path (TEST-ONLY dummy v2.1 nets, untrained): a g10s-labelled net is refused (rc 2, no
  #      record); a g10p-labelled net runs the 16^3 case through run_step with the net in full steps and pieces
  $PY -B $C/n2d3.py dummynet --out $DRY/dummy_g10p --label g10p > $DRY/dummynet.log 2>&1 && \
    $PY -B $C/n2d3.py dummynet --out $DRY/dummy_g10s --label g10s >> $DRY/dummynet.log 2>&1; r4=$?
  echo "== dummy nets rc $r4"
  N2D3_NET=$DRY/dummy_g10s $PY -B $C/n2d3.py toy16 --out $DRY/toy16_bad > $DRY/toy16_bad.log 2>&1; r5=$?
  if [ $r5 -eq 2 ] && grep -q "NET INPUT REFUSED" $DRY/toy16_bad.log && [ ! -d $DRY/toy16_bad/steps ]; then
    echo "== net label mismatch refused (rc 2, nothing run): OK"; b=0
  else echo "== net label mismatch NOT refused (rc $r5):"; tail -5 $DRY/toy16_bad.log; b=1; fi
  N2D3_NET=$DRY/dummy_g10p $PY -B $C/n2d3.py toy16 --out $DRY/toy16_net > $DRY/toy16_net.log 2>&1; r6=$?
  echo "== toy16 with the dummy g10p net rc $r6"; grep "net input\|TGV16\|FAILED\|Traceback\|assembled" $DRY/toy16_net.log | head -20
  $PY -B $C/n2d3_netcheck.py $DRY/toy16_net > $DRY/netcheck.log 2>&1; r7=$?
  echo "== net records check rc $r7"; tail -12 $DRY/netcheck.log
  # ---- in-loop round (11 Nov): a wrong pinned sha is refused (rc 2, nothing run); the right pin runs, and the net run's
  #      records are assembled under in/<split>_loop (the trainer's in-loop layout)
  N2D3_NET=$DRY/dummy_g10p N2D3_NET_SHA256=$(printf '0%.0s' $(seq 64)) $PY -B $C/n2d3.py toy16 --out $DRY/toy16_pin_bad > $DRY/toy16_pin_bad.log 2>&1; r8=$?
  if [ $r8 -eq 2 ] && grep -q "NET INPUT REFUSED" $DRY/toy16_pin_bad.log && [ ! -d $DRY/toy16_pin_bad/steps ]; then
    echo "== pinned sha mismatch refused (rc 2, nothing run): OK"; c=0
  else echo "== pinned sha mismatch NOT refused (rc $r8):"; tail -5 $DRY/toy16_pin_bad.log; c=1; fi
  NL=$(find $DRY/toy16_net/trainer_root/in -name meta.json 2>/dev/null | grep -c _loop/); NO=$(find $DRY/toy16_net/trainer_root/out -name meta.json 2>/dev/null | wc -l)
  if [ "$NL" -gt 0 ] && [ "$NO" -eq 0 ]; then echo "== net run assembled under in/<split>_loop ($NL folders, 0 under out/): OK"; e=0
  else echo "== net run layout WRONG: $NL folders under in/*_loop, $NO under out/"; e=1; fi
  w=$(( a > r2 ? a : r2 )); w=$(( w > r3 ? w : r3 )); w=$(( w > r0 ? w : r0 ))
  for r in $r4 $b $r6 $r7 $c $e; do [ $r -gt $w ] && w=$r; done; echo "== DRY worst rc $w"; exit $w
fi
# ---- 1. GPU check
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
# the PHYSICAL GPU memory for P (10 Nov): JAX's bytes_limit is a per-process cap, not what the P workers share
GT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
[ -n "$GT" ] && export N2D3_GPU_TOTAL_GB=$(awk -v m="$GT" 'BEGIN{printf "%.2f", m/1024}') && echo "== GPU total $N2D3_GPU_TOTAL_GB GiB (for P)"
# ---- USR1 (600 s before the limit) at ANY stage: stop the children, requeue (DONE markers resume)
PIDS=""
on_usr1() { echo "== USR1 $(date): time limit near: stop the workers, requeue (DONE markers resume)"
            for p in $PIDS; do kill -TERM $p 2>/dev/null; done; wait
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
# ---- 2. smoke (first task; aborts the job on failure); run in the background so the trap can act
if [ ! -f "$N2D3_OUT/smoke/SMOKE_OK" ]; then
  $PY -B $C/n2d3.py smoke > "$N2D3_OUT/log/smoke_$SEG.log" 2>&1 &
  PIDS=$!; wait $PIDS; src=$?; PIDS=""
  tail -15 "$N2D3_OUT/log/smoke_$SEG.log"
  if [ $src -ne 0 ]; then echo "== SMOKE FAILED rc $src: job aborted (log/smoke_$SEG.log)"; exit $src; fi
  mkdir -p "$N2D3_OUT/smoke"; date > "$N2D3_OUT/smoke/SMOKE_OK"; echo "== smoke OK"
fi
# ---- 3. queue, P, workers (parallel, one GPU)
$PY -B $C/n2d3.py queue --which $WHICH 2>&1 | tail -2
PL=$($PY -B $C/n2d3.py pcount --which $WHICH 2> "$N2D3_OUT/log/pcount_$SEG.log" | tail -1); rp=$?
cat "$N2D3_OUT/log/pcount_$SEG.log"; echo "== $PL"
read -r _ P NK NT <<< "$PL"
if [ "${P:-0}" -eq 0 ]; then echo "== OOM PREFLIGHT refused (pcount rc $rp): no worker started"; exit 8; fi
export N2D3_P=$P                      # pcount already applies N2D3_P_OVERRIDE / P_THROUGHPUT (<= the memory P)
# dynamic re-split (10 Nov): P slots kept busy; a worker exits when its case's todo is empty and the free slot gets a
# new worker for the case with the most expected todo seconds per worker (n2d3_sched.sh, n2d3_core.next_case)
n2d3_launch() { N2D3_WID=$2 $PY -B $C/n2d3.py worker --case $1 --which $WHICH --wid $2 $DIAG > "$N2D3_OUT/log/worker_$1_$2_$SEG.log" 2>&1 & }
n2d3_nextcase() { $PY -B $C/n2d3.py nextcase --which $WHICH --running "$1" 2>> "$N2D3_OUT/log/nextcase_$SEG.log" | tail -1; }
source $C/n2d3_sched.sh
echo "== initial split KH $NK, TGV $NT; P $P $(date)"
n2d3_schedule "$P" "$NK" "$NT"
rk=$SCHED_RC; rt=0
echo "== workers done, worst rc $rk  $(date); queue left: $(ls $N2D3_OUT/queue_$WHICH/todo/*/ 2>/dev/null | grep -c json) todo, $(ls $N2D3_OUT/queue_$WHICH/claimed 2>/dev/null | wc -l) claimed"
# ---- 4. assemble + summary (no jax)
$PY -B $C/n2d3.py assemble > "$N2D3_OUT/log/assemble_$SEG.log" 2>&1; ra=$?
$PY -B $C/n2d3.py summary > "$N2D3_OUT/log/summary_$SEG.log" 2>&1; rs=$?
echo "== assemble rc $ra, summary rc $rs (md/N2D3_SUMMARY.md); disk $(du -sh $N2D3_OUT 2>/dev/null | cut -f1)"
w=$rk; for r in $rt $ra $rs; do [ $r -gt $w ] && w=$r; done
echo "== worst rc $w"
exit $w

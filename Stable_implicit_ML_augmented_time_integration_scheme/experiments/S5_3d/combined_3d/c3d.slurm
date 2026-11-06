#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails (memory orcd-bad-node3006); node4207: job 28061413's GPU
                                    # was full before any component ran (driver OOM, job's own peak 1.4 GB; LOG.md D2)
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00           # the partition's limit; USR1 900 s before it -> requeue (resume)
#SBATCH --requeue                   # pre-emption: requeued; every stage resumes from its finished markers
#SBATCH --signal=B:USR1@900
#SBATCH -J c3d_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/combined_3d/run_c3d/log/%x.%j.log
#SBATCH --open-mode=append
# THE COMBINED 3-D JOB (Sanaa 6 Nov: every pending 3-D component in ONE job; combined_3d/PLAN.md).  Each component runs
# its OWN deployed tree and its OWN script, unchanged (its sha gates, pass rules, records):
#   A  full-T comparison, frozen-alpha0 smooth flux        s5_trees/67a570ea   smooth_flux_cmp/sfc.slurm
#   B  full-T comparison, smoothed wave-speed flux         s5_trees/2ad0550d   smooth_flux_cmp/sfc.slurm
#   C  screening of the 3 new low-q cases (gate)           s5_trees/49f80b94   lowq_new_cases/lq.slurm
#   D  validation of the smooth positivity treatment (gate) s5_trees/f3492d8b  smooth_positivity/spv.slurm
#   D-arms  heaters + smooth positivity, both fluxes (iff D PASS)   combined_3d/code/c3_chain.sh + spc.py in the
#   C-arms  each passing new case, both fluxes (iff C PASS)         two arm trees (this one = smooth speed, LFTREE below
#                                                                   = frozen alpha0) + lqc.py
# Stage 0 every segment: DRYRUN=1 of every component script (all sha gates, inputs, plans, import walks; no jax) + the
#   wrapper manifests; any failure = STOP.  Stage 1: C and D in parallel (their pass rules unchanged); a component that
#   ends with rc != 0 is rerun ALONE once (resume).  Then c3_gates.py writes verdicts.json + membership.json (run record)
#   BEFORE stage 2.  Stage 2: the new cases' L40S prices (alone), then every member chain in parallel under ONE global
#   slot limit of 4 python processes (sitecustomize shim; retimes run alone).
#   cd <this tree>/experiments/S5_3d/combined_3d && sbatch --export=ALL,S5_CODE_ROOT=<this tree> c3d.slurm
# Dry run (login node, no jax): DRYRUN=1 S5_CODE_ROOT=<this tree> bash c3d.slurm
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
SELF=${S5_CODE_ROOT:?S5_CODE_ROOT = this tree}
TR=$HOME/s5_trees
SI=Stable_implicit_ML_augmented_time_integration_scheme
LFTREE_COMMIT=111328d2b48cad04b6a319a8a7b51cce56b9e5f7
TA=$TR/67a570ea/$SI; TB=$TR/2ad0550d/$SI; TC=$TR/49f80b94/$SI; TD=$TR/f3492d8b/$SI
TXS=$SELF; TXL=$TR/${LFTREE_COMMIT:0:8}/$SI
RUN=${C3D_RUN:-$MAIN/experiments/S5_3d/combined_3d/run_c3d}
POOLR=/orcd/pool/005/sanaamz/S5_3d/combined_3d/run_c3d
ST=$RUN/state
PY=$MAIN/env/bin/python
G10OUT=$MAIN/experiments/S5_3d/g10_fullrun/run_g10
PREVOUT=$MAIN/experiments/S5_3d/halves_fd_relstop/run_hfr
OLDF=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d
PRICE_OLD=$OLDF/prices/cost_breakeven_3d_like_1d
SEG=${SLURM_JOB_ID:-dry}_${SLURM_RESTART_COUNT:-0}
LOG=$RUN/log
mkdir -p "$LOG" "$ST"
echo "== combined 3-D job  self $SELF ($(head -1 $SELF/DEPLOY_COMMIT.txt 2>/dev/null))  lf arm tree $TXL  run $RUN"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "${C3D_MAX_RESTARTS:-60}" ]; then
  echo "restart cap reached $(date)" > "$RUN/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6; fi
on_usr1() { echo "== USR1 $(date): time limit near: requeue (every stage resumes)"; echo "$(date) $SEG" >> "$ST/usr1.txt"
            scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
bgwait() { "$@" & local p=$!; wait $p; return $?; }      # a background child + wait: the USR1 trap can fire
# ------------------------------------------------------------------------------------------------ stage 0: identity gates
for t in "$TA" "$TB" "$TC" "$TD" "$TXS" "$TXL"; do
  [ -f "$t/DEPLOY_COMMIT.txt" ] || { echo "== STOP: tree $t is not deployed"; exit 4; }
  echo "== tree $t: $(head -1 $t/DEPLOY_COMMIT.txt)"
done
for x in "TA:67a570ea" "TB:2ad0550d" "TC:49f80b94" "TD:f3492d8b" "TXL:${LFTREE_COMMIT:0:8}"; do
  v=${x%%:*}; want=${x##*:}; t=${!v}
  grep -q "commit $want" "$t/DEPLOY_COMMIT.txt" || { echo "== STOP: $t carries $(head -1 $t/DEPLOY_COMMIT.txt), not $want"; exit 4; }
done
for t in "$TXS" "$TXL"; do
  ( cd "$t/experiments/S5_3d/combined_3d/code" && sha256sum -c --quiet C3D_MANIFEST.sha256 ) || { echo "== STOP: combined_3d manifest fails in $t"; exit 4; }
done
cmp -s "$TXS/experiments/S5_3d/combined_3d/code/C3D_MANIFEST.sha256" "$TXL/experiments/S5_3d/combined_3d/code/C3D_MANIFEST.sha256" \
  || { echo "== STOP: the two arm trees carry different wrapper manifests"; exit 4; }
echo "== wrapper manifests ok (both arm trees, byte-equal)"
SC=$( cd /tmp && env -u PYTHONPATH $PY -c "import importlib.util as u; s = u.find_spec('sitecustomize'); print(s.origin if s else 'none')" )
[ "$SC" = none ] || { echo "== STOP: the venv already has a sitecustomize ($SC): the slot shim would shadow it"; exit 4; }
pre() {   # pre <name> <tree> <script> [env ...]: the component's own dry run (its every gate; no jax)
  local nm=$1 t=$2 s=$3; shift 3
  ( cd "$(dirname "$t/$s")" && env DRYRUN=1 S5_CODE_ROOT="$t" "$@" bash "$t/$s" ) > "$LOG/preflight_${nm}_$SEG.log" 2>&1
  local r=$?; echo "== preflight $nm ($t/$s): rc $r  (log preflight_${nm}_$SEG.log)"; return $r
}
P0=0
pre A "$TA" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre B "$TB" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre C "$TC" experiments/S5_3d/lowq_new_cases/lq.slurm || P0=1
pre D "$TD" experiments/S5_3d/smooth_positivity/spv.slurm || P0=1
pre XS "$TXS" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre XL "$TXL" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
[ $P0 = 0 ] || { echo "== STOP: a component's identity / sha gates failed (preflight logs)"; exit 4; }
echo "== stage 0: every component tree proven (its own gates)"
# GPU-empty gate (D2, 6 Nov: job 28061413 on node4207 got a GPU that was already full -- driver-level out-of-memory at
# context creation / CUBIN load while the job's own processes peaked at 1.4 GB -- and every component died in seconds).
# Called where none of this job's processes is alive, so any memory in use is not ours: STOP (exit 3), launch nothing.
gpu_clean() {   # gpu_clean <where>
  local used apps rows n cvd max=${C3D_GPU_USED_MAX_MIB:-2048}
  case $max in ''|*[!0-9]*) echo "== STOP: C3D_GPU_USED_MAX_MIB=$max is not an integer"; return 1;; esac
  rows=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')
  n=$(printf '%s\n' "$rows" | grep -c .)
  echo "== GPUs listed before $1 (index,uuid,MiB used): $(printf '%s' "$rows" | tr '\n' ';')  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if [ "$n" = 1 ]; then used=${rows##*,}
  else   # nvidia-smi ignores CUDA_VISIBLE_DEVICES: pick the allocated GPU by index or UUID, else refuse to guess
    cvd=${CUDA_VISIBLE_DEVICES:-}; cvd=${cvd%%,*}
    used=$(printf '%s\n' "$rows" | awk -F, -v c="$cvd" 'c != "" && ($1 == c || $2 == c) {print $3; exit}')
    [ -n "$used" ] || { echo "== STOP: $n GPUs listed and none matches CUDA_VISIBLE_DEVICES before $1"; return 1; }
  fi
  echo "== GPU memory used before $1: ${used:-unreadable} MiB (compute apps, often blind to other jobs: ${apps:-none})"
  case $used in ''|*[!0-9]*) echo "== STOP: GPU memory.used unreadable before $1"; return 1;; esac
  if [ "$used" -gt "$max" ]; then
    echo "$(date) $(hostname) job ${SLURM_JOB_ID:-none} before $1: GPU used $used MiB; apps: ${apps:-none}" >> "$ST/gpu_not_empty.txt"
    echo "== STOP: the allocated GPU on $(hostname) already holds $used MiB before $1 (none of this job's processes is alive): exclude the node, resubmit"
    return 1
  fi
}
if [ -n "$DRY" ]; then
  ( cd "$TXS" && S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments $PY -B experiments/S5_3d/combined_3d/code/test_c3d.py > "$LOG/dry_test_c3d.log" 2>&1 ) && echo "== test_c3d.py passes here" || { echo "== STOP: test_c3d.py"; exit 4; }
  echo "== DRY RUN: stage 1 = C ($TC lq.slurm -> $RUN/stage1_lq) || D ($TD spv.slurm -> $RUN/stage1_spv); stage 2 = A, B (+ D arms, + C arms by membership)"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu' and 'L40S' in d.device_kind, d; print('== GPU:', d.device_kind)" || { echo "== STOP: no L40S visible to JAX"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
gpu_clean "stage 1" || exit 3
# time-out shim for stage 1 (C and D share one GPU; each was sized for a GPU alone): every `timeout S cmd` x C3_TO_SCALE
SHIM=$POOLR/shim_$SEG; mkdir -p "$SHIM"
printf '#!/bin/bash\nd=$1; shift\ncase $d in *[!0-9]*|"") exec /usr/bin/timeout "$d" "$@";; esac\nexec /usr/bin/timeout $((d * ${C3_TO_SCALE:-2})) "$@"\n' > "$SHIM/timeout"
chmod +x "$SHIM/timeout"
# ------------------------------------------------------------------------------------------------ stage 1: the gates
runC() { bgwait env PATH="$SHIM:$PATH" S5_CODE_ROOT="$TC" LQ_OUT="$RUN/stage1_lq" LQ_MAX_RESTARTS=60 \
           bash "$TC/experiments/S5_3d/lowq_new_cases/lq.slurm" >> "$LOG/stage1_C.log" 2>&1; }
runD() { bgwait env PATH="$SHIM:$PATH" S5_CODE_ROOT="$TD" SPV_OUT="$RUN/stage1_spv" SPV_MAX_RESTARTS=60 \
           bash "$TD/experiments/S5_3d/smooth_positivity/spv.slurm" >> "$LOG/stage1_D.log" 2>&1; }
if [ ! -f "$ST/stage1.done" ]; then
  echo "== STAGE 1 (C || D)  $(date)"
  pc= pd=
  [ -f "$ST/C.rc" ] || { ( runC; echo $? > "$ST/C.rc" ) & pc=$!; }
  [ -f "$ST/D.rc" ] || { ( runD; echo $? > "$ST/D.rc" ) & pd=$!; }
  for p in $pc $pd; do while kill -0 $p 2>/dev/null; do wait $p; done; done
  echo "== stage 1 parallel: C rc $(cat $ST/C.rc), D rc $(cat $ST/D.rc)  $(date)"
  for x in C D; do
    if [ "$(cat $ST/$x.rc)" != 0 ] && [ ! -f "$ST/$x.solo.rc" ]; then
      # a dirty GPU here would fail the solo rerun and freeze membership: STOP before any marker is written
      gpu_clean "the solo rerun of $x" || { mv "$ST/$x.rc" "$ST/$x.rc.dirtygpu_$SEG"; exit 3; }
      echo "== stage 1: $x ended rc $(cat $ST/$x.rc) in the shared run: rerun ALONE once (resume)  $(date)"
      run$x; echo $? > "$ST/$x.solo.rc"; echo "== stage 1: $x alone rc $(cat $ST/$x.solo.rc)"
    fi
  done
  # a GPU that became dirty during stage 1 means the stage-1 records may be environment failures: no stage1.done,
  # no membership; the failed component's rc files are set aside so a resumed segment reruns it
  if ! gpu_clean "stage1.done"; then
    for x in C D; do f=$ST/$x.solo.rc; [ -f "$f" ] || f=$ST/$x.rc        # decide by the FINAL rc (solo, else shared)
      [ "$(cat "$f" 2>/dev/null)" = 0 ] && continue
      for g in "$ST/$x.rc" "$ST/$x.solo.rc"; do [ -f "$g" ] && mv "$g" "$g.dirtygpu_$SEG"; done; done
    exit 3
  fi
  touch "$ST/stage1.done"
fi
$PY -B "$TXS/experiments/S5_3d/combined_3d/code/c3_gates.py" --lq-tree "$TC" --lq-out "$RUN/stage1_lq" \
    --spv-out "$RUN/stage1_spv" --record "$ST" || { echo "== STOP: c3_gates refused"; exit 5; }
MEM=$ST/membership.json
mval() { $PY -c "import json, sys; v = json.load(open(sys.argv[1]))['membership'][sys.argv[2]]; print(','.join(v) if isinstance(v, list) else ('1' if v else ''))" "$MEM" "$1"; }
DMEM=$(mval D_spc_soft); CMEM=$(mval C_lqc_soft)
echo "== membership (run record $MEM): A, B always; D arms $([ -n "$DMEM" ] && echo ON || echo off); new cases [${CMEM}]"
LQCASES=""; for c in ${CMEM//,/ }; do LQCASES="$LQCASES ${c}_64"; done
# ------------------------------------------------------------------------------------------------ stage 2
gpu_clean "stage 2" || exit 3
PRICE_NEW=$RUN/prices
lqenv() { echo "C3D_LQ_SCREEN=$RUN/stage1_lq C3D_LQ_CASES=$CMEM C3D_LQ_ROOT=$POOLR/$1/lq"; }
for c in $LQCASES; do
  [ -f "$ST/prices_$c.rc" ] && [ "$(cat $ST/prices_$c.rc)" = 0 ] && continue
  echo "== prices $c (alone on the GPU)  $(date)"
  ( cd "$TXS" && bgwait env $(lqenv C_lqc_soft) XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
      S5_CODE_ROOT="$TXS" S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments \
      HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments \
      $PY -B experiments/S5_3d/combined_3d/code/lqc.py prices --case "$c" --price-root "$PRICE_NEW" ) >> "$LOG/prices_$c.log" 2>&1
  echo $? > "$ST/prices_$c.rc"; echo "== prices $c rc $(cat $ST/prices_$c.rc)"
done
SEM=$POOLR/sem_$SEG; mkdir -p "$SEM"
cp "$TXS/experiments/S5_3d/combined_3d/code/sitecustomize.py" "$SEM/sitecustomize.py"
SEMENV="C3D_SEM_DIR=$SEM C3D_SLOTS=${C3D_SLOTS:-4} PYTHONPATH=$SEM"
declare -A CH
chain_sfc() {   # chain_sfc <name> <tree>: the full job's own script
  local nm=$1 t=$2
  env $SEMENV C3D_CHAIN=$nm S5_CODE_ROOT="$t" SFC_OUT="$RUN/$nm" SFC_WORK="$POOLR/$nm/work" \
      FOC_LASTFIELD="$POOLR/$nm/lastfield" SFC_MAX_RESTARTS=60 SFC_SLOTS=4 \
      bash "$t/experiments/S5_3d/smooth_flux_cmp/sfc.slurm"
}
chain_x() {     # chain_x <name> <tree> <driver> [env ...]: a gated chain (c3_chain.sh)
  local nm=$1 t=$2 drv=$3; shift 3
  env $SEMENV C3D_CHAIN=$nm "$@" D="$t" DRV="$drv" OUT="$RUN/$nm" WORK="$POOLR/$nm/work" FOC_LASTFIELD="$POOLR/$nm/lastfield" \
      SG="$RUN/$nm/stock_gate" G10OUT="$G10OUT" PREVOUT="$PREVOUT" OLDF="$OLDF" PY="$PY" \
      bash "$t/experiments/S5_3d/combined_3d/code/c3_chain.sh"
}
launch() {      # launch <name> <function and args>
  local nm=$1; shift
  if [ -f "$ST/$nm.rc" ]; then echo "== chain $nm: finished earlier (rc $(cat $ST/$nm.rc)), not rerun"; return 0; fi
  for c in $LQCASES; do case $nm in C_*) [ "$(cat $ST/prices_$c.rc 2>/dev/null)" = 0 ] || { echo "== chain $nm: no price table for $c: not launched"; echo 8 > "$ST/$nm.rc"; return 0; };; esac; done
  mkdir -p "$RUN/$nm"; touch "$SEM/active_$nm"
  ( "$@" >> "$LOG/chain_$nm.log" 2>&1; r=$?; echo $r > "$ST/$nm.rc"; touch "$SEM/done_$nm"; echo "== chain $nm ended rc $r  $(date)" ) &
  CH[$nm]=$!; echo "== chain $nm launched (pid $!)  $(date)"
}
echo "== STAGE 2  $(date)"
launch A_sfc_lf0 chain_sfc A_sfc_lf0 "$TA"
launch B_sfc_soft chain_sfc B_sfc_soft "$TB"
if [ -n "$DMEM" ]; then
  launch D_spc_lf0 chain_x D_spc_lf0 "$TXL" spc.py PRICE_ROOT="$PRICE_OLD"
  launch D_spc_soft chain_x D_spc_soft "$TXS" spc.py PRICE_ROOT="$PRICE_OLD"
fi
if [ -n "$LQCASES" ]; then
  launch C_lqc_lf0 chain_x C_lqc_lf0 "$TXL" lqc.py PRICE_ROOT="$PRICE_NEW" $(lqenv C_lqc_lf0)
  launch C_lqc_soft chain_x C_lqc_soft "$TXS" lqc.py PRICE_ROOT="$PRICE_NEW" $(lqenv C_lqc_soft)
fi
for p in "${CH[@]:-}"; do [ -n "$p" ] || continue; while kill -0 $p 2>/dev/null; do wait $p; done; done
echo "== STAGE 2 done  $(date)"
{ echo "# Combined 3-D job: chain results ($(date))"; echo; echo "membership: $(cat $MEM)"; echo
  for f in "$ST"/*.rc; do echo "- $(basename $f .rc): rc $(cat $f)"; done; } > "$RUN/C3D_STATUS.md"
cat "$RUN/C3D_STATUS.md"
# exit status (D2): 0 when at least one component ended rc 0 (C / D by their final rc -- the solo rerun when there was
# one -- or any stage-2 chain); 1 when EVERY component failed (job 28061413 reported exit 0 with all of them rc 1)
ANYOK=0
for x in C D; do f=$ST/$x.solo.rc; [ -f "$f" ] || f=$ST/$x.rc; [ "$(cat "$f" 2>/dev/null)" = 0 ] && ANYOK=1; done
for f in "$ST"/[ABCD]_*.rc; do [ -f "$f" ] && [ "$(cat "$f")" = 0 ] && ANYOK=1; done
[ $ANYOK = 1 ] || { echo "== every component failed: job exit 1  $(date)"; exit 1; }
exit 0

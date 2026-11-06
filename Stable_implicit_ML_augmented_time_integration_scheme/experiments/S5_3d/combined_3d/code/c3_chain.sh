#!/bin/bash
# c3_chain.sh -- one GATED stage-2 chain of the combined 3-D job (combined_3d/PLAN.md section 4): the smooth-positivity
# heater arms (DRV = spc.py) or the passing new low-q cases (DRV = lqc.py), in ONE flux tree (D = s5_trees/<commit>).
# smooth_flux_cmp/code/sfc_stages.sh's pool, task set and stages, scoped to the chain's cases (DRV caselist) and the
# low-q stock identity GATE (gate-prep + foc.py identity --part lowq, the tree's own, production flux).  Every python
# command is the full job's (sfc.py through the wrapper DRV); every finished reference / row / search is skipped on a
# resume.  Run by c3d.slurm with: D, DRV, OUT, WORK, FOC_LASTFIELD, SG, G10OUT, PREVOUT, OLDF, PRICE_ROOT, PY exported.
#   gates first (before python touches the GPU): DRYRUN=1 bash <tree>/.../sfc.slurm (every sha gate of the tree, the
#   read-only inputs, the plan, the import walk) + the combined_3d manifest of the wrappers (sha256sum -c).
set -u
SLOTS=${C3_CHAIN_SLOTS:-4}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${C3_MEMFRAC:-0.22}
export C3D_ARK3_RULED=1
# the environment of smooth_flux_cmp/sfc.slurm, verbatim (the full job's numerics settings)
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D
export S5_SOLVE_TOL=1e-12
export S5_PIECE_FLOOR=1e-9
export S5_ENFORCE_ACFL=0
unset JAX_PLATFORMS
run() { echo "== RUN $*"; "$@" & local p=$!; wait $p; return $?; }
CD=$D/experiments/S5_3d/smooth_flux_cmp/code
XD=$D/experiments/S5_3d/combined_3d/code
SF="$PY -B $XD/$DRV"
PLAIN="$PY -B $CD/sfc.py"
FO="$PY -B $D/experiments/S5_3d/fourth_order_cmp/code/foc.py"
RCD=$OUT/log/rc_${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}
mkdir -p "$OUT/log" "$RCD" "$WORK" "$FOC_LASTFIELD" "$SG"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
( cd "$D/experiments/S5_3d/combined_3d/code" && sha256sum -c --quiet C3D_MANIFEST.sha256 ) || { echo "== STOP: the combined_3d manifest fails in $D"; exit 4; }
echo "== combined_3d wrappers: manifest ok in $D"
mapfile -t CL < <(cd "$D" && $PY -B $XD/$DRV caselist) || { echo "== STOP: $DRV caselist"; exit 4; }
[ ${#CL[@]} -gt 0 ] || { echo "== STOP: $DRV caselist is empty"; exit 4; }
declare -A WIN RUNG
CASES=""
for l in "${CL[@]}"; do set -- $l; WIN[$1]=$2; RUNG[$1]=$3; CASES="$CASES $1"; done
echo "== chain $DRV in $D: cases$CASES"
rcf() { echo "$RCD/$(echo "$1" | tr ':/' '__').rc"; }
rcv() { cat "$(rcf "$1")" 2>/dev/null || echo missing; }
deps() { local k=${1%%:*} r=${1#*:} c; c=${r%%:*}
  case $k in ref) echo "gate:lowq";; arms) echo "ref:$c gate:lowq";; cmp) echo "ref:$c arms:$c:plain";; esac; }
ready() { local d; for d in $(deps "$1"); do [ -f "$(rcf "$d")" ] || return 1; done; return 0; }
gates_ok() { [ "$(rcv gate:lowq)" = 0 ]; }
task() {
  local id=$1 k r c m s v n w x=0
  k=${id%%:*}; r=${id#*:}; c=${r%%:*}; m=${r#*:}
  export FOC_WALL_CONDITION="shared GPU (up to 4 processes on one L40S, combined job)"
  echo "== task $id start $(date)"
  case $k in
    gate) run $FO identity --part lowq --out "$SG" --work "$SG/work" --old-row "$OLDF/json/cells/plain_picard/H1_64_M400.json" || x=$?;;
    ref)
      if ! gates_ok; then echo "== $id: the stock identity GATE did not pass: skipped"; x=7
      else run $SF ref --out "$OUT" --work "$WORK" --case "$c" || x=5; fi;;
    arms)
      if [ "$(rcv ref:$c)" != 0 ]; then echo "== $id: no reference (ref rc $(rcv ref:$c)): skipped"; x=5
      elif ! gates_ok; then x=7
      else run $SF arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_plain --rungs "${RUNG[$c]}" --window-h "${WIN[$c]}" || x=1; fi;;
    cmp)
      s=${m%%_*}; v=cold; case $m in *_warm) v=warm;; esac
      if [ "$(rcv ref:$c)" != 0 ] || ! gates_ok; then echo "== $id: no reference / gate: skipped"; x=5
      else
        for n in rel_l2 scheme; do
          if [ "$s" = ark3 ]; then
            run $SF ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 --window-h "${WIN[$c]}" --norm $n --ark3-variant $v --arm-prefix g10_ || x=1
          else
            run $SF cmp --out "$OUT" --work "$WORK" --case "$c" --scheme $s --variant $v --norm $n || x=1
          fi
        done
      fi;;
  esac
  echo "== task $id end rc $x $(date)"
  echo "$x" > "$(rcf "$id")"
  return $x
}
pool() {
  local pend=("$@") i x launched
  while [ ${#pend[@]} -gt 0 ]; do
    launched=0
    if [ "$(jobs -rp | wc -l)" -lt "$SLOTS" ]; then
      for i in "${!pend[@]}"; do
        x=${pend[$i]}
        if ready "$x"; then
          task "$x" >> "$OUT/log/task_$(echo "$x" | tr ':/' '__').log" 2>&1 &
          echo "== task $x launched (pid $!)  $(date)"
          unset 'pend[i]'; pend=("${pend[@]}"); launched=1; break
        fi
      done
    fi
    if [ $launched = 0 ]; then
      if [ "$(jobs -rp | wc -l)" -gt 0 ]; then wait -n
      else echo "== pool: ${#pend[@]} task(s) never became ready (${pend[*]}): STOP"; rc=1; break; fi
    fi
  done
  wait
}
cd "$D"
stage "0. the stock GATE's inputs (no jax; the tree's own sfc.py)"
run $PLAIN gate-prep --out "$OUT" --gate-out "$SG" --g10-out "$G10OUT" --prev-out "$PREVOUT" || { echo "== gate-prep refused / failed: STOP"; exit 5; }
T=(gate:lowq)
for c in $CASES; do T+=("ref:$c"); done
for c in $CASES; do T+=("arms:$c:plain"); done
for c in $CASES; do for m in rk3 rk4 ark3 ark3_warm ark4 ark4_warm; do T+=("cmp:$c:$m"); done; done
stage "1. the pool: ${#T[@]} tasks, at most $SLOTS alive in this chain (the combined job's slot limit holds globally)"
pool "${T[@]}"
for x in "${T[@]}"; do [ "$(rcv $x)" = 0 ] || { echo "== task $x rc $(rcv $x)"; rc=1; }; done
gates_ok || { echo "== the stock identity GATE: lowq $(rcv gate:lowq): the tree is NOT proven, no smooth run was made"; echo "identity rc lowq $(rcv gate:lowq) at $(date)" > "$OUT/STOPPED_IDENTITY.txt"; }
report() { run $SF report --out "$OUT" --price-root "$PRICE_ROOT" --gate-out "$SG" ${1:+--final} || { echo "== report: check failures (see md/SMOOTH_FLUX_CMP.md)"; rc=1; }; }
stage "2. report"
report
stage "3. retime ALONE (the combined job's slot shim makes every retime exclusive on the GPU)"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
for c in $CASES; do
  gates_ok || break
  [ "$(rcv ref:$c)" = 0 ] || { echo "== retime $c: no reference, skipped"; continue; }
  run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme arm --arm g10_plain || rc=1
  for m in rk3:cold rk4:cold ark3:cold ark3:warm ark4:cold ark4:warm; do
    run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme ${m%%:*} --variant ${m##*:} || rc=1
  done
done
stage "4. report (final)"
report final
echo "== chain $DRV stages rc=$rc  $(date)"
exit $rc

#!/bin/bash
# rcs_body.sh -- the body of the low-q Taylor-Green re-timing GPU job (sourced by ../rcs.slurm; ../LOG.md).
# 0 env + gates (FATAL), 1 import check (FATAL, fast), 2 GPU check (FATAL), 3 stage (FATAL), 4 the price table,
# 5 the timed runs ONE AFTER ANOTHER (each its own process, alone on the card), 6 ledgers, 7 report.
# Exit: 0 every step ok; 1 a price / run / report step failed (the others still ran); 3 no L40S; 4 gates / stage; 5 imports.
set -u
source "${S5_CODE_ROOT:?}/experiments/S5_3d/lowq_recost/code/rcs_env.sh"
echo "== recost job  host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  out $OUT"
rcs_gates || exit 4
cd "$D"
# ---- 1. every real module imported (abort fast)
$PY -B $RD/code/rcs.py imports > "$R/log/imports_${SLURM_JOB_ID:-x}.log" 2>&1; irc=$?
tail -3 "$R/log/imports_${SLURM_JOB_ID:-x}.log"
[ $irc = 0 ] || { echo "== STOP: import check failed (log/imports_${SLURM_JOB_ID:-x}.log)"; exit 5; }
# ---- 2. the card
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
# ---- 3. stage (idempotent; the preflight already ran it)
$PY -B $RD/code/rcs.py stage --out "$OUT" --work "$WORK" --case-root "$LTJ_CASE_ROOT" --src-out1 "$SRC1" \
  --src-pool "$LEAN_POOL" || { echo "== STOP: stage refused"; exit 4; }
fail=0
alone() {   # record only: the compute processes on the card right before a timed step (must be none)
  echo "== card before $1: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l) compute process(es)"
}
# ---- 4. the price table
alone prices
t0=$(date +%s)
$PY -B $RD/code/rcs.py prices --out "$OUT" --work "$WORK" > "$R/log/prices.log" 2>&1; rc=$?
echo "== prices rc $rc  $(( $(date +%s) - t0 )) s"; tail -6 "$R/log/prices.log"
[ $rc = 0 ] || fail=1
# ---- 5. the timed runs, one process at a time
for S in ${RCS_SCHEMES:-hermes ark3 ark3w ark4 rk3 rk4}; do
  alone "$S"
  t0=$(date +%s)
  $PY -B $RD/code/rcs.py run --out "$OUT" --work "$WORK" --scheme $S --old-out1 "$SRC1" --old-outg "$SRCG" \
    > "$R/log/run_$S.log" 2>&1; rc=$?
  echo "== run $S rc $rc  $(( $(date +%s) - t0 )) s  $(date)"; grep -E "^\[rcs" "$R/log/run_$S.log" | tail -3
  [ $rc = 0 ] || fail=1
done
# ---- 6. ledgers (skipped when the preflight wrote them) + 7. report (no jax)
$PY -B $RD/code/rcs.py ledgers --out "$OUT" --old-out1 "$SRC1" --old-outg "$SRCG" > "$R/log/ledgers.log" 2>&1 || fail=1
$PY -B $RD/code/rcs.py report --out "$OUT" --old-price "$OLDPRICE" > "$R/log/report.log" 2>&1 || fail=1
tail -2 "$R/log/report.log"
echo "== recost job done $(date)  fail=$fail  (md: $OUT/md/RECOST_TGC_64.md)"
exit $fail

#!/bin/bash
# rcs_body.sh -- the body of the low-q Taylor-Green COMPONENT PRICE TABLE job (sourced by ../rcs.slurm; ../LOG.md).
# 0 env + gates (FATAL), 1 import check (FATAL, fast), 2 GPU check (FATAL), 3 stage (FATAL), 4 the component table
# (sample states + every component on each), 5 OPTIONAL in-run cross-check (RCS_XCHECK=1; off by default),
# 6 ledgers (skipped when present), 7 report.  Exit: 0 ok; 1 a table / report step failed; 3 no L40S; 4 gates / stage;
# 5 imports.
set -u
source "${S5_CODE_ROOT:?}/experiments/S5_3d/lowq_recost/code/rcs_env.sh"
echo "== component table job  host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  out $OUT"
rcs_gates || exit 4
cd "$D"
$PY -B $RD/code/rcs.py imports > "$R/log/imports_${SLURM_JOB_ID:-x}.log" 2>&1; irc=$?
tail -3 "$R/log/imports_${SLURM_JOB_ID:-x}.log"
[ $irc = 0 ] || { echo "== STOP: import check failed (log/imports_${SLURM_JOB_ID:-x}.log)"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)"   || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
$PY -B $RD/code/rcs.py stage --out "$OUT" --work "$WORK" --case-root "$LTJ_CASE_ROOT" --src-out1 "$SRC1"   --src-pool "$LEAN_POOL" || { echo "== STOP: stage refused"; exit 4; }
fail=0
echo "== card before the table: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) compute process(es)"
t0=$(date +%s)
$PY -B $RD/code/rcs.py table --out "$OUT" --work "$WORK" > "$R/log/table.log" 2>&1; rc=$?
echo "== table rc $rc  $(( $(date +%s) - t0 )) s"; grep -E "^\[rcs" "$R/log/table.log" | tail -8
[ $rc = 0 ] || fail=1
if [ "${RCS_XCHECK:-0}" = 1 ]; then
  $PY -B $RD/code/rcs.py xcheck --out "$OUT" --work "$WORK" > "$R/log/xcheck.log" 2>&1 || fail=1
  grep -E "^\[rcs" "$R/log/xcheck.log" | tail -2
fi
$PY -B $RD/code/rcs.py ledgers --out "$OUT" --old-out1 "$SRC1" --old-outg "$SRCG" > "$R/log/ledgers.log" 2>&1 || fail=1
$PY -B $RD/code/rcs.py treport --out "$OUT" --old-price "$OLDPRICE" > "$R/log/treport.log" 2>&1 || fail=1
tail -1 "$R/log/treport.log"
echo "== component table job done $(date)  fail=$fail  (md: $OUT/md/COMPONENT_TABLE_TGC_64.md)"
exit $fail

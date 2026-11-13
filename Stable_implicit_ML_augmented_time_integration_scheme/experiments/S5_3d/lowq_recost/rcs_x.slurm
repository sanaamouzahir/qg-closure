#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH -J rcs_xchk
# Low-q Taylor-Green cross-checks (LOG.md, 13 Nov): the f old-vs-new build check, ARK3 and HERM 30-step in-run
# cross-checks (straight-line and quadratic solve model), the V2 report.  Reads no /orcd/pool path (RCS_NO_POOL=1).
# sbatch -D <scratch run dir> -o <scratch run dir>/log/rcsx_%j.out --export=ALL,S5_CODE_ROOT=<tree> rcs_x.slurm
set -u
source "${S5_CODE_ROOT:?}/experiments/S5_3d/lowq_recost/code/rcs_env.sh"
export PYTHONFAULTHANDLER=1
echo "== cross-check job  host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  out $OUT"
rcs_gates || exit 4
cd "$D"
timeout -s ABRT 180 $PY -B $RD/code/rcs.py imports > "$R/log/x_imports.log" 2>&1 || { echo "== STOP: imports"; tail -3 "$R/log/x_imports.log"; exit 5; }
$PY -c "import jax; d = jax.devices()[0]; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU', d.device_kind)" || exit 3
[ -s "$OUT/json/rcs/table/TGC_64.json" ] && [ -s "$LTJ_CASE_ROOT/TGC_64/setup.json" ] || { echo "== STOP: table / staged records missing"; exit 4; }
fail=0
for step in "fcheck" "xcheck2 --scheme ark3" "xcheck2 --scheme hermes"; do
  t0=$(date +%s)
  timeout -s ABRT 600 $PY -B $RD/code/rcs.py $step --out "$OUT" --work "$WORK" > "$R/log/x_${step// /_}.log" 2>&1; rc=$?
  echo "== $step rc $rc $(( $(date +%s) - t0 )) s"; grep -hE "^\[rcs" "$R/log/x_${step// /_}.log" | tail -2
  [ $rc = 0 ] || fail=1
done
timeout -s ABRT 300 $PY -B $RD/code/rcs.py treport2 --out "$OUT" --old-price "$OLDPRICE" > "$R/log/x_treport2.log" 2>&1 || fail=1
tail -1 "$R/log/x_treport2.log"
echo "== cross-check job done $(date)  fail=$fail  (md: $OUT/md/COMPONENT_TABLE_V2_TGC_64.md)"
exit $fail

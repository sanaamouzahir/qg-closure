#!/bin/bash
#SBATCH -p mit_quicktest
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH -J rcs_pre
# CPU preflight of the re-timing job on a compute node (LOG.md): gates, the laptop tests, the real stage, every real
# module imported, a CPU smoke of THIS job's component-table path on the TGV16 toy (sample states, every component,
# the solve families, the f-eq tables, the optional cross-check), the stored ledgers and a report on them.  Never the login node.
# sbatch -D <scratch run dir> -o <scratch run dir>/log/pre_%j.out --export=ALL,S5_CODE_ROOT=<tree> rcs_pre.slurm
set -u
source "${S5_CODE_ROOT:?}/experiments/S5_3d/lowq_recost/code/rcs_env.sh"
export JAX_PLATFORMS=cpu
unset JAX_COMPILATION_CACHE_DIR
PRE=$SCR/pre_${SLURM_JOB_ID:-x}
mkdir -p "$PRE"
echo "== recost preflight  host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  tree $D  pre $PRE"
RES=()
res() { RES+=("$1: rc $2 $([ "$2" = 0 ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2"; }
rcs_gates; res "A gates (RCS manifest, rhem3 pin, venv)" $?
cd "$D"
RCS_NO_POOL=0 timeout 120 $PY -B $RD/code/test_rcs.py; res "B test_rcs.py on ORCD" $?
export PYTHONFAULTHANDLER=1
rcs_stage; res "C stage: T state restored, every pool input copied to scratch (sha-checked), records localized" $?
grep -rhoE "/orcd/pool/[^\"]*" "$OUT/json" "$LTJ_CASE_ROOT" 2>/dev/null | sort -u | while read x; do [ -e "$x" ] && echo "   POOL PATH LEFT (exists): $x"; done
timeout 180 $PY -B $RD/code/rcs.py imports; res "D every real module imported (RCS_NO_POOL=1)" $?
timeout -s ABRT 360 $PY -B $RD/code/rcs.py wirecheck --out "$OUT" --work "$WORK"
res "D2 the REAL case wired on CPU with every /orcd/pool open forbidden" $?
timeout -s ABRT 420 $PY -B $RD/code/rcs.py fcheck --out "$OUT" --work "$WORK" --reps 3
res "D3 f check: production build vs the runs' build in one process (CPU, 3 reps)" $?
RCS_NO_POOL=0 timeout 300 $PY -B $RD/code/rcs.py tsmoke --out "$PRE/out" --work "$PRE/work"
res "E CPU smoke of the table path on the toy (sample states, every component, solve families, f-eq tables, xcheck)" $?
RCS_NO_POOL=0 timeout 240 $PY -B $RD/code/rcs.py tsmoke2 --out "$PRE/out" --work "$PRE/work"
res "E2 ARK3 cross-check path on the toy (xcheck2, straight-line + quadratic prediction)" $?
timeout 150 $PY -B $RD/code/rcs.py ledgers --out "$OUT" --old-out1 "$SRC1" --old-outg "$SRCG"; res "F stored ledgers" $?
timeout 90 $PY -B $RD/code/rcs.py treport2 --out "$OUT" --old-price "$OLDPRICE"; res "G report on the stored ledgers" $?
echo "== preflight summary $(date)"
bad=0
for x in "${RES[@]}"; do echo "   $x"; case "$x" in *FAIL) bad=1 ;; esac; done
echo "== preflight $([ $bad = 0 ] && echo ALL OK || echo FAILED)"
exit $bad

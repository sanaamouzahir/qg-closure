#!/bin/bash
#SBATCH -J g7port_job1_steps_table
#SBATCH -p mit_normal
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:30:00
#SBATCH --exclude=node3006
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/steps_table/log/%x.%j.log
# 3-D lane: per (split, case, rung) table of Job 1's solver behaviour (steps by kind, attempts, reject reasons, passes per
# attempt incl. k > 6, q per pass by time third, q bands of the candidates vs the drawn records).  ONE CPU job, READ ONLY
# on the records: per run it reads meta.json, steps.json.gz, candidates.json.gz; never an r_*.npz / s_*.npz.
# Payload: steps_table.py (no heredocs, L017).  Needs numpy only (no jax, no ml3d import).
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/steps_table/log
#   sbatch experiments/S5_3d/g7port/steps_table/steps_table.slurm
#   DRYRUN=1 bash experiments/S5_3d/g7port/steps_table/steps_table.slurm   (login node allowed: sha gate, then only lists
#   the run directories and the sizes of the files it would read; opens no file, writes nothing)
# Outputs: $OUT/steps_table.csv, steps_table.json, STEPS_TABLE.md  (OUT beside records, never inside).
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE=$MAIN/experiments/S5_3d/g7port/steps_table
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
ROOT=${ROOT:-$POOL/records/n2_v3_3d_base}
ROOT=${ROOT%/}
OUT=${OUT:-$POOL/job1_steps_table/run_${SLURM_JOB_ID:-dry}}
PY=${PY:-$MAIN/env/bin/python}                           # the env python (numpy); the login python3 has no numpy
if ! command -v "$PY" >/dev/null 2>&1; then
  [ "${DRYRUN:-0}" = 1 ] || { echo "== STOP: no python at $PY"; exit 4; }
  PY=python3
fi
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  code $CODE  root $ROOT  out $OUT  python $PY"
( cd "$CODE" && sha256sum -c --quiet SHA256.txt ) || { echo "== STOP: code differs from SHA256.txt"; exit 4; }
echo "== sha ok ($CODE/SHA256.txt)"
[ -d "$ROOT" ] || { echo "== STOP: no records at $ROOT"; exit 4; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
if [ "${DRYRUN:-0}" = 1 ]; then
  $PY -B "$CODE/steps_table.py" --root "$ROOT" --out "$OUT" --dry-run
  rc=$?
  echo "== DRY RUN done rc $rc (nothing written)  $(date)"
  exit $rc
fi
MARKDIR=$(dirname "$OUT")
mkdir -p "$MARKDIR"
MARK=$MARKDIR/start.${SLURM_JOB_ID:-none}.mark          # beside OUT (the script refuses a non-empty OUT); kept
touch "$MARK"
$PY -B "$CODE/steps_table.py" --root "$ROOT" --out "$OUT"
rc=$?
# the read-only proof covers the dirs this job reads ($ROOT/train, $ROOT/val), not records/_setup or loop splits
newer=$(find "$ROOT/train" "$ROOT/val" -newer "$MARK" -print -quit) || { echo "== READ-ONLY CHECK COULD NOT RUN"; exit 5; }
if [ -n "$newer" ]; then echo "== READ-ONLY CHECK FAILED: $newer is newer than the job start"; exit 5; fi
echo "== read-only check ok: nothing under $ROOT/train or $ROOT/val is newer than the job start"
echo "== outputs in $OUT"
ls -l "$OUT"
echo "== done rc $rc  $(date)"
exit $rc

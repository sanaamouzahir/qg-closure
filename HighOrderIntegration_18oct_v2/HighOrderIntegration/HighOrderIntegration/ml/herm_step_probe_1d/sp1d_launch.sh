#!/bin/bash
# sp1d_launch.sh -- the 1-D HERM step probe on the CPU cores of a job (TRAINING_DATA_SPEC 8 Dec 2026: part A = census identity of the
# locked present ladders, part B = the three 1-D additions by sp_search.drive_new_case).  NOT a job script itself: it submits
# nothing.  Called by sp1d_job.slurm (CPU job), or from inside a GPU job's spare cores (the lead's HT1D_CMD-style hook):
#   bash sp1d_launch.sh RUN COMMIT NWORKERS PART [CENSUS]
#     RUN      a folder under /orcd/scratch/orcd/010/sanaamz/herm_step_probe/ (created; reused = resume: DONE runs skipped)
#     COMMIT   the commit of this repo holding ml/herm_step_probe_1d and experiments/S5_3d/herm_step_probe_20261208 (pushed)
#     NWORKERS worker processes (one fresh single-threaded process per HERM run)
#     PART     A (identity only = the switch that skips the unconfirmed 1-D additions) | B | AB
#     CENSUS   (optional) the rec1d census_runs folder to compare the identity rungs with, read only
#              (job 31545391: /orcd/scratch/orcd/010/sanaamz/big1/rec1d_2/job/census_runs)
# CODE: git only.  The repo = the clone holding this script (SP1D_REPO overrides); this script must equal its blob at COMMIT.
# Package = every file of the HighOrderIntegration package from its GIT BLOB at COMMIT + the pinned 30 Oct rhem2 / rhem3
# (ml/big1_rec1d/b1_pin1d.py, the pinning of b1_rec1d.slurm), MANIFEST.sha256 re-verified file by file on every launch.
# sp_stats.py / sp_search.py (the lead's) = their git blobs at COMMIT, written to RUN/sp/ (sha256 recorded in the run identity).
# Environment: b1_rec1d.slurm's ENVV block (env -i, OMP / MKL / OPENBLAS = 1, HOI_BACKEND=banded) + SP1D_* identity variables.
# Signals: TERM / USR1 -> forwarded to the python job (pool terminated, exit 75); rerun with the same RUN resumes.
# Exit: the job's (0 ok, 1 a drive / identity failed, 2 refused, 75 stopped by a signal).
set -uo pipefail
die() { echo "sp1d_launch ERROR: $*" >&2; exit 2; }
[ $# -ge 4 ] || die "usage: bash sp1d_launch.sh RUN COMMIT NWORKERS PART [CENSUS]"
RUN="$1"; COMMIT="$2"; NW="$3"; PART="$4"; CENSUS="${5:-}"
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/herm_step_probe_1d
SPREL=Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/herm_step_probe_20261208
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${SP1D_REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)}"
PY="${SP1D_PY:-$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python}"
[ -n "$REPO" ] || die "no git repo around $HERE (set SP1D_REPO)"
[ -x "$PY" ] || die "no python $PY (set SP1D_PY)"
[[ "$NW" =~ ^[0-9]+$ ]] && [ "$NW" -ge 1 ] || die "NWORKERS must be a positive integer: $NW"
case "$PART" in A|B|AB) ;; *) die "PART must be A, B or AB: $PART";; esac
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
[ -z "$CENSUS" ] || [ -d "$CENSUS" ] || die "no census folder $CENSUS"
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO (fetch the pushed branch first)"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/sp1d_launch.sh" | cmp -s - "$0" || die "this script differs from $REL/sp1d_launch.sh at $FULL"
mkdir -p "$RUN/tmp" "$RUN/log" "$RUN/sp" || die "mkdir $RUN"
if [ ! -d "$RUN/pkg" ]; then
  mkdir -p "$RUN/pin" || die "mkdir"
  git -C "$REPO" -c core.autocrlf=false show "$FULL:HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/big1_rec1d/b1_pin1d.py" \
      > "$RUN/pin/b1_pin1d.py" || die "git show b1_pin1d.py"
  env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" -B -s -I "$RUN/pin/b1_pin1d.py" --repo "$REPO" --commit "$FULL" --out "$RUN/pkg" \
      2>&1 | tee -a "$RUN/log/pin.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || die "package assembly refused (see $RUN/log/pin.txt)"
fi
[ "$(cat "$RUN/pkg/pkg/COMMIT")" = "$FULL" ] || die "package COMMIT $(cat "$RUN/pkg/pkg/COMMIT") != $FULL (a RUN folder holds one commit)"
bad="$(cd "$RUN/pkg" && LC_ALL=C sha256sum -c MANIFEST.sha256 2>&1 | grep -v ': OK$' | head -5)"
[ -z "$bad" ] || die "package files differ from MANIFEST.sha256: $bad"
MSHA="$(sha256sum "$RUN/pkg/MANIFEST.sha256" | cut -c1-64)"
for f in sp_stats.py sp_search.py; do
  git -C "$REPO" -c core.autocrlf=false show "$FULL:$SPREL/$f" > "$RUN/sp/$f.new" || die "git show $SPREL/$f"
  if [ -f "$RUN/sp/$f" ]; then cmp -s "$RUN/sp/$f" "$RUN/sp/$f.new" || die "$RUN/sp/$f differs from its blob at $FULL"; rm -f "$RUN/sp/$f.new"
  else mv "$RUN/sp/$f.new" "$RUN/sp/$f"; fi
done
echo "$FULL $MSHA" > "$RUN/pkg_identity.txt"
CODE="$RUN/pkg/pkg/HighOrderIntegration/ml/herm_step_probe_1d"
[ -f "$CODE/sp1d_job.py" ] || die "no $CODE/sp1d_job.py in the package at $FULL"
ENVV=(HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$RUN/tmp" PYTHONPATH="$RUN/pkg/pkg" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded
      SP1D_PKG_COMMIT="$FULL" SP1D_MANIFEST_SHA="$MSHA" JAX_PLATFORMS=cpu)
[ -n "${SLURM_JOB_ID:-}" ] && ENVV+=(SLURM_JOB_ID="$SLURM_JOB_ID")
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
echo "sp1d_launch: RUN $RUN commit $FULL manifest $MSHA part $PART workers $NW census ${CENSUS:-none} on $(hostname)" | tee -a "$RUN/log/launch_$STAMP.txt"
cd "$CODE" || die "cd $CODE"
CHILD=""
fwd() { echo "sp1d_launch: signal $1 -> job (pid ${CHILD:-none})" | tee -a "$RUN/log/launch_$STAMP.txt"; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
trap 'fwd TERM' TERM
trap 'fwd USR1' USR1
# unit tests once per RUN and commit (1-4 + 7: subclass, short-run identity, census identity, D, signal path; seconds)
if [ ! -f "$RUN/log/unit_tests_ok_$FULL" ]; then
  TOUT="$RUN/unit_tests_$STAMP"
  env -i "${ENVV[@]}" "$PY" -B -s test_sp1d.py --out "$TOUT" --sp-dir "$RUN/sp" ${CENSUS:+--census "$CENSUS"} --only 1 2 3 4 7 \
      > "$RUN/log/unit_tests_$STAMP.txt" 2>&1 &
  CHILD=$!; wait $CHILD; r=$?; CHILD=""
  tail -3 "$RUN/log/unit_tests_$STAMP.txt"
  [ "$r" = 0 ] || die "unit tests failed (rc $r, see $RUN/log/unit_tests_$STAMP.txt): nothing run"
  touch "$RUN/log/unit_tests_ok_$FULL"
fi
env -i "${ENVV[@]}" "$PY" -B -s sp1d_job.py run --out "$RUN/job" --sp-dir "$RUN/sp" --part "$PART" --workers "$NW" \
    ${CENSUS:+--census "$CENSUS"} >> "$RUN/log/job_$STAMP.txt" 2>&1 &
CHILD=$!
wait $CHILD; RC=$?
# a trapped signal interrupts wait: wait again for the job's own exit (75 after a forwarded TERM)
while kill -0 "$CHILD" 2>/dev/null; do wait $CHILD; RC=$?; done
echo "sp1d_launch: job exit $RC ($(date -u +%FT%TZ)); rows: $RUN/job/probe_rows.csv; identity: $RUN/job/identity.json" | tee -a "$RUN/log/launch_$STAMP.txt"
exit $RC

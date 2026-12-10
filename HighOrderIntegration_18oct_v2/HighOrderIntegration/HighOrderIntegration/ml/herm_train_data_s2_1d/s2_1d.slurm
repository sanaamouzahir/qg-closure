#!/bin/bash
#SBATCH -J s2rec1d
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
# s2_1d.slurm -- ONE ORCD CPU job: STAGE 2 (TRAINING_DATA_SPEC 4-7), d = 1, the NEW 1-D cases of a case json (spec 2b; run LAST,
# skipped if Sanaa says so).  The record path is ml/big1_rec1d's, unchanged (b1_job.case_task + merge), through
# ml/herm_train_data_s2_1d/s2_1d_job.py; then s2_records (section-6 fields, section-7 checks).
# CODE: git only (b1_rec1d.slurm's rule).  REPO = the ORCD clone holding COMMIT (pushed).  Package = b1_pin1d.py at COMMIT (every
# HighOrderIntegration file from its blob + the pinned 30 Oct rhem2 / rhem3, MANIFEST re-verified on every start); the S5 files =
# git archive of experiments/S5_3d/{nn2_inloop1/benign_v1, v2_trainer_20261122, nn2_data_v3/code, herm_step_probe_20261208} at
# COMMIT, the stage-1 ones checked against ml/big1_rec1d/s5_pins.sha256.
# GATE (once per RUN): test_s2_1d.py = F3_sindecay_n0__M512 regenerated (a) by the stage-1 path through the wrapper: its 191
# records / 317 files must equal stage 1 (job 31545391) bit for bit (sha256 of every file from its MANIFEST), and (b) by the
# new path (s2_1d_wrap: F3 / F4 / F5, record_path_version "spec-v1, 8 Dec"): every stage-1 record regenerated with equal
# arrays, u* bit-equal where the label route is unchanged.  Laptop: ALL OK (see the hand-back), ~10 min on one core.
# LAUNCH (login node; -o folder exists; RUN new, or the same RUN to resume):
#   sbatch -o <log dir>/s2rec1d_%j.out s2_1d.slurm REPO COMMIT CASES_JSON RUN
# TIME: stage-1 walls (b1_rec1d.slurm header): ~0.1 s / step census at M 2048, capture 1.5 x, labels ~0.1 s each; the
# laptop gate: 191 records of one M 512 configuration in 308 s (one core, all 15 rungs).  3 new keys x 3 grids = 9
# configurations on 16 workers: critical path = one M 2048 configuration ~ 4 x 308 s x (its ladder / 15 rungs) <= ~25 min
# + the gate ~10 min; F3 extras add label solves (+30-60 % records); x 1.5 -> ~1 h 10; 1 h 45 asked (ladders of the new
# cases not fixed yet).  Resumable (DONE markers).
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 2; }
[ $# -ge 4 ] || die "usage: sbatch -o LOGDIR/s2rec1d_%j.out s2_1d.slurm REPO COMMIT CASES_JSON RUN"
REPO="$1"; COMMIT="$2"; CASES="$3"; RUN="$4"
SCR=/orcd/scratch/orcd/010/sanaamz
PY="$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python"
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/herm_train_data_s2_1d
B1=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/big1_rec1d
S5REL=Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d
STAGE1=$SCR/big1/rec1d_2/job
JID="${SLURM_JOB_ID:-nojob}"
NW="${SLURM_CPUS_PER_TASK:-16}"
[ -n "${SLURM_JOB_ID:-}" ] || die "a job script: sbatch it"
case "$RUN" in "$SCR"/*) ;; *) die "RUN must lie under $SCR/: $RUN";; esac
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/s2_1d.slurm" | cmp -s - "$0" || die "this script differs from $REL/s2_1d.slurm at $FULL"
mkdir -p "$RUN/tmp" "$RUN/log" || die "mkdir $RUN"
[ -f "$RUN/COMMIT_s2.txt" ] || echo "$FULL" > "$RUN/COMMIT_s2.txt"
[ "$(cat "$RUN/COMMIT_s2.txt")" = "$FULL" ] || die "RUN holds another commit"
[ -f "$RUN/cases_s2.json" ] || cp "$CASES" "$RUN/cases_s2.json"
cmp -s "$CASES" "$RUN/cases_s2.json" || die "the case json changed under this RUN"
export TMPDIR="$RUN/tmp"
if [ ! -d "$RUN/pkg" ]; then
  mkdir -p "$RUN/pin" || die "mkdir"
  git -C "$REPO" -c core.autocrlf=false show "$FULL:$B1/b1_pin1d.py" > "$RUN/pin/b1_pin1d.py" || die "git show b1_pin1d.py"
  env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" -B -s -I "$RUN/pin/b1_pin1d.py" --repo "$REPO" --commit "$FULL" --out "$RUN/pkg" \
      2>&1 | tee -a "$RUN/log/pin_$JID.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || die "package assembly refused"
fi
bad="$(cd "$RUN/pkg" && LC_ALL=C sha256sum -c MANIFEST.sha256 2>&1 | grep -v ': OK$' | head -5)"
[ -z "$bad" ] || die "package files differ from MANIFEST.sha256: $bad"
[ "$(cat "$RUN/pkg/pkg/COMMIT")" = "$FULL" ] || die "package COMMIT differs"
if [ ! -d "$RUN/s5" ]; then
  mkdir -p "$RUN/s5.tmp" && git -C "$REPO" -c core.autocrlf=false archive "$FULL" $S5REL/nn2_inloop1/benign_v1 $S5REL/v2_trainer_20261122 \
      $S5REL/nn2_data_v3/code $S5REL/herm_step_probe_20261208 | tar -x -C "$RUN/s5.tmp" && mv "$RUN/s5.tmp" "$RUN/s5" || die "S5 archive"
fi
S5="$RUN/s5/$S5REL"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$B1/s5_pins.sha256" > "$RUN/s5_pins.sha256" || die "git show s5_pins"
bad="$(cd "$S5" && LC_ALL=C sha256sum -c "$RUN/s5_pins.sha256" 2>&1 | grep -v ': OK$' | head -5)"
[ -z "$bad" ] || die "S5 files differ from s5_pins.sha256: $bad"
CODE="$RUN/pkg/pkg/HighOrderIntegration/ml/herm_train_data_s2_1d"
ENVV=(HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$RUN/tmp" PYTHONPATH="$RUN/pkg/pkg" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded
      SLURM_JOB_ID="$JID")
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap "" USR1 TERM
  [ -n "$CH" ] && { pkill -TERM -P "$CH" 2>/dev/null; kill -TERM "$CH" 2>/dev/null; }
  for i in $(seq 60); do [ -n "$CH" ] && kill -0 "$CH" 2>/dev/null || break; sleep 1; done
  scontrol requeue "$SLURM_JOB_ID" 2>/dev/null || echo "== requeue refused"
  exit 0
}
trap "stop_requeue USR1" USR1
trap "stop_requeue TERM" TERM
cd "$CODE" || die "cd $CODE"
if [ ! -f "$RUN/log/gate_ok_$FULL" ]; then
  F="$RUN/gate_fetched"; mkdir -p "$F"
  { head -1 "$STAGE1/data/record_index.csv"; grep '^F3_sindecay_n0__M512|' "$STAGE1/data/record_index.csv"; } > "$F/rec1d_F3n0M512_index.csv"
  { head -1 "$STAGE1/data/MANIFEST.csv"; grep 'F3_sindecay_n0__M512_' "$STAGE1/data/MANIFEST.csv"; } > "$F/rec1d_F3n0M512_manifest.txt"
  env -i "${ENVV[@]}" "$PY" -B -s test_s2_1d.py --s5-tree "$S5" --out "$RUN/gate_$JID" --fetched "$F" --cross-hw-record-only > "$RUN/log/gate_$JID.txt" 2>&1 &
  CH=$!; wait $CH; r=$?; CH=""
  tail -6 "$RUN/log/gate_$JID.txt"
  [ "$r" = 0 ] || die "identity gate failed (rc $r, $RUN/log/gate_$JID.txt): nothing recorded"
  touch "$RUN/log/gate_ok_$FULL"
fi
# R0 of the retrain coverage gate (10 Dec): rho(L(u0)) of the 15 PRESENT 1-D (case, grid) (s2_1d_rho.py, the probe's task_rho),
# once per RUN; cheap (dense eigvals, M <= 2048)
if [ "${S2_1D_RHO:-0}" = 1 ] && [ ! -f "$RUN/rho_present/rho_present.json" ]; then
  env -i "${ENVV[@]}" "$PY" -B -s s2_1d_rho.py --out "$RUN/rho_present" > "$RUN/log/rho_present_$JID.txt" 2>&1     || die "rho_present failed ($RUN/log/rho_present_$JID.txt)"
  tail -1 "$RUN/log/rho_present_$JID.txt"
fi
ARGS=(all --cases "$RUN/cases_s2.json" --run "$RUN/job" --s5-tree "$S5" --workers "$NW")
[ -d "$RUN/job" ] && ARGS+=(--resume)
env -i "${ENVV[@]}" "$PY" -B -s s2_1d_job.py "${ARGS[@]}" >> "$RUN/log/s2_1d_job_$JID.txt" 2>&1 &
CH=$!; wait $CH; RC=$?
echo "s2_1d_job exit $RC ($(date -u +%FT%TZ)); $RUN/job/s2/{RECORDS_MANIFEST.csv,RECORD_COUNTS.md,s2_checks.json}" | tee -a "$RUN/log/s2_1d_job_$JID.txt"
exit $RC

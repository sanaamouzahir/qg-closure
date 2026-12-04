#!/bin/bash
#SBATCH -J b1rec1d
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
# b1_rec1d.slurm -- ONE ORCD CPU job: the 1-D record path of big-training stage 1 (d = 1): census -> section-7 selection -> capture
# -> labels -> raw records, all 33 configurations (21 train + 12 validation) in one process pool (ml/big1_rec1d/b1_job.py).
# CODE: git only.  REPO = a clone of qg-closure on ORCD holding COMMIT (branch big1-rec1d-20261203, pushed by the lead); the run package
# is assembled FROM GIT BLOBS at COMMIT by ml/big1_rec1d/b1_pin1d.py (+ the pinned working-tree rhem2.py / rhem3.py, sha256 asserted)
# and its manifest sha256 must equal MANIFEST_SHA (computed by the lead on the laptop: python b1_pin1d.py --dry-run --commit COMMIT).
# S5 = experiments/S5_3d of the cleared S5 tree ($HOME/s5_trees/<c8>/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d);
# its DEPLOY_COMMIT.txt must name S5_COMMIT (full hash).  Writes ONLY under RUN (a NEW folder under /orcd/scratch/orcd/010/sanaamz/;
# /orcd/pool refused; an existing RUN refused unless --resume, which re-verifies the package and resumes on the DONE markers).
# LAUNCH (login node; the -o folder must exist; RUN must not):
#   sbatch -o <existing log dir>/b1rec1d_%j.out b1_rec1d.slurm REPO COMMIT MANIFEST_SHA S5_TREE S5_COMMIT RUN [--resume]
# (the script refuses to run unless its own bytes equal the blob of ml/big1_rec1d/b1_rec1d.slurm at COMMIT)
# TIME: laptop walls (test output big1d_tests.txt): critical path = the longest configuration, F3_sindecay_n0__M2048 (15 rungs, 1782
# steps): census ~0.095 s / step -> ~170 s, capture ~1.5 x census -> ~250 s, labels ~0.1 s each x <= ~800 -> ~80 s: ~8.5 min;
# all configurations ~1.7 CPU-h / 16 workers ~6.5 min; estimate ~15-20 min incl. the unit tests; x 1.5 -> 30 min; 45 min asked
# because the per-step walls were measured on one mid rung per configuration (coarse rungs cost more per step).  Resumable.
# MEMORY: one worker < 1 GB (one rung's captured arrays); 16 workers -> 32G.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 2; }
[ $# -ge 6 ] || die "usage: sbatch -o LOGDIR/b1rec1d_%j.out b1_rec1d.slurm REPO COMMIT MANIFEST_SHA S5_TREE S5_COMMIT RUN [--resume]"
REPO="$1"; COMMIT="$2"; MSHA="$3"; S5="$4"; S5C="$5"; RUN="$6"; RESUME="${7:-}"
SCR=/orcd/scratch/orcd/010/sanaamz
PY="$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python"
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/big1_rec1d
JID="${SLURM_JOB_ID:-nojob}"
NW="${SLURM_CPUS_PER_TASK:-16}"
echo "b1_rec1d job $JID on $(hostname) $(date -u +%FT%TZ); workers $NW"
[ -n "${SLURM_JOB_ID:-}" ] || die "a job script: sbatch it"
[ -x "$PY" ] || die "no python $PY"
case "$RUN" in "$SCR"/*) ;; *) die "RUN must lie under $SCR/: $RUN";; esac
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
case "$(readlink -m "$RUN")" in "$SCR"/*) ;; *) die "RUN resolves outside $SCR: $(readlink -m "$RUN")";; esac
if [ "$RESUME" = "--resume" ]; then
  [ -f "$RUN/job/run_identity.json" ] || die "--resume: no $RUN/job/run_identity.json"
elif [ -n "$RESUME" ]; then die "unknown option $RESUME"
else [ -e "$RUN" ] && die "RUN exists: $RUN (a new folder per job; --resume to continue)"; fi
# the code: a named commit of the git clone; this script == its blob at COMMIT
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO (fetch the pushed branch first)"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/b1_rec1d.slurm" | cmp -s - "$0" || die "this script differs from $REL/b1_rec1d.slurm at $FULL"
# the S5 tree
S5ROOT="$(cd "$S5/../.." 2>/dev/null && pwd)" || die "no S5 tree $S5"
[ -f "$S5ROOT/DEPLOY_COMMIT.txt" ] || die "no $S5ROOT/DEPLOY_COMMIT.txt"
GOT="$(head -1 "$S5ROOT/DEPLOY_COMMIT.txt" | awk '{print $2}')"
[ "$GOT" = "$S5C" ] || die "S5 tree commit $GOT != $S5C"
# the S5 files this job imports: sha256 == s5_pins.sha256 at COMMIT (immutable: read from git, never from a stamp in the
# tree).  Fix of job 31519210: the old check ran DEPLOY_MANIFEST.sha256, a 16 Nov file that every s5_trees deploy copies
# from its base (cs/deploy.sh `cp -a $S $N`) while rewriting DEPLOY_COMMIT.txt, which that manifest hashes -> it fails
# in every deployed tree.
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/s5_pins.sha256" > "/tmp/b1_s5pins_$$" || die "git show s5_pins.sha256"
bad="$(cd "$S5" && LC_ALL=C sha256sum -c "/tmp/b1_s5pins_$$" 2>&1 | grep -v ': OK$' | head -5)"
rm -f "/tmp/b1_s5pins_$$"
[ -z "$bad" ] || die "S5 files differ from s5_pins.sha256: $bad"
# the package (git blobs at COMMIT + pinned rhem2 / rhem3), manifest sha256 == MANIFEST_SHA
mkdir -p "$RUN" "$RUN/tmp" "$RUN/log" || die "mkdir $RUN"
export TMPDIR="$RUN/tmp"
if [ ! -d "$RUN/pkg" ]; then
  mkdir -p "$RUN/pin" || die "mkdir"
  git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/b1_pin1d.py" > "$RUN/pin/b1_pin1d.py" || die "git show b1_pin1d.py"
  env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" -B -s -I "$RUN/pin/b1_pin1d.py" --repo "$REPO" --commit "$FULL" --out "$RUN/pkg" \
      --expect-manifest-sha "$MSHA" 2>&1 | tee -a "$RUN/log/pin_$JID.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || die "package assembly refused (see $RUN/log/pin_$JID.txt)"
fi
GOTM="$(sha256sum "$RUN/pkg/MANIFEST.sha256" | cut -c1-64)"
[ "$GOTM" = "$MSHA" ] || die "package manifest sha256 $GOTM != $MSHA"
bad="$(cd "$RUN/pkg" && LC_ALL=C sha256sum -c MANIFEST.sha256 2>&1 | grep -v ': OK$' | head -5)"
[ -z "$bad" ] || die "package files differ from MANIFEST.sha256: $bad"
[ "$(cat "$RUN/pkg/pkg/COMMIT")" = "$FULL" ] || die "package COMMIT differs"
CODE="$RUN/pkg/pkg/HighOrderIntegration/ml/big1_rec1d"
ENVV=(HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$RUN/tmp" PYTHONPATH="$RUN/pkg/pkg" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded
      B1_PKG_DIR="$RUN/pkg" B1_PKG_MANIFEST_SHA="$MSHA" B1_PKG_COMMIT="$FULL" B1_S5_COMMIT="$S5C" SLURM_JOB_ID="$JID")
cd "$CODE" || die "cd $CODE"
# unit tests under env -i (only the variables above), before any record work
env -i "${ENVV[@]}" "$PY" -B -s test_b1_rec1d.py --s5-tree "$S5" --out "$RUN/unit_tests_$JID" --quick 2>&1 | tee "$RUN/log/unit_tests_$JID.txt"
[ "${PIPESTATUS[0]}" = 0 ] || die "unit tests failed (see $RUN/log/unit_tests_$JID.txt): nothing recorded"
ARGS=(all --run "$RUN/job" --s5-tree "$S5" --workers "$NW")
[ "$RESUME" = "--resume" ] && ARGS+=(--resume)
env -i "${ENVV[@]}" "$PY" -B -s b1_job.py "${ARGS[@]}" 2>&1 | tee -a "$RUN/log/b1_job_$JID.txt"
RC=${PIPESTATUS[0]}
echo "b1_job exit $RC ($(date -u +%FT%TZ)); records: $RUN/job/data/record_index.csv; tables: $RUN/job/tables/" | tee -a "$RUN/log/b1_job_$JID.txt"
exit $RC

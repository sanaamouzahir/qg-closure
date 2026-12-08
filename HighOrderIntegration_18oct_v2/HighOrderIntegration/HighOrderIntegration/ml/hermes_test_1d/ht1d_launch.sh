#!/bin/bash
# ht1d_launch.sh -- the 1-D part of the HERMES-vs-HERM test (Sanaa, 7 Dec 2026) on the CPU cores of a job (the 2-D GPU job 1 calls it,
# typically in the background beside its GPU pool).  NOT a job script itself: it submits nothing.
#   bash ht1d_launch.sh RUN COMMIT S5_ROOT NWORKERS [smoke] [PHASE ...]
#     RUN      a folder under /orcd/scratch/... (created; reused = resume: DONE runs skipped, package re-verified)
#     COMMIT   the commit of this repo holding ml/hermes_test_1d (branch hermes-test-1d-20261207, pushed)
#     S5_ROOT  the Stable_implicit_ML_augmented_time_integration_scheme root holding experiments/S5_3d/hermes_test_eqs_20261207/ht_n2.py
#              (sha256 of ht_n2.py, b1_n2c.py, b1_n2.py, b1_rec.py checked against the pins, here and in python)
#     NWORKERS worker processes (one single-threaded run each)
#     smoke    (optional) one rung per family x 3 arms (15 runs) instead of the 846
#     hermes-only (optional, after smoke if both) ONLY the two HERMES arms (coupled, uncoupled) into this NEW RUN; the references are
#              copied from HT1D_REF_SRC (required: the old RUN's references folder, read only; each copy sha256-verified against its
#              source); nothing is written outside RUN.  The piece stop rule: HT1D_PIECE_STOP (default D = ruling 8 Dec; d = 7 Dec rule)
#     PHASE    (optional) any of plan refs degen ftime run prices report (default: all of them, in that order)
# CODE: git only.  The repo = the git clone holding this script (HT1D_REPO overrides); this script must equal its blob at COMMIT.
# The run package = every file of the HighOrderIntegration package from its GIT BLOB at COMMIT (+ the pinned 30 Oct rhem2 / rhem3
# working copies, sha256 asserted) assembled by ml/big1_rec1d/b1_pin1d.py at COMMIT -- the same pinning as b1_rec1d.slurm --, its
# MANIFEST.sha256 re-verified file by file on every launch.  Environment: env -i, PYTHONPATH = the package, OMP / MKL / OPENBLAS = 1,
# HOI_BACKEND=banded.  Python: HT1D_PY (default the S5 env python).  Checkpoints: HT_CKPT_N2C / HT_CKPT_N2W, default the ORCD files
# named in ht_n2.ARMS (sha256 checked by ht_n2.load).  Optional: HT1D_REF_SRC (copy references present there), HT1D_PRICE_SRC.
set -uo pipefail
die() { echo "ht1d_launch ERROR: $*" >&2; exit 2; }
[ $# -ge 4 ] || die "usage: bash ht1d_launch.sh RUN COMMIT S5_ROOT NWORKERS [smoke] [PHASE ...]"
RUN="$1"; COMMIT="$2"; S5="$3"; NW="$4"; shift 4
SMOKE=""; if [ "${1:-}" = "smoke" ]; then SMOKE="--smoke"; shift; fi
HONLY=""; if [ "${1:-}" = "hermes-only" ]; then HONLY=1; shift; fi
PHASES=("$@"); [ ${#PHASES[@]} -gt 0 ] || PHASES=(plan refs degen ftime run prices report)
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/hermes_test_1d
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${HT1D_REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)}"
PY="${HT1D_PY:-$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python}"
[ -n "$REPO" ] || die "no git repo around $HERE (set HT1D_REPO)"
[ -x "$PY" ] || die "no python $PY (set HT1D_PY)"
[[ "$NW" =~ ^[0-9]+$ ]] && [ "$NW" -ge 1 ] || die "NWORKERS must be a positive integer: $NW"
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
for p in "${PHASES[@]}"; do case "$p" in plan|refs|degen|ftime|run|prices|report) ;; *) die "unknown phase $p";; esac; done
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO (fetch the pushed branch first)"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/ht1d_launch.sh" | cmp -s - "$0" || die "this script differs from $REL/ht1d_launch.sh at $FULL"
# the S5 files (the same pins as ht1d_scheme.S5_PINS)
S5D="$S5/experiments/S5_3d"
while read -r want rel; do
  got="$(sha256sum "$S5D/$rel" 2>/dev/null | cut -c1-64)"
  [ "$got" = "$want" ] || die "S5 file $S5D/$rel sha256 ${got:-missing} != $want"
done <<'PINS'
bca8f5faa670ae3da8aa920d1a9f656d12e33569fac728c84e1a336e1889d727 hermes_test_eqs_20261207/ht_n2.py
e2c092fe3603972f1e339c1d735218871038d15ba4f34885dd0aa8886844be2a hermes_big1_20261203/b1_n2c.py
9b89339e8bf8742f8da3ce7d81a67d12ca3ba88c1e32edabc676411afa61446e hermes_big1_20261203/b1_n2.py
e6792c2c874e0c062fbd2bbe7b82eae0c6785967ef750db14d7883b00d208927 hermes_big1_20261203/b1_rec.py
PINS
mkdir -p "$RUN/tmp" "$RUN/log" || die "mkdir $RUN"
# the package: git blobs at COMMIT, written once; re-verified on every launch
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
echo "$FULL $MSHA" > "$RUN/pkg_identity.txt"
CODE="$RUN/pkg/pkg/HighOrderIntegration/ml/hermes_test_1d"
[ -f "$CODE/ht1d_run.py" ] || die "no $CODE/ht1d_run.py in the package at $FULL"
ENVV=(HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$RUN/tmp" PYTHONPATH="$RUN/pkg/pkg" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded
      HT_S5_ROOT="$S5" HT1D_PKG_COMMIT="$FULL" HT1D_MANIFEST_SHA="$MSHA" JAX_PLATFORMS=cpu)
[ -n "${HT_CKPT_N2C:-}" ] && ENVV+=(HT_CKPT_N2C="$HT_CKPT_N2C")
[ -n "${HT_CKPT_N2W:-}" ] && ENVV+=(HT_CKPT_N2W="$HT_CKPT_N2W")
[ -n "${SLURM_JOB_ID:-}" ] && ENVV+=(SLURM_JOB_ID="$SLURM_JOB_ID")
EXTRA=()
[ -n "${HT1D_REF_SRC:-}" ] && EXTRA+=(--ref-src "$HT1D_REF_SRC")
[ -n "${HT1D_PRICE_SRC:-}" ] && EXTRA+=(--price-src "$HT1D_PRICE_SRC")
PSTOP="${HT1D_PIECE_STOP:-D}"; case "$PSTOP" in D|d|V) ;; *) die "HT1D_PIECE_STOP must be D, d or V: $PSTOP";; esac
EXTRA+=(--piece-stop "$PSTOP")
if [ -n "$HONLY" ]; then
  [ -n "${HT1D_REF_SRC:-}" ] || die "hermes-only needs HT1D_REF_SRC (the old RUN's references folder)"
  [ -d "$HT1D_REF_SRC" ] || die "no folder $HT1D_REF_SRC"
  OLDRUN="$(readlink -m "$(dirname "$HT1D_REF_SRC")")"
  case "$(readlink -m "$RUN")/" in "$OLDRUN"/*) die "RUN must be a NEW folder outside the old RUN $OLDRUN: $RUN";; esac
  EXTRA+=(--arms N2C N2W)
fi
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
echo "ht1d_launch: RUN $RUN commit $FULL manifest $MSHA S5 $S5 workers $NW ${SMOKE:-full}${HONLY:+ hermes-only} piece_stop $PSTOP phases ${PHASES[*]} on $(hostname)" | tee -a "$RUN/log/launch_$STAMP.txt"
cd "$CODE" || die "cd $CODE"
RC=0
for ph in "${PHASES[@]}"; do
  env -i "${ENVV[@]}" "$PY" -B -s ht1d_run.py "$ph" --run "$RUN" --workers "$NW" $SMOKE "${EXTRA[@]}" 2>&1 | tee -a "$RUN/log/${ph}_$STAMP.txt"
  r=${PIPESTATUS[0]}
  echo "ht1d_launch: phase $ph exit $r" | tee -a "$RUN/log/launch_$STAMP.txt"
  [ "$r" = 2 ] && exit 2
  [ "$r" -gt "$RC" ] && RC=$r
done
exit $RC

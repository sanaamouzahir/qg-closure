#!/bin/bash
# deploy.sh -- ship the 3-D lane's COMMITTED bytes to ORCD and verify them by sha256 on both sides.
#
#   experiments/S5_3d/deploy.sh --dry-run                 build the payload, print the file list + sha256, send nothing
#   experiments/S5_3d/deploy.sh                           build, send, verify (the coordinator runs this, never an agent)
#   options: --wt <git worktree root> (default: the worktree this script sits in)
#            --ref <commit> (default HEAD)   --paths "<p1> <p2> ..." (SI-relative; default: integrators ml3d experiments/S5_3d)
#
# What it does:
#   1. payload = every file tracked at <ref> under the paths, read with `git -C <wt> show <ref>:<path>` (the committed
#      bytes, never the working copy; uncommitted changes to those files are reported and NOT shipped);
#   2. refuses (exit 2) when any payload file contains a CR byte (the ORCD tree is LF-only: .gitattributes pins eol=lf);
#   3. manifest = sha256 of every payload file; a base64 tar.gz of the payload + manifest;
#   4. (not --dry-run) sends it on stdin through   wsl.exe -e bash -c 'ssh orcdw "<remote script>"'   (the one ORCD access
#      route; no retries).  The remote side unpacks into ~/.s5_deploy/<stamp>/, checks every sha256 against the manifest,
#      copies into ~/Stable_implicit_ML_augmented_time_integration_scheme/, checks every sha256 again in place, and prints
#      'DEPLOY OK <n> files' or the mismatches (exit 3).  Nothing else on ORCD is touched; no job is submitted.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SI_REL="Stable_implicit_ML_augmented_time_integration_scheme"
WT="$(cd "$HERE/../../.." && pwd)"
REF=HEAD
PATHS="integrators ml3d experiments/S5_3d"
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --wt) WT="$2"; shift ;;
    --ref) REF="$2"; shift ;;
    --paths) PATHS="$2"; shift ;;
    *) echo "deploy.sh: unknown option $1" >&2; exit 64 ;;
  esac
  shift
done
COMMIT=$(git -C "$WT" rev-parse "$REF")
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/payload"
LIST=()
for p in $PATHS; do
  while IFS= read -r f; do
    [ -n "$f" ] && LIST+=("$f")
  done < <(git -C "$WT" ls-tree -r --name-only "$COMMIT" -- "$SI_REL/$p" | grep -v '/__pycache__/' || true)
done
[ ${#LIST[@]} -gt 0 ] || { echo "deploy.sh: no tracked files under $PATHS at $COMMIT" >&2; exit 2; }
BAD=0
: > "$STAGE/payload/MANIFEST.sha256"
for f in "${LIST[@]}"; do
  rel="${f#$SI_REL/}"
  mkdir -p "$STAGE/payload/$(dirname "$rel")"
  git -C "$WT" show "$COMMIT:$f" > "$STAGE/payload/$rel"
  if LC_ALL=C grep -q $'\r' "$STAGE/payload/$rel"; then
    echo "REFUSE CR bytes in $rel" >&2
    BAD=1
  fi
  (cd "$STAGE/payload" && sha256sum "$rel") >> "$STAGE/payload/MANIFEST.sha256"
done
[ $BAD -eq 0 ] || { echo "deploy.sh: refused (CR bytes)"; exit 2; }
# the deployed tree's provenance (read by code/envsnap.py on ORCD): commit + build time, shipped and sha-checked like
# every payload file; the remote side also keeps the manifest in place as DEPLOY_MANIFEST.sha256
printf 'commit %s
built_utc %s
files %s
' "$COMMIT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${#LIST[@]}" > "$STAGE/payload/DEPLOY_COMMIT.txt"
(cd "$STAGE/payload" && sha256sum DEPLOY_COMMIT.txt) >> "$STAGE/payload/MANIFEST.sha256"
DIRTY=$(git -C "$WT" diff --name-only "$COMMIT" -- $(for p in $PATHS; do printf '%s ' "$SI_REL/$p"; done) || true)
echo "== commit $COMMIT  ($(git -C "$WT" log -1 --format=%s "$COMMIT" | cut -c1-100))"
echo "== payload: ${#LIST[@]} files under: $PATHS"
cat "$STAGE/payload/MANIFEST.sha256"
if [ -n "$DIRTY" ]; then
  echo "== NOTE: working-copy changes NOT shipped (committed bytes only):"
  echo "$DIRTY" | sed 's/^/     /'
fi
tar -C "$STAGE/payload" -czf "$STAGE/payload.tgz" .
SZ=$(wc -c < "$STAGE/payload.tgz")
echo "== tar.gz $SZ bytes, sha256 $(sha256sum "$STAGE/payload.tgz" | cut -d' ' -f1)"
if [ $DRY -eq 1 ]; then
  echo "== DRY RUN: nothing sent"
  exit 0
fi
STAMP=$(date +%Y%m%d_%H%M%S)_${COMMIT:0:8}
REMOTE='set -e; T=$HOME/.s5_deploy/'"$STAMP"'; D=$HOME/'"$SI_REL"'; mkdir -p $T; base64 -d | tar -C $T -xzf -;
cd $T; sha256sum -c --quiet MANIFEST.sha256 || { echo "STAGED SHA MISMATCH"; exit 3; };
while read -r h f; do mkdir -p "$D/$(dirname "$f")"; cp -p "$f" "$D/$f"; done < MANIFEST.sha256;
cd $D; sha256sum -c --quiet $T/MANIFEST.sha256 || { echo "IN-PLACE SHA MISMATCH"; exit 3; }; cp $T/MANIFEST.sha256 $D/DEPLOY_MANIFEST.sha256;
echo "DEPLOY OK $(wc -l < $T/MANIFEST.sha256) files, commit '"$COMMIT"'"'
base64 -w0 "$STAGE/payload.tgz" | wsl.exe -e bash -c "ssh orcdw '$REMOTE'"

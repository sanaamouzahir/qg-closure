#!/bin/bash
# deploy.sh -- ship the 3-D lane's COMMITTED bytes to ORCD and verify them by sha256 on both sides.
#
#   experiments/S5_3d/deploy.sh --dry-run                 build the payload, print the file list + sha256, send nothing
#   experiments/S5_3d/deploy.sh                           build, send, verify (the coordinator runs this, never an agent)
#   options: --wt <git worktree root> (default: the worktree this script sits in)
#            --ref <commit> (default HEAD)   --paths "<p1> <p2> ..." (SI-relative; default: integrators ml3d experiments/S5_3d)
#            --dest <dir relative to $HOME>   deploy into $HOME/<dest>/Stable_implicit_ML_augmented_time_integration_scheme/
#                     (a SEPARATE tree, e.g. --dest s5_trees/1c4e3bbc, so a running job's tree is never overwritten);
#                     staging then goes to $HOME/<dest>/.s5_deploy/<stamp>/.  Must be relative, no '..', chars [A-Za-z0-9._/-]
#            --sim-home <WSL dir>   TEST ONLY: run the remote half locally under WSL with HOME = that dir (no ssh)
#            --manifest-mode text|binary   TEST ONLY: manifest line format ("<h>  <f>" default, or sha256sum's "<h> *<f>")
#   Runs from any directory, including the subst drive V: (it cd's to a C: directory before calling wsl.exe).
#
# What it does:
#   1. payload = every file tracked at <ref> under the paths, read with `git -C <wt> show <ref>:<path>` (the committed
#      bytes, never the working copy; uncommitted changes to those files are reported and NOT shipped), PLUS the single
#      files listed in experiments/S5_3d/deploy_extra.txt (read at <ref>) when that list is itself in the payload: files
#      outside the paths that the jobs import / read and gate (each must be a tracked file at <ref>, else exit 2);
#   1b. gate coverage (27 Oct: the g7port GPU smokes stopped at the sha gate of p3_cases.py, never shipped): every
#      `chk $D/<path> <sha256>` line of every shipped .slurm / .sh must name a SHIPPED file.  With the default paths a
#      gate naming an unshipped file is refused (exit 2); with --paths (a partial deploy over an existing tree) it is
#      listed as a NOTE (that file must already be on ORCD with the gated bytes);
#   2. refuses (exit 2) when any TEXT payload file contains a CR byte (the ORCD tree is LF-only: .gitattributes pins
#      eol=lf); binary files by an explicit extension allowlist (.npz .npy .pkl .pt) are exempt from this check only;
#      every file, binary or not, is in the sha256 manifest and checked on both sides;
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
PATHS_DEFAULT="integrators ml3d experiments/S5_3d"
PATHS="$PATHS_DEFAULT"
EXTRA_REL=experiments/S5_3d/deploy_extra.txt
DRY=0
SIM_HOME=""
MMODE=text
DEST=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --wt) WT="$2"; shift ;;
    --ref) REF="$2"; shift ;;
    --paths) PATHS="$2"; shift ;;
    --sim-home) SIM_HOME="$2"; shift ;;
    --manifest-mode) MMODE="$2"; shift ;;
    --dest) DEST="$2"; shift ;;
    *) echo "deploy.sh: unknown option $1" >&2; exit 64 ;;
  esac
  shift
done
if [ -n "$DEST" ]; then
  case "$DEST" in
    /*|~*) echo "deploy.sh: --dest must be relative to \$HOME: $DEST" >&2; exit 64 ;;
  esac
  case "/$DEST/" in
    */../*|*/./*) echo "deploy.sh: --dest must not contain '..' or '.' components: $DEST" >&2; exit 64 ;;
  esac
  if ! printf '%s' "$DEST" | grep -Eq '^[A-Za-z0-9._/-]+$'; then
    echo "deploy.sh: --dest has characters outside [A-Za-z0-9._/-]: $DEST" >&2; exit 64
  fi
  DEST="${DEST%/}"
fi
COMMIT=$(git -C "$WT" rev-parse "$REF")
# one manifest line, in GNU text mode "<hash>  <file>" by default.  (Git Bash's sha256sum writes "<hash> *<file>",
# binary mode: the remote loop once kept that '*' as part of the file name -- the 22 Oct deploy failure.  The remote
# side now strips it and `sha256sum -c` accepts both forms; --manifest-mode binary exercises that path in the test.)
man_line() {
  local h
  h=$(sha256sum < "$STAGE/payload/$1" | cut -c1-64)
  if [ "$MMODE" = binary ]; then printf '%s *%s\n' "$h" "$1"; else printf '%s  %s\n' "$h" "$1"; fi
}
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
declare -A INPAY=()
for f in "${LIST[@]}"; do INPAY["$f"]=1; done
BAD=0
NEXTRA=0
XPATHS=""
if [ -n "${INPAY[$SI_REL/$EXTRA_REL]:-}" ]; then
  while IFS= read -r x; do
    x="${x%%#*}"
    x="$(printf '%s' "$x" | tr -d '[:space:]')"
    [ -n "$x" ] || continue
    if [ "$(git -C "$WT" cat-file -t "$COMMIT:$SI_REL/$x" 2>/dev/null || true)" != blob ]; then
      echo "REFUSE $EXTRA_REL lists $x: not a tracked file at $COMMIT" >&2
      BAD=1
      continue
    fi
    if [ -z "${INPAY[$SI_REL/$x]:-}" ]; then LIST+=("$SI_REL/$x"); INPAY["$SI_REL/$x"]=1; NEXTRA=$((NEXTRA + 1)); XPATHS="$XPATHS $SI_REL/$x"; fi
  done < <(git -C "$WT" show "$COMMIT:$SI_REL/$EXTRA_REL" | tr -d '\r')
fi
[ $BAD -eq 0 ] || { echo "deploy.sh: refused (bad $EXTRA_REL entry)"; exit 2; }
: > "$STAGE/payload/MANIFEST.sha256"
for f in "${LIST[@]}"; do
  rel="${f#$SI_REL/}"
  mkdir -p "$STAGE/payload/$(dirname "$rel")"
  git -C "$WT" show "$COMMIT:$f" > "$STAGE/payload/$rel"
  case "$rel" in
    *.npz|*.npy|*.pkl|*.pt) ;;      # binary allowlist: CR bytes are data there, not line endings (the sha check still applies)
    # count CR bytes with tr (byte-exact): Git Bash's grep reads text mode and drops the CR of a CRLF pair (27 Oct)
    *) if [ "$(LC_ALL=C tr -dc '\r' < "$STAGE/payload/$rel" | wc -c)" -gt 0 ]; then
         echo "REFUSE CR bytes in $rel" >&2
         BAD=1
       fi ;;
  esac
  man_line "$rel" >> "$STAGE/payload/MANIFEST.sha256"
done
[ $BAD -eq 0 ] || { echo "deploy.sh: refused (CR bytes)"; exit 2; }
# 1b. gate coverage: every `chk $D/<path> <sha>` of a shipped job script names a shipped file
declare -A UNSHIP=()
for f in "${LIST[@]}"; do
  rel="${f#$SI_REL/}"
  case "$rel" in *.slurm|*.sh) ;; *) continue ;; esac
  while IFS= read -r g; do
    [ -n "${INPAY[$SI_REL/$g]:-}" ] || UNSHIP["$g"]="${UNSHIP[$g]:-}${UNSHIP[$g]:+ }$rel"
  done < <(sed -nE 's#^[[:space:]]*chk [$]D/([^[:space:]]+) [0-9a-f]{64}.*#\1#p' "$STAGE/payload/$rel")
done
if [ ${#UNSHIP[@]} -gt 0 ]; then
  if [ "$PATHS" = "$PATHS_DEFAULT" ]; then
    for g in "${!UNSHIP[@]}"; do echo "REFUSE gated but not shipped: $g  (gated by: ${UNSHIP[$g]})" >&2; done
    echo "deploy.sh: refused (${#UNSHIP[@]} gated file(s) not in the payload: add them to $EXTRA_REL)"
    exit 2
  fi
  echo "== NOTE --paths payload: ${#UNSHIP[@]} gated file(s) not shipped here; they must already be on ORCD with the gated bytes"
fi
# the deployed tree's provenance (read by code/envsnap.py on ORCD): commit + build time, shipped and sha-checked like
# every payload file; the remote side also keeps the manifest in place as DEPLOY_MANIFEST.sha256
printf 'commit %s
built_utc %s
files %s
' "$COMMIT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${#LIST[@]}" > "$STAGE/payload/DEPLOY_COMMIT.txt"
man_line DEPLOY_COMMIT.txt >> "$STAGE/payload/MANIFEST.sha256"
DIRTY=$(git -C "$WT" diff --name-only "$COMMIT" -- $(for p in $PATHS; do printf '%s ' "$SI_REL/$p"; done) $XPATHS || true)
echo "== commit $COMMIT  ($(git -C "$WT" log -1 --format=%s "$COMMIT" | cut -c1-100))"
echo "== payload: ${#LIST[@]} files under: $PATHS (+ $NEXTRA from $EXTRA_REL)"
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
if [ -n "$DEST" ]; then BASE_EXPR='$H/'"$DEST"; else BASE_EXPR='$H'; fi
if [ -n "$DEST" ]; then echo "== destination: \$HOME/$DEST/$SI_REL (separate tree)"; else echo "== destination: \$HOME/$SI_REL"; fi
REMOTE='set -e; H=${S5_DEPLOY_HOME:-$HOME}; B='"$BASE_EXPR"'; T=$B/.s5_deploy/'"$STAMP"'; D=$B/'"$SI_REL"'; mkdir -p $T; base64 -d | tar -C $T -xzf -;
cd $T; sha256sum -c --quiet MANIFEST.sha256 || { echo "STAGED SHA MISMATCH"; exit 3; };
while read -r h f; do f=${f#\*}; mkdir -p "$D/$(dirname "$f")"; cp -p "$f" "$D/$f"; done < MANIFEST.sha256;
cd $D; sha256sum -c --quiet $T/MANIFEST.sha256 || { echo "IN-PLACE SHA MISMATCH"; exit 3; }; cp $T/MANIFEST.sha256 $D/DEPLOY_MANIFEST.sha256;
echo "DEPLOY OK $(wc -l < $T/MANIFEST.sha256) files, commit '"$COMMIT"' into $D"'
base64 -w0 "$STAGE/payload.tgz" > "$STAGE/payload.b64"
# wsl.exe inherits the cwd and cannot translate a subst drive (V:): run it from a C: directory
CDIR=/c
[ -n "${USERPROFILE:-}" ] && CDIR=$(cygpath -u "$USERPROFILE" 2>/dev/null || echo /c)
cd "$CDIR" || cd /c
if [ -n "$SIM_HOME" ]; then
  wsl.exe -e bash -c "export S5_DEPLOY_HOME='$SIM_HOME'; $REMOTE" < "$STAGE/payload.b64"
else
  wsl.exe -e bash -c "ssh -o BatchMode=yes -o ConnectTimeout=20 orcdw '$REMOTE'" < "$STAGE/payload.b64"   # BatchMode: never a password prompt / direct fallback (3 Nov)
fi

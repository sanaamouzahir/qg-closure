#!/bin/bash
# deploy_lkark.sh -- ship THIS folder's COMMITTED bytes (git show <ref>:<path>) to ORCD into a NEW folder
# ~/s5_trees/lkark_<ref8>/lk_ark_tables/, through the safe wrapper only (orcd_safe.sh: mux socket, never a fresh login),
# no python on ORCD: base64 tar on stdin -> sha256sum -c MANIFEST.sha256 -> DEPLOY_OK.  Refuses an existing destination
# and any text file with a CR byte.  Nothing else on ORCD is touched; no job is submitted.
#   bash deploy_lkark.sh [--ref <commit>] [--dry-run]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REL=Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lk_ark_tables
REF=HEAD; DRY=0
while [ $# -gt 0 ]; do case "$1" in --ref) REF="$2"; shift ;; --dry-run) DRY=1 ;; *) echo "unknown $1" >&2; exit 64 ;; esac; shift; done
WT="$(git -C "$HERE" rev-parse --show-toplevel)"
C="$(git -C "$WT" rev-parse "$REF")"
STAGE="$(mktemp -d)"
trap 'rm -r "$STAGE"' EXIT
for f in $(git -C "$WT" ls-tree --name-only "$C" "$REL/"); do
  b="$(basename "$f")"
  git -C "$WT" show "$C:$f" > "$STAGE/$b"
  if grep -q $'\r' "$STAGE/$b"; then echo "REFUSED: CR byte in $b" >&2; exit 2; fi
done
[ -f "$STAGE/lk_ark_tables.slurm" ] && [ -f "$STAGE/TREE_SHA256_f7081a36.txt" ] || { echo "REFUSED: payload incomplete" >&2; exit 2; }
chmod +x "$STAGE"/*.sh
( cd "$STAGE" && sha256sum $(ls | grep -v '^MANIFEST.sha256$') > MANIFEST.sha256 )
echo "commit $C" > "$STAGE/COMMIT.txt"
( cd "$STAGE" && sha256sum COMMIT.txt >> MANIFEST.sha256 )
DEST="s5_trees/lkark_${C:0:8}/lk_ark_tables"
echo "payload $(ls "$STAGE" | wc -l) files, commit $C -> ~/$DEST"; cat "$STAGE/MANIFEST.sha256"
[ $DRY = 1 ] && { echo "dry run: nothing sent"; exit 0; }
tar czf - -C "$STAGE" . | base64 -w0 | MSYS_NO_PATHCONV=1 timeout 120 wsl -e bash /mnt/c/Users/mouza/.claude/orcd_safe.sh \
  "D=\$HOME/$DEST; [ ! -e \$D ] || { echo REFUSED: \$D exists; exit 2; }; mkdir -p \$D && base64 -d | tar xzf - -C \$D && cd \$D && sha256sum -c --quiet MANIFEST.sha256 && echo \"$C \$(date -u +%FT%TZ) \$(sha256sum MANIFEST.sha256 | cut -c1-64)\" > DEPLOY_OK && echo DEPLOY_OK \$D && cat DEPLOY_OK"

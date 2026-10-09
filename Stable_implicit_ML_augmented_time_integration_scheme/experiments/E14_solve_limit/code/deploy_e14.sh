#!/bin/bash
# Deploy E14 files laptop -> ORCD by sha256-checked transfer (adapted from E9 Part H deploy_e9h.sh).  Usage: bash deploy_e14.sh
# Refuses files with CR bytes or control characters or without a trailing LF.  Sends heredocs through the WSL socket
# (orcdw), compares remote vs local sha256 of every sent file, exits 1 on mismatch.  Each file is written to a temp name
# and mv'd into place (atomic).  Never touches anything outside
# ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E14_solve_limit/{code,results,logs}.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E14_solve_limit'
cd "$E"
FILES=(code/e14_gpu.py code/e14_chain.slurm code/e14_smoke.slurm code/deploy_e14.sh code/PROVENANCE.md)
P="$L/.deploy_payload.sh"
MARK='__EOF_E14__'
{
  echo "set -e; mkdir -p $R/code $R/results/entries $R/results/smoke/entries $R/logs/slurm; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'cat > %s.deploytmp <<%s\n' "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/*.sh code/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(timeout 600 wsl.exe -e bash -c "ssh -o BatchMode=yes orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi

#!/bin/bash
# Deploy E11 Track D files (copy of the E8b deploy_e8b.sh with folder/marker names changed; no pool symlink: results
# live in E11/results/trackD) laptop -> ORCD by sha256-checked transfer (LF only).  Usage:
#   bash deploy_trackD.sh            # code/trackD/*.py *.slurm *.sh PROVENANCE.txt
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy/
# {code/trackD, results/trackD, logs/trackD}.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy'
cd "$E"
FILES=(code/trackD/*.py code/trackD/*.slurm code/trackD/*.sh code/trackD/PROVENANCE.txt)
P="$L/.deploy_payload.sh"
MARK='__EOF_E11D__'
{
  echo "set -e; mkdir -p $R/code/trackD $R/results/trackD $R/logs/trackD/slurm; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'cat > %s.deploytmp <<%s\n' "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/trackD/*.sh code/trackD/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi

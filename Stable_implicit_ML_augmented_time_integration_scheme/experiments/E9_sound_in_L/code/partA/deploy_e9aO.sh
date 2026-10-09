#!/bin/bash
# Deploy E9 Part A scheme-O files (copy of deploy_e9a.sh, names changed to partA_O) laptop ->
# ORCD by sha256-checked transfer (LF only).  Usage:  bash deploy_e9aO.sh
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/
# {code/partA (O files only), logs/partA_O, results/partA_O} and the pool folder /orcd/pool/005/sanaamz/E9/partA_O.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L'
cd "$E"
FILES=(code/partA/e9aO_gpu.py code/partA/e9aO_tables.py code/partA/e9aO_chain.slurm code/partA/deploy_e9aO.sh code/partA/PROVENANCE_O.txt)
P="$L/.deploy_payload_O.sh"
MARK='__EOF_E9AO__'
{
  echo "set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_O/entries; mkdir -p $R/code/partA $R/results $R/logs/partA_O/slurm; [ -e $R/results/partA_O ] || ln -s /orcd/pool/005/sanaamz/E9/partA_O $R/results/partA_O; [ -L $R/results/partA_O ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true"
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

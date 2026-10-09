#!/bin/bash
# Deploy E8 files (copy of E7 deploy.sh, sha in PROVENANCE.txt; names/paths changed only) laptop -> ORCD by sha256-checked transfer (LF only; copy of STV's deploy.sh).  Usage:
#   bash deploy.sh                 # all code/*.py *.slurm *.sh PROVENANCE.txt + spec/*.md
#   bash deploy.sh a.py b.py       # only these code/ files
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E8_implicit_slope_first_march/.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E8_implicit_slope_first_march'
cd "$E"
if [ $# -gt 0 ]; then FILES=(); for f in "$@"; do FILES+=("code/$f"); done
else FILES=(code/*.py code/*.json code/*.slurm code/*.sh code/PROVENANCE.txt spec/*.md); fi
P="$L/.deploy_payload.sh"
MARK='__EOF_E8__'
{
  echo "set -e; mkdir -p /orcd/pool/005/sanaamz/E8/results/entries /orcd/pool/005/sanaamz/E8/results/histories /orcd/pool/005/sanaamz/E8/results/figs; mkdir -p $R/code $R/spec $R/report $R/logs/slurm/workers; [ -e $R/results ] || ln -s /orcd/pool/005/sanaamz/E8/results $R/results; [ -L $R/results ] || { echo results-not-a-symlink >&2; exit 4; }; mkdir -p $R/results/histories; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/*.sh code/*.slurm 2>/dev/null || true"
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

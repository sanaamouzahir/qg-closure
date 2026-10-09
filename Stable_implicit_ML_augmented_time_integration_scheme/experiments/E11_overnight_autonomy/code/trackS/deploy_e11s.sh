#!/bin/bash
# Deploy E11 Track S files (copy of E8b's deploy_e8b.sh with folder/pool/marker names changed) laptop -> ORCD by
# sha256-checked transfer (LF only).  Usage:
#   bash deploy_e11s.sh                 # e11s_gpu.py e11s_chain.slurm deploy_e11s.sh PROVENANCE.txt
#   bash deploy_e11s.sh a.py b.py       # only these code/trackS files
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy/
# (code/trackS, logs/trackS, results/trackS -> pool symlink).
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -w "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E11_overnight_autonomy'
POOLD=/orcd/pool/005/sanaamz/E11/trackS/results
POOLB=/orcd/pool/005/sanaamz/E11/trackS2b/results
cd "$L"
if [ $# -gt 0 ]; then FILES=("$@"); else FILES=(e11s_gpu.py e11s_chain.slurm deploy_e11s.sh PROVENANCE.txt); fi
P="$L/.deploy_payload.sh"
MARK='__EOF_E11S__'
{
  echo "set -e; mkdir -p $POOLD/entries $POOLD/refcache $POOLB/entries $POOLB/refcache; mkdir -p $R/code/trackS $R/logs/trackS/slurm $R/logs/trackS2b/slurm $R/results; [ -e $R/results/trackS ] || ln -s $POOLD $R/results/trackS; [ -e $R/results/trackS2b ] || ln -s $POOLB $R/results/trackS2b; [ -L $R/results/trackS ] && [ -L $R/results/trackS2b ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R/code/trackS"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'cat > %s.deploytmp <<%s\n' "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x *.sh *.slurm 2>/dev/null || true"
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
